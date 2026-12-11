from __future__ import annotations

import asyncio
import sys
from pathlib import Path
from unittest.mock import AsyncMock

import pytest

COLAB_ROOT = Path(__file__).resolve().parents[1]
if str(COLAB_ROOT) not in sys.path:
    sys.path.insert(0, str(COLAB_ROOT))

from src.merger import PartCoalescer, PendingFragment, should_skip_merge_due_to_space  # noqa: E402
from src.providers.drive_uploader import (  # noqa: E402
    AllDriveAccountsExhaustedError,
    DriveAccountPool,
    DriveQuotaExceededError,
    DriveUploader,
)
from src.session_manager import SmartSessionManager  # noqa: E402


def test_smart_session_groups_interruptions_within_20_minutes(tmp_path: Path) -> None:
    mgr = SmartSessionManager(base_sessions_dir=tmp_path / "sessions")
    t0 = 1_700_000_000.0

    s1, resumed1 = mgr.resolve_or_create_session("stripchat", "Nira-baobei", stream_id="12345", gap_minutes=20, now=t0)
    assert not resumed1
    idx1, name1, _ = mgr.allocate_part_name(s1.session_id, "1080p")
    assert idx1 == 1
    assert name1.startswith("Nira-baobei_1080p_")
    assert name1.endswith("_part001.mkv")

    # Simulate disconnect & reconnect 10 minutes later (<= 20 min) -> SAME session & folder
    s2, resumed2 = mgr.resolve_or_create_session("stripchat", "Nira-baobei", stream_id="12345", gap_minutes=20, now=t0 + 10 * 60)
    assert resumed2
    assert s2.session_id == s1.session_id
    assert s2.drive_relative_dir == s1.drive_relative_dir
    assert s2.reconnect_count == 1
    idx2, name2, _ = mgr.allocate_part_name(s2.session_id, "1080p")
    assert idx2 == 2
    assert "part002" in name2

    # Simulate new stream 25 minutes later (> 20 min) -> NEW session & folder
    s3, resumed3 = mgr.resolve_or_create_session("stripchat", "Nira-baobei", stream_id="99999", gap_minutes=20, now=t0 + 35 * 60)
    assert not resumed3
    assert s3.session_id != s1.session_id
    assert s3.drive_relative_dir != s1.drive_relative_dir


def test_part_coalescer_merges_short_fragments_and_splits_on_resolution_change(tmp_path: Path) -> None:
    c = PartCoalescer(min_part_seconds=120, target_part_seconds=1800)

    f1 = PendingFragment(path=tmp_path / "a.mkv", duration=25.0, size=1000, signature="h264:1920x1080")
    assert c.push_fragment(f1) == []  # too short, buffered

    f2 = PendingFragment(path=tmp_path / "b.mkv", duration=40.0, size=1000, signature="h264:1920x1080")
    assert c.push_fragment(f2) == []  # 65s < 120s, buffered

    f3 = PendingFragment(path=tmp_path / "c.mkv", duration=130.0, size=5000, signature="h264:1920x1080")
    groups = c.push_fragment(f3)
    assert len(groups) == 1
    assert [g.path.name for g in groups[0]] == ["a.mkv", "b.mkv", "c.mkv"]

    # Resolution change flushes previous short fragment separately
    f4 = PendingFragment(path=tmp_path / "d.mkv", duration=30.0, size=1000, signature="h264:1920x1080")
    assert c.push_fragment(f4) == []
    f5 = PendingFragment(path=tmp_path / "e.mkv", duration=150.0, size=5000, signature="h264:1280x720")
    groups2 = c.push_fragment(f5)
    assert len(groups2) == 2
    assert [g.path.name for g in groups2[0]] == ["d.mkv"]
    assert [g.path.name for g in groups2[1]] == ["e.mkv"]


def test_drive_pool_failover_when_account_quota_exceeded(tmp_path: Path) -> None:
    part = tmp_path / "part001.mkv"
    part.write_bytes(b"video-data" * 100)

    pool = DriveAccountPool(safety_buffer_bytes=300 * 1024 * 1024)
    pool.sync_accounts([
        {"id": "acc1", "email": "one@gmail.com", "priority": 1, "quotaTotal": 15 * 1024**3, "quotaFree": 2 * 1024**3, "accessToken": "t1"},
        {"id": "acc2", "email": "two@gmail.com", "priority": 2, "quotaTotal": 15 * 1024**3, "quotaFree": 10 * 1024**3, "accessToken": "t2"},
    ])

    uploader = DriveUploader()
    calls: list[str] = []

    async def fake_upload(acc, local_path, drive_rel, **kwargs):
        calls.append(acc.id)
        if acc.id == "acc1":
            raise DriveQuotaExceededError("acc1", "storageQuotaExceeded")
        return {"fileId": "drv_file_99", "driveAccountId": acc.id, "driveAccountEmail": acc.email, "driveFolderId": "fld_2"}

    uploader.upload_file = fake_upload  # type: ignore[method-assign]
    failover_events: list[tuple[str, str, str]] = []

    async def on_failover(old_id: str, next_id: str, reason: str) -> None:
        failover_events.append((old_id, next_id, reason))

    res = asyncio.run(
        uploader.upload_with_failover(
            pool,
            part,
            "CtbCap_Recordings/Stripchat/Nira/session_1",
            on_failover=on_failover,
        )
    )
    assert calls == ["acc1", "acc2"]
    assert res["driveAccountId"] == "acc2"
    assert pool.accounts["acc1"].status == "QUOTA_FULL"
    assert failover_events == [("acc1", "acc2", "QUOTA_FULL")]


def test_drive_pool_raises_exhausted_when_all_accounts_full(tmp_path: Path) -> None:
    part = tmp_path / "part002.mkv"
    part.write_bytes(b"x" * 100)
    pool = DriveAccountPool(safety_buffer_bytes=300 * 1024 * 1024)
    pool.sync_accounts([
        {"id": "acc1", "email": "one@gmail.com", "priority": 1, "quotaTotal": 15 * 1024**3, "quotaFree": 100 * 1024**2, "accessToken": "t1"},
    ])
    uploader = DriveUploader()
    with pytest.raises(AllDriveAccountsExhaustedError):
        asyncio.run(uploader.upload_with_failover(pool, part, "CtbCap_Recordings/Stripchat/Test/sess"))


def test_should_skip_merge_due_to_space_respects_options(tmp_path: Path) -> None:
    skip, reason, _ = should_skip_merge_due_to_space(tmp_path, 1000, {"partsOnly": True})
    assert skip is True
    assert "tiết kiệm đĩa" in reason


def test_calc_total_bytes_tracks_live_raw_without_double_counting_uploaded_parts(tmp_path: Path) -> None:
    from src.recorder.hls_recorder import RecordJobManager, RecordJobState
    from src.session_manager import StreamSession

    sess_dir = tmp_path / "sess"
    raw_dir = sess_dir / "raw"
    parts_dir = sess_dir / "parts"
    raw_dir.mkdir(parents=True)
    parts_dir.mkdir(parents=True)

    (parts_dir / "part_001.mkv").write_bytes(b"a" * 500)
    (parts_dir / "part_002.mkv").write_bytes(b"b" * 300)
    (raw_dir / "run_20261211_033556_0001.mkv").write_bytes(b"c" * 250)

    sess = StreamSession(
        session_id="s1",
        username="Eimi_Fukadaa",
        platform="stripchat",
        folder_name="20261211_033556",
        local_dir=str(sess_dir),
        drive_relative_dir="CtbCap/Eimi_Fukadaa/20261211_033556",
        uploaded_parts=[{"fileName": "part_001.mkv"}],
    )
    job = RecordJobState(
        job_id="j1",
        session_id="s1",
        username="Eimi_Fukadaa",
        platform="stripchat",
        quality_label="480p",
        quality_url="https://example.com/live.m3u8",
        uploaded_bytes=500,
    )

    total = RecordJobManager._calc_total_bytes(sess, job, raw_dir=raw_dir)
    assert total == 500 + 300 + 250
