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
    assert s1.drive_relative_dir.startswith("CtbCap_Recordings/Nira-baobei/")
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


def test_drive_pool_750gb_daily_upload_limit_switches_in_strict_fixed_order_and_recovers(tmp_path: Path) -> None:
    from src.providers.drive_uploader import DriveDailyUploadLimitError, _is_daily_upload_limit_immediate, _is_upload_rate_limit_403

    assert _is_daily_upload_limit_immediate(403, '{"error":{"errors":[{"reason":"dailyLimitExceeded"}]}}') is True
    assert _is_upload_rate_limit_403(403, '{"error":{"errors":[{"reason":"userRateLimitExceeded","message":"User rate limit exceeded."}]}}') is True

    part = tmp_path / "part_daily.mkv"
    part.write_bytes(b"v" * 2048)

    # Deliberately give accounts reverse-alphabetical hex IDs and NO explicit priority to verify strict fixed list order (#1 -> #2 -> #3), NEVER random/ID-sorted!
    pool = DriveAccountPool(safety_buffer_bytes=50 * 1024 * 1024, daily_upload_cap_bytes=10 * 1024)
    pool.sync_accounts([
        {"id": "drv_zzz_first", "email": "acc1@gmail.com", "quotaTotal": 2 * 1024**4, "quotaFree": 1 * 1024**4, "accessToken": "t1"},
        {"id": "drv_aaa_second", "email": "acc2@gmail.com", "quotaTotal": 2 * 1024**4, "quotaFree": 1 * 1024**4, "accessToken": "t2"},
        {"id": "drv_mmm_third", "email": "acc3@gmail.com", "quotaTotal": 2 * 1024**4, "quotaFree": 1 * 1024**4, "accessToken": "t3"},
    ])
    assert [a.id for a in pool.ordered_accounts()] == ["drv_zzz_first", "drv_aaa_second", "drv_mmm_third"]

    uploader = DriveUploader()
    attempted_order: list[str] = []
    failover_events: list[tuple[str, str, str]] = []

    async def fake_upload_file(acc, local_path, rel_dir, **kwargs):
        attempted_order.append(acc.id)
        if acc.id == "drv_zzz_first":
            # Simulate Google Drive 750GB/day HTTP 403 userRateLimitExceeded on Account #1 (even though storage free is 1 TB!)
            raise DriveDailyUploadLimitError(acc.id, "HTTP 403 userRateLimitExceeded (750GB daily upload cap)")
        return {
            "fileId": f"fid_{acc.id}",
            "name": local_path.name,
            "size": local_path.stat().st_size,
            "driveFolderId": "fld_seq",
            "webViewLink": "https://drive.google.com/drive/folders/fld_seq",
            "driveAccountId": acc.id,
            "driveAccountEmail": acc.email,
        }

    uploader.upload_file = fake_upload_file  # type: ignore[method-assign]

    async def on_failover(old_id: str, next_id: str, reason: str) -> None:
        failover_events.append((old_id, next_id, reason))

    # 1. Account #1 hits 750GB daily upload cap -> MUST fail over strictly to Account #2 (drv_aaa_second), NOT drv_mmm_third!
    res1 = asyncio.run(
        uploader.upload_with_failover(
            pool,
            part,
            "CtbCap_Recordings/Hala_ferrari/sess_1",
            on_failover=on_failover,
        )
    )
    assert attempted_order == ["drv_zzz_first", "drv_aaa_second"]
    assert res1["driveAccountId"] == "drv_aaa_second"
    assert pool.accounts["drv_zzz_first"].status == "DAILY_LIMIT"
    assert failover_events == [("drv_zzz_first", "drv_aaa_second", "DAILY_LIMIT")]

    # 2. Periodic credential sync with authState="OK" and 1 TB free MUST NOT wipe out Account #1's active DAILY_LIMIT cooldown!
    pool.sync_accounts([
        {"id": "drv_zzz_first", "email": "acc1@gmail.com", "authState": "OK", "quotaTotal": 2 * 1024**4, "quotaFree": 1 * 1024**4, "accessToken": "t1"},
        {"id": "drv_aaa_second", "email": "acc2@gmail.com", "authState": "OK", "quotaTotal": 2 * 1024**4, "quotaFree": 1 * 1024**4, "accessToken": "t2"},
        {"id": "drv_mmm_third", "email": "acc3@gmail.com", "authState": "OK", "quotaTotal": 2 * 1024**4, "quotaFree": 1 * 1024**4, "accessToken": "t3"},
    ])
    assert pool.accounts["drv_zzz_first"].status == "DAILY_LIMIT"
    assert pool.pick_account(2048).id == "drv_aaa_second"  # type: ignore[union-attr]

    # 3. Proactive daily byte cap: push Account #2 over 10KB daily_upload_cap_bytes -> MUST advance strictly to Account #3 (drv_mmm_third)!
    pool.deduct_quota_estimate("drv_aaa_second", 9 * 1024)
    picked_after_acc2_cap = pool.pick_account(2048)
    assert picked_after_acc2_cap is not None
    assert picked_after_acc2_cap.id == "drv_mmm_third"
    assert pool.accounts["drv_aaa_second"].status == "DAILY_LIMIT"

    # 4. Next day (after cooldown expires): Account #1 automatically recovers and returns to #1 priority!
    future_ts = pool.accounts["drv_zzz_first"].dailyLimitUntil + 10.0
    recovered = pool.pick_account(2048, now_sec=future_ts)
    assert recovered is not None
    assert recovered.id == "drv_zzz_first"
    assert pool.accounts["drv_zzz_first"].status == "OK"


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


def test_session_resume_and_manifest_upload_never_reset_bytes_done_to_zero(tmp_path: Path, monkeypatch) -> None:
    from src.recorder import hls_recorder as hr

    assert hr._is_benign_ffmpeg_stderr_noise("[mov,mp4,m4a,3gp,3g2,mj2 @ 0x5871a] Found duplicated MOOV Atom. Skipped it")
    assert hr._is_benign_ffmpeg_stderr_noise("[out#0/segment @ 0x5628e] Codec AVOption threads has not been used")
    assert hr._is_benign_ffmpeg_stderr_noise("Last message repeated 15 times")
    assert not hr._is_benign_ffmpeg_stderr_noise("HTTP error 403 Forbidden")

    sm = SmartSessionManager(base_sessions_dir=tmp_path / "sessions")
    mgr = hr.RecordJobManager(session_manager=sm)
    mgr.drive_pool.sync_accounts([
        {"id": "acc1", "email": "acc1@gmail.com", "priority": 1, "authState": "OK", "quotaTotal": 15 * 1024**3, "quotaFree": 10 * 1024**3, "accessToken": "t1"},
    ])

    sess, _ = sm.resolve_or_create_session("stripchat", "Eimi_Fukadaa", quality_label="480p (nguồn)")
    raw_dir = Path(sess.local_dir) / "raw"
    parts_dir = Path(sess.local_dir) / "parts"

    # Simulate temporary concat file .tmp_* inside parts_dir -> must NOT double-count
    frag1 = raw_dir / "Eimi_Fukadaa_480p_source_001.mkv"
    frag1.write_bytes(b"x" * 4000)
    (parts_dir / ".tmp_Eimi_part001.mkv").write_bytes(b"x" * 4000)

    job1 = hr.RecordJobState(
        job_id="rec_1",
        session_id=sess.session_id,
        username="Eimi_Fukadaa",
        platform="stripchat",
        quality_label="480p (nguồn)",
        quality_url="https://example.com/live.m3u8",
    )
    assert mgr._calc_total_bytes(sess, job1, raw_dir=raw_dir) == 4000
    (parts_dir / ".tmp_Eimi_part001.mkv").unlink()

    observed_during_manifest_sync: list[int] = []

    async def fake_concat(inputs, out_path):
        out_path.write_bytes(b"".join(p.read_bytes() for p in inputs))
        return out_path

    async def fake_upload_with_pool(target_sess, local_path, remote_name, target_job=None, **kwargs):
        if remote_name == "_session_manifest.json":
            # Mid-manifest upload: FFmpeg monitor loop polls _calc_total_bytes here! Must NEVER be 0!
            observed_during_manifest_sync.append(mgr._calc_total_bytes(sess, job1, raw_dir=raw_dir))
            return {"fileId": "fid_manifest", "size": 120, "driveAccountId": "acc1", "driveAccountEmail": "acc1@gmail.com"}
        return {
            "fileId": "fid_part1",
            "size": local_path.stat().st_size,
            "driveAccountId": "acc1",
            "driveAccountEmail": "acc1@gmail.com",
            "driveFolderId": "fld_1",
        }

    monkeypatch.setattr(hr, "async_concat_media_files", fake_concat)
    monkeypatch.setattr(mgr, "_upload_file_with_pool", fake_upload_with_pool)

    asyncio.run(
        mgr._build_and_upload_group(
            sess,
            [PendingFragment(path=frag1, duration=125.0, size=4000, signature="h264:854x480")],
            job1,
        )
    )
    assert observed_during_manifest_sync == [4000]
    assert job1.bytes_done == 4000

    # Now simulate session entering grace_period and resuming with a new job -> must start at 4000, NEVER 0!
    sess.status = "grace_period"
    sm.save_session(sess)
    monkeypatch.setattr(mgr, "_run_record_job", AsyncMock())

    async def _start_resumed():
        j = mgr.start_record({
            "username": "Eimi_Fukadaa",
            "platform": "stripchat",
            "qualityLabel": "480p (nguồn)",
            "qualityUrl": "https://example.com/live2.m3u8",
        })
        await mgr._tasks[j.job_id]
        return j

    resumed_job = asyncio.run(_start_resumed())
    assert resumed_job.session_id == sess.session_id
    assert resumed_job.uploaded_bytes == 4000
    assert resumed_job.bytes_done == 4000


def test_phase2_drive_merge_downloads_remuxes_mp4_uploads_and_deletes_sources(tmp_path: Path, monkeypatch) -> None:
    from src.recorder import hls_recorder as hr

    mgr = hr.RecordJobManager()
    mgr.drive_pool.sync_accounts([
        {"id": "acc1", "email": "full@gmail.com", "priority": 1, "authState": "QUOTA_FULL", "quotaTotal": 15 * 1024**3, "quotaFree": 100, "accessToken": "t1"},
        {"id": "acc2", "email": "free@gmail.com", "priority": 2, "authState": "OK", "quotaTotal": 15 * 1024**3, "quotaFree": 10 * 1024**3, "accessToken": "t2"},
    ])

    downloaded_calls = []
    deleted_calls = []
    uploaded_calls = []

    async def fake_download(acc, fid, dest, *, progress_cb=None):
        downloaded_calls.append((acc.id, fid))
        dest.write_bytes(b"fake-mkv-part")
        if progress_cb:
            await progress_cb(13, 13)
        return dest

    async def fake_concat_mp4(inputs, out_path):
        assert len(inputs) == 2
        out_path.write_bytes(b"fake-full-mp4-data")
        return out_path

    async def fake_upload(acc, local_path, rel_dir, *, remote_name=None, replace_existing=False, target_folder_id="", progress_cb=None):
        name = remote_name or local_path.name
        uploaded_calls.append((acc.id, rel_dir, name, target_folder_id))
        return {
            "fileId": f"drv-{name}",
            "name": name,
            "size": local_path.stat().st_size,
            "driveFolderId": target_folder_id or "fld-sess",
            "webViewLink": "https://drive.google.com/drive/folders/fld-sess",
            "driveAccountId": acc.id,
            "driveAccountEmail": acc.email,
        }

    async def fake_delete(acc, fid):
        deleted_calls.append((acc.id, fid))
        return True

    monkeypatch.setattr(mgr.drive_uploader, "download_file", fake_download)
    monkeypatch.setattr(hr, "async_concat_to_mp4", fake_concat_mp4)
    monkeypatch.setattr(mgr.drive_uploader, "upload_file", fake_upload)
    monkeypatch.setattr(mgr.drive_uploader, "delete_file", fake_delete)

    async def run_test():
        job = mgr.start_drive_merge({
            "sessionId": "Eimi_sess_1",
            "username": "Eimi_Fukadaa",
            "platform": "stripchat",
            "folderName": "2026-12-11_10-50_Stripchat_abc123",
            "driveRelativeDir": "CtbCap_Recordings/Eimi_Fukadaa/2026-12-11_10-50_Stripchat_abc123",
            "qualityLabel": "1080p",
            "deleteSourceParts": True,
            "parts": [
                {"index": 1, "fileName": "Eimi_1080p_part001.mkv", "fileId": "fid-1", "size": 1000, "driveAccountId": "acc1"},
                {"index": 2, "fileName": "Eimi_1080p_part002.mkv", "fileId": "fid-2", "size": 1000, "driveAccountId": "acc1"},
            ],
        })
        await mgr._tasks[job.job_id]
        return job

    job = asyncio.run(run_test())
    assert job.status == "completed"
    assert downloaded_calls == [("acc1", "fid-1"), ("acc1", "fid-2")]
    # Uploaded directly as <folder_name>.mp4 to parent directory 'CtbCap_Recordings/Eimi_Fukadaa'
    assert any(
        c[0] == "acc2"
        and c[1] == "CtbCap_Recordings/Eimi_Fukadaa"
        and c[2] == "2026-12-11_10-50_Stripchat_abc123.mp4"
        for c in uploaded_calls
    )
    assert deleted_calls == [("acc1", "fid-1"), ("acc1", "fid-2")]
    assert job.extra_view["mergedFullFile"]["name"] == "2026-12-11_10-50_Stripchat_abc123.mp4"
    assert job.extra_view["driveRelativeDir"] == "CtbCap_Recordings/Eimi_Fukadaa"


def test_multi_account_discovery_uploads_merged_to_parent_and_deletes_part_folders(tmp_path: Path, monkeypatch) -> None:
    from src.recorder import hls_recorder as hr

    mgr = hr.RecordJobManager(session_manager=SmartSessionManager(base_sessions_dir=tmp_path / "sessions"))
    mgr.drive_pool.sync_accounts([
        {"id": "acc1", "email": "acc1@gmail.com", "priority": 1, "authState": "OK", "quotaTotal": 15 * 1024**3, "quotaFree": 10 * 1024**3, "accessToken": "t1"},
        {"id": "acc2", "email": "acc2@gmail.com", "priority": 2, "authState": "OK", "quotaTotal": 15 * 1024**3, "quotaFree": 10 * 1024**3, "accessToken": "t2"},
    ])

    part_rel_dir = "CtbCap_Recordings/Eimi_Fukadaa/2026-12-11_10-50_Stripchat_abc123"

    async def fake_find_all_folders(acc, rel_dir, root_id="root"):
        if rel_dir == part_rel_dir:
            return ["fld_parts_acc1"] if acc.id == "acc1" else ["fld_parts_acc2"]
        return []

    async def fake_get_parents(acc, fid):
        if acc.id == "acc1" and fid == "fld_parts_acc1":
            return ["fld_parent_eimi_acc1"]
        return []

    async def fake_list_in_folder(acc, folder_id):
        if acc.id == "acc1" and folder_id == "fld_parts_acc1":
            return [
                {"id": "fid_1", "name": "Eimi_1080p_part001.mkv", "size": 1000, "mimeType": "video/x-matroska"},
                {"id": "fid_2", "name": "Eimi_1080p_part002.mkv", "size": 1200, "mimeType": "video/x-matroska"},
                {"id": "fid_m1", "name": "_session_manifest.json", "size": 300, "mimeType": "application/json"},
            ]
        if acc.id == "acc2" and folder_id == "fld_parts_acc2":
            # Part 003 spilled over onto Account 2 and wasn't even passed in initial payload!
            return [
                {"id": "fid_3", "name": "Eimi_1080p_part003.mkv", "size": 1500, "mimeType": "video/x-matroska"},
            ]
        return []

    downloaded = []
    uploaded = []
    deleted_items = []

    async def fake_download(acc, fid, dest, *, progress_cb=None):
        downloaded.append((acc.id, fid))
        dest.write_bytes(b"video-segment")
        return dest

    async def fake_concat_mp4(inputs, out_path):
        assert len(inputs) == 3
        out_path.write_bytes(b"merged-3-parts-mp4")
        return out_path

    async def fake_upload(acc, local_path, rel_dir, *, remote_name=None, replace_existing=False, target_folder_id="", progress_cb=None):
        name = remote_name or local_path.name
        uploaded.append((acc.id, rel_dir, name, target_folder_id))
        return {
            "fileId": f"drv_{name}",
            "name": name,
            "size": local_path.stat().st_size,
            "driveFolderId": target_folder_id or "fld_parent_model",
            "webViewLink": f"https://drive.google.com/drive/folders/{target_folder_id or 'fld_parent_model'}",
            "driveAccountId": acc.id,
            "driveAccountEmail": acc.email,
        }

    async def fake_delete(acc, fid):
        deleted_items.append((acc.id, fid))
        return True

    monkeypatch.setattr(mgr.drive_uploader, "find_all_existing_folder_paths", fake_find_all_folders)
    monkeypatch.setattr(mgr.drive_uploader, "get_file_parents", fake_get_parents)
    monkeypatch.setattr(mgr.drive_uploader, "list_files_in_folder", fake_list_in_folder)
    monkeypatch.setattr(mgr.drive_uploader, "download_file", fake_download)
    monkeypatch.setattr(hr, "async_concat_to_mp4", fake_concat_mp4)
    monkeypatch.setattr(mgr.drive_uploader, "upload_file", fake_upload)
    monkeypatch.setattr(mgr.drive_uploader, "delete_file", fake_delete)

    async def run_merge():
        # Pass only part 1 in payload; discovery must auto-find part 2 on acc1 and part 3 on acc2!
        job = mgr.start_drive_merge({
            "sessionId": "Eimi_multi_acc",
            "username": "Eimi_Fukadaa",
            "platform": "stripchat",
            "folderName": "2026-12-11_10-50_Stripchat_abc123",
            "driveRelativeDir": part_rel_dir,
            "qualityLabel": "1080p",
            "deleteSourceParts": True,
            "parts": [{"index": 1, "fileName": "Eimi_1080p_part001.mkv", "fileId": "fid_1", "size": 1000, "driveAccountId": "acc1"}],
        })
        await mgr._tasks[job.job_id]
        return job

    job = asyncio.run(run_merge())
    assert job.status == "completed"
    # All 3 parts discovered & downloaded in strict order across acc1 and acc2
    assert downloaded == [("acc1", "fid_1"), ("acc1", "fid_2"), ("acc2", "fid_3")]
    # Merged video uploaded ONCE to parent directory ("CtbCap_Recordings/Eimi_Fukadaa") using exact parent folder ID
    assert uploaded == [("acc1", "CtbCap_Recordings/Eimi_Fukadaa", "2026-12-11_10-50_Stripchat_abc123.mp4", "fld_parent_eimi_acc1")]
    # Both part folders across acc1 and acc2 deleted completely!
    assert ("acc1", "fld_parts_acc1") in deleted_items
    assert ("acc2", "fld_parts_acc2") in deleted_items


def test_finalize_session_uploads_exact_folder_name_mkv_to_parent_and_deletes_folder(tmp_path: Path, monkeypatch) -> None:
    """
    Automatic end-of-session finalize (e.g. triggered by 20m grace-period watchdog with job=None):
    Eimi_Fukadaa/2026-12-11_05-15_Stripchat_84430f/part001..003.mkv
    -> uploads Eimi_Fukadaa/2026-12-11_05-15_Stripchat_84430f.mkv
    -> completely deletes folder 2026-12-11_05-15_Stripchat_84430f without re-uploading _session_manifest.json.
    """
    from src.recorder import hls_recorder as hr

    sm = SmartSessionManager(base_sessions_dir=tmp_path / "sessions")
    mgr = hr.RecordJobManager(session_manager=sm)
    mgr.drive_pool.sync_accounts([
        {"id": "acc1", "email": "acc1@gmail.com", "priority": 1, "authState": "OK", "quotaTotal": 15 * 1024**3, "quotaFree": 10 * 1024**3, "accessToken": "t1"},
        {"id": "acc2", "email": "acc2@gmail.com", "priority": 2, "authState": "OK", "quotaTotal": 15 * 1024**3, "quotaFree": 10 * 1024**3, "accessToken": "t2"},
    ])

    sess, _ = sm.resolve_or_create_session("stripchat", "Eimi_Fukadaa", quality_label="source")
    sess.folder_name = "2026-12-11_05-15_Stripchat_84430f"
    sess.drive_relative_dir = "CtbCap_Recordings/Eimi_Fukadaa/2026-12-11_05-15_Stripchat_84430f"
    sess.status = "grace_period"
    sess.active_drive_account_id = "acc1"
    sess.drive_folders_by_account = {"acc1": "fld_84430f_acc1"}
    sess.uploaded_parts = [
        {"index": 1, "fileName": "Eimi_Fukadaa_source_part001.mkv", "fileId": "p1", "size": 1024, "driveFolderId": "fld_84430f_acc1", "driveAccountId": "acc1"},
    ]
    sm.save_session(sess)

    # Local copy exists for part 1; part 2 is on acc1 and part 3 spilled onto acc2
    local_p1 = Path(sess.local_dir) / "parts" / "Eimi_Fukadaa_source_part001.mkv"
    local_p1.write_bytes(b"local-part-1")

    rec_job = hr.RecordJobState(
        job_id="rec_eimi_1",
        session_id=sess.session_id,
        username="Eimi_Fukadaa",
        platform="stripchat",
        quality_label="source",
        quality_url="",
        options={"mergeMode": "coalesce_and_full"},
        status="completed",
        step="grace_period",
    )
    mgr.jobs[rec_job.job_id] = rec_job

    async def fake_find_all_folders(acc, rel_dir, root_id="root"):
        if rel_dir == sess.drive_relative_dir:
            return ["fld_84430f_acc1"] if acc.id == "acc1" else ["fld_84430f_acc2"]
        return []

    async def fake_get_parents(acc, fid):
        if acc.id == "acc1" and fid == "fld_84430f_acc1":
            return ["fld_eimi_parent"]
        return []

    async def fake_list_in_folder(acc, folder_id):
        if acc.id == "acc1" and folder_id == "fld_84430f_acc1":
            return [
                {"id": "p1", "name": "Eimi_Fukadaa_source_part001.mkv", "size": 1024, "mimeType": "video/x-matroska"},
                {"id": "p2", "name": "Eimi_Fukadaa_source_part002.mkv", "size": 2048, "mimeType": "video/x-matroska"},
            ]
        if acc.id == "acc2" and folder_id == "fld_84430f_acc2":
            return [
                {"id": "p3", "name": "Eimi_Fukadaa_source_part003.mkv", "size": 3072, "mimeType": "video/x-matroska"},
            ]
        return []

    downloaded = []
    uploaded = []
    deleted = []

    async def fake_download(acc, fid, dest, *, progress_cb=None):
        downloaded.append((acc.id, fid))
        dest.write_bytes(b"remote-part")
        return dest

    async def fake_concat_mp4(inputs, out_path):
        assert len(inputs) == 3
        assert out_path.name == "2026-12-11_05-15_Stripchat_84430f.mp4"
        out_path.write_bytes(b"full-merged-mp4")
        return out_path

    async def fake_upload(acc, local_path, rel_dir, *, remote_name=None, replace_existing=False, target_folder_id="", progress_cb=None):
        name = remote_name or local_path.name
        uploaded.append((acc.id, rel_dir, name, target_folder_id))
        return {
            "fileId": "fid_full_mp4",
            "name": name,
            "size": local_path.stat().st_size,
            "driveFolderId": target_folder_id or "fld_eimi_parent",
            "webViewLink": "https://drive.google.com/drive/folders/fld_eimi_parent",
            "driveAccountId": acc.id,
            "driveAccountEmail": acc.email,
        }

    async def fake_delete(acc, fid):
        deleted.append((acc.id, fid))
        return True

    monkeypatch.setattr(mgr.drive_uploader, "find_all_existing_folder_paths", fake_find_all_folders)
    monkeypatch.setattr(mgr.drive_uploader, "get_file_parents", fake_get_parents)
    monkeypatch.setattr(mgr.drive_uploader, "list_files_in_folder", fake_list_in_folder)
    monkeypatch.setattr(mgr.drive_uploader, "download_file", fake_download)
    monkeypatch.setattr(hr, "async_concat_to_mp4", fake_concat_mp4)
    monkeypatch.setattr(mgr.drive_uploader, "upload_file", fake_upload)
    monkeypatch.setattr(mgr.drive_uploader, "delete_file", fake_delete)
    monkeypatch.setattr(hr, "should_skip_merge_due_to_space", lambda *a, **kw: (False, "", 50 * 1024**3))

    # Call finalize_session WITHOUT passing job (exact _grace_session_watchdog behavior)
    res = asyncio.run(mgr.finalize_session(sess.session_id))
    assert res["ok"] is True
    # Used local part 1 + downloaded remote parts 2 (acc1) and 3 (acc2)
    assert downloaded == [("acc1", "p2"), ("acc2", "p3")]
    # Uploaded ONLY 2026-12-11_05-15_Stripchat_84430f.mp4 directly into parent folder (NO _session_manifest.json!)
    assert uploaded == [("acc1", "CtbCap_Recordings/Eimi_Fukadaa", "2026-12-11_05-15_Stripchat_84430f.mp4", "fld_eimi_parent")]
    # Completely deleted both part folders
    assert ("acc1", "fld_84430f_acc1") in deleted
    assert ("acc2", "fld_84430f_acc2") in deleted
    # Session & attached job updated cleanly
    assert sess.status == "completed"
    assert sess.drive_relative_dir == "CtbCap_Recordings/Eimi_Fukadaa"
    assert sess.merged_full_file["name"] == "2026-12-11_05-15_Stripchat_84430f.mp4"
    assert not local_p1.exists()
    assert any("2026-12-11_05-15_Stripchat_84430f.mp4" in lg for lg in rec_job.logs)


def test_default_finalize_session_is_parts_only_without_reuploading_full_video(tmp_path: Path, monkeypatch) -> None:
    """Default finalize_session must NOT download/merge/re-upload full MP4 (saving 2x Drive quota), only syncing _session_manifest.json."""
    from src.recorder import hls_recorder as hr

    sm = SmartSessionManager(base_sessions_dir=tmp_path / "sessions")
    mgr = hr.RecordJobManager(session_manager=sm)
    mgr.drive_pool.sync_accounts([
        {"id": "acc1", "email": "acc1@gmail.com", "priority": 1, "authState": "OK", "quotaTotal": 15 * 1024**3, "quotaFree": 10 * 1024**3, "accessToken": "t1"},
    ])

    sess, _ = sm.resolve_or_create_session("stripchat", "Eimi_Fukadaa", quality_label="1080p")
    sess.status = "grace_period"
    sess.uploaded_parts = [
        {"index": 1, "fileName": "Eimi_1080p_part001.mkv", "fileId": "p1", "size": 5000, "driveAccountId": "acc1"},
    ]
    sm.save_session(sess)

    uploaded_names: list[str] = []

    async def fake_upload(acc, local_path, rel_dir, *, remote_name=None, **kwargs):
        name = remote_name or local_path.name
        uploaded_names.append(name)
        return {"fileId": f"fid_{name}", "name": name, "size": local_path.stat().st_size, "driveAccountId": acc.id, "driveAccountEmail": acc.email}

    async def fail_if_called(*args, **kwargs):
        raise AssertionError("discover_session_parts_across_accounts / full merge must NOT run by default!")

    monkeypatch.setattr(mgr.drive_uploader, "upload_file", fake_upload)
    monkeypatch.setattr(mgr.drive_uploader, "discover_session_parts_across_accounts", fail_if_called)

    res = asyncio.run(mgr.finalize_session(sess.session_id))
    assert res["ok"] is True
    assert sess.status == "completed"
    assert sess.merged_full_file is None
    assert len(sess.uploaded_parts) == 1
    assert uploaded_names == ["_session_manifest.json"]


def test_convert_drive_video_downloads_remuxes_uploads_and_deletes_old_mkv(tmp_path: Path, monkeypatch) -> None:
    from src.recorder import hls_recorder as hr

    sm = SmartSessionManager(base_sessions_dir=tmp_path / "sessions")
    mgr = hr.RecordJobManager(session_manager=sm)
    mgr.drive_pool.sync_accounts([
        {"id": "acc1", "email": "acc1@gmail.com", "priority": 1, "authState": "OK", "quotaTotal": 15 * 1024**3, "quotaFree": 10 * 1024**3, "accessToken": "t1"},
    ])

    downloaded = []
    uploaded = []
    deleted = []

    async def fake_download(acc, file_id, dest, progress_cb=None):
        downloaded.append((acc.id, file_id))
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(b"raw-mkv-bytes")

    async def fake_concat_mp4(inputs, out_path):
        assert len(inputs) == 1
        out_path.write_bytes(b"converted-mp4-bytes")
        return out_path

    async def fake_upload(acc, local_path, rel_dir, *, remote_name=None, replace_existing=False, target_folder_id="", progress_cb=None):
        name = remote_name or local_path.name
        uploaded.append((acc.id, name, target_folder_id, replace_existing))
        return {
            "fileId": "drv_new_mp4",
            "name": name,
            "size": local_path.stat().st_size,
            "driveFolderId": target_folder_id or "fld_eimi",
            "webViewLink": "https://drive.google.com/file/d/drv_new_mp4/view",
            "driveAccountId": acc.id,
            "driveAccountEmail": acc.email,
        }

    async def fake_delete(acc, fid):
        deleted.append((acc.id, fid))
        return True

    monkeypatch.setattr(mgr.drive_uploader, "download_file", fake_download)
    monkeypatch.setattr(hr, "async_concat_to_mp4", fake_concat_mp4)
    monkeypatch.setattr(mgr.drive_uploader, "upload_file", fake_upload)
    monkeypatch.setattr(mgr.drive_uploader, "delete_file", fake_delete)
    monkeypatch.setattr(hr, "get_disk_free", lambda *a, **kw: 50 * 1024**3)

    async def run_conv():
        job = mgr.start_drive_merge({
            "mode": "convert_video",
            "username": "Eimi_Fukadaa",
            "sourceFile": {
                "fileId": "old_mkv_id",
                "fileName": "Eimi_Fukadaa_2026-12-11_05-15_Stripchat_84430f_FULL.mkv",
                "size": 1000,
                "folderId": "fld_eimi",
                "folderName": "Eimi_Fukadaa",
                "driveAccountId": "acc1",
            },
        })
        await mgr._tasks[job.job_id]
        return job

    job = asyncio.run(run_conv())
    assert job.status == "completed"
    assert downloaded == [("acc1", "old_mkv_id")]
    assert uploaded == [("acc1", "Eimi_Fukadaa_2026-12-11_05-15_Stripchat_84430f_FULL.mp4", "fld_eimi", True)]
    assert deleted == [("acc1", "old_mkv_id")]


def test_force_upload_single_and_all_cuts_segment_without_stopping_and_never_deadlocks_sem(tmp_path: Path, monkeypatch) -> None:
    from src.recorder import hls_recorder as hr

    sm = SmartSessionManager(base_sessions_dir=tmp_path / "sessions")
    mgr = hr.RecordJobManager(session_manager=sm)
    mgr._upload_sem = asyncio.Semaphore(1)

    sess1, _ = sm.resolve_or_create_session("stripchat", "Eimi_Fukadaa", quality_label="480p")
    sess2, _ = sm.resolve_or_create_session("stripchat", "SpiderIily", quality_label="720p")

    job1 = hr.RecordJobState(
        job_id="rec_1",
        session_id=sess1.session_id,
        username="Eimi_Fukadaa",
        platform="stripchat",
        quality_label="480p",
        quality_url="https://example.com/1.m3u8",
        status="recording",
    )
    job2 = hr.RecordJobState(
        job_id="rec_2",
        session_id=sess2.session_id,
        username="SpiderIily",
        platform="stripchat",
        quality_label="720p",
        quality_url="https://example.com/2.m3u8",
        status="recording",
    )
    mgr.jobs = {"rec_1": job1, "rec_2": job2}

    terminated = []

    class FakeProc:
        def poll(self):
            return None

        def terminate(self):
            terminated.append(True)

    mgr._active_procs["rec_1"] = FakeProc()
    coal2 = mgr._get_coalescer(sess2.session_id, {"minPartSeconds": 120, "splitTime": 6})
    frag2 = Path(sess2.local_dir) / "raw" / "short_frag.mkv"
    frag2.parent.mkdir(parents=True, exist_ok=True)
    frag2.write_bytes(b"short-video")
    coal2.push_fragment(PendingFragment(path=frag2, duration=35.0, size=11, signature="h264:1280x720"))
    q2: asyncio.Queue = asyncio.Queue()
    mgr._upload_queues["rec_2"] = q2

    # 1. Single streamer force upload terminates active FFmpeg WITHOUT setting stop_requested
    res_single = mgr.force_upload_record("Eimi_Fukadaa", all_active=False)
    assert res_single["ok"] is True
    assert res_single["count"] == 1
    assert res_single["usernames"] == ["Eimi_Fukadaa"]
    assert job1.force_upload_requested is True
    assert job1.stop_requested is False
    assert len(terminated) == 1

    # 2. Force upload all flushes buffered <120s coalescer fragments immediately into upload_queue
    res_all = mgr.force_upload_record("", all_active=True)
    assert res_all["ok"] is True
    assert res_all["count"] == 2
    assert q2.qsize() == 1
    flushed_grp = q2.get_nowait()
    assert len(flushed_grp) == 1 and flushed_grp[0].path == frag2

    # 3. Regression: waiting on retry_event when Drive pool is exhausted MUST release _upload_sem AND wake up even if job.status == "recording"
    async def check_no_sem_deadlock():
        attempts = 0

        async def fake_failover(*args, **kwargs):
            nonlocal attempts
            attempts += 1
            if attempts == 1:
                raise hr.AllDriveAccountsExhaustedError("Token expired")
            return {"fileId": "fid_recovered", "size": 11, "driveAccountId": "acc1", "driveAccountEmail": "acc1@gmail.com"}

        monkeypatch.setattr(mgr.drive_uploader, "upload_with_failover", fake_failover)
        upload_task = asyncio.create_task(mgr._upload_file_with_pool(sess1, frag2, "part001.mkv", job1))
        await asyncio.sleep(0.05)
        # Semaphore(1) MUST be free while job1 waits on retry_event!
        assert not mgr._upload_sem.locked(), "_upload_sem must NOT be held during retry_event.wait()"
        # Simulate FFmpeg reconnect overwriting job1.status back to "recording", then sync_drive_pool arriving
        job1.status = "recording"
        mgr.sync_drive_pool({"accounts": [{"id": "acc1", "email": "acc1@gmail.com", "accessToken": "fresh_tok", "authState": "OK"}]})
        out = await asyncio.wait_for(upload_task, timeout=2.0)
        assert out["fileId"] == "fid_recovered"

    asyncio.run(check_no_sem_deadlock())


def test_drive_merge_never_deletes_source_parts_when_ffmpeg_fails(tmp_path: Path, monkeypatch) -> None:
    from src.recorder import hls_recorder as hr

    sm = SmartSessionManager(base_sessions_dir=tmp_path / "sessions")
    mgr = hr.RecordJobManager(session_manager=sm)
    mgr.drive_pool.sync_accounts([
        {"id": "acc1", "email": "acc1@gmail.com", "priority": 1, "authState": "OK", "quotaTotal": 15 * 1024**3, "quotaFree": 10 * 1024**3, "accessToken": "t1"},
    ])

    delete_calls: list[tuple[str, str]] = []

    async def fake_discover(*args, **kwargs):
        return {
            "parts": [
                {"index": 1, "fileId": "fid_p1", "fileName": "part001.mkv", "size": 5000, "driveAccountId": "acc1", "driveFolderId": "fld_p1"},
                {"index": 2, "fileId": "fid_p2", "fileName": "part002.mkv", "size": 6000, "driveAccountId": "acc1", "driveFolderId": "fld_p1"},
            ],
            "partFolders": [(mgr.drive_pool.accounts["acc1"], "fld_p1")],
            "parentRelativeDir": "CtbCap/sulinlin1",
            "primaryAccountId": "acc1",
            "primaryParentFolderId": "parent_fld",
            "folderName": "2026-12-12_sulinlin1",
        }

    async def fake_dl(part, dest, **kwargs):
        dest.write_bytes(b"bad-mkv-bytes" * 100)
        return mgr.drive_pool.accounts["acc1"]

    async def fake_fail_mp4(inputs, out_path):
        raise RuntimeError("FFmpeg concat MP4 thất bại (Invalid data)")

    async def fake_fail_mkv(inputs, out_path):
        raise RuntimeError("FFmpeg concat thất bại (Invalid data)")

    async def spy_delete_tree(acc, fid):
        delete_calls.append(("tree", fid))
        return True

    async def spy_delete_file(acc, fid):
        delete_calls.append(("file", fid))
        return True

    monkeypatch.setattr(mgr.drive_uploader, "discover_session_parts_across_accounts", fake_discover)
    monkeypatch.setattr(mgr, "_download_part_from_any_account", fake_dl)
    monkeypatch.setattr(hr, "async_concat_to_mp4", fake_fail_mp4)
    monkeypatch.setattr(hr, "async_concat_media_files", fake_fail_mkv)
    monkeypatch.setattr(mgr.drive_uploader, "delete_folder_tree", spy_delete_tree)
    monkeypatch.setattr(mgr.drive_uploader, "delete_file", spy_delete_file)

    job = hr.RecordJobState(
        job_id="merge_fail_safe",
        session_id="sess_fail_safe",
        username="sulinlin1",
        platform="stripchat",
        quality_label="720p",
        quality_url="",
        status="merging",
        step="phase2_queued",
    )
    asyncio.run(mgr._execute_drive_merge_job(job, {"sessionId": "sess_fail_safe", "deleteSourceParts": True}))

    assert job.status == "failed"
    assert "giữ nguyên file gốc trên Drive, không xóa" in job.error
    assert delete_calls == [], "Failed merge MUST NEVER delete or trash source files/folders on Drive"


def test_drive_merge_supports_4_concurrent_jobs_and_parallel_part_downloads(tmp_path: Path, monkeypatch) -> None:
    from src.recorder import hls_recorder as hr

    sm = SmartSessionManager(base_sessions_dir=tmp_path / "sessions")
    mgr = hr.RecordJobManager(session_manager=sm)
    mgr.drive_pool.sync_accounts([
        {"id": "acc1", "email": "acc1@gmail.com", "priority": 1, "authState": "OK", "quotaTotal": 15 * 1024**3, "quotaFree": 10 * 1024**3, "accessToken": "t1"},
    ])
    assert mgr._drive_merge_sem._value == 4

    in_flight = 0
    max_in_flight = 0
    concat_order: list[str] = []

    async def fake_discover(*args, **kwargs):
        return {
            "parts": [
                {"index": 1, "fileId": "fid_1", "fileName": "part001.mkv", "size": 100, "driveAccountId": "acc1", "driveFolderId": "fld_1"},
                {"index": 2, "fileId": "fid_2", "fileName": "part002.mkv", "size": 100, "driveAccountId": "acc1", "driveFolderId": "fld_1"},
                {"index": 3, "fileId": "fid_3", "fileName": "part003.mkv", "size": 100, "driveAccountId": "acc1", "driveFolderId": "fld_1"},
                {"index": 4, "fileId": "fid_4", "fileName": "part004.mkv", "size": 100, "driveAccountId": "acc1", "driveFolderId": "fld_1"},
            ],
            "partFolders": [(mgr.drive_pool.accounts["acc1"], "fld_1")],
            "parentRelativeDir": "CtbCap/ParallelModel",
            "primaryAccountId": "acc1",
            "primaryParentFolderId": "parent_fld",
            "folderName": "2026-12-12_ParallelModel",
        }

    async def fake_dl(part, dest, **kwargs):
        nonlocal in_flight, max_in_flight
        in_flight += 1
        max_in_flight = max(max_in_flight, in_flight)
        await asyncio.sleep(0.03)
        dest.write_bytes(part["fileName"].encode("utf-8"))
        in_flight -= 1
        return mgr.drive_pool.accounts["acc1"]

    async def fake_concat_mp4(inputs, out_path):
        concat_order.extend([p.name for p in inputs])
        out_path.write_bytes(b"merged-mp4-data" * 10)
        return out_path

    async def fake_up(sess, local_path, remote_name, target_job=None, **kwargs):
        return {"fileId": "fid_full", "size": local_path.stat().st_size, "driveAccountId": "acc1", "driveAccountEmail": "acc1@gmail.com"}

    async def fake_del(*args, **kwargs):
        return (1, 4)

    monkeypatch.setattr(mgr.drive_uploader, "discover_session_parts_across_accounts", fake_discover)
    monkeypatch.setattr(mgr, "_download_part_from_any_account", fake_dl)
    monkeypatch.setattr(hr, "async_concat_to_mp4", fake_concat_mp4)
    monkeypatch.setattr(mgr, "_upload_file_with_pool", fake_up)
    monkeypatch.setattr(mgr, "_delete_merged_part_folders_and_files", fake_del)

    job = hr.RecordJobState(
        job_id="merge_parallel",
        session_id="sess_parallel",
        username="ParallelModel",
        platform="stripchat",
        quality_label="720p",
        quality_url="",
        status="merging",
        step="phase2_queued",
    )
    asyncio.run(mgr._execute_drive_merge_job(job, {"sessionId": "sess_parallel", "deleteSourceParts": True}))

    assert job.status == "completed"
    assert max_in_flight >= 2, "Parts must download concurrently in parallel"
    assert concat_order == ["001_part001.mkv", "002_part002.mkv", "003_part003.mkv", "004_part004.mkv"]


def test_concat_to_mp4_skips_corrupt_eof_part_and_probe_rejects_broken_stub(tmp_path: Path) -> None:
    import shutil
    import subprocess
    import pytest
    from src.merger import collect_skipped_parts, concat_to_mp4, probe_media_info

    if not shutil.which("ffmpeg") or not shutil.which("ffprobe"):
        pytest.skip("ffmpeg/ffprobe required for real media container recovery test")

    valid_mkv = tmp_path / "002_valid.mkv"
    valid_mkv_2 = tmp_path / "003_valid.mkv"
    subprocess.run(
        ["ffmpeg", "-y", "-f", "lavfi", "-i", "testsrc=duration=1:size=320x240", "-c:v", "libx264", str(valid_mkv)],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    valid_mkv_2.write_bytes(valid_mkv.read_bytes())

    # Simulate an EBML-header-only broken stub that causes FFmpeg 'Error opening input: End of file'
    corrupt_eof = tmp_path / "001_sulinlin1_part001.mkv"
    corrupt_eof.write_bytes(valid_mkv.read_bytes()[:45])

    bad_info = probe_media_info(corrupt_eof)
    good_info = probe_media_info(valid_mkv)
    assert bad_info["valid"] is False
    assert good_info["valid"] is True

    out_mp4 = tmp_path / "merged_recovered.mp4"
    with collect_skipped_parts() as skipped:
        res_path = concat_to_mp4([corrupt_eof, valid_mkv, valid_mkv_2], out_mp4)

    assert res_path == out_mp4
    assert out_mp4.is_file() and out_mp4.stat().st_size > 1000
    assert len(skipped) == 1
    assert skipped[0]["fileName"] == "001_sulinlin1_part001.mkv"

    # When ALL parts are unreadable/corrupt, concat_to_mp4 must fail clearly instead of silently succeeding
    with pytest.raises(RuntimeError):
        concat_to_mp4([corrupt_eof], tmp_path / "should_fail.mp4")


def test_drive_download_rejects_html_and_truncated_responses(tmp_path: Path, monkeypatch) -> None:
    import httpx
    import pytest
    import respx
    from src.providers.drive_uploader import DriveAccount, DriveUploader

    async def fast_sleep(_sec):
        return None

    monkeypatch.setattr(asyncio, "sleep", fast_sleep)

    async def run_html_and_trunc():
        uploader = DriveUploader()
        acc = DriveAccount(id="acc1", email="test@gmail.com", authMode="oauth", accessToken="tok_123")
        try:
            dest_html = tmp_path / "part001.mkv"
            with respx.mock(assert_all_called=True) as mock_http:
                mock_http.get("https://www.googleapis.com/drive/v3/files/fid_html").mock(
                    return_value=httpx.Response(200, headers={"content-type": "text/html"}, text="<html>Sign in</html>")
                )
                with pytest.raises(RuntimeError, match="non-media"):
                    await uploader.download_file(acc, "fid_html", dest_html)
            assert not dest_html.exists()

            dest_trunc = tmp_path / "part002.mkv"
            with respx.mock(assert_all_called=True) as mock_http:
                mock_http.get("https://www.googleapis.com/drive/v3/files/fid_trunc").mock(
                    return_value=httpx.Response(200, headers={"content-type": "video/x-matroska", "content-length": "5000"}, content=b"short")
                )
                with pytest.raises(RuntimeError, match="truncated"):
                    await uploader.download_file(acc, "fid_trunc", dest_trunc)
            assert not dest_trunc.exists()
        finally:
            await uploader.close()

    asyncio.run(run_html_and_trunc())


def test_cleanup_guard_preserves_drive_sources_if_sizable_part_was_skipped(tmp_path: Path, monkeypatch) -> None:
    from src.merger import _record_skipped_part
    from src.recorder import hls_recorder as hr

    sm = SmartSessionManager(base_sessions_dir=tmp_path / "sessions")
    mgr = hr.RecordJobManager(session_manager=sm)
    mgr.drive_pool.sync_accounts([
        {"id": "acc1", "email": "acc1@gmail.com", "priority": 1, "authState": "OK", "quotaTotal": 15 * 1024**3, "quotaFree": 10 * 1024**3, "accessToken": "t1"},
    ])

    delete_calls = []

    async def fake_discover(*args, **kwargs):
        return {
            "parts": [
                {"index": 1, "fileId": "fid_1", "fileName": "part001.mkv", "size": 6_000_000, "driveAccountId": "acc1", "driveFolderId": "fld_1"},
                {"index": 2, "fileId": "fid_2", "fileName": "part002.mkv", "size": 6_000_000, "driveAccountId": "acc1", "driveFolderId": "fld_1"},
            ],
            "partFolders": [(mgr.drive_pool.accounts["acc1"], "fld_1")],
            "parentRelativeDir": "CtbCap/Model",
            "primaryAccountId": "acc1",
            "primaryParentFolderId": "parent_fld",
            "folderName": "2026-12-12_Model",
        }

    async def fake_dl(part, dest, **kwargs):
        dest.write_bytes(b"v" * 6_000_000 if part["fileName"] == "part001.mkv" else b"good-video")
        return mgr.drive_pool.accounts["acc1"]

    async def fake_concat_mp4(inputs, out_path):
        _record_skipped_part(inputs[0], "corrupt mid-file")
        out_path.write_bytes(b"partial-mp4" * 500)
        return out_path

    async def fake_up(sess, local_path, remote_name, target_job=None, **kwargs):
        return {"fileId": "fid_full", "size": local_path.stat().st_size, "driveAccountId": "acc1", "driveAccountEmail": "acc1@gmail.com"}

    async def spy_del(*args, **kwargs):
        delete_calls.append(args)
        return (1, 2)

    monkeypatch.setattr(mgr.drive_uploader, "discover_session_parts_across_accounts", fake_discover)
    monkeypatch.setattr(mgr, "_download_part_from_any_account", fake_dl)
    monkeypatch.setattr(hr, "async_concat_to_mp4", fake_concat_mp4)
    monkeypatch.setattr(mgr, "_upload_file_with_pool", fake_up)
    monkeypatch.setattr(mgr, "_delete_merged_part_folders_and_files", spy_del)

    job = hr.RecordJobState(
        job_id="merge_guard",
        session_id="sess_guard",
        username="Model",
        platform="stripchat",
        quality_label="720p",
        quality_url="",
        status="merging",
        step="phase2_queued",
    )
    asyncio.run(mgr._execute_drive_merge_job(job, {"sessionId": "sess_guard", "deleteSourceParts": True}))

    assert job.status == "completed"
    assert delete_calls == [], "Must preserve Drive source parts when a >=5MB part was skipped during merge"
    assert any("Cleanup Guard" in lg for lg in job.logs)


def test_drive_uploader_uses_dedicated_io_executor_when_default_pool_saturated(tmp_path: Path, monkeypatch):
    import concurrent.futures
    import httpx
    from src.providers.drive_uploader import DriveAccount, DriveUploader

    async def scenario():
        loop = asyncio.get_running_loop()
        # Saturate a tiny default executor (simulating blocked threads elsewhere)
        tiny_default = concurrent.futures.ThreadPoolExecutor(max_workers=2)
        loop.set_default_executor(tiny_default)
        gate = threading.Event()
        try:
            f1 = loop.run_in_executor(None, gate.wait, 5.0)
            f2 = loop.run_in_executor(None, gate.wait, 5.0)

            sample = tmp_path / "chunk_test.mkv"
            sample.write_bytes(b"A" * (6 * 1024 * 1024))

            uploader = DriveUploader()
            acc = DriveAccount(id="acc1", email="a@gmail.com", authMode="oauth", accessToken="tok-1")

            async def fake_ensure_folder(*args, **kwargs):
                return "fld_123"

            async def fake_oauth_req(*args, **kwargs):
                return httpx.Response(200, headers={"Location": "https://upload.example/sess1"})

            async def fake_put(url, **kwargs):
                return httpx.Response(200, json={"id": "file_ok_1", "name": sample.name, "size": str(sample.stat().st_size)})

            monkeypatch.setattr(uploader, "ensure_folder_path", fake_ensure_folder)
            monkeypatch.setattr(uploader, "_oauth_request", fake_oauth_req)
            monkeypatch.setattr(uploader._client, "put", fake_put)

            res = await asyncio.wait_for(
                uploader.upload_file(acc, sample, "CtbCap/Test"),
                timeout=2.0,
            )
            assert res["fileId"] == "file_ok_1"
            await uploader.close()
            gate.set()
            await asyncio.gather(f1, f2)
        finally:
            gate.set()
            tiny_default.shutdown(wait=False)

    import threading
    asyncio.run(scenario())


def test_drive_uploader_oauth_probe_200_and_web_308_stall_guard(tmp_path: Path, monkeypatch):
    import httpx
    from src.providers.drive_uploader import DriveAccount, DriveUploader

    async def scenario():
        sample = tmp_path / "part_probe.mkv"
        sample.write_bytes(b"B" * (6 * 1024 * 1024))
        uploader = DriveUploader()
        try:
            # 1. OAuth PUT times out on final chunk, probe returns 200 with created file JSON -> must succeed!
            acc = DriveAccount(id="acc1", email="a@gmail.com", authMode="oauth", accessToken="tok-1")
            monkeypatch.setattr(uploader, "ensure_folder_path", lambda *a, **kw: asyncio.sleep(0, result="fld_1"))

            async def fake_oauth_req(*args, **kwargs):
                return httpx.Response(200, headers={"Location": "https://upload.example/sess_probe"})

            put_calls = {"n": 0}

            async def fake_put(url, headers=None, **kwargs):
                put_calls["n"] += 1
                cr = (headers or {}).get("Content-Range") or ""
                if cr.startswith("bytes */"):
                    return httpx.Response(200, json={"id": "fid_probed_ok", "name": sample.name, "size": str(sample.stat().st_size)})
                raise httpx.ReadTimeout("simulated timeout after server received final chunk")

            monkeypatch.setattr(uploader, "_oauth_request", fake_oauth_req)
            monkeypatch.setattr(uploader._client, "put", fake_put)

            res = await uploader.upload_file(acc, sample, "CtbCap/Test")
            assert res["fileId"] == "fid_probed_ok"

            # 2. Web-session 308 returning non-advancing Range must abort instead of spinning infinitely
            web_acc = DriveAccount(id="web1", email="w@gmail.com", authMode="web_session", cookies={"SAPISID": "s"})

            async def fake_web_post(*args, **kwargs):
                return httpx.Response(200, headers={"Location": "https://upload.example/web_sess"})

            async def fake_web_put(*args, **kwargs):
                return httpx.Response(308, headers={"Range": "bytes=0-1023"})

            orig_sleep = asyncio.sleep

            async def fast_sleep(*_a, **_kw):
                await orig_sleep(0)

            monkeypatch.setattr(uploader._client, "post", fake_web_post)
            monkeypatch.setattr(uploader._client, "put", fake_web_put)
            monkeypatch.setattr(asyncio, "sleep", fast_sleep)

            try:
                await uploader._web_upload_file(web_acc, sample, "fld_1", sample.name, "video/x-matroska", sample.stat().st_size, None)
                assert False, "Expected RuntimeError on stalled 308 web upload"
            except RuntimeError as exc:
                assert "stalled" in str(exc).lower()
        finally:
            await uploader.close()

    asyncio.run(scenario())


def test_ffmpeg_stderr_drain_does_not_hold_default_executor_and_wait_is_nonblocking(tmp_path: Path, monkeypatch):
    import concurrent.futures
    import os
    import time as _time
    import src.recorder.hls_recorder as hr

    async def scenario():
        loop = asyncio.get_running_loop()
        tiny_default = concurrent.futures.ThreadPoolExecutor(max_workers=1)
        loop.set_default_executor(tiny_default)
        try:
            sm = SmartSessionManager(base_sessions_dir=tmp_path / "sessions")
            mgr = hr.RecordJobManager(session_manager=sm)

            r_fd, w_fd = os.pipe()
            r_stream = os.fdopen(r_fd, "r", encoding="utf-8", errors="ignore")
            w_stream = os.fdopen(w_fd, "w", encoding="utf-8")

            class SlowExitPopen:
                def __init__(self, cmd, **kwargs):
                    self.raw_pattern = Path(cmd[-1])
                    self.raw_dir = self.raw_pattern.parent
                    self.prefix = self.raw_pattern.name.replace("%03d.mkv", "")
                    self.stderr = r_stream
                    self.terminated = False
                    self.polls = 0
                    (self.raw_dir / f"{self.prefix}001.mkv").write_bytes(b"v" * 2048)

                def poll(self):
                    if self.terminated:
                        return 0
                    self.polls += 1
                    if self.polls >= 2:
                        self.terminated = True
                        return 0
                    return None

                def terminate(self):
                    self.terminated = True

                def wait(self):
                    _time.sleep(0.05)
                    try:
                        w_stream.close()
                    except Exception:
                        pass
                    return 0

            monkeypatch.setattr(hr.subprocess, "Popen", SlowExitPopen)
            monkeypatch.setattr(hr, "probe_media_info", lambda p: {"valid": True, "duration": 200.0, "size": p.stat().st_size, "signature": "h264"})

            uploaded_seen = []

            async def fake_up(*args, **kwargs):
                uploaded_seen.append(True)
                return {"fileId": "fid_1", "size": 2048, "driveAccountId": "acc1", "driveAccountEmail": "a@gmail.com"}

            mgr.drive_pool.sync_accounts([{"id": "acc1", "email": "a@gmail.com", "priority": 1, "authState": "OK", "accessToken": "t"}])
            monkeypatch.setattr(mgr, "_upload_file_with_pool", fake_up)

            job = mgr.start_record({
                "username": "ModelPoolFree",
                "platform": "stripchat",
                "qualityUrl": "https://cdn.example/live.m3u8",
                "qualityLabel": "1080p",
            })

            # While FakePopen is running with open stderr pipe, default executor (1 thread) MUST still be completely free!
            await asyncio.sleep(0.15)
            probe_val = await asyncio.wait_for(asyncio.to_thread(lambda: "executor-free"), timeout=1.0)
            assert probe_val == "executor-free"

            mgr.stop_record(job.job_id, finalize=False)
            await asyncio.wait_for(mgr._tasks[job.job_id], timeout=5.0)
            try:
                w_stream.close()
            except Exception:
                pass
            assert len(uploaded_seen) >= 1
        finally:
            tiny_default.shutdown(wait=False)

    asyncio.run(scenario())


def test_finalize_session_skips_manifest_upload_when_no_parts_on_drive(tmp_path: Path, monkeypatch) -> None:
    import src.recorder.hls_recorder as hr

    sm = SmartSessionManager(base_sessions_dir=tmp_path / "sessions")
    mgr = hr.RecordJobManager(session_manager=sm)
    mgr.drive_pool.sync_accounts([
        {"id": "acc1", "email": "acc1@gmail.com", "priority": 1, "authState": "OK", "quotaTotal": 15 * 1024**3, "quotaFree": 10 * 1024**3, "accessToken": "t1"},
    ])
    sess, _ = sm.resolve_or_create_session("stripchat", "EmptyModel", quality_label="1080p")
    sess.status = "grace_period"
    sess.uploaded_parts = []
    sess.merged_full_file = None
    sm.save_session(sess)

    upload_calls = []

    async def spy_upload(*args, **kwargs):
        upload_calls.append(args)
        return {"fileId": "should_not_exist"}

    monkeypatch.setattr(mgr.drive_uploader, "upload_file", spy_upload)
    res = asyncio.run(mgr.finalize_session(sess.session_id))
    assert res["ok"] is True
    assert upload_calls == [], "Must NOT create Drive folder / upload _session_manifest.json when 0 video parts exist on Drive"


def test_drive_merge_prunes_deleted_or_trashed_manifest_parts_and_merges_gapped_parts(tmp_path: Path, monkeypatch) -> None:
    """
    When _session_manifest.json lists parts 1..5, and the user deleted/trashed parts 2, 4, 5 on Google Drive
    (leaving a non-consecutive gap: part001 and part003), merge must:
      1. Never download trashed/deleted parts 2, 4, 5 (even if Drive alt=media could still serve trashed files).
      2. Never fail with HTTP 404 for permanently deleted parts.
      3. Concatenate remaining [part001, part003] in strict chronological order and clean up the part folder.
    """
    from src.providers.drive_uploader import DrivePartMissingError
    from src.recorder import hls_recorder as hr

    mgr = hr.RecordJobManager(session_manager=SmartSessionManager(base_sessions_dir=tmp_path / "sessions"))
    mgr.drive_pool.sync_accounts([
        {"id": "acc1", "email": "acc1@gmail.com", "priority": 1, "authState": "OK", "quotaTotal": 15 * 1024**3, "quotaFree": 10 * 1024**3, "accessToken": "t1"},
    ])

    part_rel_dir = "CtbCap_Recordings/Embes-Damdang/2026-12-15_21-26_Stripchat_f0702d"

    async def fake_find_all_folders(acc, rel_dir, root_id="root"):
        return ["fld_parts_f0702d"] if rel_dir == part_rel_dir else []

    async def fake_get_parents(acc, fid):
        return ["fld_parent_embes"] if fid == "fld_parts_f0702d" else []

    async def fake_list_in_folder(acc, folder_id):
        # Live non-trashed Drive folder only has part001 and part003 (user deleted bad intro parts 002, 004, 005!)
        if folder_id == "fld_parts_f0702d":
            return [
                {"id": "fid_1", "name": "Embes_1080p_part001.mkv", "size": 5000, "mimeType": "video/x-matroska"},
                {"id": "fid_3", "name": "Embes_1080p_part003.mkv", "size": 6000, "mimeType": "video/x-matroska"},
                {"id": "fid_m", "name": "_session_manifest.json", "size": 450, "mimeType": "application/json"},
            ]
        return []

    downloaded_ids: list[str] = []
    concat_input_names: list[str] = []

    async def fake_download(acc, fid, dest, *, progress_cb=None):
        if fid in {"fid_2", "fid_4", "fid_5"}:
            raise AssertionError(f"Must NOT attempt to download deleted/trashed manifest part {fid}!")
        downloaded_ids.append(fid)
        dest.write_bytes(f"data-{fid}".encode("utf-8"))
        return dest

    async def fake_concat_mp4(inputs, out_path):
        concat_input_names.extend([p.name for p in inputs])
        out_path.write_bytes(b"merged-healthy-parts-mp4" * 300)
        return out_path

    async def fake_upload(acc, local_path, rel_dir, *, remote_name=None, replace_existing=False, target_folder_id="", progress_cb=None):
        name = remote_name or local_path.name
        return {
            "fileId": f"drv_{name}",
            "name": name,
            "size": local_path.stat().st_size,
            "driveFolderId": target_folder_id or "fld_parent_embes",
            "webViewLink": "https://drive.google.com/drive/folders/fld_parent_embes",
            "driveAccountId": acc.id,
            "driveAccountEmail": acc.email,
        }

    deleted_drive_ids: list[str] = []

    async def fake_delete(acc, fid):
        deleted_drive_ids.append(fid)
        return True

    monkeypatch.setattr(mgr.drive_uploader, "find_all_existing_folder_paths", fake_find_all_folders)
    monkeypatch.setattr(mgr.drive_uploader, "get_file_parents", fake_get_parents)
    monkeypatch.setattr(mgr.drive_uploader, "list_files_in_folder", fake_list_in_folder)
    monkeypatch.setattr(mgr.drive_uploader, "find_file_across_accounts", lambda *_a, **_kw: asyncio.sleep(0, result=None))
    monkeypatch.setattr(mgr.drive_uploader, "download_file", fake_download)
    monkeypatch.setattr(hr, "async_concat_to_mp4", fake_concat_mp4)
    monkeypatch.setattr(mgr.drive_uploader, "upload_file", fake_upload)
    monkeypatch.setattr(mgr.drive_uploader, "delete_file", fake_delete)

    async def run_gapped_merge():
        # Stale manifest payload still claims all 5 parts exist!
        stale_manifest_parts = [
            {"index": i, "fileName": f"Embes_1080p_part{i:03d}.mkv", "fileId": f"fid_{i}", "size": 5000, "driveFolderId": "fld_parts_f0702d", "driveAccountId": "acc1"}
            for i in range(1, 6)
        ]
        job = mgr.start_drive_merge({
            "sessionId": "Embes_gapped_sess",
            "username": "Embes-Damdang",
            "platform": "stripchat",
            "folderName": "2026-12-15_21-26_Stripchat_f0702d",
            "driveRelativeDir": part_rel_dir,
            "qualityLabel": "1080p",
            "deleteSourceParts": True,
            "parts": stale_manifest_parts,
        })
        await mgr._tasks[job.job_id]
        return job

    job = asyncio.run(run_gapped_merge())
    assert job.status == "completed"
    assert downloaded_ids == ["fid_1", "fid_3"]
    assert len(concat_input_names) == 2
    assert "part001" in concat_input_names[0] and "part003" in concat_input_names[1]
    assert any("3 part trong manifest đã bị xóa" in ln for ln in job.logs)
    assert "fld_parts_f0702d" in deleted_drive_ids

    # Also test mid-download 404 race condition (part deleted right after folder scan) -> skipped cleanly without crashing!
    downloaded_race: list[str] = []

    async def fake_list_race(acc, folder_id):
        return [
            {"id": "r_1", "name": "Embes_part001.mkv", "size": 5000, "mimeType": "video/x-matroska"},
            {"id": "r_2_deleted_midway", "name": "Embes_part002.mkv", "size": 5000, "mimeType": "video/x-matroska"},
            {"id": "r_3", "name": "Embes_part003.mkv", "size": 5000, "mimeType": "video/x-matroska"},
        ]

    async def fake_download_race(acc, fid, dest, *, progress_cb=None):
        if fid == "r_2_deleted_midway":
            raise DrivePartMissingError(fid, "Drive download HTTP 404: File not found")
        downloaded_race.append(fid)
        dest.write_bytes(b"ok-video-data" * 50)
        return dest

    monkeypatch.setattr(mgr.drive_uploader, "list_files_in_folder", fake_list_race)
    monkeypatch.setattr(mgr.drive_uploader, "download_file", fake_download_race)

    async def run_race_merge():
        job2 = mgr.start_drive_merge({
            "sessionId": "Embes_race_404",
            "username": "Embes-Damdang",
            "platform": "stripchat",
            "folderName": "2026-12-15_21-26_Stripchat_f0702d",
            "driveRelativeDir": part_rel_dir,
            "deleteSourceParts": True,
            "parts": [],
        })
        await mgr._tasks[job2.job_id]
        return job2

    job2 = asyncio.run(run_race_merge())
    assert job2.status == "completed"
    assert sorted(downloaded_race) == ["r_1", "r_3"]
    assert any("404 / đã xóa" in ln for ln in job2.logs)


def test_concat_to_mp4_emits_realtime_ffmpeg_progress(tmp_path: Path) -> None:
    import shutil
    import subprocess
    import pytest
    from src.merger import concat_to_mp4, merge_progress_callback

    if not shutil.which("ffmpeg"):
        pytest.skip("ffmpeg required for live progress test")

    p1 = tmp_path / "p1.mkv"
    p2 = tmp_path / "p2.mkv"
    subprocess.run(
        [
            "ffmpeg", "-y",
            "-f", "lavfi", "-i", "testsrc=duration=2:size=320x240:rate=15",
            "-f", "lavfi", "-i", "anullsrc=r=48000:cl=stereo",
            "-t", "2", "-c:v", "libx264", "-preset", "ultrafast", "-c:a", "aac",
            str(p1),
        ],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    p2.write_bytes(p1.read_bytes())

    events: list[dict] = []
    out_mp4 = tmp_path / "out_prog.mp4"
    with merge_progress_callback(lambda info: events.append(dict(info))):
        res = concat_to_mp4([p1, p2], out_mp4)

    assert res == out_mp4
    assert out_mp4.is_file() and out_mp4.stat().st_size > 1000
    assert len(events) >= 2
    assert events[0]["fraction"] <= events[-1]["fraction"]
    assert any("Đang kiểm tra" in e["stageLabel"] or "Đang ghép" in e["stageLabel"] or "faststart" in e["stageLabel"] for e in events)


def test_uniform_video_mixed_audio_merges_via_zero_reencode_audio_backfill(tmp_path: Path, monkeypatch) -> None:
    import shutil
    import subprocess
    import pytest
    import src.merger as merger_mod
    from src.providers.drive_uploader import _pick_upload_chunk_size

    assert _pick_upload_chunk_size(20 * 1024 * 1024) == 8 * 1024 * 1024
    assert _pick_upload_chunk_size(250 * 1024 * 1024) == 16 * 1024 * 1024
    assert _pick_upload_chunk_size(3 * 1024 * 1024 * 1024) == 32 * 1024 * 1024

    if not shutil.which("ffmpeg") or not shutil.which("ffprobe"):
        pytest.skip("ffmpeg and ffprobe required")

    # Part 1: video-only (no audio stream, e.g. muted mic / silent intro), Parts 2 & 3: video + AAC audio at same 320x240
    p1_silent = tmp_path / "p1_silent.mkv"
    p2_audio = tmp_path / "p2_audio.mkv"
    p3_audio = tmp_path / "p3_audio.mkv"
    subprocess.run(
        [
            "ffmpeg", "-y",
            "-f", "lavfi", "-i", "testsrc=duration=1.5:size=320x240:rate=15",
            "-t", "1.5", "-c:v", "libx264", "-preset", "ultrafast",
            str(p1_silent),
        ],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    subprocess.run(
        [
            "ffmpeg", "-y",
            "-f", "lavfi", "-i", "testsrc=duration=1.5:size=320x240:rate=15",
            "-f", "lavfi", "-i", "anullsrc=r=48000:cl=stereo",
            "-t", "1.5", "-c:v", "libx264", "-preset", "ultrafast", "-c:a", "aac",
            str(p2_audio),
        ],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    p3_audio.write_bytes(p2_audio.read_bytes())

    normalize_called = []
    orig_norm = merger_mod._normalize_parts_and_concat_mp4

    def spy_norm(*args, **kwargs):
        normalize_called.append(True)
        return orig_norm(*args, **kwargs)

    monkeypatch.setattr(merger_mod, "_normalize_parts_and_concat_mp4", spy_norm)

    out_mp4 = tmp_path / "fast_audio_backfill.mp4"
    res = merger_mod.concat_to_mp4([p1_silent, p2_audio, p3_audio], out_mp4)
    assert res == out_mp4
    assert out_mp4.is_file() and out_mp4.stat().st_size > 1000
    assert normalize_called == [], "Must NOT trigger full libx264 video re-encode when video resolution/codec is uniform!"
    probed = merger_mod._probe_stream_details(out_mp4)
    assert probed["has_video"] is True
    assert probed["has_audio"] is True
    assert probed["duration"] >= 4.0


def test_drive_merge_pipelines_parallel_download_upload_with_single_ffmpeg_slot(tmp_path: Path, monkeypatch) -> None:
    from src.recorder import hls_recorder as hr

    mgr = hr.RecordJobManager(session_manager=SmartSessionManager(base_sessions_dir=tmp_path / "sessions"))
    mgr.drive_pool.sync_accounts([
        {"id": "acc1", "email": "acc1@gmail.com", "priority": 1, "authState": "OK", "quotaTotal": 50 * 1024**3, "quotaFree": 40 * 1024**3, "accessToken": "t1"},
    ])

    active_dl = 0
    max_dl = 0
    active_ff = 0
    max_ff = 0
    active_up = 0
    max_up = 0
    queued_labels: list[str] = []

    async def fake_notify(ev_type: str, data: dict) -> None:
        delta = data.get("delta") or data.get("job") or {}
        lbl = str(delta.get("stageLabel") or "")
        if "xếp hàng chờ tới lượt FFmpeg" in lbl:
            queued_labels.append(lbl)

    mgr.notify_cb = fake_notify

    async def fake_discover(_pool, *, drive_relative_dir="", folder_name="", username="", known_parts=None, known_folders_by_account=None):
        return {
            "parts": list(known_parts or []),
            "missingManifestParts": [],
            "partFolders": [],
            "parentRelativeDir": f"CtbCap_Recordings/{username}",
            "primaryAccountId": "acc1",
            "primaryParentFolderId": "fld_parent",
            "folderName": folder_name,
        }

    async def fake_dl(part, dest, *, preferred_acc_id="", progress_cb=None):
        nonlocal active_dl, max_dl
        active_dl += 1
        max_dl = max(max_dl, active_dl)
        await asyncio.sleep(0.04)
        dest.write_bytes(b"part-bytes" * 20)
        active_dl -= 1
        return mgr.drive_pool.accounts["acc1"]

    async def fake_concat_mp4(inputs, out_path):
        nonlocal active_ff, max_ff
        active_ff += 1
        max_ff = max(max_ff, active_ff)
        await asyncio.sleep(0.08)
        out_path.write_bytes(b"merged-mp4-bytes" * 40)
        active_ff -= 1
        return out_path

    async def fake_up(sess, local_path, remote_name, job, *, replace_existing=False, preferred_folder_id="", progress_cb=None):
        nonlocal active_up, max_up
        active_up += 1
        max_up = max(max_up, active_up)
        await asyncio.sleep(0.12)
        active_up -= 1
        return {
            "fileId": f"fid_{remote_name}",
            "name": remote_name,
            "size": local_path.stat().st_size,
            "driveFolderId": "fld_parent",
            "driveAccountId": "acc1",
            "driveAccountEmail": "acc1@gmail.com",
        }

    monkeypatch.setattr(mgr.drive_uploader, "discover_session_parts_across_accounts", fake_discover)
    monkeypatch.setattr(mgr, "_download_part_from_any_account", fake_dl)
    monkeypatch.setattr(hr, "async_concat_to_mp4", fake_concat_mp4)
    monkeypatch.setattr(mgr, "_upload_file_with_pool", fake_up)

    async def run_pipeline():
        jobs = [
            mgr.start_drive_merge({
                "sessionId": f"sess_pipe_{i}",
                "username": f"Model_{i}",
                "folderName": f"2026-12-16_Model_{i}",
                "deleteSourceParts": False,
                "parts": [{"index": 1, "fileId": f"p_{i}_1", "fileName": "part001.mkv", "size": 200}],
            })
            for i in range(3)
        ]
        await asyncio.gather(*(mgr._tasks[j.job_id] for j in jobs))
        return jobs

    done_jobs = asyncio.run(run_pipeline())
    assert all(j.status == "completed" for j in done_jobs)
    assert max_dl >= 2, "Downloads across files must run in parallel"
    assert max_ff == 1, "FFmpeg merge MUST process strictly 1 file at a time per server"
    assert max_up >= 2, "Uploads must run in parallel while subsequent files finish FFmpeg"
    assert len(queued_labels) >= 1, "Queued files waiting for the single FFmpeg slot must emit clear queue status"


def test_drive_merge_uploads_to_highest_priority_account_even_when_parts_on_other_drives(tmp_path: Path, monkeypatch) -> None:
    """
    When parts are stored across older Google Drive accounts (acc_gd1, acc_gd2),
    and the user's highest-priority account is now TeraBox (priority=1),
    merging must still merge the old parts and upload the merged video to TeraBox (#1).
    """
    from src.recorder import hls_recorder as hr

    sm = SmartSessionManager(base_sessions_dir=tmp_path / "sessions")
    mgr = hr.RecordJobManager(session_manager=sm)
    mgr.drive_pool.sync_accounts([
        {"id": "acc_tb", "email": "tb@terabox.com", "provider": "terabox", "priority": 1, "authState": "OK", "quotaTotal": 1024 * 1024**3, "quotaFree": 900 * 1024**3, "cookies": {"ndus": "fake"}},
        {"id": "acc_gd1", "email": "gd1@gmail.com", "provider": "drive", "priority": 2, "authState": "OK", "quotaTotal": 15 * 1024**3, "quotaFree": 10 * 1024**3, "accessToken": "t1"},
        {"id": "acc_gd2", "email": "gd2@gmail.com", "provider": "drive", "priority": 3, "authState": "OK", "quotaTotal": 15 * 1024**3, "quotaFree": 10 * 1024**3, "accessToken": "t2"},
    ])

    async def fake_discover(pool, *, drive_relative_dir="", folder_name="", username="", known_parts=None, known_folders_by_account=None):
        return {
            "parts": [
                {"index": 1, "fileName": "part001.mkv", "fileId": "p1", "size": 500, "driveFolderId": "fld_1", "driveAccountId": "acc_gd1"},
                {"index": 2, "fileName": "part002.mkv", "fileId": "p2", "size": 500, "driveFolderId": "fld_2", "driveAccountId": "acc_gd2"},
            ],
            "missingManifestParts": [],
            "partFolders": [(pool.accounts["acc_gd1"], "fld_1"), (pool.accounts["acc_gd2"], "fld_2")],
            "primaryAccountId": "acc_gd1",
            "primaryParentFolderId": "fld_parent_gd1",
            "parentRelativeDir": "CtbCap_Recordings/Bellacle",
            "folderName": "2026-12-24_17-00_Stripchat_abc123",
        }

    async def fake_dl(part_item, dest, *, preferred_acc_id="", progress_cb=None):
        dest.write_bytes(b"part-bytes" * 50)
        return mgr.drive_pool.accounts[part_item["driveAccountId"]]

    async def fake_concat_mp4(inputs, out_path):
        out_path.write_bytes(b"merged-mp4-bytes" * 500)
        return out_path

    uploaded_to: list[tuple[str, str, str]] = []

    async def fake_upload(acc, local_path, rel_dir, *, remote_name=None, replace_existing=False, target_folder_id="", progress_cb=None):
        uploaded_to.append((acc.id, rel_dir, target_folder_id))
        return {
            "fileId": "tb_full_mp4",
            "name": remote_name or local_path.name,
            "size": local_path.stat().st_size,
            "driveFolderId": "/CtbCap_Recordings/Bellacle",
            "driveAccountId": acc.id,
            "driveAccountEmail": acc.email,
        }

    deleted_folders: list[tuple[str, str]] = []

    async def fake_delete_tree(acc, fid):
        deleted_folders.append((acc.id, fid))
        return True

    monkeypatch.setattr(mgr.drive_uploader, "discover_session_parts_across_accounts", fake_discover)
    monkeypatch.setattr(mgr, "_download_part_from_any_account", fake_dl)
    monkeypatch.setattr(hr, "async_concat_to_mp4", fake_concat_mp4)
    monkeypatch.setattr(mgr.drive_uploader, "upload_file", fake_upload)
    monkeypatch.setattr(mgr.drive_uploader, "delete_folder_tree", fake_delete_tree)
    monkeypatch.setattr(mgr.drive_uploader, "delete_file", lambda acc, fid: asyncio.sleep(0, result=True))

    async def run_merge():
        job = mgr.start_drive_merge({
            "sessionId": "sess_tb_prio",
            "username": "Bellacle",
            "folderName": "2026-12-24_17-00_Stripchat_abc123",
            "deleteSourceParts": True,
            "parts": [{"index": 1, "fileId": "p1", "fileName": "part001.mkv", "size": 500, "driveAccountId": "acc_gd1"}],
        })
        await mgr._tasks[job.job_id]
        return job

    done_job = asyncio.run(run_merge())
    assert done_job.status == "completed"
    assert uploaded_to == [("acc_tb", "CtbCap_Recordings/Bellacle", "")]
    assert ("acc_gd1", "fld_1") in deleted_folders
    assert ("acc_gd2", "fld_2") in deleted_folders


def test_terabox_superfile2_403_switches_upload_host_immediately(tmp_path: Path, monkeypatch) -> None:
    """
    When the first locateupload host (e.g. c2-jp.terabox.com) returns 403 Forbidden on superfile2,
    TeraboxUploader must immediately switch to the next upload host instead of retrying 403 15 times
    on the same blocked host.
    """
    import time
    import httpx
    from src.providers.terabox_uploader import TeraboxUploader
    from src.providers.drive_uploader import DriveAccount

    sample = tmp_path / "sample.mkv"
    sample.write_bytes(b"hello-terabox" * 100)

    acc = DriveAccount(
        id="tb1",
        email="tb@terabox.com",
        provider="terabox",
        authMode="cookie",
        cookies={"ndus": "fake_ndus"},
        regionHost="https://www.terabox.com",
        jstoken="fake_js",
    )

    uploader = TeraboxUploader()
    uploader._folder_cache.add("tb1:/CtbCap_Recordings/Bellacle")
    superfile_hosts_called: list[str] = []

    class FakeResp:
        def __init__(self, status_code: int, json_data: dict | None = None, url: str = "https://example.com"):
            self.status_code = status_code
            self._json = json_data or {}
            self.text = ""
            self.request = httpx.Request("POST", url)

        def json(self):
            return self._json

        def raise_for_status(self):
            if self.status_code >= 400:
                raise httpx.HTTPStatusError(f"Client error '{self.status_code}'", request=self.request, response=self)

    class FakeAsyncClient:
        def __init__(self, *args, **kwargs):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return False

        async def get(self, url, **kwargs):
            if (kwargs.get("params") or {}).get("method") == "locateupload":
                return FakeResp(200, {"host": "c2-jp.terabox.com", "server": ["https://c2-jp.terabox.com", "https://dm1-cdata.terabox.com"]}, url=url)
            return FakeResp(200, {}, url=url)

        async def post(self, url, **kwargs):
            if "/api/precreate" in url:
                return FakeResp(200, {"errno": 0, "uploadid": "P1-FAKE-UPLOAD-ID"}, url=url)
            if "/rest/2.0/pcs/superfile2" in url:
                superfile_hosts_called.append(url.split("/rest/")[0])
                if "c2-jp.terabox.com" in url:
                    return FakeResp(403, {}, url=url)
                return FakeResp(200, {"errno": 0, "md5": "abc"}, url=url)
            if "/api/create" in url:
                return FakeResp(200, {"errno": 0, "fs_id": 123}, url=url)
            return FakeResp(200, {}, url=url)

    monkeypatch.setattr(httpx, "AsyncClient", FakeAsyncClient)

    res = asyncio.run(uploader.upload_file(acc, sample, "CtbCap_Recordings/Bellacle"))
    assert res["provider"] == "terabox"
    assert superfile_hosts_called == ["https://c2-jp.terabox.com", "https://dm1-cdata.terabox.com"]


def test_terabox_adaptive_part_size_keeps_large_files_under_1024_parts() -> None:
    from src.providers.terabox_uploader import _pick_terabox_part_size, MAX_TERABOX_PARTS

    assert _pick_terabox_part_size(500 * 1024 * 1024) == 4 * 1024 * 1024
    assert _pick_terabox_part_size(4 * 1024**3) == 4 * 1024 * 1024
    ps_12gb = _pick_terabox_part_size(12 * 1024**3)
    assert ps_12gb == 16 * 1024 * 1024
    assert (12 * 1024**3 + ps_12gb - 1) // ps_12gb <= MAX_TERABOX_PARTS
    ps_24gb = _pick_terabox_part_size(24 * 1024**3)
    assert ps_24gb == 32 * 1024 * 1024
    assert (24 * 1024**3 + ps_24gb - 1) // ps_24gb <= MAX_TERABOX_PARTS


def test_terabox_errno_58_vip_limit_fails_over_to_next_account(tmp_path: Path) -> None:
    from src.providers.drive_uploader import DriveAccount, DriveAccountPool, DriveUploader
    from src.providers.terabox_uploader import TeraboxFileSizeLimitError

    sample = tmp_path / "big_5gb.mp4"
    sample.write_bytes(b"X" * 1024)

    pool = DriveAccountPool()
    pool.sync_accounts([
        {"id": "acc_tb_free", "email": "free@terabox.com", "provider": "terabox", "priority": 1, "cookies": {"ndus": "ndus_free"}},
        {"id": "acc_gd_backup", "email": "backup@gmail.com", "provider": "drive", "priority": 2, "authMode": "oauth", "accessToken": "tok_gd"},
    ])
    tb_acc = pool.accounts["acc_tb_free"]
    uploader = DriveUploader()
    called_accounts: list[str] = []

    async def fake_upload_file(acc, local_path, drive_relative_dir, **kwargs):
        called_accounts.append(acc.id)
        if acc.id == "acc_tb_free":
            raise TeraboxFileSizeLimitError("precreate: TeraBox error errno=58 (upload single file vip limit)")
        return {"fileId": "gd_file_ok", "size": 1024, "driveAccountId": acc.id}

    # Wrap via upload_file's TeraboxFileSizeLimitError -> DriveFileSizeLimitError conversion
    orig_tb_upload = uploader._terabox.upload_file

    async def fake_tb_upload(acc, local_path, relative_dir, **kwargs):
        called_accounts.append(acc.id)
        raise TeraboxFileSizeLimitError("precreate: TeraBox error errno=58 (upload single file vip limit)")

    async def fake_gd_upload(acc, local_path, drive_relative_dir, **kwargs):
        called_accounts.append(acc.id)
        return {"fileId": "gd_file_ok", "size": 1024, "driveAccountId": acc.id}

    uploader._terabox.upload_file = fake_tb_upload  # type: ignore[method-assign]
    uploader.ensure_folder_path = lambda acc, rel: asyncio.sleep(0, result="fld_gd")  # type: ignore[assignment]
    uploader._oauth_request = lambda *a, **kw: None  # type: ignore[assignment]

    # Patch upload_file only for non-terabox so TeraboxFileSizeLimitError -> DriveFileSizeLimitError path is exercised
    orig_upload_file = uploader.upload_file

    async def patched_upload_file(acc, local_path, drive_relative_dir, **kwargs):
        if getattr(acc, "provider", "drive") == "terabox":
            return await orig_upload_file(acc, local_path, drive_relative_dir, **kwargs)
        return await fake_gd_upload(acc, local_path, drive_relative_dir, **kwargs)

    uploader.upload_file = patched_upload_file  # type: ignore[method-assign]

    res = asyncio.run(uploader.upload_with_failover(pool, sample, "CtbCap_Recordings/Test"))
    assert res["fileId"] == "gd_file_ok"
    assert called_accounts == ["acc_tb_free", "acc_gd_backup"]
    assert tb_acc.status == "OK", "errno=58 only skips this >4GB file, must not mark TeraBox account permanently quota-full"


def test_terabox_ensure_folder_path_checks_existing_and_prevents_duplicates(monkeypatch) -> None:
    """
    ensure_folder_path must list existing folders on TeraBox before calling /api/create
    and serialize concurrent calls per (parent, segment) so root/streamer folders are never duplicated.
    """
    import time
    import httpx
    from src.providers.terabox_uploader import TeraboxUploader
    from src.providers.drive_uploader import DriveAccount

    acc = DriveAccount(
        id="tb_fld",
        email="tb@terabox.com",
        provider="terabox",
        authMode="cookie",
        cookies={"ndus": "fake_ndus"},
        regionHost="https://www.terabox.com",
        jstoken="fake_js",
    )

    existing_dirs: dict[str, list[dict]] = {
        "/": [{"isdir": 1, "server_filename": "CtbCap_Recordings", "path": "/CtbCap_Recordings"}],
        "/CtbCap_Recordings": [{"isdir": 1, "server_filename": "Bellacle", "path": "/CtbCap_Recordings/Bellacle"}],
        "/CtbCap_Recordings/Bellacle": [],
    }
    created_calls: list[str] = []

    class FakeResp:
        def __init__(self, json_data: dict):
            self._json = json_data
            self.cookies = {}
            self.text = ""

        def json(self):
            return self._json

    class FakeClient:
        def __init__(self, *args, **kwargs):
            self.cookies = httpx.Cookies()
            self.is_closed = False

        async def get(self, url, **kwargs):
            if "/passport/get_info" in url:
                return FakeResp({"errno": 0, "data": {"uk": 1}})
            if "/api/list" in url:
                d = (kwargs.get("params") or {}).get("dir") or "/"
                return FakeResp({"errno": 0, "list": existing_dirs.get(d, [])})
            return FakeResp({})

        async def post(self, url, **kwargs):
            if "/api/create" in url:
                p = (kwargs.get("data") or {}).get("path", "")
                created_calls.append(p)
                parent = p.rsplit("/", 1)[0] or "/"
                leaf = p.rsplit("/", 1)[-1]
                existing_dirs.setdefault(parent, []).append({"isdir": 1, "server_filename": leaf, "path": p})
                existing_dirs.setdefault(p, [])
                return FakeResp({"errno": 0, "path": p})
            return FakeResp({})

    monkeypatch.setattr(httpx, "AsyncClient", FakeClient)
    uploader = TeraboxUploader()

    async def run_both():
        return await asyncio.gather(
            uploader.ensure_folder_path(acc, "CtbCap_Recordings/Bellacle/sess_1"),
            uploader.ensure_folder_path(acc, "CtbCap_Recordings/Sumi_y/sess_2"),
            uploader.ensure_folder_path(acc, "CtbCap_Recordings/Sumi_y/sess_3"),
        )

    p1, p2, p3 = asyncio.run(run_both())
    assert p1 == "/CtbCap_Recordings/Bellacle/sess_1"
    assert p2 == "/CtbCap_Recordings/Sumi_y/sess_2"
    assert p3 == "/CtbCap_Recordings/Sumi_y/sess_3"
    # CtbCap_Recordings and Bellacle already existed -> MUST NOT be created; Sumi_y must be created only ONCE
    assert "/CtbCap_Recordings" not in created_calls
    assert "/CtbCap_Recordings/Bellacle" not in created_calls
    assert created_calls.count("/CtbCap_Recordings/Sumi_y") == 1


def test_drain_emits_streamer_handoff_immediately_while_background_uploads_continue(tmp_path: Path, monkeypatch) -> None:
    """
    During drain/handoff, streamer_handoff must be emitted immediately when FFmpeg stops at the part boundary
    (with next_part_index reserving any queued un-uploaded parts), while background uploads continue and
    server_drained is only emitted once all background uploads complete.
    """
    from src.recorder.hls_recorder import PendingFragment, RecordJobManager, RecordJobState
    from src.session_manager import SmartSessionManager

    sess_mgr = SmartSessionManager(base_sessions_dir=tmp_path / "sessions")
    mgr = RecordJobManager(session_manager=sess_mgr)

    events: list[tuple[str, dict]] = []
    upload_started = asyncio.Event()
    allow_upload_finish = asyncio.Event()

    async def fake_notify(ev: str, payload: dict) -> None:
        events.append((ev, payload))

    mgr.notify_cb = fake_notify

    async def fake_build_and_upload(sess, grp, job=None):
        sess_mgr.allocate_part_name(sess.session_id, quality_label="1080p", ext=".mkv")
        upload_started.set()
        await allow_upload_finish.wait()

    monkeypatch.setattr(mgr, "_build_and_upload_group", fake_build_and_upload)

    async def run_test():
        sess, _ = sess_mgr.resolve_or_create_session("stripchat", "Yoyo_520")
        raw_dir = Path(sess.local_dir) / "raw"
        raw_dir.mkdir(parents=True, exist_ok=True)
        frag_path = raw_dir / "seg_0001.mkv"
        frag_path.write_bytes(b"video-bytes" * 100)

        upload_queue: asyncio.Queue[list[PendingFragment] | None] = asyncio.Queue()
        mgr._upload_queues["job_1"] = upload_queue
        unallocated_groups = 1
        upload_queue.put_nowait([PendingFragment(path=frag_path, duration=30.0, size=frag_path.stat().st_size, signature="sig")])
        upload_queue.put_nowait(None)

        async def _upload_worker():
            nonlocal unallocated_groups
            try:
                while True:
                    grp = await upload_queue.get()
                    try:
                        if grp is None:
                            return
                        unallocated_groups = max(0, unallocated_groups - 1)
                        await mgr._build_and_upload_group(sess, grp, None)
                    finally:
                        upload_queue.task_done()
            finally:
                mgr._upload_queues.pop("job_1", None)
                mgr._upload_workers.pop("job_1", None)
                if mgr.draining:
                    asyncio.create_task(mgr._check_and_emit_server_drained())

        mgr.draining = True
        mgr.replacement_room_id = "ctb-auto-3-new"
        task = asyncio.create_task(_upload_worker())
        mgr._upload_workers["job_1"] = task

        # Simulate immediate handoff while upload_task is blocked
        handoff_sess = sess.to_dict()
        handoff_sess["next_part_index"] = int(sess.next_part_index or 1) + unallocated_groups
        await mgr.notify_cb("streamer_handoff", {
            "jobId": "job_1",
            "username": "Yoyo_520",
            "replacementRoomId": "ctb-auto-3-new",
            "session": handoff_sess,
        })

        # Wait until upload starts, verify server_drained has NOT fired yet
        await upload_started.wait()
        await mgr._check_and_emit_server_drained()
        assert any(e[0] == "streamer_handoff" for e in events)
        assert not any(e[0] == "server_drained" for e in events)
        assert handoff_sess["next_part_index"] == 2

        # Now let background upload finish and verify server_drained fires
        allow_upload_finish.set()
        await task
        await asyncio.sleep(0.3)
        assert any(e[0] == "server_drained" for e in events)

    asyncio.run(run_test())


def test_terabox_commit_errno10_and_31355_switches_and_demotes_upload_host(tmp_path: Path, monkeypatch) -> None:
    """
    When commit returns errno=10 (create super file failed) or errno=31355 (pcs service failed)
    on the first upload host, TeraboxUploader must demote that host and immediately retry on
    the next upload host within the same upload_file call.
    """
    import time
    import httpx
    from src.providers.terabox_uploader import TeraboxUploader
    from src.providers.drive_uploader import DriveAccount

    sample = tmp_path / "sample_commit.mkv"
    sample.write_bytes(b"hello-terabox" * 100)

    acc = DriveAccount(
        id="tb_commit",
        email="tb@terabox.com",
        provider="terabox",
        authMode="cookie",
        cookies={"ndus": "fake_ndus"},
        regionHost="https://www.terabox.com",
        jstoken="fake_js",
    )

    uploader = TeraboxUploader()
    uploader._folder_cache.add("tb_commit:/CtbCap_Recordings/Agnelynn")
    superfile_hosts: list[str] = []

    class FakeResp:
        def __init__(self, status_code: int, json_data: dict | None = None, url: str = "https://example.com"):
            self.status_code = status_code
            self._json = json_data or {}
            self.text = ""
            self.request = httpx.Request("POST", url)

        def json(self):
            return self._json

        def raise_for_status(self):
            if self.status_code >= 400:
                raise httpx.HTTPStatusError(f"Error '{self.status_code}'", request=self.request, response=self)

    class FakeAsyncClient:
        def __init__(self, *args, **kwargs):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return False

        async def get(self, url, **kwargs):
            if (kwargs.get("params") or {}).get("method") == "locateupload":
                return FakeResp(200, {"host": "flaky-edge.terabox.com", "server": ["https://flaky-edge.terabox.com", "https://dm1-cdata.terabox.com"]}, url=url)
            return FakeResp(200, {}, url=url)

        async def post(self, url, **kwargs):
            data = kwargs.get("data") or {}
            if "/api/precreate" in url:
                idx = len(superfile_hosts)
                return FakeResp(200, {"errno": 0, "uploadid": f"UP-{idx}"}, url=url)
            if "/rest/2.0/pcs/superfile2" in url:
                superfile_hosts.append(url.split("/rest/")[0])
                return FakeResp(200, {"errno": 0, "md5": "abc"}, url=url)
            if "/api/create" in url:
                if data.get("uploadid") == "UP-0":
                    return FakeResp(200, {"errno": 10, "errmsg": "create super file failed"}, url=url)
                return FakeResp(200, {"errno": 0, "fs_id": 999}, url=url)
            return FakeResp(200, {}, url=url)

    monkeypatch.setattr(httpx, "AsyncClient", FakeAsyncClient)

    res = asyncio.run(uploader.upload_file(acc, sample, "CtbCap_Recordings/Agnelynn"))
    assert res["provider"] == "terabox"
    assert superfile_hosts == ["https://flaky-edge.terabox.com", "https://dm1-cdata.terabox.com"]
    assert uploader._locate_cache["https://www.terabox.com"][0][0] == "https://dm1-cdata.terabox.com"


def test_terabox_concurrent_reset_client_never_closes_inflight_client(tmp_path: Path, monkeypatch) -> None:
    """
    When one concurrent upload hits a network error and calls _reset_client(),
    other in-flight uploads sharing the same account must NOT get
    'Cannot send a request, as the client has been closed.'
    """
    import time
    import httpx
    from src.providers.terabox_uploader import TeraboxUploader
    from src.providers.drive_uploader import DriveAccount

    f1 = tmp_path / "f1.mkv"
    f2 = tmp_path / "f2.mkv"
    f1.write_bytes(b"a" * 2048)
    f2.write_bytes(b"b" * 2048)

    acc = DriveAccount(
        id="tb_conc",
        email="tb@terabox.com",
        provider="terabox",
        authMode="cookie",
        cookies={"ndus": "fake_ndus"},
        regionHost="https://www.terabox.com",
        jstoken="fake_js",
    )

    uploader = TeraboxUploader()
    uploader._folder_cache.add("tb_conc:/CtbCap_Recordings/S1")
    uploader._folder_cache.add("tb_conc:/CtbCap_Recordings/S2")
    uploader._locate_cache["https://www.terabox.com"] = (["https://dm1-cdata.terabox.com"], time.time() + 600)

    class FakeResp:
        def __init__(self, status_code: int, json_data: dict | None = None, url: str = "https://example.com"):
            self.status_code = status_code
            self._json = json_data or {}
            self.text = ""
            self.request = httpx.Request("POST", url)

        def json(self):
            return self._json

        def raise_for_status(self):
            if self.status_code >= 400:
                raise httpx.HTTPStatusError(f"Error '{self.status_code}'", request=self.request, response=self)

    precreate_calls = 0

    class FakeAsyncClient:
        def __init__(self, *args, **kwargs):
            self.is_closed = False
            self.cookies = httpx.Cookies()

        async def aclose(self):
            self.is_closed = True

        async def get(self, url, **kwargs):
            if self.is_closed:
                raise RuntimeError("Cannot send a request, as the client has been closed.")
            return FakeResp(200, {"data": {"uk": 1}}, url=url)

        async def post(self, url, **kwargs):
            nonlocal precreate_calls
            if self.is_closed:
                raise RuntimeError("Cannot send a request, as the client has been closed.")
            if "/api/precreate" in url:
                precreate_calls += 1
                if precreate_calls == 1:
                    raise httpx.ConnectError("All connection attempts failed")
                return FakeResp(200, {"errno": 0, "uploadid": f"UP-{precreate_calls}"}, url=url)
            if "/rest/2.0/pcs/superfile2" in url:
                await asyncio.sleep(0.05)
                if self.is_closed:
                    raise RuntimeError("Cannot send a request, as the client has been closed.")
                return FakeResp(200, {"errno": 0, "md5": "abc"}, url=url)
            if "/api/create" in url:
                return FakeResp(200, {"errno": 0, "fs_id": 100}, url=url)
            return FakeResp(200, {}, url=url)

    monkeypatch.setattr(httpx, "AsyncClient", FakeAsyncClient)

    async def run_both():
        return await asyncio.gather(
            uploader.upload_file(acc, f1, "CtbCap_Recordings/S1"),
            uploader.upload_file(acc, f2, "CtbCap_Recordings/S2"),
        )

    r1, r2 = asyncio.run(run_both())
    assert r1["provider"] == "terabox"
    assert r2["provider"] == "terabox"









