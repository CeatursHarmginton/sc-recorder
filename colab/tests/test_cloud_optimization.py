from __future__ import annotations

import asyncio
import sys
from pathlib import Path
from unittest.mock import AsyncMock

import pytest

COLAB_ROOT = Path(__file__).resolve().parents[1]
if str(COLAB_ROOT) not in sys.path:
    sys.path.insert(0, str(COLAB_ROOT))

from src.providers.drive_uploader import DriveAccount, DriveAccountPool  # noqa: E402
from src.recorder.hls_recorder import RecordJobManager, RecordJobState  # noqa: E402
from src.resolver import extract_stripchat_state, find_matching_quality  # noqa: E402
from src.session_manager import SmartSessionManager  # noqa: E402
from src.watcher import CloudPresenceWatcher  # noqa: E402


def test_record_job_state_consume_delta_tracks_new_logs_only() -> None:
    job = RecordJobState(
        job_id="rec_1",
        session_id="sess_1",
        username="MaiLiiil",
        platform="stripchat",
        quality_label="1080p",
        quality_url="https://example.com/a.m3u8",
    )
    job.log("line 1")
    job.log("line 2")
    d1 = job.consume_delta()
    assert len(d1["logsDelta"]) == 2
    assert "line 1" in d1["logsDelta"][0]

    d2 = job.consume_delta()
    assert d2["logsDelta"] == []

    job.log("line 3")
    d3 = job.consume_delta()
    assert len(d3["logsDelta"]) == 1
    assert "line 3" in d3["logsDelta"][0]


def test_extract_stripchat_state_and_quality_matching() -> None:
    html = '<html><script>window.__PRELOADED_STATE__ = {"viewCam":{"isCamAvailable":true,"viewersCount":42},"viewCamBase":{"model":{"status":"public","isLive":true,"streamName":"9999"}}};</script></html>'
    state = extract_stripchat_state(html)
    assert state is not None
    assert state["viewCam"]["isCamAvailable"] is True
    assert state["viewCamBase"]["model"]["streamName"] == "9999"

    qualities = [
        {"label": "Auto (1080p (nguồn))", "url": "https://cdn/src.m3u8", "isAuto": True, "height": 0},
        {"label": "1080p (nguồn)", "url": "https://cdn/1080.m3u8", "isSource": True, "height": 1080},
        {"label": "720p 60fps", "url": "https://cdn/720p60.m3u8", "isSource": False, "height": 720},
    ]
    assert find_matching_quality(qualities, "720p60")["url"] == "https://cdn/720p60.m3u8"
    assert find_matching_quality(qualities, "source")["url"] == "https://cdn/1080.m3u8"


@pytest.mark.asyncio
async def test_cloud_presence_watcher_delta_diff_and_auto_record(tmp_path: Path) -> None:
    pool = DriveAccountPool()
    pool.accounts["acc1"] = DriveAccount(id="acc1", email="test@gmail.com", accessToken="tok", quotaTotal=10**10, quotaFree=10**10)
    sess_mgr = SmartSessionManager(base_sessions_dir=tmp_path / "sessions")
    mgr = RecordJobManager(session_manager=sess_mgr, drive_pool=pool)
    mgr.has_active_viewers = False

    # Prevent real subprocess execution during unit test
    started_payloads: list[dict] = []

    def fake_start_record(payload: dict) -> RecordJobState:
        started_payloads.append(payload)
        j = RecordJobState(
            job_id="rec_auto_1",
            session_id="sess_auto_1",
            username=payload["username"],
            platform=payload["platform"],
            quality_label=payload["qualityLabel"],
            quality_url=payload["qualityUrl"],
            status="recording",
        )
        mgr.jobs[j.job_id] = j
        return j

    mgr.start_record = fake_start_record  # type: ignore[method-assign]

    watcher = CloudPresenceWatcher(mgr, config_file=tmp_path / "cloud_config.json")
    watcher.update_config({
        "streamers": [{"platform": "stripchat", "username": "MaiLiiil", "loved": True}],
        "settings": {
            "autoDownloadEnabled": True,
            "autoDownloadStreamers": ["MaiLiiil"],
            "autoDownloadQualitySettings": {"MaiLiiil": "best"},
            "recordingTarget": "colab",
        },
    })

    # Viewer count changes when has_active_viewers=False should NOT emit diff once online state is already known
    watcher.resolver.fetch_presence = AsyncMock(side_effect=[
        {"ok": True, "username": "MaiLiiil", "platform": "stripchat", "isOnline": True, "isLive": True, "isTicketShow": False, "roomStatus": "public", "ticketRate": 0, "privateRate": 0, "maxQuality": "1080p", "viewerCount": 100, "avatarUrl": None, "coverUrl": None, "checkedAt": 1},
        {"ok": True, "username": "MaiLiiil", "platform": "stripchat", "isOnline": True, "isLive": True, "isTicketShow": False, "roomStatus": "public", "ticketRate": 0, "privateRate": 0, "maxQuality": "1080p", "viewerCount": 120, "avatarUrl": None, "coverUrl": None, "checkedAt": 2},
    ])
    watcher.resolver.resolve_stream_url = AsyncMock(return_value={
        "online": True,
        "qualityUrl": "https://cdn/live.m3u8",
        "qualityLabel": "1080p",
        "headers": {"Origin": "https://stripchat.com"},
    })

    emitted: list[tuple[str, dict]] = []

    async def fake_emit(ev: str, data: dict) -> None:
        emitted.append((ev, data))

    watcher.emit_cb = fake_emit

    diff1 = await watcher.tick_once(force_all=True)
    assert "MaiLiiil" in diff1
    assert len(started_payloads) == 1
    assert started_payloads[0]["username"] == "MaiLiiil"
    assert started_payloads[0]["qualityUrl"] == "https://cdn/live.m3u8"

    # Second tick with only viewerCount change & no active viewers -> empty diff
    diff2 = await watcher.tick_once(force_all=True)
    assert diff2 == {}
    # Still only 1 auto-record started
    assert len(started_payloads) == 1
