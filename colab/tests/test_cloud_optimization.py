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
    assert find_matching_quality(qualities, "best")["url"] == "https://cdn/1080.m3u8"
    assert find_matching_quality(qualities, "best")["label"] == "1080p (nguồn)"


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
    # Even if last_qualities had 480p and settings had "last", Colab watcher MUST always resolve "best"
    watcher._last_qualities["MaiLiiil"] = "480p"
    watcher.update_config({
        "streamers": [{"platform": "stripchat", "username": "MaiLiiil", "loved": True}],
        "settings": {
            "autoDownloadEnabled": True,
            "autoDownloadStreamers": ["MaiLiiil"],
            "autoDownloadQualitySettings": {"MaiLiiil": "last"},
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
    watcher.resolver.resolve_stream_url.assert_awaited_with("MaiLiiil", "stripchat", "best")

    # Second tick with only viewerCount change & no active viewers -> empty diff
    diff2 = await watcher.tick_once(force_all=True)
    assert diff2 == {}
    # Still only 1 auto-record started
    assert len(started_payloads) == 1


def test_smart_session_import_or_resume_for_cross_server_handoff(tmp_path: Path) -> None:
    mgr_a = SmartSessionManager(base_sessions_dir=tmp_path / "srv_a")
    s_a, _ = mgr_a.resolve_or_create_session("stripchat", "Nira-baobei", stream_id="st_777", quality_label="1080p")
    idx1, fname1, _ = mgr_a.allocate_part_name(s_a.session_id, "1080p")
    assert idx1 == 1
    mgr_a.record_part_created(s_a.session_id, {"index": 1, "fileName": fname1, "size": 5000})
    mgr_a.record_part_uploaded(
        s_a.session_id,
        {"index": 1, "fileName": fname1, "fileId": "drv_1", "driveAccountId": "acc_main", "driveAccountEmail": "a@gmail.com", "driveFolderId": "fld_shared"},
    )
    idx2, fname2, _ = mgr_a.allocate_part_name(s_a.session_id, "1080p")
    assert idx2 == 2
    mgr_a.record_part_created(s_a.session_id, {"index": 2, "fileName": fname2, "size": 6000})
    mgr_a.record_part_uploaded(
        s_a.session_id,
        {"index": 2, "fileName": fname2, "fileId": "drv_2", "driveAccountId": "acc_main", "driveAccountEmail": "a@gmail.com", "driveFolderId": "fld_shared"},
    )

    # Server B imports handed-off session and must allocate part003 into the exact same Drive folder
    mgr_b = SmartSessionManager(base_sessions_dir=tmp_path / "srv_b")
    s_b = mgr_b.import_or_resume_session(s_a.to_dict())
    assert s_b.session_id == s_a.session_id
    assert s_b.drive_relative_dir == s_a.drive_relative_dir
    assert s_b.drive_folders_by_account == {"acc_main": "fld_shared"}
    assert s_b.next_part_index == 3

    idx3, fname3, _ = mgr_b.allocate_part_name(s_b.session_id, "1080p")
    assert idx3 == 3
    assert fname3.endswith("_part003.mkv")


@pytest.mark.asyncio
async def test_part_boundary_drain_waits_for_part_upload_then_emits_handoff_and_drained(tmp_path: Path, monkeypatch) -> None:
    from src.recorder import hls_recorder as hr

    pool = DriveAccountPool()
    pool.accounts["acc1"] = DriveAccount(id="acc1", email="drive@gmail.com", accessToken="tok", quotaTotal=10**11, quotaFree=10**11)
    sess_mgr = SmartSessionManager(base_sessions_dir=tmp_path / "sessions")
    mgr = RecordJobManager(session_manager=sess_mgr, drive_pool=pool)

    events: list[tuple[str, dict]] = []

    async def fake_notify(ev_type: str, data: dict) -> None:
        events.append((ev_type, data))

    mgr.notify_cb = fake_notify

    async def fake_concat(inputs, out_path):
        out_path.write_bytes(b"merged-part-bytes" * 50)
        return out_path

    async def fake_upload(acc, local_path, rel_dir, **kwargs):
        return {
            "fileId": "fid_part_1",
            "size": local_path.stat().st_size,
            "driveAccountId": acc.id,
            "driveAccountEmail": acc.email,
            "driveFolderId": "folder_xyz",
        }

    monkeypatch.setattr(hr, "async_concat_media_files", fake_concat)
    monkeypatch.setattr(hr, "probe_media_info", lambda p: {"duration": 360.0, "size": p.stat().st_size, "signature": "h264:1920x1080"})
    monkeypatch.setattr(mgr.drive_uploader, "upload_file", fake_upload)

    # Fake Popen simulating mid-part recording at 8h00, then segment rollover completing part001!
    class FakePopen:
        def __init__(self, cmd, **kwargs):
            self.raw_pattern = Path(cmd[-1])
            self.raw_dir = self.raw_pattern.parent
            self.prefix = self.raw_pattern.name.replace("%03d.mkv", "")
            self.stderr = None
            self.terminated = False
            self.polls = 0
            # Start writing part 001 (halfway done when drain is called)
            (self.raw_dir / f"{self.prefix}001.mkv").write_bytes(b"x" * 4096)

        def poll(self):
            if self.terminated:
                return 0
            self.polls += 1
            if self.polls == 2:
                # Simulate FFmpeg finishing segment 001 and rolling over to 002 stub!
                (self.raw_dir / f"{self.prefix}002.mkv").write_bytes(b"s" * 128)
            return None

        def terminate(self):
            self.terminated = True

        def wait(self):
            self.terminated = True
            return 0

    monkeypatch.setattr(hr.subprocess, "Popen", FakePopen)

    job = mgr.start_record({
        "username": "MaiLiiil",
        "platform": "stripchat",
        "qualityUrl": "https://cdn.example/live.m3u8",
        "qualityLabel": "1080p",
        "options": {"splitMode": "time", "splitTime": 6, "minPartSeconds": 120},
    })

    # Wait briefly for job to enter recording state (mid-part!)
    await asyncio.sleep(0.15)
    assert job.status == "recording"

    # Trigger 8h rotation drain while part 001 is still only halfway done
    drain_ack = mgr.begin_drain(reason="scheduled_rotation", replacement_room_id="ctb-auto-2-new")
    assert drain_ack["draining"] is True
    assert job.job_id in drain_ack["drainingJobs"]
    assert job.drain_after_current_part is True

    # Wait for FakePopen to hit segment boundary, upload part 001, emit streamer_handoff, and emit server_drained
    await asyncio.wait_for(mgr._tasks[job.job_id], timeout=5.0)
    await asyncio.sleep(0.3)

    assert job.status == "completed"
    assert job.step == "handed_off"

    handoff_ev = next((d for t, d in events if t == "streamer_handoff"), None)
    assert handoff_ev is not None
    assert handoff_ev["username"] == "MaiLiiil"
    assert handoff_ev["replacementRoomId"] == "ctb-auto-2-new"
    assert handoff_ev["streamOnline"] is True
    assert handoff_ev["session"]["next_part_index"] == 2
    assert len(handoff_ev["session"]["uploaded_parts"]) == 1

    drained_ev = next((d for t, d in events if t == "server_drained"), None)
    assert drained_ev is not None


@pytest.mark.asyncio
async def test_watcher_respects_sharded_assigned_streamers_and_capacity_alert(tmp_path: Path) -> None:
    pool = DriveAccountPool()
    pool.accounts["acc1"] = DriveAccount(id="acc1", email="t@gmail.com", accessToken="tok", quotaTotal=10**10, quotaFree=10**10)
    mgr = RecordJobManager(session_manager=SmartSessionManager(base_sessions_dir=tmp_path / "s"), drive_pool=pool)
    # Simulate 1 active recording already running on this server (matching maxRecordingsPerServer=1)
    mgr.jobs["rec_1"] = RecordJobState(
        job_id="rec_1",
        session_id="s1",
        username="BusyModel",
        platform="stripchat",
        quality_label="1080p",
        quality_url="https://cdn/1.m3u8",
        status="recording",
    )

    watcher = CloudPresenceWatcher(mgr, config_file=tmp_path / "cfg.json")
    watcher.update_config({
        "streamers": [
            {"platform": "stripchat", "username": "AssignedModel"},
            {"platform": "stripchat", "username": "OtherServerModel"},
        ],
        "assignedStreamers": ["AssignedModel"],
        "globallyRecordingStreamers": ["OtherServerModel"],
        "settings": {
            "autoDownloadEnabled": True,
            "autoDownloadStreamers": ["AssignedModel", "OtherServerModel"],
            "maxRecordingsPerServer": 1,
        },
    })

    checked_users: list[str] = []

    async def fake_presence(uname: str, plat: str, **_kw) -> dict:
        checked_users.append(uname)
        return {"ok": True, "username": uname, "platform": plat, "isOnline": True, "isLive": True}

    watcher.resolver.fetch_presence = fake_presence  # type: ignore[method-assign]
    emitted: list[tuple[str, dict]] = []

    async def fake_emit(ev: str, data: dict) -> None:
        emitted.append((ev, data))

    watcher.emit_cb = fake_emit
    await watcher.tick_once(force_all=True)

    # Watcher MUST ONLY check its assigned shard ("AssignedModel"), not "OtherServerModel"
    assert checked_users == ["AssignedModel"]
    # Because maxRecordingsPerServer=1 is already full, watcher emits server_capacity_reached to trigger auto-scaling!
    cap_ev = next((d for t, d in emitted if t == "server_capacity_reached"), None)
    assert cap_ev is not None
    assert cap_ev["pendingUsername"] == "AssignedModel"


@pytest.mark.asyncio
async def test_watcher_auto_detects_streamer_rename_dedupes_and_triggers_auto_record(tmp_path: Path) -> None:
    pool = DriveAccountPool()
    pool.accounts["acc1"] = DriveAccount(id="acc1", email="t@gmail.com", accessToken="tok", quotaTotal=10**10, quotaFree=10**10)
    mgr = RecordJobManager(session_manager=SmartSessionManager(base_sessions_dir=tmp_path / "s"), drive_pool=pool)

    started_payloads: list[dict] = []

    def fake_start_record(payload: dict) -> RecordJobState:
        started_payloads.append(payload)
        j = RecordJobState(
            job_id="rec_hala_1",
            session_id="sess_hala_1",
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
    # Simulate old username HaLa_Madrid20 (with Auto-Record & Loved & Meta) + accidental duplicate Hala_ferrari
    watcher.update_config({
        "streamers": [
            {"platform": "stripchat", "username": "# Danh sách streamers cần ghi", "loved": False},
            {"platform": "# format", "username": "platform username [loved]", "loved": False},
            {"platform": "stripchat", "username": "HaLa_Madrid20", "loved": True},
            {"platform": "stripchat", "username": "Hala_ferrari", "loved": False},
        ],
        "assignedStreamers": ["HaLa_Madrid20", "Hala_ferrari"],
        "settings": {
            "autoDownloadEnabled": True,
            "autoDownloadStreamers": ["HaLa_Madrid20"],
            "streamerTargets": {"HaLa_Madrid20": "colab"},
        },
        "meta": {
            "HaLa_Madrid20": {"rating": 5, "note": "Top idol"},
        },
    })

    async def fake_presence(uname: str, plat: str, **_kw) -> dict:
        # Both old URL (via 302 redirect) and new URL resolve to canonical Hala_ferrari (modelId 127962597)
        return {
            "ok": True,
            "username": "Hala_ferrari",
            "requestedUsername": uname,
            "canonicalUsername": "Hala_ferrari",
            "previousUsername": "HaLa_Madrid20",
            "modelId": "127962597",
            "platform": plat,
            "isOnline": True,
            "isLive": True,
            "roomStatus": "public",
            "maxQuality": "1080p",
            "viewerCount": 320,
            "checkedAt": 12345,
        }

    watcher.resolver.fetch_presence = fake_presence  # type: ignore[method-assign]
    watcher.resolver.resolve_stream_url = AsyncMock(return_value={
        "online": True,
        "qualityUrl": "https://cdn/127962597/127962597.m3u8",
        "qualityLabel": "1080p (nguồn)",
        "headers": {"Origin": "https://stripchat.com"},
    })

    emitted: list[tuple[str, dict]] = []

    async def fake_emit(ev: str, data: dict) -> None:
        emitted.append((ev, data))

    watcher.emit_cb = fake_emit
    await watcher.tick_once(force_all=True)

    # 1. Streamers list deduplicated to ONE entry ("Hala_ferrari") preserving loved=True
    assert watcher.config["streamers"] == [
        {"platform": "stripchat", "username": "Hala_ferrari", "loved": True}
    ]
    # 2. Auto-Record list & streamerTargets automatically migrated to Hala_ferrari
    assert watcher.config["settings"]["autoDownloadStreamers"] == ["Hala_ferrari"]
    assert watcher.config["settings"]["streamerTargets"] == {"Hala_ferrari": "colab"}
    # 3. Metadata merged cleanly & old key removed
    assert "HaLa_Madrid20" not in watcher.config["meta"]
    assert watcher.config["meta"]["Hala_ferrari"]["modelId"] == "127962597"
    assert watcher.config["meta"]["Hala_ferrari"]["renamedFrom"] == "HaLa_Madrid20"
    assert watcher.config["meta"]["Hala_ferrari"]["previousUsernames"] == ["HaLa_Madrid20"]
    assert "[Tên cũ: HaLa_Madrid20]" in watcher.config["meta"]["Hala_ferrari"]["note"]
    assert watcher.config["meta"]["Hala_ferrari"]["rating"] == 5
    # 4. streamer_renamed event emitted to Cloudflare Relay
    rename_ev = next((d for t, d in emitted if t == "streamer_renamed"), None)
    assert rename_ev is not None
    assert rename_ev["oldUsername"] == "HaLa_Madrid20"
    assert rename_ev["newUsername"] == "Hala_ferrari"
    assert rename_ev["modelId"] == "127962597"
    # 5. Auto-Record immediately fired ONCE for Hala_ferrari at best quality!
    assert len(started_payloads) == 1
    assert started_payloads[0]["username"] == "Hala_ferrari"
    assert started_payloads[0]["qualityLabel"] == "1080p (nguồn)"


@pytest.mark.asyncio
async def test_stripchat_resolver_recovers_expired_redirect_404_via_model_id() -> None:
    from src.resolver import StreamResolver

    resolver = StreamResolver()
    calls: list[str] = []

    async def fake_http_get_with_url(url: str, headers=None, *, prefer_curl=False):
        calls.append(url)
        if url.endswith("/HaLa_Madrid20"):
            # Old username redirect expired -> 404
            return 404, "Not Found", url
        if "/api/front/models/127962597" in url:
            return 200, '{"id":127962597,"username":"Hala_ferrari","isDeleted":false,"status":"public","isLive":true,"isOnline":true}', url
        if url.endswith("/Hala_ferrari"):
            html = (
                '<script>window.__PRELOADED_STATE__ = '
                '{"viewCamBase":{"model":{"id":127962597,"username":"Hala_ferrari","previousUsername":"HaLa_Madrid20","status":"public","isLive":true,"streamName":"127962597"},"broadcastSettings":{"height":1080,"fps":60,"isSourcePreset":true,"presets":["1080p"]}},'
                '"viewCam":{"isCamAvailable":true,"model":{"id":127962597,"username":"Hala_ferrari"}}};</script>'
            )
            return 200, html, url
        return 404, "", url

    resolver._http_get_with_url = fake_http_get_with_url  # type: ignore[method-assign]
    try:
        pres = await resolver.fetch_presence("HaLa_Madrid20", "stripchat", known_model_id="127962597")
        assert pres["ok"] is True
        assert pres["canonicalUsername"] == "Hala_ferrari"
        assert pres["modelId"] == "127962597"
        assert pres["isOnline"] is True
    finally:
        await resolver.close()


@pytest.mark.asyncio
async def test_cloud_presence_watcher_targeted_refresh_checks_only_target_and_emits_unchanged_offline(tmp_path: Path) -> None:
    pool = DriveAccountPool()
    sess_mgr = SmartSessionManager(base_sessions_dir=tmp_path / "sessions")
    mgr = RecordJobManager(session_manager=sess_mgr, drive_pool=pool)

    watcher = CloudPresenceWatcher(mgr, config_file=tmp_path / "cloud_config_target.json")
    watcher.update_config({
        "streamers": [
            {"platform": "stripchat", "username": "Model_A", "loved": False},
            {"platform": "stripchat", "username": "Model_B", "loved": False},
        ],
        "settings": {"autoDownloadEnabled": False, "autoDownloadStreamers": []},
    })
    watcher.last_presence["Model_A"] = {"username": "Model_A", "isOnline": False, "roomStatus": "off", "checkedAt": 100}
    watcher.last_presence["Model_B"] = {"username": "Model_B", "isOnline": False, "roomStatus": "off", "checkedAt": 100}

    checked_names: list[str] = []

    async def fake_fetch_presence(uname: str, plat: str, *, known_model_id: str = ""):
        checked_names.append(uname)
        return {
            "ok": True,
            "username": uname,
            "platform": plat,
            "isOnline": False,
            "isLive": False,
            "isTicketShow": False,
            "roomStatus": "off",
            "ticketRate": 0,
            "privateRate": 0,
            "maxQuality": None,
            "viewerCount": 0,
            "avatarUrl": None,
            "coverUrl": None,
            "checkedAt": 999,
        }

    watcher.resolver.fetch_presence = fake_fetch_presence  # type: ignore[method-assign]
    emitted: list[tuple[str, dict]] = []

    async def fake_emit(ev: str, data: dict) -> None:
        emitted.append((ev, data))

    watcher.emit_cb = fake_emit

    diff = await watcher.tick_once(force_all=True, target_usernames={"model_b"})
    assert checked_names == ["Model_B"]
    assert "Model_B" in diff
    assert "Model_A" not in diff
    assert diff["Model_B"]["checkedAt"] == 999
    assert any(ev == "presence_diff" and "Model_B" in d.get("changes", {}) for ev, d in emitted)


