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

    # Warm FFmpeg HLS capability cache before monkeypatching subprocess.Popen so check_output never hits FakePopen
    hr._get_ffmpeg_hls_extra_args()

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
            if "%03d.mkv" in self.raw_pattern.name:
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


@pytest.mark.asyncio
async def test_geoban_sticky_proxy_unlock_and_cdn_direct_optimization(tmp_path: Path) -> None:
    from src.resolver import StreamResolver

    pool = DriveAccountPool()
    sess_mgr = SmartSessionManager(base_sessions_dir=tmp_path / "sessions")
    mgr = RecordJobManager(session_manager=sess_mgr, drive_pool=pool)
    resolver = StreamResolver()
    watcher = CloudPresenceWatcher(mgr, resolver, config_file=tmp_path / "cloud_geo.json")

    watcher.update_config({
        "streamers": [{"platform": "stripchat", "username": "Embes-Damdang", "loved": True}],
        "settings": {
            "autoDownloadEnabled": False,
            "autoPublicProxyEnabled": False,
            "geoProxyPool": [
                {"id": "p_de", "url": "http://10.0.0.1:8080", "region": "DE", "enabled": True},
                {"id": "p_us", "url": "http://10.0.0.2:8080", "region": "US", "enabled": True},
            ],
        },
    })

    geo_html = (
        '<script>window.__PRELOADED_STATE__ = '
        '{"viewCamBase":{"model":null,"error":{"type":"geoBanned","model":{"id":275415382,"username":"Embes-Damdang"}}},'
        '"viewCam":{"isCamAvailable":false,"model":null}};</script>'
    )
    ok_html = (
        '<script>window.__PRELOADED_STATE__ = '
        '{"viewCamBase":{"model":{"id":275415382,"username":"Embes-Damdang","status":"public","isLive":true,"streamName":"275415382"},"broadcastSettings":{"height":1080,"fps":30,"isSourcePreset":true,"presets":["1080p"]}},'
        '"viewCam":{"isCamAvailable":true,"viewersCount":55,"model":{"id":275415382,"username":"Embes-Damdang"}}};</script>'
    )

    async def fake_direct(url: str, headers=None, *, prefer_curl=False):
        if "master/275415382" in url:
            return 200, '#EXTM3U\n#EXT-X-STREAM-INF:BANDWIDTH=4500000,RESOLUTION=1920x1080,NAME="source"\nhttps://media-hls.doppiocdn.org/b-hls-29/275415382/275415382.m3u8', url
        if "doppiocdn.org" in url:
            return 200, '#EXTM3U\n#EXT-X-TARGETDURATION:2\n#EXTINF:2.0,\nseg0.ts\n', url
        return 200, geo_html, url

    proxy_calls: list[str] = []

    async def fake_proxy(url: str, proxy_url: str, headers=None, *, prefer_curl=False, timeout_sec=8.0):
        proxy_calls.append(proxy_url)
        if proxy_url == "http://10.0.0.1:8080":
            return 200, geo_html, url
        if proxy_url == "http://10.0.0.2:8080":
            return 200, ok_html, url
        return 502, "", url

    resolver._http_get_with_url = fake_direct  # type: ignore[method-assign]
    resolver._http_get_via_proxy = fake_proxy  # type: ignore[method-assign]

    emitted: list[tuple[str, dict]] = []

    async def fake_emit(ev: str, data: dict) -> None:
        emitted.append((ev, data))

    watcher.emit_cb = fake_emit

    try:
        diff = await watcher.tick_once(force_all=True, emit_unchanged=True)
        assert diff["Embes-Damdang"]["isOnline"] is True
        assert diff["Embes-Damdang"]["unblockedRegion"] == "US"
        assert "unblockedProxyUrl" not in diff["Embes-Damdang"]
        # Sticky saved into local meta + emitted to Relay
        assert watcher.config["meta"]["Embes-Damdang"]["unblockedProxyUrl"] == "http://10.0.0.2:8080"
        assert watcher.config["meta"]["Embes-Damdang"]["unblockedRegion"] == "US"
        assert any(ev == "streamer_unblocked_region" and d.get("unblockedRegion") == "US" for ev, d in emitted)

        # Proxy DE returned valid Stripchat HTML (only geoBanned for Embes-Damdang) -> MUST NOT be marked globally dead!
        assert resolver.proxy_pool.is_bad("http://10.0.0.1:8080") is False

        # Next check jumps directly to sticky US proxy (does not re-hit DE)
        proxy_calls.clear()
        resolved = await resolver.resolve_stream_url("Embes-Damdang", "stripchat", "best")
        assert resolved["online"] is True
        assert resolved["unblockedRegion"] == "US"
        # Direct CDN succeeded -> proxyUrl for FFmpeg is empty (0 proxy video bandwidth!)
        assert resolved["proxyUrl"] == ""
        assert proxy_calls == ["http://10.0.0.2:8080"]

        # Rotating away from sticky cools down US so next probe can switch region
        assert resolver.proxy_pool.rotate_away_from_sticky("Embes-Damdang") is True
        assert resolver.proxy_pool.get_sticky("Embes-Damdang") is None
    finally:
        await resolver.close()


@pytest.mark.asyncio
async def test_geoban_without_working_proxy_falls_back_to_models_api() -> None:
    from src.resolver import StreamResolver

    resolver = StreamResolver()
    resolver.proxy_pool.auto_public_enabled = False
    geo_html = (
        '<script>window.__PRELOADED_STATE__ = '
        '{"viewCamBase":{"model":null,"error":{"type":"geoBanned","model":{"id":275415382,"username":"Embes-Damdang"}}},'
        '"viewCam":{"isCamAvailable":false,"model":null}};</script>'
    )

    async def fake_direct(url: str, headers=None, *, prefer_curl=False):
        if "/api/front/models/275415382" in url:
            return 200, '{"id":275415382,"username":"Embes-Damdang","isDeleted":false,"status":"public","isLive":true,"isOnline":true,"avatarUrl":"https://img/av.jpg"}', url
        return 200, geo_html, url

    resolver._http_get_with_url = fake_direct  # type: ignore[method-assign]
    try:
        pres = await resolver.fetch_presence("Embes-Damdang", "stripchat")
        assert pres["ok"] is True
        assert pres["geoBanned"] is True
        assert pres["isOnline"] is True
        assert pres["modelId"] == "275415382"
        assert pres["avatarUrl"] == "https://img/av.jpg"
    finally:
        await resolver.close()


@pytest.mark.asyncio
async def test_geoban_confirmed_offline_skips_proxy_scan_and_live_falls_back_to_direct_cdn_by_model_id() -> None:
    from src.resolver import StreamResolver

    resolver = StreamResolver()
    resolver.proxy_pool.auto_public_enabled = False
    resolver.proxy_pool.sync_from_config({
        "settings": {
            "autoPublicProxyEnabled": False,
            "geoProxyPool": [{"id": "p_dead", "url": "http://10.9.9.9:8080", "region": "DE", "enabled": True}],
        }
    })
    geo_html = (
        '<script>window.__PRELOADED_STATE__ = '
        '{"viewCamBase":{"model":null,"error":{"type":"geoBanned","model":{"id":275415382,"username":"Embes-Damdang"}}},'
        '"viewCam":{"isCamAvailable":false,"model":null}};</script>'
    )

    is_model_live = False
    proxy_attempts = 0

    async def fake_direct(url: str, headers=None, *, prefer_curl=False):
        if "/api/front/models/275415382" in url:
            if not is_model_live:
                return 200, '{"id":275415382,"username":"Embes-Damdang","status":"off","isLive":false,"isOnline":false}', url
            return 200, '{"id":275415382,"username":"Embes-Damdang","status":"public","isLive":true,"isOnline":true}', url
        if "master/275415382" in url and is_model_live:
            return (
                200,
                '#EXTM3U\n#EXT-X-STREAM-INF:BANDWIDTH=6800000,RESOLUTION=1920x1080,NAME="source"\n'
                "https://media-hls.doppiocdn.org/b-hls-29/275415382/275415382.m3u8\n",
                url,
            )
        return 200, geo_html, url

    async def fake_proxy(url: str, proxy_url: str, headers=None, *, prefer_curl=False, timeout_sec=8.0):
        nonlocal proxy_attempts
        proxy_attempts += 1
        return 502, "", url

    resolver._http_get_with_url = fake_direct  # type: ignore[method-assign]
    resolver._http_get_via_proxy = fake_proxy  # type: ignore[method-assign]
    try:
        # 1. Truly OFFLINE geoBanned model -> skips proxy scan completely (0 proxy calls!) & reports reason="offline"
        res_off = await resolver.resolve_stream_url("Embes-Damdang", "stripchat", "best")
        assert res_off["online"] is False
        assert res_off["reason"] == "offline"
        assert res_off["confirmedOffline"] is True
        assert proxy_attempts == 0

        # 2. LIVE geoBanned model when all proxies fail -> still resolves 1080p stream directly from doppiocdn via modelId!
        is_model_live = True
        res_live = await resolver.resolve_stream_url("Embes-Damdang", "stripchat", "best")
        assert res_live["online"] is True
        assert "275415382.m3u8" in res_live["qualityUrl"]
        assert res_live["unblockedRegion"] == "Direct-CDN"
    finally:
        await resolver.close()


@pytest.mark.asyncio
async def test_preview_manager_attaches_to_active_recording_and_produces_hls(tmp_path: Path) -> None:
    import shutil
    import subprocess
    from src.preview import ColabPreviewManager
    from src.recorder.hls_recorder import RecordJobState
    from src.resolver import StreamResolver

    if not shutil.which("ffmpeg"):
        pytest.skip("ffmpeg required for live preview remux test")

    sm = SmartSessionManager(base_sessions_dir=tmp_path / "sessions")
    mgr = RecordJobManager(session_manager=sm)
    resolver = StreamResolver()
    preview_mgr = ColabPreviewManager(mgr, resolver)
    preview_mgr.root_dir = tmp_path / "previews"
    preview_mgr.root_dir.mkdir(parents=True, exist_ok=True)

    sess, _ = sm.resolve_or_create_session("stripchat", "Embes-Damdang", quality_label="1080p")
    raw_dir = Path(sess.local_dir) / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    raw_mkv = raw_dir / "Embes-Damdang_1080p_20261212_part001.mkv"
    subprocess.run(
        ["ffmpeg", "-y", "-f", "lavfi", "-i", "testsrc=duration=5:size=320x240", "-f", "lavfi", "-i", "anullsrc=r=48000:cl=stereo", "-t", "5", "-c:v", "libx264", "-g", "25", "-c:a", "aac", str(raw_mkv)],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )

    rec_job = RecordJobState(
        job_id="rec_preview_1",
        session_id=sess.session_id,
        username="Embes-Damdang",
        platform="stripchat",
        quality_label="1080p",
        quality_url="https://cdn.example/live.m3u8",
        status="recording",
    )
    mgr.jobs[rec_job.job_id] = rec_job

    try:
        ps = await preview_mgr.start_preview("Embes-Damdang", "stripchat")
        assert ps.source_mode == "attach_recording"
        assert ps.attached_job_id == "rec_preview_1"

        m3u8_bytes, m3u8_ctype = await preview_mgr.fetch_asset(ps.preview_id, "index.m3u8", wait_sec=10.0)
        m3u8_txt = m3u8_bytes.decode("utf-8")
        assert "#EXTM3U" in m3u8_txt
        assert "mpegurl" in m3u8_ctype
        seg_name = next((ln.strip() for ln in m3u8_txt.splitlines() if ln.strip().endswith(".ts")), "")
        assert seg_name, f"Expected .ts segment in playlist:\n{m3u8_txt}"

        seg_bytes, seg_ctype = await preview_mgr.fetch_asset(ps.preview_id, seg_name, wait_sec=5.0)
        assert len(seg_bytes) > 500
        assert seg_ctype == "video/mp2t"

        # Simulate FFmpeg rolling over to part002.mkv with reset timestamps -> must append with #EXT-X-DISCONTINUITY
        raw_mkv_2 = raw_dir / "Embes-Damdang_1080p_20261212_part002.mkv"
        subprocess.run(
            ["ffmpeg", "-y", "-f", "lavfi", "-i", "testsrc=duration=4:size=320x240", "-f", "lavfi", "-i", "anullsrc=r=48000:cl=stereo", "-t", "4", "-c:v", "libx264", "-g", "25", "-c:a", "aac", str(raw_mkv_2)],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        rolled_m3u8 = ""
        for _ in range(25):
            await asyncio.sleep(0.25)
            b_now, _ = await preview_mgr.fetch_asset(ps.preview_id, "index.m3u8", wait_sec=3.0)
            rolled_m3u8 = b_now.decode("utf-8")
            if "#EXT-X-DISCONTINUITY" in rolled_m3u8:
                break
        assert "#EXT-X-DISCONTINUITY" in rolled_m3u8

        # Also verify hydrate_record_payload reuses cached resolved_stream from a live_proxy preview
        ps.resolved_stream = {
            "qualityUrl": "https://cdn.example/resolved_1080p.m3u8",
            "qualityLabel": "1080p (nguồn)",
            "headers": {"Origin": "https://stripchat.com"},
            "proxyUrl": "http://10.0.0.2:8080",
            "unblockedRegion": "US",
        }
        hydrated = preview_mgr.hydrate_record_payload({"username": "Embes-Damdang", "platform": "stripchat"})
        assert hydrated["qualityUrl"] == "https://cdn.example/resolved_1080p.m3u8"
        assert hydrated["options"]["proxyUrl"] == "http://10.0.0.2:8080"
        assert hydrated["options"]["unblockedRegion"] == "US"

        stopped = await preview_mgr.stop_preview(ps.preview_id)
        assert stopped is True
        assert not ps.work_dir.exists()
    finally:
        await preview_mgr.stop_all()
        await resolver.close()


@pytest.mark.asyncio
async def test_relay_loop_wires_manager_notify_cb_and_emits_progress(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import json
    import sys
    import types
    import src.relay_client as relay_client

    sm = SmartSessionManager(base_sessions_dir=tmp_path / "sessions")
    mgr = RecordJobManager(session_manager=sm)
    sent_frames: list[dict] = []
    sent_batches: list[dict] = []
    ws_connect_kwargs: list[dict] = []

    class FakeResp:
        status_code = 200

        def json(self) -> dict:
            return {"ok": True, "hasActiveViewers": True, "commands": []}

    class FakeHttpClient:
        def __init__(self, *args, **kwargs) -> None:
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, exc_type, exc, tb) -> None:
            return None

        async def post(self, url: str, json=None, headers=None):
            sent_batches.append({"url": url, "json": json, "headers": headers})
            return FakeResp()

    class FakeWs:
        async def send(self, raw: str) -> None:
            sent_frames.append(json.loads(raw) if raw.startswith("{") else {"raw": raw})

        def __aiter__(self):
            return self

        async def __anext__(self) -> str:
            # Trigger progress emit through manager.notify_cb while connected, allow batch loop to flush, then exit
            assert mgr.notify_cb is not None, "manager.notify_cb must be wired on relay connect!"
            await mgr.notify_cb("job_delta", {"jobId": "rec_wiring_1", "delta": {"bytesDone": 12345, "logsDelta": ["[00:01] ok"]}})
            await mgr.notify_cb("done", {"jobId": "rec_wiring_1", "job": {"bytesDone": 12345}})
            await asyncio.sleep(0.05)
            raise asyncio.CancelledError()

    class FakeConnectCtx:
        async def __aenter__(self) -> FakeWs:
            return FakeWs()

        async def __aexit__(self, exc_type, exc, tb) -> None:
            return None

    def fake_connect(*args, **kwargs):
        ws_connect_kwargs.append(kwargs)
        return FakeConnectCtx()

    fake_ws_mod = types.SimpleNamespace(connect=fake_connect)
    monkeypatch.setitem(sys.modules, "websockets", fake_ws_mod)
    monkeypatch.setattr(relay_client.httpx, "AsyncClient", FakeHttpClient)
    monkeypatch.setattr(relay_client, "COLAB_RELAY_URL", "https://relay.example")
    monkeypatch.setattr(relay_client, "COLAB_RELAY_ROOM_ID", "ctb-test-wiring")
    monkeypatch.setattr(relay_client, "COLAB_RELAY_TOKEN", "tok_test")

    with pytest.raises(asyncio.CancelledError):
        await relay_client._relay_loop(mgr, watcher=None)

    assert mgr.notify_cb is not None
    assert ws_connect_kwargs and ws_connect_kwargs[0].get("ping_interval") is None
    assert any(f.get("type") == "hello" for f in sent_frames)
    assert len(sent_batches) >= 1
    assert any(
        any(jd.get("jobId") == "rec_wiring_1" and jd.get("delta", {}).get("bytesDone") == 12345 for jd in b["json"].get("jobDeltas", []))
        for b in sent_batches
    )
    assert any(
        any(ev.get("type") == "done" and ev.get("job", {}).get("bytesDone") == 12345 for ev in b["json"].get("events", []))
        for b in sent_batches
    )


def test_relay_batch_buffer_coalesces_logs_and_restores_on_failure() -> None:
    import src.relay_client as relay_client

    buf = relay_client.RelayBatchBuffer()
    buf.add_job_delta("j1", {"bytesDone": 100, "logsDelta": ["l1", "l2"]})
    lines = buf.add_job_delta("j1", {"bytesDone": 200, "logsDelta": ["l3"]})
    assert lines == 3

    payload = buf.pop_payload({"activeJobs": 1})
    assert not buf.has_data()
    assert payload["jobDeltas"][0]["delta"]["bytesDone"] == 200
    assert payload["jobDeltas"][0]["delta"]["logsDelta"] == ["l1", "l2", "l3"]

    # New log arrives while HTTP POST is in-flight & fails -> restore must preserve exact order
    buf.add_job_delta("j1", {"bytesDone": 300, "logsDelta": ["l4"]})
    buf.restore_payload(payload)
    restored = buf.pop_payload({"activeJobs": 1})
    assert restored["jobDeltas"][0]["delta"]["bytesDone"] == 300
    assert restored["jobDeltas"][0]["delta"]["logsDelta"] == ["l1", "l2", "l3", "l4"]


@pytest.mark.asyncio
async def test_proxy_pool_interleaves_diverse_countries_and_preview_status(tmp_path: Path) -> None:
    from urllib.parse import parse_qs, urlsplit
    from src.preview import ColabPreviewManager
    from src.proxy_pool import GeoProxyPool
    from src.resolver import StreamResolver

    pool_geo = GeoProxyPool()

    async def fake_fetch(url: str) -> tuple[int, str]:
        if "proxyscrape.com" in url and "protocol=http" in url:
            qs = parse_qs(urlsplit(url).query)
            cc = (qs.get("country") or ["US"])[0]
            base = {"NL": 1, "DE": 2, "SG": 3, "JP": 4, "GB": 5, "CA": 6, "FR": 7, "AU": 8, "US": 99}.get(cc)
            if base is None:
                return 200, ""
            return 200, f"10.{base}.0.1:8080\n10.{base}.0.2:8080\n"
        return 200, ""

    proxies = await pool_geo.refresh_public_proxies(fake_fetch, force=True)
    # Depth-0 must interleave the 8 gold First-Winner Race countries first (NL, DE, SG, JP, GB, CA, FR, AU)
    assert [p.region for p in proxies[:8]] == ["NL", "DE", "SG", "JP", "GB", "CA", "FR", "AU"]
    assert len({p.region for p in proxies[:8]}) == 8

    # Also verify get_preview_status returns truthful playlistReady & stage
    sm = SmartSessionManager(base_sessions_dir=tmp_path / "sessions")
    mgr = RecordJobManager(session_manager=sm)
    resolver = StreamResolver()
    preview_mgr = ColabPreviewManager(mgr, resolver)
    preview_mgr.root_dir = tmp_path / "previews"
    preview_mgr.root_dir.mkdir(parents=True, exist_ok=True)
    try:
        from src.preview import PreviewSessionState

        wdir = preview_mgr.root_dir / "prv_st_1"
        wdir.mkdir(parents=True, exist_ok=True)
        ps = PreviewSessionState(
            preview_id="prv_st_1",
            username="Embes-Damdang",
            platform="stripchat",
            source_mode="live_proxy",
            stage="buffering_segment",
            unblocked_region="JP",
            work_dir=wdir,
        )
        preview_mgr.previews["prv_st_1"] = ps
        st1 = preview_mgr.get_preview_status("prv_st_1")
        assert st1 is not None
        assert st1["playlistReady"] is False
        assert st1["stage"] == "buffering_segment"
        assert st1["unblockedRegion"] == "JP"

        (wdir / "index.m3u8").write_text("#EXTM3U\n#EXTINF:2.0,\nseg_00000.ts\n", encoding="utf-8")
        st2 = preview_mgr.get_preview_status("prv_st_1")
        assert st2 is not None and st2["playlistReady"] is True
    finally:
        await resolver.close()


@pytest.mark.asyncio
async def test_watcher_update_config_clears_cooldown_when_streamer_released_from_global_rec(tmp_path: Path) -> None:
    import time
    from src.resolver import StreamResolver

    pool = DriveAccountPool()
    pool.sync_accounts([{"id": "drv1", "email": "a@b.c", "accessToken": "tok", "expiresAt": time.time() + 3600}])
    sess_mgr = SmartSessionManager(base_sessions_dir=tmp_path / "sessions")
    mgr = RecordJobManager(session_manager=sess_mgr, drive_pool=pool)
    resolver = StreamResolver()
    watcher = CloudPresenceWatcher(mgr, resolver, config_file=tmp_path / "cloud_unblock.json")

    watcher.update_config({
        "streamers": [{"platform": "stripchat", "username": "Bellacle", "loved": True}],
        "settings": {"autoDownloadEnabled": True, "autoDownloadStreamers": ["Bellacle"]},
        "assignedStreamers": [],
        "globallyRecordingStreamers": ["bellacle"],
        "draining": False,
    })
    watcher._last_checked_at["Bellacle"] = time.monotonic()
    watcher._last_auto_attempt_at["bellacle"] = time.monotonic()

    # Release Bellacle from another node -> update_config must immediately clear cooldowns for Bellacle
    watcher.update_config({
        "assignedStreamers": None,
        "globallyRecordingStreamers": [],
        "draining": False,
    })
    assert "Bellacle" not in watcher._last_checked_at
    assert "bellacle" not in watcher._last_auto_attempt_at
    await resolver.close()


@pytest.mark.asyncio
async def test_first_winner_race_cancels_slow_proxies_and_offline_prepins_region_plus_obs_live(tmp_path: Path) -> None:
    import time
    from src.proxy_pool import ProxyEntry
    from src.resolver import StreamResolver

    pool = DriveAccountPool()
    sess_mgr = SmartSessionManager(base_sessions_dir=tmp_path / "sessions")
    mgr = RecordJobManager(session_manager=sess_mgr, drive_pool=pool)
    resolver = StreamResolver()
    watcher = CloudPresenceWatcher(mgr, resolver, config_file=tmp_path / "cloud_race.json")

    watcher.update_config({
        "streamers": [{"platform": "stripchat", "username": "Embes-Damdang", "loved": True}],
        "settings": {"autoDownloadEnabled": False, "autoPublicProxyEnabled": True},
    })

    # Seed 8 distinct countries in public pool: 6 slow (3.0s), 1 geoBanned (DE), 1 fast winner (NL in 0.04s)
    race_countries = ["NL", "DE", "SG", "JP", "GB", "CA", "FR", "AU"]
    resolver.proxy_pool.public_proxies = [
        ProxyEntry(id=f"auto_{cc.lower()}_1", url=f"http://10.88.{idx + 1}.1:8080", region=cc, label=f"Auto-{cc}", source="public")
        for idx, cc in enumerate(race_countries)
    ]
    resolver.proxy_pool._last_public_fetch_at = time.monotonic()

    geo_html = (
        '<script>window.__PRELOADED_STATE__ = '
        '{"viewCamBase":{"model":null,"error":{"type":"geoBanned","model":{"id":275415382,"username":"Embes-Damdang"}}},'
        '"viewCam":{"isCamAvailable":false,"model":null}};</script>'
    )
    offline_unblocked_html = (
        '<script>window.__PRELOADED_STATE__ = '
        '{"viewCamBase":{"model":{"id":275415382,"username":"Embes-Damdang","status":"off","isLive":false,"previewUrl":"https://img/cover.jpg","wentIdleAt":"2026-12-12T10:00:00Z"},"error":null},'
        '"viewCam":{"isCamAvailable":false,"model":{"id":275415382,"username":"Embes-Damdang"}}};</script>'
    )
    live_unblocked_html = (
        '<script>window.__PRELOADED_STATE__ = '
        '{"viewCamBase":{"model":{"id":275415382,"username":"Embes-Damdang","status":"public","isLive":true,"streamName":"275415382"},"broadcastSettings":{"height":1080,"fps":60,"isSourcePreset":true,"presets":["1080p60"]}},'
        '"viewCam":{"isCamAvailable":true,"viewersCount":120,"model":{"id":275415382,"username":"Embes-Damdang"}}};</script>'
    )

    is_obs_live = False
    proxy_hits: list[str] = []

    async def fake_direct(url: str, headers=None, *, prefer_curl=False):
        if "/api/front/models/275415382" in url:
            if not is_obs_live:
                return 200, '{"id":275415382,"username":"Embes-Damdang","status":"off","isLive":false,"isOnline":false}', url
            # OBS / Mobile broadcaster quirk: status="public", isLive=true, isOnline=false
            return 200, '{"id":275415382,"username":"Embes-Damdang","status":"public","isLive":true,"isOnline":false}', url
        if "master/275415382" in url and is_obs_live:
            return (
                200,
                '#EXTM3U\n#EXT-X-STREAM-INF:BANDWIDTH=6800000,RESOLUTION=1920x1080,FRAME-RATE=60.0,NAME="source"\n'
                "https://media-hls.doppiocdn.org/b-hls-02/275415382/275415382.m3u8\n",
                url,
            )
        return 200, geo_html, url

    async def fake_proxy(url: str, proxy_url: str, headers=None, *, prefer_curl=False, timeout_sec=3.8):
        proxy_hits.append(proxy_url)
        if proxy_url == "http://10.88.2.1:8080":  # DE is also geo-banned
            await asyncio.sleep(0.01)
            return 200, geo_html, url
        if proxy_url == "http://10.88.1.1:8080":  # NL wins in 40ms!
            await asyncio.sleep(0.04)
            return 200, (live_unblocked_html if is_obs_live else offline_unblocked_html), url
        # Remaining 6 countries are slow (3.0s) -> must be cancelled immediately when NL wins!
        await asyncio.sleep(3.0)
        return 502, "", url

    resolver._http_get_with_url = fake_direct  # type: ignore[method-assign]
    resolver._http_get_via_proxy = fake_proxy  # type: ignore[method-assign]

    emitted: list[tuple[str, dict]] = []

    async def fake_emit(ev: str, payload: dict) -> None:
        emitted.append((ev, payload))

    watcher.emit_cb = fake_emit

    try:
        # 1. Offline tick returns immediately and spawns 8-country First-Winner Race in background
        t0 = time.monotonic()
        diff = await watcher.tick_once(force_all=True, emit_unchanged=True)
        assert diff["Embes-Damdang"]["isOnline"] is False
        assert diff["Embes-Damdang"]["confirmedOffline"] is True

        # Wait briefly for background First-Winner Race (~40ms, must finish well under 0.6s instead of 3.0s!)
        for _ in range(30):
            if watcher.config.get("meta", {}).get("Embes-Damdang", {}).get("unblockedRegion") == "NL":
                break
            await asyncio.sleep(0.02)
        elapsed_race = time.monotonic() - t0
        assert elapsed_race < 0.75, f"First-Winner Race did not cancel slow proxies! Took {elapsed_race:.2f}s"
        assert watcher.config["meta"]["Embes-Damdang"]["unblockedRegion"] == "NL"
        assert watcher.last_presence["Embes-Damdang"]["unblockedRegion"] == "NL"
        assert watcher.last_presence["Embes-Damdang"]["coverUrl"] == "https://img/cover.jpg"
        assert any(ev == "streamer_unblocked_region" and d.get("unblockedRegion") == "NL" for ev, d in emitted)

        # Cancelled slow proxies MUST NOT be falsely marked bad!
        assert resolver.proxy_pool.is_bad("http://10.88.3.1:8080") is False  # SG
        assert resolver.proxy_pool.is_bad("http://10.88.4.1:8080") is False  # JP

        # 2. Subsequent offline check preserves Geo: NL with ZERO proxy requests!
        proxy_hits.clear()
        pres_off2 = await resolver.fetch_presence("Embes-Damdang", "stripchat")
        assert pres_off2["isOnline"] is False
        assert pres_off2["unblockedRegion"] == "NL"
        assert proxy_hits == []

        # 3. Streamer goes LIVE via OBS/Mobile (status="public", isLive=true, isOnline=false):
        #    Uses pre-pinned NL sticky proxy immediately in 1 single hop (0ms search!) + Direct-CDN video!
        is_obs_live = True
        proxy_hits.clear()
        resolved = await resolver.resolve_stream_url("Embes-Damdang", "stripchat", "best")
        assert resolved["online"] is True
        assert resolved["unblockedRegion"] == "NL"
        assert resolved["proxyUrl"] == ""  # Direct-CDN video (0 proxy bandwidth!)
        assert proxy_hits == ["http://10.88.1.1:8080"]  # Only hit pre-pinned NL!
    finally:
        await resolver.close()


@pytest.mark.asyncio
async def test_watcher_tick_once_force_all_emits_live_progress_and_all_unchanged_streamers(tmp_path: Path) -> None:
    import json

    pool = DriveAccountPool()
    sess_mgr = SmartSessionManager(base_sessions_dir=tmp_path / "sessions")
    mgr = RecordJobManager(session_manager=sess_mgr, drive_pool=pool)

    watcher = CloudPresenceWatcher(mgr, config_file=tmp_path / "cloud_force_all.json")
    watcher.update_config({
        "streamers": [
            {"platform": "stripchat", "username": "Model_A", "loved": False},
            {"platform": "stripchat", "username": "Model_B", "loved": False},
        ],
        "settings": {"autoDownloadEnabled": False, "autoDownloadStreamers": []},
    })
    watcher.last_presence["Model_A"] = {"username": "Model_A", "isOnline": False, "roomStatus": "off", "checkedAt": 100}
    watcher.last_presence["Model_B"] = {"username": "Model_B", "isOnline": False, "roomStatus": "off", "checkedAt": 100}

    async def fake_fetch_presence(uname: str, plat: str, *, known_model_id: str = ""):
        await asyncio.sleep(0.01)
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
            "unblockedProxyUrl": "http://user:pass@9.9.9.9:8080",
            "checkedAt": 1234,
        }

    watcher.resolver.fetch_presence = fake_fetch_presence  # type: ignore[method-assign]
    emitted: list[tuple[str, dict]] = []

    async def fake_emit(ev: str, data: dict) -> None:
        emitted.append((ev, data))

    watcher.emit_cb = fake_emit

    diff = await watcher.tick_once(force_all=True, emit_unchanged=True)
    assert "Model_A" in diff and "Model_B" in diff

    progress_events = [d for ev, d in emitted if ev == "presence_refresh_progress"]
    assert len(progress_events) >= 3
    assert any(p.get("active") is True and p.get("total") == 2 and len(p.get("checkingUsers") or []) >= 1 for p in progress_events)
    assert any(p.get("done") == 1 and p.get("total") == 2 and p.get("finishedUser") in {"Model_A", "Model_B"} for p in progress_events)
    final_prog = progress_events[-1]
    assert final_prog.get("done") == 2
    assert final_prog.get("total") == 2
    assert final_prog.get("active") is False
    assert final_prog.get("finished") is True
    assert final_prog.get("checkingUsers") == []

    diff_events = [d for ev, d in emitted if ev == "presence_diff"]
    assert len(diff_events) == 1
    assert set(diff_events[0].get("changes", {}).keys()) == {"Model_A", "Model_B"}

    ui_events = [(ev, d) for ev, d in emitted if ev in ("presence_refresh_progress", "presence_diff")]
    raw_ui = json.dumps(ui_events)
    assert "unblockedProxyUrl" not in raw_ui
    assert "user:pass" not in raw_ui


@pytest.mark.asyncio
async def test_geoban_sticky_offline_fetches_status_changed_at_and_persists_meta(tmp_path: Path) -> None:
    from src.resolver import StreamResolver

    pool = DriveAccountPool()
    sess_mgr = SmartSessionManager(base_sessions_dir=tmp_path / "sessions")
    mgr = RecordJobManager(session_manager=sess_mgr, drive_pool=pool)
    resolver = StreamResolver()
    watcher = CloudPresenceWatcher(mgr, resolver, config_file=tmp_path / "cloud_geoban_last.json")

    watcher.update_config({
        "streamers": [{"platform": "stripchat", "username": "Embes-Damdang", "loved": True}],
        "settings": {"autoDownloadEnabled": False, "autoPublicProxyEnabled": True},
        "meta": {
            "Embes-Damdang": {
                "modelId": "275415382",
                "unblockedProxyUrl": "http://10.99.1.1:8080",
                "unblockedProxyId": "auto_us_1",
                "unblockedRegion": "US",
            }
        },
    })

    geo_html = (
        '<script>window.__PRELOADED_STATE__ = '
        '{"viewCamBase":{"model":null,"error":{"type":"geoBanned","model":{"id":275415382,"username":"Embes-Damdang"}}},'
        '"viewCam":{"isCamAvailable":false,"model":null}};</script>'
    )
    unblocked_offline_html = (
        '<script>window.__PRELOADED_STATE__ = '
        '{"viewCamBase":{"model":{"id":275415382,"username":"Embes-Damdang","status":"off","isLive":false,"statusChangedAt":"2026-12-14T18:30:00Z"},"error":null},'
        '"viewCam":{"isCamAvailable":false,"model":{"id":275415382,"username":"Embes-Damdang"}}};</script>'
    )
    newer_offline_html = (
        '<script>window.__PRELOADED_STATE__ = '
        '{"viewCamBase":{"model":{"id":275415382,"username":"Embes-Damdang","status":"off","isLive":false,"statusChangedAt":"2026-12-15T01:15:00Z"},"error":null},'
        '"viewCam":{"isCamAvailable":false,"model":{"id":275415382,"username":"Embes-Damdang"}}};</script>'
    )

    proxy_hits: list[str] = []
    use_newer = False

    async def fake_direct(url: str, headers=None, *, prefer_curl=False):
        if "/api/front/models/275415382" in url:
            return 200, '{"id":275415382,"username":"Embes-Damdang","status":"off","isLive":false,"isOnline":false}', url
        return 200, geo_html, url

    async def fake_proxy(url: str, proxy_url: str, headers=None, *, prefer_curl=False, timeout_sec=3.8):
        proxy_hits.append(proxy_url)
        return 200, (newer_offline_html if use_newer else unblocked_offline_html), url

    resolver._http_get_with_url = fake_direct  # type: ignore[method-assign]
    resolver._http_get_via_proxy = fake_proxy  # type: ignore[method-assign]

    try:
        # 1. Boot check with pre-pinned sticky US proxy probes sticky ONCE (1 hop) to recover statusChangedAt
        diff1 = await watcher.tick_once(force_all=True, emit_unchanged=True)
        expected_ts_1 = 1797273000000  # 2026-12-14T18:30:00Z
        assert diff1["Embes-Damdang"]["isOnline"] is False
        assert diff1["Embes-Damdang"]["unblockedRegion"] == "US"
        assert diff1["Embes-Damdang"]["statusChangedAt"] == expected_ts_1
        assert watcher.config["meta"]["Embes-Damdang"]["statusChangedAt"] == expected_ts_1
        assert proxy_hits == ["http://10.99.1.1:8080"]

        # 2. Subsequent regular poll uses ZERO proxy requests while preserving statusChangedAt
        proxy_hits.clear()
        diff2 = await watcher.tick_once(force_all=True, emit_unchanged=True)
        assert diff2["Embes-Damdang"]["statusChangedAt"] == expected_ts_1
        assert proxy_hits == []

        # 3. Manual single-streamer refresh (target_usernames) probes sticky proxy and refreshes statusChangedAt
        use_newer = True
        diff3 = await watcher.tick_once(force_all=True, target_usernames={"embes-damdang"}, emit_unchanged=True)
        expected_ts_2 = 1797297300000  # 2026-12-15T01:15:00Z
        assert diff3["Embes-Damdang"]["statusChangedAt"] == expected_ts_2
        assert watcher.config["meta"]["Embes-Damdang"]["statusChangedAt"] == expected_ts_2
        assert proxy_hits == ["http://10.99.1.1:8080"]
    finally:
        await resolver.close()


@pytest.mark.asyncio
async def test_stripchat_recovers_720p_source_when_is_source_preset_false_and_sacdnssedge_drops_source() -> None:
    from src.resolver import StreamResolver

    resolver = StreamResolver()
    html = (
        '<script>window.__PRELOADED_STATE__ = '
        '{"viewCamBase":{"model":{"id":189387750,"username":"Yuyouwei-","status":"public","isLive":true,"streamName":"189387750"},'
        '"broadcastSettings":{"fps":30,"width":1280,"height":720,"isSourcePreset":false,"presets":["480p","240p","160p_blurred"]}},'
        '"viewCam":{"isCamAvailable":true,"model":{"id":189387750,"username":"Yuyouwei-"}}};</script>'
    )

    async def fake_direct(url: str, headers=None, *, prefer_curl=False):
        if "stripchat.com/Yuyouwei-" in url or "stripchat.global/Yuyouwei-" in url:
            return 200, html, url
        # Simulate edge-hls.doppiocdn.org/.com master playlists failing transiently while sacdnssedge returns 480p+240p only
        if "edge-hls.doppiocdn." in url:
            return 502, "", url
        if "edge-hls.sacdnssedge.com" in url:
            return (
                200,
                "#EXTM3U\n"
                '#EXT-X-STREAM-INF:BANDWIDTH=1373081,RESOLUTION=854x480,FRAME-RATE=30.000,NAME="480p"\n'
                "https://media-hls.sacdnssedge.com/b-hls-15/189387750/189387750_480p.m3u8\n"
                '#EXT-X-STREAM-INF:BANDWIDTH=634163,RESOLUTION=426x240,FRAME-RATE=30.000,NAME="240p"\n'
                "https://media-hls.sacdnssedge.com/b-hls-15/189387750/189387750_240p.m3u8\n",
                url,
            )
        # sacdnssedge omits source (404), whereas media-hls.doppiocdn.org/b-hls-15/.../189387750.m3u8 serves 720p source!
        if "media-hls.sacdnssedge.com/b-hls-15/189387750/189387750.m3u8" in url:
            return 404, "", url
        if "media-hls.doppiocdn.org/b-hls-15/189387750/189387750.m3u8" in url:
            return 200, "#EXTM3U\n#EXT-X-TARGETDURATION:2\n#EXTINF:2.0,\nseg0.ts\n", url
        return 404, "", url

    resolver._http_get_with_url = fake_direct  # type: ignore[method-assign]
    try:
        pres = await resolver.fetch_presence("Yuyouwei-", "stripchat")
        assert pres["ok"] is True
        assert pres["maxQuality"] == "720p"

        resolved = await resolver.resolve_stream_url("Yuyouwei-", "stripchat", "best")
        assert resolved["online"] is True
        assert resolved["qualityLabel"] == "720p (nguồn)"
        assert "media-hls.doppiocdn.org/b-hls-15/189387750/189387750.m3u8" in resolved["qualityUrl"]
    finally:
        await resolver.close()


@pytest.mark.asyncio
async def test_stripchat_retries_warmup_when_master_initially_omits_source_below_broadcast_height() -> None:
    from src.resolver import StreamResolver

    resolver = StreamResolver()
    html = (
        '<script>window.__PRELOADED_STATE__ = '
        '{"viewCamBase":{"model":{"id":189387750,"username":"Yuyouwei-","status":"public","isLive":true,"streamName":"189387750"},'
        '"broadcastSettings":{"fps":30,"width":1280,"height":720,"isSourcePreset":false,"presets":["480p","240p"]}},'
        '"viewCam":{"isCamAvailable":true,"model":{"id":189387750,"username":"Yuyouwei-"}}};</script>'
    )
    doppio_master_hits = 0

    async def fake_direct(url: str, headers=None, *, prefer_curl=False):
        nonlocal doppio_master_hits
        if "stripchat.com/Yuyouwei-" in url:
            return 200, html, url
        if "edge-hls.doppiocdn.org/hls/189387750/master/189387750_auto.m3u8" in url:
            doppio_master_hits += 1
            if doppio_master_hits == 1:
                return (
                    200,
                    "#EXTM3U\n"
                    '#EXT-X-STREAM-INF:BANDWIDTH=1373081,RESOLUTION=854x480,NAME="480p"\n'
                    "https://media-hls.doppiocdn.org/b-hls-15/189387750/189387750_480p.m3u8\n",
                    url,
                )
            return (
                200,
                "#EXTM3U\n"
                '#EXT-X-STREAM-INF:BANDWIDTH=2952294,RESOLUTION=1280x720,NAME="source"\n'
                "https://media-hls.doppiocdn.org/b-hls-15/189387750/189387750.m3u8\n"
                '#EXT-X-STREAM-INF:BANDWIDTH=1373081,RESOLUTION=854x480,NAME="480p"\n'
                "https://media-hls.doppiocdn.org/b-hls-15/189387750/189387750_480p.m3u8\n",
                url,
            )
        if "edge-hls.doppiocdn." in url or "edge-hls.sacdnssedge.com" in url:
            return 404, "", url
        if "media-hls.doppiocdn.org/b-hls-15/189387750/189387750.m3u8" in url:
            if doppio_master_hits == 1:
                return 404, "", url
            return 200, "#EXTM3U\n#EXT-X-TARGETDURATION:2\n#EXTINF:2.0,\nseg0.ts\n", url
        return 404, "", url

    resolver._http_get_with_url = fake_direct  # type: ignore[method-assign]
    try:
        resolved = await resolver.resolve_stream_url("Yuyouwei-", "stripchat", "Auto")
        assert resolved["online"] is True
        assert resolved["qualityLabel"] == "Auto (720p (nguồn))"
        assert "189387750.m3u8" in resolved["qualityUrl"]
        assert "480p" not in resolved["qualityUrl"]
    finally:
        await resolver.close()


@pytest.mark.asyncio
async def test_resolve_fresh_stream_treats_nested_auto_label_as_best(tmp_path: Path) -> None:
    sess_mgr = SmartSessionManager(base_sessions_dir=tmp_path / "sessions")
    mgr = RecordJobManager(session_manager=sess_mgr)
    seen_targets: list[str] = []

    async def fake_resolve(username: str, platform: str, quality_label: str) -> dict:
        seen_targets.append(quality_label)
        return {
            "online": True,
            "qualityUrl": "https://media-hls.doppiocdn.org/b-hls-15/189387750/189387750.m3u8",
            "qualityLabel": "720p (nguồn)",
        }

    mgr.local_resolve_fn = fake_resolve
    job = RecordJobState(
        job_id="rec_auto_nested",
        session_id="sess_auto_nested",
        username="Yuyouwei-",
        platform="stripchat",
        quality_label="Auto (480p)",
        quality_url="",
        options={},
    )
    res = await mgr._resolve_fresh_stream(job)
    assert res is not None
    assert seen_targets == ["best"]


@pytest.mark.asyncio
async def test_stripchat_source_master_always_attaches_pkey_and_rejects_mouflon_advert() -> None:
    from src.resolver import (
        DEFAULT_PLAYER_KEY,
        StreamResolver,
        is_valid_live_hls_playlist,
        normalize_stripchat_hls_url,
    )

    mouflon_ad = (
        "#EXTM3U\n"
        "#EXT-X-MOUFLON-ADVERT\n"
        "#EXT-X-VERSION:7\n"
        "#EXT-X-PLAYLIST-TYPE:VOD\n"
        '#EXT-X-MAP:URI="https://media-hls.doppiocdn.org/b-hls-05/cpa/v4/init.mp4"\n'
        "#EXTINF:12.033333,\n"
        "https://media-hls.doppiocdn.org/b-hls-05/cpa/v4/chunk_000.m4s\n"
        "#EXT-X-ENDLIST\n"
    )
    assert is_valid_live_hls_playlist(mouflon_ad) is False
    assert is_valid_live_hls_playlist("#EXTM3U\n#EXTINF:2.0,\nseg0.mp4\n") is True

    # Strip psch=v2 decoy key and enforce standard pkey
    v2_url = "https://media-hls.sacdnssedge.com/b-hls-24/220187311/220187311_1080p60.m3u8?psch=v2&pkey=Ook7quaiNgiyuhai"
    norm_v2 = normalize_stripchat_hls_url(v2_url, DEFAULT_PLAYER_KEY)
    assert "psch=v2" not in norm_v2
    assert f"pkey={DEFAULT_PLAYER_KEY}" in norm_v2
    assert "playlistType=standard" in norm_v2

    resolver = StreamResolver()
    html = (
        '<script>window.__PRELOADED_STATE__ = '
        '{"config":{"data":{"mmpVersion":"v2.16.1"}},'
        '"viewCamBase":{"model":{"id":275415382,"username":"Embes-Damdang","status":"public","isLive":true,"streamName":"275415382"},'
        '"broadcastSettings":{"fps":30,"width":1920,"height":1080,"isSourcePreset":true,"presets":["1080p","720p","480p"]}},'
        '"viewCam":{"isCamAvailable":true,"model":{"id":275415382,"username":"Embes-Damdang"}}};</script>'
    )

    async def fake_direct(url: str, headers=None, *, prefer_curl=False):
        if "stripchat.com/Embes-Damdang" in url:
            return 200, html, url
        if "mmp.doppiocdn.com/player/mmp/v2.16.1/main.js" in url:
            return 200, f't.searchParams.set("pkey","{DEFAULT_PLAYER_KEY}")', url
        if "_auto.m3u8" in url and f"pkey={DEFAULT_PLAYER_KEY}" in url:
            return (
                200,
                "#EXTM3U\n"
                '#EXT-X-STREAM-INF:BANDWIDTH=6450892,RESOLUTION=1920x1080,FRAME-RATE=30.000,NAME="1080p"\n'
                f"https://media-hls.doppiocdn.org/b-hls-05/275415382/275415382_1080p.m3u8?playlistType=standard&pkey={DEFAULT_PLAYER_KEY}&preferredVideoCodec=h264\n",
                url,
            )
        if "/master/275415382.m3u8" in url:
            # Verify master/{stream_name}.m3u8 is requested WITH pkey!
            if f"pkey={DEFAULT_PLAYER_KEY}" in url:
                return (
                    200,
                    "#EXTM3U\n"
                    '#EXT-X-STREAM-INF:BANDWIDTH=6873292,RESOLUTION=1920x1080,FRAME-RATE=30.000,NAME="source"\n'
                    f"https://media-hls.doppiocdn.org/b-hls-05/275415382/275415382.m3u8?playlistType=standard&pkey={DEFAULT_PLAYER_KEY}&preferredVideoCodec=h264\n",
                    url,
                )
            return (
                200,
                "#EXTM3U\n"
                '#EXT-X-STREAM-INF:BANDWIDTH=6873292,RESOLUTION=1920x1080,FRAME-RATE=30.000,NAME="source"\n'
                "https://media-hls.doppiocdn.org/b-hls-05/275415382/275415382.m3u8?playlistType=standard&preferredVideoCodec=h264\n",
                url,
            )
        if "media-hls.doppiocdn.org/b-hls-05/275415382/275415382.m3u8" in url:
            if f"pkey={DEFAULT_PLAYER_KEY}" not in url:
                return 200, mouflon_ad, url
            return 200, "#EXTM3U\n#EXT-X-TARGETDURATION:8\n#EXTINF:8.0,\nseg1.mp4\n", url
        return 404, "", url

    resolver._http_get_with_url = fake_direct  # type: ignore[method-assign]
    try:
        resolved = await resolver.resolve_stream_url("Embes-Damdang", "stripchat", "1080p (nguồn)")
        assert resolved["online"] is True
        assert resolved["qualityLabel"] == "1080p (nguồn)"
        assert f"pkey={DEFAULT_PLAYER_KEY}" in resolved["qualityUrl"]
    finally:
        await resolver.close()


@pytest.mark.asyncio
async def test_short_code0_vod_stub_does_not_reset_reconnect_budget_forever(tmp_path: Path, monkeypatch) -> None:
    from src.recorder import hls_recorder as hr

    sess_mgr = SmartSessionManager(base_sessions_dir=tmp_path / "sessions")
    mgr = RecordJobManager(session_manager=sess_mgr)
    hr._get_ffmpeg_hls_extra_args()

    spawned_urls: list[str] = []

    class InstantVodEofPopen:
        def __init__(self, cmd, **kwargs):
            idx_i = cmd.index("-i")
            spawned_urls.append(cmd[idx_i + 1])
            raw_pattern = Path(cmd[-1])
            prefix = raw_pattern.name.replace("%03d.mkv", "")
            # Simulate 520 KB Mouflon CPA advert VOD finishing immediately with exit code 0
            (raw_pattern.parent / f"{prefix}001.mkv").write_bytes(b"a" * (520 * 1024))
            self.stderr = None

        def poll(self):
            return 0

        def terminate(self):
            pass

        def wait(self):
            return 0

    async def fast_sleep(_sec: float) -> None:
        return None

    monkeypatch.setattr(hr.subprocess, "Popen", InstantVodEofPopen)
    monkeypatch.setattr(hr.asyncio, "sleep", fast_sleep)
    monkeypatch.setattr(
        hr,
        "probe_media_info",
        lambda p: {"valid": True, "duration": 12.03, "size": p.stat().st_size, "signature": "h264:1920x1080"},
    )

    mgr.local_resolve_fn = AsyncMock(
        return_value={
            "online": True,
            "qualityUrl": "https://media-hls.doppiocdn.org/b-hls-05/275415382/275415382.m3u8?playlistType=standard",
            "qualityLabel": "1080p (nguồn)",
        }
    )

    upload_calls: list[str] = []

    async def spy_upload(_sess, _local_path, remote_name, *_args, **_kwargs):
        upload_calls.append(remote_name)
        return {"fileId": "fid_1", "size": 100, "driveAccountId": "acc1", "driveAccountEmail": "a@gmail.com"}

    monkeypatch.setattr(mgr, "_upload_file_with_pool", spy_upload)

    job = mgr.start_record({
        "username": "Embes-Damdang",
        "platform": "stripchat",
        "qualityUrl": "https://media-hls.doppiocdn.org/b-hls-05/275415382/275415382.m3u8?playlistType=standard",
        "qualityLabel": "1080p (nguồn)",
        "options": {"maxReconnects": 3, "minPartSeconds": 20},
    })

    await asyncio.wait_for(mgr._tasks[job.job_id], timeout=5.0)
    # Must terminate after maxReconnects + 1 spawns (4 total), NEVER loop (1/3) forever, and upload 0 fake advert stubs!
    assert len(spawned_urls) == 4
    assert all("pkey=" in u for u in spawned_urls)
    assert upload_calls == []
    assert any("(2/3)" in ln for ln in job.logs)
    assert any("(3/3)" in ln for ln in job.logs)


@pytest.mark.asyncio
async def test_manual_stop_suppresses_watcher_auto_record_until_streamer_goes_offline(tmp_path: Path) -> None:
    pool = DriveAccountPool()
    pool.accounts["acc1"] = DriveAccount(id="acc1", email="t@gmail.com", accessToken="tok", quotaTotal=10**10, quotaFree=10**10)
    mgr = RecordJobManager(session_manager=SmartSessionManager(base_sessions_dir=tmp_path / "s"), drive_pool=pool)
    started: list[str] = []

    def fake_start(payload: dict) -> RecordJobState:
        started.append(payload["username"])
        j = RecordJobState(
            job_id=f"rec_{len(started)}",
            session_id="sess_1",
            username=payload["username"],
            platform="stripchat",
            quality_label="1080p",
            quality_url="https://cdn/1.m3u8",
            status="recording",
        )
        mgr.jobs[j.job_id] = j
        return j

    mgr.start_record = fake_start  # type: ignore[method-assign]
    watcher = CloudPresenceWatcher(mgr, config_file=tmp_path / "cfg_stop.json")
    watcher.update_config({
        "streamers": [{"platform": "stripchat", "username": "Embes-Damdang"}],
        "settings": {"autoDownloadEnabled": True, "autoDownloadStreamers": ["Embes-Damdang"]},
    })
    watcher.resolver.resolve_stream_url = AsyncMock(return_value={
        "online": True,
        "qualityUrl": "https://cdn/1.m3u8",
        "qualityLabel": "1080p",
    })

    # User manually stopped Embes-Damdang while she is STILL online -> watcher must NOT auto-restart!
    watcher.mark_manual_stop("Embes-Damdang")
    watcher.resolver.fetch_presence = AsyncMock(return_value={
        "ok": True,
        "username": "Embes-Damdang",
        "platform": "stripchat",
        "isOnline": True,
        "isLive": True,
    })
    await watcher.tick_once(force_all=True)
    assert started == []

    # Once Embes-Damdang goes offline, manual-stop suppression resets so her next live session auto-records!
    watcher.resolver.fetch_presence = AsyncMock(return_value={
        "ok": True,
        "username": "Embes-Damdang",
        "platform": "stripchat",
        "isOnline": False,
        "isLive": False,
    })
    await watcher.tick_once(force_all=True)
    assert "embes-damdang" not in watcher.manually_stopped_streamers

    watcher.resolver.fetch_presence = AsyncMock(return_value={
        "ok": True,
        "username": "Embes-Damdang",
        "platform": "stripchat",
        "isOnline": True,
        "isLive": True,
    })
    await watcher.tick_once(force_all=True)
    assert started == ["Embes-Damdang"]


@pytest.mark.asyncio
async def test_preferred_quality_caps_at_1080p_and_falls_back_720p_then_2k_before_480p() -> None:
    from src.resolver import StreamResolver, find_matching_quality, preferred_quality_sort_key

    # 1. [480, 720, 1080, 2K (1440p source)] -> must pick 1080p over 2K source!
    q_all = [
        {"label": "480p", "height": 480, "resolution": "854x480", "fps": 30, "bandwidth": 1500000},
        {"label": "720p", "height": 720, "resolution": "1280x720", "fps": 30, "bandwidth": 2500000},
        {"label": "1080p", "height": 1080, "resolution": "1920x1080", "fps": 30, "bandwidth": 4500000},
        {"label": "1440p (nguồn)", "height": 1440, "resolution": "2560x1440", "fps": 60, "bandwidth": 9500000, "isSource": True},
    ]
    q_all_sorted = sorted(q_all, key=preferred_quality_sort_key, reverse=True)
    assert q_all_sorted[0]["label"] == "1080p"
    assert find_matching_quality(q_all_sorted, "best")["label"] == "1080p"

    # 2. [480, 720, 2K (1440p), 4K (2160p)] (no 1080p) -> must pick 720p over 2K/4K and 480p!
    q_no_1080 = [
        {"label": "480p", "height": 480, "resolution": "854x480", "fps": 30, "bandwidth": 1500000},
        {"label": "720p", "height": 720, "resolution": "1280x720", "fps": 30, "bandwidth": 2500000},
        {"label": "1440p", "height": 1440, "resolution": "2560x1440", "fps": 60, "bandwidth": 8500000},
        {"label": "2160p (nguồn)", "height": 2160, "resolution": "3840x2160", "fps": 60, "bandwidth": 15000000, "isSource": True},
    ]
    q_no_1080_sorted = sorted(q_no_1080, key=preferred_quality_sort_key, reverse=True)
    assert q_no_1080_sorted[0]["label"] == "720p"

    # 3. [480, 2K (1440p), 4K (2160p)] (neither 1080p nor 720p) -> must pick 2K (1440p), NOT 480p and NOT 4K!
    q_no_hd = [
        {"label": "480p", "height": 480, "resolution": "854x480", "fps": 30, "bandwidth": 1500000},
        {"label": "2160p (nguồn)", "height": 2160, "resolution": "3840x2160", "fps": 60, "bandwidth": 15000000, "isSource": True},
        {"label": "1440p", "height": 1440, "resolution": "2560x1440", "fps": 30, "bandwidth": 7500000},
    ]
    q_no_hd_sorted = sorted(q_no_hd, key=preferred_quality_sort_key, reverse=True)
    assert q_no_hd_sorted[0]["label"] == "1440p"

    # 4. Vertical mobile Full HD (1080x1920) is true 1080p (short side 1080), NOT 2K/4K -> must beat 720x1280!
    q_vertical = [
        {"label": "1280p", "height": 1280, "resolution": "720x1280", "fps": 30, "bandwidth": 2500000},
        {"label": "1920p (nguồn)", "height": 1920, "resolution": "1080x1920", "fps": 30, "bandwidth": 4500000, "isSource": True},
    ]
    q_vertical_sorted = sorted(q_vertical, key=preferred_quality_sort_key, reverse=True)
    assert q_vertical_sorted[0]["resolution"] == "1080x1920"

    # 5. End-to-end Stripchat 2K stream (Myvy_vii 2560x1440) with 720p + 480p in master -> Auto/best picks 720p (or 1080p if probed)
    resolver = StreamResolver()
    html_2k = (
        '<script>window.__PRELOADED_STATE__ = '
        '{"viewCamBase":{"model":{"id":199999999,"username":"Myvy_vii","status":"public","isLive":true,"streamName":"199999999"},'
        '"broadcastSettings":{"fps":30,"width":2560,"height":1440,"isSourcePreset":true,"presets":["720p","480p"]}},'
        '"viewCam":{"isCamAvailable":true,"model":{"id":199999999,"username":"Myvy_vii"}}};</script>'
    )

    async def fake_direct(url: str, headers=None, *, prefer_curl=False):
        if "stripchat.com/Myvy_vii" in url:
            return 200, html_2k, url
        if "/master/199999999" in url:
            return (
                200,
                "#EXTM3U\n"
                '#EXT-X-STREAM-INF:BANDWIDTH=8900000,RESOLUTION=2560x1440,NAME="source"\n'
                "https://media-hls.doppiocdn.org/b-hls-12/199999999/199999999.m3u8\n"
                '#EXT-X-STREAM-INF:BANDWIDTH=2600000,RESOLUTION=1280x720,NAME="720p"\n'
                "https://media-hls.doppiocdn.org/b-hls-12/199999999/199999999_720p.m3u8\n"
                '#EXT-X-STREAM-INF:BANDWIDTH=1400000,RESOLUTION=854x480,NAME="480p"\n'
                "https://media-hls.doppiocdn.org/b-hls-12/199999999/199999999_480p.m3u8\n",
                url,
            )
        return 404, "", url

    resolver._http_get_with_url = fake_direct  # type: ignore[method-assign]
    try:
        res_best = await resolver.resolve_stream_url("Myvy_vii", "stripchat", "best")
        assert res_best["online"] is True
        assert res_best["qualityLabel"] == "720p"
        assert "_720p.m3u8" in res_best["qualityUrl"]

        res_auto = await resolver.resolve_stream_url("Myvy_vii", "stripchat", "Auto")
        assert res_auto["qualityLabel"] == "Auto (720p)"
        assert "_720p.m3u8" in res_auto["qualityUrl"]
    finally:
        await resolver.close()


@pytest.mark.asyncio
async def test_p2p_transition_stops_recording_without_manual_lock_and_close_grace_session_prevents_reuse(tmp_path: Path) -> None:
    sm = SmartSessionManager(base_sessions_dir=tmp_path / "sessions")
    pool = DriveAccountPool()
    pool.accounts["acc1"] = DriveAccount(id="acc1", email="t@gmail.com", accessToken="tok", quotaTotal=10**10, quotaFree=10**10)
    mgr = RecordJobManager(session_manager=sm, drive_pool=pool)

    sess1, _ = sm.resolve_or_create_session("stripchat", "P2pStreamer", quality_label="1080p")
    rec_job = RecordJobState(
        job_id="rec_p2p_1",
        session_id=sess1.session_id,
        username="P2pStreamer",
        platform="stripchat",
        quality_label="1080p",
        quality_url="https://cdn/1.m3u8",
        status="recording",
    )
    mgr.jobs[rec_job.job_id] = rec_job

    stopped_calls: list[tuple[str, bool]] = []

    def spy_stop(target: str, *, finalize: bool = False) -> bool:
        stopped_calls.append((target, finalize))
        rec_job.status = "completed"
        rec_job.step = "grace_period"
        sess1.status = "grace_period"
        sm.save_session(sess1)
        return True

    mgr.stop_record = spy_stop  # type: ignore[method-assign]

    watcher = CloudPresenceWatcher(mgr, config_file=tmp_path / "cfg_p2p.json")
    watcher.update_config({
        "streamers": [{"platform": "stripchat", "username": "P2pStreamer"}],
        "settings": {"autoDownloadEnabled": True, "autoDownloadStreamers": ["P2pStreamer"]},
    })

    # 1. Streamer switches from public -> P2P (isOnline: False, isLive: True, roomStatus: "p2p")
    watcher.resolver.fetch_presence = AsyncMock(return_value={
        "ok": True,
        "username": "P2pStreamer",
        "platform": "stripchat",
        "isOnline": False,
        "isLive": True,
        "roomStatus": "p2p",
    })
    await watcher.tick_once(force_all=True)
    assert stopped_calls == [("P2pStreamer", False)]
    assert "p2pstreamer" not in watcher.manually_stopped_streamers

    # 2. User triggers Merge while streamer is in P2P -> Relay sends close_grace_session -> marks sess1 completed!
    assert mgr.close_grace_session(sess1.session_id) is True
    assert sm.get(sess1.session_id).status == "completed"

    # 3. Streamer returns to public 2 minutes later -> creates a brand-new session folder instead of reusing merged sess1!
    sess2, resumed = sm.resolve_or_create_session("stripchat", "P2pStreamer", quality_label="1080p")
    assert resumed is False
    assert sess2.session_id != sess1.session_id











