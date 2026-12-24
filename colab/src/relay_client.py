from __future__ import annotations

import asyncio
import base64
import json
import os
from pathlib import Path
import random
import shutil
import struct
import time
from typing import Any
from urllib.parse import quote, urlsplit, urlunsplit

import httpx

from .config import BASE_DIR, COLAB_RELAY_ROOM_ID, COLAB_RELAY_TOKEN, COLAB_RELAY_URL, ENV_NAME, PUBLIC_URL
from .merger import get_disk_free
from .preview import ColabPreviewManager
from .recorder.hls_recorder import RecordJobManager
from .resolver import StreamResolver

STABLE_CONNECTION_SECONDS = 15.0
PROCESS_STARTED_AT = time.time()
VIEWER_BATCH_INTERVAL_SEC = 3.0
NO_VIEWER_RECORDING_BATCH_INTERVAL_SEC = 50.0
IDLE_BATCH_INTERVAL_SEC = 150.0
BATCH_MAX_BUFFERED_LOG_LINES = 25
WS_PING_INTERVAL_SEC = 45.0
WS_PING_TIMEOUT_SEC = 105.0


def _read_system_load() -> dict[str, Any]:
    cpu_pct = 0.0
    if hasattr(os, "getloadavg"):
        try:
            cores = max(1, os.cpu_count() or 1)
            cpu_pct = round(min(100.0, (os.getloadavg()[0] / cores) * 100.0), 1)
        except Exception:
            cpu_pct = 0.0

    ram_total = 0
    ram_free = 0
    ram_pct = 0.0
    meminfo = Path("/proc/meminfo")
    if meminfo.is_file():
        try:
            vals: dict[str, int] = {}
            for line in meminfo.read_text(encoding="utf-8", errors="ignore").splitlines():
                parts = line.split()
                if len(parts) >= 2 and parts[0].endswith(":"):
                    vals[parts[0][:-1]] = int(parts[1]) * 1024
            ram_total = vals.get("MemTotal", 0)
            ram_free = vals.get("MemAvailable", vals.get("MemFree", 0))
            if ram_total > 0:
                ram_pct = round(max(0.0, min(100.0, ((ram_total - ram_free) / ram_total) * 100.0)), 1)
        except Exception:
            pass

    disk_total = 0
    try:
        du = shutil.disk_usage(BASE_DIR)
        disk_total = int(du.total)
    except Exception:
        pass

    return {
        "cpuLoadPct": cpu_pct,
        "ramTotalBytes": ram_total,
        "ramFreeBytes": ram_free,
        "ramUsedPct": ram_pct,
        "diskTotalBytes": disk_total,
    }


def _ws_url() -> str:
    raw = (COLAB_RELAY_URL or "").strip().rstrip("/")
    if not raw:
        return ""
    if "://" not in raw:
        raw = "https://" + raw
    parsed = urlsplit(raw)
    scheme = "wss" if parsed.scheme == "https" else "ws"
    return urlunsplit(
        (
            scheme,
            parsed.netloc,
            "/api/colab-relay/ws",
            f"room={quote(COLAB_RELAY_ROOM_ID)}&role=colab&token={quote(COLAB_RELAY_TOKEN)}",
            "",
        )
    )


def _http_batch_url() -> str:
    raw = (COLAB_RELAY_URL or "").strip().rstrip("/")
    if not raw:
        return ""
    if "://" not in raw:
        raw = "https://" + raw
    parsed = urlsplit(raw)
    scheme = "https" if parsed.scheme in {"https", "wss"} else "http"
    return urlunsplit(
        (
            scheme,
            parsed.netloc,
            "/api/colab-relay/colab/batch",
            f"room={quote(COLAB_RELAY_ROOM_ID)}&token={quote(COLAB_RELAY_TOKEN)}",
            "",
        )
    )


class RelayBatchBuffer:
    """Coalesces Colab job_delta logs, presence_diff, and events for HTTP POST batching."""

    def __init__(self) -> None:
        self.job_deltas: dict[str, dict[str, Any]] = {}
        self.presence_snapshot: dict[str, Any] | None = None
        self.presence_diff: dict[str, Any] = {}
        self.events: list[dict[str, Any]] = []

    def has_data(self) -> bool:
        return bool(
            self.job_deltas
            or self.presence_snapshot is not None
            or self.presence_diff
            or self.events
        )

    def total_log_lines(self) -> int:
        return sum(len(d.get("logsDelta") or []) for d in self.job_deltas.values())

    def add_job_delta(self, job_id: str, delta: dict[str, Any]) -> int:
        jid = str(job_id or delta.get("jobId") or delta.get("id") or "").strip()
        if not jid:
            return self.total_log_lines()
        existing = self.job_deltas.get(jid)
        incoming_logs = [str(l) for l in (delta.get("logsDelta") or []) if l is not None and str(l) != ""]
        clean = {k: v for k, v in delta.items() if k != "logsDelta"}
        if existing is None:
            self.job_deltas[jid] = {**clean, "jobId": jid, "logsDelta": incoming_logs}
        else:
            merged_logs = list(existing.get("logsDelta") or [])
            if incoming_logs:
                merged_logs.extend(incoming_logs)
                if len(merged_logs) > 1000:
                    merged_logs = merged_logs[-1000:]
            existing.update(clean)
            existing["jobId"] = jid
            existing["logsDelta"] = merged_logs
        return self.total_log_lines()

    def add_presence_diff(self, changes: dict[str, Any]) -> None:
        if not isinstance(changes, dict):
            return
        for uname, val in changes.items():
            if val is None or not isinstance(val, dict):
                self.presence_diff[uname] = val
            else:
                prev = self.presence_diff.get(uname)
                if isinstance(prev, dict):
                    self.presence_diff[uname] = {**prev, **val}
                else:
                    self.presence_diff[uname] = dict(val)

    def set_presence_snapshot(self, items: dict[str, Any]) -> None:
        self.presence_snapshot = dict(items or {})
        self.presence_diff.clear()

    def add_event(self, event_type: str, data: dict[str, Any]) -> None:
        self.events.append({"type": event_type, **data, "environment": ENV_NAME})

    def pop_payload(self, heartbeat_data: dict[str, Any]) -> dict[str, Any]:
        deltas_list = [{"jobId": jid, "delta": d} for jid, d in self.job_deltas.items()]
        snap = self.presence_snapshot
        pdiff = dict(self.presence_diff)
        evs = list(self.events)
        self.job_deltas.clear()
        self.presence_snapshot = None
        self.presence_diff.clear()
        self.events.clear()
        payload: dict[str, Any] = {"heartbeat": heartbeat_data}
        if deltas_list:
            payload["jobDeltas"] = deltas_list
        if snap is not None:
            payload["presenceSnapshot"] = snap
        if pdiff:
            payload["presenceDiff"] = pdiff
        if evs:
            payload["events"] = evs
        return payload

    def restore_payload(self, payload: dict[str, Any]) -> None:
        for item in reversed(payload.get("jobDeltas") or []):
            jid = str(item.get("jobId") or "")
            delta = item.get("delta") or {}
            if not jid:
                continue
            prev_logs = [str(l) for l in (delta.get("logsDelta") or [])]
            cur = self.job_deltas.get(jid)
            if cur is None:
                self.job_deltas[jid] = {**delta, "jobId": jid, "logsDelta": prev_logs}
            else:
                cur_logs = list(cur.get("logsDelta") or [])
                combined = (prev_logs + cur_logs)[-1000:]
                restored = {**delta, **cur, "jobId": jid, "logsDelta": combined}
                self.job_deltas[jid] = restored
        if payload.get("presenceSnapshot") is not None and self.presence_snapshot is None:
            self.presence_snapshot = payload["presenceSnapshot"]
        if payload.get("presenceDiff"):
            merged_p = dict(payload["presenceDiff"])
            merged_p.update(self.presence_diff)
            self.presence_diff = merged_p
        if payload.get("events"):
            self.events = list(payload["events"]) + self.events


def get_server_metrics(manager: RecordJobManager | None = None, watcher: Any = None) -> dict[str, Any]:
    sys_load = _read_system_load()
    active_jobs = manager.active_job_count() if manager else 0
    active_rec = manager.active_recording_count() if manager and hasattr(manager, "active_recording_count") else active_jobs
    pending_up = manager.pending_upload_parts_count() if manager and hasattr(manager, "pending_upload_parts_count") else 0
    speed_bps = manager.total_speed_bps() if manager and hasattr(manager, "total_speed_bps") else 0.0
    draining = bool(getattr(manager, "draining", False)) if manager else False
    assigned_cnt = watcher.assigned_count() if watcher and hasattr(watcher, "assigned_count") else 0
    online_cnt = watcher.online_assigned_count() if watcher and hasattr(watcher, "online_assigned_count") else 0
    has_drive = bool(manager and manager.drive_pool and manager.drive_pool.accounts)
    return {
        "diskFreeBytes": get_disk_free(BASE_DIR),
        **sys_load,
        "ffmpegAvailable": bool(shutil.which("ffmpeg")),
        "environment": ENV_NAME,
        "activeJobs": active_jobs,
        "activeRecordings": active_rec,
        "pendingUploadParts": pending_up,
        "totalSpeedBps": speed_bps,
        "draining": draining,
        "assignedCount": assigned_cnt,
        "onlineAssignedCount": online_cnt,
        "hasDriveCredentials": has_drive,
        "uptimeSeconds": int(max(0.0, time.time() - PROCESS_STARTED_AT)),
        "orchestratorJobId": os.environ.get("CTBCAP_ORCHESTRATOR_JOB_ID", ""),
        "serverRole": os.environ.get("CTBCAP_SERVER_ROLE", "manual"),
    }


def start_colab_relay(manager: RecordJobManager, watcher: Any = None) -> asyncio.Task | None:
    if not (_ws_url() and COLAB_RELAY_ROOM_ID and COLAB_RELAY_TOKEN):
        return None
    return asyncio.create_task(_relay_loop(manager, watcher))


async def _relay_loop(manager: RecordJobManager, watcher: Any = None) -> None:
    import websockets

    backoff = 2.0
    rpc_waiters: dict[str, asyncio.Future] = {}
    resolver_ref = getattr(watcher, "resolver", None) or StreamResolver()
    if manager.local_resolve_fn is None:
        manager.local_resolve_fn = resolver_ref.resolve_stream_url
    preview_mgr = getattr(watcher, "preview_manager", None) or ColabPreviewManager(manager, resolver_ref)

    batch_buf = RelayBatchBuffer()
    flush_event = asyncio.Event()
    urgent_event = asyncio.Event()
    server_name = os.environ.get("CTBCAP_SERVER_NAME") or f"CtbCap {ENV_NAME} Worker"

    active_ws_ref: dict[str, Any] = {"ws": None, "send_lock": asyncio.Lock()}

    async def ws_send_json(payload_obj: dict[str, Any]) -> bool:
        ws_obj = active_ws_ref.get("ws")
        if ws_obj is None:
            return False
        raw_msg = json.dumps(payload_obj)
        async with active_ws_ref["send_lock"]:
            await ws_obj.send(raw_msg)
        return True

    async def ws_send_bytes(raw_bytes: bytes) -> bool:
        ws_obj = active_ws_ref.get("ws")
        if ws_obj is None:
            return False
        async with active_ws_ref["send_lock"]:
            await ws_obj.send(raw_bytes)
        return True

    async def notify_cb(event_type: str, data: dict[str, Any]) -> None:
        if event_type == "presence_refresh_progress":
            if active_ws_ref.get("ws") is not None and manager.has_active_viewers:
                try:
                    await ws_send_json({"type": event_type, **data, "environment": ENV_NAME})
                except Exception:
                    pass
            return

        if event_type == "job_delta":
            jid = str(data.get("jobId") or "")
            delta = dict(data.get("delta") or {})
            total_lines = batch_buf.add_job_delta(jid, delta)
            if total_lines >= BATCH_MAX_BUFFERED_LOG_LINES:
                urgent_event.set()
                flush_event.set()
            elif manager.has_active_viewers:
                flush_event.set()
            return

        if event_type == "presence_diff":
            changes = data.get("changes") or {}
            batch_buf.add_presence_diff(changes)
            if manager.has_active_viewers:
                flush_event.set()
            return

        if event_type == "presence_snapshot":
            batch_buf.set_presence_snapshot(data.get("items") or {})
            if manager.has_active_viewers:
                flush_event.set()
            return

        batch_buf.add_event(event_type, data)
        if event_type in {
            "done",
            "error",
            "snapshot",
            "streamer_handoff",
            "server_drained",
            "drive_account_status",
            "server_capacity_reached",
            "streamer_renamed",
            "streamer_unblocked_region",
            "drain_ack",
            "force_upload_ack",
            "drive_sessions_result",
        }:
            urgent_event.set()
            flush_event.set()
        elif manager.has_active_viewers or str(data.get("jobId") or "").startswith(("merge_", "conv_")):
            flush_event.set()

    async def on_preview_unblocked(uev: dict[str, Any]) -> None:
        uname = str(uev.get("username") or "").strip()
        if watcher is not None and uname:
            meta_map = watcher.config.setdefault("meta", {})
            cur_m = dict(meta_map.get(uname) if isinstance(meta_map.get(uname), dict) else {})
            p_url = str(uev.get("unblockedProxyUrl") or "").strip()
            reg = str(uev.get("unblockedRegion") or "").strip()
            if p_url and (cur_m.get("unblockedProxyUrl") != p_url or cur_m.get("unblockedRegion") != reg):
                cur_m["unblockedProxyUrl"] = p_url
                cur_m["unblockedProxyId"] = str(uev.get("unblockedProxyId") or "")
                cur_m["unblockedRegion"] = reg
                cur_m["unblockedProxyVerifiedAt"] = int(uev.get("verifiedAt") or time.time() * 1000)
                meta_map[uname] = cur_m
                watcher._save_local()
        await notify_cb("streamer_unblocked_region", uev)
        if watcher is not None and uname:
            watcher._last_auto_attempt_at.pop(uname.lower(), None)
            asyncio.create_task(watcher.tick_once(force_all=True, target_usernames={uname.lower()}))

    preview_mgr.on_unblocked_cb = on_preview_unblocked
    manager.notify_cb = notify_cb
    if watcher is not None:
        watcher.emit_cb = notify_cb

    async def handle_inbound_command(msg: dict[str, Any]) -> None:
        typ = msg.get("type")
        req_id = msg.get("requestId")

        if req_id and req_id in rpc_waiters and not rpc_waiters[req_id].done():
            rpc_waiters[req_id].set_result(msg)
            return

        if typ == "start_record":
            payload = dict(msg.get("payload") or {})
            payload["jobId"] = msg.get("jobId") or payload.get("jobId")
            if watcher is not None and payload.get("username"):
                watcher.clear_manual_stop(str(payload["username"]))
            payload = preview_mgr.hydrate_record_payload(payload)
            job = manager.start_record(payload)
            sess = manager.session_manager.get(job.session_id)
            job._emitted_log_count = len(job.logs)
            await notify_cb("snapshot", {"jobId": job.job_id, "job": job.view(sess)})
        elif typ == "stop_record":
            job_id_arg = str(msg.get("jobId") or "").strip()
            uname_arg = str(msg.get("username") or "").strip()
            if not uname_arg and job_id_arg and job_id_arg in manager.jobs:
                uname_arg = manager.jobs[job_id_arg].username
            if watcher is not None and uname_arg and msg.get("manualStop", True) is not False:
                watcher.mark_manual_stop(uname_arg)
            finalize = bool(msg.get("finalize"))
            stopped = False
            if job_id_arg:
                stopped = manager.stop_record(job_id_arg, finalize=finalize)
            if not stopped and uname_arg:
                manager.stop_record(uname_arg, finalize=finalize)
        elif typ == "force_upload":
            target = str(msg.get("jobId") or msg.get("username") or "")
            all_flag = bool(msg.get("all"))
            res = manager.force_upload_record(target, all_active=all_flag)
            if req_id:
                await notify_cb("force_upload_ack", {"requestId": req_id, **res})
        elif typ == "finalize_session":
            sid = str(msg.get("sessionId") or "")
            if sid:
                asyncio.create_task(manager.finalize_session(sid))
        elif typ == "close_grace_session":
            sid = str(msg.get("sessionId") or "")
            if sid and hasattr(manager, "close_grace_session"):
                manager.close_grace_session(sid)
        elif typ == "merge_drive_session":
            payload = dict(msg.get("payload") or msg)
            payload["jobId"] = msg.get("jobId") or payload.get("jobId")
            job = manager.start_drive_merge(payload)
            sess = manager.session_manager.get(job.session_id)
            await notify_cb("snapshot", {"jobId": job.job_id, "job": job.view(sess)})
        elif typ == "scan_drive_sessions":
            if msg.get("drivePool"):
                manager.sync_drive_pool(msg["drivePool"])
            sessions = await manager.scan_drive_sessions()
            await notify_cb("drive_sessions_result", {"requestId": req_id, "sessions": sessions})
        elif typ == "sync_drive_credentials":
            had_accounts = bool(manager.drive_pool.accounts)
            manager.sync_drive_pool(msg.get("drivePool") or msg)
            if not had_accounts and manager.drive_pool.accounts and watcher is not None:
                watcher._last_auto_attempt_at.clear()
                watcher._last_checked_at.clear()
                watcher._wake_event.set()
        elif typ == "sync_drive_token":
            aid = str(msg.get("accountId") or "")
            tok = str(msg.get("accessToken") or "")
            exp = float(msg.get("expiresAt") or 0)
            if aid and tok:
                manager.update_drive_token(aid, tok, exp)
        elif typ == "retry_upload":
            if msg.get("drivePool"):
                manager.sync_drive_pool(msg["drivePool"])
            for j in manager.jobs.values():
                j.retry_event.set()
        elif typ == "viewer_presence":
            prev_viewers = manager.has_active_viewers
            manager.has_active_viewers = bool(msg.get("hasActiveViewers", True))
            if manager.has_active_viewers and not prev_viewers and batch_buf.has_data():
                flush_event.set()
        elif typ == "config_sync" and watcher is not None:
            watcher.update_config(msg.get("config") or {})
        elif typ == "begin_drain":
            if watcher is not None and hasattr(watcher, "set_draining"):
                watcher.set_draining(True)
            drain_res = manager.begin_drain(
                reason=str(msg.get("reason") or "rotation_8h"),
                replacement_room_id=str(msg.get("replacementRoomId") or ""),
                max_wait_sec=float(msg.get("maxWaitSec") or (42 * 60.0)),
            )
            await notify_cb("drain_ack", {**drain_res, "metrics": get_server_metrics(manager, watcher)})
        elif typ == "handoff_job":
            target_jid = str(msg.get("jobId") or "").strip()
            if target_jid and hasattr(manager, "request_job_handoff"):
                manager.request_job_handoff(
                    target_jid,
                    replacement_room_id=str(msg.get("replacementRoomId") or ""),
                    reason=str(msg.get("reason") or "autoscale_rebalance"),
                )
        elif typ == "import_session":
            sess_data = msg.get("session")
            if isinstance(sess_data, dict):
                manager.session_manager.import_or_resume_session(sess_data)
        elif typ == "force_presence_refresh" and watcher is not None:
            target_u = str(msg.get("username") or "").strip()
            target_set = {target_u.lower()} if target_u else None
            asyncio.create_task(watcher.tick_once(force_all=True, target_usernames=target_set, emit_unchanged=True))
        elif typ == "delete_job":
            target = str(msg.get("jobId") or "")
            if target:
                manager.delete_job(target)
        elif typ == "cancel":
            target = str(msg.get("jobId") or msg.get("username") or "")
            if watcher is not None:
                uname_c = str(msg.get("username") or (manager.jobs[target].username if target in manager.jobs else "")).strip()
                if uname_c:
                    watcher.mark_manual_stop(uname_c)
            manager.stop_record(target, finalize=False)
        elif typ == "sync_proxy_pool" and resolver_ref is not None:
            resolver_ref.proxy_pool.sync_from_config({
                "settings": {
                    "geoProxyPool": msg.get("geoProxyPool") or [],
                    "autoPublicProxyEnabled": msg.get("autoPublicProxyEnabled", True),
                }
            })
        elif typ == "preview_start":
            async def _handle_preview_start(req_msg: dict[str, Any], rid: str) -> None:
                try:
                    ps = await preview_mgr.start_preview(
                        str(req_msg.get("username") or ""),
                        str(req_msg.get("platform") or "stripchat"),
                        preferred_quality=str(req_msg.get("preferredQuality") or "best"),
                        prefer_attach=bool(req_msg.get("preferAttach", True)),
                        force_new=bool(req_msg.get("forceNew", False)),
                        rotate_region=bool(req_msg.get("rotateRegion", False)),
                    )
                    await ws_send_json({
                        "type": "preview_start_response",
                        "requestId": rid,
                        "ok": True,
                        "preview": ps.to_public_dict(),
                    })
                except Exception as exc:
                    await ws_send_json({
                        "type": "preview_start_response",
                        "requestId": rid,
                        "ok": False,
                        "error": str(exc),
                    })

            asyncio.create_task(_handle_preview_start(msg, str(req_id or "")))
        elif typ == "preview_status":
            pid = str(msg.get("previewId") or "")
            st_info = preview_mgr.get_preview_status(pid)
            if req_id:
                await ws_send_json({
                    "type": "preview_status_response",
                    "requestId": req_id,
                    "ok": st_info is not None,
                    **({"preview": st_info} if st_info is not None else {"error": "Preview session not found"}),
                })
        elif typ == "preview_stop":
            pid = str(msg.get("previewId") or "")
            ok_stop = await preview_mgr.stop_preview(pid)
            if req_id:
                await ws_send_json({
                    "type": "preview_stop_response",
                    "requestId": req_id,
                    "ok": ok_stop,
                    "previewId": pid,
                })
        elif typ == "preview_fetch_asset":
            async def _handle_preview_asset(req_msg: dict[str, Any], rid: str) -> None:
                pid = str(req_msg.get("previewId") or "")
                aname = str(req_msg.get("assetName") or "")
                try:
                    data, ctype = await preview_mgr.fetch_asset(pid, aname)
                    if aname == "index.m3u8":
                        await ws_send_json({
                            "type": "preview_asset_response",
                            "requestId": rid,
                            "previewId": pid,
                            "assetName": aname,
                            "ok": True,
                            "contentType": ctype,
                            "bodyText": data.decode("utf-8", errors="replace"),
                        })
                        return
                    rid_bytes = rid.encode("ascii", errors="ignore")[:250]
                    if rid_bytes:
                        bin_chunk_size = 768 * 1024
                        total_chunks = max(1, (len(data) + bin_chunk_size - 1) // bin_chunk_size)
                        for cidx in range(total_chunks):
                            slice_bytes = data[cidx * bin_chunk_size : (cidx + 1) * bin_chunk_size]
                            hdr = struct.pack("!4sBHH", b"CTBP", len(rid_bytes), total_chunks, cidx)
                            await ws_send_bytes(hdr + rid_bytes + slice_bytes)
                        return
                    chunk_size = 420 * 1024
                    total_chunks = max(1, (len(data) + chunk_size - 1) // chunk_size)
                    for cidx in range(total_chunks):
                        slice_bytes = data[cidx * chunk_size : (cidx + 1) * chunk_size]
                        b64 = base64.b64encode(slice_bytes).decode("ascii")
                        await ws_send_json({
                            "type": "preview_asset_response" if total_chunks == 1 else "preview_asset_chunk",
                            "requestId": rid,
                            "previewId": pid,
                            "assetName": aname,
                            "ok": True,
                            "contentType": ctype,
                            "totalChunks": total_chunks,
                            "chunkIndex": cidx,
                            "dataBase64": b64,
                        })
                except FileNotFoundError as fnf:
                    await ws_send_json({
                        "type": "preview_asset_response",
                        "requestId": rid,
                        "previewId": pid,
                        "assetName": aname,
                        "ok": False,
                        "status": 404,
                        "error": str(fnf),
                    })
                except Exception as exc:
                    await ws_send_json({
                        "type": "preview_asset_response",
                        "requestId": rid,
                        "previewId": pid,
                        "assetName": aname,
                        "ok": False,
                        "status": 502,
                        "error": str(exc),
                    })

            asyncio.create_task(_handle_preview_asset(msg, str(req_id or "")))

    async def _batch_sync_loop() -> None:
        batch_url = _http_batch_url()
        if not batch_url:
            return
        async with httpx.AsyncClient(timeout=15.0) as client:
            last_sent_at = 0.0
            while True:
                try:
                    has_viewers = bool(manager.has_active_viewers)
                    has_active_jobs = manager.active_job_count() > 0
                    has_active_merge_jobs = any(
                        j.job_id.startswith(("merge_", "conv_"))
                        and j.status in {"queued", "merging", "uploading", "waiting_target_account"}
                        for j in manager.jobs.values()
                    )
                    fast_progress_mode = has_viewers or has_active_merge_jobs
                    if fast_progress_mode:
                        timeout_sec = VIEWER_BATCH_INTERVAL_SEC if (batch_buf.has_data() or has_active_jobs) else 45.0
                    else:
                        timeout_sec = NO_VIEWER_RECORDING_BATCH_INTERVAL_SEC if has_active_jobs else IDLE_BATCH_INTERVAL_SEC

                    try:
                        await asyncio.wait_for(flush_event.wait(), timeout=timeout_sec)
                    except asyncio.TimeoutError:
                        pass
                    flush_event.clear()

                    is_urgent = urgent_event.is_set()
                    urgent_event.clear()

                    if fast_progress_mode and not is_urgent and batch_buf.has_data():
                        # Coalesce window so rapid merge/viewer deltas pack into ~2s HTTP batches instead of spamming
                        since_last = time.monotonic() - last_sent_at
                        wait_coalesce = max(0.25, min(1.8, VIEWER_BATCH_INTERVAL_SEC - since_last)) if has_active_merge_jobs and not has_viewers else 0.25
                        await asyncio.sleep(wait_coalesce)

                    # Skip empty POST if we just sent within last 40s (unless urgent)
                    now_m = time.monotonic()
                    if not batch_buf.has_data() and (now_m - last_sent_at) < (timeout_sec * 0.85):
                        continue

                    hb_payload = {
                        "role": "colab",
                        "environment": ENV_NAME,
                        "serverName": server_name,
                        "activeJobs": manager.active_job_count(),
                        "metrics": get_server_metrics(manager, watcher),
                        "timestamp": time.time(),
                    }
                    payload = batch_buf.pop_payload(hb_payload)
                    try:
                        resp = await client.post(
                            batch_url,
                            json=payload,
                            headers={"X-Relay-Room-Token": COLAB_RELAY_TOKEN},
                        )
                        if resp.status_code == 200:
                            last_sent_at = time.monotonic()
                            res_data = resp.json()
                            if "hasActiveViewers" in res_data:
                                manager.has_active_viewers = bool(res_data["hasActiveViewers"])
                            for cmd in res_data.get("commands") or []:
                                if isinstance(cmd, dict):
                                    await handle_inbound_command(cmd)
                        else:
                            batch_buf.restore_payload(payload)
                            await asyncio.sleep(2.0)
                    except Exception:
                        batch_buf.restore_payload(payload)
                        await asyncio.sleep(2.0)
                except asyncio.CancelledError:
                    raise
                except Exception:
                    await asyncio.sleep(3.0)

    batch_task = asyncio.create_task(_batch_sync_loop())

    async def rpc_request(ws, req_type: str, payload: dict[str, Any], timeout: float = 15.0) -> dict[str, Any] | None:
        req_id = f"rpc_{int(time.time() * 1000)}_{random.randint(100, 999)}"
        fut: asyncio.Future = asyncio.get_running_loop().create_future()
        rpc_waiters[req_id] = fut
        try:
            await ws_send_json({"type": req_type, "requestId": req_id, **payload})
            return await asyncio.wait_for(fut, timeout=timeout)
        except Exception:
            return None
        finally:
            rpc_waiters.pop(req_id, None)

    try:
        while True:
            connected_at = 0.0
            ping_task: asyncio.Task | None = None
            try:
                async with websockets.connect(
                    _ws_url(),
                    ping_interval=None,
                    ping_timeout=None,
                    close_timeout=5,
                    max_size=4 * 1024 * 1024,
                    open_timeout=10,
                ) as ws:
                    connected_at = time.monotonic()
                    last_rx_at = connected_at
                    active_ws_ref["ws"] = ws

                    async def fresh_url_cb(job_id: str, username: str, platform: str, quality_label: str) -> dict[str, Any] | None:
                        return await rpc_request(ws, "request_fresh_stream_url", {
                            "jobId": job_id,
                            "username": username,
                            "platform": platform,
                            "qualityLabel": quality_label,
                        })

                    async def token_refresh_cb(account_id: str) -> dict[str, Any] | None:
                        return await rpc_request(ws, "request_drive_token_refresh", {"accountId": account_id})

                    async def next_account_cb(current_id: str, required_bytes: int) -> list[dict[str, Any]] | None:
                        res = await rpc_request(ws, "request_next_drive_account", {
                            "currentAccountId": current_id,
                            "requiredBytes": required_bytes,
                        })
                        return res.get("accounts") if res else None

                    manager.request_fresh_url_cb = fresh_url_cb
                    manager.drive_uploader.token_refresh_cb = token_refresh_cb
                    manager.drive_uploader.next_account_cb = next_account_cb

                    metrics = get_server_metrics(manager, watcher)
                    await ws_send_json({
                        "type": "hello",
                        "role": "colab",
                        "environment": ENV_NAME,
                        "serverName": server_name,
                        "publicUrl": PUBLIC_URL,
                        "features": {
                            "ffmpeg": metrics["ffmpegAvailable"],
                            "smartSession": True,
                            "multiDrive": True,
                            "partBoundaryDrain": True,
                            "streamerSharding": True,
                            "forceUpload": True,
                            "geoBypass": True,
                            "streamPreview": True,
                            "httpBatchTelemetry": True,
                            "fleetManaged": os.environ.get("CTBCAP_FLEET_MANAGED") == "1",
                        },
                        "metrics": metrics,
                    })
                    print(f"[✓] Connected to Cloudflare Relay room '{COLAB_RELAY_ROOM_ID}' ({ENV_NAME})", flush=True)

                    for job in list(manager.jobs.values())[-20:]:
                        sess = manager.session_manager.get(job.session_id)
                        job._emitted_log_count = len(job.logs)
                        await notify_cb("snapshot", {"jobId": job.job_id, "job": job.view(sess)})

                    if watcher is not None and getattr(watcher, "last_presence", None):
                        await notify_cb("presence_snapshot", {"items": watcher.last_presence})

                    async def ws_ping_loop() -> None:
                        while True:
                            await asyncio.sleep(WS_PING_INTERVAL_SEC)
                            if (time.monotonic() - last_rx_at) > WS_PING_TIMEOUT_SEC:
                                await ws.close(1001, "ping_timeout")
                                return
                            async with active_ws_ref["send_lock"]:
                                await ws.send("ping")

                    ping_task = asyncio.create_task(ws_ping_loop())

                    async for raw in ws:
                        last_rx_at = time.monotonic()
                        if connected_at and (last_rx_at - connected_at) >= STABLE_CONNECTION_SECONDS:
                            backoff = 2.0
                        if raw == "pong":
                            continue
                        msg = json.loads(raw)
                        await handle_inbound_command(msg)

            except asyncio.CancelledError:
                if ping_task and not ping_task.done():
                    ping_task.cancel()
                raise
            except Exception as exc:
                print(f"[!] Cloudflare relay disconnected: {exc}", flush=True)
                if ping_task and not ping_task.done():
                    ping_task.cancel()
                if connected_at and (time.monotonic() - connected_at) >= STABLE_CONNECTION_SECONDS:
                    backoff = 2.0
                await asyncio.sleep(backoff + random.uniform(0.0, 1.5))
                backoff = min(backoff * 2.0, 30.0)
            finally:
                active_ws_ref["ws"] = None
                if ping_task and not ping_task.done():
                    ping_task.cancel()
                await preview_mgr.stop_all()
    finally:
        if not batch_task.done():
            batch_task.cancel()
