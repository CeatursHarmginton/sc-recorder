from __future__ import annotations

import asyncio
import json
import random
import shutil
import time
from typing import Any
from urllib.parse import quote, urlsplit, urlunsplit

from .config import BASE_DIR, COLAB_RELAY_ROOM_ID, COLAB_RELAY_TOKEN, COLAB_RELAY_URL, ENV_NAME, PUBLIC_URL
from .merger import get_disk_free
from .recorder.hls_recorder import RecordJobManager

STABLE_CONNECTION_SECONDS = 15.0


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


def get_server_metrics() -> dict[str, Any]:
    return {
        "diskFreeBytes": get_disk_free(BASE_DIR),
        "ffmpegAvailable": bool(shutil.which("ffmpeg")),
        "environment": ENV_NAME,
    }


def start_colab_relay(manager: RecordJobManager, watcher: Any = None) -> asyncio.Task | None:
    if not (_ws_url() and COLAB_RELAY_ROOM_ID and COLAB_RELAY_TOKEN):
        return None
    return asyncio.create_task(_relay_loop(manager, watcher))


async def _relay_loop(manager: RecordJobManager, watcher: Any = None) -> None:
    import websockets

    backoff = 2.0
    rpc_waiters: dict[str, asyncio.Future] = {}

    async def rpc_request(ws, req_type: str, payload: dict[str, Any], timeout: float = 15.0) -> dict[str, Any] | None:
        req_id = f"rpc_{int(time.time() * 1000)}_{random.randint(100, 999)}"
        fut: asyncio.Future = asyncio.get_running_loop().create_future()
        rpc_waiters[req_id] = fut
        try:
            await ws.send(json.dumps({"type": req_type, "requestId": req_id, **payload}))
            return await asyncio.wait_for(fut, timeout=timeout)
        except Exception:
            return None
        finally:
            rpc_waiters.pop(req_id, None)

    while True:
        connected_at = 0.0
        heartbeat_task: asyncio.Task | None = None
        try:
            async with websockets.connect(
                _ws_url(),
                ping_interval=25,
                ping_timeout=20,
                close_timeout=5,
                max_size=4 * 1024 * 1024,
                open_timeout=10,
            ) as ws:
                connected_at = time.monotonic()

                async def notify_cb(event_type: str, data: dict[str, Any]) -> None:
                    await ws.send(json.dumps({"type": event_type, **data, "environment": ENV_NAME}))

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

                manager.notify_cb = notify_cb
                manager.request_fresh_url_cb = fresh_url_cb
                manager.drive_uploader.token_refresh_cb = token_refresh_cb
                manager.drive_uploader.next_account_cb = next_account_cb
                if watcher is not None:
                    watcher.emit_cb = notify_cb

                metrics = get_server_metrics()
                await ws.send(json.dumps({
                    "type": "hello",
                    "role": "colab",
                    "environment": ENV_NAME,
                    "serverName": f"CtbCap {ENV_NAME} Worker",
                    "publicUrl": PUBLIC_URL,
                    "features": {"ffmpeg": metrics["ffmpegAvailable"], "smartSession": True, "multiDrive": True},
                    "metrics": metrics,
                }))
                print(f"[✓] Connected to Cloudflare Relay room '{COLAB_RELAY_ROOM_ID}' ({ENV_NAME})", flush=True)

                for job in list(manager.jobs.values())[-20:]:
                    sess = manager.session_manager.get(job.session_id)
                    await ws.send(json.dumps({
                        "type": "snapshot",
                        "jobId": job.job_id,
                        "job": job.view(sess),
                        "environment": ENV_NAME,
                    }))

                if watcher is not None and getattr(watcher, "last_presence", None):
                    await ws.send(json.dumps({
                        "type": "presence_snapshot",
                        "items": watcher.last_presence,
                    }))

                async def heartbeat_loop() -> None:
                    while True:
                        await asyncio.sleep(15)
                        await ws.send(json.dumps({
                            "type": "heartbeat",
                            "role": "colab",
                            "environment": ENV_NAME,
                            "serverName": f"CtbCap {ENV_NAME} Worker",
                            "activeJobs": manager.active_job_count(),
                            "metrics": get_server_metrics(),
                            "timestamp": time.time(),
                        }))

                heartbeat_task = asyncio.create_task(heartbeat_loop())

                async for raw in ws:
                    if connected_at and (time.monotonic() - connected_at) >= STABLE_CONNECTION_SECONDS:
                        backoff = 2.0
                    msg = json.loads(raw)
                    typ = msg.get("type")
                    req_id = msg.get("requestId")

                    if req_id and req_id in rpc_waiters and not rpc_waiters[req_id].done():
                        rpc_waiters[req_id].set_result(msg)
                        continue

                    if typ == "start_record":
                        payload = dict(msg.get("payload") or {})
                        payload["jobId"] = msg.get("jobId") or payload.get("jobId")
                        job = manager.start_record(payload)
                        sess = manager.session_manager.get(job.session_id)
                        await ws.send(json.dumps({
                            "type": "snapshot",
                            "jobId": job.job_id,
                            "job": job.view(sess),
                            "environment": ENV_NAME,
                        }))
                    elif typ == "stop_record":
                        target = str(msg.get("jobId") or msg.get("username") or "")
                        finalize = bool(msg.get("finalize"))
                        manager.stop_record(target, finalize=finalize)
                    elif typ == "finalize_session":
                        sid = str(msg.get("sessionId") or "")
                        if sid:
                            asyncio.create_task(manager.finalize_session(sid))
                    elif typ == "merge_drive_session":
                        payload = dict(msg.get("payload") or msg)
                        payload["jobId"] = msg.get("jobId") or payload.get("jobId")
                        job = manager.start_drive_merge(payload)
                        sess = manager.session_manager.get(job.session_id)
                        await ws.send(json.dumps({
                            "type": "snapshot",
                            "jobId": job.job_id,
                            "job": job.view(sess),
                            "environment": ENV_NAME,
                        }))
                    elif typ == "scan_drive_sessions":
                        if msg.get("drivePool"):
                            manager.sync_drive_pool(msg["drivePool"])
                        sessions = await manager.scan_drive_sessions()
                        await ws.send(json.dumps({
                            "type": "drive_sessions_result",
                            "requestId": req_id,
                            "sessions": sessions,
                        }))
                    elif typ == "sync_drive_credentials":
                        manager.sync_drive_pool(msg.get("drivePool") or msg)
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
                            if j.status == "waiting_target_account":
                                j.retry_event.set()
                    elif typ == "viewer_presence":
                        manager.has_active_viewers = bool(msg.get("hasActiveViewers", True))
                    elif typ == "config_sync" and watcher is not None:
                        watcher.update_config(msg.get("config") or {})
                    elif typ == "force_presence_refresh" and watcher is not None:
                        asyncio.create_task(watcher.tick_once(force_all=True))
                    elif typ == "delete_job":
                        target = str(msg.get("jobId") or "")
                        if target:
                            manager.delete_job(target)
                    elif typ == "cancel":
                        target = str(msg.get("jobId") or "")
                        manager.stop_record(target, finalize=False)

        except asyncio.CancelledError:
            if heartbeat_task and not heartbeat_task.done():
                heartbeat_task.cancel()
            raise
        except Exception as exc:
            print(f"[!] Cloudflare relay disconnected: {exc}", flush=True)
            if heartbeat_task and not heartbeat_task.done():
                heartbeat_task.cancel()
            if connected_at and (time.monotonic() - connected_at) >= STABLE_CONNECTION_SECONDS:
                backoff = 2.0
            await asyncio.sleep(backoff + random.uniform(0.0, 1.5))
            backoff = min(backoff * 2.0, 30.0)
        finally:
            if heartbeat_task and not heartbeat_task.done():
                heartbeat_task.cancel()
