from __future__ import annotations

import asyncio
import os
import shutil
import time
from typing import Any

from fastapi import Depends, FastAPI, HTTPException, Response
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from .config import AUTO_STOP_ENABLED, AUTO_STOP_IDLE_MINUTES, BASE_DIR, ENV_NAME, SESSION_GAP_MINUTES
from .merger import get_disk_free
from .preview import ColabPreviewManager
from .recorder.hls_recorder import RecordJobManager
from .relay_client import start_colab_relay
from .resolver import StreamResolver
from .security import require_token
from .watcher import CloudPresenceWatcher

app = FastAPI(title="CtbCap Colab Cloud Recorder", version="2.2.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

manager = RecordJobManager()
resolver = StreamResolver()
manager.local_resolve_fn = resolver.resolve_stream_url


async def _fetch_live_playlist_for_intro_guard(url: str, headers: dict[str, str], proxy_url: str = "") -> str | None:
    st, txt, _ = await resolver._hls_get(url, headers or {}, proxy_url=proxy_url)
    return txt if (200 <= st < 400 and txt) else None


manager.playlist_fetch_fn = _fetch_live_playlist_for_intro_guard
watcher = CloudPresenceWatcher(manager, resolver)
preview_manager = ColabPreviewManager(manager, resolver)
watcher.preview_manager = preview_manager  # type: ignore[attr-defined]
relay_task: asyncio.Task | None = None
watcher_task: asyncio.Task | None = None
heartbeat_task: asyncio.Task | None = None
grace_task: asyncio.Task | None = None
autostop_task: asyncio.Task | None = None
last_active_time: float = time.time()


class StartRecordBody(BaseModel):
    jobId: str | None = None
    username: str
    platform: str = "stripchat"
    qualityUrl: str = ""
    qualityLabel: str = "Auto"
    streamId: str = ""
    headers: dict[str, str] = {}
    options: dict[str, Any] = {}
    drivePool: dict[str, Any] | None = None


class StopRecordBody(BaseModel):
    jobId: str | None = None
    username: str | None = None
    finalize: bool = False


class ForceUploadBody(BaseModel):
    jobId: str | None = None
    username: str | None = None
    all: bool = False


class DriveMergeBody(BaseModel):
    jobId: str | None = None
    sessionId: str = ""
    username: str = ""
    platform: str = "stripchat"
    folderName: str = ""
    driveRelativeDir: str = ""
    qualityLabel: str = "Auto"
    preferredAccountId: str = ""
    deleteSourceParts: bool = True
    parts: list[dict[str, Any]] = []
    drivePool: dict[str, Any] | None = None
    options: dict[str, Any] = {}


class PreviewStartBody(BaseModel):
    username: str
    platform: str = "stripchat"
    preferredQuality: str = "best"
    preferAttach: bool = True
    forceNew: bool = False
    rotateRegion: bool = False


class DrainServerBody(BaseModel):
    reason: str = "rotation_8h"
    replacementRoomId: str = ""
    maxWaitSec: float = 42 * 60.0


async def _keep_alive_heartbeat() -> None:
    count = 0
    while True:
        await asyncio.sleep(60)
        count += 1
        _ = sum(x * x for x in range(500))
        if count % 5 == 0:
            print(f"[*] {ENV_NAME} Heartbeat alive (uptime={count}m, active_jobs={manager.active_job_count()})", flush=True)


async def _grace_session_watchdog() -> None:
    """Tự động finalize các session đang ở grace_period quá SESSION_GAP_MINUTES (20p)."""
    while True:
        await asyncio.sleep(30)
        try:
            expired = manager.session_manager.find_expired_grace_sessions(gap_minutes=SESSION_GAP_MINUTES)
            for sess in expired:
                print(f"[*] Session {sess.session_id} đã quá {SESSION_GAP_MINUTES}p không quay lại -> Auto-finalize...", flush=True)
                await manager.finalize_session(sess.session_id)
        except Exception as exc:
            print(f"[!] Grace watchdog error: {exc}", flush=True)


async def _autostop_watchdog() -> None:
    global last_active_time
    last_active_time = time.time()
    idle_limit = AUTO_STOP_IDLE_MINUTES * 60
    while True:
        await asyncio.sleep(30)
        if manager.active_job_count() > 0:
            last_active_time = time.time()
        elif (time.time() - last_active_time) >= idle_limit:
            print(f"[!] [{ENV_NAME} Auto-Stop] Idle {AUTO_STOP_IDLE_MINUTES}m -> exiting.", flush=True)
            os._exit(0)


@app.on_event("startup")
async def startup() -> None:
    global relay_task, watcher_task, heartbeat_task, grace_task, autostop_task
    relay_task = start_colab_relay(manager, watcher)
    watcher_task = asyncio.create_task(watcher.run_forever())
    heartbeat_task = asyncio.create_task(_keep_alive_heartbeat())
    grace_task = asyncio.create_task(_grace_session_watchdog())
    if AUTO_STOP_ENABLED:
        autostop_task = asyncio.create_task(_autostop_watchdog())


@app.on_event("shutdown")
async def shutdown() -> None:
    for task in (relay_task, watcher_task, heartbeat_task, grace_task, autostop_task):
        if task and not task.done():
            task.cancel()
    await preview_manager.stop_all()
    await resolver.close()
    await manager.drive_uploader.close()


@app.get("/health")
async def health() -> dict[str, Any]:
    return {
        "ok": True,
        "environment": ENV_NAME,
        "activeJobs": manager.active_job_count(),
        "diskFreeBytes": get_disk_free(BASE_DIR),
        "ffmpeg": bool(shutil.which("ffmpeg")),
        "sessionGapMinutes": SESSION_GAP_MINUTES,
    }


@app.get("/jobs", dependencies=[Depends(require_token)])
async def list_jobs() -> dict[str, Any]:
    return {
        "jobs": [
            j.view(manager.session_manager.get(j.session_id))
            for j in manager.jobs.values()
        ]
    }


@app.get("/sessions", dependencies=[Depends(require_token)])
async def list_sessions() -> dict[str, Any]:
    return {"sessions": manager.session_manager.list_sessions()}


@app.post("/record/start", dependencies=[Depends(require_token)])
async def api_start_record(body: StartRecordBody) -> dict[str, Any]:
    if body.username:
        watcher.clear_manual_stop(body.username)
    hydrated = preview_manager.hydrate_record_payload(body.model_dump())
    job = manager.start_record(hydrated)
    return {"ok": True, "job": job.view(manager.session_manager.get(job.session_id))}


@app.post("/record/stop", dependencies=[Depends(require_token)])
async def api_stop_record(body: StopRecordBody) -> dict[str, Any]:
    uname = body.username or (manager.jobs[body.jobId].username if body.jobId and body.jobId in manager.jobs else "")
    if uname:
        watcher.mark_manual_stop(uname)
    ok = False
    if body.jobId:
        ok = manager.stop_record(body.jobId, finalize=body.finalize)
    if not ok and body.username:
        ok = manager.stop_record(body.username, finalize=body.finalize)
    return {"ok": ok}


@app.post("/record/force-upload", dependencies=[Depends(require_token)])
async def api_force_upload_record(body: ForceUploadBody) -> dict[str, Any]:
    return manager.force_upload_record(
        body.jobId or body.username or "",
        all_active=bool(body.all),
    )


@app.post("/sessions/{session_id}/finalize", dependencies=[Depends(require_token)])
async def api_finalize_session(session_id: str) -> dict[str, Any]:
    return await manager.finalize_session(session_id)


@app.get("/drive/sessions", dependencies=[Depends(require_token)])
async def api_list_drive_sessions() -> dict[str, Any]:
    return {"sessions": await manager.scan_drive_sessions()}


@app.delete("/jobs/{job_id}", dependencies=[Depends(require_token)])
async def api_delete_job(job_id: str) -> dict[str, Any]:
    return {"ok": manager.delete_job(job_id)}


@app.post("/drive/merge", dependencies=[Depends(require_token)])
async def api_merge_drive_session(body: DriveMergeBody) -> dict[str, Any]:
    job = manager.start_drive_merge(body.model_dump())
    return {"ok": True, "job": job.view(manager.session_manager.get(job.session_id))}


@app.post("/drain", dependencies=[Depends(require_token)])
async def api_begin_drain(body: DrainServerBody) -> dict[str, Any]:
    watcher.set_draining(True)
    return manager.begin_drain(
        reason=body.reason,
        replacement_room_id=body.replacementRoomId,
        max_wait_sec=body.maxWaitSec,
    )


@app.post("/preview/start", dependencies=[Depends(require_token)])
async def api_preview_start(body: PreviewStartBody) -> dict[str, Any]:
    ps = await preview_manager.start_preview(
        body.username,
        body.platform,
        preferred_quality=body.preferredQuality,
        prefer_attach=body.preferAttach,
        force_new=body.forceNew,
        rotate_region=body.rotateRegion,
    )
    return {"ok": True, "preview": ps.to_public_dict()}


@app.post("/preview/{preview_id}/stop", dependencies=[Depends(require_token)])
async def api_preview_stop(preview_id: str) -> dict[str, Any]:
    return {"ok": await preview_manager.stop_preview(preview_id)}


@app.get("/preview/{preview_id}/status", dependencies=[Depends(require_token)])
async def api_preview_status(preview_id: str) -> dict[str, Any]:
    st_info = preview_manager.get_preview_status(preview_id)
    if st_info is None:
        raise HTTPException(status_code=404, detail="Preview session not found")
    return {"ok": True, "preview": st_info}


@app.get("/preview/{preview_id}/{asset_name}", dependencies=[Depends(require_token)])
async def api_preview_asset(preview_id: str, asset_name: str) -> Response:
    try:
        data, ctype = await preview_manager.fetch_asset(preview_id, asset_name)
        return Response(content=data, media_type=ctype, headers={"Cache-Control": "no-store"})
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc
