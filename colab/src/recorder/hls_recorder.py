from __future__ import annotations

import asyncio
import json
import os
import shutil
import subprocess
import threading
import time
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Awaitable, Callable

from ..config import BASE_DIR, DEFAULT_SPLIT_MINUTES, ENV_NAME, IS_COLAB, IS_KAGGLE, MIN_PART_SECONDS, SESSION_GAP_MINUTES
from ..intro_guard import (
    DEFAULT_MAX_INTRO_SECONDS,
    IntroFingerprintStore,
    PlaylistIntroAnalysis,
    analyze_hls_playlist_for_intro,
    compute_segment_fingerprint,
    is_mp4_already_clean,
)
from ..merger import (
    PartCoalescer,
    PendingFragment,
    _run_ffmpeg_checked,
    async_concat_media_files,
    async_concat_to_mp4,
    collect_skipped_parts,
    format_eta_vi,
    get_disk_free,
    intro_guard_context,
    merge_progress_callback,
    probe_media_info,
    should_skip_merge_due_to_space,
)
from ..providers.drive_uploader import (
    AllDriveAccountsExhaustedError,
    DriveAccountPool,
    DrivePartMissingError,
    DriveUploader,
)
from ..proxy_pool import LocalHttpToSocksBridge, format_region_name
from ..resolver import normalize_stripchat_hls_url
from ..session_manager import VN_TZ, SmartSessionManager, StreamSession, safe_name, sanitize_quality_for_filename


_FFMPEG_HLS_CAPS_CACHE: list[str] | None = None


def _get_ffmpeg_hls_extra_args() -> list[str]:
    """Detect supported HLS demuxer resilience flags once per process (compatible with FFmpeg 4.x - 7.x)."""
    global _FFMPEG_HLS_CAPS_CACHE
    if _FFMPEG_HLS_CAPS_CACHE is not None:
        return list(_FFMPEG_HLS_CAPS_CACHE)
    extra: list[str] = []
    if shutil.which("ffmpeg"):
        try:
            out = subprocess.check_output(
                ["ffmpeg", "-hide_banner", "-h", "demuxer=hls"],
                stderr=subprocess.STDOUT,
                text=True,
                timeout=5,
            )
            if "seg_max_retry" in out:
                extra.extend(["-seg_max_retry", "5"])
            if "m3u8_hold_counters" in out:
                extra.extend(["-m3u8_hold_counters", "1000"])
            if "http_seekable" in out:
                extra.extend(["-http_seekable", "0"])
        except Exception:
            pass
    _FFMPEG_HLS_CAPS_CACHE = extra
    return list(extra)


def _should_keep_sources_on_skip(skipped_parts: list[dict[str, Any]], total_bytes: int) -> bool:
    # Intentionally stripped leading intro parts (`reason` starting with `intro_`) are expected cleanup, not lost data
    unexpected = [
        sp for sp in (skipped_parts or []) if not str(sp.get("reason") or "").startswith("intro_")
    ]
    if not unexpected:
        return False
    sizable = [sp for sp in unexpected if int(sp.get("size") or 0) >= 5 * 1024 * 1024]
    skipped_bytes = sum(int(sp.get("size") or 0) for sp in unexpected)
    return bool(sizable and skipped_bytes >= max(5 * 1024 * 1024, int(total_bytes * 0.05)))


def _is_benign_ffmpeg_stderr_noise(line: str) -> bool:
    low = line.lower()
    return (
        "found duplicated moov atom" in low
        or "codec avoption threads" in low
        or low.startswith("last message repeated ")
    )


@dataclass
class RecordJobState:
    job_id: str
    session_id: str
    username: str
    platform: str
    quality_label: str
    quality_url: str
    headers: dict[str, str] = field(default_factory=dict)
    options: dict[str, Any] = field(default_factory=dict)
    status: str = "queued"  # queued | recording | merging | uploading | waiting_target_account | completed | failed | cancelled
    step: str = "queued"
    current_file: str = ""
    bytes_done: int = 0
    uploaded_bytes: int = 0
    speed: float = 0.0
    error: str = ""
    logs: list[str] = field(default_factory=list)
    created_at: float = field(default_factory=time.time)
    updated_at: float = field(default_factory=time.time)
    stop_requested: bool = False
    finalize_on_stop: bool = False
    force_upload_requested: bool = False
    drain_after_current_part: bool = False
    drain_requested_at: float = 0.0
    drain_max_wait_sec: float = 42 * 60.0
    handed_off: bool = False
    replacement_room_id: str = ""
    retry_event: asyncio.Event = field(default_factory=asyncio.Event)
    extra_view: dict[str, Any] = field(default_factory=dict)
    _emitted_log_count: int = 0
    _trimmed_log_offset: int = 0

    def log(self, message: str) -> None:
        ts = datetime.now(VN_TZ).strftime("%H:%M:%S")
        line = f"[{ts}] {message}"
        self.logs.append(line)
        if len(self.logs) > 1000:
            drop = len(self.logs) - 1000
            self.logs = self.logs[-1000:]
            self._emitted_log_count = max(0, self._emitted_log_count - drop)
        self.updated_at = time.time()

    def consume_delta(self, session: StreamSession | None = None) -> dict[str, Any]:
        sess_pub = session.to_public_dict() if session else {}
        new_logs = self.logs[self._emitted_log_count:]
        self._emitted_log_count = len(self.logs)
        return {
            "jobId": self.job_id,
            "id": self.job_id,
            "sessionId": self.session_id,
            "username": self.username,
            "platform": self.platform,
            "qualityLabel": self.quality_label,
            "status": self.status,
            "step": self.step,
            "currentFile": self.current_file,
            "bytesDone": self.bytes_done,
            "uploadedBytes": self.uploaded_bytes,
            "speed": self.speed,
            "error": self.error,
            "logsDelta": new_logs,
            "updatedAt": self.updated_at,
            "parts": sess_pub.get("parts", []),
            "uploadedParts": sess_pub.get("uploadedParts", []),
            "pendingUploadCount": int(self.extra_view.get("pendingUploadCount", 0) or 0),
            "partsCount": len(sess_pub.get("parts", [])),
            "driveRelativeDir": sess_pub.get("driveRelativeDir") or self.extra_view.get("driveRelativeDir", ""),
            "driveAccountEmail": sess_pub.get("activeDriveEmail") or self.extra_view.get("driveAccountEmail", ""),
            "driveFolderUrl": (
                f"https://drive.google.com/drive/folders/{sess_pub['driveFoldersByAccount'][sess_pub['activeDriveAccountId']]}"
                if sess_pub.get("activeDriveAccountId")
                and sess_pub.get("driveFoldersByAccount", {}).get(sess_pub["activeDriveAccountId"])
                else self.extra_view.get("driveFolderUrl", "")
            ),
            "mergedFullFile": sess_pub.get("mergedFullFile") or self.extra_view.get("mergedFullFile"),
            "reconnectCount": sess_pub.get("reconnectCount", 0),
            "progressPct": float(self.extra_view.get("progressPct", 0.0) or 0.0),
            "totalBytes": int(self.extra_view.get("totalBytes", 0) or 0),
            "stageLabel": str(self.extra_view.get("stageLabel", "") or ""),
            "partCurrent": int(self.extra_view.get("partCurrent", 0) or 0),
            "partTotal": int(self.extra_view.get("partTotal", 0) or 0),
        }

    def view(self, session: StreamSession | None = None) -> dict[str, Any]:
        sess_pub = session.to_public_dict() if session else {}
        return {
            "jobId": self.job_id,
            "id": self.job_id,
            "sessionId": self.session_id,
            "username": self.username,
            "platform": self.platform,
            "qualityLabel": self.quality_label,
            "status": self.status,
            "step": self.step,
            "currentFile": self.current_file,
            "bytesDone": self.bytes_done,
            "uploadedBytes": self.uploaded_bytes,
            "speed": self.speed,
            "error": self.error,
            "logs": self.logs[-300:],
            "createdAt": self.created_at,
            "updatedAt": self.updated_at,
            "parts": sess_pub.get("parts", []),
            "uploadedParts": sess_pub.get("uploadedParts", []),
            "pendingUploadCount": int(self.extra_view.get("pendingUploadCount", 0) or 0),
            "partsCount": len(sess_pub.get("parts", [])),
            "driveRelativeDir": sess_pub.get("driveRelativeDir") or self.extra_view.get("driveRelativeDir", ""),
            "driveAccountEmail": sess_pub.get("activeDriveEmail") or self.extra_view.get("driveAccountEmail", ""),
            "driveFolderUrl": (
                f"https://drive.google.com/drive/folders/{sess_pub['driveFoldersByAccount'][sess_pub['activeDriveAccountId']]}"
                if sess_pub.get("activeDriveAccountId")
                and sess_pub.get("driveFoldersByAccount", {}).get(sess_pub["activeDriveAccountId"])
                else self.extra_view.get("driveFolderUrl", "")
            ),
            "mergedFullFile": sess_pub.get("mergedFullFile") or self.extra_view.get("mergedFullFile"),
            "reconnectCount": sess_pub.get("reconnectCount", 0),
            "progressPct": float(self.extra_view.get("progressPct", 0.0) or 0.0),
            "totalBytes": int(self.extra_view.get("totalBytes", 0) or 0),
            "stageLabel": str(self.extra_view.get("stageLabel", "") or ""),
            "partCurrent": int(self.extra_view.get("partCurrent", 0) or 0),
            "partTotal": int(self.extra_view.get("partTotal", 0) or 0),
        }


class RecordJobManager:
    def __init__(
        self,
        session_manager: SmartSessionManager | None = None,
        drive_pool: DriveAccountPool | None = None,
        drive_uploader: DriveUploader | None = None,
        intro_store: IntroFingerprintStore | None = None,
    ) -> None:
        self.session_manager = session_manager or SmartSessionManager()
        self.drive_pool = drive_pool or DriveAccountPool()
        self.drive_uploader = drive_uploader or DriveUploader()
        self.intro_store = intro_store or IntroFingerprintStore(
            db_path=self.session_manager.sessions_dir.parent / "intro_fingerprints.json"
        )
        self.playlist_fetch_fn: Callable[[str, dict[str, str], str], Awaitable[str | None]] | None = None
        self.jobs: dict[str, RecordJobState] = {}
        self._tasks: dict[str, asyncio.Task] = {}
        self._coalescers: dict[str, PartCoalescer] = {}
        self._upload_queues: dict[str, asyncio.Queue[list[PendingFragment] | None]] = {}
        self._upload_workers: dict[str, asyncio.Task] = {}
        self._session_locks: dict[str, asyncio.Lock] = {}
        self._finalizing_sessions: set[str] = set()
        self._active_procs: dict[str, subprocess.Popen] = {}
        self._concat_sem = asyncio.Semaphore(2)
        self._phase2_ffmpeg_sem = asyncio.Semaphore(1)
        self._probe_sem = asyncio.Semaphore(4)
        self._upload_sem = asyncio.Semaphore(5)
        self._drive_merge_sem = asyncio.Semaphore(4)
        self._merge_dl_sem = asyncio.Semaphore(12)
        self.request_fresh_url_cb: Callable[[str, str, str, str], Awaitable[dict[str, Any] | None]] | None = None
        self.local_resolve_fn: Callable[[str, str, str], Awaitable[dict[str, Any] | None]] | None = None
        self.notify_cb: Callable[[str, dict[str, Any]], Awaitable[None]] | None = None
        self.has_active_viewers: bool = True
        self.draining: bool = False
        self.draining_reason: str = ""
        self.replacement_room_id: str = ""
        self._server_drained_emitted: bool = False
        self.exit_on_drain: bool = os.environ.get("CTBCAP_EXIT_ON_DRAIN", "").lower() in {"1", "true", "yes"}
        self._drive_pool_file: Path = BASE_DIR / "drive_pool.json"
        self._load_cached_drive_pool()

    def _load_cached_drive_pool(self) -> None:
        if not self._drive_pool_file.is_file():
            return
        try:
            payload = json.loads(self._drive_pool_file.read_text(encoding="utf-8"))
            accounts = payload.get("accounts") or []
            settings = payload.get("poolSettings") or {}
            if accounts:
                self.drive_pool.sync_accounts(accounts, safety_buffer_bytes=settings.get("safetyBufferBytes"))
        except Exception:
            pass

    def _save_cached_drive_pool(self, payload: dict[str, Any]) -> None:
        try:
            self._drive_pool_file.parent.mkdir(parents=True, exist_ok=True)
            tmp = self._drive_pool_file.with_suffix(".tmp")
            tmp.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
            tmp.replace(self._drive_pool_file)
            if os.name != "nt":
                os.chmod(self._drive_pool_file, 0o600)
        except Exception:
            pass

    def active_job_count(self) -> int:
        active_Statuses = {"queued", "recording", "merging", "uploading", "waiting_target_account"}
        active_jobs = [j for j in self.jobs.values() if j.status in active_Statuses]
        active_sids = {j.session_id for j in active_jobs if j.session_id}
        headless_finalizing = sum(1 for sid in self._finalizing_sessions if sid not in active_sids)
        return len(active_jobs) + headless_finalizing

    def active_recording_count(self) -> int:
        return sum(
            1 for j in self.jobs.values()
            if j.status in {"queued", "recording"} and not j.job_id.startswith("merge_")
        )

    def pending_upload_parts_count(self) -> int:
        return sum(q.qsize() for q in self._upload_queues.values())

    def job_pending_upload_count(self, job_id: str) -> int:
        q = self._upload_queues.get(job_id)
        return q.qsize() if q is not None else 0

    def total_speed_bps(self) -> float:
        return round(
            sum(float(j.speed or 0.0) for j in self.jobs.values() if j.status in {"recording", "uploading"}),
            1,
        )

    def sync_drive_pool(self, payload: dict[str, Any]) -> None:
        accounts = payload.get("accounts") or []
        settings = payload.get("poolSettings") or {}
        buf = settings.get("safetyBufferBytes")
        self.drive_pool.sync_accounts(accounts, safety_buffer_bytes=buf)
        if accounts:
            self._save_cached_drive_pool(payload)
        for job in self.jobs.values():
            job.retry_event.set()

    def update_drive_token(self, account_id: str, access_token: str, expires_at: float) -> None:
        self.drive_pool.update_token(account_id, access_token, expires_at)
        for job in self.jobs.values():
            job.retry_event.set()

    def _get_coalescer(
        self,
        session_id: str,
        options: dict[str, Any],
        job: RecordJobState | None = None,
    ) -> PartCoalescer:
        if session_id not in self._coalescers:
            min_sec = int(options.get("minPartSeconds") or MIN_PART_SECONDS)
            split_mode = str(options.get("splitMode") or "time")
            split_time_min = int(options.get("splitTime") or DEFAULT_SPLIT_MINUTES)
            target_sec = max(min_sec, split_time_min * 60) if split_mode == "time" else max(min_sec, 1800)

            def _on_intro_dropped(dropped_frag: PendingFragment, reason: str) -> None:
                fp = compute_segment_fingerprint(dropped_frag.path)
                if fp is not None:
                    self.intro_store.observe_leading_segment(fp, session_id, mismatch_with_main=True)
                dropped_frag.path.unlink(missing_ok=True)
                if job is not None:
                    job.log(
                        f"[Intro Guard ✓] Đã tự động loại bỏ đoạn intro đầu luồng khác chuẩn "
                        f"({dropped_frag.path.name}, {dropped_frag.duration:.1f}s, {reason}) và ghi nhớ fingerprint vào Blacklist."
                    )

            self._coalescers[session_id] = PartCoalescer(
                min_part_seconds=min_sec,
                target_part_seconds=target_sec,
                drop_leading_intro=True,
                on_intro_dropped=_on_intro_dropped,
            )
        return self._coalescers[session_id]

    async def _preflight_hls_playlist_intro(
        self,
        quality_url: str,
        headers: dict[str, str],
        proxy_url: str = "",
    ) -> PlaylistIntroAnalysis | None:
        """
        Layer 1.1: Inspect HLS .m3u8 manifest right before launching FFmpeg to skip leading
        #EXT-X-DISCONTINUITY / #EXT-X-MAP intro bumpers without downloading them.
        """
        raw_u = str(quality_url or "").strip()
        if not raw_u:
            return None
        m3u8_text: str | None = None
        if raw_u.lower().endswith(".m3u8") and Path(raw_u).is_file():
            try:
                m3u8_text = Path(raw_u).read_text(encoding="utf-8", errors="ignore")
            except OSError:
                m3u8_text = None
        elif self.playlist_fetch_fn is not None and ".m3u8" in raw_u.lower():
            try:
                m3u8_text = await asyncio.wait_for(
                    self.playlist_fetch_fn(raw_u, headers, proxy_url),
                    timeout=3.5,
                )
            except Exception:
                m3u8_text = None
        if not m3u8_text:
            return None
        return analyze_hls_playlist_for_intro(m3u8_text, raw_u)

    def _is_recorded_fragment_blacklisted_intro(
        self,
        file_path: Path,
        probed_info: dict[str, Any],
        session_id: str,
        coalescer: PartCoalescer,
    ) -> tuple[bool, str]:
        """
        Layer 1.2: Check leading recorded fragments (<= 30s, before first main part is emitted)
        against the cross-video IntroFingerprintStore (Blacklist + Auto-learn).
        """
        if coalescer._emitted_group_count > 0:
            return False, ""
        dur = float(probed_info.get("duration") or 0.0)
        if dur <= 0.0 or dur > DEFAULT_MAX_INTRO_SECONDS + 5.0:
            return False, ""
        is_bl, bl_reason, fp = self.intro_store.is_file_blacklisted(file_path)
        if is_bl:
            return True, bl_reason
        if fp is not None and dur <= DEFAULT_MAX_INTRO_SECONDS:
            auto_bl, auto_reason = self.intro_store.observe_leading_segment(fp, session_id, mismatch_with_main=False)
            if auto_bl:
                return True, auto_reason
        return False, ""

    def _session_lock(self, session_id: str) -> asyncio.Lock:
        if session_id not in self._session_locks:
            self._session_locks[session_id] = asyncio.Lock()
        return self._session_locks[session_id]

    async def _emit(self, event_type: str, job: RecordJobState) -> None:
        job.extra_view["pendingUploadCount"] = self.job_pending_upload_count(job.job_id)
        if self.notify_cb:
            is_merge_or_conv = job.job_id.startswith(("merge_", "conv_"))
            sess = None if is_merge_or_conv else self.session_manager.get(job.session_id)
            try:
                if event_type == "progress":
                    delta = job.consume_delta(sess)
                    await self.notify_cb("job_delta", {"jobId": job.job_id, "delta": delta})
                else:
                    job._emitted_log_count = len(job.logs)
                    await self.notify_cb(event_type, {"jobId": job.job_id, "job": job.view(sess)})
            except Exception:
                pass

    async def _resolve_fresh_stream(self, job: RecordJobState) -> dict[str, Any] | None:
        raw_q = str(job.quality_label or "").strip().lower()
        is_auto_or_best = (
            bool(job.options.get("alwaysBestQuality"))
            or raw_q in {"best", "auto", "highest", "max", ""}
            or raw_q.startswith("auto(")
            or raw_q.startswith("auto (")
        )
        target_q = "best" if is_auto_or_best else job.quality_label
        if self.local_resolve_fn:
            try:
                res = await self.local_resolve_fn(job.username, job.platform, target_q)
                if res and (res.get("qualityUrl") or res.get("online") is False):
                    return res
            except Exception:
                pass
        if self.request_fresh_url_cb:
            try:
                return await self.request_fresh_url_cb(job.job_id, job.username, job.platform, target_q)
            except Exception:
                pass
        return None

    def start_record(self, payload: dict[str, Any]) -> RecordJobState:
        if payload.get("drivePool"):
            self.sync_drive_pool(payload["drivePool"])

        username = str(payload.get("username") or "").strip()
        platform = str(payload.get("platform") or "stripchat").strip().lower()
        quality_url = str(payload.get("qualityUrl") or "").strip()
        if platform == "stripchat" and quality_url:
            quality_url = normalize_stripchat_hls_url(quality_url)
        quality_label = str(payload.get("qualityLabel") or "Auto").strip()
        stream_id = str(payload.get("streamId") or "").strip()
        options = dict(payload.get("options") or {})
        gap_minutes = int(options.get("sessionGapMinutes") or SESSION_GAP_MINUTES)

        # Avoid duplicate active recording for same streamer
        for existing in self.jobs.values():
            if (
                existing.username.lower() == username.lower()
                and existing.platform == platform
                and existing.status in {"queued", "recording", "merging", "uploading", "waiting_target_account"}
            ):
                return existing

        resume_session_data = payload.get("resumeSession")
        if isinstance(resume_session_data, dict) and (resume_session_data.get("session_id") or resume_session_data.get("sessionId")):
            session = self.session_manager.import_or_resume_session(resume_session_data)
            resumed = True
            handed_in = True
        else:
            handed_in = False
            session, resumed = self.session_manager.resolve_or_create_session(
                platform,
                username,
                stream_id=stream_id,
                quality_label=quality_label,
                gap_minutes=gap_minutes,
            )

        initial_uploaded = sum(int(u.get("size") or 0) for u in session.uploaded_parts if isinstance(u, dict))
        job_id = str(payload.get("jobId") or f"rec_{uuid.uuid4().hex[:10]}")
        job = RecordJobState(
            job_id=job_id,
            session_id=session.session_id,
            username=username,
            platform=platform,
            quality_label=quality_label,
            quality_url=quality_url,
            headers=dict(payload.get("headers") or {}),
            options=options,
            status="queued",
            step="initializing",
            uploaded_bytes=initial_uploaded,
        )
        job.bytes_done = self._calc_total_bytes(session, job)
        if handed_in:
            job.log(f"[Zero-Downtime Handoff] Tiếp nhận luồng từ server cũ -> ghi nối tiếp vào folder {session.folder_name} (part #{session.next_part_index})")
        elif resumed:
            job.log(f"Phát hiện buổi stream gần nhất (< {gap_minutes}p). Tiếp tục ghi vào folder: {session.folder_name} (part #{session.next_part_index})")
        else:
            job.log(f"Bắt đầu buổi stream mới: {session.folder_name}")

        if self.draining:
            job.drain_after_current_part = True
            job.drain_requested_at = time.monotonic()
            job.replacement_room_id = self.replacement_room_id

        self.jobs[job_id] = job
        self._tasks[job_id] = asyncio.create_task(self._run_record_job(job))
        return job

    def stop_record(self, job_id_or_username: str, *, finalize: bool = False) -> bool:
        needle = str(job_id_or_username or "").strip()
        if not needle:
            return False
        targets: list[RecordJobState] = []
        if needle in self.jobs:
            targets.append(self.jobs[needle])
        else:
            needle_low = needle.lower()
            stoppable = {"queued", "recording", "merging", "uploading", "waiting_target_account"}
            for j in self.jobs.values():
                if j.job_id.startswith(("merge_", "conv_")):
                    continue
                if j.username.lower() == needle_low and j.status in stoppable:
                    targets.append(j)
        if not targets:
            return False

        for target in targets:
            was_stopped = target.stop_requested
            target.stop_requested = True
            target.finalize_on_stop = target.finalize_on_stop or finalize
            target.retry_event.set()
            if not was_stopped:
                target.log(
                    "[Stop] Đã nhận lệnh dừng ghi từ người dùng"
                    + (" (đóng phiên)..." if finalize else " — đang lưu phần vừa ghi...")
                )
            proc = self._active_procs.get(target.job_id)
            if proc and proc.poll() is None:
                try:
                    proc.terminate()
                except Exception:
                    pass
            try:
                loop = asyncio.get_running_loop()
                loop.create_task(self._emit("progress", target))
            except RuntimeError:
                pass
        return True

    def force_upload_record(self, job_id_or_username: str = "", *, all_active: bool = False) -> dict[str, Any]:
        """
        Immediately cut & flush the in-progress recording part(s) to Google Drive
        without stopping the recording session.
        """
        needle = str(job_id_or_username or "").strip()
        needle_low = needle.lower()
        targets: list[RecordJobState] = []
        active_statuses = {"queued", "recording", "waiting_target_account"}

        for j in self.jobs.values():
            if j.job_id.startswith(("merge_", "conv_")) or j.stop_requested:
                continue
            if j.status not in active_statuses:
                continue
            if all_active:
                targets.append(j)
            elif needle and (j.job_id == needle or j.username.lower() == needle_low):
                targets.append(j)

        triggered_ids: list[str] = []
        triggered_users: list[str] = []
        for j in targets:
            j.force_upload_requested = True
            j.retry_event.set()
            triggered_ids.append(j.job_id)
            triggered_users.append(j.username)
            proc = self._active_procs.get(j.job_id)
            if proc and proc.poll() is None:
                j.log("[Force Upload] Đã nhận lệnh ép cắt & upload ngay part hiện tại lên Google Drive...")
                try:
                    proc.terminate()
                except Exception:
                    pass
            else:
                coalescer = self._coalescers.get(j.session_id)
                up_q = self._upload_queues.get(j.job_id)
                flushed = coalescer.flush_all() if coalescer else []
                if flushed and up_q is not None:
                    up_q.put_nowait(flushed)
                    j.force_upload_requested = False
                    j.log(f"[Force Upload ✓] Đã đẩy ngay {len(flushed)} mảnh đang chờ lên hàng đợi Google Drive.")
                else:
                    j.log("[Force Upload] Đã kích hoạt ưu tiên đẩy part hiện tại lên Google Drive...")
            try:
                loop = asyncio.get_running_loop()
                loop.create_task(self._emit("progress", j))
            except RuntimeError:
                pass

        return {
            "ok": len(triggered_ids) > 0 or all_active,
            "count": len(triggered_ids),
            "triggeredJobs": triggered_ids,
            "usernames": triggered_users,
        }

    def begin_drain(
        self,
        *,
        reason: str = "rotation_8h",
        replacement_room_id: str = "",
        max_wait_sec: float = 42 * 60.0,
    ) -> dict[str, Any]:
        """
        Graceful 8h rotation drain:
        Do NOT interrupt in-progress parts! Let each active job finish downloading
        its current segment, upload that completed part to Drive, and immediately
        hand off the streamer + session state to the replacement server.
        """
        self.draining = True
        self.draining_reason = str(reason or "rotation_8h")
        if replacement_room_id:
            self.replacement_room_id = str(replacement_room_id)
        now_m = time.monotonic()
        draining_jobs: list[str] = []
        for j in self.jobs.values():
            if j.status in {"queued", "recording", "waiting_target_account"} and not j.job_id.startswith("merge_"):
                if not j.drain_after_current_part:
                    j.drain_after_current_part = True
                    j.drain_requested_at = now_m
                    j.drain_max_wait_sec = max(60.0, float(max_wait_sec or 42 * 60.0))
                    j.replacement_room_id = self.replacement_room_id
                    drain_tag = "Force Xoay vòng" if "manual" in self.draining_reason else "Xoay vòng 8h"
                    j.log(
                        f"[{drain_tag}] Server mới ({self.replacement_room_id or 'ready'}) đã sẵn sàng. "
                        f"Đang tải nốt & upload xong part hiện tại rồi bàn giao ngay không gián đoạn..."
                    )
                    asyncio.create_task(self._emit("progress", j))
                draining_jobs.append(j.job_id)

        asyncio.create_task(self._check_and_emit_server_drained())
        return {
            "ok": True,
            "draining": True,
            "reason": self.draining_reason,
            "replacementRoomId": self.replacement_room_id,
            "drainingJobs": draining_jobs,
            "activeJobs": self.active_job_count(),
        }

    def request_job_handoff(
        self,
        job_id: str,
        *,
        replacement_room_id: str = "",
        reason: str = "autoscale_rebalance",
        max_wait_sec: float = 42 * 60.0,
    ) -> dict[str, Any]:
        """Gracefully hand off a single active job at its next part boundary without draining the whole server."""
        j = self.jobs.get(job_id)
        if not j or j.status not in {"queued", "recording", "waiting_target_account"} or j.job_id.startswith("merge_"):
            return {"ok": False, "jobId": job_id}
        if not j.drain_after_current_part:
            j.drain_after_current_part = True
            j.drain_requested_at = time.monotonic()
            j.drain_max_wait_sec = max(60.0, float(max_wait_sec or 42 * 60.0))
            if replacement_room_id:
                j.replacement_room_id = str(replacement_room_id)
            j.log(
                f"[Auto-Scale] Chia tải sang server {j.replacement_room_id or 'mới'}: "
                f"ghi nốt part hiện tại rồi bàn giao ngay không gián đoạn..."
            )
            asyncio.create_task(self._emit("progress", j))
        return {"ok": True, "jobId": job_id, "replacementRoomId": j.replacement_room_id, "reason": reason}

    async def _check_and_emit_server_drained(self) -> None:
        if not self.draining or self._server_drained_emitted:
            return
        await asyncio.sleep(0.2)
        if self._finalizing_sessions or self.active_job_count() > 0 or self.pending_upload_parts_count() > 0:
            return
        if any(not t.done() for t in self._upload_workers.values()):
            return
        self._server_drained_emitted = True
        print(f"[✓] Server drained cleanly (reason={self.draining_reason}). Ready to release VM.", flush=True)
        if self.notify_cb:
            try:
                await self.notify_cb("server_drained", {
                    "reason": self.draining_reason,
                    "replacementRoomId": self.replacement_room_id,
                    "activeJobs": 0,
                })
            except Exception:
                pass
        if self.exit_on_drain:
            await asyncio.sleep(3.0)
            os._exit(0)

    def delete_job(self, job_id: str) -> bool:
        target = self.jobs.get(job_id)
        if not target:
            return False
        if target.status in {"queued", "recording", "merging", "uploading", "waiting_target_account"}:
            self.stop_record(job_id, finalize=False)
        self.jobs.pop(job_id, None)
        task = self._tasks.pop(job_id, None)
        if task and not task.done():
            task.cancel()
        return True

    async def _checked_download_file(
        self,
        acc: DriveAccount,
        fid: str,
        dest: Path,
        expected_size: int = 0,
        progress_cb: Callable[[int, int], Awaitable[None]] | None = None,
    ) -> None:
        is_real_downloader = getattr(self.drive_uploader.download_file, "__func__", None) is DriveUploader.download_file
        await self.drive_uploader.download_file(acc, fid, dest, progress_cb=progress_cb)
        if not dest.is_file() or dest.stat().st_size == 0:
            dest.unlink(missing_ok=True)
            raise RuntimeError(f"Downloaded file {dest.name} is empty (0 bytes)")
        if is_real_downloader and expected_size > 0:
            actual = dest.stat().st_size
            if actual < int(expected_size * 0.98):
                dest.unlink(missing_ok=True)
                raise RuntimeError(f"Downloaded file {dest.name} truncated ({actual}/{expected_size} bytes)")

    async def _download_part_from_any_account(
        self,
        part: dict[str, Any],
        dest: Path,
        *,
        preferred_acc_id: str = "",
        progress_cb: Callable[[int, int], Awaitable[None]] | None = None,
    ) -> DriveAccount:
        fname = str(part.get("fileName") or dest.name).strip()
        fid = str(part.get("fileId") or "").strip()
        expected_size = int(part.get("size") or 0)
        acc_id = str(part.get("driveAccountId") or preferred_acc_id or "").strip()
        acc = self.drive_pool.accounts.get(acc_id) if acc_id else None

        saw_missing_404 = False
        if acc and fid:
            try:
                await self._checked_download_file(acc, fid, dest, expected_size, progress_cb=progress_cb)
                return acc
            except DrivePartMissingError:
                saw_missing_404 = True
            except Exception:
                pass

        # Fallback: search across all accounts in Drive Pool by fileName (or try fid across other accounts)
        if fname:
            found = await self.drive_uploader.find_file_across_accounts(
                self.drive_pool,
                fname,
                preferred_account_id=acc_id or preferred_acc_id,
            )
            if found:
                f_acc, f_meta = found
                part["fileId"] = str(f_meta["id"])
                part["driveAccountId"] = f_acc.id
                part["driveAccountEmail"] = f_acc.email
                if f_meta.get("driveFolderId"):
                    part["driveFolderId"] = str(f_meta["driveFolderId"])
                meta_sz = int(f_meta.get("size") or expected_size or 0)
                await self._checked_download_file(f_acc, str(f_meta["id"]), dest, meta_sz, progress_cb=progress_cb)
                return f_acc

        if fid:
            for cand_acc in self.drive_pool.accounts.values():
                if cand_acc.status == "RELOGIN_REQUIRED" or (acc and cand_acc.id == acc.id):
                    continue
                try:
                    await self._checked_download_file(cand_acc, fid, dest, expected_size, progress_cb=progress_cb)
                    part["driveAccountId"] = cand_acc.id
                    part["driveAccountEmail"] = cand_acc.email
                    return cand_acc
                except DrivePartMissingError:
                    saw_missing_404 = True
                    continue
                except Exception:
                    continue

        if saw_missing_404 or not fid:
            raise DrivePartMissingError(
                fid or fname,
                f"Part '{fname}' ({fid}) đã bị xóa hoặc không còn tồn tại trên Google Drive.",
            )
        raise RuntimeError(f"Không tìm thấy hoặc không thể tải part '{fname}' ({fid}) trên bất kỳ tài khoản Drive nào.")

    async def _delete_merged_part_folders_and_files(
        self,
        part_folders: list[tuple[Any, str]],
        parts_records: list[tuple[dict[str, Any], Any]],
        job: RecordJobState | None = None,
    ) -> tuple[int, int]:
        deleted_folder_ids: set[tuple[str, str]] = set()
        folders_deleted = 0
        files_deleted = 0
        clean_sem = asyncio.Semaphore(8)

        unique_folders: list[tuple[Any, str]] = []
        seen_folder_keys: set[tuple[str, str]] = set()
        for f_acc, folder_id in part_folders:
            if not f_acc or not folder_id or (f_acc.id, folder_id) in seen_folder_keys:
                continue
            seen_folder_keys.add((f_acc.id, folder_id))
            unique_folders.append((f_acc, folder_id))

        async def _del_one_folder(f_acc: Any, folder_id: str) -> None:
            nonlocal folders_deleted
            async with clean_sem:
                if await self.drive_uploader.delete_folder_tree(f_acc, folder_id):
                    deleted_folder_ids.add((f_acc.id, folder_id))
                    folders_deleted += 1

        if unique_folders:
            await asyncio.gather(*(_del_one_folder(f_acc, fid) for f_acc, fid in unique_folders))

        # Also clean up any individual part file whose folder wasn't deleted (e.g. flat folder or mock test)
        leftover_files: list[tuple[str, Any]] = []
        for part, src_acc in parts_records:
            fid = str(part.get("fileId") or "")
            dfid = str(part.get("driveFolderId") or "")
            if not fid or not src_acc:
                continue
            if dfid and (src_acc.id, dfid) in deleted_folder_ids:
                files_deleted += 1
                continue
            leftover_files.append((fid, src_acc))

        async def _del_one_file(fid: str, src_acc: Any) -> None:
            nonlocal files_deleted
            async with clean_sem:
                if await self.drive_uploader.delete_file(src_acc, fid):
                    files_deleted += 1

        if leftover_files:
            await asyncio.gather(*(_del_one_file(fid, src_acc) for fid, src_acc in leftover_files))

        if job:
            job.log(
                f"[Cleanup ✓] Đã tự động xóa {folders_deleted} folder part gốc "
                f"(cùng toàn bộ {max(files_deleted, len(parts_records))} part lẻ) trên Google Drive."
            )
        return folders_deleted, files_deleted

    def close_grace_session(self, session_id: str) -> bool:
        """
        Mark an inactive/grace_period session as completed in local RAM/disk when the user
        triggers a remote Drive Merge on it, ensuring a subsequent public return after P2P/Private
        starts a brand-new session folder instead of appending to an already-merged folder.
        """
        sess = self.session_manager.get(session_id)
        if not sess:
            return False
        has_active_job = any(
            j.session_id == session_id
            and not j.job_id.startswith(("merge_", "conv_"))
            and j.status in {"queued", "recording", "uploading", "waiting_target_account"}
            for j in self.jobs.values()
        )
        if has_active_job:
            return False
        if sess.status != "completed":
            sess.status = "completed"
            sess.ended_at = time.time()
            self.session_manager.save_session(sess)
        return True

    async def finalize_session(self, session_id: str, job: RecordJobState | None = None) -> dict[str, Any]:
        sess = self.session_manager.get(session_id)
        if not sess:
            return {"ok": False, "error": "Session not found"}

        if job is None:
            # Attach to the most recent job of this session (e.g. when triggered by 20m grace-period watchdog)
            job = next(
                (j for j in reversed(list(self.jobs.values())) if j.session_id == session_id and not j.job_id.startswith("merge_")),
                None,
            )

        self._finalizing_sessions.add(session_id)
        try:
            async with self._session_lock(session_id):
                if sess.status == "completed":
                    return {"ok": True, "session": sess.to_public_dict()}
                sess.status = "finalizing"
                self.session_manager.save_session(sess)

                opts = job.options if job else {}
                merge_mode = str(opts.get("mergeMode") or "parts_only")

                if job:
                    job.status = "uploading" if merge_mode == "parts_only" else "merging"
                    job.step = "finalizing"
                    if merge_mode == "parts_only":
                        job.log(f"Đang đóng buổi stream {sess.folder_name} (chế độ giữ nguyên từng part trên Drive, không tự ghép full để tiết kiệm quota)...")
                    else:
                        job.log(f"Đang đóng buổi stream {sess.folder_name} và tự động ghép thành video hoàn chỉnh...")
                    await self._emit("progress", job)

                # 1. Flush any remaining pending short fragments in PartCoalescer
                coalescer = self._coalescers.get(session_id)
                if coalescer:
                    leftover = coalescer.flush_all()
                    if leftover:
                        await self._build_and_upload_group(sess, leftover, job)

                # 2. Full Session Merge across ALL Drive accounts (only when explicitly enabled, skipped in parts_only mode)
                local_parts_dir = Path(sess.local_dir) / "parts"
                local_by_name = {
                    p.name.lower(): p
                    for p in (local_parts_dir.iterdir() if local_parts_dir.is_dir() else [])
                    if p.is_file()
                }

                merged_and_cleaned = False
                merged_output_name = f"{sess.folder_name}.mp4"
                if merge_mode != "parts_only" and self.drive_pool.accounts:
                    merge_work_dir = Path(sess.local_dir) / "finalize_merge"
                    merge_work_dir.mkdir(parents=True, exist_ok=True)
                    try:
                        discovery = await self.drive_uploader.discover_session_parts_across_accounts(
                            self.drive_pool,
                            drive_relative_dir=sess.drive_relative_dir,
                            folder_name=sess.folder_name,
                            username=sess.username,
                            known_parts=sess.uploaded_parts,
                            known_folders_by_account=sess.drive_folders_by_account,
                        )
                        all_parts = discovery["parts"]
                        part_folders = list(discovery["partFolders"])
                        parent_rel = discovery["parentRelativeDir"]
                        primary_acc_id = discovery["primaryAccountId"] or sess.active_drive_account_id
                        primary_parent_fid = str(discovery.get("primaryParentFolderId") or "")

                        if len(all_parts) >= 1:
                            remote_missing_bytes = sum(
                                int(p.get("size") or 0)
                                for p in all_parts
                                if str(p.get("fileName") or "").lower() not in local_by_name
                            )
                            total_est_bytes = sum(
                                local_by_name[str(p.get("fileName") or "").lower()].stat().st_size
                                if str(p.get("fileName") or "").lower() in local_by_name
                                else int(p.get("size") or 0)
                                for p in all_parts
                            )
                            skip, reason, _ = should_skip_merge_due_to_space(
                                Path(sess.local_dir),
                                total_est_bytes + remote_missing_bytes,
                                opts,
                            )
                            if skip:
                                if job:
                                    job.log(f"[Merge] Bỏ qua ghép tổng do thiếu dung lượng tạm ({reason}). Giữ nguyên folder part trên Drive.")
                            else:
                                ordered_inputs: list[Path] = []
                                parts_records: list[tuple[dict[str, Any], Any]] = []
                                for idx, p_info in enumerate(all_parts, start=1):
                                    fname = str(p_info.get("fileName") or f"part{idx:03d}.mkv")
                                    local_hit = local_by_name.get(fname.lower())
                                    acc_obj = self.drive_pool.accounts.get(str(p_info.get("driveAccountId") or primary_acc_id))
                                    if local_hit and local_hit.is_file():
                                        ordered_inputs.append(local_hit)
                                        parts_records.append((p_info, acc_obj))
                                    else:
                                        dl_dest = merge_work_dir / f"{idx:03d}_{safe_name(fname)}"
                                        if job:
                                            job.log(f"[Merge] Đang tải part #{idx}/{len(all_parts)} ({fname}) từ Drive Pool để ghép tổng...")
                                            await self._emit("progress", job)
                                        try:
                                            used_acc = await self._download_part_from_any_account(
                                                p_info,
                                                dl_dest,
                                                preferred_acc_id=primary_acc_id,
                                            )
                                        except DrivePartMissingError:
                                            if job:
                                                job.log(f"[Merge] ⚠ Bỏ qua part đã bị xóa trên Drive: {fname}")
                                            continue
                                        if p_info.get("driveFolderId"):
                                            if not any(a.id == used_acc.id and fid == p_info["driveFolderId"] for a, fid in part_folders):
                                                part_folders.append((used_acc, str(p_info["driveFolderId"])))
                                        ordered_inputs.append(dl_dest)
                                        parts_records.append((p_info, used_acc))

                                if not ordered_inputs:
                                    raise RuntimeError("Không còn part nào tồn tại trên Drive để ghép tổng.")

                                base_folder_name = safe_name(
                                    sess.folder_name
                                    or (sess.drive_relative_dir.rsplit("/", 1)[-1] if sess.drive_relative_dir else "")
                                    or sess.session_id
                                )
                                want_mp4 = str(opts.get("fullContainer") or "mp4").strip().lower() != "mkv"
                                full_video_name = f"{base_folder_name}.mp4" if want_mp4 else f"{base_folder_name}.mkv"
                                full_path = merge_work_dir / full_video_name
                                if job:
                                    job.log(f"[Phase 2 Auto-MP4] Đang ghép & chuyển sang MP4 ({len(ordered_inputs)} phần) -> {parent_rel}/{full_video_name}...")
                                    await self._emit("progress", job)

                                skipped_parts: list[dict[str, Any]] = []
                                with collect_skipped_parts() as _skipped_bucket, intro_guard_context(
                                    self.intro_store, video_id=sess.session_id
                                ):
                                    if want_mp4:
                                        try:
                                            async with self._concat_sem:
                                                await async_concat_to_mp4(ordered_inputs, full_path)
                                        except Exception:
                                            full_video_name = f"{base_folder_name}.mkv"
                                            full_path = merge_work_dir / full_video_name
                                            async with self._concat_sem:
                                                await async_concat_media_files(ordered_inputs, full_path)
                                    else:
                                        async with self._concat_sem:
                                            await async_concat_media_files(ordered_inputs, full_path)
                                    skipped_parts = list(_skipped_bucket)
                                merged_output_name = full_video_name
                                keep_sources = _should_keep_sources_on_skip(skipped_parts, total_est_bytes)
                                intro_dropped = [sp for sp in skipped_parts if str(sp.get("reason") or "").startswith("intro_")]
                                corrupt_skipped = [sp for sp in skipped_parts if not str(sp.get("reason") or "").startswith("intro_")]
                                if intro_dropped and job:
                                    intro_desc = ", ".join(str(sp.get("fileName")) for sp in intro_dropped[:3])
                                    job.log(f"[Intro Guard ✓] Đã tự động lọc bỏ {len(intro_dropped)} part intro ở đầu khi ghép: {intro_desc}")
                                if corrupt_skipped and job:
                                    skipped_desc = ", ".join(
                                        f"{sp.get('fileName')} ({sp.get('size', 0)}B)" for sp in corrupt_skipped[:3]
                                    )
                                    job.log(f"[Merge] ⚠ Đã tự động bỏ qua {len(corrupt_skipped)} part hỏng/rỗng: {skipped_desc}")
                                    if keep_sources:
                                        job.log("[Cleanup Guard] Giữ nguyên folder part gốc trên Drive vì có part dung lượng lớn (>=5MB) bị bỏ qua.")

                                # Free downloaded temp part copies before uploading merged video
                                for inp in ordered_inputs:
                                    if inp.parent == merge_work_dir and inp != full_path:
                                        inp.unlink(missing_ok=True)

                                parent_sess = StreamSession(
                                    session_id=sess.session_id,
                                    platform=sess.platform,
                                    username=sess.username,
                                    folder_name=parent_rel.rsplit("/", 1)[-1],
                                    drive_relative_dir=parent_rel,
                                    local_dir=sess.local_dir,
                                    active_drive_account_id="",
                                )
                                parent_sess._preferred_folder_account_id = primary_acc_id  # type: ignore[attr-defined]
                                if job:
                                    job.status = "uploading"
                                    job.current_file = full_video_name
                                    job.log(f"[Drive] Đang upload video hoàn chỉnh {parent_rel}/{full_video_name}...")
                                    await self._emit("progress", job)

                                up_res = await self._upload_file_with_pool(
                                    parent_sess,
                                    full_path,
                                    full_video_name,
                                    job,
                                    replace_existing=True,
                                    preferred_folder_id=primary_parent_fid,
                                )

                                if up_res.get("fileId") and int(up_res.get("size") or 0) > 0:
                                    sess.merged_full_file = up_res
                                    sess.drive_relative_dir = parent_rel
                                    if up_res.get("driveAccountId"):
                                        sess.active_drive_account_id = str(up_res["driveAccountId"])
                                    if up_res.get("driveAccountEmail"):
                                        sess.active_drive_email = str(up_res["driveAccountEmail"])
                                    if up_res.get("driveFolderId") and up_res.get("driveAccountId"):
                                        sess.drive_folders_by_account[str(up_res["driveAccountId"])] = str(up_res["driveFolderId"])
                                    if job:
                                        job.log(f"[Drive ✓] Đã upload video hoàn chỉnh {parent_rel}/{full_video_name} lên {up_res.get('driveAccountEmail')}.")
                                    if not keep_sources:
                                        await self._delete_merged_part_folders_and_files(part_folders, parts_records, job)
                                        sess.uploaded_parts = []
                                        merged_and_cleaned = True
                    except Exception as m_err:
                        if job:
                            job.log(f"[Merge] Lỗi ghép tổng (các part gốc trên Drive vẫn được giữ an toàn): {m_err}")
                    finally:
                        shutil.rmtree(merge_work_dir, ignore_errors=True)

                # 3. Only upload _session_manifest.json into part folder if part folder was NOT merged & deleted
                if not merged_and_cleaned:
                    await self._sync_manifest_to_drive(sess, job)

                # 4. Cleanup local temp parts after confirmed Drive upload / merge
                for lf in list(local_by_name.values()):
                    if merged_and_cleaned or any(u.get("fileName") == lf.name for u in sess.uploaded_parts):
                        lf.unlink(missing_ok=True)

                sess.status = "completed"
                sess.ended_at = time.time()
                self.session_manager.save_session(sess)
                if job:
                    job.status = "completed"
                    job.step = "completed"
                    summary_note = (
                        f"đã ghép & convert MP4 lên {sess.drive_relative_dir}/{merged_output_name} & xóa hoàn toàn folder {sess.folder_name}"
                        if merged_and_cleaned
                        else f"{len(sess.uploaded_parts)} đoạn trên Drive"
                    )
                    job.log(f"Hoàn tất buổi stream {sess.folder_name} ({summary_note}).")
                    await self._emit("done", job)

                return {"ok": True, "session": sess.to_public_dict()}
        finally:
            self._finalizing_sessions.discard(session_id)
            if self.draining:
                asyncio.create_task(self._check_and_emit_server_drained())

    async def _upload_file_with_pool(
        self,
        sess: StreamSession,
        local_path: Path,
        remote_name: str,
        job: RecordJobState | None = None,
        *,
        replace_existing: bool = False,
        preferred_folder_id: str = "",
        progress_cb: Callable[[int, int], Awaitable[None]] | None = None,
    ) -> dict[str, Any]:
        while True:
            try:
                async def on_failover(old_id: str, next_id: str, reason: str) -> None:
                    old_acc = self.drive_pool.accounts.get(old_id)
                    next_acc = self.drive_pool.accounts.get(next_id) if next_id else None
                    old_slot = self.drive_pool.account_slot_number(old_id)
                    next_slot = self.drive_pool.account_slot_number(next_id) if next_id else 0
                    if job:
                        old_lbl = f"#{old_slot} ({old_acc.email or old_id})" if old_acc else old_id
                        next_lbl = f"#{next_slot} ({next_acc.email or next_id})" if next_acc else "chờ acc mới"
                        job.log(f"[Drive Failover] Chuyển theo thứ tự cố định: {old_lbl} -> {next_lbl} ({reason})")
                        await self._emit("progress", job)
                    if self.notify_cb:
                        try:
                            await self.notify_cb(
                                "drive_account_status",
                                {
                                    "accountId": old_id,
                                    "accountEmail": old_acc.email if old_acc else "",
                                    "nextAccountId": next_id,
                                    "nextAccountEmail": next_acc.email if next_acc else "",
                                    "status": reason,
                                    "dailyLimitUntil": int((old_acc.dailyLimitUntil if old_acc else 0.0) * 1000),
                                    "dailyUploadedBytes": int(old_acc.dailyUploadedBytes if old_acc else 0),
                                },
                            )
                        except Exception:
                            pass

                async with self._upload_sem:
                    return await self.drive_uploader.upload_with_failover(
                        self.drive_pool,
                        local_path,
                        sess.drive_relative_dir,
                        preferred_account_id=sess.active_drive_account_id,
                        preferred_folder_id=preferred_folder_id,
                        preferred_folder_account_id=str(getattr(sess, "_preferred_folder_account_id", "") or ""),
                        remote_name=remote_name,
                        replace_existing=replace_existing,
                        on_log=job.log if job else None,
                        on_failover=on_failover,
                        progress_cb=progress_cb,
                    )
            except AllDriveAccountsExhaustedError as exc:
                if not job:
                    raise
                job.status = "waiting_target_account"
                job.step = "uploading"
                job.error = str(exc)
                job.log(f"[Drive Pool] {exc} — Đang chờ thêm/đổi tài khoản Google Drive...")
                job.retry_event.clear()
                await self._emit("progress", job)
                await job.retry_event.wait()
                if job.stop_requested and job.finalize_on_stop:
                    raise
                job.error = ""
                job.status = "recording" if job.job_id in self._active_procs else "uploading"
                job.step = "recording" if job.job_id in self._active_procs else "uploading"

    async def _sync_manifest_to_drive(self, sess: StreamSession, job: RecordJobState | None = None) -> None:
        if sess.status == "handed_off":
            return
        if not sess.manifest_path().is_file() or not self.drive_pool.accounts:
            return
        if not sess.uploaded_parts and not sess.merged_full_file:
            return
        for attempt in range(2):
            try:
                await self._upload_file_with_pool(
                    sess,
                    sess.manifest_path(),
                    "_session_manifest.json",
                    job,
                    replace_existing=True,
                )
                return
            except Exception as exc:
                if attempt == 0:
                    await asyncio.sleep(1.5)
                    continue
                if job:
                    job.log(f"[Drive Manifest] ⚠ Không thể đồng bộ _session_manifest.json: {exc}")

    async def _build_and_upload_group(
        self,
        sess: StreamSession,
        group: list[PendingFragment],
        job: RecordJobState | None = None,
    ) -> None:
        if not group:
            return
        ext = group[0].path.suffix or ".mkv"
        idx, filename, part_path = self.session_manager.allocate_part_name(
            sess.session_id,
            quality_label=job.quality_label if job else sess.quality_label,
            ext=ext,
            quality_url=job.quality_url if job else "",
        )
        if job:
            job.current_file = filename
            if len(group) > 1:
                job.log(f"[Smart Merge] Đang ghép {len(group)} mảnh nhỏ -> {filename}...")
        if len(group) == 1 and group[0].path.is_file():
            try:
                part_path.parent.mkdir(parents=True, exist_ok=True)
                group[0].path.replace(part_path)
            except OSError:
                tmp_part_path = part_path.with_name(f".tmp_{filename}")
                try:
                    async with self._concat_sem:
                        await async_concat_media_files([g.path for g in group], tmp_part_path)
                    tmp_part_path.replace(part_path)
                finally:
                    tmp_part_path.unlink(missing_ok=True)
        else:
            tmp_part_path = part_path.with_name(f".tmp_{filename}")
            try:
                async with self._concat_sem:
                    await async_concat_media_files([g.path for g in group], tmp_part_path)
                tmp_part_path.replace(part_path)
            finally:
                tmp_part_path.unlink(missing_ok=True)

        # Clean raw files immediately after atomic move to part_path so _calc_total_bytes never double-counts or drops to 0
        for g in group:
            g.path.unlink(missing_ok=True)

        size = part_path.stat().st_size if part_path.is_file() else 0
        total_dur = sum(g.duration for g in group)
        self.session_manager.record_part_created(
            sess.session_id,
            {
                "index": idx,
                "fileName": filename,
                "size": size,
                "duration": round(total_dur, 2),
                "fragmentCount": len(group),
                "createdAt": time.time(),
            },
        )

        if job:
            job.bytes_done = max(job.bytes_done, self._calc_total_bytes(sess, job, raw_dir=Path(sess.local_dir) / "raw"))
            job.log(f"[Drive Upload] Đang tải lên {filename} ({size / (1024*1024):.1f} MB)...")
            await self._emit("progress", job)

        up_started_m = time.monotonic()
        last_up_log_m = up_started_m

        async def _on_part_upload_progress(done_b: int, tot_b: int) -> None:
            nonlocal last_up_log_m
            if not job:
                return
            job.updated_at = time.time()
            denom = max(int(tot_b or size or 1), 1)
            pct = round(min(100.0, (int(done_b or 0) / denom) * 100.0), 1)
            job.extra_view["uploadProgressPct"] = pct
            now_m = time.monotonic()
            if now_m - last_up_log_m >= 30.0 and done_b < denom:
                last_up_log_m = now_m
                job.log(f"[Drive Upload] Đang tải {filename}: {pct}% ({done_b / (1024*1024):.1f}/{denom / (1024*1024):.1f} MB)...")
                await self._emit("progress", job)

        up_res: dict[str, Any] | None = None
        last_up_err: Exception | None = None
        for up_attempt in range(3):
            try:
                up_res = await self._upload_file_with_pool(
                    sess,
                    part_path,
                    filename,
                    job,
                    progress_cb=_on_part_upload_progress,
                )
                break
            except Exception as exc:
                last_up_err = exc
                if job and job.stop_requested and job.finalize_on_stop:
                    raise
                if up_attempt < 2:
                    wait_s = 5.0 * (up_attempt + 1)
                    if job:
                        job.log(f"[Drive Upload] Lỗi tạm thời khi tải {filename} ({exc}), thử lại sau {int(wait_s)}s ({up_attempt + 1}/2)...")
                        await self._emit("progress", job)
                    await asyncio.sleep(wait_s)
                    continue
                raise last_up_err
        assert up_res is not None
        part_record = {**up_res, "fileName": filename, "index": idx, "size": int(up_res.get("size") or size)}
        self.session_manager.record_part_uploaded(sess.session_id, part_record)

        if job:
            sess_uploaded_sum = sum(int(u.get("size") or 0) for u in sess.uploaded_parts if isinstance(u, dict))
            job.uploaded_bytes = max(job.uploaded_bytes + size, sess_uploaded_sum)
            job.bytes_done = max(job.bytes_done, self._calc_total_bytes(sess, job, raw_dir=Path(sess.local_dir) / "raw"))

        await self._sync_manifest_to_drive(sess, job)

        if job:
            job.bytes_done = max(job.bytes_done, self._calc_total_bytes(sess, job, raw_dir=Path(sess.local_dir) / "raw"))
            job.log(f"[Drive] Đã tải lên {filename} -> {up_res.get('driveAccountEmail') or up_res.get('driveAccountId')}")
            await self._emit("progress", job)

        # Free disk aggressively on Colab/Kaggle to prevent ENOSPC with many 1080p streams
        opts = job.options if job else {}
        merge_mode = str(opts.get("mergeMode") or "parts_only")
        parts_dir = part_path.parent
        retained_bytes = sum(f.stat().st_size for f in parts_dir.iterdir() if f.is_file()) if parts_dir.is_dir() else 0
        min_keep_free = (15 * 1024 * 1024 * 1024) if (IS_COLAB or IS_KAGGLE) else (4 * 1024 * 1024 * 1024)
        max_retained = (4 * 1024 * 1024 * 1024) if (IS_COLAB or IS_KAGGLE) else (20 * 1024 * 1024 * 1024)
        if merge_mode == "parts_only" or get_disk_free(part_path) < min_keep_free or retained_bytes > max_retained:
            part_path.unlink(missing_ok=True)

    @staticmethod
    def _calc_total_bytes(sess: StreamSession, job: RecordJobState, *, raw_dir: Path | None = None) -> int:
        uploaded_names: set[str] = set()
        sess_uploaded_bytes = 0
        for u in sess.uploaded_parts:
            if not isinstance(u, dict):
                continue
            uname = str(u.get("fileName") or "").strip()
            if uname:
                uploaded_names.add(uname)
            sess_uploaded_bytes += max(0, int(u.get("size") or 0))

        # Fallback size lookup from sess.parts if an uploaded_parts entry lacked explicit "size"
        if uploaded_names and sess_uploaded_bytes == 0 and sess.parts:
            part_sizes = {
                str(p.get("fileName") or "").strip(): max(0, int(p.get("size") or 0))
                for p in sess.parts
                if isinstance(p, dict) and p.get("fileName")
            }
            sess_uploaded_bytes = sum(part_sizes.get(n, 0) for n in uploaded_names)

        effective_uploaded_bytes = max(int(job.uploaded_bytes or 0), sess_uploaded_bytes)

        local_raw = 0
        r_dir = raw_dir or (Path(sess.local_dir) / "raw")
        if r_dir.is_dir():
            for f in r_dir.glob("*.mkv"):
                try:
                    if f.is_file() and not f.name.startswith(".tmp_"):
                        local_raw += f.stat().st_size
                except OSError:
                    pass
        parts_dir = Path(sess.local_dir) / "parts"
        local_pending_parts = 0
        if parts_dir.is_dir():
            for f in parts_dir.iterdir():
                try:
                    if f.is_file() and not f.name.startswith(".tmp_") and f.name not in uploaded_names:
                        local_pending_parts += f.stat().st_size
                except OSError:
                    pass
        return effective_uploaded_bytes + local_raw + local_pending_parts

    async def _run_record_job(self, job: RecordJobState) -> None:
        sess = self.session_manager.get(job.session_id)
        if not sess:
            job.status = "failed"
            job.error = "Session missing"
            await self._emit("error", job)
            return

        coalescer = self._get_coalescer(sess.session_id, job.options, job=job)
        raw_dir = Path(sess.local_dir) / "raw"
        raw_dir.mkdir(parents=True, exist_ok=True)

        split_mode = str(job.options.get("splitMode") or "time")
        split_time_sec = max(60, int(job.options.get("splitTime") or DEFAULT_SPLIT_MINUTES) * 60)
        split_size_bytes = max(50 * 1024 * 1024, int(job.options.get("splitSize") or 1024) * 1024 * 1024)

        reconnect_attempts = 0
        consecutive_short_eofs = 0
        max_reconnects = int(job.options.get("maxReconnects") or 10)
        processed_raw: set[str] = set()
        upload_queue: asyncio.Queue[list[PendingFragment] | None] = asyncio.Queue()
        self._upload_queues[job.job_id] = upload_queue
        unallocated_groups = 0
        handed_off_in_bg = False

        def _enqueue_upload_group(grp: list[PendingFragment]) -> None:
            nonlocal unallocated_groups
            unallocated_groups += 1
            upload_queue.put_nowait(grp)

        async def _upload_worker() -> None:
            nonlocal unallocated_groups
            try:
                while True:
                    grp = await upload_queue.get()
                    try:
                        if grp is None:
                            return
                        unallocated_groups = max(0, unallocated_groups - 1)
                        await self._build_and_upload_group(sess, grp, job)
                    except Exception as u_exc:
                        job.log(f"[Drive Upload] Lỗi upload background: {u_exc}")
                        await self._emit("progress", job)
                    finally:
                        upload_queue.task_done()
            finally:
                self._upload_queues.pop(job.job_id, None)
                self._upload_workers.pop(job.job_id, None)
                if self.draining:
                    asyncio.create_task(self._check_and_emit_server_drained())

        upload_task = asyncio.create_task(_upload_worker())
        self._upload_workers[job.job_id] = upload_task
        stream_went_offline = False
        socks_bridge: LocalHttpToSocksBridge | None = None
        socks_bridge_src: str = ""

        async def _close_socks_bridge() -> None:
            nonlocal socks_bridge, socks_bridge_src
            if socks_bridge is not None:
                try:
                    await socks_bridge.close()
                except Exception:
                    pass
                socks_bridge = None
                socks_bridge_src = ""

        try:
            while not job.stop_requested:
                if not job.quality_url:
                    fresh = await self._resolve_fresh_stream(job)
                    if fresh and fresh.get("qualityUrl"):
                        job.quality_url = str(fresh["qualityUrl"])
                        if fresh.get("qualityLabel"):
                            job.quality_label = str(fresh["qualityLabel"])
                            sess.quality_label = job.quality_label
                        if fresh.get("headers"):
                            job.headers = dict(fresh["headers"])
                        if "proxyUrl" in fresh:
                            job.options["proxyUrl"] = str(fresh.get("proxyUrl") or "")
                        if fresh.get("unblockedProxyUrl"):
                            job.options["unblockedProxyUrl"] = str(fresh["unblockedProxyUrl"])
                        if fresh.get("unblockedRegion"):
                            job.options["unblockedRegion"] = str(fresh["unblockedRegion"])
                        if fresh.get("unblockedProxyId"):
                            job.options["unblockedProxyId"] = str(fresh["unblockedProxyId"])
                        if fresh.get("unblockedProxyUrl") and fresh.get("unblockedRegion") and self.notify_cb:
                            try:
                                await self.notify_cb("streamer_unblocked_region", {
                                    "platform": job.platform,
                                    "username": job.username,
                                    "unblockedProxyId": str(fresh.get("unblockedProxyId") or ""),
                                    "unblockedProxyUrl": str(fresh["unblockedProxyUrl"]),
                                    "unblockedRegion": str(fresh["unblockedRegion"]),
                                    "verifiedAt": int(time.time() * 1000),
                                })
                            except Exception:
                                pass

                if not job.quality_url:
                    raise RuntimeError("Không lấy được stream URL hợp lệ cho streamer.")
                if job.platform == "stripchat":
                    job.quality_url = normalize_stripchat_hls_url(job.quality_url)

                raw_proxy = str(job.options.get("proxyUrl") or "").strip()
                ffmpeg_http_proxy = ""
                if raw_proxy:
                    if raw_proxy.lower().startswith("socks5"):
                        if socks_bridge is None or socks_bridge_src != raw_proxy:
                            await _close_socks_bridge()
                            socks_bridge = LocalHttpToSocksBridge(raw_proxy)
                            socks_bridge_src = raw_proxy
                            ffmpeg_http_proxy = await socks_bridge.start()
                        else:
                            ffmpeg_http_proxy = socks_bridge.local_url
                    elif raw_proxy.lower().startswith(("http://", "https://")):
                        ffmpeg_http_proxy = raw_proxy

                ts_str = datetime.now(VN_TZ).strftime("%Y%m%d%H%M%S")
                q_clean = sanitize_quality_for_filename(job.quality_label, job.quality_url)
                q_suffix = f"_{q_clean}" if q_clean else ""
                raw_prefix = f"{sess.username}{q_suffix}_{ts_str}_part"
                raw_pattern = (raw_dir / f"{raw_prefix}%03d.mkv").as_posix()
                seg_opt = ["-segment_size", str(split_size_bytes)] if split_mode == "size" else ["-segment_time", str(split_time_sec)]
                ua = job.headers.get("User-Agent") or "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/143.0.0.0 Safari/537.36"
                hdr_lines = "".join(f"{k}: {v}\r\n" for k, v in job.headers.items() if k.lower() != "user-agent")

                hls_extra_args = _get_ffmpeg_hls_extra_args()
                live_start_idx = "-9999"
                pl_intro = await self._preflight_hls_playlist_intro(
                    job.quality_url,
                    job.headers,
                    proxy_url=raw_proxy,
                )
                if pl_intro is not None and pl_intro.has_intro:
                    if pl_intro.only_intro_present:
                        job.log(
                            f"[Intro Guard] Playlist hiện chỉ chứa đoạn intro ngắn ({pl_intro.intro_duration:.1f}s, "
                            f"{pl_intro.reason}) -> tạm bỏ qua và lấy lại luồng chính..."
                        )
                        await self._emit("progress", job)
                        job.quality_url = ""
                        await asyncio.sleep(2.0)
                        continue
                    if pl_intro.recommended_live_start_index is not None:
                        live_start_idx = str(pl_intro.recommended_live_start_index)
                        job.log(
                            f"[Intro Guard ✓] Phát hiện {pl_intro.intro_segment_count} segment intro đầu playlist "
                            f"({pl_intro.intro_duration:.1f}s, {pl_intro.reason}) -> bỏ qua ngay từ manifest (live_start_index={live_start_idx})!"
                        )
                        await self._emit("progress", job)

                cmd = [
                    "ffmpeg",
                    "-y",
                    "-loglevel",
                    "warning",
                    "-nostdin",
                    "-user_agent",
                    ua,
                    *(["-headers", hdr_lines] if hdr_lines else []),
                    *(["-http_proxy", ffmpeg_http_proxy] if ffmpeg_http_proxy else []),
                    "-reconnect", "1",
                    "-reconnect_on_network_error", "1",
                    "-reconnect_on_http_error", "5xx",
                    "-reconnect_streamed", "1",
                    "-reconnect_delay_max", "5",
                    "-http_persistent", "1",
                    "-rw_timeout", "25000000",
                    *hls_extra_args,
                    "-live_start_index", live_start_idx,
                    "-fflags", "+genpts+discardcorrupt",
                    "-i", job.quality_url,
                    "-codec", "copy",
                    "-flush_packets", "1",
                    "-f", "segment",
                    *seg_opt,
                    "-segment_start_number", "1",
                    "-reset_timestamps", "1",
                    raw_pattern,
                ]

                job.status = "recording"
                job.step = "recording"
                job.current_file = f"{raw_prefix}001.mkv"
                job.log(f"Đang ghi {job.username} ({job.quality_label}) trên {ENV_NAME}...")
                await self._emit("progress", job)

                proc = subprocess.Popen(
                    cmd,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.PIPE,
                    text=True,
                )
                self._active_procs[job.job_id] = proc
                stderr_recent: list[str] = []
                loop = asyncio.get_running_loop()
                stderr_done = asyncio.Event()

                def _drain_stderr() -> None:
                    try:
                        if not proc.stderr:
                            return
                        for raw_line in proc.stderr:
                            line = raw_line.strip()
                            if not line or _is_benign_ffmpeg_stderr_noise(line):
                                continue
                            stderr_recent.append(line)
                            if len(stderr_recent) > 30:
                                del stderr_recent[:-30]
                    except Exception:
                        pass
                    finally:
                        try:
                            loop.call_soon_threadsafe(stderr_done.set)
                        except RuntimeError:
                            pass

                threading.Thread(target=_drain_stderr, name=f"ffmpeg-stderr-{job.job_id}", daemon=True).start()

                proc_started_at = time.monotonic()
                run_start_bytes = self._calc_total_bytes(sess, job, raw_dir=raw_dir)
                job.bytes_done = max(job.bytes_done, run_start_bytes)
                last_emit = 0.0
                last_log_count = len(job.logs)
                prev_bytes = job.bytes_done
                prev_ts = proc_started_at
                while proc.poll() is None:
                    if job.stop_requested or job.force_upload_requested:
                        proc.terminate()
                        break

                    self.session_manager.touch_activity(sess.session_id)
                    raw_files = sorted(raw_dir.glob("*.mkv"), key=lambda p: p.stat().st_mtime)
                    # All files except the newest active one are finalized by ffmpeg segmenter
                    if len(raw_files) > 1:
                        for closed_file in raw_files[:-1]:
                            if str(closed_file) in processed_raw:
                                continue
                            processed_raw.add(str(closed_file))
                            async with self._probe_sem:
                                info = await asyncio.to_thread(probe_media_info, closed_file)
                            if info.get("valid") is False:
                                closed_file.unlink(missing_ok=True)
                                if int(info.get("size") or 0) > 0:
                                    job.log(f"[Smart Filter] Bỏ qua mảnh lỗi/không đọc được ({closed_file.name}, {info.get('error', 'invalid')}).")
                                continue
                            is_intro_hit, intro_reason = await asyncio.to_thread(
                                self._is_recorded_fragment_blacklisted_intro,
                                closed_file,
                                info,
                                sess.session_id,
                                coalescer,
                            )
                            if is_intro_hit:
                                closed_file.unlink(missing_ok=True)
                                job.log(
                                    f"[Intro Guard ✓] Đã nhận diện & loại bỏ ngay đoạn intro ({closed_file.name}, "
                                    f"{float(info.get('duration') or 0.0):.1f}s, {intro_reason}) — không đưa vào danh sách upload/merge!"
                                )
                                continue
                            frag = PendingFragment(
                                path=closed_file,
                                duration=info["duration"],
                                size=info["size"],
                                signature=info["signature"],
                            )
                            groups = coalescer.push_fragment(frag)
                            for grp in groups:
                                _enqueue_upload_group(grp)

                        if job.drain_after_current_part:
                            # Exact part boundary reached! Flush coalescer so this completed part uploads immediately,
                            # discard any <2s newly opened segment stub, and hand off streamer right after upload.
                            flushed = coalescer.flush_all()
                            if flushed:
                                _enqueue_upload_group(flushed)
                            newest_stub = raw_files[-1]
                            job.handed_off = True
                            job.stop_requested = True
                            proc.terminate()
                            try:
                                if newest_stub.is_file() and newest_stub.stat().st_size < 1536 * 1024:
                                    processed_raw.add(str(newest_stub))
                                    newest_stub.unlink(missing_ok=True)
                            except OSError:
                                pass
                            drain_tag = "Force Xoay vòng" if "manual" in self.draining_reason else "Xoay vòng 8h"
                            job.log(f"[{drain_tag}] Đã tải xong trọn vẹn part hiện tại. Đang hoàn tất upload lên Drive trước khi chuyển sang server mới...")
                            await self._emit("progress", job)
                            break

                    if (
                        job.drain_after_current_part
                        and job.drain_requested_at > 0
                        and (time.monotonic() - job.drain_requested_at) >= job.drain_max_wait_sec
                    ):
                        job.handed_off = True
                        job.stop_requested = True
                        drain_tag = "Force Xoay vòng" if "manual" in self.draining_reason else "Xoay vòng 8h"
                        job.log(f"[{drain_tag}] Đạt ngưỡng an toàn -> đóng & upload part hiện tại để chuyển sang server mới.")
                        proc.terminate()
                        break

                    now_m = time.monotonic()
                    logs_changed = len(job.logs) != last_log_count
                    emit_interval = 3.0 if self.has_active_viewers else 50.0
                    if (logs_changed and self.has_active_viewers) or (now_m - last_emit >= emit_interval):
                        last_emit = now_m
                        last_log_count = len(job.logs)
                        active_raw = raw_files[-1] if raw_files else None
                        if active_raw and active_raw.is_file():
                            job.current_file = active_raw.name
                        total_bytes = max(job.bytes_done, self._calc_total_bytes(sess, job, raw_dir=raw_dir))
                        dt = now_m - prev_ts
                        if dt >= 0.5 and total_bytes >= prev_bytes:
                            job.speed = round((total_bytes - prev_bytes) / dt, 1)
                        prev_bytes = total_bytes
                        prev_ts = now_m
                        job.bytes_done = total_bytes
                        await self._emit("progress", job)
                    await asyncio.sleep(1.0)

                rc = proc.poll()
                if rc is None:
                    try:
                        rc = await asyncio.wait_for(asyncio.to_thread(proc.wait), timeout=5.0)
                    except asyncio.TimeoutError:
                        try:
                            if hasattr(proc, "kill"):
                                proc.kill()
                            else:
                                proc.terminate()
                        except Exception:
                            pass
                        try:
                            rc = await asyncio.wait_for(asyncio.to_thread(proc.wait), timeout=3.0)
                        except Exception:
                            rc = -9
                self._active_procs.pop(job.job_id, None)
                try:
                    await asyncio.wait_for(stderr_done.wait(), timeout=2.0)
                except Exception:
                    pass
                stderr_tail = " | ".join(stderr_recent[-5:])[-400:]

                run_duration = time.monotonic() - proc_started_at
                unsolicited_exit = not (
                    job.stop_requested or job.force_upload_requested or job.drain_after_current_part
                )
                if unsolicited_exit and rc == 0 and run_duration < 5.0:
                    consecutive_short_eofs += 1
                elif run_duration >= 10.0:
                    consecutive_short_eofs = 0
                discard_repeated_vod_stub = unsolicited_exit and consecutive_short_eofs >= 2

                # Snapshot cumulative bytes BEFORE pushing remaining raw files into background merge/upload worker
                if discard_repeated_vod_stub:
                    if (
                        consecutive_short_eofs == 2
                        and coalescer.pending
                        and coalescer.pending[-1].duration <= 15.0
                        and coalescer.pending[-1].size < 2 * 1024 * 1024
                    ):
                        prev_stub = coalescer.pending.pop()
                        prev_stub.path.unlink(missing_ok=True)
                    for stub_f in sorted(raw_dir.glob("*.mkv"), key=lambda p: p.stat().st_mtime):
                        if str(stub_f) in processed_raw:
                            continue
                        try:
                            if stub_f.stat().st_size < 2 * 1024 * 1024:
                                processed_raw.add(str(stub_f))
                                stub_f.unlink(missing_ok=True)
                        except OSError:
                            pass
                post_run_bytes = self._calc_total_bytes(sess, job, raw_dir=raw_dir)
                job.bytes_done = max(job.bytes_done, post_run_bytes)
                run_produced_bytes = max(0, post_run_bytes - run_start_bytes)

                # Process any remaining closed raw files from this run
                for remaining in sorted(raw_dir.glob("*.mkv"), key=lambda p: p.stat().st_mtime):
                    if str(remaining) in processed_raw:
                        continue
                    processed_raw.add(str(remaining))
                    if remaining.stat().st_size == 0:
                        remaining.unlink(missing_ok=True)
                        continue
                    async with self._probe_sem:
                        info = await asyncio.to_thread(probe_media_info, remaining)
                    if info.get("valid") is False:
                        remaining.unlink(missing_ok=True)
                        if int(info.get("size") or 0) > 0:
                            job.log(f"[Smart Filter] Bỏ qua mảnh lỗi/không đọc được ({remaining.name}, {info.get('error', 'invalid')}).")
                        continue
                    is_intro_rem, intro_rem_reason = await asyncio.to_thread(
                        self._is_recorded_fragment_blacklisted_intro,
                        remaining,
                        info,
                        sess.session_id,
                        coalescer,
                    )
                    if is_intro_rem:
                        remaining.unlink(missing_ok=True)
                        job.log(
                            f"[Intro Guard ✓] Đã nhận diện & loại bỏ ngay đoạn intro ({remaining.name}, "
                            f"{float(info.get('duration') or 0.0):.1f}s, {intro_rem_reason}) — không đưa vào danh sách upload/merge!"
                        )
                        continue
                    frag = PendingFragment(
                        path=remaining,
                        duration=info["duration"],
                        size=info["size"],
                        signature=info["signature"],
                    )
                    groups = coalescer.push_fragment(frag)
                    for grp in groups:
                        _enqueue_upload_group(grp)

                if job.force_upload_requested:
                    job.force_upload_requested = False
                    flushed = coalescer.flush_all()
                    if flushed:
                        _enqueue_upload_group(flushed)
                    job.log(
                        f"[Force Upload ✓] Đã đóng part hiện tại và đưa vào hàng đợi upload Google Drive "
                        f"({upload_queue.qsize()} part chờ). Ghi tiếp luồng không gián đoạn..."
                    )
                    await self._emit("progress", job)
                    if job.stop_requested:
                        break
                    await asyncio.sleep(0.15)
                    continue

                if job.stop_requested:
                    break

                # Unexpected exit -> reset consecutive retry budget only when stream actually ran >= 25s
                # (or >= 8s with real video data and NOT a premature 1-2s VOD/#EXT-X-ENDLIST code-0 stub!)
                is_premature_eof = rc == 0 and run_duration < 8.0
                healthy_burst = (not is_premature_eof) and (
                    run_duration >= 25.0 or (run_duration >= 8.0 and run_produced_bytes >= 256 * 1024)
                )
                if healthy_burst:
                    consecutive_short_eofs = 0
                elif is_premature_eof:
                    # Force fresh URL resolution instead of reusing a stale/unkeyed VOD advert URL
                    job.quality_url = ""
                # If direct CDN HLS segments were Geo-blocked (0 bytes produced) while we have an unblockedProxyUrl, switch FFmpeg to that streamer's proxy immediately!
                fallback_unblocked_proxy = str(job.options.get("unblockedProxyUrl") or "").strip()
                if not healthy_burst and run_produced_bytes == 0 and not raw_proxy and fallback_unblocked_proxy:
                    job.options["proxyUrl"] = fallback_unblocked_proxy
                    reg_raw = str(job.options.get("unblockedRegion") or "")
                    reg_lbl = format_region_name(reg_raw) or "Proxy"
                    job.log(f"[Geo-Bypass] CDN chặn tải segment trực tiếp -> tự chuyển luồng FFmpeg của {job.username} qua IP vùng {reg_lbl}...")
                    await self._emit("progress", job)
                    await asyncio.sleep(0.3)
                    continue

                if healthy_burst:
                    reconnect_attempts = 0
                reconnect_attempts += 1
                if reconnect_attempts > max_reconnects:
                    job.log(f"Luồng {job.username} kết thúc hoặc offline ({stderr_tail or f'code {rc}'}). Chuyển phiên sang grace_period ({SESSION_GAP_MINUTES}p).")
                    break

                err_hint = f", {stderr_tail}" if stderr_tail else ""
                job.speed = 0.0
                job.log(f"FFmpeg ngắt kết nối (code {rc}, {int(run_duration)}s{err_hint}). Lấy URL mới & reconnect ({reconnect_attempts}/{max_reconnects})...")
                await self._emit("progress", job)
                wait_total = 1.5 if healthy_burst else float(min(4 * reconnect_attempts, 15))
                slept = 0.0
                while slept < wait_total and not job.stop_requested:
                    step_s = min(0.5, wait_total - slept)
                    await asyncio.sleep(step_s)
                    slept += step_s
                if job.stop_requested:
                    break
                fresh = await self._resolve_fresh_stream(job)
                if job.stop_requested:
                    break
                if fresh and fresh.get("online") is False:
                    stream_went_offline = True
                    job.log(f"{job.username} đã offline. Giữ phiên ở chế độ chờ nối lại trong {SESSION_GAP_MINUTES} phút.")
                    break
                if job.drain_after_current_part:
                    # FFmpeg exited during drain while streamer is still online -> upload completed fragments & hand off now!
                    job.handed_off = True
                    break
                if fresh and fresh.get("qualityUrl"):
                    fresh_url = str(fresh["qualityUrl"])
                    job.quality_url = normalize_stripchat_hls_url(fresh_url) if job.platform == "stripchat" else fresh_url
                    if fresh.get("qualityLabel"):
                        job.quality_label = str(fresh["qualityLabel"])
                        sess.quality_label = job.quality_label
                    if fresh.get("headers"):
                        job.headers = dict(fresh["headers"])
                    if "proxyUrl" in fresh:
                        job.options["proxyUrl"] = str(fresh.get("proxyUrl") or "")
                    if fresh.get("unblockedProxyUrl"):
                        job.options["unblockedProxyUrl"] = str(fresh["unblockedProxyUrl"])
                    if fresh.get("unblockedRegion"):
                        job.options["unblockedRegion"] = str(fresh["unblockedRegion"])

            if job.handed_off or (self.draining and not job.finalize_on_stop):
                leftover = coalescer.flush_all()
                if leftover:
                    _enqueue_upload_group(leftover)
                upload_queue.put_nowait(None)
                # Hand off streamer immediately so the new server records the next part without waiting
                # for pending uploads on the old server; upload_task continues in background until drained.
                handed_off_in_bg = True
                pending_up_count = max(0, int(unallocated_groups))
                handoff_sess_dict = sess.to_dict()
                handoff_sess_dict["next_part_index"] = int(sess.next_part_index or 1) + pending_up_count
                handoff_sess_dict["status"] = "handed_off"
                sess.status = "handed_off"
                self.session_manager.save_session(sess)
                job.status = "completed"
                job.step = "handed_off"
                next_idx = handoff_sess_dict["next_part_index"]
                if pending_up_count > 0:
                    job.log(
                        f"[Handoff ✓] Đã đóng part hiện tại ({pending_up_count} part đang upload nền). "
                        f"Bàn giao ngay {job.username} sang server mới ghi tiếp part #{next_idx}!"
                    )
                else:
                    job.log(
                        f"[Handoff ✓] Đã đóng part hiện tại. "
                        f"Bàn giao ngay {job.username} sang server mới ghi tiếp part #{next_idx}!"
                    )
                await self._emit("done", job)
                if self.notify_cb:
                    try:
                        await self.notify_cb("streamer_handoff", {
                            "jobId": job.job_id,
                            "username": job.username,
                            "platform": job.platform,
                            "qualityLabel": job.quality_label,
                            "qualityUrl": job.quality_url,
                            "headers": job.headers,
                            "options": job.options,
                            "replacementRoomId": job.replacement_room_id or self.replacement_room_id,
                            "streamOnline": not stream_went_offline,
                            "session": handoff_sess_dict,
                        })
                    except Exception:
                        pass
            else:
                # Wait for all queued background segment uploads to finish before finalizing or entering grace_period
                upload_queue.put_nowait(None)
                await upload_task
                if job.finalize_on_stop:
                    await self.finalize_session(sess.session_id, job)
                else:
                    # Flush buffered short fragments into a safe part on Drive so nothing is lost,
                    # while keeping session in grace_period for 20 minutes in case streamer comes right back.
                    leftover = coalescer.flush_all()
                    if leftover:
                        await self._build_and_upload_group(sess, leftover, job)
                    sess.status = "grace_period"
                    self.session_manager.save_session(sess)
                    await self._sync_manifest_to_drive(sess, job)
                    job.status = "completed"
                    job.step = "grace_period"
                    job.log(f"Tạm xong lượt ghi. Folder {sess.folder_name} giữ mở {SESSION_GAP_MINUTES}p để tự gộp nếu stream quay lại.")
                    await self._emit("done", job)

        except Exception as exc:
            if not upload_task.done():
                upload_queue.put_nowait(None)
                try:
                    await upload_task
                except Exception:
                    pass
            job.status = "failed"
            job.step = "error"
            job.error = str(exc)
            job.log(f"Lỗi ghi hình: {exc}")
            await self._emit("error", job)
        finally:
            await _close_socks_bridge()
            if not handed_off_in_bg:
                self._upload_queues.pop(job.job_id, None)
                self._upload_workers.pop(job.job_id, None)
                if self.draining:
                    asyncio.create_task(self._check_and_emit_server_drained())

    async def scan_drive_sessions(self) -> list[dict[str, Any]]:
        return await self.drive_uploader.scan_sessions(self.drive_pool)

    def start_drive_merge(self, payload: dict[str, Any]) -> RecordJobState:
        if payload.get("drivePool"):
            self.sync_drive_pool(payload["drivePool"])

        mode = str(payload.get("mode") or "").strip().lower()
        is_convert = mode == "convert_video" or bool(payload.get("sourceFile"))
        source_file = dict(payload.get("sourceFile") or {}) if is_convert else {}
        session_id = str(payload.get("sessionId") or "").strip()
        username = str(payload.get("username") or source_file.get("username") or "").strip() or "session"
        platform = str(payload.get("platform") or "stripchat").strip().lower()
        quality_label = str(payload.get("qualityLabel") or "Auto").strip()
        job_id = str(payload.get("jobId") or f"{'conv' if is_convert else 'merge'}_{uuid.uuid4().hex[:10]}")

        job = RecordJobState(
            job_id=job_id,
            session_id=session_id or job_id,
            username=username,
            platform=platform,
            quality_label=quality_label,
            quality_url="",
            options=dict(payload.get("options") or {}),
            status="merging",
            step="phase2_queued",
        )
        if is_convert:
            src_disp = str(source_file.get("fileName") or source_file.get("name") or username)
            is_repair_init = bool(job.options.get("repairMp4")) or src_disp.lower().endswith(".mp4")
            tag_init = "[Fix MP4]" if is_repair_init else "[Convert MP4]"
            action_init = "kiểm tra & sửa lỗi Intro/B-frame PTS" if is_repair_init else "chuyển sang MP4"
            job.log(f"{tag_init} Khởi tạo {action_init} cho {src_disp}")
            self.jobs[job_id] = job
            self._tasks[job_id] = asyncio.create_task(self._run_drive_convert_job(job, payload))
        else:
            job.log(f"[Phase 2] Khởi tạo tác vụ gộp MP4 cho buổi stream {session_id or username}")
            self.jobs[job_id] = job
            self._tasks[job_id] = asyncio.create_task(self._run_drive_merge_job(job, payload))
        return job

    async def _run_drive_convert_job(self, job: RecordJobState, payload: dict[str, Any]) -> None:
        if self._drive_merge_sem.locked():
            job.log("[Convert MP4] Đang xếp hàng chờ tác vụ ghép/convert trước hoàn tất...")
            await self._emit("progress", job)
        async with self._drive_merge_sem:
            await self._execute_drive_convert_job(job, payload)

    async def _execute_drive_convert_job(self, job: RecordJobState, payload: dict[str, Any]) -> None:
        conv_dir = BASE_DIR / "phase2_convert" / job.job_id
        conv_dir.mkdir(parents=True, exist_ok=True)
        try:
            src = dict(payload.get("sourceFile") or {})
            file_id = str(src.get("fileId") or "").strip()
            src_name = str(src.get("fileName") or src.get("name") or "").strip()
            src_size = int(src.get("size") or 0)
            folder_id = str(src.get("folderId") or src.get("driveFolderId") or "").strip()
            preferred_acc = str(src.get("driveAccountId") or payload.get("preferredAccountId") or "").strip()
            if not file_id and not src_name:
                raise RuntimeError("Thiếu thông tin file Drive để convert MP4.")

            free_bytes = get_disk_free(conv_dir)
            needed_bytes = int(src_size * 2.15) + 256 * 1024 * 1024
            if src_size > 0 and free_bytes < needed_bytes:
                raise RuntimeError(
                    f"Đĩa Colab trống {free_bytes / (1024**3):.2f} GB, cần khoảng {needed_bytes / (1024**3):.2f} GB để convert MP4."
                )

            safe_src_base = safe_name(src_name) or "input.mkv"
            is_repair_mp4 = bool(job.options.get("repairMp4")) or safe_src_base.lower().endswith(".mp4")
            action_tag = "[Fix MP4]" if is_repair_mp4 else "[Convert MP4]"
            # Prefix downloaded source with `src_` so `.mp4` repair inputs NEVER collide with `mp4_path` output!
            local_src = conv_dir / f"src_{safe_src_base}"
            part_obj = {
                "fileId": file_id,
                "fileName": src_name or safe_src_base,
                "driveAccountId": preferred_acc,
                "driveAccountEmail": str(src.get("driveAccountEmail") or ""),
                "driveFolderId": folder_id,
            }
            job.step = "downloading_parts"
            job.bytes_done = 0
            job.current_file = part_obj["fileName"]
            job.extra_view.update({
                "progressPct": 5.0,
                "totalBytes": src_size,
                "stageLabel": f"Đang tải {part_obj['fileName']} từ Drive...",
                "partCurrent": 0,
                "partTotal": 1,
            })
            job.log(f"{action_tag} Đang tải {part_obj['fileName']} từ Drive...")
            await self._emit("progress", job)

            dl_start_t = time.monotonic()
            last_emit_t = dl_start_t

            async def on_dl_prog(done_b: int, tot_b: int) -> None:
                nonlocal last_emit_t
                now_t = time.monotonic()
                job.bytes_done = done_b
                denom = max(int(tot_b or src_size or 0), 1)
                ratio = min(1.0, done_b / denom)
                pct = 5.0 + 49.0 * ratio
                elapsed = max(0.2, now_t - dl_start_t)
                dl_spd = done_b / elapsed if done_b > 0 else 0.0
                job.speed = round(dl_spd, 1)
                spd_txt = f"{dl_spd / (1024**2):.1f} MB/s" if dl_spd >= 1024 * 1024 else f"{max(1, int(dl_spd / 1024))} KB/s"
                eta_txt = f" • còn ~{format_eta_vi((denom - done_b) / dl_spd)}" if (dl_spd > 32768 and done_b < denom) else ""
                job.extra_view.update({
                    "progressPct": round(pct, 1),
                    "totalBytes": int(tot_b or src_size or done_b),
                    "stageLabel": f"Đang tải {part_obj['fileName']} ({spd_txt}{eta_txt})",
                    "partCurrent": 1 if done_b >= denom else 0,
                    "partTotal": 1,
                })
                if now_t - last_emit_t >= 2.0 or done_b >= denom:
                    last_emit_t = now_t
                    await self._emit("progress", job)

            used_acc = await self._download_part_from_any_account(
                part_obj,
                local_src,
                preferred_acc_id=preferred_acc,
                progress_cb=on_dl_prog,
            )
            dl_bytes = local_src.stat().st_size if local_src.is_file() else src_size
            job.bytes_done = dl_bytes

            stem = Path(src_name or safe_src_base).stem or f"{safe_name(job.username)}_video"
            mp4_name = f"{stem}.mp4"
            mp4_path = conv_dir / mp4_name

            # Fast Clean-MP4 Gate: If repairing an existing `.mp4` that ALREADY has clean headers, no intro,
            # and strictly monotonic B-pyramid PTS (`ctts`), skip FFmpeg AND skip Drive re-upload (0 quota used)!
            if is_repair_mp4 and local_src.is_file():
                job.extra_view.update({
                    "progressPct": 54.5,
                    "totalBytes": dl_bytes,
                    "stageLabel": f"Đang kiểm tra Header & bảng B-frame PTS/ctts của {part_obj['fileName']}...",
                })
                await self._emit("progress", job)
                already_clean, clean_rep = await asyncio.to_thread(
                    is_mp4_already_clean,
                    local_src,
                    self.intro_store,
                )
                if already_clean:
                    local_src.unlink(missing_ok=True)
                    res_dim = (
                        f"{clean_rep.header_width}x{clean_rep.header_height}"
                        if clean_rep.header_width > 0 and clean_rep.header_height > 0
                        else "OK"
                    )
                    existing_meta = {
                        "fileId": file_id,
                        "fileName": part_obj["fileName"],
                        "size": dl_bytes,
                        "driveFolderId": folder_id,
                        "driveAccountId": getattr(used_acc, "id", "") or preferred_acc,
                        "driveAccountEmail": getattr(used_acc, "email", "") or str(src.get("driveAccountEmail") or ""),
                    }
                    job.bytes_done = dl_bytes
                    job.current_file = part_obj["fileName"]
                    job.extra_view = {
                        "alreadyClean": True,
                        "driveAccountEmail": existing_meta["driveAccountEmail"],
                        "driveFolderUrl": (
                            f"https://drive.google.com/drive/folders/{folder_id}" if folder_id else ""
                        ),
                        "mergedFullFile": existing_meta,
                        "progressPct": 100.0,
                        "totalBytes": dl_bytes,
                        "stageLabel": f"✓ Đã chuẩn ({res_dim}, PTS B-frame tốt) — không cần upload lại",
                        "partCurrent": 1,
                        "partTotal": 1,
                    }
                    job.status = "completed"
                    job.step = "completed"
                    job.log(
                        f"[Fix MP4 ✓] {part_obj['fileName']} đã đạt chuẩn ({res_dim}, B-frame PTS tăng đều) — "
                        f"giữ nguyên trên Drive, tiết kiệm 100% quota upload!"
                    )
                    await self._emit("done", job)
                    return
                job.log(
                    f"[Fix MP4] Phát hiện lỗi trên {part_obj['fileName']} ({clean_rep.error or 'Header/PTS lệch'}) — "
                    f"bắt đầu cắt Intro & phục hồi bảng ctts lossless..."
                )

            job.status = "merging"
            job.step = "remux_mp4"
            job.current_file = mp4_name
            job.bytes_done = 0
            if self._phase2_ffmpeg_sem.locked():
                job.extra_view.update({
                    "progressPct": 54.5,
                    "totalBytes": dl_bytes,
                    "stageLabel": "Đã tải xong — xếp hàng chờ tới lượt FFmpeg convert MP4 (1 file/lượt)...",
                })
                job.log("[Convert MP4] Đã tải xong file, đang xếp hàng chờ FFmpeg xử lý file trước hoàn tất...")
                await self._emit("progress", job)

            loop = asyncio.get_running_loop()
            last_ff_emit = 0.0

            def on_conv_ffmpeg_prog(info: dict[str, Any]) -> None:
                nonlocal last_ff_emit
                now_f = time.monotonic()
                frac = float(info.get("fraction") or 0.0)
                pct = round(55.5 + 18.5 * frac, 1)
                out_b = int(info.get("outBytes") or 0)
                tot_b = int(info.get("totalBytes") or dl_bytes)
                lbl = str(info.get("stageLabel") or f"Đang convert sang {mp4_name} (FFmpeg)")
                spd = float(info.get("speedBps") or 0.0)

                def _apply() -> None:
                    nonlocal last_ff_emit
                    job.bytes_done = out_b
                    job.speed = round(spd, 1)
                    job.extra_view.update({
                        "progressPct": pct,
                        "totalBytes": tot_b,
                        "stageLabel": lbl,
                    })
                    if now_f - last_ff_emit >= 2.0 or frac >= 0.96:
                        last_ff_emit = now_f
                        asyncio.create_task(self._emit("progress", job))

                loop.call_soon_threadsafe(_apply)

            async with self._phase2_ffmpeg_sem:
                ff_stage_lbl = (
                    f"Đang cắt Intro & sửa bảng B-frame PTS/ctts cho {mp4_name}..."
                    if is_repair_mp4
                    else f"Đang convert sang {mp4_name} (FFmpeg)..."
                )
                job.extra_view.update({
                    "progressPct": 55.5,
                    "totalBytes": dl_bytes,
                    "stageLabel": ff_stage_lbl,
                })
                job.log(f"{action_tag} Đang xử lý {part_obj['fileName']} -> {mp4_name}...")
                await self._emit("progress", job)

                try:
                    with merge_progress_callback(on_conv_ffmpeg_prog), intro_guard_context(
                        self.intro_store, video_id=job.session_id or job.job_id
                    ):
                        await async_concat_to_mp4([local_src], mp4_path)
                except Exception:
                    await asyncio.to_thread(
                        _run_ffmpeg_checked,
                        [
                            "ffmpeg",
                            "-y",
                            "-loglevel",
                            "error",
                            "-threads",
                            "0",
                            "-err_detect",
                            "ignore_err",
                            "-fflags",
                            "+genpts+discardcorrupt",
                            "-i",
                            str(local_src),
                            "-c:v",
                            "libx264",
                            "-preset",
                            "superfast",
                            "-crf",
                            "20",
                            "-c:a",
                            "aac",
                            "-b:a",
                            "160k",
                            "-movflags",
                            "+faststart",
                            str(mp4_path),
                        ],
                        "Convert MP4",
                    )

            if not mp4_path.is_file() or mp4_path.stat().st_size == 0 or (src_size >= 102400 and mp4_path.stat().st_size < 4096):
                raise RuntimeError("File MP4 sau khi convert bị rỗng hoặc lỗi — giữ nguyên file gốc trên Drive, không xóa.")
            local_src.unlink(missing_ok=True)

            mp4_size = mp4_path.stat().st_size
            job.status = "uploading"
            job.step = "uploading_mp4"
            job.bytes_done = 0
            job.speed = 0.0
            job.extra_view.update({
                "progressPct": 75.0,
                "totalBytes": mp4_size,
                "stageLabel": f"Đang bắt đầu upload {mp4_name} lên Drive...",
            })
            job.log(f"[Convert MP4] Đang upload {mp4_name} ({mp4_size / (1024**2):.1f} MB) thay thế file cũ...")
            await self._emit("progress", job)

            up_start_t = time.monotonic()
            last_up_emit = up_start_t

            async def on_up_prog(done_b: int, tot_b: int) -> None:
                nonlocal last_up_emit
                now_t = time.monotonic()
                job.bytes_done = done_b
                job.uploaded_bytes = done_b
                denom = max(int(tot_b or mp4_size or 0), 1)
                pct = 75.0 + 21.0 * min(1.0, done_b / denom)
                elapsed = max(0.2, now_t - up_start_t)
                up_spd = done_b / elapsed if done_b > 0 else 0.0
                job.speed = round(up_spd, 1)
                spd_txt = f"{up_spd / (1024**2):.1f} MB/s" if up_spd >= 1024 * 1024 else f"{max(1, int(up_spd / 1024))} KB/s"
                eta_txt = f" • còn ~{format_eta_vi((denom - done_b) / up_spd)}" if (up_spd > 32768 and done_b < denom) else ""
                job.extra_view.update({
                    "progressPct": round(pct, 1),
                    "totalBytes": int(tot_b or mp4_size),
                    "stageLabel": f"Đang upload {mp4_name} lên Drive ({spd_txt}{eta_txt})",
                })
                if now_t - last_up_emit >= 2.0 or done_b >= denom:
                    last_up_emit = now_t
                    await self._emit("progress", job)

            safe_user = safe_name(job.username)
            rel_dir = f"{self.session_manager.root_folder}/{safe_user}"
            temp_sess = StreamSession(
                session_id=job.session_id,
                platform=job.platform,
                username=safe_user,
                folder_name=str(src.get("folderName") or safe_user),
                drive_relative_dir=rel_dir,
                local_dir=str(conv_dir),
                active_drive_account_id=used_acc.id or preferred_acc,
            )

            up_res = await self._upload_file_with_pool(
                temp_sess,
                mp4_path,
                mp4_name,
                job,
                replace_existing=True,
                preferred_folder_id=part_obj.get("driveFolderId") or folder_id,
                progress_cb=on_up_prog,
            )

            if not up_res.get("fileId") or int(up_res.get("size") or 0) <= 0:
                raise RuntimeError("Upload MP4 thất bại, giữ nguyên file gốc trên Drive.")

            old_fid = str(part_obj.get("fileId") or file_id).strip()
            if old_fid and old_fid != str(up_res.get("fileId")):
                job.step = "cleaning_source_parts"
                job.log(f"[Convert MP4] Đang xóa file gốc {part_obj['fileName']} trên Drive...")
                await self._emit("progress", job)
                deleted = False
                try:
                    deleted = await self.drive_uploader.delete_file(used_acc, old_fid)
                except Exception:
                    deleted = False
                if not deleted:
                    try:
                        await self.drive_uploader.trash_file(used_acc, old_fid)
                    except Exception:
                        pass

            job.bytes_done = mp4_size
            job.current_file = mp4_name
            job.extra_view = {
                "driveAccountEmail": up_res.get("driveAccountEmail") or "",
                "driveFolderUrl": (
                    f"https://drive.google.com/drive/folders/{up_res.get('driveFolderId')}"
                    if up_res.get("driveFolderId") else ""
                ),
                "mergedFullFile": up_res,
                "progressPct": 100.0,
                "totalBytes": mp4_size,
                "stageLabel": f"Hoàn tất {mp4_name}",
                "partCurrent": 1,
                "partTotal": 1,
            }
            job.status = "completed"
            job.step = "completed"
            done_verb = "sửa lỗi Intro/PTS và cập nhật" if is_repair_mp4 else "thay thế thành"
            job.log(f"{action_tag} ✓ Hoàn tất {done_verb} {mp4_name}!")
            await self._emit("done", job)
        except Exception as exc:
            job.status = "failed"
            job.step = "error"
            job.error = f"{exc} (giữ nguyên file gốc trên Drive, không xóa)" if "giữ nguyên" not in str(exc).lower() else str(exc)
            job.log(f"[Convert MP4] Lỗi (giữ nguyên file gốc trên Drive, không xóa): {exc}")
            await self._emit("error", job)
        finally:
            shutil.rmtree(conv_dir, ignore_errors=True)

    async def _run_drive_merge_job(self, job: RecordJobState, payload: dict[str, Any]) -> None:
        if self._drive_merge_sem.locked():
            job.log("[Phase 2] Đang xếp hàng chờ tác vụ ghép MP4 trước hoàn tất...")
            await self._emit("progress", job)
        async with self._drive_merge_sem:
            await self._execute_drive_merge_job(job, payload)

    async def _execute_drive_merge_job(self, job: RecordJobState, payload: dict[str, Any]) -> None:
        session_id = str(payload.get("sessionId") or "").strip()
        merge_dir = BASE_DIR / "phase2_merge" / job.job_id
        merge_dir.mkdir(parents=True, exist_ok=True)
        try:
            parts = list(payload.get("parts") or [])
            drive_rel = str(payload.get("driveRelativeDir") or "").strip()
            folder_name = str(payload.get("folderName") or "").strip()
            preferred_acc = str(payload.get("preferredAccountId") or "").strip()
            delete_source_parts = bool(payload.get("deleteSourceParts", True))

            if not parts and session_id:
                job.log("[Phase 2] Đang quét manifest trên Google Drive...")
                await self._emit("progress", job)
                scanned = await self.drive_uploader.scan_sessions(self.drive_pool)
                match = next((s for s in scanned if s.get("sessionId") == session_id), None)
                if match:
                    parts = list(match.get("parts") or [])
                    drive_rel = drive_rel or str(match.get("driveRelativeDir") or "")
                    folder_name = folder_name or str(match.get("folderName") or "")
                    preferred_acc = preferred_acc or str(match.get("driveAccountId") or "")
                    if match.get("username"):
                        job.username = str(match["username"])
                    if match.get("qualityLabel"):
                        job.quality_label = str(match["qualityLabel"])

            if not drive_rel:
                safe_user = safe_name(job.username)
                safe_folder = safe_name(folder_name or f"session_{job.job_id[-6:]}")
                drive_rel = f"{self.session_manager.root_folder}/{safe_user}/{safe_folder}"

            # Discover ALL parts & part folders across ALL Drive accounts in the Pool (even if split across multiple accounts)
            job.log("[Phase 2] Đang tự động dò tìm toàn bộ file part trên tất cả tài khoản Google Drive trong Pool...")
            await self._emit("progress", job)
            discovery = await self.drive_uploader.discover_session_parts_across_accounts(
                self.drive_pool,
                drive_relative_dir=drive_rel,
                folder_name=folder_name,
                username=safe_name(job.username),
                known_parts=parts,
            )
            valid_parts = [p for p in discovery["parts"] if p.get("fileId") or p.get("fileName")]
            missing_manifest_parts = list(discovery.get("missingManifestParts") or [])
            part_folders = list(discovery["partFolders"])
            parent_rel = discovery["parentRelativeDir"]
            primary_acc_id = discovery["primaryAccountId"] or preferred_acc
            primary_parent_fid = str(discovery.get("primaryParentFolderId") or "")
            resolved_folder_name = str(discovery.get("folderName") or folder_name or "").strip()

            if missing_manifest_parts:
                preview_missing = ", ".join(
                    str(mp.get("fileName") or f"part{int(mp.get('index') or 0):03d}")
                    for mp in missing_manifest_parts[:5]
                )
                more_note = f" (+{len(missing_manifest_parts) - 5} part khác)" if len(missing_manifest_parts) > 5 else ""
                job.log(
                    f"[Phase 2] Phát hiện {len(missing_manifest_parts)} part trong manifest đã bị xóa trên Drive "
                    f"({preview_missing}{more_note}) -> tự động bỏ qua và ghép {len(valid_parts)} part còn lại theo đúng thứ tự."
                )
                await self._emit("progress", job)

            if not valid_parts:
                raise RuntimeError("Không tìm thấy part nào hợp lệ trên các tài khoản Google Drive để gộp (có thể toàn bộ part đã bị xóa).")

            valid_parts.sort(key=lambda x: (int(x.get("index") or 0), str(x.get("fileName") or "")))
            total_bytes = sum(int(p.get("size") or 0) for p in valid_parts)
            free_bytes = get_disk_free(merge_dir)
            needed_bytes = int(total_bytes * 2.15) + 256 * 1024 * 1024
            if total_bytes > 0 and free_bytes < needed_bytes:
                raise RuntimeError(
                    f"Đĩa Colab trống {free_bytes / (1024**3):.2f} GB, cần khoảng {needed_bytes / (1024**3):.2f} GB để tải về & ghép MP4."
                )

            part_count = len(valid_parts)
            dl_concurrency = min(8, max(1, part_count))
            dl_sem = asyncio.Semaphore(dl_concurrency)
            part_dl_bytes: list[int] = [0] * part_count
            ordered_dests: list[Path | None] = [None] * part_count
            ordered_records: list[tuple[dict[str, Any], Any] | None] = [None] * part_count
            completed_parts = 0
            dl_start_t = time.monotonic()
            last_dl_emit = dl_start_t

            job.step = "downloading_parts"
            job.bytes_done = 0
            job.speed = 0.0
            job.current_file = str(valid_parts[0].get("fileName") or "part001.mkv")
            job.extra_view.update({
                "progressPct": 5.0,
                "totalBytes": total_bytes,
                "stageLabel": f"Đang bắt đầu tải {part_count} part từ Drive (luồng x{dl_concurrency})...",
                "partCurrent": 0,
                "partTotal": part_count,
            })
            job.log(f"[Phase 2] Bắt đầu tải song song {part_count} part (tối đa {dl_concurrency} luồng đồng thời) từ Drive Pool...")
            await self._emit("progress", job)

            def _build_dl_stage_label(cur_bytes: int, done_cnt: int) -> tuple[str, float]:
                elapsed = max(0.2, time.monotonic() - dl_start_t)
                dl_spd = cur_bytes / elapsed if cur_bytes > 0 else 0.0
                if dl_spd > 0:
                    spd_txt = f"{dl_spd / (1024**2):.1f} MB/s" if dl_spd >= 1024 * 1024 else f"{max(1, int(dl_spd / 1024))} KB/s"
                    rem_b = max(0, total_bytes - cur_bytes)
                    eta_txt = f" • còn ~{format_eta_vi(rem_b / dl_spd)}" if (dl_spd > 32768 and rem_b > 0) else ""
                    return f"Đang tải từ Drive: {done_cnt}/{part_count} part xong ({spd_txt}{eta_txt})", dl_spd
                return f"Đang tải từ Drive: {done_cnt}/{part_count} part xong", 0.0

            async def download_one_part(pos: int, part_item: dict[str, Any]) -> None:
                nonlocal completed_parts, last_dl_emit
                idx = pos + 1
                fname = str(part_item.get("fileName") or f"part{idx:03d}.mkv")
                dest = merge_dir / f"{idx:03d}_{safe_name(fname)}"

                async def on_dl_prog(done_b: int, _tot: int) -> None:
                    nonlocal last_dl_emit
                    part_dl_bytes[pos] = max(part_dl_bytes[pos], int(done_b or 0))
                    cur_total = sum(part_dl_bytes)
                    job.bytes_done = cur_total
                    pct = 5.0 + 49.0 * min(1.0, cur_total / max(total_bytes, 1))
                    lbl, dl_spd = _build_dl_stage_label(cur_total, completed_parts)
                    job.speed = round(dl_spd, 1)
                    job.extra_view.update({
                        "progressPct": round(pct, 1),
                        "totalBytes": max(total_bytes, cur_total),
                        "stageLabel": lbl,
                        "partCurrent": completed_parts,
                        "partTotal": part_count,
                    })
                    now_t = time.monotonic()
                    if now_t - last_dl_emit >= 2.0:
                        last_dl_emit = now_t
                        await self._emit("progress", job)

                async with dl_sem, self._merge_dl_sem:
                    try:
                        used_acc = await self._download_part_from_any_account(
                            part_item,
                            dest,
                            preferred_acc_id=primary_acc_id,
                            progress_cb=on_dl_prog,
                        )
                    except DrivePartMissingError:
                        dest.unlink(missing_ok=True)
                        completed_parts += 1
                        job.log(f"[Phase 2] ⚠ Bỏ qua part không còn tồn tại trên Drive (404 / đã xóa): {fname}")
                        await self._emit("progress", job)
                        return
                    if part_item.get("driveFolderId"):
                        if not any(a.id == used_acc.id and fid == part_item["driveFolderId"] for a, fid in part_folders):
                            part_folders.append((used_acc, str(part_item["driveFolderId"])))
                    actual_sz = dest.stat().st_size if dest.is_file() else int(part_item.get("size") or 0)
                    part_dl_bytes[pos] = max(part_dl_bytes[pos], actual_sz)
                    completed_parts += 1
                    cur_total = sum(part_dl_bytes)
                    job.bytes_done = cur_total
                    ordered_dests[pos] = dest
                    ordered_records[pos] = (part_item, used_acc)
                    pct = 5.0 + 49.0 * min(1.0, cur_total / max(total_bytes, 1))
                    lbl, dl_spd = _build_dl_stage_label(cur_total, completed_parts)
                    job.speed = round(dl_spd, 1)
                    job.extra_view.update({
                        "progressPct": round(pct, 1),
                        "totalBytes": max(total_bytes, cur_total),
                        "stageLabel": lbl,
                        "partCurrent": completed_parts,
                        "partTotal": part_count,
                    })
                    now_t = time.monotonic()
                    if completed_parts == part_count or now_t - last_dl_emit >= 1.5:
                        last_dl_emit = now_t
                        await self._emit("progress", job)

            await asyncio.gather(*(download_one_part(pos, p) for pos, p in enumerate(valid_parts)))
            downloaded: list[Path] = [d for d in ordered_dests if d is not None]
            downloaded_records: list[tuple[dict[str, Any], Any]] = [r for r in ordered_records if r is not None]
            if not downloaded:
                raise RuntimeError("Tất cả các part trong phiên này đều đã bị xóa hoặc không còn tồn tại trên Google Drive.")
            bytes_acc = sum(part_dl_bytes)

            ts_str = datetime.now(VN_TZ).strftime("%Y%m%d%H%M%S")
            base_out_name = safe_name(resolved_folder_name) if resolved_folder_name else f"{safe_name(job.username)}_{ts_str}"
            want_mkv = str(job.options.get("outputFormat") or "").strip().lower() == "mkv"
            mp4_name = f"{base_out_name}.mkv" if want_mkv else f"{base_out_name}.mp4"
            mp4_path = merge_dir / mp4_name

            job.status = "merging"
            job.step = "remux_mp4"
            job.current_file = mp4_name
            job.bytes_done = 0
            job.speed = 0.0
            if self._phase2_ffmpeg_sem.locked():
                job.extra_view.update({
                    "progressPct": 54.5,
                    "totalBytes": total_bytes or bytes_acc,
                    "stageLabel": f"Đã tải xong {len(downloaded)} part — xếp hàng chờ tới lượt FFmpeg ghép (1 file/lượt)...",
                    "partCurrent": len(downloaded),
                    "partTotal": len(valid_parts),
                })
                job.log(f"[Phase 2] Đã tải xong {len(downloaded)} part, đang xếp hàng chờ FFmpeg ghép file trước hoàn tất...")
                await self._emit("progress", job)

            loop = asyncio.get_running_loop()
            last_ff_emit = 0.0

            def on_merge_ffmpeg_prog(info: dict[str, Any]) -> None:
                nonlocal last_ff_emit
                now_f = time.monotonic()
                frac = float(info.get("fraction") or 0.0)
                pct = round(55.5 + 18.5 * frac, 1)
                out_b = int(info.get("outBytes") or 0)
                tot_b = int(info.get("totalBytes") or total_bytes or bytes_acc)
                lbl = str(info.get("stageLabel") or f"Đang ghép {len(downloaded)} phần sang MP4")
                p_cur = int(info.get("partCurrent") or len(downloaded))
                p_tot = int(info.get("partTotal") or len(valid_parts))
                spd = float(info.get("speedBps") or 0.0)

                def _apply() -> None:
                    nonlocal last_ff_emit
                    job.bytes_done = out_b
                    job.speed = round(spd, 1)
                    job.extra_view.update({
                        "progressPct": pct,
                        "totalBytes": tot_b,
                        "stageLabel": lbl,
                        "partCurrent": p_cur,
                        "partTotal": p_tot,
                    })
                    if now_f - last_ff_emit >= 2.0 or frac >= 0.96:
                        last_ff_emit = now_f
                        asyncio.create_task(self._emit("progress", job))

                loop.call_soon_threadsafe(_apply)

            skipped_parts: list[dict[str, Any]] = []
            async with self._phase2_ffmpeg_sem:
                job.extra_view.update({
                    "progressPct": 55.5,
                    "totalBytes": total_bytes or bytes_acc,
                    "stageLabel": f"Đang kiểm tra & ghép {len(downloaded)} phần sang MP4...",
                    "partCurrent": len(downloaded),
                    "partTotal": len(valid_parts),
                })
                job.log(f"[Phase 2] Đang ghép {len(downloaded)} phần -> {parent_rel}/{mp4_name}...")
                await self._emit("progress", job)

                with collect_skipped_parts() as _skipped_bucket, intro_guard_context(
                    self.intro_store, video_id=session_id or job.job_id
                ):
                    if want_mkv:
                        with merge_progress_callback(on_merge_ffmpeg_prog):
                            await async_concat_media_files(downloaded, mp4_path)
                    else:
                        try:
                            with merge_progress_callback(on_merge_ffmpeg_prog):
                                await async_concat_to_mp4(downloaded, mp4_path)
                        except Exception as mp4_exc:
                            mp4_name = f"{base_out_name}.mkv"
                            mp4_path = merge_dir / mp4_name
                            try:
                                with merge_progress_callback(on_merge_ffmpeg_prog):
                                    await async_concat_media_files(downloaded, mp4_path)
                            except Exception as mkv_exc:
                                raise RuntimeError(
                                    f"Lỗi ghép FFmpeg (đã giữ nguyên file gốc trên Drive, không xóa): {mp4_exc}"
                                ) from mkv_exc
                    skipped_parts = list(_skipped_bucket)

            if skipped_parts:
                intro_dropped = [sp for sp in skipped_parts if str(sp.get("reason") or "").startswith("intro_")]
                corrupt_skipped = [sp for sp in skipped_parts if not str(sp.get("reason") or "").startswith("intro_")]
                if intro_dropped:
                    intro_desc = ", ".join(str(sp.get("fileName")) for sp in intro_dropped[:3])
                    job.log(f"[Intro Guard ✓] Đã tự động lọc bỏ {len(intro_dropped)} part intro khác chuẩn ở đầu: {intro_desc}")
                if corrupt_skipped:
                    skipped_desc = ", ".join(
                        f"{sp.get('fileName')} ({sp.get('size', 0)}B)" for sp in corrupt_skipped[:3]
                    )
                    job.log(f"[Phase 2] ⚠ Đã tự động bỏ qua {len(corrupt_skipped)} part hỏng/rỗng khi ghép: {skipped_desc}")
                if _should_keep_sources_on_skip(skipped_parts, bytes_acc):
                    delete_source_parts = False
                    job.log(
                        "[Cleanup Guard] Giữ nguyên folder part gốc trên Drive vì có part dung lượng lớn (>=5MB) bị bỏ qua khi ghép."
                    )

            if not mp4_path.is_file() or mp4_path.stat().st_size == 0 or (bytes_acc >= 102400 and mp4_path.stat().st_size < 4096):
                raise RuntimeError("File ghép sau FFmpeg bị rỗng hoặc hỏng — giữ nguyên toàn bộ file gốc trên Drive, không xóa.")

            # Remove downloaded source files immediately to free disk before upload
            for dpath in downloaded:
                if dpath != mp4_path:
                    dpath.unlink(missing_ok=True)

            mp4_size = mp4_path.stat().st_size
            job.status = "uploading"
            job.step = "uploading_mp4"
            job.bytes_done = 0
            job.speed = 0.0
            job.extra_view.update({
                "progressPct": 75.0,
                "totalBytes": mp4_size,
                "stageLabel": f"Đang bắt đầu upload {mp4_name} lên Drive...",
            })
            job.log(f"[Phase 2] Đang upload {parent_rel}/{mp4_name} ({mp4_size / (1024**2):.1f} MB)...")
            await self._emit("progress", job)

            up_start_t = time.monotonic()
            last_up_emit = up_start_t

            async def on_up_prog(done_b: int, tot_b: int) -> None:
                nonlocal last_up_emit
                now_t = time.monotonic()
                job.bytes_done = done_b
                job.uploaded_bytes = done_b
                denom = max(int(tot_b or mp4_size or 0), 1)
                pct = 75.0 + 21.0 * min(1.0, done_b / denom)
                elapsed = max(0.2, now_t - up_start_t)
                up_spd = done_b / elapsed if done_b > 0 else 0.0
                job.speed = round(up_spd, 1)
                spd_txt = f"{up_spd / (1024**2):.1f} MB/s" if up_spd >= 1024 * 1024 else f"{max(1, int(up_spd / 1024))} KB/s"
                eta_txt = f" • còn ~{format_eta_vi((denom - done_b) / up_spd)}" if (up_spd > 32768 and done_b < denom) else ""
                job.extra_view.update({
                    "progressPct": round(pct, 1),
                    "totalBytes": int(tot_b or mp4_size),
                    "stageLabel": f"Đang upload {mp4_name} lên Drive ({spd_txt}{eta_txt})",
                })
                if now_t - last_up_emit >= 2.0 or done_b >= denom:
                    last_up_emit = now_t
                    await self._emit("progress", job)

            temp_sess = StreamSession(
                session_id=job.session_id,
                platform=job.platform,
                username=safe_name(job.username),
                folder_name=parent_rel.rsplit("/", 1)[-1],
                drive_relative_dir=parent_rel,
                local_dir=str(merge_dir),
                active_drive_account_id="",
            )
            temp_sess._preferred_folder_account_id = primary_acc_id  # type: ignore[attr-defined]

            up_res = await self._upload_file_with_pool(
                temp_sess,
                mp4_path,
                mp4_name,
                job,
                replace_existing=True,
                preferred_folder_id=primary_parent_fid,
                progress_cb=on_up_prog,
            )

            if not up_res.get("fileId") or int(up_res.get("size") or 0) <= 0 or (mp4_size >= 4096 and int(up_res.get("size") or 0) < 4096):
                raise RuntimeError("Upload MP4 lên Drive không hợp lệ, giữ nguyên folder part gốc (không xóa).")

            job.bytes_done = mp4_size
            job.current_file = mp4_name
            job.log(f"[Phase 2] ✓ Upload xong {mp4_name} -> {up_res.get('driveAccountEmail') or up_res.get('driveAccountId')} ({parent_rel})")

            if delete_source_parts:
                job.step = "cleaning_source_parts"
                job.extra_view.update({
                    "progressPct": 96.0,
                    "stageLabel": "Đang dọn folder part gốc trên Drive",
                })
                job.log(f"[Phase 2] Đang xóa folder part gốc và toàn bộ {len(downloaded_records)} file part trên các tài khoản Drive...")
                await self._emit("progress", job)
                await self._delete_merged_part_folders_and_files(part_folders, downloaded_records, job)

            # Update local session state; only write _session_manifest.json back to part folder if part folder was kept
            local_sess = self.session_manager.get(session_id) if session_id else None
            if local_sess:
                local_sess.merged_full_file = up_res
                local_sess.status = "completed"
                local_sess.drive_relative_dir = parent_rel
                if delete_source_parts:
                    local_sess.uploaded_parts = []
                self.session_manager.save_session(local_sess)
                if not delete_source_parts:
                    await self._sync_manifest_to_drive(local_sess, job)
            elif not delete_source_parts:
                manifest_sess = StreamSession(
                    session_id=job.session_id,
                    platform=job.platform,
                    username=safe_name(job.username),
                    folder_name=folder_name or drive_rel.rsplit("/", 1)[-1],
                    drive_relative_dir=drive_rel,
                    local_dir=str(merge_dir),
                    active_drive_account_id=primary_acc_id,
                )
                manifest_payload = {
                    "session_id": session_id or job.session_id,
                    "platform": job.platform,
                    "username": job.username,
                    "folder_name": manifest_sess.folder_name,
                    "drive_relative_dir": drive_rel,
                    "quality_label": job.quality_label,
                    "status": "completed",
                    "last_activity_at": time.time(),
                    "uploaded_parts": valid_parts,
                    "merged_full_file": up_res,
                }
                mpath = merge_dir / "_session_manifest.json"
                mpath.write_text(json.dumps(manifest_payload, ensure_ascii=False, indent=2), encoding="utf-8")
                try:
                    await self._upload_file_with_pool(manifest_sess, mpath, "_session_manifest.json", job, replace_existing=True)
                except Exception:
                    pass

            job.extra_view = {
                "driveRelativeDir": parent_rel,
                "driveAccountEmail": up_res.get("driveAccountEmail") or "",
                "driveFolderUrl": up_res.get("webViewLink") or (
                    f"https://drive.google.com/drive/folders/{up_res.get('driveFolderId')}"
                    if up_res.get("driveFolderId") else ""
                ),
                "mergedFullFile": up_res,
                "progressPct": 100.0,
                "totalBytes": mp4_size,
                "stageLabel": f"Hoàn tất {mp4_name}",
                "partCurrent": len(valid_parts),
                "partTotal": len(valid_parts),
            }
            job.status = "completed"
            job.step = "completed"
            await self._emit("done", job)
        except Exception as exc:
            job.status = "failed"
            job.step = "error"
            job.error = f"{exc} (giữ nguyên file gốc trên Drive, không xóa)" if "giữ nguyên" not in str(exc).lower() else str(exc)
            job.log(f"[Phase 2] Lỗi gộp MP4 (giữ nguyên toàn bộ file gốc trên Drive, không xóa): {exc}")
            await self._emit("error", job)
        finally:
            shutil.rmtree(merge_dir, ignore_errors=True)
