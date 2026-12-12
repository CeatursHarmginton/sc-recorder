from __future__ import annotations

import asyncio
import contextlib
import re
import shutil
import subprocess
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .config import BASE_DIR
from .proxy_pool import LocalHttpToSocksBridge, mask_proxy_url
from .recorder.hls_recorder import RecordJobManager
from .resolver import CHROME_UA, StreamResolver

PREVIEW_IDLE_TTL_SECONDS = 30.0
SAFE_SEGMENT_RE = re.compile(r"^[A-Za-z0-9_.-]+\.(ts|m4s|mp4|aac)$", re.IGNORECASE)


@dataclass
class PreviewSessionState:
    preview_id: str
    username: str
    platform: str
    source_mode: str  # attach_recording | live_proxy
    quality_label: str = "Auto"
    unblocked_region: str = ""
    proxy_masked: str = ""
    attached_job_id: str = ""
    attached_session_id: str = ""
    work_dir: Path = field(default_factory=Path)
    created_at: float = field(default_factory=time.time)
    last_accessed_at: float = field(default_factory=time.monotonic)
    status: str = "starting"  # starting | live | error | stopped
    error: str = ""
    resolved_stream: dict[str, Any] = field(default_factory=dict)
    stop_requested: bool = False
    task: asyncio.Task | None = None
    active_proc: subprocess.Popen | None = None
    socks_bridge: LocalHttpToSocksBridge | None = None

    def touch(self) -> None:
        self.last_accessed_at = time.monotonic()

    def to_public_dict(self) -> dict[str, Any]:
        return {
            "previewId": self.preview_id,
            "username": self.username,
            "platform": self.platform,
            "sourceMode": self.source_mode,
            "qualityLabel": self.quality_label,
            "unblockedRegion": self.unblocked_region,
            "proxyMasked": self.proxy_masked,
            "attachedJobId": self.attached_job_id,
            "attachedSessionId": self.attached_session_id,
            "status": self.status,
            "error": self.error,
            "createdAt": int(self.created_at * 1000),
        }


class ColabPreviewManager:
    """
    Smart Stream Preview engine running on Colab:
    1) If streamer is actively recording on this VM (`raw/*.mkv`), tails & remuxes
       the live MKV segments directly (`-c:v copy -c:a aac -f hls`) with ZERO extra
       Stripchat connections or re-encoding CPU!
    2) Otherwise resolves stream URL (using Direct -> Sticky Unblocked Region -> Proxy Pool)
       and runs an on-demand lightweight HLS remuxer with auto-cleanup after 30s idle.
    """

    def __init__(self, manager: RecordJobManager, resolver: StreamResolver) -> None:
        self.manager = manager
        self.resolver = resolver
        self.previews: dict[str, PreviewSessionState] = {}
        self.root_dir = BASE_DIR / "previews"
        self.root_dir.mkdir(parents=True, exist_ok=True)
        self._reaper_task: asyncio.Task | None = None

    def ensure_reaper_started(self) -> None:
        if self._reaper_task is None or self._reaper_task.done():
            try:
                self._reaper_task = asyncio.create_task(self._reaper_loop())
            except RuntimeError:
                pass

    async def _reaper_loop(self) -> None:
        while True:
            await asyncio.sleep(5.0)
            now_m = time.monotonic()
            expired = [
                pid
                for pid, ps in list(self.previews.items())
                if (now_m - ps.last_accessed_at) > PREVIEW_IDLE_TTL_SECONDS
                or (ps.status in {"stopped", "error"} and (now_m - ps.last_accessed_at) > 15.0)
            ]
            for pid in expired:
                await self.stop_preview(pid)

    def _find_active_recording(self, username: str, platform: str) -> tuple[Any, Any] | None:
        ul = str(username or "").strip().lower()
        plat = str(platform or "stripchat").strip().lower()
        for job in self.manager.jobs.values():
            if job.job_id.startswith(("merge_", "conv_")):
                continue
            if job.username.lower() == ul and job.platform.lower() == plat and job.status in {"queued", "recording"}:
                sess = self.manager.session_manager.get(job.session_id)
                if sess:
                    return job, sess
        return None

    async def start_preview(
        self,
        username: str,
        platform: str = "stripchat",
        *,
        preferred_quality: str = "best",
        prefer_attach: bool = True,
        force_new: bool = False,
    ) -> PreviewSessionState:
        self.ensure_reaper_started()
        clean_u = str(username or "").strip()
        plat = str(platform or "stripchat").strip().lower()
        if not clean_u:
            raise ValueError("Missing username for preview")

        # Reuse already running preview for same streamer unless force_new requested
        if not force_new:
            for existing in self.previews.values():
                if (
                    existing.username.lower() == clean_u.lower()
                    and existing.platform == plat
                    and not existing.stop_requested
                    and existing.status in {"starting", "live"}
                ):
                    existing.touch()
                    return existing

        active_rec = self._find_active_recording(clean_u, plat) if prefer_attach else None
        preview_id = f"prv_{uuid.uuid4().hex[:10]}"
        work_dir = self.root_dir / preview_id
        work_dir.mkdir(parents=True, exist_ok=True)

        if active_rec:
            rec_job, sess = active_rec
            ps = PreviewSessionState(
                preview_id=preview_id,
                username=rec_job.username or clean_u,
                platform=plat,
                source_mode="attach_recording",
                quality_label=rec_job.quality_label or "Recording",
                unblocked_region=str(rec_job.options.get("unblockedRegion") or ""),
                proxy_masked=mask_proxy_url(str(rec_job.options.get("proxyUrl") or "")),
                attached_job_id=rec_job.job_id,
                attached_session_id=sess.session_id,
                work_dir=work_dir,
            )
            self.previews[preview_id] = ps
            ps.task = asyncio.create_task(self._run_attach_recording(ps, rec_job, sess))
            return ps

        ps = PreviewSessionState(
            preview_id=preview_id,
            username=clean_u,
            platform=plat,
            source_mode="live_proxy",
            quality_label=preferred_quality or "Auto",
            work_dir=work_dir,
        )
        self.previews[preview_id] = ps
        ps.task = asyncio.create_task(self._run_live_proxy(ps, preferred_quality or "best"))
        return ps

    async def stop_preview(self, preview_id: str) -> bool:
        ps = self.previews.pop(preview_id, None)
        if not ps:
            return False
        ps.stop_requested = True
        ps.status = "stopped"
        if ps.active_proc and ps.active_proc.poll() is None:
            with contextlib.suppress(Exception):
                ps.active_proc.terminate()
        if ps.task and not ps.task.done():
            ps.task.cancel()
            with contextlib.suppress(Exception, asyncio.CancelledError):
                await ps.task
        if ps.socks_bridge is not None:
            with contextlib.suppress(Exception):
                await ps.socks_bridge.close()
        shutil.rmtree(ps.work_dir, ignore_errors=True)
        return True

    async def stop_all(self) -> None:
        for pid in list(self.previews.keys()):
            await self.stop_preview(pid)

    @staticmethod
    def _hls_output_args(playlist_path: Path, seg_pattern: str, *, append_list: bool = False) -> list[str]:
        flags = "delete_segments+omit_endlist"
        if append_list:
            flags = "delete_segments+append_list+omit_endlist"
        return [
            "-c:v", "copy",
            "-c:a", "aac",
            "-b:a", "128k",
            "-ac", "2",
            "-f", "hls",
            "-hls_time", "2",
            "-hls_list_size", "15",
            "-hls_flags", flags,
            "-hls_segment_filename", seg_pattern,
            str(playlist_path),
        ]

    async def _run_attach_recording(self, ps: PreviewSessionState, rec_job: Any, sess: Any) -> None:
        raw_dir = Path(sess.local_dir) / "raw"
        parts_dir = Path(sess.local_dir) / "parts"
        playlist_path = ps.work_dir / "index.m3u8"
        seg_pattern = (ps.work_dir / "seg_%05d.ts").as_posix()
        seen_files: set[str] = set()
        pass_num = 0

        try:
            # Wait briefly for at least 1 raw/part MKV to exist
            for _ in range(40):
                if ps.stop_requested:
                    return
                candidates = sorted(raw_dir.glob("*.mkv"), key=lambda p: p.stat().st_mtime) if raw_dir.is_dir() else []
                if candidates and candidates[-1].stat().st_size > 1024:
                    break
                await asyncio.sleep(0.25)

            while not ps.stop_requested:
                raw_files = sorted(raw_dir.glob("*.mkv"), key=lambda p: p.stat().st_mtime) if raw_dir.is_dir() else []
                part_files = sorted(parts_dir.glob("*.mkv"), key=lambda p: p.stat().st_mtime) if parts_dir.is_dir() else []

                # Pick active raw file first (if unseen); otherwise look at newly created raw files or parts
                target_file: Path | None = None
                unseen_raw = [p for p in raw_files if str(p) not in seen_files and p.is_file() and p.stat().st_size > 0]
                if unseen_raw:
                    # On initial attach, start from the newest active segment so live playback starts right away
                    target_file = unseen_raw[-1] if pass_num == 0 else unseen_raw[0]
                elif pass_num == 0 and part_files:
                    target_file = part_files[-1]

                if target_file is None:
                    if rec_job.status not in {"queued", "recording"}:
                        # Recording ended or entered grace_period: fall back smoothly to live resolver if still online
                        break
                    await asyncio.sleep(0.25)
                    continue

                seen_files.add(str(target_file))
                pass_num += 1
                append_mode = playlist_path.is_file() and pass_num > 1
                cmd = [
                    "ffmpeg",
                    "-y",
                    "-loglevel", "error",
                    "-nostdin",
                    "-probesize", "524288",
                    "-analyzeduration", "1000000",
                    "-fflags", "+genpts+discardcorrupt",
                    "-f", "matroska",
                    "-i", "pipe:0",
                    *self._hls_output_args(playlist_path, seg_pattern, append_list=append_mode),
                ]
                proc = subprocess.Popen(
                    cmd,
                    stdin=subprocess.PIPE,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.PIPE,
                )
                ps.active_proc = proc
                ps.status = "live"

                # Tail growing MKV segment and pipe chunks into FFmpeg until rollover or stop
                fh = target_file.open("rb")
                try:
                    idle_eof_ticks = 0
                    while not ps.stop_requested and proc.poll() is None:
                        chunk = fh.read(65536)
                        if chunk:
                            idle_eof_ticks = 0
                            try:
                                if proc.stdin:
                                    await asyncio.to_thread(proc.stdin.write, chunk)
                                    await asyncio.to_thread(proc.stdin.flush)
                            except (BrokenPipeError, OSError):
                                break
                            continue

                        # Reached current end on disk: check if recording rolled to a newer MKV file
                        latest_raw = sorted(raw_dir.glob("*.mkv"), key=lambda p: p.stat().st_mtime) if raw_dir.is_dir() else []
                        newer_exists = bool(
                            latest_raw
                            and latest_raw[-1] != target_file
                            and str(latest_raw[-1]) not in seen_files
                            and latest_raw[-1].stat().st_size > 1024
                        )
                        if newer_exists or not target_file.exists():
                            idle_eof_ticks += 1
                            if idle_eof_ticks >= 2:
                                break
                        elif rec_job.status not in {"queued", "recording"}:
                            idle_eof_ticks += 1
                            if idle_eof_ticks >= 4:
                                break
                        await asyncio.sleep(0.15)
                finally:
                    with contextlib.suppress(Exception):
                        fh.close()
                    if proc.stdin:
                        with contextlib.suppress(Exception):
                            proc.stdin.close()
                    with contextlib.suppress(Exception):
                        await asyncio.to_thread(proc.wait, timeout=4.0)
                    if proc.poll() is None:
                        with contextlib.suppress(Exception):
                            proc.terminate()
                    ps.active_proc = None

            # If recording stopped while user is still watching preview, smoothly switch to live_proxy if online
            if not ps.stop_requested:
                await self._run_live_proxy(ps, "best")
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            ps.status = "error"
            ps.error = str(exc)

    async def _run_live_proxy(self, ps: PreviewSessionState, preferred_quality: str = "best") -> None:
        playlist_path = ps.work_dir / "index.m3u8"
        seg_pattern = (ps.work_dir / "seg_%05d.ts").as_posix()
        try:
            resolved = await self.resolver.resolve_stream_url(ps.username, ps.platform, preferred_quality)
            if not resolved.get("online") or not resolved.get("qualityUrl"):
                ps.status = "error"
                ps.error = "Streamer đang offline hoặc bị Geo-Ban chưa mở khóa được."
                return

            ps.resolved_stream = resolved
            ps.quality_label = str(resolved.get("qualityLabel") or preferred_quality)
            ps.unblocked_region = str(resolved.get("unblockedRegion") or "")
            raw_proxy = str(resolved.get("proxyUrl") or "").strip()
            ps.proxy_masked = mask_proxy_url(raw_proxy or str(resolved.get("unblockedProxyUrl") or ""))

            ffmpeg_http_proxy = ""
            if raw_proxy:
                if raw_proxy.lower().startswith("socks5"):
                    ps.socks_bridge = LocalHttpToSocksBridge(raw_proxy)
                    ffmpeg_http_proxy = await ps.socks_bridge.start()
                elif raw_proxy.lower().startswith(("http://", "https://")):
                    ffmpeg_http_proxy = raw_proxy

            headers = dict(resolved.get("headers") or {})
            ua = headers.get("User-Agent") or CHROME_UA
            hdr_lines = "".join(f"{k}: {v}\r\n" for k, v in headers.items() if k.lower() != "user-agent")
            append_mode = playlist_path.is_file()

            cmd = [
                "ffmpeg",
                "-y",
                "-loglevel", "warning",
                "-nostdin",
                "-user_agent", ua,
                *(["-headers", hdr_lines] if hdr_lines else []),
                *(["-http_proxy", ffmpeg_http_proxy] if ffmpeg_http_proxy else []),
                "-reconnect", "1",
                "-reconnect_on_network_error", "1",
                "-reconnect_on_http_error", "5xx",
                "-reconnect_streamed", "1",
                "-reconnect_delay_max", "4",
                "-rw_timeout", "15000000",
                "-fflags", "+genpts+discardcorrupt",
                "-i", str(resolved["qualityUrl"]),
                *self._hls_output_args(playlist_path, seg_pattern, append_list=append_mode),
            ]
            proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
            ps.active_proc = proc
            ps.status = "live"

            while not ps.stop_requested and proc.poll() is None:
                await asyncio.sleep(0.5)

            if not ps.stop_requested and proc.returncode not in (0, None):
                err_tail = ""
                if proc.stderr:
                    with contextlib.suppress(Exception):
                        lines = [ln.strip() for ln in proc.stderr.read().splitlines() if ln.strip()]
                        err_tail = " | ".join(lines[-2:])[-240:]
                ps.status = "error"
                ps.error = err_tail or f"Preview FFmpeg exited ({proc.returncode})"
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            ps.status = "error"
            ps.error = str(exc)

    async def fetch_asset(self, preview_id: str, asset_name: str, *, wait_sec: float = 8.0) -> tuple[bytes, str]:
        ps = self.previews.get(preview_id)
        if not ps:
            raise FileNotFoundError("Preview session not found")
        ps.touch()
        clean_name = Path(str(asset_name or "")).name
        if clean_name == "index.m3u8":
            ctype = "application/vnd.apple.mpegurl"
        elif SAFE_SEGMENT_RE.match(clean_name):
            ctype = "video/mp2t"
        else:
            raise ValueError("Invalid preview asset name")

        target = ps.work_dir / clean_name
        deadline = time.monotonic() + max(0.5, wait_sec)
        while time.monotonic() < deadline:
            if ps.status == "error":
                raise RuntimeError(ps.error or "Preview stream failed")
            if target.is_file():
                data = target.read_bytes()
                if clean_name == "index.m3u8":
                    if b"#EXTINF:" in data:
                        return data, ctype
                elif len(data) > 0:
                    return data, ctype
            await asyncio.sleep(0.2)

        if target.is_file():
            data = target.read_bytes()
            if data:
                return data, ctype
        raise FileNotFoundError(f"Preview asset '{clean_name}' not ready")
