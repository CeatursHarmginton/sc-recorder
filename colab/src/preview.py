from __future__ import annotations

import asyncio
from collections import deque
import contextlib
import re
import shutil
import subprocess
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Awaitable, Callable

from .config import BASE_DIR
from .proxy_pool import LocalHttpToSocksBridge, mask_proxy_url
from .recorder.hls_recorder import RecordJobManager
from .resolver import CHROME_UA, StreamResolver

PREVIEW_IDLE_TTL_SECONDS = 30.0
MKV_LIVE_TAIL_BYTES = 8 * 1024 * 1024
MKV_SEGMENT_EBML_ID = b"\x18\x53\x80\x67"
MKV_CLUSTER_EBML_ID = b"\x1f\x43\xb6\x75"
SAFE_SEGMENT_RE = re.compile(r"^[A-Za-z0-9_.-]+\.(ts|m4s|mp4|aac)$", re.IGNORECASE)
SEG_INDEX_RE = re.compile(r"seg_(\d+)\.(?:ts|m4s|mp4|aac)", re.IGNORECASE)


def _patch_mkv_header_streaming(hdr: bytes) -> bytes:
    """Patch Matroska Segment EBML size VINT to unknown/unbounded length so tail cluster slicing never triggers premature EOF."""
    idx = hdr.find(MKV_SEGMENT_EBML_ID)
    if idx < 0 or idx + 12 > len(hdr):
        return hdr
    pos = idx + 4
    first_b = hdr[pos]
    if first_b == 0:
        return hdr
    vint_len = 1
    mask = 0x80
    while vint_len <= 8 and not (first_b & mask):
        vint_len += 1
        mask >>= 1
    if vint_len > 8 or pos + vint_len > len(hdr):
        return hdr
    return hdr[:pos] + b"\x01\xff\xff\xff\xff\xff\xff\xff" + hdr[pos + vint_len :]


def _prepare_mkv_live_tail(fh: Any, *, tail_bytes: int = MKV_LIVE_TAIL_BYTES) -> bytes:
    """
    Position `fh` near the live edge of a large Matroska file at a clean Cluster boundary
    and return the patched EBML+Tracks header prefix (or b"" if reading from offset 0).
    Prevents 6-minute catch-up CPU spikes and prevents `delete_segments` from pruning early segments.
    """
    try:
        fh.seek(0, 2)
        total_size = fh.tell()
        fh.seek(0)
    except OSError:
        return b""

    if total_size <= tail_bytes:
        return b""

    head_buf = fh.read(min(262144, total_size))
    first_cluster = head_buf.find(MKV_CLUSTER_EBML_ID)
    if first_cluster <= 0:
        fh.seek(0)
        return b""

    seek_start = max(first_cluster, total_size - tail_bytes)
    fh.seek(seek_start)
    probe_window = fh.read(min(2 * 1024 * 1024, total_size - seek_start))
    rel_cluster = probe_window.find(MKV_CLUSTER_EBML_ID)
    if rel_cluster < 0:
        fh.seek(first_cluster)
    else:
        fh.seek(seek_start + rel_cluster)
    return _patch_mkv_header_streaming(head_buf[:first_cluster])


def _start_stderr_drain(proc: subprocess.Popen, sink: deque[str]) -> asyncio.Task:
    def _reader() -> None:
        stream = proc.stderr
        if stream is None:
            return
        try:
            for raw in stream:
                txt = raw.decode("utf-8", errors="replace").strip() if isinstance(raw, (bytes, bytearray)) else str(raw).strip()
                if txt:
                    sink.append(txt)
        except Exception:
            pass

    return asyncio.create_task(asyncio.to_thread(_reader))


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
    stage: str = "starting"  # starting | resolving_region | attaching_recording | buffering_segment | live | error | stopped
    error: str = ""
    playlist_ready: bool = False
    resolved_stream: dict[str, Any] = field(default_factory=dict)
    stop_requested: bool = False
    task: asyncio.Task | None = None
    active_proc: subprocess.Popen | None = None
    socks_bridge: LocalHttpToSocksBridge | None = None

    def touch(self) -> None:
        self.last_accessed_at = time.monotonic()

    def is_playlist_ready(self) -> bool:
        if not self.work_dir:
            return False
        pl = self.work_dir / "index.m3u8"
        if pl.is_file():
            try:
                if b"#EXTINF:" in pl.read_bytes():
                    self.playlist_ready = True
                    return True
            except OSError:
                pass
        return False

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
            "stage": self.stage,
            "playlistReady": self.is_playlist_ready(),
            "error": self.error,
            "createdAt": int(self.created_at * 1000),
        }


class ColabPreviewManager:
    """
    Smart Stream Preview engine running on Colab:
    1) If streamer is actively recording (or in recent grace_period with local MKV) on this VM,
       tails & remuxes the live MKV segments directly (`-c:v copy -c:a aac -f hls`) with ZERO extra
       Stripchat connections or video re-encoding CPU!
    2) Otherwise resolves stream URL (using Direct -> Sticky Unblocked Region -> Proxy Pool)
       and runs an on-demand lightweight HLS remuxer with auto-cleanup after 30s idle,
       plus seamless handoff to `attach_recording` if the user clicks "Start Record".
    """

    def __init__(
        self,
        manager: RecordJobManager,
        resolver: StreamResolver,
        *,
        on_unblocked_cb: Callable[[dict[str, Any]], Awaitable[None]] | None = None,
    ) -> None:
        self.manager = manager
        self.resolver = resolver
        self.on_unblocked_cb = on_unblocked_cb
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

    def _find_active_recording(self, username: str, platform: str, *, allow_grace: bool = True) -> tuple[Any, Any] | None:
        ul = str(username or "").strip().lower()
        plat = str(platform or "stripchat").strip().lower()
        for job in self.manager.jobs.values():
            if job.job_id.startswith(("merge_", "conv_")):
                continue
            if job.username.lower() == ul and job.platform.lower() == plat and job.status in {"queued", "recording"}:
                sess = self.manager.session_manager.get(job.session_id)
                if sess:
                    return job, sess
        if allow_grace:
            grace_candidates: list[tuple[float, Any, Any]] = []
            for job in self.manager.jobs.values():
                if job.job_id.startswith(("merge_", "conv_")):
                    continue
                if job.username.lower() == ul and job.platform.lower() == plat and job.step == "grace_period":
                    sess = self.manager.session_manager.get(job.session_id)
                    if not sess or sess.status != "grace_period":
                        continue
                    local_base = Path(sess.local_dir)
                    has_mkv = any(
                        p.is_file() and p.stat().st_size > 1024
                        for sub in ("raw", "parts")
                        for p in ((local_base / sub).glob("*.mkv") if (local_base / sub).is_dir() else [])
                    )
                    if has_mkv:
                        grace_candidates.append((float(job.updated_at or 0.0), job, sess))
            if grace_candidates:
                grace_candidates.sort(key=lambda x: x[0], reverse=True)
                return grace_candidates[0][1], grace_candidates[0][2]
        return None

    def hydrate_record_payload(self, payload: dict[str, Any]) -> dict[str, Any]:
        """Reuse already-resolved qualityUrl & sticky proxy from an active live_proxy preview when user clicks Record."""
        if not isinstance(payload, dict) or payload.get("qualityUrl"):
            return payload
        ul = str(payload.get("username") or "").strip().lower()
        plat = str(payload.get("platform") or "stripchat").strip().lower()
        if not ul:
            return payload
        for ps in self.previews.values():
            if (
                ps.username.lower() == ul
                and ps.platform == plat
                and not ps.stop_requested
                and ps.resolved_stream.get("qualityUrl")
            ):
                rs = ps.resolved_stream
                out = dict(payload)
                out["qualityUrl"] = str(rs["qualityUrl"])
                if not out.get("qualityLabel") or out.get("qualityLabel") == "Auto":
                    out["qualityLabel"] = str(rs.get("qualityLabel") or ps.quality_label or "Auto")
                if not out.get("headers") and rs.get("headers"):
                    out["headers"] = dict(rs["headers"])
                opts = dict(out.get("options") or {})
                if rs.get("proxyUrl") and "proxyUrl" not in opts:
                    opts["proxyUrl"] = str(rs["proxyUrl"])
                if rs.get("unblockedRegion") and "unblockedRegion" not in opts:
                    opts["unblockedRegion"] = str(rs["unblockedRegion"])
                out["options"] = opts
                return out
        return payload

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

        if force_new:
            stale_ids = [
                pid
                for pid, existing in list(self.previews.items())
                if existing.username.lower() == clean_u.lower() and existing.platform == plat
            ]
            for pid in stale_ids:
                await self.stop_preview(pid)
        else:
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
        if force_new and not active_rec:
            # User clicked "Switch Region / Reload" -> cool down current sticky proxy & force fresh region harvest
            self.resolver.proxy_pool.rotate_away_from_sticky(clean_u)
            if hasattr(self.resolver, "clear_geo_cooldown"):
                self.resolver.clear_geo_cooldown(clean_u)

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
                stage="attaching_recording",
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
            stage="resolving_region",
            quality_label=preferred_quality or "Auto",
            work_dir=work_dir,
        )
        self.previews[preview_id] = ps
        ps.task = asyncio.create_task(
            self._run_live_proxy(ps, preferred_quality or "best", refresh_proxies=bool(force_new))
        )
        return ps

    def get_preview_status(self, preview_id: str) -> dict[str, Any] | None:
        ps = self.previews.get(str(preview_id or "").strip())
        if not ps:
            return None
        ps.touch()
        return ps.to_public_dict()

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
    def _next_segment_number(work_dir: Path, playlist_path: Path) -> int:
        max_idx = -1
        if work_dir.is_dir():
            for f in work_dir.iterdir():
                m = SEG_INDEX_RE.search(f.name)
                if m:
                    max_idx = max(max_idx, int(m.group(1)))
        if playlist_path.is_file():
            with contextlib.suppress(Exception):
                for m in SEG_INDEX_RE.finditer(playlist_path.read_text(encoding="utf-8", errors="ignore")):
                    max_idx = max(max_idx, int(m.group(1)))
        return max_idx + 1 if max_idx >= 0 else 0

    @classmethod
    def _hls_output_args(cls, work_dir: Path, playlist_path: Path, seg_pattern: str, *, append_list: bool = False) -> list[str]:
        flags = "delete_segments+omit_endlist"
        start_num = 0
        if append_list:
            flags = "delete_segments+append_list+discont_start+omit_endlist"
            start_num = cls._next_segment_number(work_dir, playlist_path)
        return [
            "-c:v", "copy",
            "-c:a", "aac",
            "-b:a", "128k",
            "-ac", "2",
            "-f", "hls",
            "-hls_time", "2",
            "-hls_list_size", "15",
            "-start_number", str(start_num),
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
                raw_cands = sorted(raw_dir.glob("*.mkv"), key=lambda p: p.stat().st_mtime) if raw_dir.is_dir() else []
                part_cands = sorted(parts_dir.glob("*.mkv"), key=lambda p: p.stat().st_mtime) if parts_dir.is_dir() else []
                if (raw_cands and raw_cands[-1].stat().st_size > 1024) or (part_cands and part_cands[-1].stat().st_size > 1024):
                    break
                await asyncio.sleep(0.25)

            while not ps.stop_requested:
                raw_files = sorted(raw_dir.glob("*.mkv"), key=lambda p: p.stat().st_mtime) if raw_dir.is_dir() else []
                part_files = sorted(parts_dir.glob("*.mkv"), key=lambda p: p.stat().st_mtime) if parts_dir.is_dir() else []

                target_file: Path | None = None
                unseen_raw = [p for p in raw_files if str(p) not in seen_files and p.is_file() and p.stat().st_size > 0]
                if unseen_raw:
                    # On initial attach, start from the newest active segment so live playback starts right away
                    target_file = unseen_raw[-1] if pass_num == 0 else unseen_raw[0]
                elif pass_num == 0 and part_files:
                    unseen_parts = [p for p in part_files if str(p) not in seen_files and p.is_file() and p.stat().st_size > 0]
                    if unseen_parts:
                        target_file = unseen_parts[-1]

                if target_file is None:
                    if rec_job.status not in {"queued", "recording"}:
                        break
                    await asyncio.sleep(0.25)
                    continue

                seen_files.add(str(target_file))
                pass_num += 1
                append_mode = playlist_path.is_file()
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
                    *self._hls_output_args(ps.work_dir, playlist_path, seg_pattern, append_list=append_mode),
                ]
                proc = subprocess.Popen(
                    cmd,
                    stdin=subprocess.PIPE,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.PIPE,
                )
                stderr_ring: deque[str] = deque(maxlen=15)
                stderr_task = _start_stderr_drain(proc, stderr_ring)
                ps.active_proc = proc
                ps.status = "live"
                if append_mode:
                    ps.playlist_ready = True

                fh = target_file.open("rb")
                try:
                    header_prefix = _prepare_mkv_live_tail(fh) if pass_num == 1 else b""
                    if header_prefix and proc.stdin:
                        await asyncio.to_thread(proc.stdin.write, header_prefix)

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

                        # Reached live EOF of target_file -> initial catch-up is complete and playlist is safe to serve
                        ps.playlist_ready = True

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
                    ps.playlist_ready = True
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
                    with contextlib.suppress(Exception):
                        await asyncio.wait_for(stderr_task, timeout=1.5)
                    ps.active_proc = None

            # If recording stopped while user is still watching preview, smoothly switch to live_proxy if online
            if not ps.stop_requested:
                ps.source_mode = "live_proxy"
                await self._run_live_proxy(ps, "best")
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            ps.status = "error"
            ps.error = str(exc)

    async def _run_live_proxy(
        self,
        ps: PreviewSessionState,
        preferred_quality: str = "best",
        *,
        refresh_proxies: bool = False,
    ) -> None:
        playlist_path = ps.work_dir / "index.m3u8"
        seg_pattern = (ps.work_dir / "seg_%05d.ts").as_posix()
        stderr_task: asyncio.Task | None = None
        switched_to_attach: tuple[Any, Any] | None = None
        try:
            ps.stage = "resolving_region"
            resolved = await self.resolver.resolve_stream_url(
                ps.username,
                ps.platform,
                preferred_quality,
                refresh_proxies=refresh_proxies,
            )
            if not resolved.get("online") or not resolved.get("qualityUrl"):
                if playlist_path.is_file() and ps.is_playlist_ready():
                    # Stream just went offline after grace_period playback; keep existing buffered tail playable briefly
                    return
                ps.status = "error"
                ps.stage = "error"
                ps.error = (
                    "Streamer đang offline hoặc chưa tìm được proxy mở khóa vùng Geo-Ban. "
                    "Thử bấm 'Đổi vùng / Tải lại' hoặc thêm HTTP/SOCKS5 proxy trong Cài đặt."
                )
                return

            ps.resolved_stream = resolved
            ps.quality_label = str(resolved.get("qualityLabel") or preferred_quality)
            ps.unblocked_region = str(resolved.get("unblockedRegion") or "")
            raw_proxy = str(resolved.get("proxyUrl") or "").strip()
            unblocked_proxy_url = str(resolved.get("unblockedProxyUrl") or raw_proxy).strip()
            ps.proxy_masked = mask_proxy_url(raw_proxy or unblocked_proxy_url)

            if unblocked_proxy_url and ps.unblocked_region and self.on_unblocked_cb is not None:
                with contextlib.suppress(Exception):
                    await self.on_unblocked_cb({
                        "platform": ps.platform,
                        "username": ps.username,
                        "unblockedProxyId": str(resolved.get("unblockedProxyId") or ""),
                        "unblockedProxyUrl": unblocked_proxy_url,
                        "unblockedRegion": ps.unblocked_region,
                        "verifiedAt": int(time.time() * 1000),
                    })

            headers = dict(resolved.get("headers") or {})
            ua = headers.get("User-Agent") or CHROME_UA
            hdr_lines = "".join(f"{k}: {v}\r\n" for k, v in headers.items() if k.lower() != "user-agent")

            proxy_candidates = [raw_proxy]
            if not raw_proxy and unblocked_proxy_url:
                proxy_candidates.append(unblocked_proxy_url)

            for attempt_idx, attempt_proxy in enumerate(proxy_candidates):
                if ps.stop_requested:
                    return
                if ps.socks_bridge is not None:
                    with contextlib.suppress(Exception):
                        await ps.socks_bridge.close()
                    ps.socks_bridge = None

                ffmpeg_http_proxy = ""
                if attempt_proxy:
                    if attempt_proxy.lower().startswith("socks5"):
                        ps.socks_bridge = LocalHttpToSocksBridge(attempt_proxy)
                        ffmpeg_http_proxy = await ps.socks_bridge.start()
                    elif attempt_proxy.lower().startswith(("http://", "https://")):
                        ffmpeg_http_proxy = attempt_proxy

                append_mode = playlist_path.is_file()
                ps.stage = "buffering_segment"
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
                    *self._hls_output_args(ps.work_dir, playlist_path, seg_pattern, append_list=append_mode),
                ]
                proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
                stderr_ring: deque[str] = deque(maxlen=15)
                stderr_task = _start_stderr_drain(proc, stderr_ring)
                ps.active_proc = proc
                ps.status = "live"
                started_at_m = time.monotonic()

                while not ps.stop_requested and proc.poll() is None:
                    if ps.stage != "live" and ps.is_playlist_ready():
                        ps.stage = "live"
                    # If a recording job starts for this streamer while watching live_proxy, switch seamlessly to attach_recording!
                    active_rec = self._find_active_recording(ps.username, ps.platform, allow_grace=False)
                    if active_rec:
                        r_job, r_sess = active_rec
                        r_raw = Path(r_sess.local_dir) / "raw"
                        if r_raw.is_dir() and any(f.stat().st_size > 1024 for f in r_raw.glob("*.mkv") if f.is_file()):
                            switched_to_attach = (r_job, r_sess)
                            with contextlib.suppress(Exception):
                                proc.terminate()
                            break
                    await asyncio.sleep(0.35)

                if switched_to_attach is not None:
                    with contextlib.suppress(Exception):
                        await asyncio.to_thread(proc.wait, timeout=3.0)
                    ps.active_proc = None
                    if ps.socks_bridge is not None:
                        with contextlib.suppress(Exception):
                            await ps.socks_bridge.close()
                        ps.socks_bridge = None
                    if stderr_task is not None:
                        with contextlib.suppress(Exception):
                            await asyncio.wait_for(stderr_task, timeout=1.0)
                    if not ps.stop_requested:
                        r_job, r_sess = switched_to_attach
                        ps.source_mode = "attach_recording"
                        ps.stage = "attaching_recording"
                        ps.attached_job_id = r_job.job_id
                        ps.attached_session_id = r_sess.session_id
                        await self._run_attach_recording(ps, r_job, r_sess)
                    return

                if stderr_task is not None:
                    with contextlib.suppress(Exception):
                        await asyncio.wait_for(stderr_task, timeout=1.5)

                if not ps.stop_requested and proc.returncode not in (0, None):
                    if (
                        attempt_idx + 1 < len(proxy_candidates)
                        and not ps.is_playlist_ready()
                        and (time.monotonic() - started_at_m) < 15.0
                    ):
                        # Direct CDN HLS segments likely blocked -> retry FFmpeg via unblocked_proxy_url
                        ps.proxy_masked = mask_proxy_url(proxy_candidates[attempt_idx + 1])
                        continue
                    err_tail = " | ".join(list(stderr_ring)[-2:])[-240:] if stderr_ring else ""
                    ps.status = "error"
                    ps.stage = "error"
                    ps.error = err_tail or f"Preview FFmpeg exited ({proc.returncode})"
                    return
                break
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            ps.status = "error"
            ps.stage = "error"
            ps.error = str(exc)
        finally:
            if stderr_task is not None and not stderr_task.done():
                stderr_task.cancel()

    async def fetch_asset(self, preview_id: str, asset_name: str, *, wait_sec: float = 12.0) -> tuple[bytes, str]:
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
                if clean_name == "index.m3u8":
                    if ps.playlist_ready:
                        data = target.read_bytes()
                        if b"#EXTINF:" in data:
                            return data, ctype
                else:
                    data = target.read_bytes()
                    if len(data) > 0:
                        return data, ctype
            await asyncio.sleep(0.15)

        if target.is_file():
            data = target.read_bytes()
            if clean_name == "index.m3u8" and b"#EXTINF:" in data:
                return data, ctype
            if clean_name != "index.m3u8" and data:
                return data, ctype
        raise FileNotFoundError(f"Preview asset '{clean_name}' not ready")
