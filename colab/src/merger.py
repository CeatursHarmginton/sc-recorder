from __future__ import annotations

import asyncio
import concurrent.futures
import contextvars
import json
import os
import shutil
import subprocess
import threading
import time
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterator

from .config import MIN_PART_SECONDS, SAFETY_DISK_FREE_BYTES
from .intro_guard import (
    DEFAULT_INTRO_SCAN_WINDOW_SECONDS,
    DEFAULT_MAX_INTRO_SECONDS,
    IntroFingerprintStore,
    Mp4SanityCheckError,
    Mp4SanityReport,
    _probe_mid_decoded_frame_resolution,
    compute_segment_fingerprint,
    filter_intro_and_align_parts,
    get_default_intro_store,
    patch_mp4_video_header_from_inband_sps,
    probe_detailed_stream_spec,
    rebuild_mp4_ctts_from_h264_poc,
    verify_mp4_sanity,
    video_specs_compatible,
)

_LAST_SANITY_REPORT_CTX: contextvars.ContextVar[Mp4SanityReport | None] = contextvars.ContextVar(
    "ctbcap_last_mp4_sanity", default=None
)
_INTRO_GUARD_CTX: contextvars.ContextVar[tuple[IntroFingerprintStore | None, str] | None] = contextvars.ContextVar(
    "ctbcap_intro_guard_ctx", default=None
)


@contextmanager
def intro_guard_context(
    intro_store: IntroFingerprintStore | None = None,
    *,
    video_id: str = "",
) -> Iterator[None]:
    """Bind per-job IntroFingerprintStore and video/session ID without altering 2-arg concat call signatures."""
    token = _INTRO_GUARD_CTX.set((intro_store, video_id))
    try:
        yield
    finally:
        _INTRO_GUARD_CTX.reset(token)

_SKIPPED_PARTS_CTX: contextvars.ContextVar[list[dict[str, Any]] | None] = contextvars.ContextVar(
    "ctbcap_skipped_parts", default=None
)
_MERGE_PROGRESS_CTX: contextvars.ContextVar[Callable[[dict[str, Any]], None] | None] = contextvars.ContextVar(
    "ctbcap_merge_progress_cb", default=None
)
# Prevent multiple concurrent libx264 full-HD re-encodes from thrashing a 2-vCPU Colab VM,
# while allowing lossless `-c copy` remuxes to run in parallel without contention.
_CPU_ENCODE_SEM = threading.Semaphore(max(1, min(2, (os.cpu_count() or 2) // 2)))


@contextmanager
def merge_progress_callback(cb: Callable[[dict[str, Any]], None] | None) -> Iterator[None]:
    """Attach a thread-safe progress listener for ffprobe validation & FFmpeg concat/normalize stages."""
    token = _MERGE_PROGRESS_CTX.set(cb)
    try:
        yield
    finally:
        _MERGE_PROGRESS_CTX.reset(token)


def format_eta_vi(seconds: float) -> str:
    sec = max(0, int(round(seconds)))
    if sec < 60:
        return f"{sec}s"
    mins, rem = divmod(sec, 60)
    if mins < 60:
        return f"{mins}p {rem:02d}s"
    hrs, mins_rem = divmod(mins, 60)
    return f"{hrs}g {mins_rem:02d}p"


def _emit_merge_progress(
    fraction: float,
    stage_label: str,
    *,
    out_bytes: int = 0,
    total_bytes: int = 0,
    part_current: int = 0,
    part_total: int = 0,
    speed_bps: float = 0.0,
) -> None:
    cb = _MERGE_PROGRESS_CTX.get()
    if cb is None:
        return
    try:
        cb({
            "fraction": max(0.0, min(1.0, float(fraction))),
            "stageLabel": stage_label,
            "outBytes": max(0, int(out_bytes)),
            "totalBytes": max(0, int(total_bytes)),
            "partCurrent": max(0, int(part_current)),
            "partTotal": max(0, int(part_total)),
            "speedBps": max(0.0, float(speed_bps)),
        })
    except Exception:
        pass


@contextmanager
def collect_skipped_parts() -> Iterator[list[dict[str, Any]]]:
    """Capture any corrupt/unreadable parts automatically skipped during concat/merge."""
    bucket: list[dict[str, Any]] = []
    token = _SKIPPED_PARTS_CTX.set(bucket)
    try:
        yield bucket
    finally:
        _SKIPPED_PARTS_CTX.reset(token)


def _record_skipped_part(path: Path, reason: str) -> None:
    bucket = _SKIPPED_PARTS_CTX.get()
    if bucket is None:
        return
    try:
        size = path.stat().st_size if path.is_file() else 0
    except OSError:
        size = 0
    entry = {"fileName": path.name, "path": str(path), "size": size, "reason": str(reason or "unreadable")}
    if not any(x.get("path") == entry["path"] for x in bucket):
        bucket.append(entry)


def get_disk_free(path: Path) -> int:
    try:
        p = path if path.exists() else path.parent
        while not p.exists() and p.parent != p:
            p = p.parent
        return shutil.disk_usage(p).free
    except Exception:
        return 10 * 1024 * 1024 * 1024


def should_skip_merge_due_to_space(
    work_dir: Path,
    total_parts_bytes: int,
    options: dict[str, Any] | None = None,
) -> tuple[bool, str, int]:
    """
    Prevent ENOSPC on Colab when merging a full session:
    needs >= 1.2x total_parts_bytes + 512MB (or 2.2x if keeping parts) free disk.
    """
    opts = options or {}
    if opts.get("skipFullMerge") or opts.get("partsOnly"):
        return True, "Chế độ chỉ upload từng đoạn (tiết kiệm đĩa)", get_disk_free(work_dir)
    free_bytes = get_disk_free(work_dir)
    required = int(total_parts_bytes * 1.25) + 512 * 1024 * 1024
    if free_bytes < required or free_bytes < SAFETY_DISK_FREE_BYTES:
        return (
            True,
            f"Ổ đĩa trống ({free_bytes / (1024**3):.2f} GB) không đủ an toàn để ghép file tổng (~{required / (1024**3):.2f} GB)",
            free_bytes,
        )
    return False, "", free_bytes


def _file_has_media_packets(file_path: Path) -> bool:
    """Quick packet check for small files when container duration is 0/missing."""
    if not shutil.which("ffprobe") or not file_path.is_file():
        return True
    try:
        res = subprocess.run(
            [
                "ffprobe",
                "-v",
                "error",
                "-read_intervals",
                "%+#5",
                "-count_packets",
                "-show_entries",
                "stream=codec_type,nb_read_packets",
                "-of",
                "json",
                str(file_path),
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            timeout=10,
        )
        if res.returncode != 0:
            return False
        data = json.loads(res.stdout or "{}")
        for st in data.get("streams") or []:
            if int(st.get("nb_read_packets") or 0) > 0:
                return True
        return False
    except Exception:
        return False


def probe_media_info(file_path: Path) -> dict[str, Any]:
    """Probe duration, codec, resolution, and readability using ffprobe if installed."""
    if not file_path.is_file():
        return {"duration": 0.0, "signature": "unknown", "size": 0, "valid": False, "error": "missing"}
    size = file_path.stat().st_size
    if size <= 0:
        return {"duration": 0.0, "signature": "empty", "size": 0, "valid": False, "error": "empty_file"}
    fallback_dur = round(max(1.0, size / (250 * 1024)), 2)
    if not shutil.which("ffprobe"):
        return {"duration": fallback_dur, "signature": "default", "size": size, "valid": True}
    try:
        cmd = [
            "ffprobe",
            "-v",
            "error",
            "-show_entries",
            "format=duration:stream=codec_type,codec_name,width,height",
            "-of",
            "json",
            str(file_path),
        ]
        res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, timeout=15)
        if res.returncode != 0:
            err_lines = [ln.strip() for ln in (res.stderr or "").splitlines() if ln.strip()]
            err_msg = err_lines[-1] if err_lines else f"ffprobe exit {res.returncode}"
            return {"duration": 0.0, "signature": "invalid", "size": size, "valid": False, "error": err_msg[:200]}
        data = json.loads(res.stdout or "{}")
        streams = data.get("streams") or []
        has_media = any(str(st.get("codec_type") or "").lower() in {"video", "audio"} for st in streams)
        if not has_media:
            return {"duration": 0.0, "signature": "invalid", "size": size, "valid": False, "error": "no_media_streams"}
        duration = float((data.get("format") or {}).get("duration") or 0.0)
        if duration <= 0.0 and size < 512 * 1024 and not _file_has_media_packets(file_path):
            return {"duration": 0.0, "signature": "invalid", "size": size, "valid": False, "error": "no_media_packets"}
        if duration <= 0.0:
            duration = fallback_dur
        sig_parts = []
        for st in streams:
            c = str(st.get("codec_name") or "")
            w = st.get("width")
            h = st.get("height")
            sig_parts.append(f"{c}:{w}x{h}" if w and h else c)
        signature = "|".join(sig_parts) or "default"
        return {"duration": duration, "signature": signature, "size": size, "valid": True, "streams": streams}
    except Exception as exc:
        return {"duration": 0.0, "signature": "invalid", "size": size, "valid": False, "error": str(exc)[:200]}


def _run_ffmpeg_checked(cmd: list[str], step_label: str = "FFmpeg") -> None:
    """Run ffmpeg and raise a concise RuntimeError with real stderr on failure."""
    res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    if res.returncode != 0:
        err_lines = [ln.strip() for ln in (res.stderr or "").splitlines() if ln.strip()]
        tail = " | ".join(err_lines[-3:]) if err_lines else f"exit code {res.returncode}"
        raise RuntimeError(f"{step_label} thất bại ({tail[:240]})")


def _run_ffmpeg_with_progress(
    cmd: list[str],
    step_label: str = "FFmpeg",
    *,
    base_label: str = "",
    output_path: Path | None = None,
    total_duration_sec: float = 0.0,
    total_input_bytes: int = 0,
    frac_start: float = 0.08,
    frac_end: float = 0.98,
    part_current: int = 0,
    part_total: int = 0,
    has_faststart: bool = False,
) -> None:
    """
    Execute FFmpeg while streaming real-time progress (-progress pipe:1) + faststart heartbeat
    when a merge_progress_callback is active; falls back to _run_ffmpeg_checked otherwise.
    """
    if _MERGE_PROGRESS_CTX.get() is None or len(cmd) < 3:
        _run_ffmpeg_checked(cmd, step_label)
        return

    prog_cmd = [*cmd[:-1], "-progress", "pipe:1", "-nostats", cmd[-1]]
    display_base = base_label or step_label
    start_t = time.monotonic()
    state_lock = threading.Lock()
    state = {
        "out_sec": 0.0,
        "out_bytes": 0,
        "speed_x": 0.0,
        "last_emit": 0.0,
        "mux_finished": False,
        "done": False,
    }
    stderr_lines: list[str] = []

    def build_and_emit(force: bool = False) -> None:
        now = time.monotonic()
        with state_lock:
            if state["done"] and not force:
                return
            if not force and (now - state["last_emit"] < 1.8):
                return
            state["last_emit"] = now
            out_sec = float(state["out_sec"])
            out_b = int(state["out_bytes"])
            speed_x = float(state["speed_x"])
            mux_done = bool(state["mux_finished"])

        if output_path is not None:
            try:
                if output_path.is_file():
                    out_b = max(out_b, output_path.stat().st_size)
            except OSError:
                pass

        elapsed = max(0.2, now - start_t)
        speed_bps = out_b / elapsed if out_b > 0 else 0.0

        ratio = 0.0
        if total_duration_sec > 1.0 and out_sec > 0.0:
            ratio = min(1.0, out_sec / total_duration_sec)
        elif total_input_bytes > 0 and out_b > 0:
            ratio = min(0.98, out_b / total_input_bytes)

        in_faststart = has_faststart and (mux_done or (total_duration_sec > 5.0 and ratio >= 0.985 and elapsed > 3.0))
        if in_faststart:
            frac = frac_start + (frac_end - frac_start) * 0.96
            lbl = f"Đang tối ưu chỉ mục MP4 faststart (bước cuối FFmpeg • đã chạy {format_eta_vi(elapsed)})"
        else:
            mux_cap = 0.93 if has_faststart else 0.99
            frac = frac_start + (frac_end - frac_start) * min(mux_cap, ratio * mux_cap)
            meta_bits: list[str] = []
            if ratio > 0.01:
                meta_bits.append(f"{min(99, int(round(ratio * 100)))}%")
            if speed_x > 0.05:
                meta_bits.append(f"{speed_x:.1f}x")
            eta_sec = 0.0
            if total_duration_sec > 1.0 and out_sec > 0.5 and speed_x > 0.05:
                eta_sec = max(0.0, (total_duration_sec - out_sec) / speed_x)
                if has_faststart and total_input_bytes > 200 * 1024 * 1024:
                    eta_sec += min(45.0, (total_input_bytes / (1024**3)) * 8.0)
            elif ratio >= 0.05 and elapsed >= 2.0:
                eta_sec = max(0.0, (elapsed / ratio) - elapsed)
            if eta_sec >= 1.0:
                meta_bits.append(f"còn ~{format_eta_vi(eta_sec)}")
            else:
                meta_bits.append(f"đã chạy {format_eta_vi(elapsed)}")
            suffix = f" ({' • '.join(meta_bits)})" if meta_bits else ""
            lbl = f"{display_base}{suffix}"

        _emit_merge_progress(
            frac,
            lbl,
            out_bytes=out_b,
            total_bytes=max(total_input_bytes, out_b),
            part_current=part_current,
            part_total=part_total,
            speed_bps=speed_bps,
        )

    proc = subprocess.Popen(
        prog_cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        bufsize=1,
    )

    def _drain_stderr() -> None:
        if proc.stderr is None:
            return
        try:
            for ln in proc.stderr:
                s = ln.strip()
                if s:
                    stderr_lines.append(s)
                    if len(stderr_lines) > 80:
                        del stderr_lines[:40]
        except Exception:
            pass

    def _heartbeat_loop() -> None:
        while proc.poll() is None:
            time.sleep(2.2)
            with state_lock:
                if state["done"]:
                    return
                since = time.monotonic() - state["last_emit"]
                if state["out_sec"] > 0 and total_duration_sec > 5.0 and state["out_sec"] >= total_duration_sec * 0.985:
                    state["mux_finished"] = True
            if since >= 2.0:
                build_and_emit(force=True)

    t_err = threading.Thread(target=_drain_stderr, daemon=True)
    t_hb = threading.Thread(target=_heartbeat_loop, daemon=True)
    t_err.start()
    t_hb.start()

    build_and_emit(force=True)
    try:
        if proc.stdout is not None:
            for raw_line in proc.stdout:
                line = raw_line.strip()
                if not line or "=" not in line:
                    continue
                k, v = line.split("=", 1)
                k = k.strip()
                v = v.strip()
                if k in ("out_time_us", "out_time_ms"):
                    try:
                        val_us = int(v)
                        if val_us > 0:
                            with state_lock:
                                state["out_sec"] = max(state["out_sec"], val_us / 1_000_000.0)
                    except ValueError:
                        pass
                elif k == "total_size":
                    try:
                        sz = int(v)
                        if sz > 0:
                            with state_lock:
                                state["out_bytes"] = max(state["out_bytes"], sz)
                    except ValueError:
                        pass
                elif k == "speed":
                    v_clean = v.rstrip("xX ").strip()
                    try:
                        sx = float(v_clean)
                        if sx > 0:
                            with state_lock:
                                state["speed_x"] = sx
                    except ValueError:
                        pass
                elif k == "progress":
                    if v == "end":
                        with state_lock:
                            state["mux_finished"] = True
                        build_and_emit(force=True)
                    else:
                        build_and_emit(force=False)
        rc = proc.wait()
    finally:
        with state_lock:
            state["done"] = True
        t_err.join(timeout=2.0)

    if rc != 0:
        tail = " | ".join(stderr_lines[-3:]) if stderr_lines else f"exit code {rc}"
        raise RuntimeError(f"{step_label} thất bại ({tail[:240]})")


def _probe_stream_details(file_path: Path) -> dict[str, Any]:
    """Probe resolution, codec profile/level/SPS-PPS, audio presence, duration and readability in a single ffprobe pass."""
    if shutil.which("ffprobe") and file_path.is_file():
        spec = probe_detailed_stream_spec(file_path)
        if spec.get("valid") or spec.get("error"):
            return spec
    info = probe_media_info(file_path)
    has_audio = False
    has_video = False
    video_codec = ""
    audio_codec = ""
    width = 0
    height = 0
    for st in info.get("streams") or []:
        ctype = str(st.get("codec_type") or "").lower()
        cname = str(st.get("codec_name") or "").lower()
        if ctype == "video":
            has_video = True
            if cname and not video_codec:
                video_codec = cname
            w = int(st.get("width") or 0)
            h = int(st.get("height") or 0)
            if w > 0 and h > 0:
                width = max(width, w)
                height = max(height, h)
        elif ctype == "audio":
            has_audio = True
            if cname and not audio_codec:
                audio_codec = cname
    info["has_video"] = has_video
    info["has_audio"] = has_audio
    info["video_codec"] = video_codec
    info["audio_codec"] = audio_codec
    info["width"] = width
    info["height"] = height
    info["readable"] = bool(info.get("valid", True)) and (
        not shutil.which("ffprobe") or has_video or has_audio
    )
    return info


def _ffmpeg_can_open_media(file_path: Path) -> tuple[bool, str]:
    """Confirm whether ffmpeg can demux at least one packet from a damaged container."""
    if not shutil.which("ffmpeg"):
        return True, ""
    try:
        res = subprocess.run(
            [
                "ffmpeg",
                "-y",
                "-loglevel",
                "error",
                "-err_detect",
                "ignore_err",
                "-fflags",
                "+genpts+discardcorrupt",
                "-i",
                str(file_path),
                "-t",
                "0.5",
                "-c",
                "copy",
                "-f",
                "null",
                "-",
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            timeout=15,
        )
        if res.returncode == 0:
            return True, ""
        lines = [ln.strip() for ln in (res.stderr or "").splitlines() if ln.strip()]
        return False, (lines[-1] if lines else f"exit code {res.returncode}")[:200]
    except Exception as exc:
        return False, str(exc)[:200]


def _filter_readable_media_files_with_details(valid: list[Path]) -> tuple[list[Path], list[dict[str, Any]]]:
    """
    Validate candidate part files in parallel before running FFmpeg concat and return probed stream details.
    Unreadable/corrupt stubs (e.g. EBML-header-only End of file) are skipped when at
    least one healthy part exists, preventing a single dead stub from aborting the
    entire multi-part merge. If all parts are unreadable, raise a clear error.
    """
    if not shutil.which("ffprobe"):
        return valid, []

    total_candidates = len(valid)
    total_in_bytes = sum((p.stat().st_size for p in valid if p.is_file()), 0)

    def _probe_one_candidate(p: Path) -> tuple[bool, dict[str, Any], str]:
        details = _probe_stream_details(p)
        if details.get("readable"):
            return True, details, ""
        ok_open, open_err = _ffmpeg_can_open_media(p)
        if ok_open:
            return True, details, ""
        reason = str(details.get("error") or open_err or "Error opening input")
        return False, details, reason

    ordered_results: list[tuple[bool, dict[str, Any], str] | None] = [None] * total_candidates
    if total_candidates <= 2:
        for i, p in enumerate(valid):
            _emit_merge_progress(
                0.08 * ((i + 1) / max(1, total_candidates)),
                f"Đang kiểm tra tính toàn vẹn part {i + 1}/{total_candidates}...",
                out_bytes=0,
                total_bytes=total_in_bytes,
                part_current=i + 1,
                part_total=total_candidates,
            )
            ordered_results[i] = _probe_one_candidate(p)
    else:
        max_workers = min(8, total_candidates, max(2, (os.cpu_count() or 2) * 2))
        done_cnt = 0
        last_probe_emit = 0.0
        _emit_merge_progress(
            0.01,
            f"Đang kiểm tra song song {total_candidates} file part...",
            out_bytes=0,
            total_bytes=total_in_bytes,
            part_current=0,
            part_total=total_candidates,
        )
        with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as pool:
            fut_to_idx = {pool.submit(_probe_one_candidate, p): i for i, p in enumerate(valid)}
            for fut in concurrent.futures.as_completed(fut_to_idx):
                i = fut_to_idx[fut]
                ordered_results[i] = fut.result()
                done_cnt += 1
                now_p = time.monotonic()
                if done_cnt == total_candidates or (now_p - last_probe_emit >= 1.2):
                    last_probe_emit = now_p
                    _emit_merge_progress(
                        0.08 * (done_cnt / total_candidates),
                        f"Đang kiểm tra tính toàn vẹn part ({done_cnt}/{total_candidates})...",
                        out_bytes=0,
                        total_bytes=total_in_bytes,
                        part_current=done_cnt,
                        part_total=total_candidates,
                    )

    readable: list[Path] = []
    readable_details: list[dict[str, Any]] = []
    bad: list[tuple[Path, str]] = []
    for p, res in zip(valid, ordered_results):
        if res is None:
            continue
        is_ok, details, reason = res
        if is_ok:
            readable.append(p)
            readable_details.append(details)
        else:
            bad.append((p, reason))

    if bad and not readable:
        first_p, first_reason = bad[0]
        label = first_p.name if len(bad) == 1 else f"{first_p.name} (+{len(bad) - 1} file khác)"
        raise RuntimeError(f"File đầu vào bị hỏng hoặc không đọc được ({label}: {first_reason})")

    for bad_p, reason in bad:
        _record_skipped_part(bad_p, reason)

    return readable, readable_details


def _filter_readable_media_files(valid: list[Path]) -> list[Path]:
    readable, _ = _filter_readable_media_files_with_details(valid)
    return readable


def _has_heterogeneous_video_streams(details: list[dict[str, Any]]) -> bool:
    """Return True when video resolution, codec, profile/level, pix_fmt, or SPS/PPS extradata changed across parts."""
    vid_details = [
        d
        for d in details
        if d.get("has_video") and int(d.get("width") or 0) > 0 and int(d.get("height") or 0) > 0
    ]
    if len(vid_details) <= 1:
        return False
    base = vid_details[0]
    for other in vid_details[1:]:
        compat, _ = video_specs_compatible(base, other)
        if not compat:
            return True
    return False


def _has_heterogeneous_audio_presence(details: list[dict[str, Any]]) -> bool:
    """Return True when some parts have audio and other parts lack an audio stream (e.g. muted mic / silent intro)."""
    if len(details) <= 1:
        return False
    audio_presence = {bool(d.get("has_audio")) for d in details if d.get("readable")}
    return len(audio_presence) > 1


def _has_heterogeneous_mp4_streams(details: list[dict[str, Any]]) -> bool:
    """Detect if parts have mixed video resolutions/codecs or mixed audio presence."""
    return _has_heterogeneous_video_streams(details) or _has_heterogeneous_audio_presence(details)


def _backfill_missing_audio_parts_in_place(
    valid_paths: list[Path],
    details: list[dict[str, Any]],
    scratch_dir: Path,
) -> list[Path]:
    """
    Fast zero-reencode optimization when video resolution/codec is identical across all parts
    and only a subset of parts lack an audio track: inject a silent AAC track with `-c:v copy`
    ONLY into the silent parts (~0.3s/part) while leaving all healthy parts untouched on disk!
    """
    scratch_dir.mkdir(parents=True, exist_ok=True)
    patched_paths: list[Path] = []
    silent_indices = [i for i, d in enumerate(details) if not d.get("has_audio", True)]
    done_silent = 0
    for idx, (src_p, d) in enumerate(zip(valid_paths, details)):
        if d.get("has_audio", True):
            patched_paths.append(src_p)
            continue
        done_silent += 1
        ext = src_p.suffix if src_p.suffix.lower() in {".mkv", ".ts", ".mp4"} else ".mkv"
        fixed_p = scratch_dir / f"audfix_{idx:03d}{ext}"
        _emit_merge_progress(
            0.08 + 0.06 * (done_silent / max(1, len(silent_indices))),
            f"Đang chèn kênh âm thanh tĩnh cho part {idx + 1}/{len(valid_paths)} (giữ nguyên video gốc)...",
            out_bytes=0,
            total_bytes=sum((int(x.get("size") or 0) for x in details), 0),
            part_current=idx + 1,
            part_total=len(valid_paths),
        )
        cmd = [
            "ffmpeg",
            "-y",
            "-loglevel",
            "error",
            "-err_detect",
            "ignore_err",
            "-fflags",
            "+genpts+discardcorrupt",
            "-i",
            str(src_p),
            "-f",
            "lavfi",
            "-i",
            "anullsrc=channel_layout=stereo:sample_rate=48000",
            "-map",
            "0:v:0",
            "-map",
            "1:a:0",
            "-c:v",
            "copy",
            "-c:a",
            "aac",
            "-b:a",
            "128k",
            "-shortest",
            str(fixed_p),
        ]
        _run_ffmpeg_checked(cmd, f"Bổ sung audio part {idx + 1}")
        patched_paths.append(fixed_p if (fixed_p.is_file() and fixed_p.stat().st_size > 0) else src_p)
    return patched_paths


def _select_dominant_video_resolution(
    details: list[dict[str, Any]],
    valid_paths: list[Path],
) -> tuple[int, int]:
    """
    Pick the dominant `(width, height)` weighted by total duration (fallback: size)
    so 1-2 outlier parts never force the main body to upscale or re-encode unnecessarily.
    """
    weight_by_dim: dict[tuple[int, int], float] = {}
    for d in details:
        w = int(d.get("width") or 0)
        h = int(d.get("height") or 0)
        if w <= 0 or h <= 0:
            continue
        dur = float(d.get("duration") or 0.0)
        sz_mb = float(d.get("size") or 0) / (1024.0 * 1024.0)
        weight_by_dim[(w, h)] = weight_by_dim.get((w, h), 0.0) + max(dur, sz_mb, 1.0)

    if weight_by_dim:
        best_w, best_h = max(weight_by_dim.items(), key=lambda kv: (kv[1], kv[0][0] * kv[0][1]))[0]
    else:
        best_w = max((int(d.get("width") or 0) for d in details), default=0)
        best_h = max((int(d.get("height") or 0) for d in details), default=0)

    if len(valid_paths) == 1 and details:
        mid_w, mid_h = _probe_mid_decoded_frame_resolution(valid_paths[0], float(details[0].get("duration") or 0.0))
        if mid_w * mid_h > best_w * best_h:
            best_w, best_h = mid_w, mid_h

    target_w = max(2, (best_w // 2) * 2) if best_w > 0 else 1280
    target_h = max(2, (best_h // 2) * 2) if best_h > 0 else 720
    # Cap at 1920x1080 on CPU Colab to avoid OOM/timeout during emergency normalization
    if target_w > 1920 or target_h > 1080:
        scale_ratio = min(1920 / target_w, 1080 / target_h)
        target_w = max(2, (int(target_w * scale_ratio) // 2) * 2)
        target_h = max(2, (int(target_h * scale_ratio) // 2) * 2)
    return target_w, target_h


def _can_stream_copy_video_to_ts(d: dict[str, Any], target_w: int, target_h: int) -> bool:
    """
    Return True when a part's video stream already matches `(target_w, target_h)` H.264 yuv420p
    and can be remuxed losslessly into MPEG-TS (`-c:v copy -bsf:v h264_mp4toannexb`) in ~0.1s
    instead of spending minutes CPU-encoding with libx264!
    """
    if not d.get("readable", True) or not d.get("has_video", False):
        return False
    vcodec = str(d.get("video_codec") or "").lower()
    if vcodec != "h264":
        return False
    w = int(d.get("width") or 0)
    h = int(d.get("height") or 0)
    if w != target_w or h != target_h:
        return False
    pfmt = str(d.get("pix_fmt") or "").strip().lower()
    if pfmt and pfmt not in {"yuv420p", "yuvj420p"}:
        return False
    return True


def _normalize_parts_and_concat_mp4(
    valid_paths: list[Path],
    output_path: Path,
    preprobed_details: list[dict[str, Any]] | None = None,
    *,
    force_reencode_video: bool = False,
) -> Path:
    """
    Tier 4 fallback when direct concat cannot run (e.g. resolution/SPS/codec switch mid-stream
    or corrupt timestamps/packets):
      - Parts already matching the dominant H.264 `(target_w, target_h)` yuv420p stream are
        remuxed losslessly with `-c:v copy` (+ `h264_mp4toannexb` for MP4/MKV -> TS in-band SPS/PPS)
        instead of re-encoding all parts on CPU!
      - Only mismatched/corrupt parts are re-encoded with `libx264 -preset ultrafast`, then
        concatenated losslessly into `+faststart` MP4.
    """
    details = preprobed_details if (preprobed_details and len(preprobed_details) == len(valid_paths)) else [
        _probe_stream_details(p) for p in valid_paths
    ]
    total_in_bytes = sum((int(d.get("size") or 0) for d in details), 0)
    target_w, target_h = _select_dominant_video_resolution(details, valid_paths)

    norm_dir = output_path.parent / f".norm_{output_path.stem}"
    norm_dir.mkdir(parents=True, exist_ok=True)
    ts_parts: list[Path] = []
    concat_ts_list = output_path.parent / f".concat_norm_{output_path.stem}.txt"

    try:
        vf_expr = (
            f"scale={target_w}:{target_h}:force_original_aspect_ratio=decrease,"
            f"pad={target_w}:{target_h}:(ow-iw)/2:(oh-ih)/2,setsar=1,format=yuv420p"
        )
        failed_errors: list[str] = []
        n_parts = max(1, len(valid_paths))
        acc_ts_bytes = 0
        for idx, (src_p, d) in enumerate(zip(valid_paths, details), start=1):
            if len(valid_paths) > 1 and not d.get("readable", True):
                _record_skipped_part(src_p, str(d.get("error") or "unreadable_stream"))
                continue
            if len(valid_paths) > 1 and shutil.which("ffprobe") and not d.get("has_video", False):
                _record_skipped_part(src_p, "no_video_stream")
                continue
            ts_out = norm_dir / f"norm_{idx:03d}.ts"
            has_audio = bool(d.get("has_audio", True))
            has_video = bool(d.get("has_video", True))

            can_copy_video = (not force_reencode_video) and _can_stream_copy_video_to_ts(d, target_w, target_h)
            is_ts_src = src_p.suffix.lower() == ".ts"
            audio_already_uniform = (
                has_audio
                and str(d.get("audio_codec") or "").lower() == "aac"
                and int(d.get("sample_rate") or 0) == 48000
                and int(d.get("channels") or 0) == 2
            )

            def _build_part_cmd(*, copy_video: bool) -> list[str]:
                c = [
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
                    str(src_p),
                ]
                if not has_audio:
                    c.extend(["-f", "lavfi", "-i", "anullsrc=channel_layout=stereo:sample_rate=48000"])
                if copy_video:
                    c.extend(["-c:v", "copy"])
                    if not is_ts_src:
                        c.extend(["-bsf:v", "h264_mp4toannexb"])
                else:
                    c.extend([
                        "-vf",
                        vf_expr,
                        "-r",
                        "30",
                        "-c:v",
                        "libx264",
                        "-preset",
                        "ultrafast",
                        "-crf",
                        "22",
                        "-g",
                        "60",
                    ])
                if audio_already_uniform and copy_video:
                    c.extend(["-c:a", "copy"])
                else:
                    c.extend(["-c:a", "aac", "-b:a", "160k", "-ar", "48000", "-ac", "2"])
                if not has_audio:
                    c.extend(["-map", "0:v:0", "-map", "1:a:0", "-shortest"])
                elif has_video:
                    c.extend(["-map", "0:v:0", "-map", "0:a:0"])
                c.extend(["-f", "mpegts", str(ts_out)])
                return c

            p_frac_start = 0.08 + 0.80 * ((idx - 1) / n_parts)
            p_frac_end = 0.08 + 0.80 * (idx / n_parts)
            try:
                if can_copy_video:
                    try:
                        _run_ffmpeg_with_progress(
                            _build_part_cmd(copy_video=True),
                            f"Đồng bộ luồng part {idx}/{len(valid_paths)} ({src_p.name})",
                            base_label=f"Đang đồng bộ luồng (giữ nguyên video gốc) part {idx}/{len(valid_paths)} ({target_w}x{target_h})",
                            output_path=ts_out,
                            total_duration_sec=float(d.get("duration") or 0.0),
                            total_input_bytes=int(d.get("size") or total_in_bytes),
                            frac_start=p_frac_start,
                            frac_end=p_frac_end,
                            part_current=idx,
                            part_total=len(valid_paths),
                            has_faststart=False,
                        )
                    except Exception:
                        ts_out.unlink(missing_ok=True)
                        with _CPU_ENCODE_SEM:
                            _run_ffmpeg_with_progress(
                                _build_part_cmd(copy_video=False),
                                f"Chuẩn hóa part {idx}/{len(valid_paths)} ({src_p.name})",
                                base_label=f"Đang đồng bộ độ phân giải part {idx}/{len(valid_paths)} ({target_w}x{target_h})",
                                output_path=ts_out,
                                total_duration_sec=float(d.get("duration") or 0.0),
                                total_input_bytes=int(d.get("size") or total_in_bytes),
                                frac_start=p_frac_start,
                                frac_end=p_frac_end,
                                part_current=idx,
                                part_total=len(valid_paths),
                                has_faststart=False,
                            )
                else:
                    with _CPU_ENCODE_SEM:
                        _run_ffmpeg_with_progress(
                            _build_part_cmd(copy_video=False),
                            f"Chuẩn hóa part {idx}/{len(valid_paths)} ({src_p.name})",
                            base_label=f"Đang đồng bộ độ phân giải part {idx}/{len(valid_paths)} ({target_w}x{target_h})",
                            output_path=ts_out,
                            total_duration_sec=float(d.get("duration") or 0.0),
                            total_input_bytes=int(d.get("size") or total_in_bytes),
                            frac_start=p_frac_start,
                            frac_end=p_frac_end,
                            part_current=idx,
                            part_total=len(valid_paths),
                            has_faststart=False,
                        )
            except Exception as part_exc:
                ts_out.unlink(missing_ok=True)
                if len(valid_paths) == 1:
                    raise
                failed_errors.append(str(part_exc))
                _record_skipped_part(src_p, str(part_exc))
                continue
            if ts_out.is_file() and ts_out.stat().st_size > 0:
                ts_parts.append(ts_out)
                acc_ts_bytes += ts_out.stat().st_size

        if not ts_parts:
            if failed_errors:
                raise RuntimeError(failed_errors[0])
            raise RuntimeError("Không chuẩn hóa được part nào hợp lệ để ghép MP4.")

        lines = [f"file '{p.resolve().as_posix().replace(chr(39), chr(39) + chr(92) + chr(39) + chr(39))}'" for p in ts_parts]
        concat_ts_list.write_text("\n".join(lines), encoding="utf-8")
        final_cmd = [
            "ffmpeg",
            "-y",
            "-loglevel",
            "error",
            "-threads",
            "1",
            "-f",
            "concat",
            "-safe",
            "0",
            "-i",
            str(concat_ts_list),
            "-c",
            "copy",
            "-bsf:a",
            "aac_adtstoasc",
            "-movflags",
            "+faststart",
            str(output_path),
        ]
        total_dur = sum((float(d.get("duration") or 0.0) for d in details), 0.0)
        _run_ffmpeg_with_progress(
            final_cmd,
            "Ghép MP4 sau chuẩn hóa",
            base_label=f"Đang đóng gói MP4 hoàn chỉnh ({len(ts_parts)} phần)",
            output_path=output_path,
            total_duration_sec=total_dur,
            total_input_bytes=acc_ts_bytes or total_in_bytes,
            frac_start=0.88,
            frac_end=0.99,
            part_current=len(ts_parts),
            part_total=len(valid_paths),
            has_faststart=True,
        )
        if not output_path.is_file() or output_path.stat().st_size == 0:
            raise RuntimeError("FFmpeg tạo file MP4 sau chuẩn hóa bị rỗng.")
        return output_path
    finally:
        concat_ts_list.unlink(missing_ok=True)
        shutil.rmtree(norm_dir, ignore_errors=True)


def get_last_mp4_sanity_report() -> Mp4SanityReport | None:
    return _LAST_SANITY_REPORT_CTX.get()


def _enforce_post_merge_mp4_sanity(
    output_path: Path,
    *,
    source_paths: list[Path],
    source_details: list[dict[str, Any]],
    auto_repair: bool = True,
    allow_normalize_fallback: bool = True,
) -> Mp4SanityReport:
    """
    Layer 3: Post-Merge Sanity Check (< 0.5s via ffprobe).
      1. Container header resolution MUST match mid-stream decoded frame resolution.
      2. ~30 consecutive decoded frames in mid-stream MUST have strictly increasing `pts_time` (`pts[i] > pts[i-1]`).
      3. If `ctts` B-frame PTS is inverted, losslessly rebuild `ctts` from H.264 slice `pic_order_cnt_lsb` (POC)
         and re-verify; if header resolution mismatches (or POC rebuild cannot fix), normalize cleanly when allowed,
         or raise Mp4SanityCheckError so broken rubber-banding MP4 files are NEVER silently produced.
    """
    report = verify_mp4_sanity(output_path)
    _LAST_SANITY_REPORT_CTX.set(report)
    if report.ok:
        return report

    if not auto_repair:
        raise Mp4SanityCheckError(report.error or "Post-merge MP4 sanity check failed")

    did_patch_header = False
    # Attempt 1a: Losslessly patch stale `tkhd` / `avc1` / `avcC` MP4 headers from in-band H.264 SPS/PPS
    header_matches_frame = (
        report.header_width == report.frame_width and report.header_height == report.frame_height
    ) or (report.frame_width == 0 and report.frame_height == 0)
    if not header_matches_frame and output_path.suffix.lower() in {".mp4", ".m4v", ".mov"}:
        _emit_merge_progress(0.982, "Đang đồng bộ MP4 Header (tkhd/avc1/avcC) theo luồng H.264 gốc...")
        if patch_mp4_video_header_from_inband_sps(output_path):
            did_patch_header = True
            report = verify_mp4_sanity(output_path)
            report.repaired_header = True
            _LAST_SANITY_REPORT_CTX.set(report)
            if report.ok:
                return report
            header_matches_frame = (
                report.header_width == report.frame_width and report.header_height == report.frame_height
            ) or (report.frame_width == 0 and report.frame_height == 0)

    # Attempt 1b: Lossless H.264 POC -> MP4 `ctts` table rebuild when header resolution matches frame resolution
    if report.pts_inversions > 0 and header_matches_frame:
        _emit_merge_progress(0.985, "Đang phục hồi bảng timestamp B-frame (ctts/POC)...")
        if rebuild_mp4_ctts_from_h264_poc(output_path):
            rechecked = verify_mp4_sanity(output_path)
            rechecked.repaired_ctts = True
            rechecked.repaired_header = did_patch_header
            _LAST_SANITY_REPORT_CTX.set(rechecked)
            if rechecked.ok:
                return rechecked
            report = rechecked

    # Attempt 2: Full uniform normalization fallback if allowed and sources are available
    if allow_normalize_fallback and source_paths:
        output_path.unlink(missing_ok=True)
        _normalize_parts_and_concat_mp4(
            source_paths,
            output_path,
            preprobed_details=source_details,
            force_reencode_video=True,
        )
        norm_report = verify_mp4_sanity(output_path)
        _LAST_SANITY_REPORT_CTX.set(norm_report)
        if norm_report.ok:
            return norm_report
        report = norm_report

    output_path.unlink(missing_ok=True)
    raise Mp4SanityCheckError(report.error or "MP4 không vượt qua kiểm tra hậu kiểm (ctts/PTS hoặc resolution header bị lỗi).")


def concat_media_files(
    input_paths: list[Path],
    output_path: Path,
    *,
    intro_store: IntroFingerprintStore | None = None,
    video_id: str = "",
) -> Path:
    """Concatenate media files losslessly with ffmpeg -c copy after filtering leading intro bumpers."""
    valid = [p for p in input_paths if p.is_file() and p.stat().st_size > 0]
    if not valid:
        raise RuntimeError("Không có file hợp lệ để ghép.")
    valid, valid_details = _filter_readable_media_files_with_details(valid)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    intro_scratch = output_path.parent / f".intro_guard_{output_path.stem}"
    concat_list = output_path.parent / f".concat_{output_path.stem}.txt"
    try:
        if len(valid) > 1 and valid_details:
            ctx_pair = _INTRO_GUARD_CTX.get()
            eff_store = intro_store or (ctx_pair[0] if ctx_pair else None)
            eff_vid = video_id or (ctx_pair[1] if ctx_pair else "") or output_path.stem
            filt = filter_intro_and_align_parts(
                valid,
                valid_details,
                scratch_dir=intro_scratch,
                video_id=eff_vid,
                intro_store=eff_store,
            )
            for dp in filt.dropped_intro_parts:
                _record_skipped_part(Path(dp["path"]), dp["reason"])
            if filt.kept_paths:
                valid = filt.kept_paths
                valid_details = filt.kept_specs

        if len(valid) == 1:
            if valid[0].resolve() != output_path.resolve():
                if valid[0].parent.resolve() == output_path.parent.resolve() and valid[0].parent != intro_scratch:
                    shutil.move(str(valid[0]), str(output_path))
                else:
                    shutil.copy2(str(valid[0]), str(output_path))
            return output_path

        if not shutil.which("ffmpeg"):
            raise RuntimeError("Không tìm thấy ffmpeg trên hệ thống.")

        lines = []
        for p in valid:
            escaped = p.resolve().as_posix().replace("'", "'\\''")
            lines.append(f"file '{escaped}'")
        concat_list.write_text("\n".join(lines), encoding="utf-8")

        cmd = [
            "ffmpeg",
            "-y",
            "-loglevel",
            "error",
            "-threads",
            "1",
            "-f",
            "concat",
            "-safe",
            "0",
            "-i",
            str(concat_list),
            "-avoid_negative_ts",
            "make_zero",
            "-c",
            "copy",
            str(output_path),
        ]
        try:
            _run_ffmpeg_checked(cmd, "FFmpeg concat")
        except Exception:
            # Never pass +igndts on -c copy: +igndts destroys B-pyramid DTS/PTS (ctts) relationships!
            retry_cmd = [
                "ffmpeg",
                "-y",
                "-loglevel",
                "error",
                "-threads",
                "1",
                "-err_detect",
                "ignore_err",
                "-fflags",
                "+discardcorrupt",
                "-f",
                "concat",
                "-safe",
                "0",
                "-i",
                str(concat_list),
                "-avoid_negative_ts",
                "make_zero",
                "-c",
                "copy",
                str(output_path),
            ]
            _run_ffmpeg_checked(retry_cmd, "FFmpeg concat")
        if not output_path.is_file() or output_path.stat().st_size == 0:
            raise RuntimeError("FFmpeg concat tạo ra file rỗng.")
        return output_path
    finally:
        concat_list.unlink(missing_ok=True)
        shutil.rmtree(intro_scratch, ignore_errors=True)


async def async_concat_media_files(
    input_paths: list[Path],
    output_path: Path,
    *,
    intro_store: IntroFingerprintStore | None = None,
    video_id: str = "",
) -> Path:
    return await asyncio.to_thread(
        concat_media_files,
        input_paths,
        output_path,
        intro_store=intro_store,
        video_id=video_id,
    )


def _split_parts_by_video_spec(
    paths: list[Path],
    details: list[dict[str, Any]],
) -> list[tuple[list[Path], list[dict[str, Any]]]]:
    """Group contiguous parts sharing compatible video resolution & SPS/PPS for lossless split mode."""
    groups: list[tuple[list[Path], list[dict[str, Any]]]] = []
    for p, d in zip(paths, details):
        if not groups:
            groups.append(([p], [d]))
            continue
        compat, _ = video_specs_compatible(groups[-1][1][-1], d)
        if compat:
            groups[-1][0].append(p)
            groups[-1][1].append(d)
        else:
            groups.append(([p], [d]))
    return groups


def concat_to_mp4(
    input_paths: list[Path],
    output_path: Path,
    *,
    intro_store: IntroFingerprintStore | None = None,
    video_id: str = "",
    auto_repair_sanity: bool = True,
    mid_stream_policy: str = "normalize",
) -> Path:
    """
    3-Layer Safe Lossless Concat & Remux to +faststart MP4:
      - Layer 1: Fingerprint Blacklist/Auto-learn + Probe Mismatch Gate + Surgical In-band Intro Strip
      - Layer 2: Uniform SPS/PPS & Resolution Gate, IDR Keyframe & Audio 0.000s Alignment, Container-to-Container
                 remux (NEVER raw `-f h264` and NEVER `+igndts`), preserving B-pyramid `ctts` (PTS) 100% intact
      - Layer 3: Fast (<0.5s) Post-Merge Sanity Check on MP4 header vs mid-frame resolution & ~30 decoded frame PTS
                 monotonicity, with automatic H.264 POC `ctts` rebuild recovery
    """
    valid = [p for p in input_paths if p.is_file() and p.stat().st_size > 0]
    if not valid:
        raise RuntimeError("Không có file hợp lệ để ghép MP4.")
    if not shutil.which("ffmpeg"):
        raise RuntimeError("Không tìm thấy ffmpeg trên hệ thống.")
    valid, valid_details = _filter_readable_media_files_with_details(valid)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    audfix_dir = output_path.parent / f".audfix_{output_path.stem}"
    intro_scratch_dir = output_path.parent / f".intro_guard_{output_path.stem}"
    concat_list = output_path.parent / f".concat_{output_path.stem}.txt"

    try:
        # Layer 1 + Layer 2 IDR/Audio Alignment
        ctx_pair = _INTRO_GUARD_CTX.get()
        eff_store = intro_store or (ctx_pair[0] if ctx_pair else None)
        eff_vid = video_id or (ctx_pair[1] if ctx_pair else "") or output_path.stem
        if valid_details:
            filt = filter_intro_and_align_parts(
                valid,
                valid_details,
                scratch_dir=intro_scratch_dir,
                video_id=eff_vid,
                intro_store=eff_store,
            )
            for dp in filt.dropped_intro_parts:
                _record_skipped_part(Path(dp["path"]), dp["reason"])
            if filt.dropped_intro_parts:
                _emit_merge_progress(
                    0.085,
                    f"Đã tự động lọc bỏ {len(filt.dropped_intro_parts)} part intro khác chuẩn ở đầu...",
                )
            if filt.kept_paths:
                valid = filt.kept_paths
                valid_details = filt.kept_specs

        total_dur = sum((float(d.get("duration") or 0.0) for d in valid_details), 0.0)
        total_in_bytes = sum((int(d.get("size") or 0) for d in valid_details), 0) or sum(
            (p.stat().st_size for p in valid if p.is_file()), 0
        )

        # Layer 2: Handle genuine mid-stream resolution / SPS-PPS switch (never blind `-c copy` into 1 MP4!)
        if _has_heterogeneous_video_streams(valid_details):
            if str(mid_stream_policy or "normalize").strip().lower() == "split":
                spec_groups = _split_parts_by_video_spec(valid, valid_details)
                produced: list[Path] = []
                for g_idx, (g_paths, _g_specs) in enumerate(spec_groups, start=1):
                    target_out = (
                        output_path
                        if g_idx == 1
                        else output_path.with_name(f"{output_path.stem}_seg{g_idx:02d}{output_path.suffix}")
                    )
                    concat_to_mp4(
                        g_paths,
                        target_out,
                        intro_store=intro_store,
                        video_id=f"{video_id or output_path.stem}_seg{g_idx:02d}",
                        auto_repair_sanity=auto_repair_sanity,
                        mid_stream_policy="normalize",
                    )
                    produced.append(target_out)
                return produced[0]

            _normalize_parts_and_concat_mp4(valid, output_path, preprobed_details=valid_details)
            _enforce_post_merge_mp4_sanity(
                output_path,
                source_paths=valid,
                source_details=valid_details,
                auto_repair=auto_repair_sanity,
                allow_normalize_fallback=False,
            )
            return output_path

        concat_inputs = valid
        part_label = (
            f"Đang ghép {len(valid)} phần sang MP4"
            if len(valid) > 1
            else f"Đang chuyển sang MP4 ({output_path.name})"
        )

        if _has_heterogeneous_audio_presence(valid_details):
            try:
                concat_inputs = _backfill_missing_audio_parts_in_place(valid, valid_details, audfix_dir)
            except Exception:
                _normalize_parts_and_concat_mp4(valid, output_path, preprobed_details=valid_details)
                _enforce_post_merge_mp4_sanity(
                    output_path,
                    source_paths=valid,
                    source_details=valid_details,
                    auto_repair=auto_repair_sanity,
                    allow_normalize_fallback=False,
                )
                return output_path

        lines = []
        for p in concat_inputs:
            escaped = p.resolve().as_posix().replace("'", "'\\''")
            lines.append(f"file '{escaped}'")
        concat_list.write_text("\n".join(lines), encoding="utf-8")

        has_ts_input = any(p.suffix.lower() == ".ts" for p in concat_inputs)
        base_cmd = [
            "ffmpeg",
            "-y",
            "-loglevel",
            "error",
            "-threads",
            "0",
            "-f",
            "concat",
            "-safe",
            "0",
            "-i",
            str(concat_list),
            "-map",
            "0:v:0?",
            "-map",
            "0:a:0?",
            "-avoid_negative_ts",
            "make_zero",
            "-c",
            "copy",
            *(["-bsf:a", "aac_adtstoasc"] if has_ts_input else []),
            "-movflags",
            "+faststart",
            str(output_path),
        ]
        try:
            _run_ffmpeg_with_progress(
                base_cmd,
                "FFmpeg concat MP4",
                base_label=part_label,
                output_path=output_path,
                total_duration_sec=total_dur,
                total_input_bytes=total_in_bytes,
                frac_start=0.08,
                frac_end=0.98,
                part_current=len(valid),
                part_total=len(valid),
                has_faststart=True,
            )
        except Exception:
            output_path.unlink(missing_ok=True)
            # Layer 2 Guard: NEVER use +igndts or raw -f h264 here — preserve B-pyramid PTS/DTS offsets!
            retry_cmd = [
                "ffmpeg",
                "-y",
                "-loglevel",
                "error",
                "-threads",
                "1",
                "-err_detect",
                "ignore_err",
                "-fflags",
                "+discardcorrupt",
                "-f",
                "concat",
                "-safe",
                "0",
                "-i",
                str(concat_list),
                "-map",
                "0:v:0?",
                "-map",
                "0:a:0?",
                "-avoid_negative_ts",
                "make_zero",
                "-c",
                "copy",
                "-bsf:a",
                "aac_adtstoasc",
                "-movflags",
                "+faststart",
                str(output_path),
            ]
            try:
                _run_ffmpeg_with_progress(
                    retry_cmd,
                    "FFmpeg concat MP4 (remux)",
                    base_label=f"{part_label} (lọc gói lỗi, giữ nguyên B-frame PTS)",
                    output_path=output_path,
                    total_duration_sec=total_dur,
                    total_input_bytes=total_in_bytes,
                    frac_start=0.08,
                    frac_end=0.98,
                    part_current=len(valid),
                    part_total=len(valid),
                    has_faststart=True,
                )
            except Exception:
                output_path.unlink(missing_ok=True)
                # Tier 3: keep lossless video (-c:v copy, preserving B-pyramid PTS) and re-encode incompatible audio to AAC
                audio_compat_cmd = [
                    "ffmpeg",
                    "-y",
                    "-loglevel",
                    "error",
                    "-threads",
                    "2",
                    "-err_detect",
                    "ignore_err",
                    "-fflags",
                    "+discardcorrupt",
                    "-f",
                    "concat",
                    "-safe",
                    "0",
                    "-i",
                    str(concat_list),
                    "-map",
                    "0:v:0?",
                    "-map",
                    "0:a:0?",
                    "-avoid_negative_ts",
                    "make_zero",
                    "-c:v",
                    "copy",
                    "-c:a",
                    "aac",
                    "-b:a",
                    "160k",
                    "-movflags",
                    "+faststart",
                    str(output_path),
                ]
                try:
                    _run_ffmpeg_with_progress(
                        audio_compat_cmd,
                        "FFmpeg concat MP4 (AAC)",
                        base_label=f"{part_label} (đồng bộ âm thanh AAC)",
                        output_path=output_path,
                        total_duration_sec=total_dur,
                        total_input_bytes=total_in_bytes,
                        frac_start=0.08,
                        frac_end=0.98,
                        part_current=len(valid),
                        part_total=len(valid),
                        has_faststart=True,
                    )
                except Exception:
                    output_path.unlink(missing_ok=True)
                    _normalize_parts_and_concat_mp4(valid, output_path, preprobed_details=valid_details)

        if not output_path.is_file() or output_path.stat().st_size == 0:
            raise RuntimeError("FFmpeg tạo ra file MP4 rỗng.")

        # Layer 3: Automatic Post-Merge Sanity Check (<0.5s) + H.264 POC `ctts` recovery
        _enforce_post_merge_mp4_sanity(
            output_path,
            source_paths=valid,
            source_details=valid_details,
            auto_repair=auto_repair_sanity,
            allow_normalize_fallback=True,
        )
        return output_path
    finally:
        concat_list.unlink(missing_ok=True)
        shutil.rmtree(audfix_dir, ignore_errors=True)
        shutil.rmtree(intro_scratch_dir, ignore_errors=True)


async def async_concat_to_mp4(
    input_paths: list[Path],
    output_path: Path,
    *,
    intro_store: IntroFingerprintStore | None = None,
    video_id: str = "",
    auto_repair_sanity: bool = True,
    mid_stream_policy: str = "normalize",
) -> Path:
    return await asyncio.to_thread(
        concat_to_mp4,
        input_paths,
        output_path,
        intro_store=intro_store,
        video_id=video_id,
        auto_repair_sanity=auto_repair_sanity,
        mid_stream_policy=mid_stream_policy,
    )


@dataclass
class PendingFragment:
    path: Path
    duration: float
    size: int
    signature: str


def _parse_sig_pixels(sig: str) -> int:
    for token in str(sig or "").split("|"):
        if ":" in token and "x" in token:
            dims = token.split(":", 1)[1]
            parts = dims.split("x", 1)
            if len(parts) == 2 and parts[0].isdigit() and parts[1].isdigit():
                return int(parts[0]) * int(parts[1])
    return 0


class PartCoalescer:
    """
    Buffer các mảnh vỡ quá ngắn (< min_part_seconds, ví dụ do rớt mạng sau 20s)
    và ghép cùng mảnh kế tiếp có cùng codec/resolution thành 1 part hoàn chỉnh
    trước khi upload lên Drive.
    """

    def __init__(
        self,
        min_part_seconds: int = MIN_PART_SECONDS,
        target_part_seconds: int = 1800,
        *,
        drop_leading_intro: bool = False,
        max_intro_seconds: float = DEFAULT_MAX_INTRO_SECONDS,
        on_intro_dropped: Callable[[PendingFragment, str], None] | None = None,
    ) -> None:
        self.min_part_seconds = max(10, int(min_part_seconds))
        self.target_part_seconds = max(self.min_part_seconds, int(target_part_seconds))
        self.drop_leading_intro = bool(drop_leading_intro)
        self.max_intro_seconds = float(max_intro_seconds)
        self.on_intro_dropped = on_intro_dropped
        self.pending: list[PendingFragment] = []
        self._emitted_group_count: int = 0

    @property
    def pending_duration(self) -> float:
        return sum(f.duration for f in self.pending)

    @property
    def current_signature(self) -> str:
        return self.pending[-1].signature if self.pending else ""

    def push_fragment(self, frag: PendingFragment) -> list[list[PendingFragment]]:
        """
        Adds a closed raw segment file.
        Returns a list of fragment-groups that are ready to be merged & uploaded.
        """
        ready_groups: list[list[PendingFragment]] = []

        # Signature mismatch (e.g. model switched 1080p -> 720p, OR leading 480p intro -> 1080p main stream):
        if self.pending and frag.signature and self.current_signature and frag.signature != self.current_signature:
            prev_px = _parse_sig_pixels(self.current_signature)
            next_px = _parse_sig_pixels(frag.signature)
            is_leading_lowres_bumper = (
                self.drop_leading_intro
                and self._emitted_group_count == 0
                and self.pending_duration <= self.max_intro_seconds + 5.0
                and (
                    (prev_px > 0 and next_px > prev_px)
                    or (frag.duration >= max(self.min_part_seconds * 0.5, self.max_intro_seconds))
                )
            )
            if is_leading_lowres_bumper:
                dropped_frags = self.pending
                self.pending = []
                if self.on_intro_dropped is not None:
                    for df in dropped_frags:
                        try:
                            self.on_intro_dropped(df, f"leading_stream_mismatch({df.signature}->{frag.signature})")
                        except Exception:
                            pass
            else:
                ready_groups.append(self.pending)
                self._emitted_group_count += 1
                self.pending = []

        self.pending.append(frag)

        # If combined duration meets min_part_seconds AND either:
        # - this fragment itself is normal-length (>= min_part_seconds) and total >= min_part_seconds
        # - or combined buffer reached target_part_seconds
        if self.pending_duration >= self.min_part_seconds and (
            frag.duration >= self.min_part_seconds or self.pending_duration >= self.target_part_seconds
        ):
            ready_groups.append(self.pending)
            self._emitted_group_count += 1
            self.pending = []

        return ready_groups

    def flush_all(self) -> list[PendingFragment]:
        if not self.pending:
            return []
        group = self.pending
        self.pending = []
        return group
