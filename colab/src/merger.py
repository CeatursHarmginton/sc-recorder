from __future__ import annotations

import asyncio
import json
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .config import MIN_PART_SECONDS, SAFETY_DISK_FREE_BYTES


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


def probe_media_info(file_path: Path) -> dict[str, Any]:
    """Probe duration, codec, and resolution using ffprobe if installed."""
    if not file_path.is_file():
        return {"duration": 0.0, "signature": "unknown", "size": 0}
    size = file_path.stat().st_size
    fallback_dur = round(max(1.0, size / (250 * 1024)), 2) if size > 0 else 0.0
    if not shutil.which("ffprobe"):
        return {"duration": fallback_dur, "signature": "default", "size": size}
    try:
        cmd = [
            "ffprobe",
            "-v",
            "error",
            "-show_entries",
            "format=duration:stream=codec_name,width,height",
            "-of",
            "json",
            str(file_path),
        ]
        out = subprocess.check_output(cmd, text=True, timeout=15)
        data = json.loads(out or "{}")
        duration = float((data.get("format") or {}).get("duration") or 0.0)
        if duration <= 0.0 and size > 0:
            duration = fallback_dur
        streams = data.get("streams") or []
        sig_parts = []
        for st in streams:
            c = str(st.get("codec_name") or "")
            w = st.get("width")
            h = st.get("height")
            sig_parts.append(f"{c}:{w}x{h}" if w and h else c)
        signature = "|".join(sig_parts) or "default"
        return {"duration": duration, "signature": signature, "size": size}
    except Exception:
        return {"duration": fallback_dur, "signature": "default", "size": size}


def concat_media_files(input_paths: list[Path], output_path: Path) -> Path:
    """Concatenate media files losslessly with ffmpeg -c copy (or rename if single file)."""
    valid = [p for p in input_paths if p.is_file() and p.stat().st_size > 0]
    if not valid:
        raise RuntimeError("Không có file hợp lệ để ghép.")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if len(valid) == 1:
        if valid[0].resolve() != output_path.resolve():
            if valid[0].parent.resolve() == output_path.parent.resolve():
                shutil.move(str(valid[0]), str(output_path))
            else:
                shutil.copy2(str(valid[0]), str(output_path))
        return output_path

    if not shutil.which("ffmpeg"):
        raise RuntimeError("Không tìm thấy ffmpeg trên hệ thống.")

    concat_list = output_path.parent / f".concat_{output_path.stem}.txt"
    lines = []
    for p in valid:
        escaped = p.resolve().as_posix().replace("'", "'\\''")
        lines.append(f"file '{escaped}'")
    concat_list.write_text("\n".join(lines), encoding="utf-8")

    try:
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
            "-c",
            "copy",
            str(output_path),
        ]
        subprocess.check_call(cmd)
        if not output_path.is_file() or output_path.stat().st_size == 0:
            raise RuntimeError("FFmpeg concat tạo ra file rỗng.")
        return output_path
    finally:
        concat_list.unlink(missing_ok=True)


async def async_concat_media_files(input_paths: list[Path], output_path: Path) -> Path:
    return await asyncio.to_thread(concat_media_files, input_paths, output_path)


def concat_to_mp4(input_paths: list[Path], output_path: Path) -> Path:
    """Losslessly concatenate and remux MKV/TS parts into a faststart MP4 file."""
    valid = [p for p in input_paths if p.is_file() and p.stat().st_size > 0]
    if not valid:
        raise RuntimeError("Không có file hợp lệ để ghép MP4.")
    if not shutil.which("ffmpeg"):
        raise RuntimeError("Không tìm thấy ffmpeg trên hệ thống.")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    concat_list = output_path.parent / f".concat_{output_path.stem}.txt"
    lines = []
    for p in valid:
        escaped = p.resolve().as_posix().replace("'", "'\\''")
        lines.append(f"file '{escaped}'")
    concat_list.write_text("\n".join(lines), encoding="utf-8")

    try:
        base_cmd = [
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
            "-c",
            "copy",
            "-movflags",
            "+faststart",
            str(output_path),
        ]
        try:
            subprocess.check_call(base_cmd)
        except subprocess.CalledProcessError:
            retry_cmd = [
                "ffmpeg",
                "-y",
                "-loglevel",
                "error",
                "-threads",
                "1",
                "-fflags",
                "+genpts+igndts",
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
                "-bsf:a",
                "aac_adtstoasc",
                "-movflags",
                "+faststart",
                str(output_path),
            ]
            try:
                subprocess.check_call(retry_cmd)
            except subprocess.CalledProcessError:
                # Tier 3: keep 100% lossless video (-c:v copy) and convert audio to AAC if audio codec blocked MP4 muxing
                audio_compat_cmd = [
                    "ffmpeg",
                    "-y",
                    "-loglevel",
                    "error",
                    "-threads",
                    "2",
                    "-fflags",
                    "+genpts",
                    "-f",
                    "concat",
                    "-safe",
                    "0",
                    "-i",
                    str(concat_list),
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
                subprocess.check_call(audio_compat_cmd)
        if not output_path.is_file() or output_path.stat().st_size == 0:
            raise RuntimeError("FFmpeg tạo ra file MP4 rỗng.")
        return output_path
    finally:
        concat_list.unlink(missing_ok=True)


async def async_concat_to_mp4(input_paths: list[Path], output_path: Path) -> Path:
    return await asyncio.to_thread(concat_to_mp4, input_paths, output_path)


@dataclass
class PendingFragment:
    path: Path
    duration: float
    size: int
    signature: str


class PartCoalescer:
    """
    Buffer các mảnh vỡ quá ngắn (< min_part_seconds, ví dụ do rớt mạng sau 20s)
    và ghép cùng mảnh kế tiếp có cùng codec/resolution thành 1 part hoàn chỉnh
    trước khi upload lên Drive.
    """

    def __init__(self, min_part_seconds: int = MIN_PART_SECONDS, target_part_seconds: int = 1800) -> None:
        self.min_part_seconds = max(10, int(min_part_seconds))
        self.target_part_seconds = max(self.min_part_seconds, int(target_part_seconds))
        self.pending: list[PendingFragment] = []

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

        # Signature mismatch (e.g. model switched 1080p -> 720p): flush previous buffer first
        if self.pending and frag.signature and self.current_signature and frag.signature != self.current_signature:
            ready_groups.append(self.pending)
            self.pending = []

        self.pending.append(frag)

        # If combined duration meets min_part_seconds AND either:
        # - this fragment itself is normal-length (>= min_part_seconds) and total >= min_part_seconds
        # - or combined buffer reached target_part_seconds
        if self.pending_duration >= self.min_part_seconds and (
            frag.duration >= self.min_part_seconds or self.pending_duration >= self.target_part_seconds
        ):
            ready_groups.append(self.pending)
            self.pending = []

        return ready_groups

    def flush_all(self) -> list[PendingFragment]:
        if not self.pending:
            return []
        group = self.pending
        self.pending = []
        return group
