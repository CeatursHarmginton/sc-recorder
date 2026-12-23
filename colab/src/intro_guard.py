from __future__ import annotations

import argparse
import hashlib
import json
import mmap
import os
import re
import shutil
import struct
import subprocess
import sys
import tempfile
import threading
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any
from urllib.parse import urljoin, urlsplit

from .config import BASE_DIR

DEFAULT_MAX_INTRO_SECONDS = 30.0
DEFAULT_INTRO_SCAN_WINDOW_SECONDS = 35.0

_SUSPICIOUS_INTRO_PATH_RE = re.compile(
    r"/(?:cpa|intro|bumper|promo|advert|preroll|pre-roll|jingle|splash|stub)(?:/|_|-|\.)",
    re.IGNORECASE,
)
_HEX_LINE_RE = re.compile(r"^[0-9a-fA-F]{8}:\s+((?:[0-9a-fA-F]{2,4}\s*)+)")


class Mp4SanityCheckError(RuntimeError):
    """Raised when merged MP4 fails post-merge header resolution or B-frame PTS/ctts monotonicity checks."""


@dataclass
class PlaylistSegmentItem:
    index: int
    uri: str
    resolved_url: str
    duration: float
    cluster_index: int
    map_uri: str = ""
    host: str = ""
    dir_prefix: str = ""


@dataclass
class PlaylistIntroAnalysis:
    is_media_playlist: bool
    has_intro: bool
    only_intro_present: bool = False
    reason: str = ""
    intro_segment_count: int = 0
    intro_duration: float = 0.0
    main_segment_count: int = 0
    main_duration: float = 0.0
    recommended_live_start_index: int | None = None
    intro_segments: list[PlaylistSegmentItem] = field(default_factory=list)
    clean_segments: list[PlaylistSegmentItem] = field(default_factory=list)


@dataclass
class SegmentFingerprint:
    file_sha256: str
    content_fingerprint: str
    idr_sps_key: str
    video_codec: str
    width: int
    height: int
    profile: str
    level: int
    pix_fmt: str
    sps_hex: str
    pps_hex: str
    first_idr_hash: str
    duration: float
    duration_bucket: float
    has_audio: bool
    audio_sig: str


@dataclass
class Mp4SanityReport:
    ok: bool
    header_width: int = 0
    header_height: int = 0
    frame_width: int = 0
    frame_height: int = 0
    checked_frames: int = 0
    pts_inversions: int = 0
    first_inversion: tuple[float, float] | None = None
    sample_pts: list[float] = field(default_factory=list)
    repaired_ctts: bool = False
    repaired_header: bool = False
    elapsed_ms: float = 0.0
    error: str = ""


def _url_host_and_dir(url_or_uri: str) -> tuple[str, str]:
    try:
        sp = urlsplit(url_or_uri)
        host = (sp.hostname or "").lower()
        path = sp.path or ""
        parts = [seg for seg in path.split("/") if seg]
        dir_prefix = "/".join(parts[:-1]) if len(parts) > 1 else ""
        return host, dir_prefix
    except Exception:
        return "", ""


def analyze_hls_playlist_for_intro(
    playlist_text: str,
    playlist_url: str = "",
    *,
    max_intro_seconds: float = DEFAULT_MAX_INTRO_SECONDS,
) -> PlaylistIntroAnalysis:
    """
    Layer 1.1: Inspect an HLS .m3u8 media playlist for leading bumper/intro clusters.
    Detects:
      - #EXT-X-DISCONTINUITY separating a short leading cluster (<= max_intro_seconds) or mismatched domain/path
      - #EXT-X-MAP (fMP4 init segment) change after a short leading cluster
      - Suspicious bumper/advert path patterns (/cpa/, /intro/, /bumper/, /promo/, etc.) or host/path mismatch
    """
    txt = str(playlist_text or "")
    if "#EXTM3U" not in txt or "#EXT-X-STREAM-INF" in txt:
        return PlaylistIntroAnalysis(is_media_playlist=False, has_intro=False)

    segments: list[PlaylistSegmentItem] = []
    cluster_idx = 0
    current_map_uri = ""
    seen_segment_in_current_cluster = False
    pending_dur = 0.0
    has_explicit_discontinuity = False
    has_map_change = False

    for raw_line in txt.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        if line.startswith("#EXT-X-DISCONTINUITY"):
            if not line.startswith("#EXT-X-DISCONTINUITY-SEQUENCE"):
                has_explicit_discontinuity = True
                if seen_segment_in_current_cluster:
                    cluster_idx += 1
                    seen_segment_in_current_cluster = False
            continue
        if line.startswith("#EXT-X-MAP:"):
            m_uri = re.search(r'URI="([^"]+)"', line)
            new_map = m_uri.group(1).strip() if m_uri else line
            if playlist_url and new_map and not new_map.startswith(("http://", "https://")):
                new_map = urljoin(playlist_url, new_map)
            if current_map_uri and new_map != current_map_uri and seen_segment_in_current_cluster:
                has_map_change = True
                cluster_idx += 1
                seen_segment_in_current_cluster = False
            current_map_uri = new_map
            continue
        if line.startswith("#EXTINF:"):
            dur_str = line[len("#EXTINF:") :].split(",", 1)[0].strip()
            try:
                pending_dur = max(0.0, float(dur_str))
            except ValueError:
                pending_dur = 0.0
            continue
        if line.startswith("#"):
            continue

        resolved = urljoin(playlist_url, line) if (playlist_url and not line.startswith(("http://", "https://"))) else line
        host, dir_prefix = _url_host_and_dir(resolved)
        segments.append(
            PlaylistSegmentItem(
                index=len(segments),
                uri=line,
                resolved_url=resolved,
                duration=pending_dur if pending_dur > 0 else 2.0,
                cluster_index=cluster_idx,
                map_uri=current_map_uri,
                host=host,
                dir_prefix=dir_prefix,
            )
        )
        seen_segment_in_current_cluster = True
        pending_dur = 0.0

    if not segments:
        return PlaylistIntroAnalysis(is_media_playlist=True, has_intro=False)

    # Group segments by cluster_index
    clusters: dict[int, list[PlaylistSegmentItem]] = {}
    for seg in segments:
        clusters.setdefault(seg.cluster_index, []).append(seg)

    ordered_cluster_ids = sorted(clusters.keys())

    # Check if playlist ONLY contains suspicious advert/intro segments right now
    all_suspicious = all(
        bool(_SUSPICIOUS_INTRO_PATH_RE.search(s.resolved_url) or _SUSPICIOUS_INTRO_PATH_RE.search(s.map_uri))
        for s in segments
    )
    total_dur = sum(s.duration for s in segments)
    if all_suspicious and total_dur <= max_intro_seconds + 5.0:
        return PlaylistIntroAnalysis(
            is_media_playlist=True,
            has_intro=True,
            only_intro_present=True,
            reason="only_suspicious_intro_segments",
            intro_segment_count=len(segments),
            intro_duration=round(total_dur, 3),
            main_segment_count=0,
            main_duration=0.0,
            intro_segments=list(segments),
            clean_segments=[],
        )

    # Multi-cluster analysis (discontinuity or #EXT-X-MAP change)
    if len(ordered_cluster_ids) >= 2:
        main_cid = ordered_cluster_ids[-1]
        main_cluster = clusters[main_cid]
        main_hosts = {s.host for s in main_cluster if s.host}
        main_dirs = {s.dir_prefix for s in main_cluster if s.dir_prefix}

        leading_intro: list[PlaylistSegmentItem] = []
        acc_dur = 0.0
        reasons: list[str] = []
        for cid in ordered_cluster_ids[:-1]:
            c_segs = clusters[cid]
            c_dur = sum(s.duration for s in c_segs)
            c_hosts = {s.host for s in c_segs if s.host}
            c_dirs = {s.dir_prefix for s in c_segs if s.dir_prefix}
            c_suspicious = any(
                _SUSPICIOUS_INTRO_PATH_RE.search(s.resolved_url) or _SUSPICIOUS_INTRO_PATH_RE.search(s.map_uri)
                for s in c_segs
            )
            host_diff = bool(c_hosts and main_hosts and c_hosts.isdisjoint(main_hosts))
            dir_diff = bool(c_dirs and main_dirs and c_dirs.isdisjoint(main_dirs))
            map_diff = bool(c_segs[0].map_uri and main_cluster[0].map_uri and c_segs[0].map_uri != main_cluster[0].map_uri)

            if (acc_dur + c_dur) <= max_intro_seconds or c_suspicious or host_diff or (dir_diff and c_dur <= max_intro_seconds * 2):
                leading_intro.extend(c_segs)
                acc_dur += c_dur
                if c_suspicious:
                    reasons.append("suspicious_intro_path")
                if has_explicit_discontinuity:
                    reasons.append("discontinuity_short_bumper")
                if has_map_change or map_diff:
                    reasons.append("ext_x_map_change")
                if host_diff or dir_diff:
                    reasons.append("domain_or_path_mismatch")
            else:
                break

        if leading_intro and len(leading_intro) < len(segments):
            clean = segments[len(leading_intro) :]
            clean_dur = sum(s.duration for s in clean)
            reason_str = "+".join(dict.fromkeys(reasons)) or "discontinuity_short_bumper"
            return PlaylistIntroAnalysis(
                is_media_playlist=True,
                has_intro=True,
                only_intro_present=False,
                reason=reason_str,
                intro_segment_count=len(leading_intro),
                intro_duration=round(acc_dur, 3),
                main_segment_count=len(clean),
                main_duration=round(clean_dur, 3),
                recommended_live_start_index=-len(clean),
                intro_segments=leading_intro,
                clean_segments=clean,
            )

    # Even without an explicit #EXT-X-DISCONTINUITY tag, check if leading <= max_intro_seconds segments
    # come from a different domain/directory or match suspicious intro paths compared to the tail
    tail_seg = segments[-1]
    leading_mismatch: list[PlaylistSegmentItem] = []
    acc_m_dur = 0.0
    for seg in segments[:-1]:
        is_susp = bool(_SUSPICIOUS_INTRO_PATH_RE.search(seg.resolved_url) or _SUSPICIOUS_INTRO_PATH_RE.search(seg.map_uri))
        host_mismatch = bool(seg.host and tail_seg.host and seg.host != tail_seg.host)
        dir_mismatch = bool(seg.dir_prefix and tail_seg.dir_prefix and seg.dir_prefix != tail_seg.dir_prefix)
        if (is_susp or host_mismatch or dir_mismatch) and (acc_m_dur + seg.duration) <= max_intro_seconds:
            leading_mismatch.append(seg)
            acc_m_dur += seg.duration
        else:
            break

    if leading_mismatch and len(leading_mismatch) < len(segments):
        clean = segments[len(leading_mismatch) :]
        return PlaylistIntroAnalysis(
            is_media_playlist=True,
            has_intro=True,
            only_intro_present=False,
            reason="domain_or_path_mismatch",
            intro_segment_count=len(leading_mismatch),
            intro_duration=round(acc_m_dur, 3),
            main_segment_count=len(clean),
            main_duration=round(sum(s.duration for s in clean), 3),
            recommended_live_start_index=-len(clean),
            intro_segments=leading_mismatch,
            clean_segments=clean,
        )

    return PlaylistIntroAnalysis(
        is_media_playlist=True,
        has_intro=False,
        main_segment_count=len(segments),
        main_duration=round(total_dur, 3),
        clean_segments=segments,
    )


def parse_ffprobe_hex_dump(dump: str) -> bytes:
    """Parse `ffprobe -show_data` hex dump into raw bytes without touching the right-hand ASCII preview column."""
    if not dump:
        return b""
    chunks: list[bytes] = []
    for raw_ln in dump.splitlines():
        s = raw_ln.strip()
        if len(s) < 12 or s[8] != ":":
            continue
        if not all(c in "0123456789abcdefABCDEF" for c in s[:8]):
            continue
        # ffprobe formats each 16-byte row as `00000000: xxxx xxxx ... xxxx  <16-char ASCII>`
        hex_col = s[9:50].split("  ", 1)[0]
        hex_part = re.sub(r"\s+", "", hex_col)
        if not hex_part or len(hex_part) % 2 != 0:
            continue
        try:
            chunks.append(bytes.fromhex(hex_part))
        except ValueError:
            continue
    return b"".join(chunks)


def _split_annexb_nals(data: bytes) -> list[bytes]:
    nals: list[bytes] = []
    n = len(data)
    i = 0
    starts: list[tuple[int, int]] = []
    while i < n - 3:
        if data[i] == 0 and data[i + 1] == 0:
            if data[i + 2] == 1:
                starts.append((i, i + 3))
                i += 3
                continue
            if i + 3 < n and data[i + 2] == 0 and data[i + 3] == 1:
                starts.append((i, i + 4))
                i += 4
                continue
        i += 1
    for idx, (_sc_pos, payload_start) in enumerate(starts):
        payload_end = starts[idx + 1][0] if idx + 1 < len(starts) else n
        nal = data[payload_start:payload_end].rstrip(b"\x00")
        if nal:
            nals.append(nal)
    return nals


def extract_h264_sps_pps(extradata: bytes) -> tuple[bytes, bytes]:
    """
    Extract canonical H.264 (SPS_bytes, PPS_bytes) from either ISO avcC extradata (MKV/MP4/fMP4)
    or Annex-B startcode extradata (MPEG-TS), normalizing away container framing differences.
    """
    if not extradata or len(extradata) < 6:
        return b"", b""

    sps_list: list[bytes] = []
    pps_list: list[bytes] = []

    # 1. ISO BMFF avcC box payload: configurationVersion == 1
    if extradata[0] == 1 and len(extradata) >= 7:
        try:
            pos = 5
            num_sps = extradata[pos] & 0x1F
            pos += 1
            for _ in range(num_sps):
                if pos + 2 > len(extradata):
                    break
                slen = struct.unpack(">H", extradata[pos : pos + 2])[0]
                pos += 2
                if pos + slen <= len(extradata) and slen > 0:
                    sps_list.append(extradata[pos : pos + slen].rstrip(b"\x00"))
                pos += slen
            if pos < len(extradata):
                num_pps = extradata[pos]
                pos += 1
                for _ in range(num_pps):
                    if pos + 2 > len(extradata):
                        break
                    plen = struct.unpack(">H", extradata[pos : pos + 2])[0]
                    pos += 2
                    if pos + plen <= len(extradata) and plen > 0:
                        pps_list.append(extradata[pos : pos + plen].rstrip(b"\x00"))
                    pos += plen
        except Exception:
            pass

    # 2. Annex-B startcode format (00 00 01 / 00 00 00 01)
    if not sps_list and (extradata.startswith(b"\x00\x00\x01") or extradata.startswith(b"\x00\x00\x00\x01") or b"\x00\x00\x01" in extradata):
        for nal in _split_annexb_nals(extradata):
            nal_type = nal[0] & 0x1F
            if nal_type == 7:
                sps_list.append(nal)
            elif nal_type == 8:
                pps_list.append(nal)

    return (b"|".join(sps_list), b"|".join(pps_list))


def extract_h264_idr_nal_from_packet(pkt_data: bytes, nal_length_size: int = 4) -> bytes:
    """
    Extract raw NAL unit type 5 (IDR slice) payload from a video keyframe packet,
    supporting both Annex-B (.ts) and length-prefixed AVCC (.mkv/.mp4/.m4s).
    """
    if not pkt_data or len(pkt_data) < 5:
        return b""

    # Try length-prefixed AVCC first if it does not begin with Annex-B 00 00 01
    if not pkt_data.startswith(b"\x00\x00\x01"):
        # Note: a 4-byte length prefix < 16MB ALSO begins with 0x00, e.g. 0x00004a12!
        # Distinguish 00 00 00 01 Annex-B startcode (length == 1, which is never a valid H.264 NAL)
        if not pkt_data.startswith(b"\x00\x00\x00\x01"):
            pos = 0
            n = len(pkt_data)
            valid_avcc = True
            avcc_idr = b""
            while pos + nal_length_size <= n:
                nlen = int.from_bytes(pkt_data[pos : pos + nal_length_size], "big")
                pos += nal_length_size
                if nlen <= 0 or pos + nlen > n:
                    valid_avcc = False
                    break
                nal = pkt_data[pos : pos + nlen]
                pos += nlen
                if (nal[0] & 0x1F) == 5:
                    avcc_idr = nal.rstrip(b"\x00")
                    break
            if valid_avcc and avcc_idr:
                return avcc_idr

    # Annex-B scan
    for nal in _split_annexb_nals(pkt_data):
        if (nal[0] & 0x1F) == 5:
            return nal
    return b""


def _file_sha256(path: Path, max_bytes: int = 64 * 1024 * 1024) -> str:
    h = hashlib.sha256()
    read_total = 0
    with path.open("rb") as fh:
        while read_total < max_bytes:
            chunk = fh.read(min(1024 * 1024, max_bytes - read_total))
            if not chunk:
                break
            h.update(chunk)
            read_total += len(chunk)
    return h.hexdigest()


def probe_detailed_stream_spec(file_path: Path) -> dict[str, Any]:
    """
    Layer 1.3: Fast single-pass ffprobe extracting video & audio codec parameters,
    canonical H.264 SPS/PPS bytes, and leading packet keyframe/timestamp alignment.
    """
    if not file_path.is_file():
        return {"valid": False, "readable": False, "size": 0, "duration": 0.0, "error": "missing"}
    size = file_path.stat().st_size
    if size <= 0:
        return {"valid": False, "readable": False, "size": 0, "duration": 0.0, "error": "empty_file"}

    fallback_dur = round(max(1.0, size / (250 * 1024)), 2)
    if not shutil.which("ffprobe"):
        return {
            "valid": True,
            "readable": True,
            "size": size,
            "duration": fallback_dur,
            "signature": "default",
            "has_video": True,
            "has_audio": True,
            "video_codec": "h264",
            "audio_codec": "aac",
            "width": 0,
            "height": 0,
            "profile": "",
            "level": 0,
            "pix_fmt": "",
            "has_b_frames": 0,
            "sps_hex": "",
            "pps_hex": "",
            "sps_pps_id": "",
            "extradata_hash": "",
            "sample_rate": 0,
            "channels": 0,
            "first_video_pkt_is_keyframe": True,
            "first_video_pts": 0.0,
            "first_video_keyframe_pts": 0.0,
            "first_audio_pts": None,
        }

    try:
        cmd = [
            "ffprobe",
            "-v",
            "error",
            "-show_data",
            "-show_data_hash",
            "sha256",
            "-read_intervals",
            "%+#24",
            "-show_entries",
            (
                "format=duration:"
                "stream=index,codec_type,codec_name,profile,level,width,height,pix_fmt,has_b_frames,"
                "extradata,extradata_hash,sample_rate,channels:"
                "packet=stream_index,codec_type,flags,pts_time,dts_time"
            ),
            "-of",
            "json",
            str(file_path),
        ]
        res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, timeout=15)
        if res.returncode != 0:
            err_lines = [ln.strip() for ln in (res.stderr or "").splitlines() if ln.strip()]
            err_msg = err_lines[-1] if err_lines else f"ffprobe exit {res.returncode}"
            return {"valid": False, "readable": False, "size": size, "duration": 0.0, "signature": "invalid", "error": err_msg[:200]}

        data = json.loads(res.stdout or "{}")
        streams = data.get("streams") or []
        packets = data.get("packets") or []

        has_video = False
        has_audio = False
        video_idx: int | None = None
        audio_idx: int | None = None
        video_codec = ""
        audio_codec = ""
        width = 0
        height = 0
        profile = ""
        level = 0
        pix_fmt = ""
        has_b_frames = 0
        extradata_raw = b""
        extradata_hash = ""
        sample_rate = 0
        channels = 0
        sig_parts: list[str] = []

        for st in streams:
            ctype = str(st.get("codec_type") or "").lower()
            cname = str(st.get("codec_name") or "").lower()
            sidx = st.get("index")
            if ctype == "video":
                has_video = True
                w = int(st.get("width") or 0)
                h = int(st.get("height") or 0)
                if video_idx is None or (w * h > width * height):
                    video_idx = int(sidx) if sidx is not None else 0
                    video_codec = cname
                    if w > 0 and h > 0:
                        width, height = w, h
                    profile = str(st.get("profile") or "")
                    level = int(st.get("level") or 0)
                    pix_fmt = str(st.get("pix_fmt") or "")
                    has_b_frames = int(st.get("has_b_frames") or 0)
                    extradata_hash = str(st.get("extradata_hash") or "")
                    extradata_raw = parse_ffprobe_hex_dump(str(st.get("extradata") or ""))
                sig_parts.append(f"{cname}:{w}x{h}" if w and h else cname)
            elif ctype == "audio":
                has_audio = True
                if audio_idx is None:
                    audio_idx = int(sidx) if sidx is not None else 1
                    audio_codec = cname
                    sample_rate = int(st.get("sample_rate") or 0)
                    channels = int(st.get("channels") or 0)
                sig_parts.append(cname)

        if not has_video and not has_audio:
            return {"valid": False, "readable": False, "size": size, "duration": 0.0, "signature": "invalid", "error": "no_media_streams"}

        duration = float((data.get("format") or {}).get("duration") or 0.0)
        if duration <= 0.0 and size < 512 * 1024 and len(packets) == 0:
            return {"valid": False, "readable": False, "size": size, "duration": 0.0, "signature": "invalid", "error": "no_media_packets"}
        if duration <= 0.0:
            duration = fallback_dur

        sps_bytes, pps_bytes = extract_h264_sps_pps(extradata_raw) if video_codec == "h264" else (b"", b"")
        sps_hex = sps_bytes.hex()
        pps_hex = pps_bytes.hex()
        if sps_bytes or pps_bytes:
            sps_pps_id = hashlib.sha256(sps_bytes + b":" + pps_bytes).hexdigest()[:24]
        elif extradata_hash:
            sps_pps_id = extradata_hash.replace("SHA256:", "")[:24]
        else:
            sps_pps_id = ""

        first_video_pkt_seen = False
        first_video_pkt_is_keyframe = True
        first_video_pts: float | None = None
        first_video_keyframe_pts: float | None = None
        first_audio_pts: float | None = None

        for pkt in packets:
            p_ctype = str(pkt.get("codec_type") or "").lower()
            p_sidx = pkt.get("stream_index")
            is_vid = p_ctype == "video" or (not p_ctype and video_idx is not None and p_sidx == video_idx)
            is_aud = p_ctype == "audio" or (not p_ctype and audio_idx is not None and p_sidx == audio_idx)
            raw_ts = pkt.get("pts_time") if pkt.get("pts_time") is not None else pkt.get("dts_time")
            ts_val: float | None = None
            if raw_ts is not None:
                try:
                    ts_val = float(raw_ts)
                except (TypeError, ValueError):
                    ts_val = None
            flags = str(pkt.get("flags") or "")
            if is_vid:
                if not first_video_pkt_seen:
                    first_video_pkt_seen = True
                    first_video_pkt_is_keyframe = "K" in flags
                    first_video_pts = ts_val
                if "K" in flags and first_video_keyframe_pts is None:
                    first_video_keyframe_pts = ts_val
            elif is_aud and first_audio_pts is None and ts_val is not None:
                first_audio_pts = ts_val

        signature = "|".join(sig_parts) or "default"
        return {
            "valid": True,
            "readable": True,
            "size": size,
            "duration": duration,
            "signature": signature,
            "streams": streams,
            "has_video": has_video,
            "has_audio": has_audio,
            "video_codec": video_codec,
            "audio_codec": audio_codec,
            "width": width,
            "height": height,
            "profile": profile,
            "level": level,
            "pix_fmt": pix_fmt,
            "has_b_frames": has_b_frames,
            "sps_hex": sps_hex,
            "pps_hex": pps_hex,
            "sps_pps_id": sps_pps_id,
            "extradata_hash": extradata_hash,
            "sample_rate": sample_rate,
            "channels": channels,
            "first_video_pkt_is_keyframe": first_video_pkt_is_keyframe,
            "first_video_pts": first_video_pts,
            "first_video_keyframe_pts": first_video_keyframe_pts,
            "first_audio_pts": first_audio_pts,
        }
    except Exception as exc:
        return {"valid": False, "readable": False, "size": size, "duration": 0.0, "signature": "invalid", "error": str(exc)[:200]}


def _probe_first_idr_hash(file_path: Path, video_codec: str = "h264") -> tuple[str, str, str]:
    """
    Read the first video keyframe packet via ffprobe and compute a container-independent
    SHA-256 of the first IDR slice NAL unit (plus fallback SPS/PPS if container lacked extradata).
    """
    if not shutil.which("ffprobe") or not file_path.is_file():
        return "", "", ""
    try:
        res = subprocess.run(
            [
                "ffprobe",
                "-v",
                "error",
                "-select_streams",
                "v:0",
                "-read_intervals",
                "%+#5",
                "-show_data",
                "-show_data_hash",
                "sha256",
                "-show_entries",
                "packet=flags,data,data_hash",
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
            return "", "", ""
        pkts = (json.loads(res.stdout or "{}")).get("packets") or []
        for pkt in pkts:
            flags = str(pkt.get("flags") or "")
            if "K" not in flags and len(pkts) > 1:
                continue
            raw_pkt = parse_ffprobe_hex_dump(str(pkt.get("data") or ""))
            if video_codec == "h264" and raw_pkt:
                sps_b, pps_b = extract_h264_sps_pps(raw_pkt)
                idr_nal = extract_h264_idr_nal_from_packet(raw_pkt)
                if idr_nal:
                    return hashlib.sha256(idr_nal).hexdigest(), sps_b.hex(), pps_b.hex()
            pkt_hash = str(pkt.get("data_hash") or "").replace("SHA256:", "")
            if pkt_hash:
                return pkt_hash, "", ""
        return "", "", ""
    except Exception:
        return "", "", ""


def compute_segment_fingerprint(
    file_path: Path,
    preprobed_spec: dict[str, Any] | None = None,
) -> SegmentFingerprint | None:
    """
    Layer 1.2: Compute both raw file SHA-256 and container-agnostic stream fingerprint
    (SPS_bytes, PPS_bytes, width, height, duration_bucket, first_IDR_hash).
    """
    if not file_path.is_file() or file_path.stat().st_size <= 0:
        return None
    spec = preprobed_spec if (preprobed_spec and preprobed_spec.get("valid")) else probe_detailed_stream_spec(file_path)
    if not spec.get("valid"):
        return None

    f_sha = _file_sha256(file_path)
    v_codec = str(spec.get("video_codec") or "")
    w = int(spec.get("width") or 0)
    h = int(spec.get("height") or 0)
    prof = str(spec.get("profile") or "")
    lvl = int(spec.get("level") or 0)
    pfmt = str(spec.get("pix_fmt") or "")
    sps_hex = str(spec.get("sps_hex") or "")
    pps_hex = str(spec.get("pps_hex") or "")
    dur = float(spec.get("duration") or 0.0)
    # 0.5s bucket tolerates minor container muxer rounding (e.g. 12.00s in .ts vs 12.02s in .mkv)
    dur_bucket = round(dur * 2.0) / 2.0

    idr_hash, pkt_sps_hex, pkt_pps_hex = _probe_first_idr_hash(file_path, v_codec)
    if not sps_hex and pkt_sps_hex:
        sps_hex = pkt_sps_hex
    if not pps_hex and pkt_pps_hex:
        pps_hex = pkt_pps_hex

    has_aud = bool(spec.get("has_audio"))
    aud_sig = (
        f"{spec.get('audio_codec')}:{spec.get('sample_rate')}:{spec.get('channels')}"
        if has_aud
        else "silent"
    )

    content_raw = f"{v_codec}|{w}x{h}|{sps_hex}|{pps_hex}|dur:{dur_bucket:.1f}|idr:{idr_hash or f_sha}"
    content_fp = hashlib.sha256(content_raw.encode("utf-8")).hexdigest()

    idr_sps_key = ""
    if idr_hash and (sps_hex or w > 0):
        idr_sps_key = hashlib.sha256(
            f"{v_codec}|{w}x{h}|{sps_hex}|{pps_hex}|idr:{idr_hash}".encode("utf-8")
        ).hexdigest()

    return SegmentFingerprint(
        file_sha256=f_sha,
        content_fingerprint=content_fp,
        idr_sps_key=idr_sps_key,
        video_codec=v_codec,
        width=w,
        height=h,
        profile=prof,
        level=lvl,
        pix_fmt=pfmt,
        sps_hex=sps_hex,
        pps_hex=pps_hex,
        first_idr_hash=idr_hash,
        duration=dur,
        duration_bucket=dur_bucket,
        has_audio=has_aud,
        audio_sig=aud_sig,
    )


class IntroFingerprintStore:
    """
    Layer 1.2: Persistent cross-video intro fingerprint database (Auto-learn + Blacklist).
    - Immediately matches known intro segments by exact file SHA-256, content_fingerprint, or idr_sps_key.
    - Auto-learns when:
        (a) The same leading segment (<= max_intro_seconds) appears across >= 2 distinct videos/sessions, OR
        (b) A leading segment (<= max_intro_seconds) mismatches the main stream's resolution / SPS-PPS.
    """

    def __init__(
        self,
        db_path: Path | None = None,
        *,
        auto_blacklist_min_videos: int = 2,
        max_intro_seconds: float = DEFAULT_MAX_INTRO_SECONDS,
    ) -> None:
        self.db_path = Path(db_path) if db_path is not None else (BASE_DIR / "intro_fingerprints.json")
        self.auto_blacklist_min_videos = max(2, int(auto_blacklist_min_videos))
        self.max_intro_seconds = float(max_intro_seconds)
        self._lock = threading.RLock()
        self._entries: dict[str, dict[str, Any]] = {}
        self._sha256_index: dict[str, str] = {}
        self._idr_key_index: dict[str, str] = {}
        self._load()

    def _rebuild_indices(self) -> None:
        self._sha256_index.clear()
        self._idr_key_index.clear()
        for fp_key, item in self._entries.items():
            for sha in item.get("file_sha256_list") or []:
                if sha:
                    self._sha256_index[str(sha)] = fp_key
            idr_k = str(item.get("idr_sps_key") or "")
            if idr_k:
                self._idr_key_index[idr_k] = fp_key

    def _load(self) -> None:
        with self._lock:
            if not self.db_path.is_file():
                return
            try:
                raw = json.loads(self.db_path.read_text(encoding="utf-8"))
                entries = raw.get("entries")
                if isinstance(entries, dict):
                    self._entries = entries
                    self._rebuild_indices()
            except Exception:
                self._entries = {}

    def _save_locked(self) -> None:
        try:
            self.db_path.parent.mkdir(parents=True, exist_ok=True)
            payload = {"version": 1, "updatedAt": time.time(), "entries": self._entries}
            tmp = self.db_path.with_suffix(f".{os.getpid()}_{threading.get_ident()}.tmp")
            tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
            tmp.replace(self.db_path)
        except Exception:
            pass

    def _lookup_entry_key_locked(self, fp: SegmentFingerprint) -> str | None:
        if fp.content_fingerprint in self._entries:
            return fp.content_fingerprint
        if fp.file_sha256 and fp.file_sha256 in self._sha256_index:
            return self._sha256_index[fp.file_sha256]
        if fp.idr_sps_key and fp.idr_sps_key in self._idr_key_index:
            return self._idr_key_index[fp.idr_sps_key]
        return None

    def is_blacklisted(self, fp: SegmentFingerprint | None) -> tuple[bool, str]:
        if fp is None:
            return False, ""
        with self._lock:
            key = self._lookup_entry_key_locked(fp)
            if not key:
                return False, ""
            entry = self._entries.get(key) or {}
            if entry.get("blacklisted"):
                return True, str(entry.get("reason") or "known_intro_fingerprint")
            return False, ""

    def is_file_blacklisted(
        self,
        file_path: Path,
        preprobed_spec: dict[str, Any] | None = None,
    ) -> tuple[bool, str, SegmentFingerprint | None]:
        if not file_path.is_file() or file_path.stat().st_size <= 0:
            return False, "", None
        # Fast path: check raw SHA-256 before spawning ffprobe IDR packet scan if file <= 25 MB
        try:
            if file_path.stat().st_size <= 25 * 1024 * 1024:
                fast_sha = _file_sha256(file_path)
                with self._lock:
                    hit_key = self._sha256_index.get(fast_sha)
                    if hit_key and (self._entries.get(hit_key) or {}).get("blacklisted"):
                        reason = str((self._entries.get(hit_key) or {}).get("reason") or "exact_sha256_blacklist")
                        return True, reason, None
        except OSError:
            pass

        spec = preprobed_spec if (preprobed_spec and preprobed_spec.get("valid")) else probe_detailed_stream_spec(file_path)
        if not spec.get("valid") or float(spec.get("duration") or 0.0) > self.max_intro_seconds + 5.0:
            return False, "", None
        fp = compute_segment_fingerprint(file_path, preprobed_spec=spec)
        matched, reason = self.is_blacklisted(fp)
        return matched, reason, fp

    def blacklist_fingerprint(self, fp: SegmentFingerprint, *, reason: str = "manual", video_id: str = "") -> None:
        with self._lock:
            key = self._lookup_entry_key_locked(fp) or fp.content_fingerprint
            entry = self._entries.get(key) or {
                "content_fingerprint": fp.content_fingerprint,
                "idr_sps_key": fp.idr_sps_key,
                "file_sha256_list": [],
                "video_codec": fp.video_codec,
                "width": fp.width,
                "height": fp.height,
                "profile": fp.profile,
                "level": fp.level,
                "pix_fmt": fp.pix_fmt,
                "sps_hex": fp.sps_hex,
                "pps_hex": fp.pps_hex,
                "first_idr_hash": fp.first_idr_hash,
                "duration_bucket": fp.duration_bucket,
                "audio_sig": fp.audio_sig,
                "seen_videos": [],
                "blacklisted": False,
                "reason": "",
                "created_at": time.time(),
            }
            shas = list(entry.get("file_sha256_list") or [])
            if fp.file_sha256 and fp.file_sha256 not in shas:
                shas.append(fp.file_sha256)
            entry["file_sha256_list"] = shas[-16:]
            if fp.idr_sps_key and not entry.get("idr_sps_key"):
                entry["idr_sps_key"] = fp.idr_sps_key
            seen = list(entry.get("seen_videos") or [])
            if video_id and video_id not in seen:
                seen.append(video_id)
            entry["seen_videos"] = seen[-32:]
            entry["blacklisted"] = True
            entry["reason"] = reason
            entry["updated_at"] = time.time()
            self._entries[key] = entry
            self._rebuild_indices()
            self._save_locked()

    def observe_leading_segment(
        self,
        fp: SegmentFingerprint | None,
        video_id: str,
        *,
        mismatch_with_main: bool = False,
    ) -> tuple[bool, str]:
        """
        Record a leading short segment (<= max_intro_seconds) for `video_id`.
        Returns (is_now_blacklisted, reason).
        """
        if fp is None or fp.duration <= 0.0 or fp.duration > self.max_intro_seconds + 5.0:
            return False, ""
        clean_vid = str(video_id or "").strip() or f"anon_{int(time.time() * 1000)}"
        with self._lock:
            key = self._lookup_entry_key_locked(fp) or fp.content_fingerprint
            entry = self._entries.get(key)
            if entry is None:
                entry = {
                    "content_fingerprint": fp.content_fingerprint,
                    "idr_sps_key": fp.idr_sps_key,
                    "file_sha256_list": [fp.file_sha256] if fp.file_sha256 else [],
                    "video_codec": fp.video_codec,
                    "width": fp.width,
                    "height": fp.height,
                    "profile": fp.profile,
                    "level": fp.level,
                    "pix_fmt": fp.pix_fmt,
                    "sps_hex": fp.sps_hex,
                    "pps_hex": fp.pps_hex,
                    "first_idr_hash": fp.first_idr_hash,
                    "duration_bucket": fp.duration_bucket,
                    "audio_sig": fp.audio_sig,
                    "seen_videos": [],
                    "blacklisted": False,
                    "reason": "",
                    "created_at": time.time(),
                }
            else:
                shas = list(entry.get("file_sha256_list") or [])
                if fp.file_sha256 and fp.file_sha256 not in shas:
                    shas.append(fp.file_sha256)
                    entry["file_sha256_list"] = shas[-16:]

            seen = list(entry.get("seen_videos") or [])
            if clean_vid not in seen:
                seen.append(clean_vid)
            entry["seen_videos"] = seen[-32:]

            if mismatch_with_main and not entry.get("blacklisted"):
                entry["blacklisted"] = True
                entry["reason"] = "spec_mismatch_with_main"
            elif not entry.get("blacklisted") and len(seen) >= self.auto_blacklist_min_videos:
                entry["blacklisted"] = True
                entry["reason"] = f"auto_learned_repeated_{len(seen)}_videos"

            entry["updated_at"] = time.time()
            self._entries[key] = entry
            self._rebuild_indices()
            self._save_locked()
            return bool(entry.get("blacklisted")), str(entry.get("reason") or "")


_DEFAULT_INTRO_STORE: IntroFingerprintStore | None = None
_DEFAULT_STORE_LOCK = threading.Lock()


def get_default_intro_store() -> IntroFingerprintStore:
    global _DEFAULT_INTRO_STORE
    with _DEFAULT_STORE_LOCK:
        expected_path = BASE_DIR / "intro_fingerprints.json"
        if _DEFAULT_INTRO_STORE is None or _DEFAULT_INTRO_STORE.db_path != expected_path:
            _DEFAULT_INTRO_STORE = IntroFingerprintStore(db_path=expected_path)
        return _DEFAULT_INTRO_STORE


def video_specs_compatible(spec_a: dict[str, Any], spec_b: dict[str, Any]) -> tuple[bool, str]:
    """
    Compare two probed video stream specs for lossless `-c copy` MP4 compatibility:
    codec_name, width, height, profile, level, pix_fmt, and canonical SPS/PPS extradata.
    """
    if not spec_a.get("has_video") or not spec_b.get("has_video"):
        if bool(spec_a.get("has_video")) != bool(spec_b.get("has_video")):
            return False, "video_presence_mismatch"
        return True, ""

    ca = str(spec_a.get("video_codec") or "").lower()
    cb = str(spec_b.get("video_codec") or "").lower()
    if ca and cb and ca != cb:
        return False, f"codec_mismatch({ca}!={cb})"

    wa, ha = int(spec_a.get("width") or 0), int(spec_a.get("height") or 0)
    wb, hb = int(spec_b.get("width") or 0), int(spec_b.get("height") or 0)
    if (wa > 0 and wb > 0 and wa != wb) or (ha > 0 and hb > 0 and ha != hb):
        return False, f"resolution_mismatch({wa}x{ha}!={wb}x{hb})"

    pa = str(spec_a.get("profile") or "").strip().lower()
    pb = str(spec_b.get("profile") or "").strip().lower()
    if pa and pb and pa != pb:
        return False, f"profile_mismatch({pa}!={pb})"

    la = int(spec_a.get("level") or 0)
    lb = int(spec_b.get("level") or 0)
    if la > 0 and lb > 0 and la != lb:
        return False, f"level_mismatch({la}!={lb})"

    pfa = str(spec_a.get("pix_fmt") or "").strip().lower()
    pfb = str(spec_b.get("pix_fmt") or "").strip().lower()
    if pfa and pfb and pfa != pfb:
        return False, f"pix_fmt_mismatch({pfa}!={pfb})"

    sps_a = str(spec_a.get("sps_hex") or "")
    sps_b = str(spec_b.get("sps_hex") or "")
    pps_a = str(spec_a.get("pps_hex") or "")
    pps_b = str(spec_b.get("pps_hex") or "")
    if sps_a and sps_b and (sps_a != sps_b or pps_a != pps_b):
        return False, "sps_pps_extradata_mismatch"

    return True, ""


def select_representative_main_spec(
    specs: list[dict[str, Any]],
    *,
    intro_window_sec: float = DEFAULT_INTRO_SCAN_WINDOW_SECONDS,
) -> tuple[int, dict[str, Any]]:
    """
    Pick the representative main-video stream spec from the middle of the main body,
    looking past any short leading candidate prefix (<= intro_window_sec).
    """
    if not specs:
        return 0, {}
    if len(specs) == 1:
        return 0, specs[0]

    # Identify the first index past the leading <= intro_window_sec prefix (while keeping at least 1 body part)
    acc = 0.0
    body_start = 0
    for i in range(len(specs) - 1):
        dur = float(specs[i].get("duration") or 0.0)
        if acc + dur <= intro_window_sec:
            acc += dur
            body_start = i + 1
        else:
            break

    body_indices = list(range(body_start, len(specs))) or [len(specs) - 1]
    # Representative middle part of the main body
    rep_idx = body_indices[len(body_indices) // 2]
    return rep_idx, specs[rep_idx]


def _probe_start_decoded_frame_resolution(file_path: Path) -> tuple[int, int]:
    """Decode the very first video frame at t=0 to detect an in-band leading intro even when stream header differs."""
    if not shutil.which("ffprobe") or not file_path.is_file():
        return 0, 0
    try:
        res = subprocess.run(
            [
                "ffprobe",
                "-v",
                "error",
                "-select_streams",
                "v:0",
                "-read_intervals",
                "0%+#4",
                "-show_entries",
                "frame=width,height",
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
            return 0, 0
        for fr in (json.loads(res.stdout or "{}")).get("frames") or []:
            fw = int(fr.get("width") or 0)
            fh = int(fr.get("height") or 0)
            if fw > 0 and fh > 0:
                return fw, fh
        return 0, 0
    except Exception:
        return 0, 0


def _probe_mid_decoded_frame_resolution(file_path: Path, duration: float) -> tuple[int, int]:
    """Decode 1 frame ~65% into `file_path` (well past any leading intro even on short clips) to detect an in-band intro."""
    if not shutil.which("ffprobe") or not file_path.is_file():
        return 0, 0
    mid = max(0.0, duration * 0.65) if duration > 1.5 else 0.0
    try:
        res = subprocess.run(
            [
                "ffprobe",
                "-v",
                "error",
                "-select_streams",
                "v:0",
                "-read_intervals",
                f"{mid:.2f}%+#8",
                "-show_entries",
                "frame=width,height",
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
            return 0, 0
        for fr in (json.loads(res.stdout or "{}")).get("frames") or []:
            fw = int(fr.get("width") or 0)
            fh = int(fr.get("height") or 0)
            if fw > 0 and fh > 0:
                return fw, fh
        return 0, 0
    except Exception:
        return 0, 0


def find_inband_main_idr_timestamp(
    file_path: Path,
    target_width: int,
    target_height: int,
    *,
    max_scan_seconds: float = 45.0,
) -> float | None:
    """
    Scan decoded frames in the first `max_scan_seconds` of `file_path` to find the exact PTS
    of the first IDR/keyframe whose resolution matches `(target_width, target_height)`.
    """
    if not shutil.which("ffprobe") or not file_path.is_file() or target_width <= 0 or target_height <= 0:
        return None
    try:
        res = subprocess.run(
            [
                "ffprobe",
                "-v",
                "error",
                "-select_streams",
                "v:0",
                "-read_intervals",
                f"0%+{max_scan_seconds:.1f}",
                "-show_entries",
                "frame=pts_time,best_effort_timestamp_time,width,height,key_frame,pict_type",
                "-of",
                "json",
                str(file_path),
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            timeout=20,
        )
        if res.returncode != 0:
            return None
        frames = (json.loads(res.stdout or "{}")).get("frames") or []
        first_matching_any: float | None = None
        for fr in frames:
            fw = int(fr.get("width") or 0)
            fh = int(fr.get("height") or 0)
            if fw != target_width or fh != target_height:
                continue
            raw_pts = fr.get("pts_time") if fr.get("pts_time") is not None else fr.get("best_effort_timestamp_time")
            if raw_pts is None:
                continue
            try:
                pts_val = max(0.0, float(raw_pts))
            except (TypeError, ValueError):
                continue
            if first_matching_any is None:
                first_matching_any = pts_val
            is_kf = int(fr.get("key_frame") or 0) == 1 or str(fr.get("pict_type") or "") == "I"
            if is_kf:
                return pts_val
        return first_matching_any
    except Exception:
        return None


def trim_part_from_idr_lossless(
    src_path: Path,
    start_pts: float,
    scratch_dir: Path,
    *,
    tag: str = "trim_idr",
    expected_size: tuple[int, int] | None = None,
) -> Path:
    """
    Layer 2: Losslessly cut a container from `start_pts` (first main-stream IDR keyframe),
    clipping any preceding intro video/audio and normalizing timestamps to 0.000s without raw .h264 demuxing.
    """
    scratch_dir.mkdir(parents=True, exist_ok=True)
    ext = src_path.suffix if src_path.suffix.lower() in {".ts", ".mkv", ".mp4", ".m4s"} else ".mkv"
    # IMPORTANT: When stripping an in-band intro out of an MP4/MKV whose `avcC` header held 640x480 SPS/PPS,
    # NEVER pass `-bsf:v h264_mp4toannexb` (which would inject the stale 640x480 avcC SPS/PPS into output packets!).
    # Instead, cut directly to `.mp4` (`-c copy`) so in-band 1080p SPS/PPS NALs in `mdat` remain untouched,
    # then patch `tkhd` / `avc1` / `avcC` in `moov` directly from the first IDR sample's in-band SPS/PPS!
    is_inband_strip = tag == "strip_inband_intro" and ext.lower() in {".mkv", ".mp4", ".m4s"}
    out_ext = ".mp4" if is_inband_strip else ext
    out_path = scratch_dir / f"{tag}_{src_path.stem}{out_ext}"

    # Add +1ms past the target IDR keyframe PTS so FFmpeg's backward keyframe index seek (`<= cut_ts`)
    # lands directly ON `start_pts` instead of rounding backward to the preceding 640x480 intro keyframe!
    candidate_offsets = [0.001, 0.075] if expected_size else [0.001]
    for off_sec in candidate_offsets:
        cut_ts = max(0.0, float(start_pts) + off_sec)
        cmd = [
            "ffmpeg",
            "-y",
            "-loglevel",
            "error",
            "-ss",
            f"{cut_ts:.6f}",
            "-i",
            str(src_path),
            "-map",
            "0:v:0",
            "-map",
            "0:a:0?",
            "-c",
            "copy",
            "-avoid_negative_ts",
            "make_zero",
            *(["-movflags", "+faststart"] if out_ext.lower() == ".mp4" else []),
            str(out_path),
        ]
        res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, timeout=120)
        if res.returncode != 0 or not out_path.is_file() or out_path.stat().st_size == 0:
            out_path.unlink(missing_ok=True)
            continue

        if out_ext.lower() == ".mp4":
            patch_mp4_video_header_from_inband_sps(out_path)

        if expected_size and expected_size[0] > 0 and expected_size[1] > 0:
            sw, sh = _probe_start_decoded_frame_resolution(out_path)
            if sw > 0 and sh > 0 and (sw != expected_size[0] or sh != expected_size[1]):
                out_path.unlink(missing_ok=True)
                continue
        return out_path

    out_path.unlink(missing_ok=True)
    return src_path


@dataclass
class IntroFilterResult:
    kept_paths: list[Path]
    kept_specs: list[dict[str, Any]]
    dropped_intro_parts: list[dict[str, Any]] = field(default_factory=list)
    trimmed_inband_intro: bool = False
    aligned_leading_idr: bool = False
    has_midstream_resolution_change: bool = False


def filter_intro_and_align_parts(
    valid_paths: list[Path],
    valid_specs: list[dict[str, Any]],
    *,
    scratch_dir: Path,
    video_id: str = "",
    intro_store: IntroFingerprintStore | None = None,
    max_intro_seconds: float = DEFAULT_MAX_INTRO_SECONDS,
    intro_scan_window_seconds: float = DEFAULT_INTRO_SCAN_WINDOW_SECONDS,
) -> IntroFilterResult:
    """
    Execute Layer 1 (Fingerprint Blacklist + Auto-Learn + Probe Mismatch Gate + In-Band Intro Trim)
    and Layer 2 preparation (IDR Keyframe Start + Audio 0.000s Alignment).
    """
    if not valid_paths:
        return IntroFilterResult(kept_paths=[], kept_specs=[])

    store = intro_store or get_default_intro_store()
    vid_key = str(video_id or scratch_dir.name or "merge_job")

    paths = list(valid_paths)
    specs = (
        list(valid_specs)
        if len(valid_specs) == len(paths)
        else [probe_detailed_stream_spec(p) for p in paths]
    )
    dropped: list[dict[str, Any]] = []

    # Step 1: Drop any leading short parts (within intro_scan_window_seconds) already in the Intro Fingerprint Blacklist
    acc_checked_dur = 0.0
    while len(paths) > 1:
        head_p, head_s = paths[0], specs[0]
        dur = float(head_s.get("duration") or 0.0)
        if dur <= 0.0 or (acc_checked_dur + dur) > intro_scan_window_seconds:
            break
        is_bl, bl_reason, _fp = store.is_file_blacklisted(head_p, preprobed_spec=head_s)
        if not is_bl:
            break
        acc_checked_dur += dur
        dropped.append({
            "fileName": head_p.name,
            "path": str(head_p),
            "duration": round(dur, 3),
            "reason": f"intro_fingerprint_blacklist:{bl_reason}",
        })
        paths.pop(0)
        specs.pop(0)

    # Step 2: Probe Mismatch Gate against representative middle part of main stream
    if len(paths) > 1:
        _rep_idx, main_spec = select_representative_main_spec(
            specs,
            intro_window_sec=intro_scan_window_seconds,
        )
        acc_mismatch_dur = 0.0
        while len(paths) > 1:
            head_p, head_s = paths[0], specs[0]
            dur = float(head_s.get("duration") or 0.0)
            compat, mismatch_reason = video_specs_compatible(head_s, main_spec)
            if compat:
                break
            if dur <= intro_scan_window_seconds and (acc_mismatch_dur + dur) <= intro_scan_window_seconds + 5.0:
                # Short leading part mismatches main body -> strip completely & auto-blacklist its fingerprint!
                fp = compute_segment_fingerprint(head_p, preprobed_spec=head_s)
                if fp is not None:
                    store.observe_leading_segment(fp, vid_key, mismatch_with_main=True)
                acc_mismatch_dur += dur
                dropped.append({
                    "fileName": head_p.name,
                    "path": str(head_p),
                    "duration": round(dur, 3),
                    "reason": f"intro_probe_mismatch:{mismatch_reason}",
                })
                paths.pop(0)
                specs.pop(0)
            else:
                # Part 0 is LONGER than intro_scan_window_seconds (e.g. 6-minute part starting with 12s 640x480 intro
                # followed by 5m48s 1920x1080 main stream inside the same file) -> check for in-band intro splice!
                break

    # Step 3: Auto-learn repeated identical leading segments (<= max_intro_seconds) across >= 2 videos
    # ONLY when no leading intro was already stripped in Step 1 / Step 2 (otherwise paths[0] is already the main body!)
    if not dropped and len(paths) > 1:
        head_p, head_s = paths[0], specs[0]
        head_dur = float(head_s.get("duration") or 0.0)
        if 0.0 < head_dur <= max_intro_seconds:
            fp_lead = compute_segment_fingerprint(head_p, preprobed_spec=head_s)
            if fp_lead is not None:
                # Make sure this exact segment isn't ALSO identical to the rest of the video (e.g. unit test duplicating p2 = p1.read_bytes())
                second_sha = _file_sha256(paths[1]) if paths[1].is_file() and paths[1].stat().st_size == head_p.stat().st_size else ""
                is_duplicated_test_clip = bool(second_sha and second_sha == fp_lead.file_sha256)
                if not is_duplicated_test_clip:
                    now_bl, bl_reason = store.observe_leading_segment(fp_lead, vid_key, mismatch_with_main=False)
                    if now_bl:
                        dropped.append({
                            "fileName": head_p.name,
                            "path": str(head_p),
                            "duration": round(head_dur, 3),
                            "reason": f"intro_auto_learned:{bl_reason}",
                        })
                        paths.pop(0)
                        specs.pop(0)

    # Step 4: Surgical In-Band Intro Check on paths[0] (when intro was muxed directly onto the front of Part 1 or into a legacy broken MP4)
    trimmed_inband = False
    if paths and shutil.which("ffmpeg") and shutil.which("ffprobe"):
        p0, s0 = paths[0], specs[0]
        w0, h0 = int(s0.get("width") or 0), int(s0.get("height") or 0)
        dur0 = float(s0.get("duration") or 0.0)
        target_w, target_h = 0, 0
        if len(paths) > 1:
            _, main_s = select_representative_main_spec(specs, intro_window_sec=intro_scan_window_seconds)
            mw, mh = int(main_s.get("width") or 0), int(main_s.get("height") or 0)
            start_w, start_h = _probe_start_decoded_frame_resolution(p0) if (w0 == mw and h0 == mh and dur0 > 0.8) else (w0, h0)
            eff_w0 = start_w or w0
            eff_h0 = start_h or h0
            if eff_w0 > 0 and mw > 0 and (eff_w0 != mw or eff_h0 != mh):
                target_w, target_h = mw, mh
        elif dur0 > 0.8:
            mid_w, mid_h = _probe_mid_decoded_frame_resolution(p0, dur0)
            start_w, start_h = _probe_start_decoded_frame_resolution(p0)
            eff_w0 = start_w or w0
            eff_h0 = start_h or h0
            if mid_w > 0 and mid_h > 0 and eff_w0 > 0 and eff_h0 > 0 and (mid_w != eff_w0 or mid_h != eff_h0):
                target_w, target_h = mid_w, mid_h

        if target_w > 0 and target_h > 0:
            idr_ts = find_inband_main_idr_timestamp(
                p0,
                target_w,
                target_h,
                max_scan_seconds=max(intro_scan_window_seconds + 10.0, min(dur0, 45.0)),
            )
            if idr_ts is not None and idr_ts > 0.01:
                trimmed_p0 = trim_part_from_idr_lossless(
                    p0,
                    idr_ts,
                    scratch_dir,
                    tag="strip_inband_intro",
                    expected_size=(target_w, target_h),
                )
                if trimmed_p0 != p0:
                    new_s0 = probe_detailed_stream_spec(trimmed_p0)
                    if new_s0.get("valid"):
                        paths[0] = trimmed_p0
                        specs[0] = new_s0
                        trimmed_inband = True

    # Step 5 (Layer 2): Ensure first retained main part starts on an IDR keyframe & audio does not precede video IDR
    aligned_idr = False
    if paths and shutil.which("ffmpeg") and shutil.which("ffprobe"):
        p0, s0 = paths[0], specs[0]
        starts_on_kf = bool(s0.get("first_video_pkt_is_keyframe", True))
        v_pts = s0.get("first_video_pts")
        vk_pts = s0.get("first_video_keyframe_pts")
        a_pts = s0.get("first_audio_pts")

        need_align = False
        align_ts = 0.0
        if not starts_on_kf and vk_pts is not None and float(vk_pts) > 0.0:
            need_align = True
            align_ts = float(vk_pts)
        elif (
            dropped
            and a_pts is not None
            and v_pts is not None
            and float(v_pts) - float(a_pts) > 0.12
            and float(v_pts) > 0.0
        ):
            # Leftover pre-roll audio precedes first main video IDR after intro drop -> clip cleanly to video IDR
            need_align = True
            align_ts = float(vk_pts if vk_pts is not None else v_pts)

        if need_align and align_ts > 0.0:
            aligned_p0 = trim_part_from_idr_lossless(p0, align_ts, scratch_dir, tag="align_idr")
            if aligned_p0 != p0:
                new_s0 = probe_detailed_stream_spec(aligned_p0)
                if new_s0.get("valid"):
                    paths[0] = aligned_p0
                    specs[0] = new_s0
                    aligned_idr = True

    # Step 6: Check if remaining main body still has genuine mid-stream resolution / SPS-PPS changes
    has_midstream_change = False
    if len(specs) > 1:
        base_s = specs[0]
        for s_other in specs[1:]:
            ok_compat, _ = video_specs_compatible(base_s, s_other)
            if not ok_compat:
                has_midstream_change = True
                break

    return IntroFilterResult(
        kept_paths=paths,
        kept_specs=specs,
        dropped_intro_parts=dropped,
        trimmed_inband_intro=trimmed_inband,
        aligned_leading_idr=aligned_idr,
        has_midstream_resolution_change=has_midstream_change,
    )


# ==============================================================================
# Layer 3: Post-Merge Sanity Check & Lossless H.264 POC -> MP4 `ctts` Rebuilder
# ==============================================================================


def verify_mp4_sanity(
    mp4_path: Path,
    *,
    sample_frames: int = 30,
    check_start_frames: bool = False,
) -> Mp4SanityReport:
    """
    Layer 3: Fast (< 0.5s) post-merge verification on output .mp4:
      1. Container stream header (`ffprobe` + raw ISO BMFF `tkhd`, `avc1`, `avcC` boxes)
         `width x height` matches decoded mid-stream frame `width x height` (and start frame when `check_start_frames=True`).
      2. ~30 consecutive decoded frames in the middle of the video (plus start frames when `check_start_frames=True`)
         have strictly increasing presentation timestamps (`pts[i] > pts[i - 1]`), catching broken B-pyramid `ctts` tables.
    """
    t0 = time.monotonic()
    if not mp4_path.is_file() or mp4_path.stat().st_size <= 0:
        return Mp4SanityReport(ok=False, error="MP4 file missing or empty")
    if not shutil.which("ffprobe"):
        return Mp4SanityReport(ok=True, elapsed_ms=(time.monotonic() - t0) * 1000.0)

    try:
        hdr_res = subprocess.run(
            [
                "ffprobe",
                "-v",
                "error",
                "-show_entries",
                "format=duration:stream=codec_type,codec_name,width,height,has_b_frames,start_time",
                "-of",
                "json",
                str(mp4_path),
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            timeout=10,
        )
        if hdr_res.returncode != 0:
            return Mp4SanityReport(
                ok=False,
                elapsed_ms=(time.monotonic() - t0) * 1000.0,
                error=f"ffprobe header failed: {(hdr_res.stderr or '').strip()[:160]}",
            )
        hdr_json = json.loads(hdr_res.stdout or "{}")
        all_streams = hdr_json.get("streams") or []
        v_streams = [s for s in all_streams if str(s.get("codec_type") or "").lower() == "video"]
        a_streams = [s for s in all_streams if str(s.get("codec_type") or "").lower() == "audio"]
        if not v_streams:
            # Audio-only MP4 has no video ctts/header to check
            return Mp4SanityReport(ok=True, elapsed_ms=(time.monotonic() - t0) * 1000.0)

        hdr_w = int(v_streams[0].get("width") or 0)
        hdr_h = int(v_streams[0].get("height") or 0)
        v_start_time = float(v_streams[0].get("start_time") or 0.0) if v_streams[0].get("start_time") is not None else 0.0
        a_start_time = (
            float(a_streams[0].get("start_time") or 0.0)
            if (a_streams and a_streams[0].get("start_time") is not None)
            else None
        )
        dur = float((hdr_json.get("format") or {}).get("duration") or 0.0)

        # Seek ~65% into video (well past any leading intro bumper even on short 5s-35s clips);
        # for very short clips (< 2.5s), start at 0 so we decode at least ~30 frames.
        mid_start = max(0.0, dur * 0.65 - 0.15) if dur >= 2.5 else 0.0
        pkt_window = max(sample_frames + 8, 36)

        def _read_frames_at(start_sec: float, limit_pkts: int = pkt_window) -> list[dict[str, Any]]:
            f_res = subprocess.run(
                [
                    "ffprobe",
                    "-v",
                    "error",
                    "-select_streams",
                    "v:0",
                    "-read_intervals",
                    f"{start_sec:.2f}%+#{limit_pkts}",
                    "-show_entries",
                    "frame=pts_time,width,height",
                    "-of",
                    "json",
                    str(mp4_path),
                ],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                timeout=12,
            )
            if f_res.returncode != 0:
                return []
            return (json.loads(f_res.stdout or "{}")).get("frames") or []

        frames = _read_frames_at(mid_start)
        if len(frames) < 4 and mid_start > 0.0:
            frames = _read_frames_at(0.0)

        frames = frames[:sample_frames]
        pts_list: list[float] = []
        frame_w = 0
        frame_h = 0
        for fr in frames:
            if frame_w == 0 or frame_h == 0:
                fw = int(fr.get("width") or 0)
                fh = int(fr.get("height") or 0)
                if fw > 0 and fh > 0:
                    frame_w, frame_h = fw, fh
            if fr.get("pts_time") is not None:
                try:
                    pts_list.append(float(fr["pts_time"]))
                except (TypeError, ValueError):
                    pass

        # Also inspect raw ISO BMFF `tkhd`, `avc1`, and `avcC` dimensions on `.mp4` files:
        # FFmpeg `-c copy` can leave stale 640x480 `tkhd`/`avc1`/`avcC` boxes in `moov` even when `ffprobe`
        # decodes 1920x1080 in-band SPS from `mdat`!
        eff_hdr_w, eff_hdr_h = hdr_w, hdr_h
        box_mismatch_detail = ""
        if mp4_path.suffix.lower() in {".mp4", ".m4v", ".mov"} and frame_w > 0 and frame_h > 0:
            box_dims = read_mp4_box_video_dimensions(mp4_path)
            for box_key, (bw, bh) in (
                ("tkhd", (box_dims.get("tkhd_width", 0), box_dims.get("tkhd_height", 0))),
                ("avc1", (box_dims.get("avc1_width", 0), box_dims.get("avc1_height", 0))),
                ("avcC", (box_dims.get("avcc_width", 0), box_dims.get("avcc_height", 0))),
            ):
                if bw > 0 and bh > 0 and (bw != frame_w or bh != frame_h):
                    eff_hdr_w, eff_hdr_h = bw, bh
                    box_mismatch_detail = f"{box_key}={bw}x{bh}"
                    break

        start_pts_list: list[float] = []
        start_w, start_h = 0, 0
        if check_start_frames and mid_start > 0.0:
            s_frames = _read_frames_at(0.0, limit_pkts=min(pkt_window, 28))[: min(sample_frames, 24)]
            for fr in s_frames:
                if start_w == 0 or start_h == 0:
                    fw = int(fr.get("width") or 0)
                    fh = int(fr.get("height") or 0)
                    if fw > 0 and fh > 0:
                        start_w, start_h = fw, fh
                if fr.get("pts_time") is not None:
                    try:
                        start_pts_list.append(float(fr["pts_time"]))
                    except (TypeError, ValueError):
                        pass

        elapsed_ms = round((time.monotonic() - t0) * 1000.0, 2)

        if check_start_frames and start_w > 0 and start_h > 0 and frame_w > 0 and frame_h > 0 and (
            start_w != frame_w or start_h != frame_h
        ):
            return Mp4SanityReport(
                ok=False,
                header_width=start_w,
                header_height=start_h,
                frame_width=frame_w,
                frame_height=frame_h,
                checked_frames=len(pts_list),
                sample_pts=[round(x, 6) for x in pts_list[:12]],
                elapsed_ms=elapsed_ms,
                error=f"Phát hiện Intro khác độ phân giải ở đầu video: start={start_w}x{start_h} != main={frame_w}x{frame_h}",
            )

        if (
            eff_hdr_w > 0
            and eff_hdr_h > 0
            and frame_w > 0
            and frame_h > 0
            and (eff_hdr_w != frame_w or eff_hdr_h != frame_h)
        ):
            detail_lbl = box_mismatch_detail or f"header={eff_hdr_w}x{eff_hdr_h}"
            return Mp4SanityReport(
                ok=False,
                header_width=eff_hdr_w,
                header_height=eff_hdr_h,
                frame_width=frame_w,
                frame_height=frame_h,
                checked_frames=len(pts_list),
                sample_pts=[round(x, 6) for x in pts_list[:12]],
                elapsed_ms=elapsed_ms,
                error=f"Sai MP4 Header resolution: {detail_lbl} != decoded mid-frame={frame_w}x{frame_h}",
            )

        if a_start_time is not None and abs(v_start_time - a_start_time) > 1.0:
            return Mp4SanityReport(
                ok=False,
                header_width=eff_hdr_w,
                header_height=eff_hdr_h,
                frame_width=frame_w,
                frame_height=frame_h,
                checked_frames=len(pts_list),
                pts_inversions=1,
                sample_pts=[round(x, 6) for x in pts_list[:12]],
                elapsed_ms=elapsed_ms,
                error=(
                    f"Lệch start_time Video/Audio ({v_start_time:.3f}s vs {a_start_time:.3f}s) "
                    f"do ctts_delay quá lớn — gây đứng hình khi seek"
                ),
            )

        inversions = 0
        collapsed_bursts = 0
        first_inv: tuple[float, float] | None = None
        first_burst: tuple[float, float] | None = None
        for seq in ([start_pts_list, pts_list] if start_pts_list else [pts_list]):
            steps = [seq[i] - seq[i - 1] for i in range(1, len(seq)) if seq[i] > seq[i - 1]]
            avg_step = (sum(steps) / len(steps)) if len(steps) >= 6 else 0.0
            for i in range(1, len(seq)):
                diff = seq[i] - seq[i - 1]
                if diff <= 1e-7:
                    inversions += 1
                    if first_inv is None:
                        first_inv = (round(seq[i - 1], 6), round(seq[i], 6))
                elif avg_step >= 0.008 and diff < avg_step * 0.12:
                    collapsed_bursts += 1
                    if first_burst is None:
                        first_burst = (round(seq[i - 1], 6), round(seq[i], 6))

        if inversions > 0 or collapsed_bursts >= 2:
            total_bad = inversions if inversions > 0 else collapsed_bursts
            bad_pair = first_inv or first_burst
            return Mp4SanityReport(
                ok=False,
                header_width=eff_hdr_w,
                header_height=eff_hdr_h,
                frame_width=frame_w,
                frame_height=frame_h,
                checked_frames=len(pts_list) + len(start_pts_list),
                pts_inversions=total_bad,
                first_inversion=bad_pair,
                sample_pts=[round(x, 6) for x in pts_list[:15]],
                elapsed_ms=elapsed_ms,
                error=(
                    f"Hỏng bảng ctts/PTS B-frame: phát hiện {inversions}/{max(1, len(pts_list) - 1)} bước PTS lùi/trùng "
                    f"(đầu tiên: {first_inv[0]}s -> {first_inv[1]}s)"
                    if inversions > 0 and first_inv
                    else (
                        f"Hỏng bảng stts/ctts B-frame (+igndts burst): {collapsed_bursts} frame bị dồn sát <12% chu kỳ khung "
                        f"(đầu tiên: {bad_pair[0]}s -> {bad_pair[1]}s)"
                        if bad_pair
                        else "Hỏng bảng ctts/PTS B-frame"
                    )
                ),
            )

        return Mp4SanityReport(
            ok=True,
            header_width=eff_hdr_w,
            header_height=eff_hdr_h,
            frame_width=frame_w,
            frame_height=frame_h,
            checked_frames=len(pts_list) + len(start_pts_list),
            pts_inversions=0,
            sample_pts=[round(x, 6) for x in pts_list[:12]],
            elapsed_ms=elapsed_ms,
        )
    except Exception as exc:
        return Mp4SanityReport(
            ok=False,
            elapsed_ms=round((time.monotonic() - t0) * 1000.0, 2),
            error=f"Sanity check error: {exc}",
        )


def _unescape_rbsp(nal_payload: bytes) -> bytes:
    """Remove H.264 emulation prevention bytes (0x00 0x00 0x03 -> 0x00 0x00)."""
    out = bytearray()
    n = len(nal_payload)
    i = 0
    while i < n:
        if i + 2 < n and nal_payload[i] == 0 and nal_payload[i + 1] == 0 and nal_payload[i + 2] == 3:
            out.append(0)
            out.append(0)
            i += 3
        else:
            out.append(nal_payload[i])
            i += 1
    return bytes(out)


class _BitReader:
    def __init__(self, data: bytes) -> None:
        self.data = data
        self.bit_pos = 0
        self.total_bits = len(data) * 8

    def read_bit(self) -> int:
        if self.bit_pos >= self.total_bits:
            raise EOFError("BitReader EOF")
        byte_idx = self.bit_pos >> 3
        bit_idx = 7 - (self.bit_pos & 7)
        self.bit_pos += 1
        return (self.data[byte_idx] >> bit_idx) & 1

    def read_bits(self, n: int) -> int:
        val = 0
        for _ in range(n):
            val = (val << 1) | self.read_bit()
        return val

    def read_ue(self) -> int:
        zeros = 0
        while self.bit_pos < self.total_bits and self.read_bit() == 0:
            zeros += 1
            if zeros > 31:
                raise ValueError("Invalid Exp-Golomb code")
        if zeros == 0:
            return 0
        return (1 << zeros) - 1 + self.read_bits(zeros)

    def read_se(self) -> int:
        code = self.read_ue()
        return ((code + 1) >> 1) if (code & 1) else -(code >> 1)


def _skip_scaling_list(br: _BitReader, size: int) -> None:
    last_scale = 8
    next_scale = 8
    for _ in range(size):
        if next_scale != 0:
            delta_scale = br.read_se()
            next_scale = (last_scale + delta_scale + 256) % 256
        last_scale = next_scale if next_scale != 0 else last_scale


def parse_h264_sps_full_info(sps_nal: bytes) -> dict[str, Any] | None:
    """Parse H.264 SPS NAL unit (profile, level, chroma, POC parameters, and exact cropped pixel width/height)."""
    if not sps_nal or (sps_nal[0] & 0x1F) != 7 or len(sps_nal) < 4:
        return None
    try:
        rbsp = _unescape_rbsp(sps_nal[1:])
        br = _BitReader(rbsp)
        profile_idc = br.read_bits(8)
        compat_flags = br.read_bits(8)  # constraint flags + reserved
        level_idc = br.read_bits(8)
        br.read_ue()  # seq_parameter_set_id

        chroma_format_idc = 1
        separate_colour_plane_flag = 0
        bit_depth_luma_minus8 = 0
        bit_depth_chroma_minus8 = 0
        if profile_idc in {100, 110, 122, 244, 44, 83, 86, 118, 128, 138, 139, 134, 135}:
            chroma_format_idc = br.read_ue()
            if chroma_format_idc == 3:
                separate_colour_plane_flag = br.read_bit()
            bit_depth_luma_minus8 = br.read_ue()
            bit_depth_chroma_minus8 = br.read_ue()
            br.read_bit()  # qpprime_y_zero_transform_bypass_flag
            seq_scaling_matrix_present_flag = br.read_bit()
            if seq_scaling_matrix_present_flag:
                cnt = 12 if chroma_format_idc == 3 else 8
                for idx in range(cnt):
                    if br.read_bit():
                        _skip_scaling_list(br, 16 if idx < 6 else 64)

        log2_max_frame_num = br.read_ue() + 4
        poc_type = br.read_ue()
        log2_max_poc_lsb = 0
        if poc_type == 0:
            log2_max_poc_lsb = br.read_ue() + 4
        elif poc_type == 1:
            br.read_bit()  # delta_pic_order_always_zero_flag
            br.read_se()  # offset_for_non_ref_pic
            br.read_se()  # offset_for_top_to_bottom_field
            num_ref_in_cycle = br.read_ue()
            for _ in range(num_ref_in_cycle):
                br.read_se()

        br.read_ue()  # max_num_ref_frames
        br.read_bit()  # gaps_in_frame_num_value_allowed_flag
        pic_width_in_mbs_minus1 = br.read_ue()
        pic_height_in_map_units_minus1 = br.read_ue()
        frame_mbs_only_flag = br.read_bit()
        if not frame_mbs_only_flag:
            br.read_bit()  # mb_adaptive_frame_field_flag
        br.read_bit()  # direct_8x8_inference_flag
        frame_cropping_flag = br.read_bit()
        crop_left = crop_right = crop_top = crop_bottom = 0
        if frame_cropping_flag:
            crop_left = br.read_ue()
            crop_right = br.read_ue()
            crop_top = br.read_ue()
            crop_bottom = br.read_ue()

        chroma_array_type = 0 if separate_colour_plane_flag else chroma_format_idc
        if chroma_array_type == 0:
            crop_unit_x = 1
            crop_unit_y = 2 - frame_mbs_only_flag
        else:
            sub_width_c = 2 if chroma_format_idc in (1, 2) else 1
            sub_height_c = 2 if chroma_format_idc == 1 else 1
            crop_unit_x = sub_width_c
            crop_unit_y = sub_height_c * (2 - frame_mbs_only_flag)

        width = (pic_width_in_mbs_minus1 + 1) * 16 - crop_unit_x * (crop_left + crop_right)
        height = (2 - frame_mbs_only_flag) * (pic_height_in_map_units_minus1 + 1) * 16 - crop_unit_y * (
            crop_top + crop_bottom
        )
        return {
            "profile_idc": profile_idc,
            "compat_flags": compat_flags,
            "level_idc": level_idc,
            "chroma_format_idc": chroma_format_idc,
            "bit_depth_luma_minus8": bit_depth_luma_minus8,
            "bit_depth_chroma_minus8": bit_depth_chroma_minus8,
            "log2_max_frame_num": log2_max_frame_num,
            "poc_type": poc_type,
            "log2_max_poc_lsb": log2_max_poc_lsb,
            "frame_mbs_only_flag": frame_mbs_only_flag,
            "separate_colour_plane_flag": separate_colour_plane_flag,
            "width": max(0, int(width)),
            "height": max(0, int(height)),
        }
    except Exception:
        return None


def parse_h264_sps_dimensions(sps_nal: bytes) -> tuple[int, int] | None:
    """Return exact cropped `(width, height)` decoded from an H.264 SPS NAL unit."""
    info = parse_h264_sps_full_info(sps_nal)
    if not info or info["width"] <= 0 or info["height"] <= 0:
        return None
    return int(info["width"]), int(info["height"])


def parse_h264_sps_poc_params(sps_nal: bytes) -> dict[str, Any] | None:
    """Parse H.264 SPS NAL unit up to pic_order_cnt_type == 0 and frame_mbs_only_flag."""
    info = parse_h264_sps_full_info(sps_nal)
    if not info or info.get("poc_type") != 0:
        return None
    return info


def parse_h264_slice_poc_lsb(slice_nal: bytes, sps_info: dict[str, Any]) -> tuple[bool, int, int] | None:
    """
    Parse H.264 slice header (nal_unit_type 1 or 5) to extract:
      (is_idr, nal_ref_idc, pic_order_cnt_lsb)
    """
    if not slice_nal:
        return None
    nal_hdr = slice_nal[0]
    nal_ref_idc = (nal_hdr >> 5) & 0x03
    nal_type = nal_hdr & 0x1F
    if nal_type not in (1, 5):
        return None
    is_idr = nal_type == 5
    try:
        rbsp = _unescape_rbsp(slice_nal[1:64])
        br = _BitReader(rbsp)
        br.read_ue()  # first_mb_in_slice
        br.read_ue()  # slice_type
        br.read_ue()  # pic_parameter_set_id
        if sps_info.get("separate_colour_plane_flag"):
            br.read_bits(2)
        br.read_bits(int(sps_info["log2_max_frame_num"]))  # frame_num
        if not sps_info.get("frame_mbs_only_flag", 1):
            field_pic_flag = br.read_bit()
            if field_pic_flag:
                br.read_bit()  # bottom_field_flag
        if is_idr:
            br.read_ue()  # idr_pic_id
        poc_lsb = br.read_bits(int(sps_info["log2_max_poc_lsb"]))
        return is_idr, nal_ref_idc, poc_lsb
    except Exception:
        return None


def _iter_mp4_boxes(buf: bytes | memoryview, start: int = 0, end: int | None = None) -> list[tuple[bytes, int, int, int]]:
    """Return list of (box_type, box_start, payload_start, box_end) in buf[start:end]."""
    limit = len(buf) if end is None else end
    out: list[tuple[bytes, int, int, int]] = []
    pos = start
    while pos + 8 <= limit:
        sz = struct.unpack(">I", buf[pos : pos + 4])[0]
        btype = bytes(buf[pos + 4 : pos + 8])
        hdr_len = 8
        if sz == 1:
            if pos + 16 > limit:
                break
            sz = struct.unpack(">Q", buf[pos + 8 : pos + 16])[0]
            hdr_len = 16
        elif sz == 0:
            sz = limit - pos
        if sz < hdr_len or pos + sz > limit:
            break
        out.append((btype, pos, pos + hdr_len, pos + sz))
        pos += sz
    return out


def _scan_file_top_boxes(f: Any) -> list[tuple[bytes, int, int, int]]:
    """Scan top-level ISO BMFF boxes via seek without loading multi-GB `mdat` into RAM."""
    f.seek(0, os.SEEK_END)
    file_size = f.tell()
    out: list[tuple[bytes, int, int, int]] = []
    pos = 0
    while pos + 8 <= file_size:
        f.seek(pos)
        hdr = f.read(16)
        if len(hdr) < 8:
            break
        sz = struct.unpack(">I", hdr[:4])[0]
        btype = hdr[4:8]
        hdr_len = 8
        if sz == 1:
            if len(hdr) < 16:
                break
            sz = struct.unpack(">Q", hdr[8:16])[0]
            hdr_len = 16
        elif sz == 0:
            sz = file_size - pos
        if sz < hdr_len or pos + sz > file_size:
            break
        out.append((btype, pos, pos + hdr_len, pos + sz))
        pos += sz
    return out


def _write_replaced_moov_streaming(
    src_path: Path,
    dest_path: Path,
    moov_start: int,
    moov_end: int,
    new_moov: bytes,
) -> None:
    """Atomically rewrite `dest_path` replacing `src_path[moov_start:moov_end]` with `new_moov` using 8 MB streaming chunks."""
    chunk_sz = 8 * 1024 * 1024
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_dest = dest_path.with_suffix(f".moov_fix_{os.getpid()}_{threading.get_ident()}.tmp")
    try:
        with open(src_path, "rb") as fin, open(tmp_dest, "wb") as fout:
            rem = moov_start
            while rem > 0:
                buf = fin.read(min(chunk_sz, rem))
                if not buf:
                    break
                fout.write(buf)
                rem -= len(buf)

            fout.write(new_moov)

            fin.seek(moov_end)
            while True:
                buf = fin.read(chunk_sz)
                if not buf:
                    break
                fout.write(buf)
        tmp_dest.replace(dest_path)
    except Exception:
        tmp_dest.unlink(missing_ok=True)
        raise


def _shift_chunk_offsets_in_moov(moov_bytes: bytes, delta: int) -> bytes:
    """Adjust all stco (32-bit) and co64 (64-bit) chunk offsets in a `moov` box by `delta` bytes."""
    if delta == 0:
        return moov_bytes
    ba = bytearray(moov_bytes)

    def _walk(start: int, end: int) -> None:
        for btype, _bs, ps, be in _iter_mp4_boxes(ba, start, end):
            if btype in {b"moov", b"trak", b"mdia", b"minf", b"stbl"}:
                _walk(ps, be)
            elif btype == b"stco" and ps + 8 <= be:
                cnt = struct.unpack(">I", ba[ps + 4 : ps + 8])[0]
                off = ps + 8
                for _ in range(cnt):
                    if off + 4 > be:
                        break
                    old_val = struct.unpack(">I", ba[off : off + 4])[0]
                    struct.pack_into(">I", ba, off, max(0, old_val + delta))
                    off += 4
            elif btype == b"co64" and ps + 8 <= be:
                cnt = struct.unpack(">I", ba[ps + 4 : ps + 8])[0]
                off = ps + 8
                for _ in range(cnt):
                    if off + 8 > be:
                        break
                    old_val = struct.unpack(">Q", ba[off : off + 8])[0]
                    struct.pack_into(">Q", ba, off, max(0, old_val + delta))
                    off += 8

    _walk(8, len(ba))
    return bytes(ba)


def read_mp4_box_video_dimensions(mp4_path: Path) -> dict[str, int]:
    """
    Read raw ISO BMFF `tkhd`, `avc1`/`avc3`, and `avcC` (SPS) dimensions directly from `moov`
    in < 1ms without reading `mdat` into memory.
    """
    res = {
        "tkhd_width": 0,
        "tkhd_height": 0,
        "avc1_width": 0,
        "avc1_height": 0,
        "avcc_width": 0,
        "avcc_height": 0,
    }
    if not mp4_path.is_file() or mp4_path.stat().st_size < 16:
        return res
    try:
        with open(mp4_path, "rb") as f:
            top_boxes = _scan_file_top_boxes(f)
            moov_box = next((b for b in top_boxes if b[0] == b"moov"), None)
            if moov_box is None:
                return res
            _, moov_start, moov_ps, moov_end = moov_box
            f.seek(moov_start)
            moov = f.read(moov_end - moov_start)

        hdr_off = moov_ps - moov_start
        for btype, _bs, ps, be in _iter_mp4_boxes(moov, hdr_off, len(moov)):
            if btype != b"trak":
                continue
            trak_children = _iter_mp4_boxes(moov, ps, be)
            mdia = next((b for b in trak_children if b[0] == b"mdia"), None)
            if mdia is None:
                continue
            hdlr = next((b for b in _iter_mp4_boxes(moov, mdia[2], mdia[3]) if b[0] == b"hdlr"), None)
            if hdlr is None or hdlr[2] + 12 > hdlr[3] or moov[hdlr[2] + 8 : hdlr[2] + 12] != b"vide":
                continue

            tkhd = next((b for b in trak_children if b[0] == b"tkhd"), None)
            if tkhd is not None and tkhd[2] + 84 <= tkhd[3]:
                ver = moov[tkhd[2]]
                w_off = tkhd[2] + (88 if ver == 1 else 76)
                if w_off + 8 <= tkhd[3]:
                    tw, th = struct.unpack(">II", moov[w_off : w_off + 8])
                    res["tkhd_width"] = tw >> 16
                    res["tkhd_height"] = th >> 16

            minf = next((b for b in _iter_mp4_boxes(moov, mdia[2], mdia[3]) if b[0] == b"minf"), None)
            stbl = next((b for b in _iter_mp4_boxes(moov, minf[2], minf[3]) if b[0] == b"stbl"), None) if minf else None
            stsd = next((b for b in _iter_mp4_boxes(moov, stbl[2], stbl[3]) if b[0] == b"stsd"), None) if stbl else None
            if stsd and stsd[2] + 8 < stsd[3]:
                avc_entry = next(
                    (b for b in _iter_mp4_boxes(moov, stsd[2] + 8, stsd[3]) if b[0] in {b"avc1", b"avc3"}),
                    None,
                )
                if avc_entry and avc_entry[2] + 78 <= avc_entry[3]:
                    aw, ah = struct.unpack(">HH", moov[avc_entry[2] + 24 : avc_entry[2] + 28])
                    res["avc1_width"] = int(aw)
                    res["avc1_height"] = int(ah)
                    avcc_box = next(
                        (b for b in _iter_mp4_boxes(moov, avc_entry[2] + 78, avc_entry[3]) if b[0] == b"avcC"),
                        None,
                    )
                    if avcc_box:
                        sps_bytes, _ = extract_h264_sps_pps(moov[avcc_box[2] : avcc_box[3]])
                        first_sps = sps_bytes.split(b"|")[0] if sps_bytes else b""
                        dims = parse_h264_sps_dimensions(first_sps)
                        if dims:
                            res["avcc_width"], res["avcc_height"] = dims
            break
    except Exception:
        pass
    return res


def _build_avcc_record(sps_nal: bytes, pps_nal: bytes, nal_len_size: int = 4) -> bytes:
    """Build an ISO/IEC 14496-15 AVCDecoderConfigurationRecord payload from clean SPS and PPS NAL units."""
    profile_idc = sps_nal[1]
    compat = sps_nal[2]
    level_idc = sps_nal[3]
    out = bytearray([
        0x01,
        profile_idc,
        compat,
        level_idc,
        0xFC | ((max(1, min(4, nal_len_size)) - 1) & 0x03),
        0xE0 | 0x01,
    ])
    out.extend(struct.pack(">H", len(sps_nal)))
    out.extend(sps_nal)
    out.append(0x01)
    out.extend(struct.pack(">H", len(pps_nal)))
    out.extend(pps_nal)
    if profile_idc in {100, 110, 122, 144}:
        info = parse_h264_sps_full_info(sps_nal)
        if info:
            out.extend([
                0xFC | (int(info.get("chroma_format_idc", 1)) & 0x03),
                0xF8 | (int(info.get("bit_depth_luma_minus8", 0)) & 0x07),
                0xF8 | (int(info.get("bit_depth_chroma_minus8", 0)) & 0x07),
                0x00,
            ])
    return bytes(out)


def _compute_mp4_sample_layout(
    moov: bytes,
    stsz: tuple[bytes, int, int, int],
    stco: tuple[bytes, int, int, int],
    stsc: tuple[bytes, int, int, int],
    *,
    max_samples: int | None = None,
) -> tuple[int, list[int], list[int]]:
    """Compute `(total_sample_count, sample_offsets, sample_sizes)` from `stsz`, `stco`/`co64`, and `stsc`."""
    def_sz, sample_count = struct.unpack(">II", moov[stsz[2] + 4 : stsz[2] + 12])
    if sample_count <= 0:
        return 0, [], []
    limit_n = min(sample_count, max_samples) if max_samples is not None else sample_count
    if def_sz > 0:
        sample_sizes = [def_sz] * limit_n
    else:
        sample_sizes = list(struct.unpack(f">{limit_n}I", moov[stsz[2] + 12 : stsz[2] + 12 + 4 * limit_n]))

    chunk_cnt = struct.unpack(">I", moov[stco[2] + 4 : stco[2] + 8])[0]
    if stco[0] == b"stco":
        chunk_offsets = list(struct.unpack(f">{chunk_cnt}I", moov[stco[2] + 8 : stco[2] + 8 + 4 * chunk_cnt]))
    else:
        chunk_offsets = list(struct.unpack(f">{chunk_cnt}Q", moov[stco[2] + 8 : stco[2] + 8 + 8 * chunk_cnt]))

    stsc_cnt = struct.unpack(">I", moov[stsc[2] + 4 : stsc[2] + 8])[0]
    stsc_entries: list[tuple[int, int]] = []
    for idx_e in range(stsc_cnt):
        e_off = stsc[2] + 8 + idx_e * 12
        first_chunk, spc, _sdi = struct.unpack(">III", moov[e_off : e_off + 12])
        stsc_entries.append((first_chunk, spc))

    if not stsc_entries or not chunk_offsets:
        return sample_count, [], []

    sample_offsets: list[int] = []
    s_cursor = 0
    for c_idx in range(chunk_cnt):
        c_num = c_idx + 1
        spc = stsc_entries[0][1]
        for fc, cand_spc in stsc_entries:
            if fc <= c_num:
                spc = cand_spc
            else:
                break
        byte_cur = chunk_offsets[c_idx]
        for _ in range(spc):
            if s_cursor >= limit_n:
                break
            sample_offsets.append(byte_cur)
            byte_cur += sample_sizes[s_cursor]
            s_cursor += 1
        if s_cursor >= limit_n:
            break
    return sample_count, sample_offsets, sample_sizes


def patch_mp4_video_header_from_inband_sps(mp4_path: Path, output_path: Path | None = None) -> bool:
    """
    Losslessly synchronize an MP4's `tkhd` (track display size), `avc1` (VisualSampleEntry size & `pasp`),
    and `avcC` (SPS/PPS decoder config) with the actual H.264 SPS/PPS NAL units inside `mdat`!

    This solves the legacy broken-MP4 bug where stripping a leading 640x480 intro with `-c copy` left
    stale 640x480 `tkhd`/`avc1`/`avcC` boxes in `moov`, breaking HTML5 `<video>` sizing and `ctts` POC parsing.
    """
    if not mp4_path.is_file() or mp4_path.stat().st_size < 32:
        return False

    with open(mp4_path, "rb") as f:
        top_boxes = _scan_file_top_boxes(f)
        moov_box = next((b for b in top_boxes if b[0] == b"moov"), None)
        mdat_box = next((b for b in top_boxes if b[0] == b"mdat"), None)
        if moov_box is None or mdat_box is None:
            return False
        _, moov_start, moov_ps, moov_end = moov_box
        _, mdat_start, _, _ = mdat_box
        f.seek(moov_start)
        moov = f.read(moov_end - moov_start)

        hdr_off = moov_ps - moov_start
        new_moov_children: list[bytes] = []
        patched_any = False

        for btype, bs, ps, be in _iter_mp4_boxes(moov, hdr_off, len(moov)):
            if btype != b"trak" or patched_any:
                new_moov_children.append(moov[bs:be])
                continue

            trak_children = _iter_mp4_boxes(moov, ps, be)
            mdia = next((b for b in trak_children if b[0] == b"mdia"), None)
            if mdia is None:
                new_moov_children.append(moov[bs:be])
                continue
            hdlr = next((b for b in _iter_mp4_boxes(moov, mdia[2], mdia[3]) if b[0] == b"hdlr"), None)
            if hdlr is None or hdlr[2] + 12 > hdlr[3] or moov[hdlr[2] + 8 : hdlr[2] + 12] != b"vide":
                new_moov_children.append(moov[bs:be])
                continue

            minf = next((b for b in _iter_mp4_boxes(moov, mdia[2], mdia[3]) if b[0] == b"minf"), None)
            stbl = next((b for b in _iter_mp4_boxes(moov, minf[2], minf[3]) if b[0] == b"stbl"), None) if minf else None
            if minf is None or stbl is None:
                new_moov_children.append(moov[bs:be])
                continue

            stbl_children = _iter_mp4_boxes(moov, stbl[2], stbl[3])
            stsd = next((b for b in stbl_children if b[0] == b"stsd"), None)
            stsc = next((b for b in stbl_children if b[0] == b"stsc"), None)
            stsz = next((b for b in stbl_children if b[0] == b"stsz"), None)
            stco = next((b for b in stbl_children if b[0] in {b"stco", b"co64"}), None)
            if not (stsd and stsc and stsz and stco) or stsd[2] + 8 >= stsd[3]:
                new_moov_children.append(moov[bs:be])
                continue

            stsd_entries = _iter_mp4_boxes(moov, stsd[2] + 8, stsd[3])
            avc_entry = next((b for b in stsd_entries if b[0] in {b"avc1", b"avc3"}), None)
            if avc_entry is None or avc_entry[2] + 78 > avc_entry[3]:
                new_moov_children.append(moov[bs:be])
                continue
            avcc_box = next(
                (b for b in _iter_mp4_boxes(moov, avc_entry[2] + 78, avc_entry[3]) if b[0] == b"avcC"),
                None,
            )
            if avcc_box is None:
                new_moov_children.append(moov[bs:be])
                continue
            avcc_payload = moov[avcc_box[2] : avcc_box[3]]
            if len(avcc_payload) < 7 or avcc_payload[0] != 1:
                new_moov_children.append(moov[bs:be])
                continue

            nal_len_size = (avcc_payload[4] & 0x03) + 1
            old_sps_joined, old_pps_joined = extract_h264_sps_pps(avcc_payload)
            old_sps = old_sps_joined.split(b"|")[0] if old_sps_joined else b""
            old_pps = old_pps_joined.split(b"|")[0] if old_pps_joined else b""

            # Scan the first up-to-30 video samples in `mdat` for in-band SPS (type 7) & PPS (type 8)
            _total_sc, sample_offsets, sample_sizes = _compute_mp4_sample_layout(
                moov, stsz, stco, stsc, max_samples=30
            )
            inband_sps = b""
            inband_pps = b""
            for soff, ssz in zip(sample_offsets, sample_sizes):
                if ssz <= nal_len_size:
                    continue
                f.seek(soff)
                sbuf = f.read(min(ssz, 262144))
                pos = 0
                while pos + nal_len_size < len(sbuf):
                    nlen = int.from_bytes(sbuf[pos : pos + nal_len_size], "big")
                    pos += nal_len_size
                    if nlen <= 0 or pos + nlen > len(sbuf):
                        break
                    ntype = sbuf[pos] & 0x1F
                    if ntype == 7 and not inband_sps:
                        inband_sps = sbuf[pos : pos + nlen]
                    elif ntype == 8 and not inband_pps:
                        inband_pps = sbuf[pos : pos + nlen]
                    pos += nlen
                if inband_sps and inband_pps:
                    break

            eff_sps = inband_sps or old_sps
            eff_pps = inband_pps or old_pps
            dims = parse_h264_sps_dimensions(eff_sps)
            if not dims:
                new_moov_children.append(moov[bs:be])
                continue
            true_w, true_h = dims

            cur_avc_w, cur_avc_h = struct.unpack(">HH", moov[avc_entry[2] + 24 : avc_entry[2] + 28])
            tkhd = next((b for b in trak_children if b[0] == b"tkhd"), None)
            cur_tkhd_w, cur_tkhd_h = true_w, true_h
            tkhd_w_off = -1
            if tkhd is not None and tkhd[2] + 84 <= tkhd[3]:
                ver = moov[tkhd[2]]
                tkhd_w_off = tkhd[2] + (88 if ver == 1 else 76)
                if tkhd_w_off + 8 <= tkhd[3]:
                    tw_raw, th_raw = struct.unpack(">II", moov[tkhd_w_off : tkhd_w_off + 8])
                    cur_tkhd_w, cur_tkhd_h = tw_raw >> 16, th_raw >> 16

            need_avcc_update = bool(eff_sps and eff_pps and (eff_sps != old_sps or eff_pps != old_pps))
            need_avc1_update = (cur_avc_w != true_w) or (cur_avc_h != true_h)
            need_tkhd_update = (cur_tkhd_w != true_w) or (cur_tkhd_h != true_h)

            if not (need_avcc_update or need_avc1_update or need_tkhd_update):
                new_moov_children.append(moov[bs:be])
                continue

            # 1. Patch avc1/avc3 header + child boxes (`avcC`, plus `pasp` -> 1:1 when resolution changed)
            avc_fixed_hdr = bytearray(moov[avc_entry[2] : avc_entry[2] + 78])
            struct.pack_into(">HH", avc_fixed_hdr, 24, true_w, true_h)

            new_avcc_payload = (
                _build_avcc_record(eff_sps, eff_pps, nal_len_size=nal_len_size) if need_avcc_update else avcc_payload
            )
            new_avcc_box = struct.pack(">I4s", 8 + len(new_avcc_payload), b"avcC") + new_avcc_payload

            avc_child_parts: list[bytes] = []
            for cb_type, cb_bs, _cb_ps, cb_be in _iter_mp4_boxes(moov, avc_entry[2] + 78, avc_entry[3]):
                if cb_type == b"avcC":
                    avc_child_parts.append(new_avcc_box)
                elif cb_type == b"pasp" and need_avc1_update:
                    avc_child_parts.append(struct.pack(">I4sII", 16, b"pasp", 1, 1))
                else:
                    avc_child_parts.append(moov[cb_bs:cb_be])

            new_avc_body = bytes(avc_fixed_hdr) + b"".join(avc_child_parts)
            new_avc_entry = struct.pack(">I4s", 8 + len(new_avc_body), avc_entry[0]) + new_avc_body

            new_stsd_body = moov[stsd[2] : stsd[2] + 8] + b"".join(
                new_avc_entry if eb[1] == avc_entry[1] else moov[eb[1] : eb[3]] for eb in stsd_entries
            )
            new_stsd = struct.pack(">I4s", 8 + len(new_stsd_body), b"stsd") + new_stsd_body

            new_stbl_body = b"".join(
                new_stsd if sb[0] == b"stsd" else moov[sb[1] : sb[3]] for sb in stbl_children
            )
            new_stbl = struct.pack(">I4s", 8 + len(new_stbl_body), b"stbl") + new_stbl_body

            new_minf_body = b"".join(
                new_stbl if mb[0] == b"stbl" else moov[mb[1] : mb[3]]
                for mb in _iter_mp4_boxes(moov, minf[2], minf[3])
            )
            new_minf = struct.pack(">I4s", 8 + len(new_minf_body), b"minf") + new_minf_body

            new_mdia_body = b"".join(
                new_minf if db[0] == b"minf" else moov[db[1] : db[3]]
                for db in _iter_mp4_boxes(moov, mdia[2], mdia[3])
            )
            new_mdia = struct.pack(">I4s", 8 + len(new_mdia_body), b"mdia") + new_mdia_body

            # 2. Patch `tkhd` 16.16 fixed-point width & height
            trak_parts: list[bytes] = []
            for tb_type, tb_bs, tb_ps, tb_be in trak_children:
                if tb_type == b"mdia":
                    trak_parts.append(new_mdia)
                elif tb_type == b"tkhd" and tkhd_w_off >= tb_ps and tkhd_w_off + 8 <= tb_be:
                    tkhd_ba = bytearray(moov[tb_bs:tb_be])
                    rel_off = tkhd_w_off - tb_bs
                    struct.pack_into(">II", tkhd_ba, rel_off, true_w << 16, true_h << 16)
                    trak_parts.append(bytes(tkhd_ba))
                else:
                    trak_parts.append(moov[tb_bs:tb_be])

            new_trak_body = b"".join(trak_parts)
            new_trak = struct.pack(">I4s", 8 + len(new_trak_body), b"trak") + new_trak_body
            new_moov_children.append(new_trak)
            patched_any = True

    if not patched_any:
        return False

    new_moov_body = b"".join(new_moov_children)
    new_moov = struct.pack(">I4s", 8 + len(new_moov_body), b"moov") + new_moov_body
    if moov_start < mdat_start:
        size_delta = len(new_moov) - (moov_end - moov_start)
        new_moov = _shift_chunk_offsets_in_moov(new_moov, size_delta)

    dest = output_path or mp4_path
    _write_replaced_moov_streaming(mp4_path, dest, moov_start, moov_end, new_moov)
    return True


def rebuild_mp4_ctts_from_h264_poc(mp4_path: Path, output_path: Path | None = None) -> bool:
    """
    Layer 3 Recovery: Losslessly rebuild a broken/missing MP4 `ctts` box directly from
    H.264 SPS + slice header `pic_order_cnt_lsb` (POC) without re-encoding video or audio!
    Uses `mmap` + streamed 8 MB chunk output so even multi-GB 1080p MP4 files use < 25 MB RAM.
    """
    if not mp4_path.is_file() or mp4_path.stat().st_size < 32:
        return False

    with open(mp4_path, "rb") as f:
        top_boxes = _scan_file_top_boxes(f)
        moov_box = next((b for b in top_boxes if b[0] == b"moov"), None)
        mdat_box = next((b for b in top_boxes if b[0] == b"mdat"), None)
        if moov_box is None or mdat_box is None:
            return False

        _, moov_start, moov_ps, moov_end = moov_box
        _, mdat_start, _, _ = mdat_box
        f.seek(moov_start)
        moov = f.read(moov_end - moov_start)
        hdr_off = moov_ps - moov_start

        new_traks: list[bytes] = []
        rebuilt_any = False

        with mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as mm:
            file_len = len(mm)
            for btype, bs, ps, be in _iter_mp4_boxes(moov, hdr_off, len(moov)):
                if btype != b"trak" or rebuilt_any:
                    new_traks.append(moov[bs:be])
                    continue

                mdia = next((b for b in _iter_mp4_boxes(moov, ps, be) if b[0] == b"mdia"), None)
                if mdia is None:
                    new_traks.append(moov[bs:be])
                    continue
                hdlr = next((b for b in _iter_mp4_boxes(moov, mdia[2], mdia[3]) if b[0] == b"hdlr"), None)
                if hdlr is None or hdlr[2] + 12 > hdlr[3] or moov[hdlr[2] + 8 : hdlr[2] + 12] != b"vide":
                    new_traks.append(moov[bs:be])
                    continue

                minf = next((b for b in _iter_mp4_boxes(moov, mdia[2], mdia[3]) if b[0] == b"minf"), None)
                if minf is None:
                    new_traks.append(moov[bs:be])
                    continue
                stbl = next((b for b in _iter_mp4_boxes(moov, minf[2], minf[3]) if b[0] == b"stbl"), None)
                if stbl is None:
                    new_traks.append(moov[bs:be])
                    continue

                stbl_children = _iter_mp4_boxes(moov, stbl[2], stbl[3])
                stsd = next((b for b in stbl_children if b[0] == b"stsd"), None)
                stts = next((b for b in stbl_children if b[0] == b"stts"), None)
                stsc = next((b for b in stbl_children if b[0] == b"stsc"), None)
                stsz = next((b for b in stbl_children if b[0] == b"stsz"), None)
                stco = next((b for b in stbl_children if b[0] in {b"stco", b"co64"}), None)
                if not (stsd and stts and stsc and stsz and stco):
                    new_traks.append(moov[bs:be])
                    continue

                # 1. Extract avcC from stsd -> avc1/avc3 -> avcC
                entry_boxes = _iter_mp4_boxes(moov, stsd[2] + 8, stsd[3])
                avc_entry = next((b for b in entry_boxes if b[0] in {b"avc1", b"avc3"}), None)
                if avc_entry is None or avc_entry[2] + 78 > avc_entry[3]:
                    new_traks.append(moov[bs:be])
                    continue
                avcc_box = next(
                    (b for b in _iter_mp4_boxes(moov, avc_entry[2] + 78, avc_entry[3]) if b[0] == b"avcC"),
                    None,
                )
                if avcc_box is None:
                    new_traks.append(moov[bs:be])
                    continue
                avcc_payload = moov[avcc_box[2] : avcc_box[3]]
                if len(avcc_payload) < 7 or avcc_payload[0] != 1:
                    new_traks.append(moov[bs:be])
                    continue
                nal_len_size = (avcc_payload[4] & 0x03) + 1
                sps_bytes, _ = extract_h264_sps_pps(avcc_payload)
                first_sps = sps_bytes.split(b"|")[0] if sps_bytes else b""
                sps_info = parse_h264_sps_poc_params(first_sps)
                if sps_info is None:
                    new_traks.append(moov[bs:be])
                    continue

                # 2-4. Compute sample layout
                sample_count, sample_offsets, sample_sizes = _compute_mp4_sample_layout(
                    moov, stsz, stco, stsc
                )
                if sample_count <= 1 or len(sample_offsets) != sample_count:
                    new_traks.append(moov[bs:be])
                    continue

                # 5. Parse stts -> DTS[0..sample_count-1]
                stts_cnt = struct.unpack(">I", moov[stts[2] + 4 : stts[2] + 8])[0]
                dts_list: list[int] = []
                cur_dts = 0
                for idx_t in range(stts_cnt):
                    t_off = stts[2] + 8 + idx_t * 8
                    sc, sdelta = struct.unpack(">II", moov[t_off : t_off + 8])
                    for _ in range(sc):
                        dts_list.append(cur_dts)
                        cur_dts += sdelta
                if len(dts_list) < sample_count:
                    last_delta = (dts_list[-1] - dts_list[-2]) if len(dts_list) >= 2 else 1000
                    while len(dts_list) < sample_count:
                        dts_list.append(cur_dts)
                        cur_dts += last_delta
                dts_list = dts_list[:sample_count]

                # 6. Extract H.264 POC per sample across IDR-delimited GOPs
                max_poc_lsb = 1 << int(sps_info["log2_max_poc_lsb"])
                prev_poc_msb = 0
                prev_poc_lsb = 0
                gops: list[list[tuple[int, int]]] = []
                cur_gop: list[tuple[int, int]] = []

                parse_failed = False
                for s_idx in range(sample_count):
                    soff = sample_offsets[s_idx]
                    ssz = sample_sizes[s_idx]
                    pos = soff
                    end_s = soff + ssz
                    found_slice: tuple[bool, int, int] | None = None
                    while pos + nal_len_size < end_s and pos + nal_len_size < file_len:
                        nlen = int.from_bytes(mm[pos : pos + nal_len_size], "big")
                        pos += nal_len_size
                        if nlen <= 0 or pos + nlen > file_len:
                            break
                        ntype = mm[pos] & 0x1F
                        if ntype in (1, 5):
                            found_slice = parse_h264_slice_poc_lsb(mm[pos : pos + min(nlen, 64)], sps_info)
                            break
                        pos += nlen
                    if found_slice is None:
                        parse_failed = True
                        break
                    is_idr, nal_ref_idc, poc_lsb = found_slice
                    if is_idr:
                        if cur_gop:
                            gops.append(cur_gop)
                            cur_gop = []
                        prev_poc_msb = 0
                        prev_poc_lsb = 0
                        poc_msb = 0
                    else:
                        if (poc_lsb < prev_poc_lsb) and ((prev_poc_lsb - poc_lsb) >= (max_poc_lsb // 2)):
                            poc_msb = prev_poc_msb + max_poc_lsb
                        elif (poc_lsb > prev_poc_lsb) and ((poc_lsb - prev_poc_lsb) > (max_poc_lsb // 2)):
                            poc_msb = prev_poc_msb - max_poc_lsb
                        else:
                            poc_msb = prev_poc_msb
                    full_poc = poc_msb + poc_lsb
                    if nal_ref_idc != 0:
                        prev_poc_msb = poc_msb
                        prev_poc_lsb = poc_lsb
                    cur_gop.append((s_idx, full_poc))

                if parse_failed:
                    new_traks.append(moov[bs:be])
                    continue
                if cur_gop:
                    gops.append(cur_gop)

                # 7. Map sorted POC rank within each GOP to clean display slots
                #    (also repairing collapsed 1-tick `stts` B-frame bursts caused by legacy `+igndts` / MKV-to-MP4 muxing,
                #     while NEVER letting a mid-GOP network stall inflate global `cts_delay` across the entire video!)
                total_track_ticks = cur_dts
                clean_dts = list(dts_list)
                base_pts = [0] * sample_count
                rebuilt_stts = False

                sample_deltas = [
                    dts_list[i + 1] - dts_list[i]
                    for i in range(min(sample_count - 1, 500))
                    if dts_list[i + 1] > dts_list[i]
                ]
                non_burst_deltas = sorted(d for d in sample_deltas if d >= 10)
                if non_burst_deltas:
                    global_med_delta = non_burst_deltas[len(non_burst_deltas) // 2]
                elif sample_deltas:
                    s_sd = sorted(sample_deltas)
                    global_med_delta = s_sd[len(s_sd) // 2]
                else:
                    global_med_delta = max(1, int(round(total_track_ticks / max(1, sample_count))))
                max_reorder_ticks = max(4, global_med_delta * 6)

                for g_idx, gop in enumerate(gops):
                    k = len(gop)
                    g_start_ticks = dts_list[gop[0][0]]
                    g_end_ticks = (
                        dts_list[gops[g_idx + 1][0][0]] if (g_idx + 1 < len(gops)) else total_track_ticks
                    )
                    if g_end_ticks <= g_start_ticks:
                        g_end_ticks = g_start_ticks + k * global_med_delta
                    orig_deltas = [
                        dts_list[gop[j + 1][0]] - dts_list[gop[j][0]] for j in range(k - 1)
                    ]
                    sorted_od = sorted(orig_deltas)
                    gop_med_delta = sorted_od[len(sorted_od) // 2] if sorted_od else global_med_delta
                    burst_thresh = max(2, int(max(gop_med_delta, global_med_delta) * 0.08))
                    has_collapsed_burst = (
                        k >= 3
                        and max(gop_med_delta, global_med_delta) >= 20
                        and any(d <= burst_thresh for d in orig_deltas)
                    )
                    if has_collapsed_burst:
                        rebuilt_stts = True
                        # Cap trailing gap so a network stall between GOPs isn't smeared into frame timing
                        last_gop_dts = dts_list[gop[-1][0]]
                        raw_tail_gap = g_end_ticks - last_gop_dts
                        eff_end = (
                            last_gop_dts + min(raw_tail_gap, max(global_med_delta * 2, gop_med_delta * 2))
                            if raw_tail_gap > max(global_med_delta * 4, 20)
                            else g_end_ticks
                        )
                        g_span = max(k, eff_end - g_start_ticks)
                        for j, (s_idx, _poc) in enumerate(gop):
                            clean_dts[s_idx] = g_start_ticks + int(round(j * g_span / k))
                        gop_dts_slots = [g_start_ticks + int(round(r * g_span / k)) for r in range(k)]
                    else:
                        gop_dts_slots = sorted(clean_dts[idx] for idx, _poc in gop)

                    ranked = sorted(gop, key=lambda item: (item[1], item[0]))
                    prev_slot_pts: int | None = None
                    for rank, (s_idx, _poc) in enumerate(ranked):
                        slot_pts = gop_dts_slots[rank]
                        min_allowed = clean_dts[s_idx] - max_reorder_ticks
                        if slot_pts < min_allowed:
                            slot_pts = min_allowed
                        if prev_slot_pts is not None and slot_pts <= prev_slot_pts:
                            slot_pts = prev_slot_pts + max(1, global_med_delta)
                        base_pts[s_idx] = slot_pts
                        prev_slot_pts = slot_pts

                new_stts_box: bytes | None = None
                if rebuilt_stts:
                    stts_deltas: list[int] = []
                    acc_dts = 0
                    realigned_dts: list[int] = []
                    for i in range(sample_count):
                        realigned_dts.append(acc_dts)
                        if i + 1 < sample_count:
                            d_val = max(1, clean_dts[i + 1] - acc_dts)
                        else:
                            rem_ticks = total_track_ticks - acc_dts
                            fallback_last = stts_deltas[-1] if stts_deltas else max(1, int(round(total_track_ticks / sample_count)))
                            d_val = rem_ticks if rem_ticks > 0 else max(1, fallback_last)
                        stts_deltas.append(d_val)
                        acc_dts += d_val
                    clean_dts = realigned_dts

                    stts_rle: list[tuple[int, int]] = []
                    for d_val in stts_deltas:
                        if stts_rle and stts_rle[-1][1] == d_val:
                            stts_rle[-1] = (stts_rle[-1][0] + 1, d_val)
                        else:
                            stts_rle.append((1, d_val))
                    stts_payload = bytearray(struct.pack(">II", 0, len(stts_rle)))
                    for cnt_s, d_s in stts_rle:
                        stts_payload.extend(struct.pack(">II", cnt_s, d_s))
                    new_stts_box = struct.pack(">I4s", 8 + len(stts_payload), b"stts") + bytes(stts_payload)

                min_diff = min(base_pts[i] - clean_dts[i] for i in range(sample_count))
                cts_delay = -min_diff if min_diff < 0 else 0
                ctts_offsets = [(base_pts[i] + cts_delay) - clean_dts[i] for i in range(sample_count)]

                rle: list[tuple[int, int]] = []
                for off_val in ctts_offsets:
                    if rle and rle[-1][1] == off_val:
                        rle[-1] = (rle[-1][0] + 1, off_val)
                    else:
                        rle.append((1, off_val))

                ctts_payload = bytearray()
                ctts_payload.extend(struct.pack(">II", 0, len(rle)))
                for cnt_v, off_v in rle:
                    ctts_payload.extend(struct.pack(">II", cnt_v, off_v))
                new_ctts_box = struct.pack(">I4s", 8 + len(ctts_payload), b"ctts") + bytes(ctts_payload)

                stbl_parts: list[bytes] = []
                inserted_ctts = False
                for c_type, c_bs, _c_ps, c_be in stbl_children:
                    if c_type == b"ctts":
                        continue
                    if c_type == b"stts":
                        stbl_parts.append(new_stts_box if new_stts_box is not None else moov[c_bs:c_be])
                        stbl_parts.append(new_ctts_box)
                        inserted_ctts = True
                        continue
                    stbl_parts.append(moov[c_bs:c_be])
                if not inserted_ctts:
                    stbl_parts.append(new_ctts_box)
                new_stbl_body = b"".join(stbl_parts)
                new_stbl = struct.pack(">I4s", 8 + len(new_stbl_body), b"stbl") + new_stbl_body

                minf_body = b"".join(
                    new_stbl if cb[0] == b"stbl" else moov[cb[1] : cb[3]]
                    for cb in _iter_mp4_boxes(moov, minf[2], minf[3])
                )
                new_minf = struct.pack(">I4s", 8 + len(minf_body), b"minf") + minf_body

                mdia_body = b"".join(
                    new_minf if cb[0] == b"minf" else moov[cb[1] : cb[3]]
                    for cb in _iter_mp4_boxes(moov, mdia[2], mdia[3])
                )
                new_mdia = struct.pack(">I4s", 8 + len(mdia_body), b"mdia") + mdia_body

                trak_body = b"".join(
                    new_mdia if cb[0] == b"mdia" else moov[cb[1] : cb[3]]
                    for cb in _iter_mp4_boxes(moov, ps, be)
                    if cb[0] != b"edts"
                )
                new_trak = struct.pack(">I4s", 8 + len(trak_body), b"trak") + trak_body
                new_traks.append(new_trak)
                rebuilt_any = True

    if not rebuilt_any:
        return False

    new_moov_body = b"".join(new_traks)
    new_moov = struct.pack(">I4s", 8 + len(new_moov_body), b"moov") + new_moov_body

    if moov_start < mdat_start:
        size_delta = len(new_moov) - (moov_end - moov_start)
        new_moov = _shift_chunk_offsets_in_moov(new_moov, size_delta)

    dest = output_path or mp4_path
    _write_replaced_moov_streaming(mp4_path, dest, moov_start, moov_end, new_moov)
    return True


def is_mp4_already_clean(
    mp4_path: Path,
    intro_store: IntroFingerprintStore | None = None,
) -> tuple[bool, Mp4SanityReport]:
    """
    Fast pre-check before repairing an existing `.mp4`:
      - Verifies raw `tkhd` / `avc1` / `avcC` boxes match `t=0` start frame AND mid-stream frame resolution.
      - Verifies decoded frame `pts_time` increases strictly (`0` B-frame PTS inversions) at BOTH `t=0` and mid-stream.
      - Returns `(True, report)` when the `.mp4` is already 100% healthy so Colab skips re-uploading (`0` Drive quota wasted).
    """
    rep = verify_mp4_sanity(mp4_path, sample_frames=30, check_start_frames=True)
    if not rep.ok:
        return False, rep
    store = intro_store or get_default_intro_store()
    try:
        spec = probe_detailed_stream_spec(mp4_path)
        dur = float(spec.get("duration") or 0.0)
        if 0.0 < dur <= DEFAULT_INTRO_SCAN_WINDOW_SECONDS:
            is_bl, bl_reason, _ = store.is_file_blacklisted(mp4_path, preprobed_spec=spec)
            if is_bl:
                rep.ok = False
                rep.error = f"Phát hiện Intro nằm trong danh sách đen ({bl_reason})"
                return False, rep
    except Exception:
        pass
    return True, rep


def repair_mp4_file_lossless(
    input_mp4: Path,
    output_mp4: Path,
    *,
    intro_store: IntroFingerprintStore | None = None,
    video_id: str = "",
) -> tuple[bool, str, Mp4SanityReport]:
    """
    Repair a previously merged broken `.mp4` file (stripping any leading mismatched intro,
    fixing `tkhd`/`avc1`/`avcC` headers, and rebuilding B-pyramid `ctts` PTS table losslessly).
    Returns `(changed, status_code, sanity_report)` where `status_code` is `'already_clean'` or `'repaired'`.
    """
    if not input_mp4.is_file() or input_mp4.stat().st_size <= 0:
        raise RuntimeError(f"File MP4 không tồn tại hoặc rỗng: {input_mp4}")

    already_clean, clean_rep = is_mp4_already_clean(input_mp4, intro_store=intro_store)
    if already_clean:
        if input_mp4.resolve() != output_mp4.resolve():
            output_mp4.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(str(input_mp4), str(output_mp4))
        return False, "already_clean", clean_rep

    from .merger import concat_to_mp4, get_last_mp4_sanity_report, intro_guard_context

    output_mp4.parent.mkdir(parents=True, exist_ok=True)
    same_path = input_mp4.resolve() == output_mp4.resolve()
    work_out = (
        output_mp4.with_name(f".repair_{os.getpid()}_{output_mp4.name}")
        if same_path
        else output_mp4
    )
    try:
        with intro_guard_context(intro_store, video_id=video_id or input_mp4.stem):
            concat_to_mp4([input_mp4], work_out)
        final_rep = verify_mp4_sanity(work_out, sample_frames=30, check_start_frames=True)
        last_rep = get_last_mp4_sanity_report()
        if last_rep is not None:
            final_rep.repaired_ctts = final_rep.repaired_ctts or last_rep.repaired_ctts
            final_rep.repaired_header = final_rep.repaired_header or last_rep.repaired_header
        if not final_rep.ok:
            raise Mp4SanityCheckError(final_rep.error or "MP4 sau khi sửa vẫn không vượt qua kiểm tra hậu kiểm.")
        if same_path:
            work_out.replace(output_mp4)
        return True, "repaired", final_rep
    except Exception:
        if same_path:
            work_out.unlink(missing_ok=True)
        raise


def _cli_main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="CTBCAP Intro Guard & Lossless B-Pyramid MP4 Repair CLI")
    parser.add_argument("--repair", nargs=2, metavar=("INPUT_MP4", "OUTPUT_MP4"), help="Losslessly repair a broken MP4")
    parser.add_argument("--check", metavar="MP4_PATH", help="Check MP4 header + B-frame PTS sanity and print JSON")
    args = parser.parse_args(argv)

    if args.check:
        p = Path(args.check)
        clean, rep = is_mp4_already_clean(p)
        print(json.dumps({"alreadyClean": clean, "report": asdict(rep)}, ensure_ascii=False))
        return 0 if clean else 2

    if args.repair:
        in_p = Path(args.repair[0])
        out_p = Path(args.repair[1])
        try:
            changed, status_code, rep = repair_mp4_file_lossless(in_p, out_p)
            print(json.dumps({"ok": True, "changed": changed, "status": status_code, "report": asdict(rep)}, ensure_ascii=False))
            return 0
        except Exception as exc:
            print(json.dumps({"ok": False, "error": str(exc)}, ensure_ascii=False), file=sys.stderr)
            return 1

    parser.print_help()
    return 1


if __name__ == "__main__":
    raise SystemExit(_cli_main())
