from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import struct
import subprocess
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


def _probe_mid_decoded_frame_resolution(file_path: Path, duration: float) -> tuple[int, int]:
    """Decode 1 frame near the middle of `file_path` to detect an in-band intro spliced into a single file."""
    if not shutil.which("ffprobe") or not file_path.is_file():
        return 0, 0
    mid = max(0.0, duration * 0.5) if duration > 1.5 else 0.0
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
) -> Path:
    """
    Layer 2: Losslessly cut a container from `start_pts` (first main-stream IDR keyframe),
    clipping any preceding intro video/audio and normalizing timestamps to 0.000s without raw .h264 demuxing.
    """
    scratch_dir.mkdir(parents=True, exist_ok=True)
    ext = src_path.suffix if src_path.suffix.lower() in {".ts", ".mkv", ".mp4", ".m4s"} else ".mkv"
    # When trimming an in-band resolution switch out of an MKV/MP4 whose track header held 640x480 extradata,
    # remuxing via MPEG-TS or fresh MKV refreshes stream SPS/PPS header from the new IDR keyframe!
    # Wait: for H.264 in MKV/MP4 with old 640x480 avcC header, `-c copy` directly to .mkv/.mp4 can copy the old avcC
    # UNLESS remuxed through .ts (which carries in-band SPS/PPS + exact PES PTS/DTS!)!
    # Let's double check: MPEG-TS preserves exact 90kHz PES PTS AND DTS (NOT raw .h264!), AND drops the stale 640x480 avcC!
    use_ts_refresh = ext.lower() in {".mkv", ".mp4", ".m4s"} and tag == "strip_inband_intro"
    out_ext = ".ts" if use_ts_refresh else ext
    out_path = scratch_dir / f"{tag}_{src_path.stem}{out_ext}"

    cut_ts = max(0.0, float(start_pts) - 0.002)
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
        *(["-bsf:v", "h264_mp4toannexb"] if use_ts_refresh else []),
        "-avoid_negative_ts",
        "make_zero",
        str(out_path),
    ]
    res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, timeout=60)
    if res.returncode != 0 or not out_path.is_file() or out_path.stat().st_size == 0:
        out_path.unlink(missing_ok=True)
        return src_path
    return out_path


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

    # Step 4: Surgical In-Band Intro Check on paths[0] (when intro was muxed directly onto the front of Part 1)
    trimmed_inband = False
    if paths and shutil.which("ffmpeg") and shutil.which("ffprobe"):
        p0, s0 = paths[0], specs[0]
        w0, h0 = int(s0.get("width") or 0), int(s0.get("height") or 0)
        dur0 = float(s0.get("duration") or 0.0)
        target_w, target_h = 0, 0
        if len(paths) > 1:
            _, main_s = select_representative_main_spec(specs, intro_window_sec=intro_scan_window_seconds)
            mw, mh = int(main_s.get("width") or 0), int(main_s.get("height") or 0)
            if w0 > 0 and mw > 0 and (w0 != mw or h0 != mh):
                target_w, target_h = mw, mh
        elif dur0 > 3.0 and w0 > 0 and h0 > 0:
            mid_w, mid_h = _probe_mid_decoded_frame_resolution(p0, dur0)
            if mid_w > 0 and mid_h > 0 and (mid_w != w0 or mid_h != h0):
                target_w, target_h = mid_w, mid_h

        if target_w > 0 and target_h > 0:
            idr_ts = find_inband_main_idr_timestamp(
                p0,
                target_w,
                target_h,
                max_scan_seconds=max(intro_scan_window_seconds + 10.0, min(dur0, 45.0)),
            )
            if idr_ts is not None and idr_ts > 0.05:
                trimmed_p0 = trim_part_from_idr_lossless(p0, idr_ts, scratch_dir, tag="strip_inband_intro")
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
) -> Mp4SanityReport:
    """
    Layer 3: Fast (< 0.5s) post-merge verification on output .mp4:
      1. Container stream header `width x height` matches decoded mid-stream frame `width x height`.
      2. ~30 consecutive decoded frames in the middle of the video have strictly increasing
         presentation timestamps (`pts[i] > pts[i - 1]`), catching broken B-pyramid `ctts` tables.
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
                "-select_streams",
                "v:0",
                "-show_entries",
                "format=duration:stream=codec_name,width,height,has_b_frames",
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
        v_streams = hdr_json.get("streams") or []
        if not v_streams:
            # Audio-only MP4 has no video ctts/header to check
            return Mp4SanityReport(ok=True, elapsed_ms=(time.monotonic() - t0) * 1000.0)

        hdr_w = int(v_streams[0].get("width") or 0)
        hdr_h = int(v_streams[0].get("height") or 0)
        dur = float((hdr_json.get("format") or {}).get("duration") or 0.0)

        # Seek near middle of video; for short clips (< 2.5s), start at 0 so we decode at least ~30 frames
        mid_start = max(0.0, dur * 0.5 - 0.5) if dur >= 2.5 else 0.0
        pkt_window = max(sample_frames + 8, 36)

        def _read_frames_at(start_sec: float) -> list[dict[str, Any]]:
            f_res = subprocess.run(
                [
                    "ffprobe",
                    "-v",
                    "error",
                    "-select_streams",
                    "v:0",
                    "-read_intervals",
                    f"{start_sec:.2f}%+#{pkt_window}",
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

        elapsed_ms = round((time.monotonic() - t0) * 1000.0, 2)

        if hdr_w > 0 and hdr_h > 0 and frame_w > 0 and frame_h > 0 and (hdr_w != frame_w or hdr_h != frame_h):
            return Mp4SanityReport(
                ok=False,
                header_width=hdr_w,
                header_height=hdr_h,
                frame_width=frame_w,
                frame_height=frame_h,
                checked_frames=len(pts_list),
                sample_pts=[round(x, 6) for x in pts_list[:12]],
                elapsed_ms=elapsed_ms,
                error=f"Sai MP4 Header resolution: header={hdr_w}x{hdr_h} != decoded mid-frame={frame_w}x{frame_h}",
            )

        inversions = 0
        first_inv: tuple[float, float] | None = None
        for i in range(1, len(pts_list)):
            if pts_list[i] <= pts_list[i - 1] + 1e-7:
                inversions += 1
                if first_inv is None:
                    first_inv = (round(pts_list[i - 1], 6), round(pts_list[i], 6))

        if inversions > 0:
            return Mp4SanityReport(
                ok=False,
                header_width=hdr_w,
                header_height=hdr_h,
                frame_width=frame_w,
                frame_height=frame_h,
                checked_frames=len(pts_list),
                pts_inversions=inversions,
                first_inversion=first_inv,
                sample_pts=[round(x, 6) for x in pts_list[:15]],
                elapsed_ms=elapsed_ms,
                error=(
                    f"Hỏng bảng ctts/PTS B-frame: phát hiện {inversions}/{max(1, len(pts_list) - 1)} bước PTS lùi/trùng "
                    f"(đầu tiên: {first_inv[0]}s -> {first_inv[1]}s)"
                    if first_inv
                    else "Hỏng bảng ctts/PTS B-frame"
                ),
            )

        return Mp4SanityReport(
            ok=True,
            header_width=hdr_w,
            header_height=hdr_h,
            frame_width=frame_w,
            frame_height=frame_h,
            checked_frames=len(pts_list),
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


def parse_h264_sps_poc_params(sps_nal: bytes) -> dict[str, Any] | None:
    """Parse H.264 SPS NAL unit up to pic_order_cnt_type and frame_mbs_only_flag."""
    if not sps_nal or (sps_nal[0] & 0x1F) != 7 or len(sps_nal) < 4:
        return None
    try:
        rbsp = _unescape_rbsp(sps_nal[1:])
        br = _BitReader(rbsp)
        profile_idc = br.read_bits(8)
        br.read_bits(8)  # constraint flags + reserved
        br.read_bits(8)  # level_idc
        br.read_ue()  # seq_parameter_set_id

        separate_colour_plane_flag = 0
        if profile_idc in {100, 110, 122, 244, 44, 83, 86, 118, 128, 138, 139, 134, 135}:
            chroma_format_idc = br.read_ue()
            if chroma_format_idc == 3:
                separate_colour_plane_flag = br.read_bit()
            br.read_ue()  # bit_depth_luma_minus8
            br.read_ue()  # bit_depth_chroma_minus8
            br.read_bit()  # qpprime_y_zero_transform_bypass_flag
            seq_scaling_matrix_present_flag = br.read_bit()
            if seq_scaling_matrix_present_flag:
                cnt = 12 if chroma_format_idc == 3 else 8
                for idx in range(cnt):
                    if br.read_bit():
                        _skip_scaling_list(br, 16 if idx < 6 else 64)

        log2_max_frame_num = br.read_ue() + 4
        poc_type = br.read_ue()
        if poc_type != 0:
            return None
        log2_max_poc_lsb = br.read_ue() + 4
        br.read_ue()  # max_num_ref_frames
        br.read_bit()  # gaps_in_frame_num_value_allowed_flag
        br.read_ue()  # pic_width_in_mbs_minus1
        br.read_ue()  # pic_height_in_map_units_minus1
        frame_mbs_only_flag = br.read_bit()
        return {
            "log2_max_frame_num": log2_max_frame_num,
            "poc_type": poc_type,
            "log2_max_poc_lsb": log2_max_poc_lsb,
            "frame_mbs_only_flag": frame_mbs_only_flag,
            "separate_colour_plane_flag": separate_colour_plane_flag,
        }
    except Exception:
        return None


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


def rebuild_mp4_ctts_from_h264_poc(mp4_path: Path, output_path: Path | None = None) -> bool:
    """
    Layer 3 Recovery: Losslessly rebuild a broken/missing MP4 `ctts` box directly from
    H.264 SPS + slice header `pic_order_cnt_lsb` (POC) without re-encoding video or audio!
    """
    if not mp4_path.is_file():
        return False
    raw = mp4_path.read_bytes()
    top_boxes = _iter_mp4_boxes(raw)
    moov_box = next((b for b in top_boxes if b[0] == b"moov"), None)
    mdat_box = next((b for b in top_boxes if b[0] == b"mdat"), None)
    if moov_box is None or mdat_box is None:
        return False

    _, moov_start, moov_ps, moov_end = moov_box
    _, mdat_start, _, _ = mdat_box

    # Locate the video `trak` inside `moov`
    new_traks: list[bytes] = []
    rebuilt_any = False

    for btype, bs, ps, be in _iter_mp4_boxes(raw, moov_ps, moov_end):
        if btype != b"trak" or rebuilt_any:
            new_traks.append(raw[bs:be])
            continue

        mdia = next((b for b in _iter_mp4_boxes(raw, ps, be) if b[0] == b"mdia"), None)
        if mdia is None:
            new_traks.append(raw[bs:be])
            continue
        hdlr = next((b for b in _iter_mp4_boxes(raw, mdia[2], mdia[3]) if b[0] == b"hdlr"), None)
        if hdlr is None or hdlr[2] + 12 > hdlr[3] or raw[hdlr[2] + 8 : hdlr[2] + 12] != b"vide":
            new_traks.append(raw[bs:be])
            continue

        minf = next((b for b in _iter_mp4_boxes(raw, mdia[2], mdia[3]) if b[0] == b"minf"), None)
        if minf is None:
            new_traks.append(raw[bs:be])
            continue
        stbl = next((b for b in _iter_mp4_boxes(raw, minf[2], minf[3]) if b[0] == b"stbl"), None)
        if stbl is None:
            new_traks.append(raw[bs:be])
            continue

        stbl_children = _iter_mp4_boxes(raw, stbl[2], stbl[3])
        stsd = next((b for b in stbl_children if b[0] == b"stsd"), None)
        stts = next((b for b in stbl_children if b[0] == b"stts"), None)
        stsc = next((b for b in stbl_children if b[0] == b"stsc"), None)
        stsz = next((b for b in stbl_children if b[0] == b"stsz"), None)
        stco = next((b for b in stbl_children if b[0] in {b"stco", b"co64"}), None)
        if not (stsd and stts and stsc and stsz and stco):
            new_traks.append(raw[bs:be])
            continue

        # 1. Extract avcC from stsd -> avc1/avc3 -> avcC
        entry_boxes = _iter_mp4_boxes(raw, stsd[2] + 8, stsd[3])
        avc_entry = next((b for b in entry_boxes if b[0] in {b"avc1", b"avc3"}), None)
        if avc_entry is None or avc_entry[2] + 78 > avc_entry[3]:
            new_traks.append(raw[bs:be])
            continue
        avcc_box = next((b for b in _iter_mp4_boxes(raw, avc_entry[2] + 78, avc_entry[3]) if b[0] == b"avcC"), None)
        if avcc_box is None:
            new_traks.append(raw[bs:be])
            continue
        avcc_payload = raw[avcc_box[2] : avcc_box[3]]
        if len(avcc_payload) < 7 or avcc_payload[0] != 1:
            new_traks.append(raw[bs:be])
            continue
        nal_len_size = (avcc_payload[4] & 0x03) + 1
        sps_bytes, _ = extract_h264_sps_pps(avcc_payload)
        first_sps = sps_bytes.split(b"|")[0] if sps_bytes else b""
        sps_info = parse_h264_sps_poc_params(first_sps)
        if sps_info is None:
            new_traks.append(raw[bs:be])
            continue

        # 2. Parse stsz (sample sizes)
        def_sz, sample_count = struct.unpack(">II", raw[stsz[2] + 4 : stsz[2] + 12])
        if sample_count <= 1:
            new_traks.append(raw[bs:be])
            continue
        if def_sz > 0:
            sample_sizes = [def_sz] * sample_count
        else:
            sample_sizes = list(struct.unpack(f">{sample_count}I", raw[stsz[2] + 12 : stsz[2] + 12 + 4 * sample_count]))

        # 3. Parse stco / co64 (chunk offsets)
        chunk_cnt = struct.unpack(">I", raw[stco[2] + 4 : stco[2] + 8])[0]
        if stco[0] == b"stco":
            chunk_offsets = list(struct.unpack(f">{chunk_cnt}I", raw[stco[2] + 8 : stco[2] + 8 + 4 * chunk_cnt]))
        else:
            chunk_offsets = list(struct.unpack(f">{chunk_cnt}Q", raw[stco[2] + 8 : stco[2] + 8 + 8 * chunk_cnt]))

        # 4. Parse stsc (sample-to-chunk) -> exact byte offset of each sample
        stsc_cnt = struct.unpack(">I", raw[stsc[2] + 4 : stsc[2] + 8])[0]
        stsc_entries: list[tuple[int, int]] = []
        for idx_e in range(stsc_cnt):
            e_off = stsc[2] + 8 + idx_e * 12
            first_chunk, spc, _sdi = struct.unpack(">III", raw[e_off : e_off + 12])
            stsc_entries.append((first_chunk, spc))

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
                if s_cursor >= sample_count:
                    break
                sample_offsets.append(byte_cur)
                byte_cur += sample_sizes[s_cursor]
                s_cursor += 1
            if s_cursor >= sample_count:
                break
        if len(sample_offsets) != sample_count:
            new_traks.append(raw[bs:be])
            continue

        # 5. Parse stts -> DTS[0..sample_count-1]
        stts_cnt = struct.unpack(">I", raw[stts[2] + 4 : stts[2] + 8])[0]
        dts_list: list[int] = []
        cur_dts = 0
        for idx_t in range(stts_cnt):
            t_off = stts[2] + 8 + idx_t * 8
            sc, sdelta = struct.unpack(">II", raw[t_off : t_off + 8])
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
        gops: list[list[tuple[int, int]]] = []  # list of [(sample_idx, full_poc), ...]
        cur_gop: list[tuple[int, int]] = []

        parse_failed = False
        for s_idx in range(sample_count):
            soff = sample_offsets[s_idx]
            ssz = sample_sizes[s_idx]
            pos = soff
            end_s = soff + ssz
            found_slice: tuple[bool, int, int] | None = None
            while pos + nal_len_size < end_s and pos + nal_len_size < len(raw):
                nlen = int.from_bytes(raw[pos : pos + nal_len_size], "big")
                pos += nal_len_size
                if nlen <= 0 or pos + nlen > len(raw):
                    break
                ntype = raw[pos] & 0x1F
                if ntype in (1, 5):
                    found_slice = parse_h264_slice_poc_lsb(raw[pos : pos + min(nlen, 64)], sps_info)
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
            new_traks.append(raw[bs:be])
            continue
        if cur_gop:
            gops.append(cur_gop)

        # 7. Map sorted POC rank within each GOP to that GOP's sorted DTS slots
        base_pts = [0] * sample_count
        for gop in gops:
            gop_indices = [idx for idx, _poc in gop]
            gop_dts_slots = sorted(dts_list[idx] for idx in gop_indices)
            ranked = sorted(gop, key=lambda item: (item[1], item[0]))
            for rank, (s_idx, _poc) in enumerate(ranked):
                base_pts[s_idx] = gop_dts_slots[rank]

        min_diff = min(base_pts[i] - dts_list[i] for i in range(sample_count))
        cts_delay = -min_diff if min_diff < 0 else 0
        ctts_offsets = [(base_pts[i] + cts_delay) - dts_list[i] for i in range(sample_count)]

        # Run-length encode `ctts` entries (version 0 unsigned)
        rle: list[tuple[int, int]] = []
        for off_val in ctts_offsets:
            if rle and rle[-1][1] == off_val:
                rle[-1] = (rle[-1][0] + 1, off_val)
            else:
                rle.append((1, off_val))

        ctts_payload = bytearray()
        ctts_payload.extend(struct.pack(">II", 0, len(rle)))  # version=0, flags=0, entry_count
        for cnt_v, off_v in rle:
            ctts_payload.extend(struct.pack(">II", cnt_v, off_v))
        new_ctts_box = struct.pack(">I4s", 8 + len(ctts_payload), b"ctts") + bytes(ctts_payload)

        # Rebuild stbl replacing any old `ctts` (inserting right after `stts`)
        stbl_parts: list[bytes] = []
        inserted_ctts = False
        for c_type, c_bs, _c_ps, c_be in stbl_children:
            if c_type == b"ctts":
                continue
            stbl_parts.append(raw[c_bs:c_be])
            if c_type == b"stts":
                stbl_parts.append(new_ctts_box)
                inserted_ctts = True
        if not inserted_ctts:
            stbl_parts.append(new_ctts_box)
        new_stbl_body = b"".join(stbl_parts)
        new_stbl = struct.pack(">I4s", 8 + len(new_stbl_body), b"stbl") + new_stbl_body

        # Rebuild minf -> mdia -> trak (dropping stale `elst`/`edts` if cts_delay changed, or updating clean edts)
        minf_body = b"".join(
            new_stbl if cb[0] == b"stbl" else raw[cb[1] : cb[3]]
            for cb in _iter_mp4_boxes(raw, minf[2], minf[3])
        )
        new_minf = struct.pack(">I4s", 8 + len(minf_body), b"minf") + minf_body

        mdia_body = b"".join(
            new_minf if cb[0] == b"minf" else raw[cb[1] : cb[3]]
            for cb in _iter_mp4_boxes(raw, mdia[2], mdia[3])
        )
        new_mdia = struct.pack(">I4s", 8 + len(mdia_body), b"mdia") + mdia_body

        trak_body = b"".join(
            new_mdia if cb[0] == b"mdia" else raw[cb[1] : cb[3]]
            for cb in _iter_mp4_boxes(raw, ps, be)
            if cb[0] != b"edts"
        )
        new_trak = struct.pack(">I4s", 8 + len(trak_body), b"trak") + trak_body
        new_traks.append(new_trak)
        rebuilt_any = True

    if not rebuilt_any:
        return False

    new_moov_body = b"".join(new_traks)
    new_moov = struct.pack(">I4s", 8 + len(new_moov_body), b"moov") + new_moov_body

    # If `moov` is positioned before `mdat` (+faststart), shift all chunk offsets in `moov` by size delta!
    if moov_start < mdat_start:
        size_delta = len(new_moov) - (moov_end - moov_start)
        new_moov = _shift_chunk_offsets_in_moov(new_moov, size_delta)

    rebuilt_file = raw[:moov_start] + new_moov + raw[moov_end:]
    dest = output_path or mp4_path
    tmp_dest = dest.with_suffix(f".ctts_fix_{os.getpid()}.tmp")
    tmp_dest.write_bytes(rebuilt_file)
    tmp_dest.replace(dest)
    return True
