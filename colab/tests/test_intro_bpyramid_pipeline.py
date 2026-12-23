from __future__ import annotations

import asyncio
import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

COLAB_ROOT = Path(__file__).resolve().parents[1]
if str(COLAB_ROOT) not in sys.path:
    sys.path.insert(0, str(COLAB_ROOT))

import src.merger as merger_mod  # noqa: E402
from src.intro_guard import (  # noqa: E402
    IntroFingerprintStore,
    Mp4SanityCheckError,
    analyze_hls_playlist_for_intro,
    compute_segment_fingerprint,
    probe_detailed_stream_spec,
    rebuild_mp4_ctts_from_h264_poc,
    verify_mp4_sanity,
)
from src.merger import (  # noqa: E402
    PartCoalescer,
    PendingFragment,
    collect_skipped_parts,
    concat_to_mp4,
    get_last_mp4_sanity_report,
)
from src.providers.drive_uploader import DriveAccountPool  # noqa: E402
from src.recorder.hls_recorder import RecordJobManager  # noqa: E402
from src.session_manager import SmartSessionManager  # noqa: E402


def _require_ffmpeg() -> None:
    if not shutil.which("ffmpeg") or not shutil.which("ffprobe"):
        pytest.skip("ffmpeg and ffprobe are required for real H.264 B-pyramid stream tests")


def _encode_intro_clip(
    out_path: Path,
    *,
    duration: float = 2.0,
    with_jingle_audio: bool = True,
    fmt: str = "mpegts",
) -> Path:
    """
    Encode a fixed 640x480 H.264 High@L3.0 refs=1 bf=0 intro bumper
    (either silent or with a distinct 1000 Hz CBR jingle audio track).
    """
    cmd = [
        "ffmpeg",
        "-y",
        "-loglevel",
        "error",
        "-f",
        "lavfi",
        "-i",
        f"testsrc=duration={duration}:size=640x480:rate=30",
    ]
    if with_jingle_audio:
        cmd.extend([
            "-f",
            "lavfi",
            "-i",
            f"sine=frequency=1000:sample_rate=44100:duration={duration}",
        ])
    cmd.extend([
        "-c:v",
        "libx264",
        "-preset",
        "ultrafast",
        "-profile:v",
        "high",
        "-level:v",
        "3.0",
        "-x264-params",
        "ref=1:bframes=0:keyint=30:min-keyint=30",
        "-pix_fmt",
        "yuv420p",
    ])
    if with_jingle_audio:
        cmd.extend(["-c:a", "aac", "-b:a", "96k", "-ar", "44100", "-ac", "2"])
    cmd.extend(["-f", fmt, str(out_path)])
    subprocess.run(cmd, check=True)
    return out_path


def _encode_bpyramid_main_part(
    out_path: Path,
    *,
    duration: float = 3.0,
    width: int = 1920,
    height: int = 1080,
    freq: int = 440,
    fmt: str = "mpegts",
) -> Path:
    """
    Encode a 1920x1080 H.264 High@L4.0 main video segment with B-pyramid compression
    (`bframes=3:b-pyramid=normal:ref=4`, `max_num_reorder_frames=2`, decode order I0, P4, B2, b1, b3).
    """
    cmd = [
        "ffmpeg",
        "-y",
        "-loglevel",
        "error",
        "-f",
        "lavfi",
        "-i",
        f"testsrc2=duration={duration}:size={width}x{height}:rate=30",
        "-f",
        "lavfi",
        "-i",
        f"sine=frequency={freq}:sample_rate=48000:duration={duration}",
        "-c:v",
        "libx264",
        "-preset",
        "veryfast",
        "-profile:v",
        "high",
        "-level:v",
        "4.0",
        "-x264-params",
        "bframes=3:b-pyramid=normal:ref=4:keyint=30:min-keyint=30:open-gop=0",
        "-pix_fmt",
        "yuv420p",
        "-c:a",
        "aac",
        "-b:a",
        "128k",
        "-ar",
        "48000",
        "-ac",
        "2",
        "-f",
        fmt,
        str(out_path),
    ]
    subprocess.run(cmd, check=True)
    return out_path


def _decode_all_frame_pts(mp4_path: Path) -> list[float]:
    out = subprocess.check_output(
        [
            "ffprobe",
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "frame=pts_time",
            "-of",
            "json",
            str(mp4_path),
        ],
        text=True,
        timeout=20,
    )
    frames = (json.loads(out or "{}")).get("frames") or []
    return [float(fr["pts_time"]) for fr in frames if fr.get("pts_time") is not None]


# ==============================================================================
# 1. Layer 1.1: HLS Playlist / Manifest Intro Detection
# ==============================================================================


def test_hls_manifest_detects_discontinuity_ext_x_map_and_domain_mismatch() -> None:
    # Case A: #EXT-X-DISCONTINUITY after 12s intro bumper
    m3u8_disc = "\n".join([
        "#EXTM3U",
        "#EXT-X-VERSION:3",
        "#EXT-X-TARGETDURATION:6",
        "#EXTINF:6.0,",
        "https://cdn-ads.example.com/bumper/intro_00.ts",
        "#EXTINF:6.0,",
        "https://cdn-ads.example.com/bumper/intro_01.ts",
        "#EXT-X-DISCONTINUITY",
        "#EXTINF:4.0,",
        "https://media-hls.doppiocdn.org/b-hls-12/998877/seg_100.ts",
        "#EXTINF:4.0,",
        "https://media-hls.doppiocdn.org/b-hls-12/998877/seg_101.ts",
        "#EXTINF:4.0,",
        "https://media-hls.doppiocdn.org/b-hls-12/998877/seg_102.ts",
    ])
    res_disc = analyze_hls_playlist_for_intro(m3u8_disc)
    assert res_disc.is_media_playlist is True
    assert res_disc.has_intro is True
    assert res_disc.only_intro_present is False
    assert res_disc.intro_segment_count == 2
    assert res_disc.intro_duration == pytest.approx(12.0)
    assert res_disc.main_segment_count == 3
    assert res_disc.recommended_live_start_index == -3
    assert "discontinuity_short_bumper" in res_disc.reason

    # Case B: fMP4 #EXT-X-MAP init segment change without explicit discontinuity tag
    m3u8_map = "\n".join([
        "#EXTM3U",
        "#EXT-X-VERSION:7",
        '#EXT-X-MAP:URI="init_640x480_intro.mp4"',
        "#EXTINF:10.5,",
        "intro_part0.m4s",
        '#EXT-X-MAP:URI="init_1920x1080_main.mp4"',
        "#EXTINF:4.0,",
        "chunk_001.m4s",
        "#EXTINF:4.0,",
        "chunk_002.m4s",
    ])
    res_map = analyze_hls_playlist_for_intro(
        m3u8_map,
        playlist_url="https://media-hls.doppiocdn.org/b-hls-05/12345/12345.m3u8",
    )
    assert res_map.has_intro is True
    assert res_map.intro_segment_count == 1
    assert res_map.main_segment_count == 2
    assert res_map.recommended_live_start_index == -2
    assert "ext_x_map_change" in res_map.reason

    # Case C: Normal clean live HLS playlist -> no false positive!
    m3u8_clean = "\n".join([
        "#EXTM3U",
        "#EXT-X-TARGETDURATION:4",
        "#EXTINF:4.0,",
        "seg_01.ts",
        "#EXTINF:4.0,",
        "seg_02.ts",
        "#EXTINF:4.0,",
        "seg_03.ts",
    ])
    res_clean = analyze_hls_playlist_for_intro(
        m3u8_clean,
        playlist_url="https://media-hls.doppiocdn.org/b-hls-05/12345/12345.m3u8",
    )
    assert res_clean.has_intro is False
    assert res_clean.main_segment_count == 3


@pytest.mark.asyncio
async def test_recorder_preflight_skips_manifest_intro_via_live_start_index(tmp_path: Path, monkeypatch) -> None:
    import src.recorder.hls_recorder as hr

    sm = SmartSessionManager(base_sessions_dir=tmp_path / "sessions")
    mgr = RecordJobManager(session_manager=sm)
    isolated_store = IntroFingerprintStore(db_path=tmp_path / "intro_drive_test.json")
    mgr.intro_store = isolated_store
    hr._get_ffmpeg_hls_extra_args()

    async def fake_fetch_m3u8(_url: str, _hdrs: dict, _proxy: str = "") -> str:
        return "\n".join([
            "#EXTM3U",
            "#EXTINF:12.0,",
            "https://ads.example/intro/bumper_480p.ts",
            "#EXT-X-DISCONTINUITY",
            "#EXTINF:4.0,",
            "https://cdn.example/live/seg_10.ts",
            "#EXTINF:4.0,",
            "https://cdn.example/live/seg_11.ts",
        ])

    mgr.playlist_fetch_fn = fake_fetch_m3u8
    captured_cmds: list[list[str]] = []

    class CaptureCmdPopen:
        def __init__(self, cmd, **kwargs):
            captured_cmds.append(list(cmd))
            self.stderr = None
            mgr.stop_record("TestModel", finalize=False)

        def poll(self):
            return 0

        def terminate(self):
            pass

        def wait(self):
            return 0

    monkeypatch.setattr(hr.subprocess, "Popen", CaptureCmdPopen)
    job = mgr.start_record({
        "username": "TestModel",
        "platform": "stripchat",
        "qualityUrl": "https://cdn.example/live/playlist.m3u8",
        "qualityLabel": "1080p",
    })
    await asyncio.wait_for(mgr._tasks[job.job_id], timeout=5.0)

    assert len(captured_cmds) == 1
    cmd = captured_cmds[0]
    ls_pos = cmd.index("-live_start_index")
    # Must jump directly to -2 (the 2 main stream segments after #EXT-X-DISCONTINUITY), NOT -9999!
    assert cmd[ls_pos + 1] == "-2"
    assert any("Intro Guard" in ln and "live_start_index=-2" in ln for ln in job.logs)


# ==============================================================================
# 2. Layer 1.2 + 1.3 + Layer 2 + Layer 3: Full Integration Test
#    [Repeated 640x480 High@L3.0 Intro] + [1920x1080 High@L4.0 B-pyramid Parts]
# ==============================================================================


def test_full_pipeline_strips_640x480_intro_preserves_1080p_bpyramid_ctts_and_autolearns_blacklist(
    tmp_path: Path,
    monkeypatch,
) -> None:
    _require_ffmpeg()

    intro_ts = _encode_intro_clip(tmp_path / "000_intro_640x480.ts", duration=2.0, with_jingle_audio=True, fmt="mpegts")
    main1_ts = _encode_bpyramid_main_part(tmp_path / "001_main_1080p.ts", duration=2.5, freq=440, fmt="mpegts")
    main2_ts = _encode_bpyramid_main_part(tmp_path / "002_main_1080p.ts", duration=2.5, freq=554, fmt="mpegts")
    main3_ts = _encode_bpyramid_main_part(tmp_path / "003_main_1080p.ts", duration=2.5, freq=659, fmt="mpegts")

    # Sanity-check our test fixtures: main parts genuinely use H.264 High@L4.0 1920x1080 with B-pyramid (has_b_frames == 2)
    intro_spec = probe_detailed_stream_spec(intro_ts)
    main_spec = probe_detailed_stream_spec(main1_ts)
    assert (intro_spec["width"], intro_spec["height"]) == (640, 480)
    assert (main_spec["width"], main_spec["height"]) == (1920, 1080)
    assert main_spec["has_b_frames"] == 2
    assert intro_spec["sps_hex"] != main_spec["sps_hex"]

    # Prove raw `-f concat -c copy` WITHOUT our pipeline corrupts the MP4 header to 640x480:
    raw_list = tmp_path / "raw_broken_concat.txt"
    raw_list.write_text("\n".join(f"file '{p.as_posix()}'" for p in (intro_ts, main1_ts, main2_ts)), encoding="utf-8")
    raw_broken_mp4 = tmp_path / "raw_broken.mp4"
    subprocess.run(
        ["ffmpeg", "-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", str(raw_list), "-c", "copy", str(raw_broken_mp4)],
        check=True,
    )
    broken_sanity = verify_mp4_sanity(raw_broken_mp4)
    assert broken_sanity.ok is False
    assert (broken_sanity.header_width, broken_sanity.header_height) == (640, 480)
    assert (broken_sanity.frame_width, broken_sanity.frame_height) == (1920, 1080)

    # Spy on _normalize_parts_and_concat_mp4 to prove our pipeline does 100% LOSSLESS `-c copy` (ZERO video re-encode!)
    normalize_calls: list[bool] = []
    orig_norm = merger_mod._normalize_parts_and_concat_mp4

    def spy_norm(*args, **kwargs):
        normalize_calls.append(True)
        return orig_norm(*args, **kwargs)

    monkeypatch.setattr(merger_mod, "_normalize_parts_and_concat_mp4", spy_norm)

    store_db = tmp_path / "intro_fingerprints.json"
    store = IntroFingerprintStore(db_path=store_db)

    # --- VIDEO 1: First encounter with 640x480 intro + 1920x1080 B-pyramid main parts ---
    out_video1 = tmp_path / "merged_video1_1080p.mp4"
    with collect_skipped_parts() as skipped_v1:
        res_path = concat_to_mp4(
            [intro_ts, main1_ts, main2_ts, main3_ts],
            out_video1,
            intro_store=store,
            video_id="session_video_1",
            auto_repair_sanity=False,  # Must pass sanity check natively from lossless merge without needing repair!
        )

    assert res_path == out_video1
    assert normalize_calls == [], "Must NOT re-encode 1080p main parts after stripping leading 640x480 intro!"
    assert len(skipped_v1) == 1
    assert skipped_v1[0]["fileName"] == "000_intro_640x480.ts"
    assert "intro_probe_mismatch" in skipped_v1[0]["reason"]

    # Verify MP4 Header is 1920x1080 High@L4.0 with has_b_frames=2 and exact main duration (~7.5s, NOT 9.5s!)
    merged_spec = probe_detailed_stream_spec(out_video1)
    assert (merged_spec["width"], merged_spec["height"]) == (1920, 1080)
    assert merged_spec["has_b_frames"] == 2
    assert merged_spec["sample_rate"] == 48000  # Intro's 44.1kHz jingle audio completely gone!
    assert 7.2 <= merged_spec["duration"] <= 8.0

    # Verify Layer 3 Post-Merge Sanity Check ran and 100% of decoded frames have strictly monotonic PTS!
    last_report = get_last_mp4_sanity_report()
    assert last_report is not None and last_report.ok is True
    assert (last_report.header_width, last_report.header_height) == (1920, 1080)
    assert last_report.pts_inversions == 0

    all_pts = _decode_all_frame_pts(out_video1)
    assert len(all_pts) >= 210  # ~7.5s * 30fps = ~225 frames
    assert all_pts[0] == pytest.approx(0.0, abs=0.08)
    for i in range(1, len(all_pts)):
        assert all_pts[i] > all_pts[i - 1], f"PTS regression at frame {i}: {all_pts[i - 1]} -> {all_pts[i]}"

    # --- VIDEO 2: Same intro remuxed into a DIFFERENT container (.mkv!) + MKV 1080p B-pyramid parts ---
    # Reload store from disk to verify persistent cross-video & cross-container fingerprint blacklist!
    reloaded_store = IntroFingerprintStore(db_path=store_db)
    intro_mkv = tmp_path / "video2_part001_intro.mkv"
    main1_mkv = tmp_path / "video2_part002_main.mkv"
    main2_mkv = tmp_path / "video2_part003_main.mkv"
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(intro_ts), "-c", "copy", str(intro_mkv)], check=True)
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(main1_ts), "-c", "copy", str(main1_mkv)], check=True)
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(main2_ts), "-c", "copy", str(main2_mkv)], check=True)

    is_bl, bl_reason, _ = reloaded_store.is_file_blacklisted(intro_mkv)
    assert is_bl is True, "MKV remux of blacklisted TS intro must match container-agnostic SPS/PPS+IDR fingerprint!"
    assert "spec_mismatch_with_main" in bl_reason

    out_video2 = tmp_path / "merged_video2_from_mkv.mp4"
    with collect_skipped_parts() as skipped_v2:
        concat_to_mp4(
            [intro_mkv, main1_mkv, main2_mkv],
            out_video2,
            intro_store=reloaded_store,
            video_id="session_video_2",
            auto_repair_sanity=False,
        )

    assert len(skipped_v2) == 1
    assert "intro_fingerprint_blacklist" in skipped_v2[0]["reason"]
    pts_v2 = _decode_all_frame_pts(out_video2)
    assert len(pts_v2) >= 140
    assert all(pts_v2[i] > pts_v2[i - 1] for i in range(1, len(pts_v2)))


def test_auto_learns_same_resolution_repeated_intro_across_two_videos(tmp_path: Path) -> None:
    """
    Even if a short intro (<= 30s) has the EXACT SAME 1920x1080 B-pyramid codec parameters as the main video,
    seeing that identical leading segment at the start of >= 2 distinct videos must auto-blacklist it!
    """
    _require_ffmpeg()

    same_res_intro = _encode_bpyramid_main_part(tmp_path / "fixed_hd_intro.ts", duration=2.0, freq=880)
    v1_body = _encode_bpyramid_main_part(tmp_path / "v1_body.ts", duration=3.5, freq=440)
    v2_body = _encode_bpyramid_main_part(tmp_path / "v2_body.ts", duration=3.8, freq=520)

    store = IntroFingerprintStore(db_path=tmp_path / "autolearn_db.json", auto_blacklist_min_videos=2)
    fp = compute_segment_fingerprint(same_res_intro)
    assert fp is not None

    # Video 1 observes the leading segment -> not blacklisted yet (count=1)
    concat_to_mp4([same_res_intro, v1_body], tmp_path / "v1.mp4", intro_store=store, video_id="vid_A")
    assert store.is_blacklisted(fp)[0] is False

    # Video 2 has the exact same leading segment -> auto-blacklisted immediately on sight (count=2) and stripped!
    out_v2 = tmp_path / "v2.mp4"
    with collect_skipped_parts() as skipped_v2:
        concat_to_mp4([same_res_intro, v2_body], out_v2, intro_store=store, video_id="vid_B")

    assert store.is_blacklisted(fp)[0] is True
    assert len(skipped_v2) == 1
    assert "intro_auto_learned" in skipped_v2[0]["reason"]
    spec_v2 = probe_detailed_stream_spec(out_v2)
    assert 3.5 <= spec_v2["duration"] <= 4.2  # Only v2_body remains!


def test_part_coalescer_drops_leading_lowres_intro_before_drive_upload(tmp_path: Path) -> None:
    """During live recording, PartCoalescer with drop_leading_intro=True drops a leading 480p intro when 1080p arrives."""
    dropped_log: list[tuple[str, str]] = []
    intro_f = tmp_path / "raw_001_intro.mkv"
    main_f = tmp_path / "raw_002_main.mkv"
    intro_f.write_bytes(b"intro")
    main_f.write_bytes(b"main")

    coalescer = PartCoalescer(
        min_part_seconds=120,
        target_part_seconds=360,
        drop_leading_intro=True,
        on_intro_dropped=lambda frag, reason: dropped_log.append((frag.path.name, reason)),
    )
    assert coalescer.push_fragment(
        PendingFragment(path=intro_f, duration=12.0, size=500_000, signature="h264:640x480")
    ) == []
    ready = coalescer.push_fragment(
        PendingFragment(path=main_f, duration=180.0, size=25_000_000, signature="h264:1920x1080|aac")
    )
    assert len(dropped_log) == 1
    assert dropped_log[0][0] == "raw_001_intro.mkv"
    # Only the 1920x1080 main fragment is emitted for Drive upload — NO bogus 640x480 part001!
    assert len(ready) == 1
    assert [f.path.name for f in ready[0]] == ["raw_002_main.mkv"]


def test_surgical_inband_intro_trim_when_intro_and_main_muxed_inside_part1(tmp_path: Path) -> None:
    """
    Simulate an already-recorded part001.ts that has [2s 640x480 intro + 3s 1920x1080 B-pyramid main]
    concatenated inside the SAME file, followed by part002.ts (3s 1920x1080 B-pyramid).
    concat_to_mp4 must surgically cut part001.ts to the first 1920x1080 IDR keyframe and produce a clean 1080p MP4!
    """
    _require_ffmpeg()

    intro_ts = _encode_intro_clip(tmp_path / "in_intro.ts", duration=2.0, with_jingle_audio=True)
    body1_ts = _encode_bpyramid_main_part(tmp_path / "in_body1.ts", duration=3.0, freq=440)
    body2_ts = _encode_bpyramid_main_part(tmp_path / "in_body2.ts", duration=3.0, freq=520)

    # Concatenate intro_ts + body1_ts at byte level into a single spliced MPEG-TS file (part001_spliced.ts)
    spliced_part1 = tmp_path / "part001_spliced.ts"
    spliced_part1.write_bytes(intro_ts.read_bytes() + body1_ts.read_bytes())

    out_mp4 = tmp_path / "cleaned_from_spliced.mp4"
    concat_to_mp4(
        [spliced_part1, body2_ts],
        out_mp4,
        intro_store=IntroFingerprintStore(db_path=tmp_path / "inband_db.json"),
        auto_repair_sanity=False,
    )

    sanity = verify_mp4_sanity(out_mp4)
    assert sanity.ok is True
    assert (sanity.header_width, sanity.header_height) == (1920, 1080)
    assert (sanity.frame_width, sanity.frame_height) == (1920, 1080)
    assert sanity.pts_inversions == 0
    all_pts = _decode_all_frame_pts(out_mp4)
    assert all(all_pts[i] > all_pts[i - 1] for i in range(1, len(all_pts)))


# ==============================================================================
# 3. Layer 3: Post-Merge Sanity Check & Lossless H.264 POC -> MP4 `ctts` Rebuild
# ==============================================================================


def test_layer3_detects_broken_bpyramid_ctts_and_rebuilds_losslessly_from_h264_poc(tmp_path: Path) -> None:
    _require_ffmpeg()

    main_ts = _encode_bpyramid_main_part(tmp_path / "src_bpyramid.ts", duration=3.0)
    raw_h264 = tmp_path / "corrupt_route.h264"
    broken_mp4 = tmp_path / "broken_ctts.mp4"

    # Deliberately corrupt B-pyramid `ctts` by routing through raw elementary `.h264` -> `-c copy` `.mp4`
    subprocess.run(
        ["ffmpeg", "-y", "-loglevel", "error", "-i", str(main_ts), "-c:v", "copy", "-f", "h264", str(raw_h264)],
        check=True,
    )
    subprocess.run(
        [
            "ffmpeg", "-y", "-loglevel", "error",
            "-fflags", "+genpts", "-r", "30", "-i", str(raw_h264),
            "-c:v", "copy", "-movflags", "+faststart", str(broken_mp4),
        ],
        check=True,
    )

    # 1. Layer 3 verify_mp4_sanity immediately catches the rubber-banding PTS inversions (< 0.5s)
    bad_report = verify_mp4_sanity(broken_mp4)
    assert bad_report.ok is False
    assert bad_report.pts_inversions > 0
    assert "ctts/PTS" in bad_report.error

    # 2. When auto_repair=False, _enforce_post_merge_mp4_sanity MUST raise Mp4SanityCheckError (never silent!)
    unrepaired_copy = tmp_path / "broken_strict.mp4"
    shutil.copy2(broken_mp4, unrepaired_copy)
    with pytest.raises(Mp4SanityCheckError, match="ctts/PTS"):
        merger_mod._enforce_post_merge_mp4_sanity(
            unrepaired_copy,
            source_paths=[],
            source_details=[],
            auto_repair=False,
        )

    # 3. Lossless H.264 POC -> MP4 `ctts` rebuild repairs 100% of frame PTS monotonicity without re-encoding!
    assert rebuild_mp4_ctts_from_h264_poc(broken_mp4) is True
    fixed_report = verify_mp4_sanity(broken_mp4)
    assert fixed_report.ok is True
    assert fixed_report.pts_inversions == 0

    all_pts = _decode_all_frame_pts(broken_mp4)
    assert len(all_pts) >= 85
    for i in range(1, len(all_pts)):
        assert all_pts[i] > all_pts[i - 1], f"Expected strict PTS increase after POC ctts rebuild at {i}: {all_pts[i-1]} -> {all_pts[i]}"


def test_nodejs_telegram_merger_and_m3u8_filter_strip_intro_and_preserve_bpyramid_pts(tmp_path: Path) -> None:
    """Verify the Node.js local/Telegram merger & M3U8 parser also enforce all 3 layers on real B-pyramid TS segments."""
    _require_ffmpeg()
    if not shutil.which("node"):
        pytest.skip("node is required for JS merger verification")

    intro_ts = _encode_intro_clip(tmp_path / "seg_000_intro.ts", duration=2.0, with_jingle_audio=True)
    main1_ts = _encode_bpyramid_main_part(tmp_path / "seg_001_main.ts", duration=2.5, freq=440)
    main2_ts = _encode_bpyramid_main_part(tmp_path / "seg_002_main.ts", duration=2.5, freq=587)
    out_mp4 = tmp_path / "node_merged.mp4"
    db_json = tmp_path / "node_intro_db.json"

    repo_root = COLAB_ROOT.parent
    merger_js = (repo_root / "telegram-bot" / "local" / "merger.js").as_posix()
    utils_js = (repo_root / "telegram-bot" / "src" / "utils.js").as_posix()

    js_code = f"""
    const assert = require('assert');
    const {{ mergeSegments, verifyMp4Sanity }} = require({json.dumps(merger_js)});
    const {{ filterIntroFromM3U8Content }} = require({json.dumps(utils_js)});

    const m3u8 = [
      '#EXTM3U',
      '#EXTINF:12.0,',
      'https://ads.example/intro/bumper.ts',
      '#EXT-X-DISCONTINUITY',
      '#EXTINF:4.0,',
      'https://cdn.example/live/seg1.ts',
      '#EXTINF:4.0,',
      'https://cdn.example/live/seg2.ts'
    ].join('\\n');
    const parsed = filterIntroFromM3U8Content(m3u8, 'https://cdn.example/live/index.m3u8');
    assert.strictEqual(parsed.hasIntro, true);
    assert.strictEqual(parsed.introSegments.length, 1);
    assert.strictEqual(parsed.segments.length, 2);

    const ok = mergeSegments(
      [
        {{ path: {json.dumps(str(intro_ts))}, filename: 'seg_000_intro.ts' }},
        {{ path: {json.dumps(str(main1_ts))}, filename: 'seg_001_main.ts' }},
        {{ path: {json.dumps(str(main2_ts))}, filename: 'seg_002_main.ts' }}
      ],
      {json.dumps(str(out_mp4))},
      {{ introDbPath: {json.dumps(str(db_json))}, videoId: 'node_vid_1' }}
    );
    assert.strictEqual(ok, true);
    const sanity = verifyMp4Sanity({json.dumps(str(out_mp4))});
    assert.strictEqual(sanity.ok, true);
    assert.strictEqual(sanity.headerWidth, 1920);
    assert.strictEqual(sanity.headerHeight, 1080);
    """
    subprocess.run(["node", "-e", js_code], check=True)

    py_sanity = verify_mp4_sanity(out_mp4)
    assert py_sanity.ok is True
    assert (py_sanity.header_width, py_sanity.header_height) == (1920, 1080)
    all_pts = _decode_all_frame_pts(out_mp4)
    assert all(all_pts[i] > all_pts[i - 1] for i in range(1, len(all_pts)))


def test_repair_legacy_broken_mp4_from_mkv_and_ts_restores_headers_and_uniform_bpyramid_pts(
    tmp_path: Path,
    monkeypatch,
) -> None:
    """
    Simulate repairing previously merged broken `.mp4` files (originally concatenated with `-fflags +igndts -c copy`
    from `[640x480 intro + 1920x1080 B-pyramid main parts]` in `.mkv` or `.ts`, with original parts deleted).
    Must repair 100% losslessly (zero libx264 re-encode), updating raw `tkhd`/`avc1`/`avcC` boxes to 1920x1080
    and restoring smooth, strictly increasing B-pyramid frame PTS without 1-tick micro-bursts.
    """
    from src.intro_guard import (
        is_mp4_already_clean,
        read_mp4_box_video_dimensions,
        repair_mp4_file_lossless,
    )

    _require_ffmpeg()
    isolated_store = IntroFingerprintStore(db_path=tmp_path / "intro_repair_test.json")
    normalize_calls: list[bool] = []
    orig_norm = merger_mod._normalize_parts_and_concat_mp4

    def spy_norm(*args, **kwargs):
        normalize_calls.append(True)
        return orig_norm(*args, **kwargs)

    monkeypatch.setattr(merger_mod, "_normalize_parts_and_concat_mp4", spy_norm)

    for ext, mux_fmt in ((".mkv", "matroska"), (".ts", "mpegts")):
        intro_p = _encode_intro_clip(tmp_path / f"legacy_intro{ext}", duration=2.0, with_jingle_audio=True, fmt=mux_fmt)
        main1_p = _encode_bpyramid_main_part(tmp_path / f"legacy_m1{ext}", duration=2.0, freq=440, fmt=mux_fmt)
        main2_p = _encode_bpyramid_main_part(tmp_path / f"legacy_m2{ext}", duration=2.0, freq=660, fmt=mux_fmt)

        concat_txt = tmp_path / f"legacy_bad_{ext[1:]}.txt"
        concat_txt.write_text("\n".join(f"file '{x.as_posix()}'" for x in (intro_p, main1_p, main2_p)), encoding="utf-8")
        broken_mp4 = tmp_path / f"legacy_broken_{ext[1:]}.mp4"
        subprocess.run(
            [
                "ffmpeg",
                "-y",
                "-loglevel",
                "error",
                "-fflags",
                "+igndts",
                "-f",
                "concat",
                "-safe",
                "0",
                "-i",
                str(concat_txt),
                "-c",
                "copy",
                *(["-bsf:a", "aac_adtstoasc"] if ext == ".ts" else []),
                "-movflags",
                "+faststart",
                str(broken_mp4),
            ],
            check=True,
        )
        # Delete original parts to simulate repairing an archival broken .mp4 on Drive / PC
        for part_f in (intro_p, main1_p, main2_p):
            part_f.unlink()

        clean_before, _ = is_mp4_already_clean(broken_mp4, intro_store=isolated_store)
        assert clean_before is False
        assert read_mp4_box_video_dimensions(broken_mp4) == {
            "tkhd_width": 640,
            "tkhd_height": 480,
            "avc1_width": 640,
            "avc1_height": 480,
            "avcc_width": 640,
            "avcc_height": 480,
        }

        repaired_mp4 = tmp_path / f"repaired_{ext[1:]}.mp4"
        changed, status_code, rep = repair_mp4_file_lossless(broken_mp4, repaired_mp4, intro_store=isolated_store)
        assert changed is True and status_code == "repaired"
        assert rep.ok is True
        assert normalize_calls == [], f"Repair from {ext} must be 100% lossless without libx264 re-encoding!"

        assert read_mp4_box_video_dimensions(repaired_mp4) == {
            "tkhd_width": 1920,
            "tkhd_height": 1080,
            "avc1_width": 1920,
            "avc1_height": 1080,
            "avcc_width": 1920,
            "avcc_height": 1080,
        }
        clean_after, _ = is_mp4_already_clean(repaired_mp4, intro_store=isolated_store)
        assert clean_after is True

        pts = _decode_all_frame_pts(repaired_mp4)
        assert 110 <= len(pts) <= 130  # ~4.0s main body (2.0s intro stripped!)
        for i in range(1, len(pts)):
            step = pts[i] - pts[i - 1]
            assert step > 0.015, f"Collapsed or inverted B-frame PTS step at frame {i} ({ext}): {pts[i-1]} -> {pts[i]}"


@pytest.mark.asyncio
async def test_colab_drive_convert_job_repairs_broken_mp4_and_skips_upload_when_already_clean(
    tmp_path: Path,
    monkeypatch,
) -> None:
    """
    Verify Web UI 'Fix MP4' flow on Colab (`mode='convert_video'`, `options={'repairMp4': True}`):
      1. When input is a broken `.mp4` named `stream.mp4`, avoids input/output `.mp4` path collision,
         repairs headers + B-pyramid `ctts` losslessly, and uploads the fixed `.mp4` once.
      2. When input is ALREADY a healthy `1920x1080` B-pyramid `.mp4`, detects `alreadyClean=True`
         and skips Drive upload completely (0 wasted Drive upload quota).
    """
    from types import SimpleNamespace
    import src.recorder.hls_recorder as hr
    from src.intro_guard import is_mp4_already_clean, read_mp4_box_video_dimensions

    _require_ffmpeg()
    monkeypatch.setattr(hr, "BASE_DIR", tmp_path / "work")

    intro_mkv = _encode_intro_clip(tmp_path / "i.mkv", duration=2.0, with_jingle_audio=True, fmt="matroska")
    main_mkv = _encode_bpyramid_main_part(tmp_path / "m.mkv", duration=3.0, freq=520, fmt="matroska")
    lst = tmp_path / "bad_drive.txt"
    lst.write_text(f"file '{intro_mkv.as_posix()}'\nfile '{main_mkv.as_posix()}'\n", encoding="utf-8")
    drive_mp4 = tmp_path / "drive_cloud_file.mp4"
    subprocess.run(
        ["ffmpeg", "-y", "-loglevel", "error", "-fflags", "+igndts", "-f", "concat", "-safe", "0", "-i", str(lst), "-c", "copy", str(drive_mp4)],
        check=True,
    )

    sm = SmartSessionManager(base_sessions_dir=tmp_path / "sessions")
    mgr = RecordJobManager(session_manager=sm)
    isolated_store = IntroFingerprintStore(db_path=tmp_path / "intro_drive_test.json")
    mgr.intro_store = isolated_store
    upload_calls: list[Path] = []

    async def fake_download(part_obj, dest_path: Path, **kwargs):
        shutil.copy2(drive_mp4, dest_path)
        return SimpleNamespace(id="acc_1", email="test@drive.local")

    async def fake_upload(sess, local_file: Path, remote_name: str, job, **kwargs):
        upload_calls.append(local_file)
        shutil.copy2(local_file, drive_mp4)
        return {
            "fileId": "fid_same_mp4",
            "fileName": remote_name,
            "size": local_file.stat().st_size,
            "driveFolderId": "folder_1",
            "driveAccountId": "acc_1",
            "driveAccountEmail": "test@drive.local",
        }

    monkeypatch.setattr(mgr, "_download_part_from_any_account", fake_download)
    monkeypatch.setattr(mgr, "_upload_file_with_pool", fake_upload)

    # Pass 1: Broken MP4 on Drive -> must repair losslessly and upload once
    job1 = mgr.start_drive_merge({
        "mode": "convert_video",
        "options": {"repairMp4": True},
        "username": "ModelA",
        "sourceFile": {
            "fileId": "fid_same_mp4",
            "fileName": "ModelA_2026-12-16.mp4",
            "size": drive_mp4.stat().st_size,
            "folderId": "folder_1",
            "driveAccountId": "acc_1",
        },
    })
    await asyncio.wait_for(mgr._tasks[job1.job_id], timeout=60.0)
    assert job1.status == "completed"
    assert len(upload_calls) == 1
    assert read_mp4_box_video_dimensions(drive_mp4)["tkhd_width"] == 1920
    assert is_mp4_already_clean(drive_mp4, intro_store=isolated_store)[0] is True

    # Pass 2: Clicking Fix MP4 on the now-clean MP4 -> must detect alreadyClean and perform ZERO uploads!
    upload_calls.clear()
    job2 = mgr.start_drive_merge({
        "mode": "convert_video",
        "options": {"repairMp4": True},
        "username": "ModelA",
        "sourceFile": {
            "fileId": "fid_same_mp4",
            "fileName": "ModelA_2026-12-16.mp4",
            "size": drive_mp4.stat().st_size,
            "folderId": "folder_1",
            "driveAccountId": "acc_1",
        },
    })
    await asyncio.wait_for(mgr._tasks[job2.job_id], timeout=30.0)
    assert job2.status == "completed"
    assert job2.extra_view.get("alreadyClean") is True
    assert len(upload_calls) == 0, "Already-clean MP4 must skip re-uploading to preserve Google Drive quota!"


def test_selective_normalization_copies_matching_1080p_parts_and_only_reencodes_outlier(
    tmp_path: Path,
    monkeypatch,
) -> None:
    """
    When a long multi-part session hits heterogeneous stream fallback (e.g. 1 outlier 720p part
    or an SPS/level shift between 1080p parts), `_normalize_parts_and_concat_mp4` MUST:
      - Stream-copy (`-c:v copy`) all parts already matching dominant 1920x1080 H.264 yuv420p
      - Only invoke `libx264` on the 1 outlier part
      - Output a valid 1920x1080 +faststart MP4 passing `verify_mp4_sanity`.
    """
    _require_ffmpeg()

    p1 = _encode_bpyramid_main_part(tmp_path / "p01_1080p.mkv", duration=2.0, freq=440, fmt="matroska")
    # p02 is a genuine 1280x720 outlier dip in the middle of the stream
    p2_720 = tmp_path / "p02_720p_outlier.mkv"
    subprocess.run(
        [
            "ffmpeg", "-y", "-loglevel", "error",
            "-f", "lavfi", "-i", "testsrc=size=1280x720:rate=30:duration=1.5",
            "-f", "lavfi", "-i", "sine=frequency=659:sample_rate=44100:duration=1.5",
            "-pix_fmt", "yuv420p", "-c:v", "libx264", "-profile:v", "high", "-level:v", "3.1",
            "-bf", "0", "-g", "30", "-c:a", "aac", "-b:a", "128k", str(p2_720),
        ],
        check=True,
    )
    # p03 is 1920x1080 H.264 yuv420p with a different SPS/level
    p3_diff_sps = tmp_path / "p03_1080p_diff_sps.mkv"
    subprocess.run(
        [
            "ffmpeg", "-y", "-loglevel", "error",
            "-f", "lavfi", "-i", "testsrc=size=1920x1080:rate=30:duration=2.0",
            "-f", "lavfi", "-i", "sine=frequency=554:sample_rate=48000:duration=2.0",
            "-pix_fmt", "yuv420p", "-c:v", "libx264", "-profile:v", "high", "-level:v", "4.1",
            "-bf", "3", "-x264-params", "b-pyramid=normal:sps-id=1", "-g", "30",
            "-c:a", "aac", "-b:a", "128k", str(p3_diff_sps),
        ],
        check=True,
    )
    p4 = _encode_bpyramid_main_part(tmp_path / "p04_1080p.mkv", duration=2.0, freq=523, fmt="matroska")

    recorded_cmds: list[list[str]] = []
    orig_run = merger_mod._run_ffmpeg_with_progress

    def spy_run(cmd, *args, **kwargs):
        recorded_cmds.append(list(cmd))
        return orig_run(cmd, *args, **kwargs)

    monkeypatch.setattr(merger_mod, "_run_ffmpeg_with_progress", spy_run)

    out_mp4 = tmp_path / "hybrid_fast_merged.mp4"
    concat_to_mp4([p1, p2_720, p3_diff_sps, p4], out_mp4, intro_store=IntroFingerprintStore(db_path=tmp_path / "intro.json"))

    libx264_cmds = [c for c in recorded_cmds if "libx264" in c]
    copy_video_ts_cmds = [c for c in recorded_cmds if "-c:v" in c and c[c.index("-c:v") + 1] == "copy"]
    assert len(copy_video_ts_cmds) == 3, (
        f"Expected all 3 matching 1080p parts to use -c:v copy, got {len(copy_video_ts_cmds)}; recorded={recorded_cmds}"
    )
    assert len(libx264_cmds) == 1, f"Expected only 1 outlier 720p part to use libx264, got {len(libx264_cmds)}"

    rep = verify_mp4_sanity(out_mp4, check_start_frames=True)
    assert rep.ok is True
    assert (rep.header_width, rep.header_height) == (1920, 1080)
    assert rep.pts_inversions == 0


def test_poc_ctts_rebuild_does_not_inflate_global_delay_on_mid_gop_stall(tmp_path: Path) -> None:
    """
    Regression test for D:\\2026-12-15_21-26_Stripchat_f0702d.mp4 seek-freeze bug:
    When a B-pyramid MP4 has a multi-second network stall (`stts` delta = 4.0s) in the middle of a GOP,
    `rebuild_mp4_ctts_from_h264_poc` must NOT inflate global `cts_delay` across the entire video
    (which pushed `video start_time` seconds ahead of `audio start_time` and froze video on every seek).
    """
    import struct
    from src.intro_guard import _iter_mp4_boxes

    _require_ffmpeg()
    src_mp4 = _encode_bpyramid_main_part(tmp_path / "bpyr_stall.mp4", duration=3.0, width=1280, height=720, fmt="mp4")
    raw = bytearray(src_mp4.read_bytes())
    top = _iter_mp4_boxes(raw)
    moov_b = next(b for b in top if b[0] == b"moov")
    # Inject a 4-second `stts` stall inside GOP 1 (around sample #4) inside the video track
    for btype, bs, ps, be in _iter_mp4_boxes(raw, moov_b[2], moov_b[3]):
        if btype != b"trak":
            continue
        mdia = next(b for b in _iter_mp4_boxes(raw, ps, be) if b[0] == b"mdia")
        hdlr = next(b for b in _iter_mp4_boxes(raw, mdia[2], mdia[3]) if b[0] == b"hdlr")
        if raw[hdlr[2] + 8 : hdlr[2] + 12] != b"vide":
            continue
        minf = next(b for b in _iter_mp4_boxes(raw, mdia[2], mdia[3]) if b[0] == b"minf")
        stbl = next(b for b in _iter_mp4_boxes(raw, minf[2], minf[3]) if b[0] == b"stbl")
        stts = next(b for b in _iter_mp4_boxes(raw, stbl[2], stbl[3]) if b[0] == b"stts")
        cnt = struct.unpack(">I", raw[stts[2] + 4 : stts[2] + 8])[0]
        if cnt >= 1:
            sc0, sd0 = struct.unpack(">II", raw[stts[2] + 8 : stts[2] + 16])
            if sc0 >= 6:
                new_entries = [(3, sd0), (1, sd0 * 120), (sc0 - 4, sd0)]
                new_stts_body = struct.pack(">II", 0, len(new_entries)) + b"".join(
                    struct.pack(">II", c, d) for c, d in new_entries
                )
                new_stts = struct.pack(">I4s", 8 + len(new_stts_body), b"stts") + new_stts_body
                delta = len(new_stts) - (stts[3] - stts[1])
                raw[stts[1] : stts[3]] = new_stts
                # Update parent box sizes (stbl, minf, mdia, trak, moov) + shift stco if moov < mdat
                for box_start in (stbl[1], minf[1], mdia[1], bs, moov_b[1]):
                    old_sz = struct.unpack(">I", raw[box_start : box_start + 4])[0]
                    struct.pack_into(">I", raw, box_start, old_sz + delta)
                src_mp4.write_bytes(bytes(raw))
                from src.intro_guard import _shift_chunk_offsets_in_moov
                new_raw = src_mp4.read_bytes()
                mb = next(b for b in _iter_mp4_boxes(new_raw) if b[0] == b"moov")
                mdb = next(b for b in _iter_mp4_boxes(new_raw) if b[0] == b"mdat")
                if mb[1] < mdb[1]:
                    shifted = _shift_chunk_offsets_in_moov(new_raw[mb[1] : mb[3]], delta)
                    src_mp4.write_bytes(new_raw[: mb[1]] + shifted + new_raw[mb[3] :])
        break

    assert rebuild_mp4_ctts_from_h264_poc(src_mp4) is True
    rep = verify_mp4_sanity(src_mp4, check_start_frames=True)
    assert rep.ok is True, f"Expected clean A/V start_time & monotonic PTS after stall repair, got: {rep.error}"
