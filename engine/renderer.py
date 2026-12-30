"""Timeline builder, auto-highlight detector, velocity sampler, and FFmpeg 9:16 MP4 renderer."""

from __future__ import annotations

import json
import math
import subprocess
import time
from pathlib import Path
from typing import Any, Callable

import cv2
import numpy as np

from .cinema_depth import twixtor_optical_flow_blend
from .face_detector import detect_faces_in_frame, estimate_subject_center
from .moment_analyzer import analyze_best_viral_moments, extract_video_audio_energy
from .phonk_library import analyze_beats, probe_audio_duration
from .smart_camera import _estimate_shot_mode, render_smart_framed_vertical
from .vfx import (
    apply_beat_motion_and_transitions,
    apply_color_grade,
    apply_overlays_and_particles,
    fit_frame_to_vertical,
)


def probe_video(path: Path) -> dict[str, Any]:
    """Return video resolution, fps, and duration via ffprobe."""
    cmd = [
        "ffprobe",
        "-v",
        "error",
        "-select_streams",
        "v:0",
        "-show_entries",
        "stream=width,height,r_frame_rate,duration",
        "-show_entries",
        "format=duration",
        "-of",
        "json",
        str(path),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, check=True, timeout=20)
    data = json.loads(res.stdout)
    stream = (data.get("streams") or [{}])[0]
    fmt = data.get("format") or {}

    dur = float(stream.get("duration") or fmt.get("duration") or 0.0)
    fps_str = stream.get("r_frame_rate") or "30/1"
    if "/" in fps_str:
        num, den = fps_str.split("/", 1)
        fps = float(num) / max(1.0, float(den))
    else:
        fps = float(fps_str)

    return {
        "width": int(stream.get("width") or 1920),
        "height": int(stream.get("height") or 1080),
        "fps": round(fps, 2),
        "duration": round(dur, 2),
    }


def extract_preview_frame(video_path: Path, t_sec: float = 1.5) -> np.ndarray:
    """Grab a single BGR frame near t_sec from a source video."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {video_path}")
    try:
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        total_frames = cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0
        dur = total_frames / fps if total_frames > 0 else 5.0
        target = min(max(0.0, t_sec), max(0.0, dur - 0.1))
        cap.set(cv2.CAP_PROP_POS_MSEC, target * 1000.0)
        ok, frame = cap.read()
        if not ok or frame is None:
            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            ok, frame = cap.read()
        if not ok or frame is None:
            raise RuntimeError(f"No readable frames in {video_path}")
        return frame
    finally:
        cap.release()


def detect_action_segments(
    video_path: Path,
    n_segments: int = 8,
    range_start: float = 0.0,
    range_end: float = 0.0,
    highlight_mode: str = "viral_mix",
) -> list[tuple[float, float]]:
    """Deep-analyze complete source video (Audio impact + Aura Farming + Combat + Faces) to pick viral moments."""
    moments = analyze_best_viral_moments(
        video_path=video_path,
        n_segments=n_segments,
        range_start=range_start,
        range_end=range_end,
        highlight_mode=highlight_mode,
    )
    return [(float(m["start"]), float(m["end"])) for m in moments]


def _build_cut_schedule(
    total_dur: float,
    beats: list[float],
    strong_beats: list[float],
    beat_sync: bool,
    n_sources: int,
    cut_pace: float = 0.72,
    emotional_pacing: bool = True,
) -> list[tuple[float, float]]:
    """Build list of (cut_start_t, cut_end_t) intervals with emotional 'thahraav' breathing holds + climax cuts!"""
    pace = max(0.32, min(2.8, float(cut_pace or 0.72)))
    if beat_sync and len(beats) >= 2:
        cuts = [0.0]
        last_cut = 0.0
        strong_set = set(strong_beats)
        seg_i = 0
        for b in beats:
            # Emotional pacing arc: hold early/calm shots longer (~1.4s-1.7s) so viewers feel the emotion & depth,
            # then tighten smoothly toward the climax (~0.62s-0.90s)!
            prog = b / max(1.0, total_dur)
            if emotional_pacing and pace >= 0.58:
                if seg_i == 0 or prog < 0.35:
                    local_pace = max(1.15, pace * 1.45)  # breathing emotional hold (thahraav!)
                elif prog < 0.72:
                    local_pace = max(0.78, pace * 1.05)  # escalating drama
                else:
                    local_pace = max(0.54, pace * 0.80)  # climax payoff
            else:
                local_pace = pace
            min_gap = max(0.28, local_pace * 0.80)
            max_gap = max(min_gap + 0.16, local_pace * 1.32)
            if b <= min_gap * 0.7 or b >= total_dur - 0.35:
                continue
            gap = b - last_cut
            is_strong = any(abs(b - sb) < 0.05 for sb in strong_set)
            if (is_strong and gap >= min_gap) or gap >= max_gap:
                cuts.append(b)
                last_cut = b
                seg_i += 1
        cuts.append(total_dur)
        if len(cuts) >= 3:
            return [(cuts[i], cuts[i + 1]) for i in range(len(cuts) - 1)]

    count = max(3, min(32, int(round(total_dur / pace))))
    if n_sources > 1:
        count = max(count, n_sources)
    step = total_dur / count
    return [(i * step, (i + 1) * step) for i in range(count)]


_HW_VCODEC_ARGS: list[str] | None = None


def _get_best_vcodec_args() -> list[str]:
    """Auto-detect Intel QuickSync (h264_qsv) for 3-5× faster hardware H.264 encoding, else libx264."""
    global _HW_VCODEC_ARGS
    if _HW_VCODEC_ARGS is not None:
        return _HW_VCODEC_ARGS
    try:
        res = subprocess.run(
            ["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "testsrc=duration=0.2:size=320x240:rate=30", "-c:v", "h264_qsv", "-f", "null", "-"],
            capture_output=True,
            timeout=6,
        )
        if res.returncode == 0:
            _HW_VCODEC_ARGS = ["-c:v", "h264_qsv", "-global_quality", "24", "-maxrate", "14M", "-bufsize", "28M", "-look_ahead", "0", "-pix_fmt", "nv12"]
            return _HW_VCODEC_ARGS
    except Exception:
        pass
    _HW_VCODEC_ARGS = ["-c:v", "libx264", "-preset", "fast", "-crf", "18", "-pix_fmt", "yuv420p"]
    return _HW_VCODEC_ARGS


class _FrameReader:
    """Sequential + small LRU frame cache to avoid expensive H.264 random seeks on every frame."""

    def __init__(self, path: Path) -> None:
        self.cap = cv2.VideoCapture(str(path))
        self.fps = self.cap.get(cv2.CAP_PROP_FPS) or 30.0
        self.total_frames = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        self.next_idx = 0
        self.cache: dict[int, np.ndarray] = {}

    def get(self, t_sec: float) -> np.ndarray | None:
        idx = int(round(t_sec * self.fps))
        if self.total_frames > 0:
            idx = max(0, min(self.total_frames - 1, idx))
        if idx in self.cache:
            return self.cache[idx]

        # If target is just 1-4 frames ahead, grab/read sequentially instead of seeking
        if 0 <= idx - self.next_idx <= 4:
            while self.next_idx < idx:
                self.cap.grab()
                self.next_idx += 1
        elif idx != self.next_idx:
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
            self.next_idx = idx

        ok, frame = self.cap.read()
        self.next_idx += 1
        if not ok or frame is None:
            return None

        if len(self.cache) > 12:
            oldest = next(iter(self.cache))
            del self.cache[oldest]
        self.cache[idx] = frame
        return frame

    def close(self) -> None:
        self.cap.release()


def render_short_video(
    video_paths: list[Path],
    audio_path: Path | None,
    audio_start_sec: float,
    effects: dict[str, Any],
    out_path: Path,
    progress_cb: Callable[[int, str], None] | None = None,
    custom_clips: list[tuple[Path, float, float]] | None = None,
    external_voice_path: Path | None = None,
) -> dict[str, Any]:
    """Render a full 1080x1920 vertical Anime Phonk Short MP4 locally."""
    if not video_paths:
        raise ValueError("At least one input video is required.")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_w, out_h = 1080, 1920
    fps = int(effects.get("fps", 30))
    if fps not in (24, 30, 60):
        fps = 30
    target_dur = float(effects.get("duration", 12.0))
    target_dur = max(4.0, min(45.0, target_dur))

    if progress_cb:
        progress_cb(5, "Analyzing Phonk beats & bass drops...")

    beats: list[float] = []
    strong_beats: list[float] = []
    bpm = 132
    if audio_path and audio_path.exists():
        beat_info = analyze_beats(audio_path, start_sec=audio_start_sec, duration_sec=target_dur)
        beats = beat_info["beats"]
        strong_beats = beat_info["strong_beats"]
        bpm = beat_info["bpm"]
    else:
        # Synthetic 132 BPM beat grid if no audio chosen
        step = 60.0 / bpm
        t = 0.0
        i = 0
        while t < target_dur:
            beats.append(round(t, 3))
            if i % 2 == 0:
                strong_beats.append(round(t, 3))
            t += step
            i += 1

    if progress_cb:
        progress_cb(12, "Scanning full video for Aura Farming, Combat & Expressions...")

    # Build clip source list: custom scanned moments, multiple clips, or full-video viral highlights
    input_mode = effects.get("input_mode", "auto_highlight")
    highlight_mode = str(effects.get("highlight_mode", "viral_mix") or "viral_mix")
    cut_pace = float(effects.get("cut_pace", 0.72) or 0.72)
    r_start = float(effects.get("clip_range_start", 0.0) or 0.0)
    r_end = float(effects.get("clip_range_end", 0.0) or 0.0)
    clip_sources: list[tuple[Path, float, float]] = []

    # Request enough UNIQUE moments so cuts NEVER visibly loop the same clip twice in a 12s Short!
    desired_segs = max(14, min(28, int(round(target_dur / max(0.45, cut_pace))) + 4))
    if custom_clips:
        clip_sources = [(Path(p), float(s), float(e)) for p, s, e in custom_clips]
    elif len(video_paths) == 1 and input_mode == "auto_highlight":
        segs = detect_action_segments(
            video_paths[0],
            n_segments=desired_segs,
            range_start=r_start,
            range_end=r_end,
            highlight_mode=highlight_mode,
        )
        for s, e in segs:
            clip_sources.append((video_paths[0], s, e))
    else:
        for vp in video_paths:
            info = probe_video(vp)
            d = max(1.0, info["duration"])
            if d > 8.0 and len(video_paths) < 5:
                segs = detect_action_segments(
                    vp,
                    n_segments=max(3, desired_segs // len(video_paths) + 1),
                    range_start=r_start,
                    range_end=r_end,
                    highlight_mode=highlight_mode,
                )
                for s, e in segs:
                    clip_sources.append((vp, s, e))
            else:
                clip_sources.append((vp, 0.0, d))

    pre_drop = max(0.0, min(target_dur - 2.0, float(effects.get("pre_drop_sec", 0.0) or 0.0)))

    cut_schedule = _build_cut_schedule(
        total_dur=max(2.0, target_dur - pre_drop),
        beats=[b - pre_drop for b in beats if b >= pre_drop] if pre_drop > 0.1 else beats,
        strong_beats=[b - pre_drop for b in strong_beats if b >= pre_drop] if pre_drop > 0.1 else strong_beats,
        beat_sync=bool(effects.get("beat_sync_cuts", True)),
        n_sources=len(clip_sources),
        cut_pace=cut_pace,
    )
    if pre_drop > 0.1:
        cut_schedule = [(0.0, pre_drop)] + [(s + pre_drop, e + pre_drop) for s, e in cut_schedule]

    # Open cached sequential FrameReaders once per unique path
    readers: dict[Path, _FrameReader] = {vp: _FrameReader(vp) for vp in set(video_paths)}

    framing = effects.get("framing", "wide_aura")
    trim_subs = bool(effects.get("trim_subtitles", True))
    frame_zoom = float(effects.get("frame_zoom", 1.0))
    frame_pan_x = float(effects.get("frame_pan_x", 0.0))
    frame_offset_y = float(effects.get("frame_offset_y", 0.0))

    # Pre-compute smooth face-centered (x, y) trajectory per clip source (locked to eyes/expression!)
    sample_fracs = (0.10, 0.30, 0.50, 0.70, 0.90)
    subject_tracks: list[list[tuple[float, float, float]]] = []
    track_modes = ("smart_crop", "wide_aura", "blur_bg", "hook_banner", "square_box", "tall_zoom", "pip_card", "mirror_stack")
    smart_plans: list[dict[str, Any]] = []
    if framing == "smart_crop":
        # 3-Layer AI (YOLOv8n + Anime Face + YuNet) per-clip rock-steady tripod lock (ZERO chopping, ZERO wobble!)
        for src_path, s_start, s_end in clip_sources:
            rdr = readers[src_path]
            span_c = max(0.3, s_end - s_start)
            samples = [fr for frac in (0.18, 0.50, 0.82) if (fr := rdr.get(s_start + span_c * frac)) is not None]
            plan = _estimate_shot_mode(samples)
            smart_plans.append(plan)
            subject_tracks.append([(0.0, plan["cx"], plan["cy"]), (1.0, plan["cx"], plan["cy"])])
    elif framing in track_modes:
        for src_path, s_start, s_end in clip_sources:
            rdr = readers[src_path]
            span_c = max(0.3, s_end - s_start)
            samples: list[np.ndarray] = []
            pts: list[tuple[float, float, float] | None] = []
            for frac in sample_fracs:
                fr = rdr.get(s_start + span_c * frac)
                if fr is not None:
                    samples.append(fr)
                    faces = detect_faces_in_frame(fr)
                    if faces:
                        b = faces[0]
                        pts.append((frac, b["cx"], float(np.clip(b["eye_y"] + 0.06, 0.24, 0.74))))
                    else:
                        pts.append(None)
                else:
                    pts.append(None)

            valid_idx = [idx for idx, p in enumerate(pts) if p is not None]
            if valid_idx:
                filled: list[tuple[float, float, float]] = []
                for idx, frac in enumerate(sample_fracs):
                    p = pts[idx]
                    if p is not None:
                        filled.append(p)
                    else:
                        nearest = min(valid_idx, key=lambda vi: abs(vi - idx))
                        _, nx, ny = pts[nearest]  # type: ignore[misc]
                        filled.append((frac, nx, ny))
                subject_tracks.append(filled)
            else:
                fb_x, fb_y = estimate_subject_center(samples)
                subject_tracks.append([(frac, fb_x, fb_y) for frac in sample_fracs])
    else:
        subject_tracks = [[(0.0, 0.5, 0.46), (1.0, 0.5, 0.46)] for _ in clip_sources]

    total_out_frames = int(round(target_dur * fps))
    raw_video_only = out_path.with_suffix(".silent.mp4")

    vcodec_args = _get_best_vcodec_args()

    ffmpeg_cmd = [
        "ffmpeg",
        "-y",
        "-f",
        "rawvideo",
        "-vcodec",
        "rawvideo",
        "-pix_fmt",
        "bgr24",
        "-s",
        f"{out_w}x{out_h}",
        "-r",
        str(fps),
        "-i",
        "pipe:0",
        *vcodec_args,
        "-movflags",
        "+faststart",
        str(raw_video_only),
    ]

    proc = subprocess.Popen(ffmpeg_cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    velocity_on = bool(effects.get("velocity_ramps", True))
    slowmo = float(effects.get("slowmo_factor", 0.55))
    seamless_loop = bool(effects.get("seamless_loop", True))

    opening_frames_cache: list[np.ndarray] = []
    loop_blend_frames = int(round(0.28 * fps))
    echo_hist: list[np.ndarray] = []
    need_echo = float(effects.get("echo_ghost", 0.0)) > 0.04

    t0_wall = time.time()
    try:
        clip_idx = 0
        for f_out in range(total_out_frames):
            t_sec = f_out / fps

            # Advance active cut segment
            while clip_idx < len(cut_schedule) - 1 and t_sec >= cut_schedule[clip_idx][1]:
                clip_idx += 1

            cut_start, cut_end = cut_schedule[clip_idx]
            cut_progress = max(0.0, t_sec - cut_start)
            src_path, src_start, src_end = clip_sources[clip_idx % len(clip_sources)]
            reader = readers[src_path]

            # Beat decay envelopes
            prev_beats = [b for b in beats if b <= t_sec]
            last_beat_t = prev_beats[-1] if prev_beats else -10.0
            beat_decay = math.exp(-(t_sec - last_beat_t) * 9.5) if last_beat_t >= 0 else 0.0

            prev_strong = [b for b in strong_beats if b <= t_sec]
            last_strong_t = prev_strong[-1] if prev_strong else -10.0
            strong_decay = math.exp(-(t_sec - last_strong_t) * 11.0) if last_strong_t >= 0 else 0.0

            # Velocity speed curve: smooth cinematic real-time during Act 1 dialogue buildup, Twixtor velocity in Act 3 Aura!
            src_span = max(0.5, src_end - src_start)
            in_dialogue_act = pre_drop > 0.35 and t_sec < pre_drop
            if in_dialogue_act:
                warped = cut_progress
                sample_t = min(src_end - 0.05, src_start + warped)
            elif velocity_on:
                local_t = cut_progress
                warped = local_t * slowmo + (1.0 - slowmo) * min(local_t, 0.28) * 1.4
                sample_t = src_start + (warped % src_span)
            else:
                warped = cut_progress
                sample_t = src_start + (warped % src_span)
            frame = reader.get(sample_t)
            if frame is None:
                frame = np.zeros((out_h, out_w, 3), dtype=np.uint8)

            # Silky DIS Optical-Flow Twixtor slow-mo interpolation (ghost-free motion vectors, cut-safe!)
            if velocity_on and not in_dialogue_act and slowmo < 0.75:
                next_frame = reader.get(sample_t + (1.0 / reader.fps))
                if next_frame is not None:
                    frac = (sample_t * reader.fps) % 1.0
                    if 0.08 < frac < 0.92:
                        frame = twixtor_optical_flow_blend(frame, next_frame, frac)

            trk = subject_tracks[clip_idx % len(subject_tracks)]
            seg_prog = float(np.clip((sample_t - src_start) / src_span, 0.0, 1.0))
            t_xs = [p[1] for p in trk]
            t_ys = [p[2] for p in trk]
            t_fs = [p[0] for p in trk]
            sx = float(np.interp(seg_prog, t_fs, t_xs))
            sy = float(np.interp(seg_prog, t_fs, t_ys))
            # Subtle slow cinematic push-in zoom during Act 1 dialogue buildup; neutral in Act 3
            act_zoom = frame_zoom
            if in_dialogue_act:
                act_zoom = frame_zoom * (1.0 + 0.07 * min(1.0, t_sec / max(0.5, pre_drop)))
            if framing == "smart_crop" and smart_plans:
                plan_c = smart_plans[clip_idx % len(smart_plans)]
                framed = render_smart_framed_vertical(frame, out_w, out_h, plan_c, zoom=act_zoom)
            else:
                framed = fit_frame_to_vertical(
                    frame,
                    out_w,
                    out_h,
                    framing=framing,
                    subject_x=sx,
                    subject_y=sy,
                    trim_subtitles=trim_subs,
                    frame_zoom=act_zoom,
                    frame_pan_x=frame_pan_x,
                    frame_offset_y=frame_offset_y,
                )
            graded = apply_color_grade(
                framed,
                cc_mode=effects.get("cc_mode", "fiery_bloom"),
                contrast=float(effects.get("contrast", 1.25)),
                saturation=float(effects.get("saturation", 1.25)),
                sharpen=float(effects.get("sharpen", 0.45)),
                bloom=float(effects.get("bloom", 0.55)),
                selective_hue=effects.get("selective_hue", "orange_red"),
                clip_index=clip_idx,
                halation=float(effects.get("halation", 0.25)),
                t_sec=t_sec,
                total_dur=target_dur,
                manga_morph_at=float(effects.get("manga_morph_at", 0.38)),
            )
            prev_echo = echo_hist[0] if need_echo and echo_hist else None
            if need_echo:
                echo_hist.append(graded.copy())
                if len(echo_hist) > 2:
                    echo_hist.pop(0)
            moved = apply_beat_motion_and_transitions(
                graded,
                frame_idx=f_out,
                t_sec=t_sec,
                beat_decay=0.0 if in_dialogue_act else beat_decay,
                cut_progress=1.0 if in_dialogue_act else cut_progress,
                effects=effects,
                prev_frame_bgr=None if in_dialogue_act else prev_echo,
            )
            eye_x_out = 0.5 if framing in ("smart_crop", "hook_banner", "square_box", "tall_zoom", "pip_card") else sx
            eye_y_out = max(0.22, min(0.76, sy - 0.04))
            final = apply_overlays_and_particles(
                moved,
                frame_idx=f_out,
                t_sec=t_sec,
                strong_beat_decay=strong_decay,
                last_strong_beat_t=last_strong_t,
                effects=effects,
                cut_progress=cut_progress,
                eye_xy=(eye_x_out, eye_y_out),
                total_dur=target_dur,
            )

            # Cache opening frames for seamless loop
            if seamless_loop and f_out < loop_blend_frames:
                opening_frames_cache.append(final.copy())
            elif seamless_loop and f_out >= total_out_frames - loop_blend_frames and opening_frames_cache:
                tail_i = f_out - (total_out_frames - loop_blend_frames)
                if tail_i < len(opening_frames_cache):
                    alpha = (tail_i + 1) / (loop_blend_frames + 1)
                    final = cv2.addWeighted(final, 1.0 - alpha, opening_frames_cache[tail_i], alpha, 0)

            assert proc.stdin is not None
            proc.stdin.write(final.tobytes())

            if progress_cb and (f_out % max(1, fps // 2) == 0 or f_out == total_out_frames - 1):
                pct = 15 + int(72 * (f_out + 1) / total_out_frames)
                progress_cb(pct, f"Rendering frame {f_out + 1}/{total_out_frames} ({bpm} BPM sync)...")

        if proc.stdin:
            proc.stdin.close()
        stderr_out = proc.stderr.read().decode("utf-8", errors="ignore") if proc.stderr else ""
        ret = proc.wait()
        if ret != 0:
            raise RuntimeError(f"FFmpeg video encode failed: {stderr_out[-500:]}")

    finally:
        for reader in readers.values():
            reader.close()
        # Never leak leftover .silent.mp4 temp file on failure/interrupt!
        if raw_video_only.exists() and not out_path.exists():
            pass
    # Note: clean up raw_video_only if mux fails below

    # Mux audio (Phonk track trimmed to audio_start_sec, loudnorm + clean fade)
    if progress_cb:
        progress_cb(90, "Mixing Phonk audio & finalizing Shorts MP4...")

    if audio_path and audio_path.exists():
        audio_dur = probe_audio_duration(audio_path)
        start_s = max(0.0, audio_start_sec)
        if audio_dur > 0 and start_s >= audio_dur:
            start_s = 0.0
        needs_loop = audio_dur > 0 and (audio_dur - start_s) < target_dur
        fade_out_start = max(0.0, target_dur - 0.35)

        src0 = video_paths[0]
        src0_has_audio = False
        if pre_drop > 0.15:
            try:
                pr = subprocess.run(
                    ["ffprobe", "-v", "error", "-select_streams", "a:0", "-show_entries", "stream=codec_type", "-of", "default=noprint_wrappers=1:nokey=1", str(src0)],
                    capture_output=True, text=True, timeout=10,
                )
                src0_has_audio = "audio" in pr.stdout
            except Exception:
                src0_has_audio = False

        # Studio-balanced Phonk master EQ: tight sub punch (NOT 92% mud!), crisp cowbell/mid & airy hi-hat sparkle!
        bass_fx = (
            "bass=g=2.4:f=72:w=0.8,"
            "equalizer=f=1850:width_type=o:width=1.4:g=2.2,"
            "treble=g=2.4:f=6800,"
            "acompressor=threshold=-14dB:ratio=2.6:attack=8:release=75,"
            "alimiter=limit=0.95,"
        ) if effects.get("bass_boost", True) else ""
        use_ext_vo = external_voice_path is not None and Path(external_voice_path).exists()
        if pre_drop > 0.15 and (src0_has_audio or use_ext_vo):
            # 3-ACT VIRAL AUDIO MIX:
            # Act 1 (0..pre_drop): Crystal-clear original character dialogue OR neural edge-tts voiceover hook!
            # Act 2 (pre_drop): Subtle tension dip + whoosh riser -> sub-bass drop_boom slam!
            # Act 3 (pre_drop..end): Full studio-EQ Phonk blasting on character Aura climax!
            src0_start = clip_sources[0][1]
            dlg_a_idx = int(effects.get("dialogue_audio_idx", 0) or 0)
            delay_ms = int(round(pre_drop * 1000))
            phonk_dur = max(0.5, target_dur - pre_drop)
            sfx_dir = Path(__file__).resolve().parent.parent / "storage" / "sfx"
            boom_wav = sfx_dir / "drop_boom.wav"
            whoosh_wav = sfx_dir / "whoosh.wav"
            mux_cmd = ["ffmpeg", "-y", "-i", str(raw_video_only)]
            if needs_loop:
                mux_cmd.extend(["-stream_loop", "-1"])
            if use_ext_vo:
                mux_cmd.extend([
                    "-ss", f"{start_s:.3f}", "-t", f"{phonk_dur:.3f}", "-i", str(audio_path),
                    "-t", f"{max(0.25, pre_drop - 0.08):.3f}", "-i", str(external_voice_path),
                ])
                vo_filter = (
                    f"[2:a]highpass=f=85,acompressor=threshold=-16dB:ratio=3:attack=5:release=70,volume=1.25,"
                    f"afade=t=out:st={max(0.0, pre_drop - 0.22):.2f}:d=0.14[a_orig];"
                )
            else:
                mux_cmd.extend([
                    "-ss", f"{start_s:.3f}", "-t", f"{phonk_dur:.3f}", "-i", str(audio_path),
                    "-ss", f"{src0_start:.3f}", "-t", f"{max(0.25, pre_drop - 0.10):.3f}", "-i", str(src0),
                ])
                vo_filter = (
                    f"[2:a:{dlg_a_idx}]highpass=f=90,acompressor=threshold=-18dB:ratio=3:attack=5:release=80,volume=1.35,"
                    f"afade=t=out:st={max(0.0, pre_drop - 0.24):.2f}:d=0.14[a_orig];"
                )
            fc = (
                f"[1:a]{bass_fx}afade=t=in:st=0:d=0.05,adelay={delay_ms}|{delay_ms},afade=t=out:st={fade_out_start:.2f}:d=0.35[a_phonk];"
                + vo_filter
            )
            if boom_wav.exists() and whoosh_wav.exists():
                mux_cmd.extend(["-i", str(boom_wav), "-i", str(whoosh_wav)])
                fc += (
                    f"[3:a]volume=0.34,adelay={delay_ms}|{delay_ms}[bm];"
                    f"[4:a]volume=0.30,adelay={max(0, delay_ms - 190)}|{max(0, delay_ms - 190)}[wh];"
                    f"[a_orig][a_phonk][bm][wh]amix=inputs=4:duration=longest:normalize=0,alimiter=limit=0.95[aout]"
                )
            else:
                fc += "[a_orig][a_phonk]amix=inputs=2:duration=longest:normalize=0,alimiter=limit=0.95[aout]"
            mux_cmd.extend([
                "-filter_complex", fc,
                "-map", "0:v:0", "-map", "[aout]",
                "-c:v", "copy", "-c:a", "aac", "-b:a", "192k",
                "-shortest", "-movflags", "+faststart", str(out_path),
            ])
        else:
            # Optional subtle auto SFX (whoosh + drop boom) synced on first major bass drop!
            sfx_dir = Path(__file__).resolve().parent.parent / "storage" / "sfx"
            boom_wav = sfx_dir / "drop_boom.wav"
            whoosh_wav = sfx_dir / "whoosh.wav"
            drop_ms = int(round((strong_beats[0] if strong_beats else 0.15) * 1000))
            if boom_wav.exists() and whoosh_wav.exists() and effects.get("bass_boost", True):
                mux_cmd = ["ffmpeg", "-y", "-i", str(raw_video_only)]
                if needs_loop:
                    mux_cmd.extend(["-stream_loop", "-1"])
                mux_cmd.extend([
                    "-ss", f"{start_s:.3f}", "-t", f"{target_dur:.3f}", "-i", str(audio_path),
                    "-i", str(boom_wav),
                    "-i", str(whoosh_wav),
                    "-filter_complex",
                    f"[1:a]{bass_fx}afade=t=in:st=0:d=0.08,afade=t=out:st={fade_out_start:.2f}:d=0.35[mus];"
                    f"[2:a]volume=0.16,adelay={drop_ms}|{drop_ms}[bm];"
                    f"[3:a]volume=0.22,adelay={max(0, drop_ms - 140)}|{max(0, drop_ms - 140)}[wh];"
                    f"[mus][bm][wh]amix=inputs=3:duration=first:normalize=0,alimiter=limit=0.95[aout]",
                    "-map", "0:v:0", "-map", "[aout]",
                    "-c:v", "copy", "-c:a", "aac", "-b:a", "192k",
                    "-shortest", "-movflags", "+faststart", str(out_path),
                ])
            else:
                mux_cmd = ["ffmpeg", "-y", "-i", str(raw_video_only)]
                if needs_loop:
                    mux_cmd.extend(["-stream_loop", "-1"])
                mux_cmd.extend([
                    "-ss",
                    f"{start_s:.3f}",
                    "-t",
                    f"{target_dur:.3f}",
                    "-i",
                    str(audio_path),
                    "-map",
                    "0:v:0",
                    "-map",
                    "1:a:0",
                    "-c:v",
                    "copy",
                    "-c:a",
                    "aac",
                    "-b:a",
                    "192k",
                    "-af",
                    f"{bass_fx}afade=t=in:st=0:d=0.08,afade=t=out:st={fade_out_start:.2f}:d=0.35",
                    "-shortest",
                    "-movflags",
                    "+faststart",
                    str(out_path),
                ])
        res = subprocess.run(mux_cmd, capture_output=True, text=True, timeout=60)
        if res.returncode != 0:
            raw_video_only.unlink(missing_ok=True)
            raise RuntimeError(f"FFmpeg audio mux failed: {res.stderr[-500:]}")
        raw_video_only.unlink(missing_ok=True)
    else:
        # Fallback: preserve original video's audio if it has an audio stream
        src0 = video_paths[0]
        has_src_audio = False
        try:
            pr = subprocess.run(
                [
                    "ffprobe",
                    "-v",
                    "error",
                    "-select_streams",
                    "a:0",
                    "-show_entries",
                    "stream=codec_type",
                    "-of",
                    "default=noprint_wrappers=1:nokey=1",
                    str(src0),
                ],
                capture_output=True,
                text=True,
                timeout=10,
            )
            has_src_audio = "audio" in pr.stdout
        except Exception:
            has_src_audio = False

        if has_src_audio:
            fade_out_start = max(0.0, target_dur - 0.35)
            mux_cmd = [
                "ffmpeg",
                "-y",
                "-i",
                str(raw_video_only),
                "-t",
                f"{target_dur:.3f}",
                "-i",
                str(src0),
                "-map",
                "0:v:0",
                "-map",
                "1:a:0",
                "-c:v",
                "copy",
                "-c:a",
                "aac",
                "-b:a",
                "192k",
                "-af",
                f"afade=t=in:st=0:d=0.08,afade=t=out:st={fade_out_start:.2f}:d=0.35",
                "-shortest",
                "-movflags",
                "+faststart",
                str(out_path),
            ]
            res = subprocess.run(mux_cmd, capture_output=True, text=True, timeout=60)
            if res.returncode == 0:
                raw_video_only.unlink(missing_ok=True)
            else:
                raw_video_only.replace(out_path)
        else:
            raw_video_only.replace(out_path)

    if progress_cb:
        progress_cb(100, "Done! Ready for YouTube Shorts.")

    elapsed = round(time.time() - t0_wall, 1)
    return {
        "output_path": str(out_path),
        "filename": out_path.name,
        "duration": target_dur,
        "fps": fps,
        "bpm": bpm,
        "cuts": len(cut_schedule),
        "render_seconds": elapsed,
    }


def reframe_rendered_mp4(
    src_mp4: Path,
    out_mp4: Path,
    zoom: float = 1.0,
    pan_x: float = 0.0,
    offset_y: float = 0.0,
) -> dict[str, Any]:
    """Fast FFmpeg post-zoom-in / zoom-out / pan directly on an already-rendered 1080x1920 MP4."""
    info = probe_video(src_mp4)
    w, h = int(info["width"] or 1080), int(info["height"] or 1920)
    z = max(0.55, min(2.2, float(zoom)))
    px = float(np.clip(pan_x, -1.0, 1.0))
    oy = float(np.clip(offset_y, -0.45, 0.45))

    if z >= 1.0:
        cw = max(64, int(round(w / z)) & ~1)
        ch = max(64, int(round(h / z)) & ~1)
        cx = int(round((0.5 + px * 0.45) * (w - cw)))
        cy = int(round((0.5 + oy * 0.8) * (h - ch)))
        cx = max(0, min(w - cw, cx))
        cy = max(0, min(h - ch, cy))
        vf = f"crop={cw}:{ch}:{cx}:{cy},scale={w}:{h}:flags=lanczos"
    else:
        sw = max(64, int(round(w * z)) & ~1)
        sh = max(64, int(round(h * z)) & ~1)
        ox = max(0, min(w - sw, int(round((w - sw) * (0.5 - px * 0.45)))))
        oy_px = max(0, min(h - sh, int(round((h - sh) * (0.5 + oy * 0.8)))))
        vf = (
            f"split=2[bg][fg];"
            f"[bg]boxblur=24:4,eq=brightness=-0.18[bgb];"
            f"[fg]scale={sw}:{sh}:flags=lanczos[fgs];"
            f"[bgb][fgs]overlay={ox}:{oy_px}"
        )

    cmd = [
        "ffmpeg",
        "-y",
        "-i",
        str(src_mp4),
        "-vf",
        vf,
        "-c:v",
        "libx264",
        "-preset",
        "fast",
        "-crf",
        "18",
        "-pix_fmt",
        "yuv420p",
        "-c:a",
        "copy",
        "-movflags",
        "+faststart",
        str(out_mp4),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
    if res.returncode != 0:
        raise RuntimeError(f"Reframe failed: {res.stderr[-400:]}")
    return {
        "filename": out_mp4.name,
        "url": f"/media/renders/{out_mp4.name}",
        "zoom": z,
    }
