"""Complete Video Viral Moment Analyzer: Audio Impact + Aura Farming + Combat + Character Expression."""

from __future__ import annotations

import subprocess
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from .face_detector import detect_faces_in_frame, score_character_expression


def extract_video_audio_energy(video_path: Path, bin_sec: float = 0.25) -> tuple[np.ndarray, np.ndarray]:
    """Extract per-bin RMS loudness and transient bass/impact punch from the source video's own audio track."""
    cmd = [
        "ffmpeg",
        "-v",
        "error",
        "-i",
        str(video_path),
        "-vn",
        "-ac",
        "1",
        "-ar",
        "8000",
        "-f",
        "s16le",
        "pipe:1",
    ]
    try:
        res = subprocess.run(cmd, capture_output=True, timeout=25)
        if res.returncode != 0 or len(res.stdout) < 1600:
            return np.zeros(1, dtype=np.float32), np.zeros(1, dtype=np.float32)
        pcm = np.frombuffer(res.stdout, dtype=np.int16).astype(np.float32) / 32768.0
    except Exception:
        return np.zeros(1, dtype=np.float32), np.zeros(1, dtype=np.float32)

    sr = 8000
    step = max(200, int(round(sr * bin_sec)))
    n_bins = max(1, len(pcm) // step)
    trimmed = pcm[: n_bins * step].reshape(n_bins, step)
    rms = np.sqrt(np.mean(trimmed * trimmed, axis=1) + 1e-9)

    # Low-frequency / punch envelope (~sub-400Hz energy via moving average)
    k_lp = 20
    kernel = np.ones(k_lp, dtype=np.float32) / k_lp
    low_band = np.convolve(np.abs(pcm[: n_bins * step]), kernel, mode="same").reshape(n_bins, step)
    bass_env = np.mean(low_band, axis=1)

    # Normalize to 0..1 relative to video's 95th percentile so loud action punches stand out cleanly
    p95_rms = float(np.percentile(rms, 95)) + 1e-6
    p95_bass = float(np.percentile(bass_env, 95)) + 1e-6
    rms_norm = np.clip(rms / p95_rms, 0.0, 1.5).astype(np.float32)

    # Transient punch: sudden rise over local smoothed baseline
    k_sm = min(17, max(3, n_bins // 8 | 1))
    baseline = np.convolve(rms_norm, np.ones(k_sm, dtype=np.float32) / k_sm, mode="same")
    punch = np.clip((rms_norm - baseline) * 2.2 + (bass_env / p95_bass) * 0.45, 0.0, 1.5).astype(np.float32)
    return rms_norm, punch


def _compute_aura_and_dialogue_signals(
    frame_bgr: np.ndarray,
    faces: list[dict[str, float]],
    motion: float,
    audio_rms: float,
    audio_punch: float,
) -> dict[str, float]:
    """Measure anime aura-farming aesthetics, glowing eyes, kinetic combat, and talking-dialogue likelihood."""
    small = cv2.resize(frame_bgr, (224, 126), interpolation=cv2.INTER_AREA)
    sh, sw = small.shape[:2]
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV).astype(np.float32)
    sat = hsv[..., 1] / 255.0
    val = hsv[..., 2] / 255.0

    # 1. Aura Farming aesthetic: dark dramatic backdrop + vivid neon glow / glowing energy halo
    dark_bg_ratio = float(np.mean(gray < 46))
    neon_aura_ratio = float(np.mean((sat > 0.44) & (val > 0.38)))
    bright_core_ratio = float(np.mean((sat > 0.30) & (val > 0.78)))
    rim_edges = cv2.Canny(gray, 70, 180)
    aura_rim = float(np.mean((rim_edges > 0) & (sat > 0.32)))

    eye_glow = 0.0
    face_pop = 0.0
    if faces:
        b = faces[0]
        x1 = max(0, int(round(b["x1"] / frame_bgr.shape[1] * sw)))
        y1 = max(0, int(round(b["y1"] / frame_bgr.shape[0] * sh)))
        x2 = min(sw, max(x1 + 2, int(round(b["x2"] / frame_bgr.shape[1] * sw))))
        y2 = min(sh, max(y1 + 2, int(round(b["y2"] / frame_bgr.shape[0] * sh))))
        fh_b = y2 - y1
        eye_y0 = y1 + int(fh_b * 0.14)
        eye_y1 = y1 + int(fh_b * 0.56)
        eye_hsv = hsv[eye_y0:eye_y1, x1:x2]
        eye_gray = gray[eye_y0:eye_y1, x1:x2]
        if eye_hsv.size > 0 and eye_gray.size > 0:
            # Glowing Jinwoo/Gojo/demon eyes: bright luminous iris points inside shadowed/contrasty upper face
            e_sat = eye_hsv[..., 1] / 255.0
            e_val = eye_hsv[..., 2] / 255.0
            eye_glow = float(np.mean(((e_val > 0.78) & (e_sat > 0.25)) | (e_val > 0.91)))
            face_pop = float(np.std(eye_gray)) / 64.0

    # Dramatic lighting bonus (dark shadows + glowing eyes or neon energy aura)
    dramatic_aura = (
        (dark_bg_ratio * 24.0 if dark_bg_ratio > 0.22 else dark_bg_ratio * 10.0)
        + min(neon_aura_ratio, 0.38) * 65.0
        + min(bright_core_ratio, 0.18) * 55.0
        + min(aura_rim, 0.15) * 90.0
        + min(eye_glow, 0.25) * 145.0
        + min(face_pop, 1.3) * 10.0
    )

    # 2. Combat / Action Intensity: kinetic motion + audio punch/loudness + slash/flash gradients
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    edge_energy = float(np.mean(np.sqrt(gx * gx + gy * gy))) / 45.0
    combat_score = (
        min(motion, 28.0) * 1.45
        + min(audio_rms, 1.3) * 20.0
        + min(audio_punch, 1.4) * 22.0
        + min(edge_energy, 1.5) * 12.0
        + min(neon_aura_ratio, 0.45) * 35.0
    )

    # 3. Filler Talking / Subtitle Penalty: static camera + white subtitle bar at bottom + low aura + low audio punch
    sub_strip = gray[int(sh * 0.77) : int(sh * 0.94), int(sw * 0.15) : int(sw * 0.85)]
    sub_white = float(np.mean(sub_strip > 205)) if sub_strip.size > 0 else 0.0
    is_static_talking = motion < 5.5 and audio_punch < 0.45 and neon_aura_ratio < 0.12 and eye_glow < 0.04
    dialogue_penalty = 0.0
    if is_static_talking:
        dialogue_penalty += 26.0
    if sub_white > 0.022 and eye_glow < 0.06 and neon_aura_ratio < 0.22:
        dialogue_penalty += min(38.0, 16.0 + sub_white * 260.0)

    # 3b. OP/ED Credit Text Penalty: bright thin vertical/corner credits text (common in anime openings!)
    left_c = gray[:, : int(sw * 0.28)]
    right_c = gray[:, int(sw * 0.72) :]
    cred_edges = float(np.mean(cv2.Canny(left_c, 120, 220) > 0)) + float(np.mean(cv2.Canny(right_c, 120, 220) > 0))
    if cred_edges > 0.22 and motion < 14.0:
        dialogue_penalty += 22.0
    # Overexposed white/yellow bloom OP flash penalty (avoids washed-out 0.0s hook frames!)
    if float(np.mean(val > 0.90)) > 0.36:
        dialogue_penalty += 34.0

    return {
        "aura": float(dramatic_aura),
        "combat": float(combat_score),
        "dialogue_penalty": float(dialogue_penalty),
        "eye_glow": float(eye_glow),
        "dark_bg": float(dark_bg_ratio),
        "neon": float(neon_aura_ratio),
    }


def analyze_best_viral_moments(
    video_path: Path,
    n_segments: int = 10,
    range_start: float = 0.0,
    range_end: float = 0.0,
    highlight_mode: str = "viral_mix",
    bin_audio: tuple[np.ndarray, np.ndarray] | None = None,
) -> list[dict[str, Any]]:
    """Scan the entire source video (visuals + audio bass + faces + aura + combat) and return top viral clips."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return [{"start": 0.0, "end": 2.5, "score": 1.0, "aura": 0.0, "combat": 0.0, "tag": "fallback", "has_face": False}]

    try:
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        dur = total_frames / fps if total_frames > 0 else 10.0

        if dur <= 4.0:
            return [{"start": 0.0, "end": dur, "score": 50.0, "aura": 25.0, "combat": 25.0, "tag": "full_clip", "has_face": True}]

        win_s = max(0.0, min(dur - 2.0, float(range_start or 0.0)))
        win_e = float(range_end or 0.0)
        if win_e <= win_s + 1.5 or win_e > dur:
            win_e = dur

        # Skip anime OP/ED credits automatically on full episodes (>14 min) so we pick REAL story/fights, not Opening song credits!
        if float(range_start or 0.0) <= 0.0 and float(range_end or 0.0) <= 0.0:
            if dur > 840.0:
                win_s = max(win_s, 110.0)   # Skip cold-open recap/OP song overlap
                win_e = min(win_e, dur - 95.0)  # Skip ED credits
            elif dur > 30.0:
                win_s = max(win_s, 1.5)
                win_e = min(win_e, dur - 1.5)

        bin_sec = 0.25
        if bin_audio is not None:
            rms_arr, punch_arr = bin_audio
        else:
            rms_arr, punch_arr = extract_video_audio_energy(video_path, bin_sec=bin_sec)

        start_f = int(win_s * fps)
        end_f = int(win_e * fps)
        span_sec = win_e - win_s
        # Complete thorough scan across the entire video (~0.7s-0.9s interval)
        sample_hz = 1.15 if span_sec > 240.0 else (1.5 if span_sec > 60.0 else 2.4)
        step_frames = max(1, int(round(fps / sample_hz)))
        use_seek = step_frames > 28

        if start_f > 0:
            cap.set(cv2.CAP_PROP_POS_FRAMES, start_f)

        records: list[dict[str, Any]] = []
        anime_hits = 0
        prev_gray = None
        f_idx = start_f

        while f_idx < end_f:
            if use_seek and f_idx > start_f:
                cap.set(cv2.CAP_PROP_POS_FRAMES, f_idx)
            ok, frame = cap.read()
            if not ok or frame is None:
                break

            t_sec = f_idx / fps
            small = cv2.resize(frame, (192, 108), interpolation=cv2.INTER_AREA)
            gray_f = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY).astype(np.float32)
            motion = float(np.mean(np.abs(gray_f - prev_gray))) if prev_gray is not None else 4.0
            prev_gray = gray_f

            b_idx = min(len(rms_arr) - 1, max(0, int(t_sec / bin_sec)))
            a_rms = float(rms_arr[b_idx])
            a_punch = float(punch_arr[b_idx])

            faces = detect_faces_in_frame(frame, allow_realistic=(anime_hits < 4))
            if faces and faces[0].get("kind", 0.0) == 0.0:
                anime_hits += 1

            expr = score_character_expression(frame, faces=faces, motion=motion)
            sig = _compute_aura_and_dialogue_signals(frame, faces, motion, a_rms, a_punch)

            has_face = bool(expr["has_face"])
            base_expr = float(expr["score"])

            if highlight_mode == "aura_only":
                raw = (
                    (base_expr * 0.65 if has_face else 12.0)
                    + sig["aura"] * 1.45
                    + sig["combat"] * 0.35
                    - sig["dialogue_penalty"] * 1.2
                )
            elif highlight_mode == "combat_peak":
                raw = (
                    (base_expr * 0.55 if has_face else 20.0)
                    + sig["combat"] * 1.45
                    + sig["aura"] * 0.55
                    - sig["dialogue_penalty"]
                )
            else:
                # Default "viral_mix": Demands BOTH character presence/expression + aura/combat excitement!
                raw = (
                    base_expr * (0.75 if has_face else 0.50)
                    + sig["aura"] * 1.05
                    + sig["combat"] * 0.90
                    - sig["dialogue_penalty"] * 1.15
                )

            # Reject dead black/empty cave walls, blown white flashes, or pure outro credits text!
            mean_l = float(np.mean(gray_f))
            std_l = float(np.std(gray_f))
            p90_l = float(np.percentile(gray_f, 90))
            if (mean_l < 36.0 and p90_l < 130.0) or mean_l < 22.0 or mean_l > 212.0 or std_l < 19.0:
                raw = 0.1
            else:
                # Emotional Depth & Clarity Bonus: reward expressive well-lit faces + shallow DOF (crisp subject vs calm bg)!
                if has_face and 56.0 <= mean_l <= 168.0:
                    raw += 22.0
                if mean_l < 52.0:
                    raw -= 18.0  # mildly favor clearly visible scenes over very dark shots
                # Foreground/background sharpness separation (cinema depth-of-field cue!)
                ch, cw = gray_f.shape[:2]
                center_lap = float(cv2.Laplacian(gray_f[int(ch*0.18):int(ch*0.82), int(cw*0.20):int(cw*0.80)], cv2.CV_32F).var())
                edge_lap = float(cv2.Laplacian(gray_f[:, :int(cw*0.18)], cv2.CV_32F).var()) + 1.0
                if center_lap / edge_lap > 1.35:
                    raw += 12.0

            tag = "aura" if sig["aura"] >= sig["combat"] * 0.9 else "combat"
            # Compact 64-bit visual fingerprint (aHash) to prevent repeating visually identical scenes!
            ah_img = cv2.resize(gray_f, (8, 8), interpolation=cv2.INTER_AREA)
            ahash = (ah_img > float(np.mean(ah_img))).flatten().astype(np.uint8)
            records.append(
                {
                    "t": t_sec,
                    "raw": float(max(0.1, raw)),
                    "aura": sig["aura"],
                    "combat": sig["combat"],
                    "has_face": has_face,
                    "eye_glow": sig["eye_glow"],
                    "tag": tag,
                    "ahash": ahash,
                }
            )

            if not use_seek:
                for _ in range(step_frames - 1):
                    if not cap.grab():
                        f_idx = end_f
                        break
            f_idx += step_frames

        if not records:
            return [{"start": win_s, "end": min(win_e, win_s + 2.5), "score": 1.0, "aura": 0.0, "combat": 0.0, "tag": "fallback", "has_face": False}]

        # Temporal neighborhood window consistency: peak moments should hold quality over ~1.2s-1.8s
        n_r = len(records)
        scored: list[dict[str, Any]] = []
        for i, rec in enumerate(records):
            nbrs = records[max(0, i - 1) : min(n_r, i + 2)]
            avg_nbr = float(np.mean([r["raw"] for r in nbrs]))
            face_streak = sum(1 for r in nbrs if r["has_face"])
            continuity_bonus = 14.0 if (rec["has_face"] and face_streak >= 2) else 0.0
            final_score = rec["raw"] * 0.65 + avg_nbr * 0.35 + continuity_bonus
            scored.append({**rec, "final": float(final_score)})

        # Pick top UNIQUE viral peaks with temporal gap + perceptual visual deduplication (zero duplicate cave/face repeats!)
        min_gap = max(3.5, min(9.0, span_sec / max(3, n_segments * 2.1)))
        ranked = sorted(scored, key=lambda r: r["final"], reverse=True)
        chosen: list[dict[str, Any]] = []

        for item in ranked:
            if item["final"] < 15.0:
                continue
            if not all(abs(item["t"] - c["t"]) >= min_gap for c in chosen):
                continue
            # Reject visually near-identical frame (Hamming distance <= 10 out of 64 bits)
            if any(int(np.sum(item["ahash"] != c["ahash"])) <= 10 for c in chosen):
                continue
            chosen.append(item)
            if len(chosen) >= n_segments:
                break

        # Relax visual dedup slightly ONLY if we still need more shots to fill all cuts uniquely
        if len(chosen) < n_segments:
            for item in ranked:
                if len(chosen) >= n_segments:
                    break
                if any(abs(item["t"] - c["t"]) < max(2.0, min_gap * 0.6) for c in chosen):
                    continue
                chosen.append(item)

        if not chosen:
            chosen = ranked[: max(1, min(n_segments, len(ranked)))]

        # Viral Edit Structure:
        # Cut #0 (0.0s Opener Hook) = Best AURA / Glowing-Eyes moment to stop viewers scrolling immediately!
        # Remaining cuts = Chronological climax progression across top combat + aura peaks!
        hook_candidate = max(
            chosen,
            key=lambda c: c["aura"] + c["eye_glow"] * 120.0 + (18.0 if c["has_face"] else 0.0),
        )
        rest = [c for c in chosen if c is not hook_candidate]
        rest.sort(key=lambda c: c["t"])
        ordered = [hook_candidate] + rest

        # Try PySceneDetect cinema shot boundaries first for clean videos (<= 6 min)
        scene_bounds: list[tuple[float, float]] = []
        if dur <= 360.0 and float(range_start or 0.0) <= 0.0 and float(range_end or 0.0) <= 0.0:
            try:
                from .ai_skills import detect_clean_scenes_pyscenedetect

                scene_bounds = detect_clean_scenes_pyscenedetect(video_path, threshold=27.0, min_scene_len_sec=0.45)
            except Exception:
                scene_bounds = []

        def _clamp_to_shot(peak_t: float) -> tuple[float, float]:
            """Keep cut strictly inside ONE atomic camera shot (PySceneDetect first, fast frame-diff fallback)."""
            for sb_s, sb_e in scene_bounds:
                if sb_s <= peak_t <= sb_e and (sb_e - sb_s) >= 0.55:
                    # Keep up to 2.5s window centered near the peak inside the exact detected scene
                    if (sb_e - sb_s) <= 2.6:
                        return max(win_s, sb_s), min(win_e, sb_e)
                    s0 = max(sb_s, peak_t - 0.55)
                    return max(win_s, s0), min(win_e, min(sb_e, s0 + 2.4))

            def _grab_small(ts: float) -> np.ndarray | None:
                cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, int(ts * fps)))
                ok_g, fg = cap.read()
                if not ok_g or fg is None:
                    return None
                return cv2.resize(fg, (96, 54), interpolation=cv2.INTER_AREA).astype(np.float32)

            ref = _grab_small(peak_t)
            if ref is None:
                s0 = max(win_s, min(win_e - 1.5, peak_t - 0.25))
                return s0, min(win_e, s0 + 2.4)

            # Walk backwards up to 0.55s to find shot start
            shot_s = peak_t
            prev_sm = ref
            for step_i in range(1, 7):
                cand_t = peak_t - step_i * 0.09
                if cand_t < win_s:
                    break
                cur_sm = _grab_small(cand_t)
                if cur_sm is None:
                    break
                if float(np.mean(np.abs(cur_sm - prev_sm))) > 30.0:
                    break
                shot_s = cand_t
                prev_sm = cur_sm

            # Walk forwards up to 2.4s to find shot end
            shot_e = peak_t
            prev_sm = ref
            for step_i in range(1, 27):
                cand_t = peak_t + step_i * 0.09
                if cand_t > win_e:
                    break
                cur_sm = _grab_small(cand_t)
                if cur_sm is None:
                    break
                if float(np.mean(np.abs(cur_sm - prev_sm))) > 30.0:
                    break
                shot_e = cand_t
                prev_sm = cur_sm

            # Safety minimum span so reader always has frames
            if shot_e - shot_s < 0.75:
                shot_e = min(win_e, shot_s + 1.2)
            return shot_s, shot_e

        results: list[dict[str, Any]] = []
        for c in ordered:
            s_t, e_t = _clamp_to_shot(c["t"])
            results.append(
                {
                    "start": round(s_t, 2),
                    "end": round(e_t, 2),
                    "score": round(c["final"], 1),
                    "aura": round(c["aura"], 1),
                    "combat": round(c["combat"], 1),
                    "tag": c["tag"],
                    "has_face": c["has_face"],
                }
            )
        return results
    finally:
        cap.release()
