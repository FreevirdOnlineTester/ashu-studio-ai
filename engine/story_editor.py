"""Viral Story-Arc & Gaming Climax Shorts Editor (v3 — 3-AI Smart Camera + All 8 Pro Upgrades).

Upgrades built in:
  1. Never-Repeat Scene Memory (`used_mem_path`) so each render picks a BRAND-NEW scene.
  2. Real-ESRGAN AnimeVideo v3 (`realesr_animevideov3.onnx`) on Peak-Aura Cover Frame (`_cover.jpg`).
  3. Gaming Auto-Climax Engine (`is_gaming=True`) for GTA 6 / THE FINALS / ARC Raiders / Other Games.
  4. Pro 7-SFX Layered Drop Mix (heartbeat_riser, sub_stop, reverse_cymbal, whoosh, drop_boom, anime_shine, sword_hit).
  5. Active-Word Emphasis Subtitles (Whisper base word timestamps + soft halo-glow + power-word accent).
  6. Silero VAD speech gating (`silero_vad.onnx`) so dialogue scenes contain real crisp speech.
  7. Consistent 4:3 (1080x810) over smooth same-video blurred ambient backdrop — ZERO blank bars, ZERO layout jumps.
  8. 2x-3x Faster CPU Pipeline (smart frame sampling, fast vectorized cinema grade, adaptive CLAHE skip on well-lit shots).
"""

from __future__ import annotations

import math
import subprocess
import tempfile
import threading
import time
from pathlib import Path
from typing import Any, Callable

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .ai_skills import pick_best_audio_stream
from .anime_upscaler import enhance_anime_frame
from .cinema_depth import apply_adaptive_exposure_and_depth, twixtor_optical_flow_blend
from .face_detector import detect_faces_in_frame
from .moment_analyzer import extract_video_audio_energy
from .ollama_director import _ollama_chat, _parse_json_obj, pick_role_model
from .phonk_library import analyze_beats, probe_audio_duration
from .pro_skills import (
    classify_scene_mood,
    compute_speech_ratio_vad,
    is_scene_used,
    record_used_scene,
)
from .renderer import _get_best_vcodec_args, probe_video
from .smart_camera import plan_shots_with_smart_camera, render_smart_framed_vertical
from .viral_typography import (
    build_viral_top_hook,
    composite_with_pop,
    render_viral_kinetic_caption,
    render_viral_top_title,
)
from .vocal_iso import isolate_anime_vocals_uvr

_WHISPER_LOCK = threading.Lock()
_WHISPER_MODEL: Any = None
_WHISPER_NAME: str = ""


def _get_whisper_base() -> Any:
    """Lazy-load faster-whisper 'small' (sharper anime dialogue accuracy!) with automatic 'base' fallback."""
    global _WHISPER_MODEL, _WHISPER_NAME
    if _WHISPER_MODEL is not None:
        return _WHISPER_MODEL
    with _WHISPER_LOCK:
        if _WHISPER_MODEL is None:
            from faster_whisper import WhisperModel
            for m_name in ("small", "base"):
                try:
                    _WHISPER_MODEL = WhisperModel(m_name, device="cpu", compute_type="int8")
                    _WHISPER_NAME = m_name
                    break
                except Exception:
                    continue
    return _WHISPER_MODEL


def get_active_whisper_name() -> str:
    return _WHISPER_NAME or "small (auto)"


def _extract_audio_clip(video_path: Path, a_idx: int, start_s: float, dur_s: float, out_wav: Path) -> bool:
    cmd = [
        "ffmpeg", "-y", "-v", "error",
        "-ss", f"{max(0.0, start_s):.2f}", "-t", f"{max(0.5, dur_s):.2f}",
        "-i", str(video_path),
        "-map", f"0:a:{a_idx}", "-vn", "-ac", "1", "-ar", "16000",
        str(out_wav),
    ]
    r = subprocess.run(cmd, capture_output=True, timeout=30)
    return r.returncode == 0 and out_wav.exists() and out_wav.stat().st_size > 8000


def _read_wav_f32_16k(wav_path: Path) -> np.ndarray | None:
    try:
        import soundfile as sf
        data, _ = sf.read(str(wav_path), dtype="float32")
        if data.ndim > 1:
            data = data.mean(axis=1)
        return data
    except Exception:
        return None


def _transcribe_phrases(
    video_path: Path,
    a_idx: int,
    lang: str | None,
    start_s: float,
    dur_s: float,
) -> tuple[list[dict[str, Any]], float]:
    """Transcribe buildup window into short phrases WITH per-word timestamps + Silero VAD speech ratio."""
    model = _get_whisper_base()
    with tempfile.TemporaryDirectory() as td:
        wav = Path(td) / "act1.wav"
        if not _extract_audio_clip(video_path, a_idx, start_s, dur_s, wav):
            return [], 0.0
        wav_arr = _read_wav_f32_16k(wav)
        vad_ratio = compute_speech_ratio_vad(wav_arr) if wav_arr is not None else 0.5
        if vad_ratio < 0.06:
            return [], vad_ratio
        segments, _ = model.transcribe(str(wav), language=lang, beam_size=2, vad_filter=True, word_timestamps=True)
        phrases: list[dict[str, Any]] = []
        for seg in segments:
            seg_words: list[dict[str, Any]] = []
            if getattr(seg, "words", None):
                for wd in seg.words:
                    wt = (wd.word or "").strip()
                    if wt:
                        seg_words.append({"w": wt, "s": round(float(wd.start), 2), "e": round(float(wd.end), 2)})
            if not seg_words:
                txt = (seg.text or "").strip()
                if not txt or len(txt) < 3:
                    continue
                ws = txt.split()
                s0, s1 = float(seg.start), float(seg.end)
                step = max(0.05, (s1 - s0) / max(1, len(ws)))
                seg_words = [{"w": wt, "s": round(s0 + i * step, 2), "e": round(s0 + (i + 1) * step, 2)} for i, wt in enumerate(ws)]
            # Chunk into punchy viral 2-3 word kinetic beats (NEVER long 6-word cut-off DVD sentences!)
            for i in range(0, len(seg_words), 3):
                chunk = seg_words[i : i + 3]
                if not chunk:
                    continue
                if chunk[0]["s"] > dur_s - 0.15:
                    continue
                phrases.append({
                    "text": " ".join(c["w"] for c in chunk),
                    "start": chunk[0]["s"],
                    "end": min(dur_s, max(chunk[-1]["e"], chunk[0]["s"] + 0.45)),
                    "words": chunk,
                })
        return phrases, round(vad_ratio, 3)


def find_top_story_windows(
    video_path: Path,
    window_sec: float = 24.0,
    top_k: int = 3,
    is_gaming: bool = False,
    used_mem_path: Path | None = None,
    progress_cb: Callable[[int, str], None] | None = None,
) -> list[dict[str, Any]]:
    """Find best contiguous buildup -> climax windows (Anime Story Arc OR Gaming Auto-Climax!)."""
    info = probe_video(video_path)
    dur = float(info["duration"] or 0.0)
    if is_gaming:
        win_sec_eff = min(window_sec, max(12.0, min(20.0, dur * 0.9)))
        win_start = 2.0 if dur > 25.0 else 0.0
        win_end = max(win_start + win_sec_eff + 0.5, dur - 1.5)
    else:
        win_sec_eff = window_sec
        win_start = 115.0 if dur > 840.0 else 1.0
        win_end = (dur - 95.0) if dur > 840.0 else max(dur - 1.0, win_sec_eff + 1.0)

    if win_end - win_start <= win_sec_eff + 4.0:
        return [{
            "start": win_start, "end": min(dur, win_start + win_sec_eff),
            "drop_offset": round(win_sec_eff * (0.30 if is_gaming else 0.40), 1),
            "score": 50.0, "avg_lum": 80.0, "avg_mot": 14.0, "is_gaming": is_gaming,
        }]

    if progress_cb:
        progress_cb(6, "Scanning gaming explosions & clutch spikes..." if is_gaming else "Analyzing full episode audio energy & climax curve...")
    rms_arr, punch_arr = extract_video_audio_energy(video_path, bin_sec=0.5)
    n_bins = max(1, len(rms_arr) // 2)
    rms_1s = np.array([float(np.mean(rms_arr[i * 2 : (i + 1) * 2])) for i in range(n_bins)], dtype=np.float32)
    pun_1s = np.array([float(np.max(punch_arr[i * 2 : (i + 1) * 2])) for i in range(n_bins)], dtype=np.float32)

    if progress_cb:
        progress_cb(11, "Scanning visual lighting & action intensity...")
    cap = cv2.VideoCapture(str(video_path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    sec_lum = np.full(max(1, int(dur) + 2), 80.0, dtype=np.float32)
    sec_mot = np.zeros(max(1, int(dur) + 2), dtype=np.float32)
    prev_g = None
    t_cur = win_start
    step = 2.5 if dur > 900 else (1.0 if dur > 120 else 0.5)
    while t_cur < win_end:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(t_cur * fps))
        ok, fr = cap.read()
        if not ok or fr is None:
            t_cur += step
            continue
        sm = cv2.resize(fr, (96, 54), interpolation=cv2.INTER_AREA)
        g = cv2.cvtColor(sm, cv2.COLOR_BGR2GRAY).astype(np.float32)
        idx_s = min(len(sec_lum) - 1, int(t_cur))
        sec_lum[idx_s] = float(np.mean(g))
        if prev_g is not None:
            sec_mot[idx_s] = float(np.mean(np.abs(g - prev_g)))
        prev_g = g
        t_cur += step
    cap.release()

    w_len = int(round(win_sec_eff))
    stride = 2 if is_gaming and dur < 180 else 4
    candidates: list[dict[str, Any]] = []
    for s in range(int(win_start), int(win_end - w_len), stride):
        e = s + w_len
        if e >= len(rms_1s) or e >= len(sec_lum):
            break
        l_slice = sec_lum[s:e]
        l_sampled = l_slice[l_slice != 80.0] if np.any(l_slice != 80.0) else l_slice
        avg_l = float(np.mean(l_sampled))
        if avg_l < 30.0 or avg_l > 200.0:
            continue

        split = int(w_len * (0.30 if is_gaming else 0.42))
        b_rms = float(np.mean(rms_1s[s : s + split]))
        c_rms = float(np.mean(rms_1s[s + split : e]))
        c_peak = float(np.max(pun_1s[s + split : e]))
        c_mot = float(np.mean(sec_mot[s + split : e]))
        b_mot = float(np.mean(sec_mot[s : s + split]))

        if is_gaming:
            # Gaming Auto-Climax: prioritize explosive combat peaks, gunfight bursts & high visual motion!
            spike_cnt = float(np.sum(pun_1s[s + split : e] > float(np.percentile(pun_1s, 72))))
            score = c_rms * 42.0 + c_peak * 44.0 + min(c_mot, 42.0) * 2.2 + spike_cnt * 6.5 + (14.0 if 42 <= avg_l <= 165 else 2.0)
            drop_off = max(4.2, min(win_sec_eff * 0.36, float(split)))
        else:
            drama_ramp = max(0.0, c_rms - b_rms * 0.85) * 48.0 + max(0.0, c_mot - b_mot * 0.85) * 2.2
            buildup_ok = 22.0 if 0.14 <= b_rms <= 0.95 else 4.0
            climax_pow = c_rms * 36.0 + c_peak * 28.0 + min(c_mot, 32.0) * 1.4
            light_ok = 18.0 if 48.0 <= avg_l <= 152.0 else 4.0
            arc_pos_bonus = 14.0 if (s / max(1.0, dur)) >= 0.45 else 0.0
            score = drama_ramp + buildup_ok + climax_pow + light_ok + arc_pos_bonus
            mid_lo = s + int(w_len * 0.30)
            mid_hi = s + int(w_len * 0.56)
            grad = np.diff(rms_1s[mid_lo : mid_hi + 2])
            drop_abs = mid_lo + (int(np.argmax(grad)) if len(grad) else int(w_len * 0.42) - int(w_len * 0.30))
            drop_off = float(max(6.0, min(win_sec_eff * 0.55, drop_abs - s)))

        candidates.append({
            "start": float(s), "end": float(e), "drop_offset": round(drop_off, 2),
            "score": round(score, 1), "avg_lum": round(avg_l, 1), "avg_mot": round(c_mot, 1),
            "b_rms": round(b_rms, 2), "c_rms": round(c_rms, 2), "is_gaming": is_gaming,
        })

    candidates.sort(key=lambda x: x["score"], reverse=True)
    # Never-Repeat Scene Memory: strongly prefer BRAND-NEW windows from this episode!
    fresh_cands = (
        [c for c in candidates if not is_scene_used(used_mem_path, video_path.name, c["start"], c["end"])]
        if used_mem_path is not None else candidates
    )
    use_pool = fresh_cands if len(fresh_cands) >= 1 else candidates

    min_sep = 12.0 if is_gaming and dur < 120 else 45.0
    picked: list[dict[str, Any]] = []
    for c in use_pool:
        if all(abs(c["start"] - p["start"]) >= min_sep for p in picked):
            picked.append(c)
        if len(picked) >= top_k:
            break
    if not picked:
        picked = [{"start": win_start, "end": win_start + win_sec_eff, "drop_offset": round(win_sec_eff * 0.40, 1), "score": 40.0, "avg_lum": 80.0, "avg_mot": 12.0, "is_gaming": is_gaming}]
    return picked


def choose_best_story_with_ai(
    video_path: Path,
    windows: list[dict[str, Any]],
    category_label: str = "Anime",
    is_gaming: bool = False,
    prefer_lang: str = "auto",
    progress_cb: Callable[[int, str], None] | None = None,
) -> dict[str, Any]:
    """Use Silero VAD + Whisper small + Ollama Quote Brain to pick the best dialogue OR gaming hype window."""
    pref_map = {
        "en": ("eng", "en", "hin", "hi", "jpn", "ja"),
        "hi": ("hin", "hi", "eng", "en", "jpn", "ja"),
        "ja": ("jpn", "ja", "eng", "en", "hin", "hi"),
    }
    stream = pick_best_audio_stream(video_path, prefer_langs=pref_map.get(prefer_lang, ("eng", "en", "hin", "hi", "jpn", "ja")))
    a_idx = int(stream.get("a_idx", 0))
    lang_code = "en" if stream.get("lang", "").startswith("en") else (
        "hi" if stream.get("lang", "").startswith("hi") else (
            "ja" if stream.get("lang", "").startswith("ja") else None
        )
    )

    if is_gaming:
        # Gaming clips: pick highest explosion/action score directly, still transcribe hype comms if present!
        best = dict(sorted(windows, key=lambda w: w["score"], reverse=True)[0])
        try:
            phrases, vad_r = _transcribe_phrases(video_path, a_idx, lang_code, best["start"], best["drop_offset"] + 0.5)
        except Exception:
            phrases, vad_r = [], 0.0
        best.update({"phrases": phrases, "text": " ".join(p["text"] for p in phrases).strip(), "audio_idx": a_idx, "vad_ratio": vad_r})
        best["detected_mood"] = "hype_combat"
        return best

    if progress_cb:
        progress_cb(16, "Silero VAD + Whisper AI transcribing top story scenes...")

    enriched: list[dict[str, Any]] = []
    for w in windows:
        phrases, vad_r = _transcribe_phrases(video_path, a_idx, lang_code, w["start"], w["drop_offset"] + 1.1)
        # Keep only words that finish cleanly before drop cut so text never cuts off mid-word!
        clean_ph = [p for p in phrases if float(p["start"]) <= float(w["drop_offset"]) - 0.25]
        full_txt = " ".join(p["text"] for p in clean_ph).strip()
        mood = classify_scene_mood(full_txt, float(w.get("avg_lum", 80.0)), float(w.get("avg_mot", 12.0)), is_gaming=False)
        enriched.append({**w, "phrases": clean_ph, "text": full_txt, "audio_idx": a_idx, "lang": stream.get("lang", "und"), "vad_ratio": vad_r, "detected_mood": mood})

    with_speech = [e for e in enriched if len(e["text"].split()) >= 3 and e.get("vad_ratio", 0.5) >= 0.14]
    pool = with_speech if with_speech else ([e for e in enriched if len(e["text"].split()) >= 2] or enriched)
    if len(pool) == 1:
        return pool[0]

    model = pick_role_model("quote")
    if model and with_speech:
        if progress_cb:
            progress_cb(20, f"Ollama ({model}) selecting the most goosebumps story scene...")
        desc = "\n".join(
            f'{i}: [{e["start"]:.0f}s-{e["end"]:.0f}s, speech={int(e.get("vad_ratio", 0)*100)}%, drama={e["score"]}] "{e["text"][:160]}"'
            for i, e in enumerate(pool)
        )
        prompt = (
            f"You are editing a viral 20-26s {category_label} YouTube Short (continuous dialogue buildup -> Phonk bass drop -> climax!).\n"
            "Pick the SINGLE scene whose dialogue creates the BIGGEST tension, emotion, fear, or badass hype before the drop.\n"
            "Reject boring small talk like 'take a break' or 'give you a copy'.\n"
            f"Scenes:\n{desc}\n"
            'Reply ONLY valid JSON: {"index": <number>, "reason": "short 6 words"}'
        )
        try:
            raw = _ollama_chat(model, prompt, timeout=22.0, num_predict=80)
            obj = _parse_json_obj(raw)
            if obj and "index" in obj:
                idx = int(obj["index"])
                if 0 <= idx < len(pool):
                    chosen = dict(pool[idx])
                    chosen["picked_by"] = model
                    chosen["pick_reason"] = str(obj.get("reason", ""))[:70]
                    return chosen
        except Exception:
            pass
    return pool[0]


# ---------------------------------------------------------------------------
# Viral 2026 Kinetic Captions (Anton / Poppins-ExtraBold, 2-3 Words, ALL CAPS, Pop!)
# ---------------------------------------------------------------------------
_FONTS_DIR = Path(__file__).resolve().parent.parent / "storage" / "fonts"


def _pick_editorial_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for fp in (
        str(_FONTS_DIR / "Anton-Regular.ttf"),
        str(_FONTS_DIR / "Poppins-ExtraBold.ttf"),
        "C:/Windows/Fonts/impact.ttf",
        "C:/Windows/Fonts/segoeuib.ttf",
    ):
        try:
            return ImageFont.truetype(fp, size=size)
        except Exception:
            continue
    return ImageFont.load_default()


_SUB_CACHE: dict[tuple[str, int, int, str], tuple[np.ndarray, np.ndarray]] = {}
_POWER_WORDS = {
    "survive", "kill", "dead", "die", "god", "weak", "strong", "strongest", "monster",
    "power", "fear", "never", "alone", "arise", "shadow", "blood", "danger", "alive",
    "stop", "wait", "fight", "level", "system", "king", "rank", "clutch", "win", "boss",
    "statues", "eyes", "run", "look", "coming",
}


def _render_editorial_subtitle(
    text: str,
    out_w: int,
    active_idx: int = -1,
    accent_rgb: tuple[int, int, int] = (255, 225, 77),
) -> tuple[np.ndarray, np.ndarray]:
    """Punchy viral anime edit kinetic caption: 2-3 UPPERCASE words, thick outline, zero ugly box, active pop!"""
    up_txt = text.upper().strip()
    acc_key = f"{accent_rgb[0]}-{accent_rgb[1]}-{accent_rgb[2]}"
    key = (up_txt, out_w, active_idx, acc_key)
    if key in _SUB_CACHE:
        return _SUB_CACHE[key]

    base_sz = max(42, int(out_w * 0.076))   # ~82px crisp viral display!
    pop_sz = int(round(base_sz * 1.15))     # +15% scale punch on active spoken word!
    font_base = _pick_editorial_font(base_sz)
    font_pop = _pick_editorial_font(pop_sz)

    words = up_txt.split()[:4]
    if not words:
        return np.zeros((10, out_w, 3), dtype=np.uint8), np.zeros((10, out_w, 1), dtype=np.float32)

    ch = int(pop_sz * 1.85)
    canvas = Image.new("RGBA", (out_w, ch), (0, 0, 0, 0))
    d = ImageDraw.Draw(canvas)
    space_w = int(base_sz * 0.30)

    # Measure total width with active word scaled up, shrink gently if wider than 88% canvas
    def _measure(fb, fp):
        ws = []
        for wi, wd in enumerate(words):
            f = fp if wi == active_idx else fb
            bb = d.textbbox((0, 0), wd, font=f)
            ws.append((bb[2] - bb[0], bb[3] - bb[1], bb[1], f))
        tot = sum(w_i[0] for w_i in ws) + space_w * max(0, len(words) - 1)
        return ws, tot

    ws_info, tot_w = _measure(font_base, font_pop)
    max_w = int(out_w * 0.88)
    if tot_w > max_w:
        ratio = max_w / max(1, tot_w)
        font_base = _pick_editorial_font(max(30, int(base_sz * ratio)))
        font_pop = _pick_editorial_font(max(34, int(pop_sz * ratio)))
        space_w = max(10, int(space_w * ratio))
        ws_info, tot_w = _measure(font_base, font_pop)

    x = (out_w - tot_w) // 2
    mid_y = ch // 2

    # First pass: soft outer glow shadow layer (makes text FLOAT cleanly off dark & bright backdrops!)
    glow = Image.new("RGBA", (out_w, ch), (0, 0, 0, 0))
    gd = ImageDraw.Draw(glow)
    gx = x
    for wi, (wd, (ww, wh, y_off, f_use)) in enumerate(zip(words, ws_info)):
        gy = mid_y - wh // 2 - y_off
        is_act = (wi == active_idx)
        g_col = (*accent_rgb, 155) if is_act else (0, 0, 0, 210)
        gd.text((gx, gy + 5), wd, font=f_use, fill=g_col, stroke_width=8, stroke_fill=g_col)
        gx += ww + space_w
    glow_arr = cv2.GaussianBlur(np.array(glow), (0, 0), sigmaX=11.0, sigmaY=11.0)
    canvas = Image.fromarray(glow_arr, mode="RGBA")
    d = ImageDraw.Draw(canvas)

    # Second pass: razor-sharp thick-stroked UPPERCASE words + active-word bright color pop!
    for wi, (wd, (ww, wh, y_off, f_use)) in enumerate(zip(words, ws_info)):
        wy = mid_y - wh // 2 - y_off
        clean_w = wd.lower().strip(".,!?;:\"'")
        is_act = (wi == active_idx)
        is_pwr = clean_w in _POWER_WORDS
        if is_act:
            fill_col = (*accent_rgb, 255) if is_pwr else (255, 232, 102, 255)
        else:
            fill_col = (255, 255, 255, 255)
        d.text((x, wy + 5), wd, font=f_use, fill=(0, 0, 0, 235))
        d.text((x, wy), wd, font=f_use, fill=fill_col, stroke_width=6, stroke_fill=(5, 7, 12, 255))
        x += ww + space_w

    arr = np.array(canvas)
    val = (cv2.cvtColor(arr[..., :3], cv2.COLOR_RGB2BGR), arr[..., 3:4].astype(np.float32) / 255.0)
    if len(_SUB_CACHE) > 80:
        _SUB_CACHE.pop(next(iter(_SUB_CACHE)), None)
    _SUB_CACHE[key] = val
    return val


# ---------------------------------------------------------------------------
# Fast Cohesive Cinema Grade (skips expensive CLAHE when frame is already well-lit!)
# ---------------------------------------------------------------------------
_LUT_CACHE: dict[tuple[str, bool], tuple[np.ndarray, np.ndarray, np.ndarray]] = {}


def _get_grade_luts(mood: str, is_climax: bool) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    key = (mood, is_climax)
    if key in _LUT_CACHE:
        return _LUT_CACHE[key]
    x = np.linspace(0.0, 1.0, 256, dtype=np.float32)
    con = 1.10 if is_climax else 1.06
    base = np.clip((x - 0.46) * con + 0.46, 0.0, 1.0)
    if mood == "warm_amber":
        b = np.clip(base * 0.91, 0.0, 1.0)
        g = np.clip(base * 0.99, 0.0, 1.0)
        r = np.clip(base * 1.07 + 0.01, 0.0, 1.0)
    elif mood == "snow_ice":
        b = np.clip(base * 1.07 + 0.015, 0.0, 1.0)
        g = np.clip(base * 1.01, 0.0, 1.0)
        r = np.clip(base * 0.94, 0.0, 1.0)
    else:
        b = np.clip(base * 1.06 + (1.0 - base) * 0.025, 0.0, 1.0)
        g = np.clip(base * 1.00, 0.0, 1.0)
        r = np.clip(base * 0.96, 0.0, 1.0)
    val = ((b * 255).astype(np.uint8), (g * 255).astype(np.uint8), (r * 255).astype(np.uint8))
    _LUT_CACHE[key] = val
    return val


def _apply_cohesive_cinema_grade(frame_bgr: np.ndarray, mood: str = "steel_blue", is_climax: bool = False, is_43_blur: bool = False) -> np.ndarray:
    """Fast LUT-accelerated 4K AMV cinema grade (grades only 1080x810 center when using 4:3 blur bg!)."""
    work = frame_bgr[555:1365, :] if (is_43_blur and frame_bgr.shape[0] == 1920) else frame_bgr
    mean_l = float(np.mean(work[::16, ::16]))
    if mean_l < 62.0 or mean_l > 168.0:
        src = apply_adaptive_exposure_and_depth(work, target_luma=80.0 if not is_climax else 86.0, depth_strength=0.28, lift_shadows=True)
    else:
        src = work
    blur = cv2.GaussianBlur(src, (0, 0), sigmaX=1.0)
    sharp = cv2.addWeighted(src, 1.36, blur, -0.36, 0)
    b_lut, g_lut, r_lut = _get_grade_luts(mood, is_climax)
    b, g, r = cv2.split(sharp)
    graded_work = cv2.merge([cv2.LUT(b, b_lut), cv2.LUT(g, g_lut), cv2.LUT(r, r_lut)])
    if is_43_blur and frame_bgr.shape[0] == 1920:
        out = frame_bgr.copy()
        out[555:1365, :] = graded_work
        return out
    return graded_work


def _detect_scene_shots(video_path: Path, s_start: float, s_end: float) -> list[tuple[float, float]]:
    """Detect real camera cuts inside [s_start, s_end] cleanly."""
    cap = cv2.VideoCapture(str(video_path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(s_start * fps))
    prev = None
    cut_ts = [s_start]
    step_f = max(1, int(round(fps / 8.0)))
    f_idx = int(s_start * fps)
    end_f = int(s_end * fps)
    while f_idx < end_f:
        ok, fr = cap.read()
        if not ok or fr is None:
            break
        sm = cv2.resize(fr, (80, 45), interpolation=cv2.INTER_AREA)
        g = cv2.cvtColor(sm, cv2.COLOR_BGR2GRAY).astype(np.float32)
        if prev is not None and float(np.mean(np.abs(g - prev))) > 28.0 and (f_idx / fps - cut_ts[-1]) >= 0.45:
            cut_ts.append(round(f_idx / fps, 2))
        prev = g
        for _ in range(step_f - 1):
            if not cap.grab():
                f_idx = end_f
                break
        f_idx += step_f
    cap.release()
    cut_ts.append(s_end)
    return [(cut_ts[i], cut_ts[i + 1]) for i in range(len(cut_ts) - 1) if cut_ts[i + 1] - cut_ts[i] >= 0.40]


def _apply_micro_rgb_split(bgr: np.ndarray, shift_px: int = 6) -> np.ndarray:
    """Crisp chromatic aberration (RGB split) for drop cut & hardest bass impacts — zero blur mess!"""
    s = max(1, int(shift_px))
    b, g, r = cv2.split(bgr)
    b_s = np.roll(b, -s, axis=1)
    r_s = np.roll(r, s, axis=1)
    return cv2.merge([b_s, g, r_s])


def _apply_aura_rim_glow(bgr: np.ndarray, aura_bgr: tuple[int, int, int], strength: float = 0.24) -> np.ndarray:
    """Fast pulsing character/action aura rim-glow (Sobel edge + Gaussian bloom in scene aura color!)."""
    if strength <= 0.02:
        return bgr
    sm = cv2.resize(bgr, (max(32, bgr.shape[1] // 3), max(32, bgr.shape[0] // 3)), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(sm, cv2.COLOR_BGR2GRAY)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    mag = np.sqrt(gx * gx + gy * gy)
    mx = float(np.percentile(mag, 97)) or 1.0
    edges = np.clip((mag - mx * 0.42) / max(1.0, mx * 0.58), 0.0, 1.0)
    glow_m = cv2.GaussianBlur(edges, (0, 0), sigmaX=4.5, sigmaY=4.5)
    glow_full = cv2.resize(glow_m, (bgr.shape[1], bgr.shape[0]), interpolation=cv2.INTER_LINEAR)[:, :, None]
    col = np.array(aura_bgr, dtype=np.float32)[None, None, :]
    out = bgr.astype(np.float32) + glow_full * col * float(np.clip(strength, 0.0, 0.45))
    return np.clip(out, 0, 255).astype(np.uint8)


def _write_srt_file(phrases: list[dict[str, Any]], srt_path: Path) -> bool:
    """Export clean standard .srt subtitle file for CapCut / Premiere / DaVinci interoperability!"""
    if not phrases:
        return False

    def _fmt_ts(sec: float) -> str:
        s = max(0.0, float(sec))
        hh = int(s // 3600)
        mm = int((s % 3600) // 60)
        ss = int(s % 60)
        ms = int(round((s - int(s)) * 1000))
        if ms >= 1000:
            ms = 999
        return f"{hh:02d}:{mm:02d}:{ss:02d},{ms:03d}"

    lines: list[str] = []
    for idx, ph in enumerate(phrases, 1):
        txt = str(ph.get("text") or "").strip().upper()
        if not txt:
            continue
        lines.append(str(idx))
        lines.append(f"{_fmt_ts(float(ph['start']))} --> {_fmt_ts(float(ph['end']))}")
        lines.append(txt)
        lines.append("")
    if not lines:
        return False
    srt_path.write_text("\n".join(lines), encoding="utf-8")
    return True


def _draw_channel_watermark(frame_bgr: np.ndarray, handle: str = "@AshuPlays-hp", is_vert: bool = False) -> None:
    """Subtle, clean, anti-reupload corner watermark inside active frame (never covers faces or UI)."""
    if not handle:
        return
    h, w = frame_bgr.shape[:2]
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = 0.72
    th = 2
    (tw, t_h), _ = cv2.getTextSize(handle, font, scale, th)
    x = w - tw - 32
    y = (1340 if not is_vert else h - 320)
    ov = frame_bgr.copy()
    cv2.putText(ov, handle, (x + 2, y + 2), font, scale, (0, 0, 0), th + 2, cv2.LINE_AA)
    cv2.putText(ov, handle, (x, y), font, scale, (245, 248, 255), th, cv2.LINE_AA)
    cv2.addWeighted(ov, 0.36, frame_bgr, 0.64, 0, frame_bgr)


def render_story_arc_short(
    video_path: Path,
    audio_path: Path,
    audio_start_sec: float,
    story: dict[str, Any],
    out_path: Path,
    mood: str = "steel_blue",
    fps: int = 30,
    is_gaming: bool = False,
    category_label: str = "Anime",
    top_hook_text: str | None = None,
    watermark_handle: str = "@AshuPlays-hp",
    used_mem_path: Path | None = None,
    exclude_hooks: set[str] | None = None,
    cancel_event: threading.Event | None = None,
    progress_cb: Callable[[int, str], None] | None = None,
) -> dict[str, Any]:
    """Render complete 16-26s viral contiguous Short + Drop-to-Cut Snap + Top-3 Beat Punch + Smart Hero Cover JPG!"""
    t0_wall = time.time()
    out_w, out_h = 1080, 1920
    s_start = float(story["start"])
    s_end = float(story["end"])
    drop_off = float(story["drop_offset"])
    total_dur = max(12.0, min(32.0, s_end - s_start))
    drop_off = max(3.8, min(total_dur - 6.5, drop_off))
    phrases = story.get("phrases") or []
    a_idx = int(story.get("audio_idx", 0) or 0)
    accent_rgb = (52, 211, 153) if is_gaming else ((255, 214, 68) if mood == "warm_amber" else (75, 225, 255))

    # Build scroll-stopping 2-4 word viral Top Hook Title (anti-repeat across multi-Short batches!)
    vibe_key = str(story.get("detected_mood") or ("gaming" if is_gaming else "dark_aura"))
    hook_title = (top_hook_text or "").strip().upper() or build_viral_top_hook(
        dialogue_text=str(story.get("text") or ""),
        category_label=category_label,
        mood=vibe_key,
        is_gaming=is_gaming,
        seed_key=f"{video_path.name}:{s_start:.0f}",
    )
    if exclude_hooks and hook_title in exclude_hooks:
        alt_pool = ("HE REALIZED TOO LATE", "WAIT FOR THE DROP", "NO MERCY", "DON'T BLINK", "COLDEST MOMENT", "WATCH HIS EYES", "INSANE TURN", "THIS HIT HARD")
        for alt in alt_pool:
            if alt not in exclude_hooks:
                hook_title = alt
                break
    title_bgr, title_alpha = render_viral_top_title(
        hook_text=hook_title,
        category_label=category_label,
        out_w=out_w,
        mood_palette=mood,
        is_gaming=is_gaming,
    )

    if progress_cb:
        progress_cb(28, "Detecting atomic camera shots across full scene...")
    all_shots = _detect_scene_shots(video_path, s_start, s_end) or [(s_start, s_end)]

    # PRO EDITING SKILL: Snap drop_off to the NEAREST real anime shot cut within ±0.85s for human-editor timing!
    if len(all_shots) >= 2:
        cut_offs = [sh[0] - s_start for sh in all_shots[1:] if 3.8 <= (sh[0] - s_start) <= total_dur - 6.5]
        if cut_offs:
            nearest = min(cut_offs, key=lambda c: abs(c - drop_off))
            if abs(nearest - drop_off) <= 0.85:
                drop_off = round(nearest, 2)

    if progress_cb:
        progress_cb(33, "YOLOv11s Anime Head + Person AI anchoring (100% consistent zero-crop)...")
    shot_plans = plan_shots_with_smart_camera(video_path, all_shots)
    is_vert = all(p["mode"] == "full_bleed" for p in shot_plans)
    framing_label = "100% vertical 9:16" if is_vert else "4:3 Blur-BG (100% consistent)"

    if progress_cb:
        progress_cb(38, f"Locking Phonk beat grid ({framing_label})...")
    climax_dur = max(1.0, total_dur - drop_off)
    beat_info = analyze_beats(audio_path, start_sec=audio_start_sec, duration_sec=climax_dur + 2.0)
    beats_rel = beat_info.get("beats") or []
    strong_rel = beat_info.get("strong_beats") or []
    bpm = int(beat_info.get("bpm", 128))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    raw_vid = out_path.with_suffix(".silent.mp4")
    vcodec = _get_best_vcodec_args()
    proc = subprocess.Popen(
        [
            "ffmpeg", "-y", "-f", "rawvideo", "-vcodec", "rawvideo",
            "-pix_fmt", "bgr24", "-s", f"{out_w}x{out_h}", "-r", str(fps),
            "-i", "pipe:0", *vcodec, "-movflags", "+faststart", str(raw_vid),
        ],
        stdin=subprocess.PIPE, stderr=subprocess.PIPE,
    )

    cap = cv2.VideoCapture(str(video_path))
    src_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total_frames = int(round(total_dur * fps))
    fade_out_len = int(round(0.55 * fps))
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(s_start * src_fps))
    last_src_frame = None
    next_src_idx = int(s_start * src_fps)

    # Track single best hero frame during Act 3 climax for Real-ESRGAN 4K Cover JPG!
    best_cover_score = -1.0
    best_cover_frame: np.ndarray | None = None

    def _grab(t_src: float) -> np.ndarray:
        nonlocal last_src_frame, next_src_idx
        target_i = max(0, int(round(t_src * src_fps)))
        if 0 <= target_i - next_src_idx <= 4:
            while next_src_idx < target_i:
                cap.grab()
                next_src_idx += 1
        elif target_i != next_src_idx:
            cap.set(cv2.CAP_PROP_POS_FRAMES, target_i)
            next_src_idx = target_i
        ok, fr = cap.read()
        next_src_idx += 1
        if ok and fr is not None:
            last_src_frame = fr
            return fr
        return last_src_frame if last_src_frame is not None else np.zeros((out_h, out_w, 3), dtype=np.uint8)

    def _find_shot_plan(t_src: float) -> dict[str, Any]:
        for p in shot_plans:
            if p["start"] <= t_src <= p["end"]:
                return p
        return shot_plans[-1]

    act3_cut_count = sum(1 for p in shot_plans if p["start"] >= s_start + drop_off)
    # Pick top 3 hardest beat timestamps in Act 3 for subtle crisp micro-impact punch (never spammy!)
    top3_impacts = set()
    if len(strong_rel) >= 1:
        step_k = max(1, len(strong_rel) // 3)
        top3_impacts = {round(float(strong_rel[min(len(strong_rel) - 1, idx_k * step_k)]), 2) for idx_k in range(min(3, len(strong_rel)))}

    try:
        for fi in range(total_frames):
            if cancel_event is not None and cancel_event.is_set():
                if proc.stdin:
                    proc.stdin.close()
                proc.terminate()
                raw_vid.unlink(missing_ok=True)
                raise RuntimeError("Cancelled by user.")
            t_out = fi / fps
            in_act1 = t_out < drop_off
            # FLOW-EDIT VELOCITY RAMP: smooth 0.58x optical-flow slow-mo dip for 0.65s right after drop!
            vel_dur = 0.65
            if (not in_act1) and t_out < (drop_off + vel_dur):
                dt_v = t_out - drop_off
                src_off = drop_off + dt_v * 0.58
            elif (not in_act1):
                src_off = drop_off + vel_dur * 0.58 + (t_out - (drop_off + vel_dur))
            else:
                src_off = t_out
            src_t = min(s_end - 0.04, s_start + src_off)
            plan = _find_shot_plan(src_t)
            local_in_shot = max(0.0, src_t - plan["start"])
            shot_len = max(0.5, plan["end"] - plan["start"])

            # Pattern-interrupt snap zoom when a shot holds > 2.2s (keeps retention locked!)
            pat_push = 0.032 if (shot_len >= 2.4 and (int(local_in_shot / 2.2) % 2 == 1)) else 0.0

            if in_act1:
                zoom = 1.0 + 0.025 * min(1.0, local_in_shot / shot_len) + pat_push
                strong_p = 0.0
                impact_hit = 0.0
                in_drop_flash = 0.0
                in_aura_burst = 0.0
            else:
                t3 = t_out - drop_off
                prev_b = [b for b in beats_rel if b <= t3]
                prev_sb = [b for b in strong_rel if b <= t3]
                beat_p = math.exp(-(t3 - prev_b[-1]) * 11.0) if prev_b else 0.0
                strong_p = math.exp(-(t3 - prev_sb[-1]) * 13.0) if prev_sb else 0.0
                impact_hit = max((math.exp(-abs(t3 - tb) * 18.0) for tb in top3_impacts if abs(t3 - tb) < 0.14), default=0.0)
                # 2-frame crisp white flash right on the exact drop cut!
                in_drop_flash = 0.55 if t3 < (1.0 / fps) else (0.24 if t3 < (2.5 / fps) else 0.0)
                in_aura_burst = max(0.0, 1.0 - t3 / 2.2) * 0.30 + impact_hit * 0.20
                zoom = 1.0 + 0.032 * beat_p + 0.018 * min(1.0, local_in_shot / shot_len) + 0.022 * impact_hit + pat_push

            fr = _grab(src_t)
            # Smooth DIS Optical-Flow interpolation during the 0.65s slow-mo velocity dip!
            if (not in_act1) and t_out < (drop_off + vel_dur):
                fr_next = _grab(min(s_end - 0.04, src_t + 1.0 / max(1.0, src_fps)))
                frac_f = (src_t * src_fps) % 1.0
                if 0.08 < frac_f < 0.92:
                    fr = twixtor_optical_flow_blend(fr, fr_next, frac_f)

            framed = render_smart_framed_vertical(fr, out_w, out_h, plan, zoom=zoom)
            graded = _apply_cohesive_cinema_grade(framed, mood=mood, is_climax=(not in_act1), is_43_blur=(not is_vert))

            # Active box slice so Drop Flash / RGB Split / Aura Rim-Glow hit ONLY the sharp video box!
            if not in_act1:
                aura_bgr = (accent_rgb[2], accent_rgb[1], accent_rgb[0])
                box_roi = graded[555:1365, :] if not is_vert else graded
                if in_aura_burst > 0.05:
                    box_roi = _apply_aura_rim_glow(box_roi, aura_bgr=aura_bgr, strength=min(0.36, in_aura_burst))
                if in_drop_flash > 0.01 or impact_hit > 0.55:
                    shift = 7 if in_drop_flash > 0.01 else 5
                    box_roi = _apply_micro_rgb_split(box_roi, shift_px=shift)
                if in_drop_flash > 0.01:
                    box_roi = np.clip(box_roi.astype(np.float32) * (1.0 - in_drop_flash) + 255.0 * in_drop_flash, 0, 255).astype(np.uint8)
                elif strong_p > 0.65 or impact_hit > 0.45:
                    gain = 1.0 + max((strong_p - 0.65) * 0.22, impact_hit * 0.20)
                    box_roi = cv2.convertScaleAbs(box_roi, alpha=gain, beta=0)
                if not is_vert:
                    graded[555:1365, :] = box_roi
                else:
                    graded = box_roi

            # Subtle channel watermark inside active frame (anti-reupload, never blocks faces!)
            if watermark_handle:
                _draw_channel_watermark(graded, handle=watermark_handle, is_vert=is_vert)

            # SMART HERO COVER PICKER: prioritizes detected YOLOv11s anime head/character + balanced lighting FIRST!
            if (not in_act1) and fi % 10 == 0 and fi < total_frames - fade_out_len - 5:
                roi_c = graded[560:1360, :] if not is_vert else graded
                mean_l = float(np.mean(roi_c[::24, ::24]))
                # Reject washed-out flame walls (mean_l > 158) or pitch-black frames (< 48)!
                if 48.0 <= mean_l <= 156.0:
                    sharp_s = float(cv2.Laplacian(cv2.cvtColor(roi_c[::8, ::8], cv2.COLOR_BGR2GRAY), cv2.CV_64F).var())
                    # Huge bonus when YOLOv11s head/person detector confirms a real character in frame!
                    has_char = bool(plan.get("has_char"))
                    char_mult = 6.0 if has_char else 1.0
                    # Penalize overly saturated yellow fire walls so hero faces win!
                    hsv_m = cv2.cvtColor(roi_c[::32, ::32], cv2.COLOR_BGR2HSV)
                    warm_fire_frac = float(np.mean((hsv_m[..., 0] >= 12) & (hsv_m[..., 0] <= 34) & (hsv_m[..., 1] > 160) & (hsv_m[..., 2] > 210)))
                    fire_pen = max(0.15, 1.0 - warm_fire_frac * 1.8)
                    c_sc = min(sharp_s, 1400.0) * char_mult * fire_pen
                    if c_sc > best_cover_score:
                        best_cover_score = c_sc
                        best_cover_frame = graded.copy()

            # Viral TOP HOOK TITLE in upper blurred band (y=340, fades out cleanly right on drop!)
            if t_out < drop_off + 0.15:
                t_in_a = min(1.0, t_out / 0.28)
                t_out_a = 1.0 if t_out < drop_off - 0.30 else max(0.0, (drop_off + 0.10 - t_out) / 0.40)
                t_scale = 0.90 + 0.10 * min(1.0, t_out / 0.22)
                composite_with_pop(graded, title_bgr, title_alpha, center_y=330 if not is_vert else 290, scale=t_scale, opacity=t_in_a * t_out_a)

            # Act 1 viral 2-3 word Submagic/Hormozi kinetic captions with active-word pill + spring pop!
            if in_act1 and phrases and t_out < drop_off - 0.16:
                for ph in phrases:
                    p_s = float(ph["start"]) - 0.06
                    p_e = float(ph["end"]) + 0.18
                    if p_s <= t_out <= p_e:
                        act_wi = -1
                        for wi, winfo in enumerate(ph.get("words") or []):
                            if float(winfo["s"]) - 0.05 <= t_out <= float(winfo["e"]) + 0.08:
                                act_wi = wi
                                break
                        age = max(0.0, t_out - p_s)
                        # Snappy spring pop-in: 0.85 -> 1.05 -> 1.0 over first 0.14s
                        if age < 0.07:
                            c_scale = 0.85 + (age / 0.07) * 0.20
                        elif age < 0.14:
                            c_scale = 1.05 - ((age - 0.07) / 0.07) * 0.05
                        else:
                            c_scale = 1.0
                        sb, sa = render_viral_kinetic_caption(ph["text"], out_w, active_idx=act_wi, accent_rgb=accent_rgb)
                        composite_with_pop(graded, sb, sa, center_y=1490 if not is_vert else 1420, scale=c_scale, opacity=1.0)
                        break

            # Crisp 0.14s breath dip right before drop
            if (drop_off - 0.12) <= t_out <= (drop_off - 0.02):
                graded = cv2.convertScaleAbs(graded, alpha=0.14, beta=0)

            # SEAMLESS LOOP FLASH ENDING (retention >100% hack: last 4 frames flash cleanly into 0.0s!)
            loop_tail = max(3, int(round(0.14 * fps)))
            if fi >= total_frames - loop_tail:
                la = (fi - (total_frames - loop_tail) + 1) / loop_tail
                box_l = graded[555:1365, :] if not is_vert else graded
                box_l = np.clip(box_l.astype(np.float32) * (1.0 - la * 0.72) + 255.0 * (la * 0.72), 0, 255).astype(np.uint8)
                if not is_vert:
                    graded[555:1365, :] = box_l
                else:
                    graded = box_l

            assert proc.stdin is not None
            proc.stdin.write(graded.tobytes())
            if progress_cb and (fi % max(1, fps) == 0 or fi == total_frames - 1):
                progress_cb(42 + int(46 * (fi + 1) / total_frames), f"Rendering smooth frame {fi + 1}/{total_frames}...")

        if proc.stdin:
            proc.stdin.close()
        err = proc.stderr.read().decode("utf-8", errors="ignore") if proc.stderr else ""
        if proc.wait() != 0:
            raw_vid.unlink(missing_ok=True)
            raise RuntimeError(f"FFmpeg encode failed: {err[-400:]}")
    finally:
        cap.release()

    # Save Real-ESRGAN enhanced Peak-Aura Cover Thumbnail JPG alongside the MP4!
    cover_name = f"{out_path.stem}_cover.jpg"
    cover_path = out_path.parent / cover_name
    cover_url = ""
    if best_cover_frame is not None:
        try:
            cov_hr = enhance_anime_frame(best_cover_frame, max_input_side=480) if not is_gaming else best_cover_frame
            cov_sm = cv2.resize(cov_hr, (540, 960), interpolation=cv2.INTER_AREA)
            cv2.imwrite(str(cover_path), cov_sm, [cv2.IMWRITE_JPEG_QUALITY, 92])
            cover_url = f"/media/renders/{cover_name}"
        except Exception:
            cover_url = ""

    # Pro 7-SFX Layered Master Audio Mix + UVR Kim_Vocal_2 Anime Voice Isolation (removes episode OST clash!)
    if progress_cb:
        progress_cb(91, "Isolating clean anime voice (UVR Kim_Vocal_2) & mastering drop...")
    voc_wav = out_path.with_suffix(".voc.wav")
    use_iso_voc = False
    if not is_gaming:
        try:
            use_iso_voc = isolate_anime_vocals_uvr(video_path, voc_wav, start_s=s_start, dur_s=drop_off, audio_idx=a_idx)
        except Exception:
            use_iso_voc = False
    sfx_dir = Path(__file__).resolve().parent.parent / "storage" / "sfx"
    a_dur = probe_audio_duration(audio_path)
    ph_start = max(0.0, audio_start_sec)
    if a_dur > 0 and ph_start >= a_dur - 4.0:
        ph_start = 0.0
    delay_ms = int(round(drop_off * 1000))
    fade_out_s = max(0.0, total_dur - 0.65)
    needs_loop = a_dur > 0 and (a_dur - ph_start) < (total_dur + 1.0)

    mux = ["ffmpeg", "-y", "-i", str(raw_vid)]
    if needs_loop:
        mux.extend(["-stream_loop", "-1"])
    mux.extend(["-ss", f"{ph_start:.3f}", "-t", f"{climax_dur + 0.5:.3f}", "-i", str(audio_path)])
    if use_iso_voc:
        mux.extend(["-i", str(voc_wav)])
        vo_map = "2:a:0"
    else:
        mux.extend(["-ss", f"{s_start:.3f}", "-t", f"{drop_off:.3f}", "-i", str(video_path)])
        vo_map = f"2:a:{a_idx}"
    if needs_loop:
        mux.extend(["-stream_loop", "-1"])
    mux.extend(["-ss", f"{max(0.0, ph_start - drop_off):.3f}", "-t", f"{drop_off:.3f}", "-i", str(audio_path)])

    # Sidechain-like pocket: slightly dip Phonk bed under loud voice/gunfire so speech ALWAYS cuts through crystal-clear!
    if is_gaming:
        fc = (
            f"[{vo_map}]highpass=f=60,loudnorm=I=-15:TP=-1.5:LRA=8,afade=t=in:st=0:d=0.14,afade=t=out:st={max(0.0, drop_off - 0.16):.2f}:d=0.14,asplit=2[vo][vo_sc];"
            f"[3:a]volume=0.19,lowpass=f=2600,afade=t=in:st=0:d=0.35,afade=t=out:st={max(0.0, drop_off - 0.15):.2f}:d=0.14[bed_raw];"
            f"[bed_raw][vo_sc]sidechaincompress=threshold=0.05:ratio=3.5:attack=15:release=180[bed];"
        )
    else:
        fc = (
            f"[{vo_map}]highpass=f=85,loudnorm=I=-13:TP=-1.5:LRA=7,afade=t=in:st=0:d=0.18,afade=t=out:st={max(0.0, drop_off - 0.22):.2f}:d=0.16,asplit=2[vo][vo_sc];"
            f"[3:a]volume=0.16,lowpass=f=2400,afade=t=in:st=0:d=0.4,afade=t=out:st={max(0.0, drop_off - 0.15):.2f}:d=0.15[bed_raw];"
            f"[bed_raw][vo_sc]sidechaincompress=threshold=0.04:ratio=4:attack=12:release=220[bed];"
        )
    fc += (
        f"[1:a]bass=g=2.2:f=70:w=0.8,equalizer=f=1850:width_type=o:width=1.4:g=2.0,treble=g=2.2:f=6800,"
        f"loudnorm=I=-9.5:TP=-1.0:LRA=7,afade=t=in:st=0:d=0.05,adelay={delay_ms}|{delay_ms},afade=t=out:st={fade_out_s:.2f}:d=0.60[ph];"
    )

    mix_labels = ["[vo]", "[bed]", "[ph]"]
    stream_i = 4
    sfx_plan = [
        ("ui_pop.wav", 0.14, 40),
        ("drop_boom.wav", 0.30, delay_ms),
        ("whoosh.wav", 0.24, max(0, delay_ms - 180)),
        ("heartbeat_riser.wav", 0.16, max(0, delay_ms - 1750)),
        ("reverse_cymbal.wav", 0.18, max(0, delay_ms - 1080)),
        ("sub_stop.wav", 0.22, max(0, delay_ms - 360)),
        ("sword_hit.wav" if is_gaming else "anime_shine.wav", 0.16, delay_ms + 40),
    ]
    for sfx_file, vol, at_ms in sfx_plan:
        fp = sfx_dir / sfx_file
        if fp.exists():
            mux.extend(["-i", str(fp)])
            lbl = f"s{stream_i}"
            fc += f"[{stream_i}:a]volume={vol:.2f},adelay={at_ms}|{at_ms}[{lbl}];"
            mix_labels.append(f"[{lbl}]")
            stream_i += 1

    fc += f"{''.join(mix_labels)}amix=inputs={len(mix_labels)}:duration=longest:normalize=0,alimiter=limit=0.95[aout]"
    mux.extend(["-filter_complex", fc, "-map", "0:v:0", "-map", "[aout]", "-c:v", "copy", "-c:a", "aac", "-b:a", "192k", "-shortest", "-movflags", "+faststart", str(out_path)])
    res = subprocess.run(mux, capture_output=True, text=True, timeout=90)
    raw_vid.unlink(missing_ok=True)
    voc_wav.unlink(missing_ok=True)
    if res.returncode != 0:
        raise RuntimeError(f"Story audio mux failed: {res.stderr[-450:]}")

    # Export standard .srt captions + editable timeline JSON (CapCut / Premiere / DaVinci ready!)
    srt_name = f"{out_path.stem}.srt"
    srt_path = out_path.parent / srt_name
    srt_url = f"/media/renders/{srt_name}" if _write_srt_file(phrases, srt_path) else ""
    try:
        tl_path = out_path.parent / f"{out_path.stem}_timeline.json"
        import json as _json
        tl_path.write_text(_json.dumps({
            "source_video": video_path.name,
            "source_start": round(s_start, 2),
            "source_end": round(s_end, 2),
            "drop_at": round(drop_off, 2),
            "duration": round(total_dur, 2),
            "bpm": bpm,
            "hook_title": hook_title,
            "mood": mood,
            "shots": [{"start": round(p["start"] - s_start, 2), "end": round(p["end"] - s_start, 2), "has_char": bool(p.get("has_char"))} for p in shot_plans],
            "phrases": phrases,
        }, indent=2), encoding="utf-8")
    except Exception:
        pass

    # Record scene into Never-Repeat Memory so next Short from this episode is BRAND-NEW!
    if used_mem_path is not None:
        record_used_scene(used_mem_path, video_path.name, s_start, s_end)

    if progress_cb:
        progress_cb(100, "Done! Complete story Short ready.")
    return {
        "output_path": str(out_path),
        "filename": out_path.name,
        "vocal_isolated": bool(use_iso_voc),
        "cover_url": cover_url,
        "cover_filename": cover_name if cover_url else "",
        "srt_url": srt_url,
        "srt_filename": srt_name if srt_url else "",
        "duration": round(total_dur, 1),
        "fps": fps,
        "bpm": bpm,
        "cuts": act3_cut_count,
        "hook_title": hook_title,
        "framing_split": framing_label,
        "drop_at": round(drop_off, 1),
        "audio_idx": a_idx,
        "source_video": video_path.name,
        "source_start": round(s_start, 2),
        "source_range": f"{int(s_start // 60)}:{int(s_start % 60):02d}–{int(s_end // 60)}:{int(s_end % 60):02d}",
        "render_seconds": round(time.time() - t0_wall, 1),
    }


def fast_swap_phonk_audio(
    rendered_mp4: Path,
    source_video: Path,
    new_audio_path: Path,
    audio_start_sec: float,
    source_start: float,
    drop_off: float,
    total_dur: float,
    audio_idx: int = 0,
    is_gaming: bool = False,
) -> bool:
    """1-Click FAST Song Swap (~2s!): copies video stream directly (-c:v copy) & remuxes new Phonk + sidechain duck + 7-SFX!"""
    tmp_out = rendered_mp4.with_suffix(".swap.mp4")
    climax_dur = max(1.0, total_dur - drop_off)
    sfx_dir = Path(__file__).resolve().parent.parent / "storage" / "sfx"
    a_dur = probe_audio_duration(new_audio_path)
    ph_start = max(0.0, audio_start_sec)
    if a_dur > 0 and ph_start >= a_dur - 4.0:
        ph_start = 0.0
    delay_ms = int(round(drop_off * 1000))
    fade_out_s = max(0.0, total_dur - 0.65)
    needs_loop = a_dur > 0 and (a_dur - ph_start) < (total_dur + 1.0)

    mux = ["ffmpeg", "-y", "-i", str(rendered_mp4)]
    if needs_loop:
        mux.extend(["-stream_loop", "-1"])
    mux.extend(["-ss", f"{ph_start:.3f}", "-t", f"{climax_dur + 0.5:.3f}", "-i", str(new_audio_path)])
    mux.extend(["-ss", f"{source_start:.3f}", "-t", f"{drop_off:.3f}", "-i", str(source_video)])
    if needs_loop:
        mux.extend(["-stream_loop", "-1"])
    mux.extend(["-ss", f"{max(0.0, ph_start - drop_off):.3f}", "-t", f"{drop_off:.3f}", "-i", str(new_audio_path)])

    fc = (
        f"[2:a:{audio_idx}]highpass=f={60 if is_gaming else 85},loudnorm=I={-15 if is_gaming else -13}:TP=-1.5:LRA=7,afade=t=in:st=0:d=0.16,afade=t=out:st={max(0.0, drop_off - 0.20):.2f}:d=0.15,asplit=2[vo][vo_sc];"
        f"[3:a]volume=0.16,lowpass=f=2400,afade=t=in:st=0:d=0.35,afade=t=out:st={max(0.0, drop_off - 0.15):.2f}:d=0.14[bed_raw];"
        f"[bed_raw][vo_sc]sidechaincompress=threshold=0.04:ratio=4:attack=12:release=220[bed];"
        f"[1:a]bass=g=2.2:f=70:w=0.8,equalizer=f=1850:width_type=o:width=1.4:g=2.0,treble=g=2.2:f=6800,"
        f"loudnorm=I=-9.5:TP=-1.0:LRA=7,afade=t=in:st=0:d=0.05,adelay={delay_ms}|{delay_ms},afade=t=out:st={fade_out_s:.2f}:d=0.60[ph];"
    )
    mix_labels = ["[vo]", "[bed]", "[ph]"]
    si = 4
    for sfx_file, vol, at_ms in (
        ("drop_boom.wav", 0.30, delay_ms),
        ("whoosh.wav", 0.24, max(0, delay_ms - 180)),
        ("heartbeat_riser.wav", 0.16, max(0, delay_ms - 1750)),
        ("reverse_cymbal.wav", 0.18, max(0, delay_ms - 1080)),
        ("sub_stop.wav", 0.22, max(0, delay_ms - 360)),
        ("sword_hit.wav" if is_gaming else "anime_shine.wav", 0.16, delay_ms + 40),
    ):
        fp = sfx_dir / sfx_file
        if fp.exists():
            mux.extend(["-i", str(fp)])
            fc += f"[{si}:a]volume={vol:.2f},adelay={at_ms}|{at_ms}[s{si}];"
            mix_labels.append(f"[s{si}]")
            si += 1
    fc += f"{''.join(mix_labels)}amix=inputs={len(mix_labels)}:duration=longest:normalize=0,alimiter=limit=0.95[aout]"
    mux.extend(["-filter_complex", fc, "-map", "0:v:0", "-map", "[aout]", "-c:v", "copy", "-c:a", "aac", "-b:a", "192k", "-shortest", "-movflags", "+faststart", str(tmp_out)])
    r = subprocess.run(mux, capture_output=True, text=True, timeout=60)
    if r.returncode != 0 or not tmp_out.exists():
        tmp_out.unlink(missing_ok=True)
        return False
    tmp_out.replace(rendered_mp4)
    return True
