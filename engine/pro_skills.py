"""Local AI Pro Skills: Silero VAD Speech Detection, Never-Repeat Scene Memory & Mood-to-Phonk Matcher."""

from __future__ import annotations

import json
import threading
from pathlib import Path
from typing import Any

import numpy as np

MODELS_DIR = Path(__file__).resolve().parent.parent / "models"
SILERO_PATH = MODELS_DIR / "silero_vad.onnx"

_VAD_LOCK = threading.Lock()
_VAD_SESS: Any = None
_VAD_TRIED = False
_MEM_LOCK = threading.Lock()


def is_vad_ready() -> bool:
    return SILERO_PATH.exists() and SILERO_PATH.stat().st_size > 500_000


def _get_vad_session() -> Any:
    global _VAD_SESS, _VAD_TRIED
    if _VAD_TRIED:
        return _VAD_SESS
    with _VAD_LOCK:
        if _VAD_TRIED:
            return _VAD_SESS
        _VAD_TRIED = True
        if not is_vad_ready():
            return None
        try:
            import onnxruntime as ort

            _VAD_SESS = ort.InferenceSession(str(SILERO_PATH), providers=["CPUExecutionProvider"])
        except Exception:
            _VAD_SESS = None
    return _VAD_SESS


# ---------------------------------------------------------------------------
# 1. Silero VAD v5 (16 kHz) — Real Speech vs Screams/Music/Explosions
# ---------------------------------------------------------------------------
def compute_speech_ratio_vad(samples_16k: np.ndarray, threshold: float = 0.45) -> float:
    """Return fraction [0..1] of 32ms chunks that contain REAL human/anime speech via Silero VAD ONNX."""
    sess = _get_vad_session()
    if sess is None or samples_16k is None or len(samples_16k) < 1600:
        return 0.5
    wav = np.asarray(samples_16k, dtype=np.float32)
    chunk_sz = 512
    ctx_sz = 64
    state = np.zeros((2, 1, 128), dtype=np.float32)
    sr_arr = np.array(16000, dtype=np.int64)
    ctx = np.zeros((1, ctx_sz), dtype=np.float32)
    hits = 0
    total = 0
    try:
        for i in range(0, len(wav) - chunk_sz + 1, chunk_sz):
            seg = wav[i : i + chunk_sz][None, :]
            inp = np.concatenate([ctx, seg], axis=1)
            prob, state = sess.run(None, {"input": inp, "state": state, "sr": sr_arr})
            if float(prob[0, 0]) >= threshold:
                hits += 1
            ctx = seg[:, -ctx_sz:]
            total += 1
    except Exception:
        return 0.5
    return float(hits / max(1, total))


# ---------------------------------------------------------------------------
# 3. Never-Repeat Scene Memory (per uploaded video file!)
# ---------------------------------------------------------------------------
def _read_used_map(mem_path: Path) -> dict[str, list[list[float]]]:
    if not mem_path.exists():
        return {}
    try:
        data = json.loads(mem_path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def is_scene_used(mem_path: Path, video_name: str, start_s: float, end_s: float, min_overlap: float = 0.35) -> bool:
    """True if [start_s, end_s] significantly overlaps a previously rendered Short from this video."""
    with _MEM_LOCK:
        used = _read_used_map(mem_path).get(video_name, [])
    span = max(1.0, end_s - start_s)
    for us, ue in used:
        ov = max(0.0, min(end_s, float(ue)) - max(start_s, float(us)))
        if ov / span >= min_overlap:
            return True
    return False


def record_used_scene(mem_path: Path, video_name: str, start_s: float, end_s: float, max_per_video: int = 16) -> None:
    """Persist used timestamp window so next click ALWAYS produces a brand-new climax scene!"""
    with _MEM_LOCK:
        data = _read_used_map(mem_path)
        lst = list(data.get(video_name, []))
        lst.append([round(float(start_s), 1), round(float(end_s), 1)])
        data[video_name] = lst[-max_per_video:]
        mem_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = mem_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(data, indent=2), encoding="utf-8")
        tmp.replace(mem_path)


def clear_used_scenes(mem_path: Path, video_name: str | None = None) -> None:
    with _MEM_LOCK:
        if video_name is None:
            mem_path.unlink(missing_ok=True)
            return
        data = _read_used_map(mem_path)
        if video_name in data:
            data.pop(video_name, None)
            tmp = mem_path.with_suffix(".tmp")
            tmp.write_text(json.dumps(data, indent=2), encoding="utf-8")
            tmp.replace(mem_path)


# ---------------------------------------------------------------------------
# 4. Auto Mood-to-Phonk Track Matcher (Emotional vs Dark Aura vs Hype Fight!)
# ---------------------------------------------------------------------------
_EMOTIONAL_KW = ("sad", "sorry", "alone", "cry", "lost", "love", "remember", "goodbye", "pain", "tears", "hurt", "friend", "save", "died", "promise", "never leave")
_DARK_KW = ("god", "monster", "kill", "die", "dead", "weak", "fear", "shadow", "dark", "hell", "demon", "arise", "blood", "curse", "power", "king", "statue", "survive", "danger")
_SLOW_TRACK_KW = ("slowed", "fluxxwave", "reverb", "close_eyes", "odium", "dream_space", "autumn_wind", "so_tired", "eeyuh", "outra")
_DARK_TRACK_KW = ("metamorphosis", "murder", "neon_blade", "scary_garry", "vendetta", "odium", "rapture", "fatal", "wake_up", "land_of_fire", "so_tired", "dark", "drift")
_HYPE_TRACK_KW = ("brazilian", "montagem", "sahara", "phonky_town", "why_not", "live_another_day", "passo", "scopin", "flare", "cowbell_warrior", "x_slide", "coral", "pr_funk")


def classify_scene_mood(dialogue_text: str = "", avg_lum: float = 80.0, motion_level: float = 12.0, is_gaming: bool = False) -> str:
    """Return 'emotional' | 'dark_aura' | 'hype_combat' from dialogue, lighting, motion & category."""
    if is_gaming:
        return "hype_combat"
    low = (dialogue_text or "").lower()
    if any(k in low for k in _EMOTIONAL_KW) and motion_level < 16.0:
        return "emotional"
    if any(k in low for k in _DARK_KW) or avg_lum < 68.0:
        return "dark_aura"
    if motion_level >= 15.0:
        return "hype_combat"
    return "dark_aura"


def pick_mood_matched_phonk_track(
    music_dir: Path,
    tracks: list[dict[str, Any]],
    mood: str,
    target_bpm: int,
    exclude_filenames: set[str] | None = None,
) -> dict[str, Any] | None:
    """Match scene vibe (emotional/dark_aura/hype_combat) + BPM to the BEST local Phonk track!"""
    if not tracks:
        return None
    excl = exclude_filenames or set()
    real_tracks = [t for t in tracks if t.get("source") in ("viral_phonk", "upload", "audius", "archive", "url") and t["filename"] not in excl]
    pool = real_tracks if real_tracks else [t for t in tracks if t["filename"] not in excl] or tracks

    cache_path = music_dir / "_beat_cache.json"
    cache: dict[str, dict[str, Any]] = {}
    if cache_path.exists():
        try:
            cache = json.loads(cache_path.read_text(encoding="utf-8"))
        except Exception:
            cache = {}

    want_kw = _SLOW_TRACK_KW if mood == "emotional" else (_DARK_TRACK_KW if mood == "dark_aura" else _HYPE_TRACK_KW)
    want_bpm = 112 if mood == "emotional" else (116 if mood == "dark_aura" else max(126, target_bpm))

    best = None
    best_score = -9999.0
    for t in pool:
        fn = t["filename"]
        hay = (fn + " " + str(t.get("title", ""))).lower()
        meta = cache.get(fn, {})
        bpm = float(meta.get("bpm", want_bpm))
        bpm_score = max(0.0, 40.0 - abs(bpm - want_bpm))
        vibe_bonus = 35.0 if any(k in hay for k in want_kw) else 0.0
        # Slight penalty for extremely fast tracks on emotional scenes
        if mood == "emotional" and bpm >= 138:
            vibe_bonus -= 22.0
        sc = bpm_score + vibe_bonus
        if sc > best_score:
            best_score = sc
            best = {**t, "_bpm": int(round(bpm)), "_suggested_start": float(meta.get("suggested_start", 0.0)), "_mood_match": mood}
    return best
