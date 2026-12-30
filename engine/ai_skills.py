"""Local AI Pro Editing Skills: Librosa Beat/Drop MIR + PySceneDetect + Faster-Whisper Quote Hook + Smart Phonk Picker."""

from __future__ import annotations

import json
import subprocess
import threading
import tempfile
from pathlib import Path
from typing import Any

import numpy as np

_WHISPER_LOCK = threading.Lock()
_WHISPER_MODEL: Any = None
_WHISPER_TRIED = False


def get_installed_ai_skills() -> dict[str, bool]:
    """Report which local AI editing libraries are installed & active."""
    status: dict[str, bool] = {}
    for name in ("onnxruntime", "faster_whisper", "librosa", "scenedetect", "soundfile", "cv2"):
        try:
            __import__(name)
            status[name] = True
        except Exception:
            status[name] = False
    return status


def analyze_beats_librosa(
    audio_path: Path,
    start_sec: float = 0.0,
    duration_sec: float | None = None,
) -> dict[str, Any] | None:
    """Studio-grade BPM, beat grid, bass-drop hits & loudest 12s drop window via librosa MIR."""
    try:
        import librosa
    except Exception:
        return None

    sr = 22050
    cmd = ["ffmpeg", "-v", "error"]
    if start_sec > 0:
        cmd.extend(["-ss", f"{start_sec:.3f}"])
    cmd.extend(["-i", str(audio_path)])
    if duration_sec and duration_sec > 0:
        cmd.extend(["-t", f"{duration_sec:.3f}"])
    cmd.extend(["-vn", "-ac", "1", "-ar", str(sr), "-f", "f32le", "pipe:1"])

    try:
        proc = subprocess.run(cmd, capture_output=True, check=True, timeout=30)
        y = np.frombuffer(proc.stdout, dtype=np.float32)
        if len(y) < sr // 2:
            return None

        hop = 512
        total_dur = len(y) / sr

        # Percussive-focused onset envelope for razor-sharp drum/808 sync
        onset_env = librosa.onset.onset_strength(y=y, sr=sr, hop_length=hop, aggregate=np.median)
        tempo, beat_frames = librosa.beat.beat_track(onset_envelope=onset_env, sr=sr, hop_length=hop)
        bpm_val = float(np.atleast_1d(tempo)[0]) if np.size(tempo) else 132.0
        while bpm_val < 95:
            bpm_val *= 2.0
        while bpm_val > 175:
            bpm_val /= 2.0
        bpm = int(round(bpm_val))

        beat_times = [round(float(t), 3) for t in librosa.frames_to_time(beat_frames, sr=sr, hop_length=hop)]

        # True strong bass hits: top ~40% of beat onset strength
        if len(beat_frames) > 0:
            strengths = onset_env[np.clip(beat_frames, 0, len(onset_env) - 1)]
            thresh = float(np.percentile(strengths, 58)) if len(strengths) >= 4 else 0.0
            strong_times = [
                round(float(bt), 3)
                for bt, st in zip(beat_times, strengths)
                if st >= thresh
            ]
        else:
            strong_times = []

        # Sub-bass RMS envelope for picking the hardest drop section
        rms = librosa.feature.rms(y=y, hop_length=hop)[0]
        bins = 120
        bin_size = max(1, len(rms) // bins)
        wf_arr = np.max(rms[: bins * bin_size].reshape(bins, bin_size), axis=1)
        wf_max = float(np.max(wf_arr)) or 1.0
        waveform = [round(float(v / wf_max), 3) for v in wf_arr]

        suggested_start = 0.0
        if total_dur > 14.0:
            win_frames = int((12.0 * sr) / hop)
            if win_frames < len(rms):
                # Focus on strong sub-bass jump right after buildup
                csum = np.cumsum(np.insert(rms, 0, 0.0))
                rolling = csum[win_frames:] - csum[:-win_frames]
                # Skip very first 10% if track is long (>40s) so we jump straight to main drop
                lo = int(len(rolling) * 0.12) if total_dur > 40.0 else 0
                best_idx = lo + int(np.argmax(rolling[lo:]))
                suggested_start = round(float(best_idx * hop / sr), 1)

        return {
            "duration": round(total_dur, 2),
            "bpm": bpm,
            "beats": beat_times,
            "strong_beats": strong_times,
            "waveform": waveform,
            "suggested_start": suggested_start,
            "engine": "librosa",
        }
    except Exception:
        return None


def detect_clean_scenes_pyscenedetect(
    video_path: Path,
    threshold: float = 27.0,
    min_scene_len_sec: float = 0.45,
) -> list[tuple[float, float]]:
    """Detect razor-clean shot boundaries via PySceneDetect ContentDetector."""
    try:
        from scenedetect import ContentDetector, SceneManager, open_video
    except Exception:
        return []

    try:
        video = open_video(str(video_path))
        fps = float(video.frame_rate or 30.0)
        manager = SceneManager()
        manager.add_detector(ContentDetector(threshold=threshold, min_scene_len=max(6, int(fps * min_scene_len_sec))))
        manager.detect_scenes(video=video, show_progress=False)
        scenes = manager.get_scene_list()
        return [(round(float(s[0].get_seconds()), 2), round(float(s[1].get_seconds()), 2)) for s in scenes]
    except Exception:
        return []


def _get_whisper_model() -> Any:
    global _WHISPER_MODEL, _WHISPER_TRIED
    if _WHISPER_TRIED:
        return _WHISPER_MODEL
    with _WHISPER_LOCK:
        if _WHISPER_TRIED:
            return _WHISPER_MODEL
        _WHISPER_TRIED = True
        try:
            from faster_whisper import WhisperModel

            _WHISPER_MODEL = WhisperModel("tiny", device="cpu", compute_type="int8")
        except Exception:
            _WHISPER_MODEL = None
    return _WHISPER_MODEL


def pick_best_audio_stream(video_path: Path, prefer_langs: tuple[str, ...] = ("eng", "en", "hin", "hi", "jpn", "ja")) -> dict[str, Any]:
    """Inspect audio streams (handles multi-audio MKV) and pick the clearest dialogue track (returns stream_idx & a_idx)."""
    try:
        cmd = [
            "ffprobe",
            "-v",
            "error",
            "-select_streams",
            "a",
            "-show_entries",
            "stream=index:stream_tags=language",
            "-of",
            "json",
            str(video_path),
        ]
        res = subprocess.run(cmd, capture_output=True, text=True, timeout=10)
        if res.returncode != 0:
            return {"a_idx": 0, "lang": "und"}
        streams = json.loads(res.stdout).get("streams") or []
        if not streams:
            return {"a_idx": 0, "lang": "none"}
        for want in prefer_langs:
            for a_i, st in enumerate(streams):
                lang = ((st.get("tags") or {}).get("language") or "").lower().strip()
                if lang == want or lang.startswith(want):
                    return {"a_idx": a_i, "lang": lang}
        first_lang = ((streams[0].get("tags") or {}).get("language") or "und").lower()
        return {"a_idx": 0, "lang": first_lang}
    except Exception:
        return {"a_idx": 0, "lang": "und"}


_HYPE_WORDS = {
    "kill", "die", "dead", "weak", "strong", "king", "monster", "rank", "power", "god",
    "human", "arise", "run", "fear", "stop", "sorry", "never", "wait", "watch", "enough",
    "end", "blood", "shadow", "hunter", "dungeon", "survive", "alone", "stronger", "alive",
    "listen", "careful", "move", "fight", "level", "system", "awake", "awakened", "danger",
}


def find_best_dialogue_moment_whisper(
    video_path: Path,
    candidate_clips: list[tuple[float, float]],
    target_dur: float = 3.8,
    category_label: str = "Anime",
) -> dict[str, Any] | None:
    """Scan top character/face clips with local faster-whisper AI + Ollama LLM Quote Brain to pick the coldest quote."""
    model = _get_whisper_model()
    if model is None or not candidate_clips:
        return None

    stream_info = pick_best_audio_stream(video_path)
    a_idx = int(stream_info.get("a_idx", 0))
    lang_code = "en" if stream_info.get("lang", "").startswith("en") else (
        "hi" if stream_info.get("lang", "").startswith("hi") else (
            "ja" if stream_info.get("lang", "").startswith("ja") else None
        )
    )

    all_candidates: list[dict[str, Any]] = []

    # Test up to 7 diverse face/character clips for punchy clean speech
    for idx_c, (cs, ce) in enumerate(candidate_clips[:7]):
        probe_s = max(0.0, float(cs) - 0.8)
        probe_d = min(5.5, max(3.6, float(ce) - probe_s + 2.2))
        tmp_wav = Path(tempfile.gettempdir()) / f"whisper_dlg_{idx_c}_{abs(hash(str(video_path))) % 99999}.wav"
        try:
            cmd = [
                "ffmpeg",
                "-y",
                "-v",
                "error",
                "-ss",
                f"{probe_s:.2f}",
                "-t",
                f"{probe_d:.2f}",
                "-i",
                str(video_path),
                "-map",
                f"0:a:{a_idx}",
                "-vn",
                "-ac",
                "1",
                "-ar",
                "16000",
                str(tmp_wav),
            ]
            res = subprocess.run(cmd, capture_output=True, timeout=20)
            if res.returncode != 0 or not tmp_wav.exists() or tmp_wav.stat().st_size < 6000:
                continue

            # Check REAL video visibility on candidate dialogue frame — NEVER pick a pitch-black cave wall!
            try:
                import cv2 as _cv2
                from .cinema_depth import is_frame_well_lit

                cap_v = _cv2.VideoCapture(str(video_path))
                vis_ok = True
                if cap_v.isOpened():
                    ok_hits = 0
                    for off_t in (0.6, 1.8, 2.8):
                        cap_v.set(_cv2.CAP_PROP_POS_MSEC, (probe_s + off_t) * 1000.0)
                        ok_fr, fr_chk = cap_v.read()
                        if ok_fr and fr_chk is not None and is_frame_well_lit(fr_chk, min_mean=34.0):
                            ok_hits += 1
                    vis_ok = ok_hits >= 2
                cap_v.release()
                if not vis_ok:
                    continue
            except Exception:
                pass

            segments, _ = model.transcribe(
                str(tmp_wav),
                language=lang_code,
                beam_size=1,
                vad_filter=True,
                word_timestamps=True,
            )
            seg_list = list(segments)
            if not seg_list:
                continue

            words_raw: list[dict[str, Any]] = []
            for seg in seg_list:
                if getattr(seg, "words", None):
                    for wd in seg.words:
                        wt = (wd.word or "").strip().strip(".,!?;:\"'")
                        if wt:
                            words_raw.append({"word": wt.upper(), "start": float(wd.start), "end": float(wd.end)})
                else:
                    txt = (seg.text or "").strip()
                    ws = [w.strip(".,!?;:\"'") for w in txt.split() if w.strip()]
                    if ws:
                        span = max(0.4, float(seg.end) - float(seg.start))
                        step = span / len(ws)
                        for wi, wt in enumerate(ws):
                            words_raw.append({
                                "word": wt.upper(),
                                "start": float(seg.start) + wi * step,
                                "end": float(seg.start) + (wi + 1) * step,
                            })

            if len(words_raw) < 2:
                continue

            # Keep words inside a tight dramatic window (up to target_dur)
            first_w_t = max(0.0, words_raw[0]["start"] - 0.12)
            clipped_words = [
                {
                    "word": w["word"],
                    "start": round(max(0.0, w["start"] - first_w_t), 3),
                    "end": round(max(0.05, w["end"] - first_w_t), 3),
                }
                for w in words_raw
                if (w["start"] - first_w_t) <= (target_dur - 0.15)
            ][:10]
            if len(clipped_words) < 2:
                continue

            quote_text = " ".join(w["word"] for w in clipped_words)
            dur_q = min(target_dur, max(2.2, clipped_words[-1]["end"] + 0.35))
            # Score: ideal length (3-8 words) + hype/dramatic anime keywords
            n_w = len(clipped_words)
            len_score = 35.0 if 3 <= n_w <= 8 else 18.0
            hype_hits = sum(1 for w in clipped_words if w["word"].lower() in _HYPE_WORDS)
            # Small preference for punchy short words / clean readability
            avg_wl = sum(len(w["word"]) for w in clipped_words) / max(1, n_w)
            clarity = 15.0 if 2.5 <= avg_wl <= 6.8 else 6.0
            sc = len_score + hype_hits * 18.0 + clarity
            all_candidates.append({
                "start_sec": round(probe_s + first_w_t, 2),
                "end_sec": round(probe_s + first_w_t + dur_q, 2),
                "duration": round(dur_q, 2),
                "text": quote_text,
                "words": clipped_words,
                "audio_idx": a_idx,
                "lang": stream_info.get("lang", "und"),
                "score": round(sc, 1),
            })
        except Exception:
            continue
        finally:
            tmp_wav.unlink(missing_ok=True)

    if not all_candidates:
        return None
    all_candidates.sort(key=lambda c: c["score"], reverse=True)
    # Ask local Ollama Quote Brain (qwen2.5:3b / 7b) to choose the coldest, most goosebumps line!
    try:
        from .ollama_director import pick_coldest_quote_with_llm

        picked = pick_coldest_quote_with_llm(all_candidates[:6], category_label=category_label)
        if picked:
            return picked
    except Exception:
        pass
    return all_candidates[0]


def smart_pick_phonk_track(
    music_dir: Path,
    tracks: list[dict[str, Any]],
    target_bpm: int,
    exclude_filenames: set[str] | None = None,
) -> dict[str, Any] | None:
    """Automatically select the real local Phonk track closest to the category's winning BPM."""
    if not tracks:
        return None
    excl = exclude_filenames or set()
    # Prefer real downloaded/uploaded Phonk tracks over synth beats
    real_tracks = [t for t in tracks if t.get("source") in ("upload", "audius", "archive", "url") and t["filename"] not in excl]
    pool = real_tracks if real_tracks else [t for t in tracks if t["filename"] not in excl]
    if not pool:
        pool = real_tracks or tracks

    cache_path = music_dir / "_beat_cache.json"
    cache: dict[str, dict[str, Any]] = {}
    if cache_path.exists():
        try:
            cache = json.loads(cache_path.read_text(encoding="utf-8"))
        except Exception:
            cache = {}

    best_track = None
    best_dist = 9999.0
    dirty = False
    for t in pool:
        fn = t["filename"]
        meta = cache.get(fn)
        if not meta:
            fp = music_dir / fn
            info = analyze_beats_librosa(fp)
            if info:
                meta = {"bpm": info["bpm"], "suggested_start": info["suggested_start"]}
                cache[fn] = meta
                dirty = True
            else:
                meta = {"bpm": target_bpm, "suggested_start": 0.0}
        dist = abs(float(meta.get("bpm", target_bpm)) - float(target_bpm))
        if dist < best_dist:
            best_dist = dist
            best_track = {**t, "_bpm": meta.get("bpm", target_bpm), "_suggested_start": meta.get("suggested_start", 0.0)}

    if dirty:
        try:
            cache_path.write_text(json.dumps(cache, indent=2), encoding="utf-8")
        except Exception:
            pass
    return best_track
