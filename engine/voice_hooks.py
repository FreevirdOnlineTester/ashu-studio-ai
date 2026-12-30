"""AI Neural Voiceover Hook Generator — Ollama writes a cold hook -> edge-tts speaks it with exact word timings."""

from __future__ import annotations

import asyncio
import subprocess
import uuid
from pathlib import Path
from typing import Any

from .ollama_director import _ollama_chat, _parse_json_obj, pick_role_model

DEFAULT_VOICES = {
    "hi": "hi-IN-MadhurNeural",      # Deep energetic Hindi/Hinglish male voice
    "en": "en-US-AndrewNeural",      # Crisp cinematic trailer voice
}


def generate_cold_hook_line(category_label: str, lang: str = "en") -> str:
    """Use local Ollama Writer (qwen3:8b / qwen2.5:7b) to craft a cold 4-7 word viral hook line."""
    model = pick_role_model("writer")
    fallback = {
        "Solo Leveling": "THEY CALLED HIM THE WEAKEST",
        "Demon Slayer": "HE NEVER BACKED DOWN",
        "Jujutsu Kaisen": "EVERYONE FEARED HIS NAME",
        "Naruto": "A MONSTER WAS BORN",
        "Attack on Titan": "HUMANITY HAD ONE HOPE",
        "GTA 6": "VICE CITY IS NOT READY",
        "THE FINALS": "WATCH THIS INSANE CLUTCH",
        "ARC Raiders": "ZERO MERCY IN THE DROP",
    }.get(category_label, "WAIT FOR THIS INSANE MOMENT")

    if not model:
        return fallback

    lang_note = (
        "in crisp Romanized Hinglish (like 'YE SCENE DEKH KE RONGTE KHADE HO JAYENGE')"
        if lang == "hi"
        else "in dramatic trailer English (like 'THEY CALLED HIM THE WEAKEST')"
    )
    prompt = (
        f"Write ONE cold, viral 4-7 word YouTube Shorts opening hook line {lang_note} "
        f"for a {category_label} edit right before a heavy Phonk bass drop. NO quotes, NO hashtags, NO emojis.\n"
        'Reply ONLY valid JSON: {"hook": "..."}'
    )
    try:
        raw = _ollama_chat(model, prompt, timeout=18.0, num_predict=60)
        obj = _parse_json_obj(raw)
        if obj and obj.get("hook"):
            txt = str(obj["hook"]).strip().strip("\"'").upper()
            words = txt.split()
            if 2 <= len(words) <= 9:
                return " ".join(words)
    except Exception:
        pass
    return fallback


async def _synth_edge_tts(text: str, voice: str, out_mp3: Path) -> list[dict[str, Any]]:
    import edge_tts

    comm = edge_tts.Communicate(text, voice=voice, rate="+8%", pitch="-4Hz")
    words: list[dict[str, Any]] = []
    with out_mp3.open("wb") as fh:
        async for chunk in comm.stream():
            ctype = chunk.get("type")
            if ctype == "audio":
                fh.write(chunk["data"])
            elif ctype == "WordBoundary":
                s_sec = float(chunk.get("offset", 0)) / 10_000_000.0
                d_sec = float(chunk.get("duration", 0)) / 10_000_000.0
                wt = str(chunk.get("text", "")).strip().upper()
                if wt:
                    words.append({"word": wt, "start": round(s_sec, 3), "end": round(s_sec + max(0.08, d_sec), 3)})
    return words


def _probe_dur(path: Path) -> float:
    try:
        res = subprocess.run(
            ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "default=noprint_wrappers=1:nokey=1", str(path)],
            capture_output=True, text=True, timeout=10,
        )
        return max(0.0, float(res.stdout.strip()))
    except Exception:
        return 0.0


def build_ai_voice_hook(
    category_label: str,
    out_dir: Path,
    lang: str = "en",
) -> dict[str, Any] | None:
    """Create a neural voiceover hook MP3 + exact word timings for Act 1 -> Phonk Drop -> Aura."""
    out_dir.mkdir(parents=True, exist_ok=True)
    hook_text = generate_cold_hook_line(category_label, lang=lang)
    voice = DEFAULT_VOICES.get(lang, DEFAULT_VOICES["en"])
    out_mp3 = out_dir / f"_hook_vo_{uuid.uuid4().hex[:6]}.mp3"
    try:
        words = asyncio.run(_synth_edge_tts(hook_text, voice, out_mp3))
        if not out_mp3.exists() or out_mp3.stat().st_size < 2000:
            return None
        dur = _probe_dur(out_mp3)
        if dur < 0.8:
            return None
        # Fallback even word timing if edge-tts didn't emit WordBoundary events
        if not words:
            ws = [w for w in hook_text.split() if w]
            step = dur / max(1, len(ws))
            words = [{"word": w, "start": round(i * step, 3), "end": round((i + 1) * step, 3)} for i, w in enumerate(ws)]
        return {
            "audio_path": out_mp3,
            "text": hook_text,
            "words": words,
            "duration": round(min(4.2, dur + 0.25), 2),
            "voice": voice,
        }
    except Exception:
        out_mp3.unlink(missing_ok=True)
        return None
