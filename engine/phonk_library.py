"""Local + online Phonk music manager, offline Phonk beat generator, and beat/drop analyzer."""

from __future__ import annotations

import json
import math
import os
import re
import subprocess
import uuid
from pathlib import Path
from typing import Any

import httpx
import numpy as np
from scipy.signal import butter, find_peaks, sosfilt

AUDIO_EXTS = {".mp3", ".wav", ".m4a", ".aac", ".ogg", ".flac"}
VIDEO_EXTS = {".mp4", ".mov", ".mkv", ".webm", ".avi"}
USER_AGENT = "AnimePhonkShortsStudio/1.0"


def _safe_slug(name: str) -> str:
    cleaned = re.sub(r"[^a-zA-Z0-9._-]+", "_", name).strip("_")
    return cleaned[:64] or f"track_{uuid.uuid4().hex[:8]}"


def probe_audio_duration(path: Path) -> float:
    """Return audio duration in seconds using ffprobe."""
    cmd = [
        "ffprobe",
        "-v",
        "error",
        "-show_entries",
        "format=duration",
        "-of",
        "default=noprint_wrappers=1:nokey=1",
        str(path),
    ]
    try:
        res = subprocess.run(cmd, capture_output=True, text=True, check=True, timeout=15)
        return max(0.0, float(res.stdout.strip()))
    except Exception:
        return 0.0


def list_local_tracks(music_dir: Path) -> list[dict[str, Any]]:
    """Return metadata for all locally stored music tracks."""
    music_dir.mkdir(parents=True, exist_ok=True)
    meta_file = music_dir / "_catalog.json"
    catalog: dict[str, dict[str, Any]] = {}
    if meta_file.exists():
        try:
            catalog = json.loads(meta_file.read_text(encoding="utf-8"))
        except Exception:
            catalog = {}

    tracks: list[dict[str, Any]] = []
    for f in sorted(music_dir.iterdir(), key=lambda p: p.stat().st_mtime, reverse=True):
        if not f.is_file() or f.name.startswith("_") or f.suffix.lower() not in AUDIO_EXTS:
            continue
        info = catalog.get(f.name, {})
        dur = info.get("duration") or probe_audio_duration(f)
        tracks.append(
            {
                "id": f.name,
                "filename": f.name,
                "title": info.get("title", f.stem),
                "artist": info.get("artist", "Local Library"),
                "source": info.get("source", "local"),
                "duration": round(float(dur), 2),
                "url": f"/media/music/{f.name}",
                "artwork": info.get("artwork", ""),
            }
        )
    return tracks


def _save_catalog_entry(music_dir: Path, filename: str, entry: dict[str, Any]) -> None:
    meta_file = music_dir / "_catalog.json"
    catalog: dict[str, Any] = {}
    if meta_file.exists():
        try:
            catalog = json.loads(meta_file.read_text(encoding="utf-8"))
        except Exception:
            catalog = {}
    catalog[filename] = entry
    meta_file.write_text(json.dumps(catalog, indent=2), encoding="utf-8")


def ingest_uploaded_audio(raw_path: Path, music_dir: Path, original_name: str) -> dict[str, Any]:
    """Convert uploaded audio or extract audio from uploaded video into a normalized MP3."""
    music_dir.mkdir(parents=True, exist_ok=True)
    stem = _safe_slug(Path(original_name).stem)
    out_name = f"{stem}_{uuid.uuid4().hex[:6]}.mp3"
    out_path = music_dir / out_name

    cmd = [
        "ffmpeg",
        "-y",
        "-i",
        str(raw_path),
        "-vn",
        "-acodec",
        "libmp3lame",
        "-ab",
        "192k",
        "-ar",
        "44100",
        str(out_path),
    ]
    subprocess.run(cmd, capture_output=True, text=True, check=True, timeout=60)
    dur = probe_audio_duration(out_path)
    entry = {
        "title": Path(original_name).stem,
        "artist": "Uploaded Track",
        "source": "upload",
        "duration": dur,
    }
    _save_catalog_entry(music_dir, out_name, entry)
    return {
        "id": out_name,
        "filename": out_name,
        **entry,
        "duration": round(dur, 2),
        "url": f"/media/music/{out_name}",
        "artwork": "",
    }


def _pick_audius_host(client: httpx.Client) -> str:
    try:
        resp = client.get("https://api.audius.co", timeout=6.0)
        resp.raise_for_status()
        hosts = resp.json().get("data") or []
        if hosts:
            return hosts[0].rstrip("/")
    except Exception:
        pass
    return "https://discoveryprovider.audius.co"


def search_online_phonk(query: str = "phonk", source: str = "all", limit: int = 12) -> list[dict[str, Any]]:
    """Search Audius and Internet Archive (no API key needed) for Phonk tracks."""
    q = (query or "phonk").strip()
    results: list[dict[str, Any]] = []

    with httpx.Client(headers={"User-Agent": USER_AGENT}, follow_redirects=True, timeout=10.0) as client:
        if source in ("all", "audius"):
            try:
                host = _pick_audius_host(client)
                r = client.get(
                    f"{host}/v1/tracks/search",
                    params={"query": q, "app_name": "AnimeShortsStudio"},
                )
                r.raise_for_status()
                for item in (r.json().get("data") or [])[:limit]:
                    tid = item.get("id")
                    if not tid:
                        continue
                    artwork = ""
                    art_obj = item.get("artwork") or {}
                    if isinstance(art_obj, dict):
                        artwork = art_obj.get("150x150") or art_obj.get("480x480") or ""
                    user_obj = item.get("user") or {}
                    results.append(
                        {
                            "id": f"audius_{tid}",
                            "provider": "audius",
                            "track_id": str(tid),
                            "title": item.get("title") or "Untitled Phonk",
                            "artist": user_obj.get("name") or user_obj.get("handle") or "Audius Artist",
                            "duration": round(float(item.get("duration") or 0), 1),
                            "genre": item.get("genre") or "Phonk",
                            "artwork": artwork,
                            "stream_url": f"{host}/v1/tracks/{tid}/stream?app_name=AnimeShortsStudio",
                            "downloadable": True,
                        }
                    )
            except Exception:
                pass

        if source in ("all", "archive"):
            try:
                arch_q = f'({q}) AND mediatype:audio'
                r = client.get(
                    "https://archive.org/advancedsearch.php",
                    params={
                        "q": arch_q,
                        "fl[]": ["identifier", "title", "creator"],
                        "rows": 6,
                        "output": "json",
                    },
                )
                r.raise_for_status()
                docs = ((r.json().get("response") or {}).get("docs")) or []
                for doc in docs[:5]:
                    ident = doc.get("identifier")
                    if not ident:
                        continue
                    meta_resp = client.get(f"https://archive.org/metadata/{ident}/files", timeout=6.0)
                    if meta_resp.status_code != 200:
                        continue
                    files = meta_resp.json().get("result") or []
                    mp3 = next(
                        (
                            f
                            for f in files
                            if str(f.get("name", "")).lower().endswith(".mp3")
                            and not str(f.get("name", "")).startswith("_")
                        ),
                        None,
                    )
                    if not mp3:
                        continue
                    fname = mp3["name"]
                    results.append(
                        {
                            "id": f"archive_{ident}",
                            "provider": "archive",
                            "track_id": ident,
                            "title": doc.get("title") or ident,
                            "artist": doc.get("creator") or "Internet Archive",
                            "duration": round(float(mp3.get("length") or 0), 1),
                            "genre": "Archive Audio",
                            "artwork": f"https://archive.org/services/img/{ident}",
                            "stream_url": f"https://archive.org/download/{ident}/{fname}",
                            "downloadable": True,
                        }
                    )
            except Exception:
                pass

    return results[:limit]


def download_online_track(
    stream_url: str,
    title: str,
    artist: str,
    provider: str,
    artwork: str,
    music_dir: Path,
) -> dict[str, Any]:
    """Download an online Phonk track into local storage and normalize to MP3."""
    music_dir.mkdir(parents=True, exist_ok=True)
    tmp_path = music_dir / f"_dl_{uuid.uuid4().hex[:8]}.audio"
    slug = _safe_slug(title)
    out_name = f"{slug}_{uuid.uuid4().hex[:6]}.mp3"
    out_path = music_dir / out_name

    with httpx.Client(headers={"User-Agent": USER_AGENT}, follow_redirects=True, timeout=45.0) as client:
        with client.stream("GET", stream_url) as resp:
            resp.raise_for_status()
            with tmp_path.open("wb") as fh:
                for chunk in resp.iter_bytes(chunk_size=65536):
                    fh.write(chunk)

    try:
        subprocess.run(
            [
                "ffmpeg",
                "-y",
                "-i",
                str(tmp_path),
                "-vn",
                "-acodec",
                "libmp3lame",
                "-ab",
                "192k",
                "-ar",
                "44100",
                str(out_path),
            ],
            capture_output=True,
            text=True,
            check=True,
            timeout=60,
        )
    finally:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)

    dur = probe_audio_duration(out_path)
    entry = {
        "title": title,
        "artist": artist,
        "source": provider,
        "duration": dur,
        "artwork": artwork,
    }
    _save_catalog_entry(music_dir, out_name, entry)
    return {
        "id": out_name,
        "filename": out_name,
        **entry,
        "duration": round(dur, 2),
        "url": f"/media/music/{out_name}",
    }


def generate_offline_phonk_beat(
    music_dir: Path,
    bpm: int = 136,
    duration: float = 16.0,
    style: str = "brazilian_montagem",
) -> dict[str, Any]:
    """Synthesize a hard 808 + Memphis cowbell Phonk beat locally with zero internet."""
    music_dir.mkdir(parents=True, exist_ok=True)
    sr = 44100
    n_samples = int(sr * duration)
    mix = np.zeros(n_samples, dtype=np.float32)

    step_sec = 60.0 / bpm / 4.0  # 16th note
    step_samples = int(step_sec * sr)
    total_steps = int(duration / step_sec)

    # Cowbell frequencies (classic 808 cowbell metallic ratio ~540 Hz & 800 Hz)
    notes_montagem = [0, -1, 0, 3, -1, 5, 0, -1, 7, -1, 5, 3, 0, -1, -2, -1]
    notes_drift = [0, -1, 0, 0, 3, -1, 5, -1, 7, 7, 5, 3, 2, -1, -2, -1]
    notes_dark_808 = [0, -1, -1, 0, -1, -1, 3, -1, 0, -1, -1, -2, -1, -1, 0, -1]
    if style == "heavy_808_dark":
        pattern = notes_dark_808
    elif style == "brazilian_montagem" or style == "fast_aura_152":
        pattern = notes_montagem
    else:
        pattern = notes_drift

    rng = np.random.default_rng(42)

    for step in range(total_steps):
        pos = step * step_samples
        if pos >= n_samples:
            break
        bar_step = step % 16

        # 1. Punchy distorted 808 Kick (heavier sub-bass decay for heavy_808_dark matching channel 66% bass DNA!)
        is_kick = bar_step in (0, 3, 6, 8, 12) or (style in ("brazilian_montagem", "fast_aura_152") and bar_step in (10, 14))
        if style == "heavy_808_dark":
            is_kick = bar_step in (0, 6, 8, 14)
        if is_kick:
            k_dur = 0.48 if style == "heavy_808_dark" else 0.28
            k_len = min(int(k_dur * sr), n_samples - pos)
            t = np.arange(k_len, dtype=np.float32) / sr
            base_f = 42.0 if style == "heavy_808_dark" else 48.0
            freq = base_f + 120.0 * np.exp(-t * 26.0)
            phase = 2.0 * np.pi * np.cumsum(freq) / sr
            decay = 4.6 if style == "heavy_808_dark" else 7.2
            kick = np.sin(phase) * np.exp(-t * decay)
            drive = 3.6 if style == "heavy_808_dark" else 2.9
            gain = 0.88 if style == "heavy_808_dark" else 0.74
            kick = np.tanh(kick * drive) * gain
            mix[pos : pos + k_len] += kick

        # Sub-bass sustain bed for heavy_808_dark (matches qySxJpPws7Y / Vrl7fLGC_5M 72-75% sub energy)
        if style == "heavy_808_dark" and bar_step == 0:
            sb_len = min(int(step_sec * 16 * sr), n_samples - pos)
            t_s = np.arange(sb_len, dtype=np.float32) / sr
            sub_tone = np.tanh(np.sin(2.0 * np.pi * 43.65 * t_s) * 2.1) * 0.34
            mix[pos : pos + sb_len] += sub_tone

        # 2. Snare / Clap on 4 and 12
        if bar_step in (4, 12):
            s_len = min(int(0.16 * sr), n_samples - pos)
            t = np.arange(s_len, dtype=np.float32) / sr
            noise = rng.normal(0.0, 1.0, s_len).astype(np.float32)
            body = np.sin(2.0 * np.pi * 195.0 * t) * np.exp(-t * 24.0)
            snare = (noise * np.exp(-t * 18.0) * 0.55 + body * 0.45) * 0.58
            mix[pos : pos + s_len] += snare

        # 3. Crisp Hi-Hat on every 2 steps (plus 16th rolls)
        if bar_step % 2 == 0 or bar_step in (7, 15):
            h_len = min(int(0.045 * sr), n_samples - pos)
            t = np.arange(h_len, dtype=np.float32) / sr
            noise = rng.normal(0.0, 1.0, h_len).astype(np.float32)
            # simple high-pass via first difference
            hp = np.diff(noise, prepend=0.0)
            hat = hp * np.exp(-t * 65.0) * 0.22
            mix[pos : pos + h_len] += hat

        # 4. Memphis Phonk Cowbell Lead
        semi = pattern[bar_step]
        if semi >= -3:
            c_len = min(int(0.20 * sr), n_samples - pos)
            t = np.arange(c_len, dtype=np.float32) / sr
            ratio = 2.0 ** (semi / 12.0)
            f1 = 540.0 * ratio
            f2 = 805.0 * ratio
            cow = (np.sign(np.sin(2 * np.pi * f1 * t)) * 0.55 + np.sign(np.sin(2 * np.pi * f2 * t)) * 0.45)
            env = np.exp(-t * 16.0)
            cow = np.tanh(cow * 1.4) * env * 0.34
            mix[pos : pos + c_len] += cow

    # Master limiter
    mix = np.tanh(mix * 1.25) * 0.88
    pcm = (np.clip(mix, -1.0, 1.0) * 32767.0).astype(np.int16)

    raw_wav = music_dir / f"_synth_{uuid.uuid4().hex[:6]}.wav"
    out_name = f"Phonk_Synth_{style}_{bpm}bpm_{uuid.uuid4().hex[:4]}.mp3"
    out_path = music_dir / out_name

    import wave

    with wave.open(str(raw_wav), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())

    try:
        subprocess.run(
            ["ffmpeg", "-y", "-i", str(raw_wav), "-acodec", "libmp3lame", "-ab", "192k", str(out_path)],
            capture_output=True,
            text=True,
            check=True,
            timeout=30,
        )
    finally:
        raw_wav.unlink(missing_ok=True)

    entry = {
        "title": f"Offline Phonk ({style.replace('_', ' ').title()}, {bpm} BPM)",
        "artist": "Local Phonk Synth",
        "source": "synth",
        "duration": duration,
    }
    _save_catalog_entry(music_dir, out_name, entry)
    return {
        "id": out_name,
        "filename": out_name,
        **entry,
        "duration": round(duration, 2),
        "url": f"/media/music/{out_name}",
        "artwork": "",
    }


def analyze_beats(audio_path: Path, start_sec: float = 0.0, duration_sec: float | None = None) -> dict[str, Any]:
    """Extract waveform, estimated BPM, beat timestamps, and heavy bass-drop timestamps (librosa MIR + SciPy fallback)."""
    try:
        from .ai_skills import analyze_beats_librosa

        lib_res = analyze_beats_librosa(audio_path, start_sec=start_sec, duration_sec=duration_sec)
        if lib_res and len(lib_res.get("beats", [])) >= 2:
            return lib_res
    except Exception:
        pass

    sr = 22050
    cmd = ["ffmpeg", "-v", "error"]
    if start_sec > 0:
        cmd.extend(["-ss", f"{start_sec:.3f}"])
    cmd.extend(["-i", str(audio_path)])
    if duration_sec and duration_sec > 0:
        cmd.extend(["-t", f"{duration_sec:.3f}"])
    cmd.extend(["-vn", "-ac", "1", "-ar", str(sr), "-f", "s16le", "pipe:1"])

    proc = subprocess.run(cmd, capture_output=True, check=True, timeout=30)
    samples = np.frombuffer(proc.stdout, dtype=np.int16).astype(np.float32) / 32768.0
    if len(samples) < sr // 2:
        return {
            "duration": 0.0,
            "bpm": 130,
            "beats": [],
            "strong_beats": [],
            "waveform": [0.1] * 100,
            "suggested_start": 0.0,
        }

    total_dur = len(samples) / sr

    # Sub-bass / kick envelope (25 - 165 Hz)
    sos = butter(3, [25.0, 165.0], btype="bandpass", fs=sr, output="sos")
    bass = sosfilt(sos, samples)
    hop = 220  # ~10ms resolution (100 Hz)
    n_frames = len(samples) // hop
    bass_env = np.sqrt(np.mean(bass[: n_frames * hop].reshape(n_frames, hop) ** 2, axis=1) + 1e-9)
    full_env = np.sqrt(np.mean(samples[: n_frames * hop].reshape(n_frames, hop) ** 2, axis=1) + 1e-9)

    # Onset flux (positive energy jump in bass + full)
    onset = np.maximum(0.0, np.diff(bass_env, prepend=bass_env[0])) * 0.7 + np.maximum(
        0.0, np.diff(full_env, prepend=full_env[0])
    ) * 0.3
    onset_norm = onset / (np.max(onset) + 1e-9)

    # Detect beats (min ~0.28s apart => max ~214 BPM)
    peaks, props = find_peaks(onset_norm, height=0.22, distance=28, prominence=0.12)
    beat_times = [round(float(p * hop / sr), 3) for p in peaks]

    # Strongest bass drops (for blackout flashes & shockwave rings)
    strong_peaks, _ = find_peaks(onset_norm, height=0.45, distance=55, prominence=0.22)
    strong_times = [round(float(p * hop / sr), 3) for p in strong_peaks]

    # Estimate BPM from inter-beat intervals
    bpm = 132
    if len(beat_times) >= 4:
        intervals = np.diff(beat_times)
        valid = intervals[(intervals >= 0.25) & (intervals <= 1.0)]
        if len(valid) > 0:
            med = float(np.median(valid))
            est = 60.0 / med
            while est < 95:
                est *= 2.0
            while est > 180:
                est /= 2.0
            bpm = int(round(est))

    # 120-bin waveform for UI scrubbing
    bins = 120
    bin_size = max(1, len(full_env) // bins)
    trimmed = full_env[: bins * bin_size].reshape(bins, bin_size)
    wf = np.max(trimmed, axis=1)
    wf_max = float(np.max(wf)) or 1.0
    waveform = [round(float(x / wf_max), 3) for x in wf]

    # Suggest highest-energy 12s window start
    suggested_start = 0.0
    if total_dur > 13.0:
        win = int(12.0 * (sr / hop))
        if win < len(bass_env):
            csum = np.cumsum(np.insert(bass_env, 0, 0.0))
            rolling = csum[win:] - csum[:-win]
            best_idx = int(np.argmax(rolling))
            suggested_start = round(float(best_idx * hop / sr), 1)

    return {
        "duration": round(total_dur, 2),
        "bpm": bpm,
        "beats": beat_times,
        "strong_beats": strong_times,
        "waveform": waveform,
        "suggested_start": suggested_start,
    }


def import_audio_from_url(url: str, music_dir: Path) -> dict[str, Any]:
    """Extract audio from a user-provided video/audio URL into local MP3 via yt-dlp."""
    music_dir.mkdir(parents=True, exist_ok=True)
    uid = uuid.uuid4().hex[:6]
    tmp_tpl = str(music_dir / f"_url_{uid}.%(ext)s")
    cmd = [
        "yt-dlp",
        "--no-playlist",
        "-f",
        "bestaudio/best",
        "-x",
        "--audio-format",
        "mp3",
        "--audio-quality",
        "192K",
        "--print-json",
        "-o",
        tmp_tpl,
        url.strip(),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, timeout=90)
    if res.returncode != 0:
        raise RuntimeError(f"Could not import URL audio: {res.stderr[-300:]}")
    title = f"Imported Track {uid}"
    artist = "URL Import"
    for line in reversed(res.stdout.splitlines()):
        line = line.strip()
        if line.startswith("{"):
            try:
                info = json.loads(line)
                title = (info.get("title") or title)[:70]
                artist = (info.get("uploader") or info.get("artist") or artist)[:40]
                break
            except Exception:
                pass
    mp3s = list(music_dir.glob(f"_url_{uid}.*"))
    if not mp3s:
        raise RuntimeError("Audio file was not created by yt-dlp.")
    src_mp3 = mp3s[0]
    slug = _safe_slug(title)
    out_name = f"{slug}_{uid}.mp3"
    out_path = music_dir / out_name
    if src_mp3.suffix.lower() == ".mp3":
        src_mp3.replace(out_path)
    else:
        subprocess.run(
            ["ffmpeg", "-y", "-i", str(src_mp3), "-acodec", "libmp3lame", "-ab", "192k", "-ar", "44100", str(out_path)],
            capture_output=True,
            check=True,
            timeout=60,
        )
        src_mp3.unlink(missing_ok=True)
    dur = probe_audio_duration(out_path)
    entry = {"title": title, "artist": artist, "source": "url", "duration": dur}
    _save_catalog_entry(music_dir, out_name, entry)
    return {
        "id": out_name,
        "filename": out_name,
        **entry,
        "duration": round(dur, 2),
        "url": f"/media/music/{out_name}",
        "artwork": "",
    }
