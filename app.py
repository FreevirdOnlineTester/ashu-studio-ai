"""Lean, robust FastAPI backend for Ashu Studio AI — Auto Shorts Director (100% Local)."""

from __future__ import annotations

import importlib.metadata as importlib_md
import json
import os
import re
import shutil
import socket
import subprocess
import threading
import time
import uuid
import webbrowser
import zipfile
from pathlib import Path
from typing import Any

import cv2
import uvicorn
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from starlette.background import BackgroundTask

from engine.ai_skills import (
    find_best_dialogue_moment_whisper,
    get_installed_ai_skills,
    smart_pick_phonk_track,
)
from engine.anime_upscaler import is_upscaler_ready
from engine.moment_analyzer import analyze_best_viral_moments
from engine.ollama_director import (
    get_director_status,
    rerank_clips_with_vision_director,
    write_viral_packaging_with_llm,
)
from engine.phonk_library import VIDEO_EXTS, generate_offline_phonk_beat, list_local_tracks
from engine.presets import PRESETS, merge_effects, suggest_youtube_metadata
from engine.pro_skills import (
    clear_used_scenes,
    is_vad_ready,
    pick_mood_matched_phonk_track,
)
from engine.renderer import extract_preview_frame, probe_video, render_short_video
from engine.smart_camera import is_anime_head_ready, is_person_detector_ready
from engine.story_editor import (
    choose_best_story_with_ai,
    fast_swap_phonk_audio,
    find_top_story_windows,
    get_active_whisper_name,
    render_story_arc_short,
)
from engine.voice_hooks import build_ai_voice_hook
from engine.vocal_iso import is_vocal_iso_ready
from engine.social_publisher import (
    build_instagram_caption,
    connect_youtube_oauth,
    disconnect_social,
    get_social_status,
    publish_instagram_reel,
    save_instagram_config,
    save_youtube_client_secret,
    upload_youtube_short,
)

# ---------------------------------------------------------------------------
# Paths & App Setup
# ---------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent
STATIC_DIR = BASE_DIR / "static"
STORAGE_DIR = BASE_DIR / "storage"
UPLOADS_DIR = STORAGE_DIR / "uploads"
MUSIC_DIR = STORAGE_DIR / "music"
MUSIC_SAFE_DIR = STORAGE_DIR / "music_safe"
RENDERS_DIR = STORAGE_DIR / "renders"
PREVIEWS_DIR = STORAGE_DIR / "previews"
for _d in (STATIC_DIR, UPLOADS_DIR, MUSIC_DIR, MUSIC_SAFE_DIR, RENDERS_DIR, PREVIEWS_DIR):
    _d.mkdir(parents=True, exist_ok=True)

VIDEO_CATALOG_PATH = UPLOADS_DIR / "_videos.json"
MOMENT_CACHE_PATH = PREVIEWS_DIR / "_moments_cache.json"
USED_SCENES_PATH = PREVIEWS_DIR / "_used_scenes.json"
JOBS_STATE_PATH = PREVIEWS_DIR / "_jobs.json"
PERF_FEEDBACK_PATH = PREVIEWS_DIR / "_channel_perf.json"
RENDERS_META_PATH = RENDERS_DIR / "_renders_meta.json"
SFX_DIR = STORAGE_DIR / "sfx"
MAX_JOBS_KEEP = 30

RENDER_LOCK = threading.Lock()
CACHE_LOCK = threading.Lock()
RENDER_JOBS: dict[str, dict[str, Any]] = {}
CANCEL_EVENTS: dict[str, threading.Event] = {}

app = FastAPI(title="Ashu Studio AI — Auto Shorts Director", version="2.0.0")


@app.middleware("http")
async def _no_cache_ui(request, call_next):
    resp = await call_next(request)
    if request.url.path == "/" or request.url.path.startswith("/static/"):
        resp.headers["Cache-Control"] = "no-store, no-cache, must-revalidate, max-age=0"
    return resp


app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")
app.mount("/media/uploads", StaticFiles(directory=str(UPLOADS_DIR)), name="uploads")
app.mount("/media/music", StaticFiles(directory=str(MUSIC_DIR)), name="music")
app.mount("/media/renders", StaticFiles(directory=str(RENDERS_DIR)), name="renders")
app.mount("/media/previews", StaticFiles(directory=str(PREVIEWS_DIR)), name="previews")

# ---------------------------------------------------------------------------
# Channel-DNA Category Recipes (Anime + Gaming)
# ---------------------------------------------------------------------------
CATEGORY_RECIPES: dict[str, dict[str, Any]] = {
    "demon_slayer":    {"label": "Demon Slayer",    "emoji": "🔥", "group": "anime",  "presets": ["tanjiro_4k_burst", "demon_slayer_mix", "darkside_4k_amv"],   "synth": "fast_aura_152",      "bpm": 152, "dur": 12.0, "mode": "viral_mix",   "tip": "4K Warm-Red · 0.42s cuts · 18 subs"},
    "jjk":             {"label": "Jujutsu Kaisen",  "emoji": "👁️", "group": "anime",  "presets": ["gojo_manga_morph", "jjk_solarized", "hollow_purple"],      "synth": "heavy_808_dark",     "bpm": 112, "dur": 11.0, "mode": "aura_only",   "tip": "Anime → Manga Morph · 8 subs"},
    "naruto":          {"label": "Naruto",          "emoji": "🍥", "group": "anime",  "presets": ["demon_slayer_mix", "tanjiro_4k_burst", "berserk_crimson"], "synth": "brazilian_montagem", "bpm": 132, "dur": 12.0, "mode": "viral_mix",   "tip": "High-share AMV · 4 shares"},
    "aot":             {"label": "Attack on Titan", "emoji": "⚔️", "group": "anime",  "presets": ["aot_quote_drop", "berserk_crimson", "gojo_manga_morph"],   "synth": "heavy_808_dark",     "bpm": 108, "dur": 12.0, "mode": "combat_peak", "tip": "Neon quote → drop · 124% ret"},
    "solo_leveling":   {"label": "Solo Leveling",   "emoji": "👑", "group": "anime",  "presets": ["shadow_monarch", "gojo_manga_morph", "tanjiro_4k_burst"],  "synth": "heavy_808_dark",     "bpm": 112, "dur": 12.0, "mode": "viral_mix",   "tip": "HDR Cinema Depth + zero repeats"},
    "blue_lock":       {"label": "Blue Lock",       "emoji": "⚽", "group": "anime",  "presets": ["ultra_aura", "tanjiro_4k_burst", "tuca_donka_hakari"],       "synth": "fast_aura_152",      "bpm": 152, "dur": 12.0, "mode": "combat_peak", "tip": "Eye-zoom hype cuts"},
    "one_piece":       {"label": "One Piece",       "emoji": "🏴‍☠️", "group": "anime",  "presets": ["darkside_4k_amv", "tuca_donka_hakari", "tanjiro_4k_burst"],"synth": "brazilian_montagem", "bpm": 132, "dur": 12.0, "mode": "viral_mix",   "tip": "Amber 4K glow + saber drops"},
    "black_clover":    {"label": "Black Clover",    "emoji": "🍀", "group": "anime",  "presets": ["dark_phonk_crt", "gojo_manga_morph", "berserk_crimson"],   "synth": "heavy_808_dark",     "bpm": 128, "dur": 11.0, "mode": "combat_peak", "tip": "Dark crimson CRT + speed lines"},
    "general":         {"label": "Other Anime",     "emoji": "✨", "group": "anime",  "presets": ["tanjiro_4k_burst", "gojo_manga_morph", "shadow_monarch"],  "synth": "fast_aura_152",      "bpm": 136, "dur": 12.0, "mode": "viral_mix",   "tip": "Universal winning anime mix"},
    "gta6":            {"label": "GTA 6",           "emoji": "🚗", "group": "gaming", "presets": ["gta_viral_hook", "vice_neon", "clean_4k_cc"],              "synth": "brazilian_montagem", "bpm": 132, "dur": 13.0, "mode": "combat_peak", "tip": "White pill hook + 22K formula"},
    "the_finals":      {"label": "THE FINALS",      "emoji": "💥", "group": "gaming", "presets": ["clean_4k_cc", "dark_phonk_crt", "gta_viral_hook"],         "synth": "fast_aura_152",      "bpm": 138, "dur": 12.0, "mode": "combat_peak", "tip": "Crisp 4K clutch & destruction"},
    "arc_raiders":     {"label": "ARC Raiders",     "emoji": "🤖", "group": "gaming", "presets": ["shadow_monarch", "vice_neon", "clean_4k_cc"],              "synth": "heavy_808_dark",     "bpm": 128, "dur": 12.0, "mode": "combat_peak", "tip": "Sci-fi cobalt aura + 808 drop"},
    "other_gaming":    {"label": "Other Games",     "emoji": "🎮", "group": "gaming", "presets": ["clean_4k_cc", "gta_viral_hook", "dark_phonk_crt"],         "synth": "brazilian_montagem", "bpm": 132, "dur": 12.0, "mode": "combat_peak", "tip": "Pro gaming montage · 4K cuts"},
}

GAMING_IDS = {k for k, v in CATEGORY_RECIPES.items() if v["group"] == "gaming"}


# ---------------------------------------------------------------------------
# Safe JSON / File Helpers
# ---------------------------------------------------------------------------
def _read_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}


def _write_json(path: Path, data: dict[str, Any]) -> None:
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2), encoding="utf-8")
    tmp.replace(path)


def _safe_filename(name: str) -> str:
    stem = re.sub(r"[^a-zA-Z0-9._-]+", "_", Path(name).stem).strip("_")[:56] or "clip"
    return f"{stem}_{uuid.uuid4().hex[:6]}{Path(name).suffix.lower() or '.mp4'}"


def _resolve_in(folder: Path, filename: str) -> Path:
    target = (folder / Path(filename).name).resolve()
    if target.parent != folder.resolve():
        raise HTTPException(status_code=400, detail="Invalid filename.")
    return target


def _write_video_thumb(video_path: Path, seek_sec: float = 1.0) -> str:
    thumb_path = PREVIEWS_DIR / f"{video_path.stem}.jpg"
    if thumb_path.exists():
        return f"/media/previews/{thumb_path.name}"
    try:
        frame = extract_preview_frame(video_path, seek_sec)
        h, w = frame.shape[:2]
        tw = 240
        cv2.imwrite(str(thumb_path), cv2.resize(frame, (tw, max(120, int(round(h * tw / max(1, w)))))))
        return f"/media/previews/{thumb_path.name}"
    except Exception:
        return ""


def _cached_moments(vp: Path, n_segments: int, highlight_mode: str) -> list[dict[str, Any]]:
    """Cache episode moment scans keyed by (name, size, mtime, mode) so re-edits skip full scanning!"""
    st = vp.stat()
    cache_key = f"{vp.name}|{st.st_size}|{int(st.st_mtime)}|{highlight_mode}"
    with CACHE_LOCK:
        cache = _read_json(MOMENT_CACHE_PATH)
        hit = cache.get(cache_key)
        if isinstance(hit, list) and len(hit) >= n_segments:
            return hit[:n_segments]

    found = analyze_best_viral_moments(vp, n_segments=n_segments, highlight_mode=highlight_mode)
    with CACHE_LOCK:
        cache = _read_json(MOMENT_CACHE_PATH)
        # Keep cache bounded (last 20 video scans)
        if len(cache) >= 20:
            oldest = next(iter(cache))
            cache.pop(oldest, None)
        cache[cache_key] = found
        _write_json(MOMENT_CACHE_PATH, cache)
    return found


def _prune_old_jobs() -> None:
    if len(RENDER_JOBS) <= MAX_JOBS_KEEP:
        return
    done_ids = [
        jid for jid, j in sorted(RENDER_JOBS.items(), key=lambda kv: kv[1].get("ts", 0))
        if j.get("status") in ("done", "error")
    ]
    for jid in done_ids[: len(RENDER_JOBS) - MAX_JOBS_KEEP]:
        RENDER_JOBS.pop(jid, None)


def _update_job(job_id: str, **fields: Any) -> None:
    with RENDER_LOCK:
        if job_id in RENDER_JOBS:
            RENDER_JOBS[job_id].update(fields)
            try:
                _write_json(JOBS_STATE_PATH, RENDER_JOBS)
            except Exception:
                pass


def _load_persisted_jobs() -> None:
    saved = _read_json(JOBS_STATE_PATH)
    if isinstance(saved, dict):
        for k, v in saved.items():
            if isinstance(v, dict):
                # Mark orphaned running jobs from a crashed/restarted server cleanly
                if v.get("status") == "running":
                    v["status"] = "error"
                    v["error"] = "Server restarted before job finished."
                RENDER_JOBS[k] = v


_load_persisted_jobs()


def _get_live_tech_versions() -> dict[str, str]:
    out: dict[str, str] = {}
    for pkg in ("fastapi", "uvicorn", "pydantic", "httpx", "numpy", "scipy", "pillow", "onnxruntime", "faster-whisper", "librosa", "soundfile", "scenedetect", "yt-dlp", "edge-tts", "auto-editor"):
        try:
            out[pkg] = importlib_md.version(pkg)
        except Exception:
            out[pkg] = "—"
    try:
        out["opencv"] = cv2.__version__
    except Exception:
        out["opencv"] = "—"
    return out


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------
@app.get("/", response_model=None)
def index() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/api/categories")
def api_categories() -> dict[str, Any]:
    return {
        "categories": [
            {"id": k, "label": v["label"], "emoji": v["emoji"], "group": v["group"], "tip": v["tip"]}
            for k, v in CATEGORY_RECIPES.items()
        ]
    }


@app.get("/api/presets")
def api_presets() -> dict[str, Any]:
    return {"presets": list(PRESETS.values())}


@app.get("/api/ollama/status")
def api_ollama_status() -> dict[str, Any]:
    return get_director_status()


@app.get("/api/ai-status")
def api_ai_status() -> dict[str, Any]:
    tracks = list_local_tracks(MUSIC_DIR)
    bcache = _read_json(MUSIC_DIR / "_beat_cache.json")
    music_list = [
        {
            "title": t["title"],
            "filename": t["filename"],
            "duration": t["duration"],
            "bpm": (bcache.get(t["filename"]) or {}).get("bpm", 0),
            "drop_at": (bcache.get(t["filename"]) or {}).get("suggested_start", 0.0),
        }
        for t in tracks
    ]
    fonts_dir = STORAGE_DIR / "fonts"
    return {
        "skills": get_installed_ai_skills(),
        "music_tracks": len(tracks),
        "music_safe_tracks": len(list_local_tracks(MUSIC_SAFE_DIR)),
        "music_list": music_list,
        "models": [f.name for f in sorted((BASE_DIR / "models").glob("*.onnx"))],
        "upscaler_ready": is_upscaler_ready(),
        "person_detector_ready": is_person_detector_ready(),
        "anime_head_ready": is_anime_head_ready(),
        "vad_ready": is_vad_ready(),
        "vocal_iso_ready": is_vocal_iso_ready(),
        "auto_editor_ready": bool(shutil.which("auto-editor")),
        "whisper_model": get_active_whisper_name(),
        "sfx_count": len(list(SFX_DIR.glob("*.wav"))) if SFX_DIR.exists() else 0,
        "sfx_list": sorted(f.name for f in SFX_DIR.glob("*.wav")) if SFX_DIR.exists() else [],
        "fonts_list": sorted(f.name for f in fonts_dir.glob("*.ttf")) if fonts_dir.exists() else [],
        "tech_versions": _get_live_tech_versions(),
        "ollama": get_director_status(),
    }


@app.post("/api/memory/reset")
def api_reset_memory() -> dict[str, Any]:
    clear_used_scenes(USED_SCENES_PATH)
    return {"ok": True}


@app.get("/api/videos")
def api_list_videos() -> dict[str, Any]:
    cat = _read_json(VIDEO_CATALOG_PATH)
    dirty = False
    items = []
    for f in sorted(UPLOADS_DIR.iterdir(), key=lambda p: p.stat().st_mtime, reverse=True):
        if not f.is_file() or f.name.startswith("_") or f.suffix.lower() not in VIDEO_EXTS:
            continue
        info = cat.get(f.name)
        if not info:
            try:
                info = probe_video(f)
            except Exception:
                info = {"width": 1920, "height": 1080, "fps": 30, "duration": 0}
            cat[f.name] = info
            dirty = True
        items.append({"filename": f.name, "url": f"/media/uploads/{f.name}", "thumb_url": _write_video_thumb(f), **info})
    if dirty:
        _write_json(VIDEO_CATALOG_PATH, cat)
    return {"videos": items}


@app.post("/api/videos/upload")
async def api_upload_videos(files: list[UploadFile] = File(...)) -> dict[str, Any]:
    cat = _read_json(VIDEO_CATALOG_PATH)
    uploaded = []
    for file in files:
        ext = Path(file.filename or "clip.mp4").suffix.lower()
        if ext not in VIDEO_EXTS:
            raise HTTPException(status_code=400, detail=f"Unsupported video format: {ext}")
        fname = _safe_filename(file.filename or "clip.mp4")
        dest = UPLOADS_DIR / fname
        with dest.open("wb") as out:
            shutil.copyfileobj(file.file, out)
        info = probe_video(dest)
        cat[fname] = info
        thumb_url = _write_video_thumb(dest, min(1.5, max(0.2, info["duration"] * 0.2)))
        uploaded.append({"filename": fname, "url": f"/media/uploads/{fname}", "thumb_url": thumb_url, **info})
    _write_json(VIDEO_CATALOG_PATH, cat)
    return {"uploaded": uploaded}


class UrlVideoReq(BaseModel):
    url: str


@app.post("/api/videos/from-url")
def api_upload_from_url(req: UrlVideoReq) -> dict[str, Any]:
    """Download a YouTube/web video clip (max 15 min, <=1080p) via yt-dlp directly into uploads queue!"""
    raw_url = (req.url or "").strip()
    if not raw_url.startswith(("http://", "https://")):
        raise HTTPException(status_code=400, detail="Enter a valid http(s) video URL.")
    tag = uuid.uuid4().hex[:6]
    out_tpl = str(UPLOADS_DIR / f"ytclip_{tag}.%(ext)s")
    cmd = [
        "yt-dlp",
        "--match-filter", "duration <= 900",
        "--no-playlist",
        "-f", "bestvideo[height<=1080][ext=mp4]+bestaudio[ext=m4a]/mp4[height<=1080]/best[height<=1080]",
        "--merge-output-format", "mp4",
        "-o", out_tpl,
        raw_url,
    ]
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=180)
    except subprocess.TimeoutExpired:
        raise HTTPException(status_code=504, detail="URL download timed out (try a shorter clip).")
    matches = sorted(UPLOADS_DIR.glob(f"ytclip_{tag}.*"), key=lambda p: p.stat().st_mtime, reverse=True)
    if r.returncode != 0 or not matches:
        raise HTTPException(status_code=400, detail="Could not download URL (check link or ensure <= 15 min).")
    dest = matches[0]
    info = probe_video(dest)
    cat = _read_json(VIDEO_CATALOG_PATH)
    cat[dest.name] = info
    _write_json(VIDEO_CATALOG_PATH, cat)
    thumb_url = _write_video_thumb(dest, min(1.5, max(0.2, info["duration"] * 0.2)))
    return {"uploaded": [{"filename": dest.name, "url": f"/media/uploads/{dest.name}", "thumb_url": thumb_url, **info}]}


@app.delete("/api/videos/{filename}")
def api_delete_video(filename: str) -> dict[str, Any]:
    target = _resolve_in(UPLOADS_DIR, filename)
    if not target.exists():
        raise HTTPException(status_code=404, detail="Video not found")
    target.unlink(missing_ok=True)
    (PREVIEWS_DIR / f"{target.stem}.jpg").unlink(missing_ok=True)
    return {"ok": True}


@app.post("/api/videos/clear-all")
def api_clear_all_videos() -> dict[str, Any]:
    removed = 0
    for f in list(UPLOADS_DIR.iterdir()):
        if f.is_file() and not f.name.startswith("_") and f.suffix.lower() in VIDEO_EXTS:
            f.unlink(missing_ok=True)
            (PREVIEWS_DIR / f"{f.stem}.jpg").unlink(missing_ok=True)
            removed += 1
    _write_json(VIDEO_CATALOG_PATH, {})
    return {"removed": removed}


def _build_pinned_comment(cat_label: str, is_gaming: bool = False) -> str:
    if is_gaming:
        return f"Rate this {cat_label} play 1-10. Drop your best clutch below."
    return f"Rate this {cat_label} scene 1-10. Which anime episode next?"


def _ensure_viral_tags(yt_meta: dict[str, Any], cat_label: str, song_label: str = "", is_gaming: bool = False) -> dict[str, Any]:
    """Guarantee every Short has complete viral Title, Description, Hashtags, SEO Tags & Pinned Comment."""
    out = dict(yt_meta or {})
    hashtags = str(out.get("hashtags") or "").strip()
    if not hashtags:
        slug = re.sub(r"[^a-z0-9]", "", cat_label.lower())
        hashtags = f"#shorts #{slug} #{'gaming' if is_gaming else 'animeedit'} #phonk #viral"
        out["hashtags"] = hashtags
    if not str(out.get("tags") or "").strip():
        base_tags = [
            cat_label.lower(),
            f"{cat_label.lower()} edit",
            f"{cat_label.lower()} shorts",
            "phonk edit",
            "viral shorts",
            "4k edit",
            "youtube shorts",
            "gaming clutch" if is_gaming else "anime edit",
            "aura edit",
        ]
        if song_label:
            base_tags.append(song_label.split("—")[0].strip().lower())
        seen: set[str] = set()
        uniq = []
        for t in base_tags:
            if t and t not in seen:
                seen.add(t)
                uniq.append(t)
        out["tags"] = ", ".join(uniq[:10])
    if not str(out.get("description") or "").strip():
        title = str(out.get("title") or f"{cat_label} Edit")
        out["description"] = f"{title}\n\n" + (f"Music: {song_label}\n" if song_label else "") + f"\n{hashtags}"
    if not str(out.get("pinned_comment") or "").strip():
        out["pinned_comment"] = _build_pinned_comment(cat_label, is_gaming=is_gaming)
    if not str(out.get("instagram_caption") or "").strip():
        out["instagram_caption"] = build_instagram_caption(out, song_label=song_label, category=cat_label)
    return out


def _save_render_meta(filename: str, meta: dict[str, Any]) -> None:
    with CACHE_LOCK:
        data = _read_json(RENDERS_META_PATH)
        data[filename] = meta
        _write_json(RENDERS_META_PATH, data)


@app.get("/api/renders")
def api_list_renders() -> dict[str, Any]:
    meta_map = _read_json(RENDERS_META_PATH)
    perf_map = _read_json(PERF_FEEDBACK_PATH).get("items", {})
    files = []
    for f in sorted(RENDERS_DIR.iterdir(), key=lambda p: p.stat().st_mtime, reverse=True):
        if f.is_file() and f.suffix.lower() == ".mp4" and not f.name.endswith(".silent.mp4") and not f.name.endswith(".swap.mp4"):
            cov = RENDERS_DIR / f"{f.stem}_cover.jpg"
            srt = RENDERS_DIR / f"{f.stem}.srt"
            saved = meta_map.get(f.name) or {}
            files.append({
                "filename": f.name,
                "url": f"/media/renders/{f.name}",
                "cover_url": f"/media/renders/{cov.name}" if cov.exists() else "",
                "srt_url": f"/media/renders/{srt.name}" if srt.exists() else "",
                "srt_filename": srt.name if srt.exists() else "",
                "size_mb": round(f.stat().st_size / 1_048_576, 2),
                "youtube": saved.get("youtube"),
                "song_label": saved.get("song_label", ""),
                "song_filename": saved.get("song_filename", ""),
                "hook_title": saved.get("hook_title", ""),
                "category": saved.get("category", ""),
                "duration": saved.get("duration", 0),
                "bpm": saved.get("bpm", 0),
                "music_safe": bool(saved.get("music_safe", False)),
                "can_swap_song": bool(saved.get("source_video") and saved.get("drop_at")),
                "rating": (perf_map.get(f.name) or {}).get("rating", ""),
            })
    return {"renders": files}


class SwapSongReq(BaseModel):
    song_filename: str = ""  # empty = auto-pick next viral Phonk track!


@app.post("/api/renders/{filename}/swap-song")
def api_swap_render_song(filename: str, req: SwapSongReq) -> dict[str, Any]:
    """1-Click FAST Song Swap (~2s, -c:v copy, zero video re-encode!)."""
    target = _resolve_in(RENDERS_DIR, filename)
    if not target.exists():
        raise HTTPException(status_code=404, detail="Rendered file not found.")
    meta_map = _read_json(RENDERS_META_PATH)
    meta = dict(meta_map.get(target.name) or {})
    src_name = str(meta.get("source_video") or "")
    src_path = (UPLOADS_DIR / Path(src_name).name) if src_name else None
    if not src_path or not src_path.exists():
        raise HTTPException(status_code=400, detail="Original source video no longer in uploads queue.")

    all_tracks = list_local_tracks(MUSIC_DIR)
    if req.song_filename:
        chosen_track = next((t for t in all_tracks if t["filename"] == req.song_filename), None)
    else:
        excl = {str(meta.get("song_filename") or "")}
        chosen_track = pick_mood_matched_phonk_track(MUSIC_DIR, all_tracks, mood="hype_combat" if meta.get("is_gaming") else "dark_aura", target_bpm=128, exclude_filenames=excl)
    if not chosen_track:
        raise HTTPException(status_code=404, detail="No alternate Phonk track found.")

    bcache = _read_json(MUSIC_DIR / "_beat_cache.json")
    t_meta = bcache.get(chosen_track["filename"]) or {}
    ok = fast_swap_phonk_audio(
        rendered_mp4=target,
        source_video=src_path,
        new_audio_path=MUSIC_DIR / chosen_track["filename"],
        audio_start_sec=float(t_meta.get("suggested_start", 0.0) or 0.0),
        source_start=float(meta.get("source_start", 0.0) or 0.0),
        drop_off=float(meta.get("drop_at", 7.5) or 7.5),
        total_dur=float(meta.get("duration", 24.0) or 24.0),
        audio_idx=int(meta.get("audio_idx", 0) or 0),
        is_gaming=bool(meta.get("is_gaming", False)),
    )
    if not ok:
        raise HTTPException(status_code=500, detail="Fast song swap failed.")
    meta["song_filename"] = chosen_track["filename"]
    meta["song_label"] = chosen_track["title"]
    meta["bpm"] = int(t_meta.get("bpm", 128) or 128)
    _save_render_meta(target.name, meta)
    return {"ok": True, "song_label": chosen_track["title"], "song_filename": chosen_track["filename"], "bpm": meta["bpm"], "url": f"/media/renders/{target.name}?t={int(time.time())}"}


class FeedbackReq(BaseModel):
    filename: str
    rating: str  # "viral" | "avg"


@app.get("/api/social/status")
def api_social_status() -> dict[str, Any]:
    return get_social_status()


class IgConfigReq(BaseModel):
    ig_user_id: str = ""
    ig_access_token: str = ""
    ig_public_base_url: str = ""


@app.post("/api/social/instagram/config")
def api_social_ig_config(req: IgConfigReq) -> dict[str, Any]:
    return save_instagram_config(req.ig_user_id, req.ig_access_token, req.ig_public_base_url)


@app.post("/api/renders/open-folder")
def api_open_renders_folder() -> dict[str, Any]:
    """Open local renders folder in the OS file explorer for fast drag-and-drop upload."""
    RENDERS_DIR.mkdir(parents=True, exist_ok=True)
    try:
        if os.name == "nt":
            os.startfile(str(RENDERS_DIR))  # type: ignore[attr-defined]
        else:
            subprocess.Popen(["xdg-open", str(RENDERS_DIR)])
        return {"ok": True, "path": str(RENDERS_DIR)}
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Could not open folder: {exc}")


@app.post("/api/social/youtube/secret")
async def api_social_yt_secret(file: UploadFile = File(...)) -> dict[str, Any]:
    raw = await file.read()
    if len(raw) > 200_000:
        raise HTTPException(status_code=400, detail="File too large for OAuth JSON.")
    try:
        return save_youtube_client_secret(raw)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.post("/api/social/youtube/connect")
def api_social_yt_connect() -> dict[str, Any]:
    try:
        return connect_youtube_oauth()
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.post("/api/social/{platform}/disconnect")
def api_social_disconnect(platform: str) -> dict[str, Any]:
    if platform not in ("youtube", "instagram"):
        raise HTTPException(status_code=400, detail="Unknown platform")
    return disconnect_social(platform)


class SocialUploadReq(BaseModel):
    privacy: str = "private"


@app.post("/api/renders/{filename}/publish/youtube")
def api_publish_youtube(filename: str, req: SocialUploadReq) -> dict[str, Any]:
    target = _resolve_in(RENDERS_DIR, filename)
    if not target.exists():
        raise HTTPException(status_code=404, detail="Rendered video not found.")
    saved = _read_json(RENDERS_META_PATH).get(target.name) or {}
    yt = saved.get("youtube") or {}
    tags_list = [t.strip() for t in str(yt.get("tags") or "").split(",") if t.strip()]
    try:
        return upload_youtube_short(
            video_path=target,
            title=str(yt.get("title") or target.stem),
            description=str(yt.get("description") or ""),
            tags=tags_list,
            privacy=req.privacy,
            is_gaming=bool(saved.get("is_gaming", False)),
        )
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.post("/api/renders/{filename}/publish/instagram")
def api_publish_instagram(filename: str) -> dict[str, Any]:
    target = _resolve_in(RENDERS_DIR, filename)
    if not target.exists():
        raise HTTPException(status_code=404, detail="Rendered video not found.")
    saved = _read_json(RENDERS_META_PATH).get(target.name) or {}
    yt = saved.get("youtube") or {}
    ig_cap = str(yt.get("instagram_caption") or build_instagram_caption(yt, saved.get("song_label", ""), saved.get("category", "Anime")))
    try:
        return publish_instagram_reel(target.name, ig_cap)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.post("/api/feedback")
def api_record_feedback(req: FeedbackReq) -> dict[str, Any]:
    """Channel Learning Loop: record winning hooks/songs/moods to bias future Auto-All picks!"""
    fn = Path(req.filename).name
    rating = "viral" if req.rating == "viral" else "avg"
    saved = _read_json(RENDERS_META_PATH).get(fn) or {}
    with CACHE_LOCK:
        perf = _read_json(PERF_FEEDBACK_PATH)
        items = dict(perf.get("items") or {})
        items[fn] = {
            "rating": rating,
            "song_filename": saved.get("song_filename", ""),
            "hook_title": saved.get("hook_title", ""),
            "category": saved.get("category", ""),
            "ts": int(time.time()),
        }
        perf["items"] = items
        _write_json(PERF_FEEDBACK_PATH, perf)
    return {"ok": True, "rating": rating}


@app.delete("/api/renders/{filename}")
def api_delete_render(filename: str) -> dict[str, Any]:
    target = _resolve_in(RENDERS_DIR, filename)
    if not target.exists():
        raise HTTPException(status_code=404, detail="Rendered file not found")
    target.unlink(missing_ok=True)
    (RENDERS_DIR / f"{target.stem}_cover.jpg").unlink(missing_ok=True)
    (RENDERS_DIR / f"{target.stem}.srt").unlink(missing_ok=True)
    (RENDERS_DIR / f"{target.stem}_timeline.json").unlink(missing_ok=True)
    with CACHE_LOCK:
        meta_map = _read_json(RENDERS_META_PATH)
        if meta_map.pop(target.name, None) is not None:
            _write_json(RENDERS_META_PATH, meta_map)
    return {"ok": True}


class ZipReq(BaseModel):
    filenames: list[str]


@app.post("/api/renders/zip")
def api_download_zip(req: ZipReq) -> FileResponse:
    valid = [p for fn in req.filenames if (p := _resolve_in(RENDERS_DIR, fn)).exists()]
    if not valid:
        raise HTTPException(status_code=404, detail="No rendered MP4 files found.")
    zip_name = f"ashu_shorts_pack_{uuid.uuid4().hex[:6]}.zip"
    zip_path = PREVIEWS_DIR / zip_name
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_STORED) as zf:
        for vp in valid:
            zf.write(vp, arcname=vp.name)
    return FileResponse(str(zip_path), media_type="application/zip", filename=zip_name, background=BackgroundTask(lambda: zip_path.unlink(missing_ok=True)))


class AutoEditReq(BaseModel):
    video_filenames: list[str]
    category: str = "demon_slayer"
    count: int = 0  # 0 = AUTO: generate ALL distinct high-quality viral Shorts!
    quality: str = "fast"
    edit_style: str = "story_arc"  # "story_arc" | "dialogue_aura" | "ai_hook_aura" | "phonk"
    audio_lang: str = "auto"  # "auto" | "en" | "hi" | "ja"


@app.post("/api/auto-edit")
def api_auto_edit(req: AutoEditReq) -> dict[str, Any]:
    vpaths = [p for fn in req.video_filenames if (p := _resolve_in(UPLOADS_DIR, fn)).exists()]
    if not vpaths:
        raise HTTPException(status_code=400, detail="Upload at least one video first.")

    cat_id = req.category if req.category in CATEGORY_RECIPES else "general"
    recipe = CATEGORY_RECIPES[cat_id]
    req_count = max(0, min(12, int(req.count or 0)))  # 0 = AUTO ALL!
    fps = 60 if req.quality == "ultra" else 30
    edit_style = req.edit_style if req.edit_style in ("story_arc", "dialogue_aura", "ai_hook_aura", "phonk") else "story_arc"

    job_id = f"auto_{uuid.uuid4().hex[:8]}"
    cancel_ev = threading.Event()
    CANCEL_EVENTS[job_id] = cancel_ev
    audio_lang = req.audio_lang if req.audio_lang in ("auto", "en", "hi", "ja") else "auto"
    with RENDER_LOCK:
        _prune_old_jobs()
        RENDER_JOBS[job_id] = {
            "job_id": job_id, "ts": time.time(), "status": "running", "percent": 3,
            "stage": f"AI scanning {len(vpaths)} video(s) for {recipe['label']}...",
            "results": [], "result": None, "error": None,
        }

    def _run() -> None:
        try:
            safe_tracks = list_local_tracks(MUSIC_SAFE_DIR)
            all_tracks = safe_tracks if safe_tracks else list_local_tracks(MUSIC_DIR)
            music_root = MUSIC_SAFE_DIR if safe_tracks else MUSIC_DIR
            using_safe_music = bool(safe_tracks)
            used_songs: set[str] = set()
            used_hooks: set[str] = set()
            # Pull favorite "viral" songs from feedback loop to prioritize winning vibes!
            perf_items = (_read_json(PERF_FEEDBACK_PATH).get("items") or {}).values()
            winning_songs = [p.get("song_filename") for p in perf_items if p.get("rating") == "viral" and p.get("song_filename")]

            # NEW MASTER ENGINE: "story_arc" / "dialogue_aura" -> ONE contiguous 18-26s scene
            # (Anime Story Arc OR Gaming Auto-Climax + Silero VAD + Never-Repeat Memory + 7-SFX + Cover JPG!)
            if edit_style in ("story_arc", "dialogue_aura"):
                is_gaming_cat = cat_id in GAMING_IDS
                mood_map = {"demon_slayer": "warm_amber", "naruto": "warm_amber", "one_piece": "warm_amber", "blue_lock": "snow_ice", "aot": "steel_blue"}
                mood = mood_map.get(cat_id, "steel_blue")
                outputs_s: list[dict[str, Any]] = []
                all_windows: list[tuple[Path, dict[str, Any]]] = []
                per_vid_w = 10 if req_count == 0 else max(2, req_count + 2)
                for idx_v, vp in enumerate(vpaths):
                    def _pcb(p: int, msg: str) -> None:
                        _update_job(job_id, percent=max(3, min(22, p)), stage=f"[{idx_v + 1}/{len(vpaths)}] {msg}")
                    for w in find_top_story_windows(vp, window_sec=20.0 if is_gaming_cat else 24.0, top_k=per_vid_w, is_gaming=is_gaming_cat, used_mem_path=USED_SCENES_PATH, progress_cb=_pcb):
                        all_windows.append((vp, w))
                all_windows.sort(key=lambda x: x[1]["score"], reverse=True)

                if req_count == 0 and all_windows:
                    # AUTO-ALL: keep every genuinely strong, non-overlapping viral scene (score >= 62% of #1 peak, max 12)!
                    top_sc = float(all_windows[0][1]["score"])
                    min_keep = top_sc * 0.62
                    strong_wins = [item for item in all_windows if float(item[1]["score"]) >= min_keep]
                    selected_wins = (strong_wins or all_windows[:1])[:12]
                else:
                    selected_wins = all_windows[: max(1, req_count)]

                target_total = len(selected_wins)
                _update_job(job_id, percent=23, stage=f"Auto-detected {target_total} viral Short{'s' if target_total > 1 else ''} — starting edit...")

                for i, (vp, w_cand) in enumerate(selected_wins):
                    if cancel_ev.is_set():
                        raise RuntimeError("Cancelled by user.")
                    # In AUTO-ALL mode, edit each distinct non-overlapping scene directly so we never merge two Shorts!
                    if req_count == 0:
                        chosen = choose_best_story_with_ai(
                            vp, [w_cand], category_label=recipe["label"], is_gaming=is_gaming_cat, prefer_lang=audio_lang,
                            progress_cb=lambda p, m, idx_s=i, tot=target_total: _update_job(job_id, percent=max(23, min(98, int((idx_s * 100 + p) / max(1, tot)))), stage=f"Short {idx_s + 1}/{tot} · {m}"),
                        )
                    else:
                        win_group = [w for p_w, w in all_windows if p_w == vp][i : i + 3] or [w_cand]
                        chosen = choose_best_story_with_ai(
                            vp, win_group, category_label=recipe["label"], is_gaming=is_gaming_cat, prefer_lang=audio_lang,
                            progress_cb=lambda p, m: _update_job(job_id, percent=max(16, min(26, p)), stage=m),
                        )
                    vibe_mood = str(chosen.get("detected_mood") or ("hype_combat" if is_gaming_cat else "dark_aura"))
                    # Feedback Loop: give first Short a proven winning song when available & unused
                    picked = None
                    if i == 0 and winning_songs:
                        picked = next((t for t in all_tracks if t["filename"] in winning_songs and t["filename"] not in used_songs), None)
                        if picked:
                            bc = _read_json(music_root / "_beat_cache.json").get(picked["filename"]) or {}
                            picked = {**picked, "_suggested_start": float(bc.get("suggested_start", 0.0) or 0.0)}
                    if not picked:
                        picked = pick_mood_matched_phonk_track(music_root, all_tracks, mood=vibe_mood, target_bpm=recipe["bpm"], exclude_filenames=used_songs)
                    if picked:
                        cur_audio, cur_title, cur_fn, a_start = music_root / picked["filename"], picked["title"], picked["filename"], float(picked.get("_suggested_start", 0.0) or 0.0)
                        used_songs.add(picked["filename"])
                    else:
                        synth = generate_offline_phonk_beat(MUSIC_DIR, bpm=recipe["bpm"], duration=30.0, style=recipe["synth"])
                        cur_audio, cur_title, cur_fn, a_start = MUSIC_DIR / synth["filename"], synth["title"], synth["filename"], 0.0

                    out_name = f"{'clutch' if is_gaming_cat else 'story'}_{cat_id}_{i + 1}_{uuid.uuid4().hex[:6]}.mp4"
                    out_path = RENDERS_DIR / out_name
                    res = render_story_arc_short(
                        video_path=vp, audio_path=cur_audio, audio_start_sec=a_start,
                        story=chosen, out_path=out_path, mood=mood, fps=fps,
                        is_gaming=is_gaming_cat, category_label=recipe["label"],
                        used_mem_path=USED_SCENES_PATH, exclude_hooks=used_hooks, cancel_event=cancel_ev,
                        progress_cb=lambda p, m, idx_s=i, tot=target_total: _update_job(job_id, percent=max(24, min(98, int((idx_s * 100 + p) / max(1, tot)))), stage=f"Short {idx_s + 1}/{tot} · {m}"),
                    )
                    if res.get("hook_title"):
                        used_hooks.add(str(res["hook_title"]))
                    q_txt = (chosen.get("text") or "")[:90]
                    yt_meta = suggest_youtube_metadata(cat_id, recipe["presets"][0], cur_title)
                    llm_meta = write_viral_packaging_with_llm(recipe["label"], "Gaming Clutch → Phonk Drop" if is_gaming_cat else "Story Arc → Drop → Climax", q_txt, yt_meta.get("hashtags", ""), cur_title)
                    writer_m = ""
                    if llm_meta:
                        yt_meta, writer_m = llm_meta, llm_meta.get("writer_model", "")
                    yt_meta = _ensure_viral_tags(yt_meta, recipe["label"], cur_title, is_gaming=is_gaming_cat)
                    _save_render_meta(out_name, {
                        "youtube": yt_meta, "song_label": cur_title, "song_filename": cur_fn,
                        "hook_title": res.get("hook_title", ""), "category": recipe["label"],
                        "is_gaming": is_gaming_cat, "music_safe": using_safe_music,
                        "source_video": res.get("source_video", vp.name), "source_start": res.get("source_start", 0.0),
                        "drop_at": res.get("drop_at", 7.5), "duration": res.get("duration", 24.0),
                        "audio_idx": res.get("audio_idx", 0), "bpm": res.get("bpm", 0),
                    })
                    ai_tags = [x for x in (
                        f"Mood: {vibe_mood.replace('_', ' ')}",
                        f"{res.get('framing_split', '')}",
                        "Silero VAD + Whisper" if not is_gaming_cat else "Gaming Climax AI",
                        f"Title: {writer_m}" if writer_m else "",
                    ) if x]
                    outputs_s.append({
                        **res, "preset_id": "story_arc", "category": recipe["label"],
                        "style_label": f"{'Gaming Climax' if is_gaming_cat else 'Story Arc'} ({res.get('source_range', '')})",
                        "song_label": cur_title, "song_filename": cur_fn, "music_safe": using_safe_music,
                        "can_swap_song": True, "quote_label": q_txt, "ai_director": " · ".join(ai_tags),
                        "url": f"/media/renders/{out_name}", "youtube": yt_meta,
                    })
                    _update_job(job_id, results=list(outputs_s))

                _update_job(job_id, status="done", percent=100, stage=f"Done! {len(outputs_s)} fresh Short{'s' if len(outputs_s) > 1 else ''} ready.", result=outputs_s[0] if outputs_s else None)
                return

            per_vid = max(24, int(round(60 / len(vpaths)))) if req_count == 0 else max(18, int(round((req_count * 16) / len(vpaths))))

            # 1. Scan (cached per file+mtime!)
            pool: list[tuple[Path, float, float, float]] = []
            for idx_v, vp in enumerate(vpaths):
                _update_job(job_id, stage=f"AI scanning video {idx_v + 1}/{len(vpaths)}...", percent=6 + int(10 * idx_v / len(vpaths)))
                for m in _cached_moments(vp, per_vid, recipe["mode"]):
                    pool.append((vp, float(m["start"]), float(m["end"]), float(m["score"])))
            pool.sort(key=lambda x: x[3], reverse=True)
            if not pool:
                raise RuntimeError("No clear scenes detected in the uploaded video(s).")

            if req_count == 0:
                count = max(1, min(10, len(pool) // 8))
            else:
                count = req_count
            _update_job(job_id, percent=17, stage=f"Auto-detected {count} Short{'s' if count > 1 else ''} from {len(pool)} viral moments...")

            buckets: list[list[tuple[Path, float, float]]] = [[] for _ in range(count)]
            for idx_m, (mp, ms, me, _) in enumerate(pool):
                buckets[idx_m % count].append((mp, ms, me))

            bpm_rot = [recipe["bpm"], 112, 132, 152]
            synth_rot = [recipe["synth"], "heavy_808_dark", "brazilian_montagem", "fast_aura_152"]
            outputs: list[dict[str, Any]] = []

            for i in range(count):
                preset_id = recipe["presets"][i % len(recipe["presets"])]
                b_clips = buckets[i] or [(p, s, e) for p, s, e, _ in pool[:10]]
                b_paths = list({c[0] for c in b_clips})
                target_bpm = bpm_rot[i % len(bpm_rot)]

                # 2. Smart BPM-matched Phonk song
                picked = smart_pick_phonk_track(MUSIC_DIR, all_tracks, target_bpm=target_bpm, exclude_filenames=used_songs)
                if picked:
                    cur_audio, cur_title, audio_start = MUSIC_DIR / picked["filename"], picked["title"], float(picked.get("_suggested_start", 0.0) or 0.0)
                    used_songs.add(picked["filename"])
                else:
                    _update_job(job_id, stage=f"Generating {target_bpm} BPM Phonk beat for Short {i + 1}/{count}...")
                    synth = generate_offline_phonk_beat(MUSIC_DIR, bpm=target_bpm, duration=18.0, style=synth_rot[i % len(synth_rot)])
                    cur_audio, cur_title, audio_start = MUSIC_DIR / synth["filename"], synth["title"], 0.0

                # 3. Ollama Vision Director re-ranks scenes
                _update_job(job_id, stage=f"Ollama Vision AI reviewing scenes ({i + 1}/{count})...")
                vis = rerank_clips_with_vision_director(b_clips[0][0], b_clips, category_label=recipe["label"], max_eval=5)
                b_clips = vis["clips"]
                vision_m = vis.get("used_model") or ""

                # 4. Act-1 Hook / Dialogue (Whisper + Quote Brain OR edge-tts Neural Voice)
                overrides: dict[str, Any] = {
                    "fps": fps, "duration": 13.0 if edit_style != "phonk" else float(recipe["dur"]),
                    "bass_boost": True, "seamless_loop": True, "trim_subtitles": True,
                    "impact_text": "", "aura_counter": False, "kanji_stamp": "", "watermark_text": "",
                }
                quote_label, quote_m = "", ""
                ext_vo: Path | None = None

                if edit_style == "ai_hook_aura":
                    _update_job(job_id, stage=f"Generating AI voice hook ({i + 1}/{count})...")
                    vo = build_ai_voice_hook(recipe["label"], PREVIEWS_DIR, lang="hi" if cat_id in GAMING_IDS else "en")
                    if vo:
                        ext_vo, quote_label, quote_m = vo["audio_path"], vo["text"], "edge-tts"
                        overrides.update(pre_drop_sec=float(vo["duration"]), pre_drop_caption=vo["text"], pre_drop_words=vo["words"], pre_drop_word_by_word=True)
                elif edit_style == "dialogue_aura":
                    _update_job(job_id, stage=f"Whisper + Ollama finding coldest dialogue ({i + 1}/{count})...")
                    dlg = find_best_dialogue_moment_whisper(b_clips[0][0], [(float(c[1]), float(c[2])) for c in b_clips[:7]], target_dur=3.8, category_label=recipe["label"])
                    if dlg:
                        quote_label, quote_m = dlg["text"], str(dlg.get("picked_by") or "whisper")
                        b_clips = [(b_clips[0][0], float(dlg["start_sec"]), float(dlg["end_sec"]))] + [c for c in b_clips if abs(c[1] - dlg["start_sec"]) > 2.0]
                        overrides.update(pre_drop_sec=float(dlg["duration"]), pre_drop_caption=dlg["text"], pre_drop_words=dlg["words"], pre_drop_word_by_word=True, dialogue_audio_idx=int(dlg.get("audio_idx", 0)))
                    else:
                        overrides.update(pre_drop_sec=2.4, pre_drop_caption="", pre_drop_words=[], pre_drop_word_by_word=False)

                # 5. Render
                out_name = f"auto_{cat_id}_{i + 1}_{uuid.uuid4().hex[:6]}.mp4"
                out_path = RENDERS_DIR / out_name
                eff = merge_effects(preset_id, overrides)

                def _cb(pct: int, stage: str, idx_s: int = i) -> None:
                    overall = 16 + int(((idx_s * 100 + pct) / count) * 0.84)
                    _update_job(job_id, percent=max(5, min(99, overall)), stage=f"Editing {idx_s + 1}/{count} · {stage}")

                try:
                    res = render_short_video(
                        video_paths=b_paths, audio_path=cur_audio, audio_start_sec=audio_start,
                        effects=eff, out_path=out_path, progress_cb=_cb, custom_clips=b_clips, external_voice_path=ext_vo,
                    )
                finally:
                    if ext_vo is not None:
                        ext_vo.unlink(missing_ok=True)

                # 6. Viral Title & Packaging
                style_lbl = {"ai_hook_aura": "AI Voice Hook → Aura", "dialogue_aura": "Dialogue → Drop → Aura"}.get(edit_style, PRESETS[preset_id]["name"])
                yt_meta = suggest_youtube_metadata(cat_id, preset_id, cur_title)
                _update_job(job_id, stage=f"Ollama writing viral title ({i + 1}/{count})...")
                llm_meta = write_viral_packaging_with_llm(recipe["label"], style_lbl, quote_label, yt_meta.get("hashtags", ""), cur_title)
                writer_m = ""
                if llm_meta:
                    yt_meta, writer_m = llm_meta, llm_meta.get("writer_model", "")
                yt_meta = _ensure_viral_tags(yt_meta, recipe["label"], cur_title, is_gaming=(cat_id in GAMING_IDS))
                _save_render_meta(out_name, {"youtube": yt_meta, "song_label": cur_title, "hook_title": ""})

                ai_tags = [x for x in (f"Vision: {vision_m}" if vision_m else "", f"Quote: {quote_m}" if quote_m and quote_m != "whisper" else "", f"Title: {writer_m}" if writer_m else "") if x]
                outputs.append({
                    **res, "preset_id": preset_id, "style_label": style_lbl, "song_label": cur_title,
                    "quote_label": quote_label, "ai_director": " · ".join(ai_tags),
                    "url": f"/media/renders/{out_name}", "youtube": yt_meta,
                })
                _update_job(job_id, results=list(outputs))

            _update_job(job_id, status="done", percent=100, stage=f"Done! {len(outputs)} ready Short{'s' if len(outputs) > 1 else ''}.", result=outputs[0] if outputs else None)
        except Exception as exc:
            msg = str(exc)
            _update_job(job_id, status="cancelled" if "Cancelled by user" in msg else "error", error=msg)
        finally:
            CANCEL_EVENTS.pop(job_id, None)

    threading.Thread(target=_run, daemon=True).start()
    return {"job_id": job_id}


@app.post("/api/render/{job_id}/cancel")
def api_cancel_render(job_id: str) -> dict[str, Any]:
    ev = CANCEL_EVENTS.get(job_id)
    if ev:
        ev.set()
        _update_job(job_id, status="cancelled", stage="Stopping after current frame...")
        return {"ok": True}
    return {"ok": False, "detail": "Job not running."}


@app.get("/api/render/{job_id}")
def api_render_status(job_id: str) -> dict[str, Any]:
    with RENDER_LOCK:
        job = RENDER_JOBS.get(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Render job not found")
    return job


if __name__ == "__main__":
    host, port = "127.0.0.1", 8000
    url = f"http://{host}:{port}"
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        already_up = sock.connect_ex((host, port)) == 0
    if already_up:
        print(f"Ashu Studio AI already running at {url}")
        if not os.environ.get("ANIME_STUDIO_NO_BROWSER"):
            webbrowser.open(url)
    else:
        if not os.environ.get("ANIME_STUDIO_NO_BROWSER"):
            threading.Timer(1.2, lambda: webbrowser.open(url)).start()
        uvicorn.run(app, host=host, port=port, log_level="info")
