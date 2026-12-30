"""Multi-Model Local Ollama Editing Director — Vision Scout + Pro Vision Director + Quote Brain + Viral Title Writer."""

from __future__ import annotations

import base64
import json
import re
from pathlib import Path
from typing import Any

import cv2
import httpx
import numpy as np

OLLAMA_BASE = "http://127.0.0.1:11434"

# Priority chains for each specialized role (CPU-verified fastest + smartest!)
SCOUT_MODELS = ("moondream:latest", "moondream", "qwen3-vl:2b-instruct", "qwen3-vl:4b-instruct")
VISION_PRO_MODELS = ("qwen3-vl:2b-instruct", "gemma3:4b", "qwen3-vl:4b-instruct", "moondream:latest", "moondream")
QUOTE_MODELS = ("qwen2.5:3b", "qwen2.5:7b", "qwen3:8b")
WRITER_MODELS = ("qwen3:8b", "qwen2.5:7b", "qwen2.5:3b")


def list_ollama_models(timeout: float = 3.0) -> list[str]:
    """Return installed local Ollama model names, or [] if Ollama isn't running."""
    try:
        r = httpx.get(f"{OLLAMA_BASE}/api/tags", timeout=timeout)
        r.raise_for_status()
        return [str(m.get("name", "")) for m in (r.json().get("models") or []) if m.get("name")]
    except Exception:
        return []


def pick_role_model(role: str, installed: list[str] | None = None) -> str | None:
    """Pick the best available installed Ollama model for a given director role."""
    models = installed if installed is not None else list_ollama_models()
    if not models:
        return None
    chain = {
        "scout": SCOUT_MODELS,
        "vision": VISION_PRO_MODELS,
        "quote": QUOTE_MODELS,
        "writer": WRITER_MODELS,
    }.get(role, QUOTE_MODELS)
    low_map = {m.lower(): m for m in models}
    for cand in chain:
        if cand.lower() in low_map:
            return low_map[cand.lower()]
        # Prefix match fallback (e.g. "moondream" matches "moondream:v2")
        for lm, orig in low_map.items():
            if lm.startswith(cand.split(":")[0].lower()):
                return orig
    return models[0]


def get_director_status() -> dict[str, Any]:
    """Return live status of Ollama & assigned model for each editing role."""
    installed = list_ollama_models()
    return {
        "running": bool(installed),
        "installed": installed,
        "roles": {
            "vision_scout": pick_role_model("scout", installed),
            "vision_director": pick_role_model("vision", installed),
            "quote_brain": pick_role_model("quote", installed),
            "title_writer": pick_role_model("writer", installed),
        },
    }


def _encode_frame_b64(frame_bgr: np.ndarray, max_side: int = 512) -> str:
    h, w = frame_bgr.shape[:2]
    scale = min(1.0, float(max_side) / max(1, max(h, w)))
    sm = cv2.resize(frame_bgr, (max(32, int(w * scale)), max(32, int(h * scale))), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", sm, [cv2.IMWRITE_JPEG_QUALITY, 78])
    if not ok:
        return ""
    return base64.b64encode(buf.tobytes()).decode("ascii")


def _parse_json_obj(text: str) -> dict[str, Any] | None:
    """Safely extract first JSON object from an LLM response (handles markdown fences & Qwen thinking tags)."""
    cleaned = re.sub(r"<think>.*?</think>", "", text or "", flags=re.DOTALL).strip()
    m = re.search(r"\{.*\}", cleaned, flags=re.DOTALL)
    if not m:
        return None
    try:
        return json.loads(m.group(0))
    except Exception:
        return None


def _ollama_chat(
    model: str,
    prompt: str,
    images_b64: list[str] | None = None,
    timeout: float = 28.0,
    num_predict: int = 220,
    think: bool = False,
) -> str:
    msg: dict[str, Any] = {"role": "user", "content": prompt}
    if images_b64:
        msg["images"] = [im for im in images_b64 if im]
    payload: dict[str, Any] = {
        "model": model,
        "messages": [msg],
        "stream": False,
        "options": {
            "temperature": 0.25,
            "num_predict": num_predict,
        },
    }
    if not think:
        payload["think"] = False
    r = httpx.post(f"{OLLAMA_BASE}/api/chat", json=payload, timeout=timeout)
    r.raise_for_status()
    return str(((r.json().get("message") or {}).get("content")) or "")


def score_frame_with_vision_ai(
    frame_bgr: np.ndarray,
    category_label: str = "Anime",
    model_override: str | None = None,
    timeout: float = 24.0,
) -> dict[str, Any] | None:
    """Ask local Vision AI (qwen3-vl / moondream) to rate a candidate frame for viral Short quality."""
    model = model_override or pick_role_model("vision")
    if not model:
        return None
    b64 = _encode_frame_b64(frame_bgr, max_side=448)
    if not b64:
        return None

    prompt = (
        f"You are a pro YouTube Shorts editor for {category_label}. "
        "Rate this single frame for a viral 12s edit. Reply ONLY valid JSON with keys:\n"
        '{"score": 0-100, "emotion": 0-10, "aura": 0-10, "action": 0-10, '
        '"is_bad": true/false, "tag": "aura"|"emotion"|"combat"|"filler", "reason": "short 5 words"}\n'
        "Mark is_bad=true if frame is credits text, empty dark wall, blurry transition, or boring background."
    )
    try:
        raw = _ollama_chat(model, prompt, images_b64=[b64], timeout=timeout, num_predict=140)
        obj = _parse_json_obj(raw)
        if obj and "score" in obj:
            return {
                "score": float(np.clip(float(obj.get("score", 50)), 0, 100)),
                "emotion": float(np.clip(float(obj.get("emotion", 5)), 0, 10)),
                "aura": float(np.clip(float(obj.get("aura", 5)), 0, 10)),
                "action": float(np.clip(float(obj.get("action", 5)), 0, 10)),
                "is_bad": bool(obj.get("is_bad", False)),
                "tag": str(obj.get("tag", "aura")),
                "reason": str(obj.get("reason", ""))[:60],
                "model": model,
            }
        # Simple fallback parser for moondream free-text replies
        txt = raw.lower()
        bad = any(w in txt for w in ("credit", "text only", "empty", "dark wall", "blur", "black screen", "nothing"))
        good = sum(1 for w in ("face", "eye", "dramatic", "fight", "glow", "intense", "close", "cool", "hero", "emotion") if w in txt)
        return {
            "score": 25.0 if bad else min(95.0, 52.0 + good * 9.0),
            "emotion": min(10.0, 4.0 + good * 1.2),
            "aura": min(10.0, 4.0 + good * 1.2),
            "action": 5.0,
            "is_bad": bad,
            "tag": "filler" if bad else "aura",
            "reason": raw.strip()[:60],
            "model": model,
        }
    except Exception:
        return None


def rerank_clips_with_vision_director(
    video_path: Path,
    clips: list[tuple[Path, float, float]],
    category_label: str = "Anime",
    max_eval: int = 5,
) -> dict[str, Any]:
    """Use local Vision AI (qwen3-vl:2b-instruct / 4b) to inspect candidate clips, drop bad walls/credits,
    and re-rank best hook, emotional hold & aura climax shots!
    """
    installed = list_ollama_models()
    model = pick_role_model("vision", installed)
    if not model or not clips:
        return {"clips": clips, "used_model": None, "summary": []}

    # Inspect up to max_eval top clips (snappy CPU latency with warm qwen3-vl:2b!)
    scored_items: list[tuple[float, dict[str, Any], tuple[Path, float, float]]] = []
    cap_cache: dict[str, cv2.VideoCapture] = {}
    try:
        for idx, (cp, cs, ce) in enumerate(clips[:max_eval]):
            key = str(cp)
            if key not in cap_cache:
                cap_cache[key] = cv2.VideoCapture(key)
            cap = cap_cache[key]
            mid_t = (cs + ce) * 0.5
            cap.set(cv2.CAP_PROP_POS_MSEC, mid_t * 1000.0)
            ok, fr = cap.read()
            if not ok or fr is None:
                scored_items.append((50.0, {"score": 50, "is_bad": False, "tag": "fallback"}, (cp, cs, ce)))
                continue
            verdict = score_frame_with_vision_ai(fr, category_label=category_label, model_override=model, timeout=36.0)
            if verdict is None:
                scored_items.append((50.0, {"score": 50, "is_bad": False, "tag": "fallback"}, (cp, cs, ce)))
                continue
            # Strongly penalize walls/credits/blurry shots; boost Aura + Emotion!
            rank_sc = float(verdict["score"]) + float(verdict["emotion"]) * 2.2 + float(verdict["aura"]) * 2.5
            if verdict["is_bad"]:
                rank_sc -= 60.0
            scored_items.append((rank_sc, verdict, (cp, cs, ce)))
    finally:
        for cap in cap_cache.values():
            cap.release()

    # Keep non-bad clips sorted best-first, then append untouched tail clips
    good = [it for it in scored_items if not it[1].get("is_bad")]
    bad = [it for it in scored_items if it[1].get("is_bad")]
    good.sort(key=lambda x: x[0], reverse=True)
    reordered = [it[2] for it in good] + list(clips[max_eval:])
    # Safety fallback if Vision marked too many bad
    if len(reordered) < 4:
        scored_items.sort(key=lambda x: x[0], reverse=True)
        reordered = [it[2] for it in scored_items] + list(clips[max_eval:])

    summary = [
        {"t": round(it[2][1], 1), "score": it[1].get("score"), "tag": it[1].get("tag"), "bad": it[1].get("is_bad"), "reason": it[1].get("reason", "")}
        for it in (good + bad)[:6]
    ]
    return {"clips": reordered, "used_model": model, "summary": summary}


def pick_coldest_quote_with_llm(
    candidates: list[dict[str, Any]],
    category_label: str = "Anime",
) -> dict[str, Any] | None:
    """Use local Ollama LLM (qwen2.5:3b / qwen2.5:7b) to choose the COLDEST, most goosebumps dialogue quote!"""
    if not candidates:
        return None
    if len(candidates) == 1:
        return candidates[0]
    model = pick_role_model("quote")
    if not model:
        return candidates[0]

    lines = "\n".join(f'{i}: "{c["text"]}" ({c.get("duration", 3.0):.1f}s)' for i, c in enumerate(candidates))
    prompt = (
        f"You are editing a viral {category_label} YouTube Short (Dialogue -> Bass Drop -> Character Aura).\n"
        "Pick the SINGLE coldest, most emotional, dramatic, or badass quote that gives viewers goosebumps before a Phonk bass drop.\n"
        f"Candidates:\n{lines}\n"
        'Reply ONLY valid JSON: {"index": <number>, "reason": "short 5 words"}'
    )
    try:
        raw = _ollama_chat(model, prompt, timeout=18.0, num_predict=80)
        obj = _parse_json_obj(raw)
        if obj and "index" in obj:
            idx = int(obj["index"])
            if 0 <= idx < len(candidates):
                chosen = dict(candidates[idx])
                chosen["picked_by"] = model
                chosen["pick_reason"] = str(obj.get("reason", ""))[:60]
                return chosen
    except Exception:
        pass
    return candidates[0]


def write_viral_packaging_with_llm(
    category_label: str,
    style_label: str,
    quote_text: str = "",
    base_hashtags: str = "",
    song_label: str = "",
) -> dict[str, str] | None:
    """Use local Ollama Writer (qwen3:8b / qwen2.5:7b) to craft a high-CTR viral YouTube Shorts title & description!"""
    model = pick_role_model("writer")
    if not model:
        return None

    q_hint = f'Opening quote: "{quote_text}"\n' if quote_text else ""
    s_hint = f"Music: {song_label}\n" if song_label else ""
    prompt = (
        f"Write viral YouTube Shorts upload metadata for a {category_label} edit in style '{style_label}'.\n"
        f"{q_hint}{s_hint}"
        "Rules: title max 65 chars with 1-2 emojis & high curiosity/aura vibe (NO fake clickbait); "
        "hook_line = 1 punchy caption line for description; "
        "tags = 8 to 10 comma-separated lowercase SEO tags for YouTube Studio (no # symbol).\n"
        'Reply ONLY valid JSON: {"title": "...", "hook_line": "...", "tags": "tag1, tag2, tag3"}'
    )
    try:
        raw = _ollama_chat(model, prompt, timeout=22.0, num_predict=150)
        obj = _parse_json_obj(raw)
        if obj and obj.get("title"):
            title = str(obj["title"]).strip().strip('"')[:90]
            hook = str(obj.get("hook_line", "")).strip()
            tags_raw = obj.get("tags", "")
            if isinstance(tags_raw, list):
                tags = ", ".join(str(x).strip().lstrip("#") for x in tags_raw if str(x).strip())
            else:
                tags = ", ".join(x.strip().lstrip("#") for x in str(tags_raw).split(",") if x.strip())
            lines = [title]
            if hook:
                lines.extend(["", hook])
            if song_label:
                lines.append(f"Music: {song_label}")
            if base_hashtags:
                lines.extend(["", base_hashtags])
            return {
                "title": title,
                "hashtags": base_hashtags,
                "tags": tags,
                "description": "\n".join(lines),
                "writer_model": model,
            }
    except Exception:
        pass
    return None
