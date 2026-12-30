"""Viral 2025-2026 YouTube Shorts Typography Engine (Top Hook Titles + Active-Word Pill Kinetic Captions).

Styles modeled directly on top-performing viral Shorts & Ashu Plays winners:
  - Gaming (GTA 6, THE FINALS, ARC Raiders): Crisp White Rounded Hook Pill (O2wsoprJT0o 22K-view winner!)
  - Dark Aura / Story Anime (Solo Leveling, JJK, AOT): Dual-Font Editorial Stack (Bebas Neue + tracked kicker + glow bar)
  - Fire / Hype Shonen (Demon Slayer, Naruto, One Piece): Blazing Amber/Crimson Aura Headline
  - Bottom Captions: 2-3 word ALL-CAPS Anton kinetic beats with Submagic/Hormozi glowing active-word pill + spring pop!
"""

from __future__ import annotations

import hashlib
import random
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

FONTS_DIR = Path(__file__).resolve().parent.parent / "storage" / "fonts"


def _load_font(candidates: tuple[str, ...], size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for fp in candidates:
        try:
            return ImageFont.truetype(fp, size=size)
        except Exception:
            continue
    return ImageFont.load_default()


def _display_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    return _load_font((str(FONTS_DIR / "BebasNeue-Regular.ttf"), str(FONTS_DIR / "Anton-Regular.ttf"), "C:/Windows/Fonts/impact.ttf"), size)


def _anton_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    return _load_font((str(FONTS_DIR / "Anton-Regular.ttf"), str(FONTS_DIR / "Poppins-ExtraBold.ttf"), "C:/Windows/Fonts/impact.ttf"), size)


def _clean_sans(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    return _load_font((str(FONTS_DIR / "Poppins-ExtraBold.ttf"), "C:/Windows/Fonts/segoeuib.ttf", "C:/Windows/Fonts/arialbd.ttf"), size)


_HOOK_BANKS: dict[str, tuple[str, ...]] = {
    "dark_aura": (
        "WAIT FOR THE DROP",
        "PURE CHILLS",
        "HE REALIZED TOO LATE",
        "THAT ONE SCENE",
        "WATCH HIS EYES",
        "COLDEST MOMENT",
    ),
    "emotional": (
        "THIS HIT HARD",
        "WATCH HIS FACE",
        "WAIT FOR IT",
        "PURE GOOSEBUMPS",
        "SILENCE BEFORE STORM",
    ),
    "hype_combat": (
        "DON'T BLINK",
        "PURE AURA",
        "NO MERCY",
        "HE DIDN'T HESITATE",
        "INSANE MOMENT",
    ),
    "gaming": (
        "WAIT FOR THE CLUTCH",
        "NO WAY THAT HIT",
        "BRO WAS LOCKED IN",
        "WATCH TILL THE END",
        "PURE CHAOS",
    ),
}


def build_viral_top_hook(
    dialogue_text: str = "",
    category_label: str = "Anime",
    mood: str = "dark_aura",
    is_gaming: bool = False,
    seed_key: str = "",
) -> str:
    """Return a punchy 2-4 word scroll-stopper hook for the top band (zero emojis -> zero broken glyph boxes)."""
    # Try fast local Ollama hook writer when real dialogue exists
    txt = (dialogue_text or "").strip()
    if not is_gaming and len(txt.split()) >= 4:
        try:
            from .ollama_director import _ollama_chat, pick_role_model

            model = pick_role_model("quote")
            if model:
                prompt = (
                    f'Write ONE viral 2 to 4 word YouTube Shorts on-screen hook title for this {category_label} scene.\n'
                    f'Dialogue: "{txt[:140]}"\n'
                    'Rules: ONLY 2 to 4 words, ALL CAPS, NO emojis, NO quotes, NO hashtags, create curiosity/hype/emotion. '
                    'Never use awkward literal nouns like "PURE TANKS" or "TWO GUYS".\n'
                    'Good examples: WAIT FOR IT / PURE CHILLS / HE REALIZED / COLDEST MOMENT / NO MERCY / DON\'T BLINK / WATCH HIS EYES'
                )
                raw = _ollama_chat(model, prompt, timeout=6.5, num_predict=18).strip()
                cleaned = " ".join(w for w in raw.replace('"', "").replace("'", "").replace(".", "").split() if w.isascii() and w.isalnum())
                words = cleaned.upper().split()
                if 2 <= len(words) <= 4:
                    return " ".join(words)
        except Exception:
            pass

    bank_key = "gaming" if is_gaming else (mood if mood in _HOOK_BANKS else "dark_aura")
    bank = _HOOK_BANKS[bank_key]
    idx = int(hashlib.md5((seed_key or txt or category_label).encode("utf-8")).hexdigest(), 16) % len(bank) if (seed_key or txt) else random.randrange(len(bank))
    return bank[idx]


def _draw_tracked_text(draw: ImageDraw.ImageDraw, text: str, y: int, out_w: int, font: Any, fill: tuple[int, int, int, int], tracking: int = 8) -> int:
    chars = list(text)
    widths = [draw.textbbox((0, 0), ch, font=font)[2] for ch in chars]
    total_w = sum(widths) + tracking * max(0, len(chars) - 1)
    x = (out_w - total_w) // 2
    for ch, cw in zip(chars, widths):
        draw.text((x + 1, y + 2), ch, font=font, fill=(0, 0, 0, 210))
        draw.text((x, y), ch, font=font, fill=fill, stroke_width=2, stroke_fill=(6, 8, 14, 225))
        x += cw + tracking
    return total_w


_TITLE_CACHE: dict[tuple[str, str, str, bool, int], tuple[np.ndarray, np.ndarray]] = {}


def render_viral_top_title(
    hook_text: str,
    category_label: str,
    out_w: int,
    mood_palette: str = "steel_blue",
    is_gaming: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Render crisp viral Top Hook Title overlay (BGRA split into BGR + float alpha) for upper blurred band."""
    hook = (hook_text or "WAIT FOR IT").upper().strip()
    kicker = (category_label or "ANIME").upper().strip()
    key = (hook, kicker, mood_palette, is_gaming, out_w)
    if key in _TITLE_CACHE:
        return _TITLE_CACHE[key]

    ch = 260
    if is_gaming:
        # VIRAL WHITE ROUNDED HOOK PILL (exact winning formula of Ashu Plays' 22K-view GTA 5 Short!)
        canvas = Image.new("RGBA", (out_w, ch), (0, 0, 0, 0))
        d = ImageDraw.Draw(canvas)
        f_kick = _clean_sans(26)
        f_main = _clean_sans(52)
        bb = d.textbbox((0, 0), hook, font=f_main)
        tw, th = bb[2] - bb[0], bb[3] - bb[1]
        max_tw = int(out_w * 0.80)
        if tw > max_tw:
            f_main = _clean_sans(max(32, int(52 * max_tw / max(1, tw))))
            bb = d.textbbox((0, 0), hook, font=f_main)
            tw, th = bb[2] - bb[0], bb[3] - bb[1]

        px, py = 44, 24
        pw, ph = tw + px * 2, th + py * 2
        x0, y0 = (out_w - pw) // 2, 108

        # Soft floating shadow under white pill
        sh = Image.new("RGBA", (out_w, ch), (0, 0, 0, 0))
        ImageDraw.Draw(sh).rounded_rectangle((x0, y0 + 10, x0 + pw, y0 + ph + 10), radius=ph // 2, fill=(0, 0, 0, 175))
        canvas = Image.fromarray(cv2.GaussianBlur(np.array(sh), (0, 0), sigmaX=14.0, sigmaY=12.0), mode="RGBA")
        d = ImageDraw.Draw(canvas)

        # Tiny tracked game kicker above pill
        _draw_tracked_text(d, kicker, y0 - 44, out_w, f_kick, (255, 255, 255, 225), tracking=6)
        # Pure crisp white rounded capsule + deep slate bold headline
        d.rounded_rectangle((x0, y0, x0 + pw, y0 + ph), radius=ph // 2, fill=(255, 255, 255, 252))
        d.text((x0 + px, y0 + py - bb[1]), hook, font=f_main, fill=(15, 23, 42, 255))
    else:
        # DUAL-FONT CINEMA EDITORIAL HOOK (tracked kicker + HUGE glowing Bebas Neue title + thin neon accent bar!)
        acc_rgb = (255, 196, 61) if mood_palette == "warm_amber" else ((102, 224, 255) if mood_palette in ("steel_blue", "snow_ice") else (255, 209, 102))
        f_kick = _clean_sans(27)
        f_big = _display_font(112)
        tmp = ImageDraw.Draw(Image.new("RGBA", (10, 10)))
        bb = tmp.textbbox((0, 0), hook, font=f_big)
        tw, th = bb[2] - bb[0], bb[3] - bb[1]
        if tw > int(out_w * 0.86):
            f_big = _display_font(max(58, int(112 * (out_w * 0.86) / max(1, tw))))
            bb = tmp.textbbox((0, 0), hook, font=f_big)
            tw, th = bb[2] - bb[0], bb[3] - bb[1]

        tx = (out_w - tw) // 2
        ty = 96 - bb[1]

        # Ambient colored aura glow behind headline
        glow = Image.new("RGBA", (out_w, ch), (0, 0, 0, 0))
        gd = ImageDraw.Draw(glow)
        gd.text((tx, ty + 4), hook, font=f_big, fill=(*acc_rgb, 145), stroke_width=8, stroke_fill=(*acc_rgb, 120))
        glow_arr = cv2.GaussianBlur(np.array(glow), (0, 0), sigmaX=18.0, sigmaY=14.0)
        canvas = Image.fromarray(glow_arr, mode="RGBA")
        d = ImageDraw.Draw(canvas)

        # Kicker (wide tracked uppercase) + razor-crisp white headline + subtle glowing accent rule
        _draw_tracked_text(d, kicker, 46, out_w, f_kick, (*acc_rgb, 240), tracking=9)
        d.text((tx, ty + 5), hook, font=f_big, fill=(0, 0, 0, 220))
        d.text((tx, ty), hook, font=f_big, fill=(255, 255, 255, 255), stroke_width=3, stroke_fill=(8, 10, 16, 235))
        bar_w = min(210, max(96, int(tw * 0.34)))
        by = 96 + th + 20
        d.rounded_rectangle(((out_w - bar_w) // 2, by, (out_w + bar_w) // 2, by + 6), radius=3, fill=(*acc_rgb, 245))

    arr = np.array(canvas)
    val = (cv2.cvtColor(arr[..., :3], cv2.COLOR_RGB2BGR), arr[..., 3:4].astype(np.float32) / 255.0)
    if len(_TITLE_CACHE) > 24:
        _TITLE_CACHE.pop(next(iter(_TITLE_CACHE)), None)
    _TITLE_CACHE[key] = val
    return val


_CAP_CACHE: dict[tuple[str, int, int, str], tuple[np.ndarray, np.ndarray]] = {}


def render_viral_kinetic_caption(
    text: str,
    out_w: int,
    active_idx: int = -1,
    accent_rgb: tuple[int, int, int] = (255, 225, 77),
) -> tuple[np.ndarray, np.ndarray]:
    """2025-2026 Submagic/Hormozi style: ALL-CAPS Anton 2-3 words + glowing active-word pill highlight!"""
    up_txt = text.upper().strip()
    acc_key = f"{accent_rgb[0]}-{accent_rgb[1]}-{accent_rgb[2]}"
    key = (up_txt, out_w, active_idx, acc_key)
    if key in _CAP_CACHE:
        return _CAP_CACHE[key]

    base_sz = max(44, int(out_w * 0.078))  # ~84px bold Anton!
    font = _anton_font(base_sz)
    words = up_txt.split()[:4]
    if not words:
        return np.zeros((10, out_w, 3), dtype=np.uint8), np.zeros((10, out_w, 1), dtype=np.float32)

    pad_x, pad_y = 20, 10
    space_w = int(base_sz * 0.34)
    tmp = ImageDraw.Draw(Image.new("RGBA", (10, 10)))

    def _measure(f_use, px_i, sp_i):
        ws = []
        for wd in words:
            bb = tmp.textbbox((0, 0), wd, font=f_use)
            ws.append((bb[2] - bb[0], bb[3] - bb[1], bb[1]))
        tot = sum(w_i[0] for w_i in ws) + sp_i * max(0, len(words) - 1) + px_i * 2
        return ws, tot

    ws_info, tot_w = _measure(font, pad_x, space_w)
    max_w = int(out_w * 0.88)
    if tot_w > max_w:
        ratio = max_w / max(1, tot_w)
        base_sz = max(32, int(base_sz * ratio))
        font = _anton_font(base_sz)
        pad_x = max(12, int(pad_x * ratio))
        space_w = max(12, int(space_w * ratio))
        ws_info, tot_w = _measure(font, pad_x, space_w)

    ch = int(base_sz * 1.90)
    glow = Image.new("RGBA", (out_w, ch), (0, 0, 0, 0))
    gd = ImageDraw.Draw(glow)
    x = (out_w - (tot_w - pad_x * 2)) // 2
    mid_y = ch // 2

    # Soft glow pass (colored aura behind ONLY the active word pill!)
    pill_margin = 10 if active_idx >= 0 else 0
    gx = x - (pill_margin if active_idx > 0 else 0)
    for wi, (wd, (ww, wh, y_off)) in enumerate(zip(words, ws_info)):
        gy = mid_y - wh // 2 - y_off
        if wi == active_idx:
            if wi > 0:
                gx += pill_margin
            gd.rounded_rectangle((gx - pad_x, mid_y - wh // 2 - pad_y, gx + ww + pad_x, mid_y + wh // 2 + pad_y), radius=18, fill=(*accent_rgb, 155))
            gx += ww + space_w + pill_margin
        else:
            gd.text((gx, gy + 5), wd, font=font, fill=(0, 0, 0, 215), stroke_width=8, stroke_fill=(0, 0, 0, 200))
            gx += ww + space_w
    canvas = Image.fromarray(cv2.GaussianBlur(np.array(glow), (0, 0), sigmaX=12.0, sigmaY=10.0), mode="RGBA")
    d = ImageDraw.Draw(canvas)

    # Crisp foreground pass: active word sits inside bold glowing accent pill with dark ink; rest pure white + heavy stroke!
    pill_margin = 10 if active_idx >= 0 else 0
    cx = x - (pill_margin if active_idx > 0 else 0)
    for wi, (wd, (ww, wh, y_off)) in enumerate(zip(words, ws_info)):
        wy = mid_y - wh // 2 - y_off
        if wi == active_idx:
            if wi > 0:
                cx += pill_margin
            d.rounded_rectangle((cx - pad_x, mid_y - wh // 2 - pad_y, cx + ww + pad_x, mid_y + wh // 2 + pad_y), radius=16, fill=(*accent_rgb, 255))
            d.text((cx, wy), wd, font=font, fill=(10, 14, 24, 255))
            cx += ww + space_w + pill_margin
        else:
            d.text((cx, wy + 5), wd, font=font, fill=(0, 0, 0, 235))
            d.text((cx, wy), wd, font=font, fill=(255, 255, 255, 255), stroke_width=6, stroke_fill=(6, 8, 14, 255))
            cx += ww + space_w

    arr = np.array(canvas)
    val = (cv2.cvtColor(arr[..., :3], cv2.COLOR_RGB2BGR), arr[..., 3:4].astype(np.float32) / 255.0)
    if len(_CAP_CACHE) > 90:
        _CAP_CACHE.pop(next(iter(_CAP_CACHE)), None)
    _CAP_CACHE[key] = val
    return val


def composite_with_pop(
    canvas_bgr: np.ndarray,
    ov_bgr: np.ndarray,
    ov_alpha: np.ndarray,
    center_y: int,
    scale: float = 1.0,
    opacity: float = 1.0,
) -> np.ndarray:
    """Blend an overlay centered vertically at `center_y` with smooth spring scale & fade opacity."""
    if opacity <= 0.02:
        return canvas_bgr
    oh, ow = ov_bgr.shape[:2]
    ch, cw = canvas_bgr.shape[:2]
    s = max(0.70, min(1.20, float(scale)))
    if abs(s - 1.0) > 0.015:
        nw, nh = max(2, int(round(ow * s))), max(2, int(round(oh * s)))
        bgr_s = cv2.resize(ov_bgr, (nw, nh), interpolation=cv2.INTER_LINEAR)
        a_s = cv2.resize(ov_alpha, (nw, nh), interpolation=cv2.INTER_LINEAR)
        if a_s.ndim == 2:
            a_s = a_s[:, :, None]
        # Center-crop/pad horizontally to canvas width
        if nw > cw:
            x0 = (nw - cw) // 2
            bgr_s, a_s = bgr_s[:, x0 : x0 + cw], a_s[:, x0 : x0 + cw]
            nw = cw
        dx0 = (cw - nw) // 2
    else:
        bgr_s, a_s, dx0, nw, nh = ov_bgr, ov_alpha, max(0, (cw - ow) // 2), min(ow, cw), oh

    y0 = max(0, center_y - nh // 2)
    y1 = min(ch, y0 + nh)
    if y1 <= y0:
        return canvas_bgr
    sh = y1 - y0
    roi = canvas_bgr[y0:y1, dx0 : dx0 + nw].astype(np.float32)
    al = a_s[:sh, :nw] * float(np.clip(opacity, 0.0, 1.0))
    canvas_bgr[y0:y1, dx0 : dx0 + nw] = np.clip(roi * (1.0 - al) + bgr_s[:sh, :nw].astype(np.float32) * al, 0, 255).astype(np.uint8)
    return canvas_bgr
