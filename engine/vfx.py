"""Frame-by-frame Anime Edit VFX engine (OpenCV + NumPy + Pillow) — Character-Preserving Viral AMV Quality."""

from __future__ import annotations

import math
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

from .cinema_depth import apply_adaptive_exposure_and_depth
from .face_detector import estimate_subject_center

# Pre-computed radial vignette, optic-warp grid & bounded text sprite caches (prevents memory growth!)
_VIGNETTE_CACHE: dict[tuple[int, int], np.ndarray] = {}
_OPTIC_BASE_CACHE: dict[tuple[int, int], tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
_TEXT_SPRITE_CACHE: dict[tuple[Any, ...], tuple[np.ndarray, np.ndarray]] = {}


def _cache_sprite(key: tuple[Any, ...], val: tuple[np.ndarray, np.ndarray], max_items: int = 80) -> tuple[np.ndarray, np.ndarray]:
    if len(_TEXT_SPRITE_CACHE) >= max_items:
        _TEXT_SPRITE_CACHE.pop(next(iter(_TEXT_SPRITE_CACHE)), None)
    _TEXT_SPRITE_CACHE[key] = val
    return val


def estimate_subject_x_ratio(frames: list[np.ndarray]) -> float:
    """Backward-compatible wrapper returning face-centered horizontal ratio (0.0..1.0)."""
    return estimate_subject_center(frames)[0]


def _blend_sprite(dst_bgr: np.ndarray, sprite_bgra: np.ndarray, alpha_f: np.ndarray, x: int, y: int) -> None:
    """In-place alpha blend a small BGRA sprite onto dst_bgr."""
    sh, sw = sprite_bgra.shape[:2]
    dh, dw = dst_bgr.shape[:2]
    x0, y0 = max(0, x), max(0, y)
    x1, y1 = min(dw, x + sw), min(dh, y + sh)
    if x1 <= x0 or y1 <= y0:
        return
    sx0, sy0 = x0 - x, y0 - y
    sx1, sy1 = sx0 + (x1 - x0), sy0 + (y1 - y0)
    roi = dst_bgr[y0:y1, x0:x1].astype(np.float32)
    fg = sprite_bgra[sy0:sy1, sx0:sx1, :3].astype(np.float32)
    a = alpha_f[sy0:sy1, sx0:sx1]
    dst_bgr[y0:y1, x0:x1] = np.clip(roi * (1.0 - a) + fg * a, 0, 255).astype(np.uint8)


def _pick_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for path in (
        "C:/Windows/Fonts/impact.ttf",
        "C:/Windows/Fonts/arialbd.ttf",
        "C:/Windows/Fonts/segoeuib.ttf",
    ):
        try:
            return ImageFont.truetype(path, size=size)
        except Exception:
            continue
    return ImageFont.load_default()


def _pick_kanji_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for path in (
        "C:/Windows/Fonts/YuGothB.ttc",
        "C:/Windows/Fonts/msgothic.ttc",
        "C:/Windows/Fonts/meiryob.ttc",
        "C:/Windows/Fonts/arialbd.ttf",
    ):
        try:
            return ImageFont.truetype(path, size=size)
        except Exception:
            continue
    return ImageFont.load_default()


def _pick_serif_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for path in (
        "C:/Windows/Fonts/timesbd.ttf",
        "C:/Windows/Fonts/georgiab.ttf",
        "C:/Windows/Fonts/impact.ttf",
        "C:/Windows/Fonts/arialbd.ttf",
    ):
        try:
            return ImageFont.truetype(path, size=size)
        except Exception:
            continue
    return ImageFont.load_default()


def _get_kinetic_caption_sprite(
    text: str,
    w: int,
    font_size: int,
    base_fill: tuple[int, int, int, int] = (250, 252, 255, 250),
    accent_fill: tuple[int, int, int, int] = (70, 235, 255, 255),
    stroke_fill: tuple[int, int, int, int] = (8, 10, 18, 255),
    stroke_w: int = 4,
    cache_tag: str = "kinetic",
) -> tuple[np.ndarray, np.ndarray]:
    """Render editorial serif/sans caption supporting *HIGHLIGHT* accent words with outer glow."""
    key = (cache_tag, text, w, font_size, base_fill, accent_fill, stroke_w)
    if key in _TEXT_SPRITE_CACHE:
        return _TEXT_SPRITE_CACHE[key]

    font = _pick_serif_font(font_size)
    tokens: list[tuple[str, bool]] = []
    parts = text.split("*")
    for idx_p, part in enumerate(parts):
        clean = part.strip()
        if not clean:
            continue
        is_hi = (idx_p % 2 == 1)
        for word in clean.split(" "):
            if word:
                tokens.append((word, is_hi))
    if not tokens:
        tokens = [(text, False)]

    tmp = ImageDraw.Draw(Image.new("RGBA", (10, 10)))
    space_w = int(font_size * 0.30)
    word_boxes: list[tuple[str, bool, int, int]] = []
    max_line_w = int(w * 0.88)
    lines: list[list[tuple[str, bool, int, int]]] = [[]]
    cur_w = 0
    for word, is_hi in tokens:
        bb = tmp.textbbox((0, 0), word, font=font)
        ww, wh = bb[2] - bb[0], bb[3] - bb[1]
        add_w = ww + (space_w if lines[-1] else 0)
        if lines[-1] and (cur_w + add_w) > max_line_w:
            lines.append([])
            cur_w = 0
            add_w = ww
        lines[-1].append((word, is_hi, ww, wh))
        cur_w += add_w

    line_h = int(font_size * 1.25)
    total_h = max(line_h, len(lines) * line_h) + 28
    canvas = Image.new("RGBA", (w, total_h), (0, 0, 0, 0))
    glow_layer = Image.new("RGBA", (w, total_h), (0, 0, 0, 0))
    dg = ImageDraw.Draw(glow_layer)
    dc = ImageDraw.Draw(canvas)

    y = 12
    for ln in lines:
        ln_w = sum(item[2] for item in ln) + space_w * max(0, len(ln) - 1)
        x = max(8, (w - ln_w) // 2)
        for word, is_hi, ww, _ in ln:
            fill = accent_fill if is_hi else base_fill
            if is_hi:
                dg.text((x, y), word, font=font, fill=accent_fill)
            dc.text((x, y), word, font=font, fill=fill, stroke_width=stroke_w, stroke_fill=stroke_fill)
            x += ww + space_w
        y += line_h

    glow_blur = glow_layer.filter(ImageFilter.GaussianBlur(radius=max(3, font_size // 7)))
    merged = Image.alpha_composite(glow_blur, canvas)
    arr = np.array(merged)
    bgr = cv2.cvtColor(arr[..., :3], cv2.COLOR_RGB2BGR)
    alpha = (arr[..., 3:4].astype(np.float32)) / 255.0
    return _cache_sprite(key, (bgr, alpha))


def _get_impact_sprite(text: str, style: str, w: int) -> tuple[np.ndarray, np.ndarray]:
    key = ("impact", text, style, w)
    if key in _TEXT_SPRITE_CACHE:
        return _TEXT_SPRITE_CACHE[key]
    font_sz = max(32, int(w * 0.145))
    font = _pick_font(font_sz)
    fill_col = (225, 45, 30, 240) if style == "fiery_3d" else (
        (65, 225, 255, 240) if style == "neon_cyan" else (248, 250, 252, 240)
    )
    tmp = ImageDraw.Draw(Image.new("RGBA", (10, 10)))
    bbox = tmp.textbbox((0, 0), text, font=font)
    tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
    pad = 40
    stamp = Image.new("RGBA", (tw + pad * 2, th + pad * 2), (0, 0, 0, 0))
    sdraw = ImageDraw.Draw(stamp)
    sdraw.text((pad + 5, pad + 7), text, font=font, fill=(10, 5, 5, 200))
    sdraw.text(
        (pad, pad),
        text,
        font=font,
        fill=fill_col,
        stroke_width=max(2, font_sz // 22),
        stroke_fill=(15, 8, 12, 255),
    )
    glow = stamp.filter(ImageFilter.GaussianBlur(radius=6))
    glow.alpha_composite(stamp)
    tilted = glow.rotate(8, resample=Image.Resampling.BICUBIC, expand=True)
    arr = np.array(tilted)
    bgr = cv2.cvtColor(arr[..., :3], cv2.COLOR_RGB2BGR)
    alpha = (arr[..., 3:4].astype(np.float32)) / 255.0
    return _cache_sprite(key, (bgr, alpha))


def _get_kanji_sprite(kanji: str, w: int) -> tuple[np.ndarray, np.ndarray]:
    key = ("kanji", kanji, w)
    if key in _TEXT_SPRITE_CACHE:
        return _TEXT_SPRITE_CACHE[key]
    step = max(22, int(w * 0.06))
    kfont = _pick_kanji_font(max(20, int(w * 0.055)))
    chars = kanji[:5]
    cw = step + 18
    ch = step * len(chars) + 18
    canvas = Image.new("RGBA", (cw, ch), (0, 0, 0, 0))
    draw = ImageDraw.Draw(canvas)
    for idx_ch, ch_txt in enumerate(chars):
        draw.text(
            (8, 6 + idx_ch * step),
            ch_txt,
            font=kfont,
            fill=(248, 250, 252, 205),
            stroke_width=3,
            stroke_fill=(12, 15, 24, 230),
        )
    arr = np.array(canvas)
    bgr = cv2.cvtColor(arr[..., :3], cv2.COLOR_RGB2BGR)
    alpha = (arr[..., 3:4].astype(np.float32)) / 255.0
    return _cache_sprite(key, (bgr, alpha))


def _get_vignette(w: int, h: int) -> np.ndarray:
    key = (w, h)
    if key not in _VIGNETTE_CACHE:
        y, x = np.ogrid[:h, :w]
        cx, cy = w / 2.0, h / 2.0
        nx = (x - cx) / (w * 0.58)
        ny = (y - cy) / (h * 0.58)
        dist = np.sqrt(nx * nx + ny * ny)
        mask = np.clip((dist - 0.62) / 0.85, 0.0, 1.0) ** 1.8
        _VIGNETTE_CACHE[key] = mask.astype(np.float32)[..., None]
    return _VIGNETTE_CACHE[key]


def _make_blurred_backdrop(src: np.ndarray, out_w: int, out_h: int, dim: float = 0.48) -> np.ndarray:
    """Create a fast, color-matched blurred 9:16 backdrop from src."""
    h, w = src.shape[:2]
    bg_scale = max(out_w / w, out_h / h)
    bg = cv2.resize(src, (int(round(w * bg_scale)), int(round(h * bg_scale))), interpolation=cv2.INTER_LINEAR)
    bx0 = max(0, (bg.shape[1] - out_w) // 2)
    by0 = max(0, (bg.shape[0] - out_h) // 2)
    bg = bg[by0 : by0 + out_h, bx0 : bx0 + out_w]
    bg_small = cv2.resize(bg, (max(1, out_w // 4), max(1, out_h // 4)), interpolation=cv2.INTER_AREA)
    bg_small = cv2.GaussianBlur(bg_small, (0, 0), sigmaX=7.0, sigmaY=7.0)
    bg = cv2.resize(bg_small, (out_w, out_h), interpolation=cv2.INTER_LINEAR)
    return (bg.astype(np.float32) * dim).astype(np.uint8)


def _crop_window(
    src: np.ndarray,
    box_w: int,
    box_h: int,
    zoom: float = 1.0,
    cx_ratio: float = 0.5,
    cy_ratio: float = 0.5,
) -> np.ndarray:
    """Scale src to cover (box_w, box_h) * zoom and crop safely around (cx_ratio, cy_ratio)."""
    h, w = src.shape[:2]
    zoom = max(0.65, min(2.5, float(zoom)))
    base_scale = max(box_w / w, box_h / h) * zoom
    nw = max(box_w, int(round(w * base_scale)))
    nh = max(box_h, int(round(h * base_scale)))
    resized = cv2.resize(src, (nw, nh), interpolation=cv2.INTER_LINEAR)
    cx_px = int(round(np.clip(cx_ratio, 0.0, 1.0) * nw))
    cy_px = int(round(np.clip(cy_ratio, 0.0, 1.0) * nh))
    x0 = max(0, min(nw - box_w, cx_px - box_w // 2))
    y0 = max(0, min(nh - box_h, cy_px - box_h // 2))
    return resized[y0 : y0 + box_h, x0 : x0 + box_w]


def _paste_feathered(bg: np.ndarray, fg: np.ndarray, y_center: int, feather_ratio: float = 0.08) -> np.ndarray:
    """Blend fg centered horizontally on bg at y_center with soft vertical feathering."""
    out_h, out_w = bg.shape[:2]
    fh, fw = fg.shape[:2]
    x0 = max(0, (out_w - fw) // 2)
    y0 = max(0, min(out_h - fh, y_center - fh // 2))
    fh_fit = min(fh, out_h - y0)
    fw_fit = min(fw, out_w - x0)
    if fh_fit <= 0 or fw_fit <= 0:
        return bg
    fg_c = fg[:fh_fit, :fw_fit]
    feather = max(4, min(fh_fit // 3, int(fh_fit * feather_ratio)))
    if feather_ratio > 0.001:
        alpha = np.ones((fh_fit, 1, 1), dtype=np.float32)
        ramp = np.linspace(0.0, 1.0, feather, dtype=np.float32)[:, None, None]
        alpha[:feather] = ramp
        alpha[-feather:] = ramp[::-1]
        roi = bg[y0 : y0 + fh_fit, x0 : x0 + fw_fit].astype(np.float32)
        bg[y0 : y0 + fh_fit, x0 : x0 + fw_fit] = np.clip(
            roi * (1.0 - alpha) + fg_c.astype(np.float32) * alpha, 0, 255
        ).astype(np.uint8)
    else:
        bg[y0 : y0 + fh_fit, x0 : x0 + fw_fit] = fg_c
    return bg


def fit_frame_to_vertical(
    frame_bgr: np.ndarray,
    out_w: int,
    out_h: int,
    framing: str = "wide_aura",
    subject_x: float = 0.5,
    subject_y: float = 0.46,
    trim_subtitles: bool = True,
    frame_zoom: float = 1.0,
    frame_pan_x: float = 0.0,
    frame_offset_y: float = 0.0,
) -> np.ndarray:
    """Resize/crop any aspect-ratio source frame to 9:16 vertical across 9 layout modes + Face-Locked Tracking."""
    h, w = frame_bgr.shape[:2]
    src = frame_bgr
    sy_adj = float(np.clip(subject_y, 0.15, 0.85))
    if trim_subtitles and w > h:
        y_top = int(h * 0.07)
        y_bot = int(h * 0.90)
        if y_bot - y_top > int(h * 0.65):
            src = frame_bgr[y_top:y_bot, :]
            # Remap normalized subject_y from original frame height into cropped src height
            sy_adj = float(np.clip((sy_adj * h - y_top) / max(1, y_bot - y_top), 0.15, 0.85))
            h, w = src.shape[:2]

    zoom = max(0.70, min(2.2, float(frame_zoom)))
    pan_x = float(np.clip(frame_pan_x, -1.0, 1.0))
    off_y = float(np.clip(frame_offset_y, -0.45, 0.45))

    # 1. Full-bleed vertical modes (or wide_aura on already-vertical source)
    if framing in ("smart_crop", "crop") or (framing == "wide_aura" and h >= w):
        base_cx = subject_x if framing == "smart_crop" else 0.5
        cx = float(np.clip(base_cx + pan_x * 0.35, 0.0, 1.0))
        cy = float(np.clip(sy_adj + off_y * 0.5, 0.0, 1.0))
        return _crop_window(src, out_w, out_h, zoom=zoom, cx_ratio=cx, cy_ratio=cy)

    # 1b. Top White Hook Header Bar (29M-view Naruto 8z5Pu4mxvpQ viral layout)
    if framing == "hook_banner":
        bar_h = int(round(out_h * 0.17))
        vid_h = out_h - bar_h
        cx = float(np.clip(subject_x + pan_x * 0.35, 0.0, 1.0))
        cy = float(np.clip(sy_adj + off_y * 0.5, 0.0, 1.0))
        fg = _crop_window(src, out_w, vid_h, zoom=zoom, cx_ratio=cx, cy_ratio=cy)
        canvas = np.full((out_h, out_w, 3), 248, dtype=np.uint8)
        canvas[bar_h:, :] = fg
        return canvas

    # 2. Dual Split-Screen (Left Fighter Top / Right Fighter Bottom — epic 1v1 clash framing!)
    if framing == "split_dual":
        half_h = out_h // 2
        left_half = src[:, : max(1, int(w * 0.58))]
        right_half = src[:, min(w - 1, int(w * 0.42)) :]
        top_tile = _crop_window(left_half, out_w, half_h - 3, zoom=zoom, cx_ratio=0.5 + pan_x * 0.25, cy_ratio=sy_adj + off_y * 0.4)
        bot_tile = _crop_window(right_half, out_w, out_h - half_h - 3, zoom=zoom, cx_ratio=0.5 - pan_x * 0.25, cy_ratio=sy_adj + off_y * 0.4)
        canvas = np.zeros((out_h, out_w, 3), dtype=np.uint8)
        canvas[: top_tile.shape[0], :] = top_tile
        canvas[half_h + 3 :, :] = bot_tile
        # Glowing cyan/white divider bar
        canvas[half_h - 3 : half_h + 3, :] = (255, 225, 160)
        return canvas

    # 3. Triple Mirror Stack (Main frame center + soft darkened mirrored reflection top & bottom)
    if framing == "mirror_stack":
        fg_h = min(out_h, int(round((out_w / w) * h * max(1.0, zoom * 0.95))))
        cx = float(np.clip(subject_x + pan_x * 0.35, 0.0, 1.0))
        fg = _crop_window(src, out_w, fg_h, zoom=zoom, cx_ratio=cx, cy_ratio=sy_adj)
        flipped = cv2.flip(fg, 0)
        canvas = np.zeros((out_h, out_w, 3), dtype=np.uint8)
        y_center = int(round(out_h * (0.5 + off_y * 0.65)))
        y0 = max(0, min(out_h - fg_h, y_center - fg_h // 2))
        # Top reflection
        if y0 > 0:
            top_h = y0
            top_ref = flipped[-top_h:] if flipped.shape[0] >= top_h else cv2.resize(flipped, (out_w, top_h))
            canvas[:top_h, :] = (top_ref.astype(np.float32) * 0.45).astype(np.uint8)
        # Bottom reflection
        y1 = y0 + fg_h
        if y1 < out_h:
            bot_h = out_h - y1
            bot_ref = flipped[:bot_h] if flipped.shape[0] >= bot_h else cv2.resize(flipped, (out_w, bot_h))
            canvas[y1:, :] = (bot_ref.astype(np.float32) * 0.45).astype(np.uint8)
        canvas[y0:y1, :] = fg
        return canvas

    # 4. Rounded Cinema Card + Neon Border over blurred backdrop
    if framing == "pip_card":
        bg = _make_blurred_backdrop(src, out_w, out_h, dim=0.38)
        card_w = int(round(out_w * 0.90))
        card_h = min(int(out_h * 0.72), max(int(out_h * 0.32), int(round((card_w / w) * h * max(0.85, zoom)))))
        cx = float(np.clip(subject_x + pan_x * 0.35, 0.0, 1.0))
        fg = _crop_window(src, card_w, card_h, zoom=zoom, cx_ratio=cx, cy_ratio=sy_adj)
        x0 = (out_w - card_w) // 2
        y_center = int(round(out_h * (0.5 + off_y * 0.65)))
        y0 = max(12, min(out_h - card_h - 12, y_center - card_h // 2))

        # Rounded corner mask + crisp glowing border
        mask = np.zeros((card_h, card_w), dtype=np.uint8)
        rad = max(16, int(card_w * 0.04))
        cv2.rectangle(mask, (rad, 0), (card_w - rad, card_h), 255, -1)
        cv2.rectangle(mask, (0, rad), (card_w, card_h - rad), 255, -1)
        for cx_c, cy_c in ((rad, rad), (card_w - rad, rad), (rad, card_h - rad), (card_w - rad, card_h - rad)):
            cv2.circle(mask, (cx_c, cy_c), rad, 255, -1)
        m_f = (cv2.GaussianBlur(mask, (5, 5), 0).astype(np.float32) / 255.0)[..., None]

        roi = bg[y0 : y0 + card_h, x0 : x0 + card_w].astype(np.float32)
        bg[y0 : y0 + card_h, x0 : x0 + card_w] = np.clip(roi * (1.0 - m_f) + fg.astype(np.float32) * m_f, 0, 255).astype(np.uint8)
        # Subtle neon outline around rounded card
        edges = cv2.Canny(mask, 50, 150)
        edges = cv2.dilate(edges, np.ones((3, 3), np.uint8))
        bg[y0 : y0 + card_h, x0 : x0 + card_w][edges > 0] = (255, 210, 120)
        return bg

    # 5. Tall Hybrid 4:5 / 3:4 Zoom over blurred aura (bigger characters without losing width!)
    if framing == "tall_zoom":
        bg = _make_blurred_backdrop(src, out_w, out_h, dim=0.46)
        fg_h = int(round(out_h * 0.70))
        cx = float(np.clip(subject_x + pan_x * 0.35, 0.0, 1.0))
        fg = _crop_window(src, out_w, fg_h, zoom=zoom, cx_ratio=cx, cy_ratio=sy_adj)
        y_center = int(round(out_h * (0.5 + off_y * 0.55)))
        return _paste_feathered(bg, fg, y_center, feather_ratio=0.07)

    # 5b. Square 1:1 Center Box over Darkened Blurred Pillarbox (ODNOGO 15M & TUCA DONKA 80M Style)
    if framing == "square_box":
        bg = _make_blurred_backdrop(src, out_w, out_h, dim=0.34)
        box_sz = min(out_w, int(round(out_w * 0.96)))
        cx = float(np.clip(subject_x + pan_x * 0.35, 0.0, 1.0))
        fg = _crop_window(src, box_sz, box_sz, zoom=zoom, cx_ratio=cx, cy_ratio=sy_adj)
        y_center = int(round(out_h * (0.48 + off_y * 0.55)))
        y0 = max(12, min(out_h - box_sz - 12, y_center - box_sz // 2))
        x0 = (out_w - box_sz) // 2
        bg[y0 : y0 + box_sz, x0 : x0 + box_sz] = fg
        # Subtle crisp 1px rim frame around 1:1 showcase window
        cv2.rectangle(bg, (x0, y0), (x0 + box_sz - 1, y0 + box_sz - 1), (210, 225, 255), 2)
        return bg

    # 6. wide_aura & blur_bg
    if framing in ("blur_bg", "wide_aura"):
        bg = _make_blurred_backdrop(src, out_w, out_h, dim=0.50)
        base_h = min(out_h, int(round((out_w / w) * h * zoom)))
        cx = float(np.clip(subject_x + pan_x * 0.35, 0.0, 1.0))
        fg = _crop_window(src, out_w, base_h, zoom=max(1.0, zoom), cx_ratio=cx, cy_ratio=sy_adj)
        y_center = int(round(out_h * (0.5 + off_y * 0.65)))
        feather = 0.08 if framing == "wide_aura" else 0.0
        return _paste_feathered(bg, fg, y_center, feather_ratio=feather)

    # 7. letterbox (pure black cinema bars)
    canvas = np.zeros((out_h, out_w, 3), dtype=np.uint8)
    base_h = min(out_h, int(round((out_w / w) * h * zoom)))
    cx = float(np.clip(0.5 + pan_x * 0.35, 0.0, 1.0))
    fg = _crop_window(src, out_w, base_h, zoom=max(1.0, zoom), cx_ratio=cx, cy_ratio=sy_adj)
    y_center = int(round(out_h * (0.5 + off_y * 0.65)))
    return _paste_feathered(canvas, fg, y_center, feather_ratio=0.0)


def _soft_tone_rolloff(img_f: np.ndarray) -> np.ndarray:
    """Gentle filmic shoulder roll-off so bright anime explosions & faces never clip to solid white."""
    clamped = np.maximum(0.0, img_f)
    excess = np.maximum(0.0, clamped - 0.75)
    return np.where(clamped <= 0.75, clamped, 0.75 + excess / (1.0 + excess * 2.2))


def _apply_solarized_jjk(img_f: np.ndarray) -> np.ndarray:
    """Replicate qySxJpPws7Y solarized cobalt-blue & glowing pale-yellow JJK aesthetic."""
    gray = 0.114 * img_f[..., 0] + 0.587 * img_f[..., 1] + 0.299 * img_f[..., 2]
    inv = 1.0 - gray
    lum = np.where(gray < 0.48, gray * 1.40, inv * 1.30 + 0.10)
    lum = np.clip(lum, 0.0, 1.0)

    edges = cv2.Laplacian((gray * 255).astype(np.uint8), cv2.CV_32F, ksize=3)
    edge_mag = np.clip(np.abs(edges) / 95.0, 0.0, 1.0)

    b = np.clip(0.26 + lum * 0.62 - np.maximum(0.0, lum - 0.68) * 1.35 + edge_mag * 0.45, 0.04, 1.0)
    g = np.clip(0.06 + lum * 0.68 + np.maximum(0.0, lum - 0.55) * 0.50 + edge_mag * 0.36, 0.02, 1.0)
    r = np.clip(0.02 + np.maximum(0.0, lum - 0.42) * 1.50 + edge_mag * 0.18, 0.01, 1.0)
    return np.stack([b, g, r], axis=-1)


def _apply_icy_selective(img_u8: np.ndarray, hue_target: str = "orange_red") -> np.ndarray:
    """Icy slate-blue monochrome + selective vivid color pop (e.g. red eyes / fire / hair)."""
    hsv = cv2.cvtColor(img_u8, cv2.COLOR_BGR2HSV)
    h = hsv[..., 0].astype(np.int16)
    s = hsv[..., 1].astype(np.float32) / 255.0

    if hue_target == "cyan_blue":
        keep = ((h >= 85) & (h <= 125)) & (s > 0.22)
    elif hue_target == "purple":
        keep = ((h >= 125) & (h <= 162)) & (s > 0.22)
    else:
        keep = ((h <= 22) | (h >= 166)) & (s > 0.25)

    gray = cv2.cvtColor(img_u8, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
    cold = np.stack(
        [
            np.clip(gray * 1.08 + 0.08, 0.0, 1.0),
            np.clip(gray * 0.96 + 0.03, 0.0, 1.0),
            np.clip(gray * 0.82, 0.0, 1.0),
        ],
        axis=-1,
    )
    orig_f = img_u8.astype(np.float32) / 255.0
    keep_mask = cv2.GaussianBlur(keep.astype(np.float32), (5, 5), 0)[..., None]
    return cold * (1.0 - keep_mask) + np.clip(orig_f * 1.20, 0.0, 1.0) * keep_mask


def _apply_fiery_bloom(img_f: np.ndarray) -> np.ndarray:
    """High-contrast warm crimson/orange backlit anime grade preserving skin & detail."""
    curved = np.clip((img_f - 0.45) * 1.18 + 0.46, 0.0, 1.0)
    b = np.clip(curved[..., 0] * 0.86, 0.0, 1.0)
    g = np.clip(curved[..., 1] * 0.95 + 0.02, 0.0, 1.0)
    r = np.clip(curved[..., 2] * 1.14 + 0.03, 0.0, 1.0)
    return np.stack([b, g, r], axis=-1)


def _apply_crimson_crt(img_f: np.ndarray) -> np.ndarray:
    """Dark moody crimson-tinted grade keeping 45% original color detail so faces remain crisp."""
    lum = 0.114 * img_f[..., 0] + 0.587 * img_f[..., 1] + 0.299 * img_f[..., 2]
    b = np.clip(img_f[..., 0] * 0.52 + lum * 0.12, 0.0, 1.0)
    g = np.clip(img_f[..., 1] * 0.50 + lum * 0.10, 0.0, 1.0)
    r = np.clip(img_f[..., 2] * 1.15 + lum * 0.15 + 0.02, 0.0, 1.0)
    return np.stack([b, g, r], axis=-1)


def _apply_hollow_purple(img_f: np.ndarray) -> np.ndarray:
    """Gojo Hollow Purple: preserves character RGB while tinting shadows & edges electric violet."""
    lum = 0.114 * img_f[..., 0] + 0.587 * img_f[..., 1] + 0.299 * img_f[..., 2]
    edges = cv2.Laplacian((lum * 255).astype(np.uint8), cv2.CV_32F, ksize=3)
    edge_mag = np.clip(np.abs(edges) / 110.0, 0.0, 1.0)
    shadow_w = np.clip(1.0 - lum * 1.4, 0.0, 1.0)
    b = np.clip(img_f[..., 0] * 1.12 + shadow_w * 0.12 + edge_mag * 0.24, 0.0, 1.0)
    g = np.clip(img_f[..., 1] * 0.86 + edge_mag * 0.06, 0.0, 1.0)
    r = np.clip(img_f[..., 2] * 1.10 + shadow_w * 0.10 + edge_mag * 0.22, 0.0, 1.0)
    return np.stack([b, g, r], axis=-1)


def _apply_shadow_monarch(img_f: np.ndarray) -> np.ndarray:
    """Solo Leveling Cinema Depth CC: crystal-clear lifted cobalt shadows, natural warm skin & vivid aura (NEVER black void!)."""
    lum = 0.114 * img_f[..., 0] + 0.587 * img_f[..., 1] + 0.299 * img_f[..., 2]
    edges = cv2.Laplacian((lum * 255).astype(np.uint8), cv2.CV_32F, ksize=3)
    edge_mag = np.clip(np.abs(edges) / 145.0, 0.0, 1.0)
    # Cool atmospheric mid-shadow tint + crisp rim clarity while preserving bright eyes & warm faces
    mid_shadow = np.clip(1.0 - lum * 1.45, 0.0, 1.0)
    b = np.clip(img_f[..., 0] * 1.09 + mid_shadow * 0.07 + edge_mag * 0.08, 0.0, 1.0)
    g = np.clip(img_f[..., 1] * 0.99 + mid_shadow * 0.025 + edge_mag * 0.04, 0.0, 1.0)
    r = np.clip(img_f[..., 2] * 0.98 + edge_mag * 0.03, 0.0, 1.0)
    return np.stack([b, g, r], axis=-1)


def _apply_manga_bw(img_u8: np.ndarray) -> np.ndarray:
    """High-detail B&W Manga Ink panel preserving facial features & dramatic shading."""
    gray = cv2.cvtColor(img_u8, cv2.COLOR_BGR2GRAY)
    clahe = cv2.createCLAHE(clipLimit=2.2, tileGridSize=(8, 8)).apply(gray)
    blur = cv2.GaussianBlur(clahe, (0, 0), sigmaX=1.2)
    ink = cv2.divide(clahe, np.maximum(blur, 1), scale=248.0)
    combined = np.clip((clahe.astype(np.float32) / 255.0) * 0.65 + (ink.astype(np.float32) / 255.0) * 0.35, 0.0, 1.0)
    return np.stack([combined, combined, combined], axis=-1)


def _apply_vhs_retro(img_f: np.ndarray) -> np.ndarray:
    """90s OVA Retro VHS: lifted blacks, warm highlights & cool teal shadows."""
    lum = 0.114 * img_f[..., 0] + 0.587 * img_f[..., 1] + 0.299 * img_f[..., 2]
    b = np.clip(img_f[..., 0] * 0.96 + (1.0 - lum) * 0.07 + 0.02, 0.0, 1.0)
    g = np.clip(img_f[..., 1] * 0.98 + 0.02, 0.0, 1.0)
    r = np.clip(img_f[..., 2] * 1.06 + lum * 0.04 + 0.02, 0.0, 1.0)
    return np.stack([b, g, r], axis=-1)


def _apply_ultra_aura(img_f: np.ndarray) -> np.ndarray:
    """Ultra Instinct Silver-Cyan Aura around character outlines while preserving skin & details."""
    lum = 0.114 * img_f[..., 0] + 0.587 * img_f[..., 1] + 0.299 * img_f[..., 2]
    edges = cv2.Laplacian((lum * 255).astype(np.uint8), cv2.CV_32F, ksize=3)
    edge_mag = np.clip(np.abs(edges) / 95.0, 0.0, 1.0)
    b = np.clip(img_f[..., 0] * 1.08 + edge_mag * 0.36 + 0.02, 0.0, 1.0)
    g = np.clip(img_f[..., 1] * 1.04 + edge_mag * 0.30 + 0.01, 0.0, 1.0)
    r = np.clip(img_f[..., 2] * 0.96 + edge_mag * 0.20, 0.0, 1.0)
    return np.stack([b, g, r], axis=-1)


def _apply_vice_neon(img_f: np.ndarray) -> np.ndarray:
    """GTA 6 Vice City Night: synthwave pink-magenta shadows & electric cyan highlights."""
    lum = 0.114 * img_f[..., 0] + 0.587 * img_f[..., 1] + 0.299 * img_f[..., 2]
    b = np.clip(img_f[..., 0] * 1.16 + 0.04, 0.0, 1.0)
    g = np.clip(img_f[..., 1] * 0.95 + lum * 0.10, 0.0, 1.0)
    r = np.clip(img_f[..., 2] * 1.14 + (1.0 - lum) * 0.06, 0.0, 1.0)
    return np.stack([b, g, r], axis=-1)


def _apply_golden_teal(img_f: np.ndarray) -> np.ndarray:
    """Warm Golden Hour highlights + cinematic deep teal shadows."""
    lum = 0.114 * img_f[..., 0] + 0.587 * img_f[..., 1] + 0.299 * img_f[..., 2]
    b = np.clip(img_f[..., 0] * 0.90 + (1.0 - lum) * 0.11, 0.0, 1.0)
    g = np.clip(img_f[..., 1] * 1.02 + 0.01, 0.0, 1.0)
    r = np.clip(img_f[..., 2] * 1.12 + lum * 0.08, 0.0, 1.0)
    return np.stack([b, g, r], axis=-1)


def _apply_bankai_purple(img_f: np.ndarray) -> np.ndarray:
    """Shunsui Bankai 27M look: desaturated charcoal shadows + deep royal purple-magenta wash."""
    lum = 0.114 * img_f[..., 0] + 0.587 * img_f[..., 1] + 0.299 * img_f[..., 2]
    desat = img_f * 0.45 + lum[..., None] * 0.55
    shadow_w = np.clip(1.0 - lum * 1.35, 0.0, 1.0)
    b = np.clip(desat[..., 0] * 1.15 + shadow_w * 0.16 + 0.03, 0.0, 1.0)
    g = np.clip(desat[..., 1] * 0.72 + shadow_w * 0.02, 0.0, 1.0)
    r = np.clip(desat[..., 2] * 1.12 + shadow_w * 0.12 + 0.02, 0.0, 1.0)
    return np.stack([b, g, r], axis=-1)


def _apply_amber_inferno(img_f: np.ndarray) -> np.ndarray:
    """Darkside 46M / Tengen 4K look: crushed deep shadows + warm fiery amber/gold highlights."""
    curved = np.clip((img_f - 0.46) * 1.24 + 0.46, 0.0, 1.0)
    lum = 0.114 * curved[..., 0] + 0.587 * curved[..., 1] + 0.299 * curved[..., 2]
    hi_w = np.clip((lum - 0.35) * 1.6, 0.0, 1.0)
    b = np.clip(curved[..., 0] * 0.76 + (1.0 - lum) * 0.04, 0.0, 1.0)
    g = np.clip(curved[..., 1] * 0.96 + hi_w * 0.09, 0.0, 1.0)
    r = np.clip(curved[..., 2] * 1.18 + hi_w * 0.15 + 0.02, 0.0, 1.0)
    return np.stack([b, g, r], axis=-1)


def _apply_berserk_red(img_u8: np.ndarray) -> np.ndarray:
    """Madara / Berserk look: stark ink monochrome keeping intense crimson blood/eye tones."""
    hsv = cv2.cvtColor(img_u8, cv2.COLOR_BGR2HSV)
    h = hsv[..., 0].astype(np.int16)
    s = hsv[..., 1].astype(np.float32) / 255.0
    red_keep = (((h <= 14) | (h >= 166)) & (s > 0.28)).astype(np.float32)
    red_mask = cv2.GaussianBlur(red_keep, (5, 5), 0)[..., None]
    gray = cv2.cvtColor(img_u8, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
    ink = np.clip((gray - 0.46) * 1.35 + 0.44, 0.0, 1.0)[..., None]
    mono = np.repeat(ink, 3, axis=-1)
    orig_f = img_u8.astype(np.float32) / 255.0
    crimson = np.stack([orig_f[..., 0] * 0.55, orig_f[..., 1] * 0.55, np.clip(orig_f[..., 2] * 1.32, 0.0, 1.0)], axis=-1)
    return np.clip(mono * (1.0 - red_mask) + crimson * red_mask, 0.0, 1.0)


def _apply_diamante_pink(img_f: np.ndarray) -> np.ndarray:
    """TUCA DONKA / Diamante Rosa 29M look: neon pink-magenta energy + electric cyan contrast."""
    lum = 0.114 * img_f[..., 0] + 0.587 * img_f[..., 1] + 0.299 * img_f[..., 2]
    b = np.clip(img_f[..., 0] * 1.18 + (1.0 - lum) * 0.10, 0.0, 1.0)
    g = np.clip(img_f[..., 1] * 0.80 + lum * 0.06, 0.0, 1.0)
    r = np.clip(img_f[..., 2] * 1.24 + (1.0 - lum) * 0.10 + 0.02, 0.0, 1.0)
    return np.stack([b, g, r], axis=-1)


def _apply_channel_4k_noir(img_f: np.ndarray) -> np.ndarray:
    """Crisp cinema 4K contrast keeping visible shadow detail, zero gray fog & vivid crimson/cyan highlights."""
    crushed = np.clip((img_f - 0.022) / 0.978, 0.0, 1.0)
    lum = 0.114 * crushed[..., 0] + 0.587 * crushed[..., 1] + 0.299 * crushed[..., 2]
    hi_w = np.clip((lum - 0.42) * 1.4, 0.0, 1.0)
    b = np.clip(crushed[..., 0] * 0.98 + hi_w * 0.05, 0.0, 1.0)
    g = np.clip(crushed[..., 1] * 0.97 + hi_w * 0.03, 0.0, 1.0)
    r = np.clip(crushed[..., 2] * 1.08 + hi_w * 0.08, 0.0, 1.0)
    return np.stack([b, g, r], axis=-1)


def _apply_tanjiro_warm_4k(img_f: np.ndarray) -> np.ndarray:
    """Ashu Channel z60VyVILKPQ #1 Sub-Magnet (18 subs, 123% ret): razor-sharp warm-crimson 4K look."""
    curved = np.clip((img_f - 0.04) / 0.94, 0.0, 1.0)
    curved = np.clip((curved - 0.48) * 1.18 + 0.49, 0.0, 1.0)
    lum = 0.114 * curved[..., 0] + 0.587 * curved[..., 1] + 0.299 * curved[..., 2]
    hi_w = np.clip((lum - 0.38) * 1.45, 0.0, 1.0)
    b = np.clip(curved[..., 0] * 0.84, 0.0, 1.0)
    g = np.clip(curved[..., 1] * 0.96 + hi_w * 0.03, 0.0, 1.0)
    r = np.clip(curved[..., 2] * 1.16 + hi_w * 0.09 + 0.015, 0.0, 1.0)
    return np.stack([b, g, r], axis=-1)


def apply_color_grade(
    frame_bgr: np.ndarray,
    cc_mode: str,
    contrast: float,
    saturation: float,
    sharpen: float,
    bloom: float,
    selective_hue: str = "orange_red",
    clip_index: int = 0,
    halation: float = 0.25,
    t_sec: float = 2.0,
    total_dur: float = 12.0,
    manga_morph_at: float = 0.38,
) -> np.ndarray:
    """Apply anime color grading, Topaz-style crisp sharpening, and highlight-safe bloom + halation."""
    effective_mode = cc_mode
    if cc_mode == "multi_cycle":
        cycle = ["fiery_bloom", "icy_selective", "crimson_crt", "clean_4k"]
        effective_mode = cycle[clip_index % len(cycle)]
    elif cc_mode == "anime_to_manga":
        # eJgVEmzMvzk #2 Sub-Magnet (8 subs): Cool blue color intro -> Blackout -> B&W Manga Ink panels!
        morph_t = max(0.8, total_dur * float(np.clip(manga_morph_at, 0.15, 0.75)))
        effective_mode = "manga_bw" if t_sec >= morph_t else "ultra_aura"

    img = frame_bgr
    # 0. Adaptive Cinema HDR Auto-Exposure & LAB Depth Micro-Contrast
    # Rescues dark dungeon/night anime scenes so every face, eye & background texture glows clearly!
    if effective_mode not in ("none", "jjk_solarized", "manga_bw"):
        img = apply_adaptive_exposure_and_depth(
            img,
            target_luma=84.0 if effective_mode in ("shadow_monarch", "crimson_crt", "bankai_purple", "berserk_red") else 80.0,
            depth_strength=0.42,
            lift_shadows=True,
        )

    # 1. Topaz-style crisp anime lineart sharpening (before bloom)
    if sharpen > 0.02:
        blur = cv2.GaussianBlur(img, (0, 0), sigmaX=1.25)
        img = cv2.addWeighted(img, 1.0 + sharpen * 0.72, blur, -sharpen * 0.72, 0)

    img_f = img.astype(np.float32) / 255.0

    # 2. Color Grade Look
    if effective_mode == "jjk_solarized":
        img_f = _apply_solarized_jjk(img_f)
    elif effective_mode == "icy_selective":
        img_f = _apply_icy_selective(img, selective_hue)
    elif effective_mode == "fiery_bloom":
        img_f = _apply_fiery_bloom(img_f)
    elif effective_mode == "tanjiro_warm_4k":
        img_f = _apply_tanjiro_warm_4k(img_f)
    elif effective_mode == "crimson_crt":
        img_f = _apply_crimson_crt(img_f)
    elif effective_mode == "hollow_purple":
        img_f = _apply_hollow_purple(img_f)
    elif effective_mode == "shadow_monarch":
        img_f = _apply_shadow_monarch(img_f)
    elif effective_mode == "manga_bw":
        img_f = _apply_manga_bw(img)
    elif effective_mode == "vhs_retro":
        img_f = _apply_vhs_retro(img_f)
    elif effective_mode == "ultra_aura":
        img_f = _apply_ultra_aura(img_f)
    elif effective_mode == "vice_neon":
        img_f = _apply_vice_neon(img_f)
    elif effective_mode == "golden_teal":
        img_f = _apply_golden_teal(img_f)
    elif effective_mode == "bankai_purple":
        img_f = _apply_bankai_purple(img_f)
    elif effective_mode == "amber_inferno":
        img_f = _apply_amber_inferno(img_f)
    elif effective_mode == "berserk_red":
        img_f = _apply_berserk_red(img)
    elif effective_mode == "diamante_pink":
        img_f = _apply_diamante_pink(img_f)
    elif effective_mode == "channel_4k_noir":
        img_f = _apply_channel_4k_noir(img_f)
    elif effective_mode == "clean_4k":
        img_f = np.clip((img_f - 0.5) * 1.10 + 0.51, 0.0, 1.0)

    # 3. Balanced Contrast (protects dark shadow detail!) & Saturation adjustments
    if abs(contrast - 1.0) > 0.02:
        safe_c = 1.0 + (contrast - 1.0) * 0.45
        img_f = np.clip((img_f - 0.46) * safe_c + 0.48, 0.0, 1.0)

    if abs(saturation - 1.0) > 0.02 and effective_mode not in ("crimson_crt", "manga_bw", "berserk_red"):
        gray = (0.114 * img_f[..., 0] + 0.587 * img_f[..., 1] + 0.299 * img_f[..., 2])[..., None]
        img_f = np.clip(gray + (img_f - gray) * saturation, 0.0, 1.0)

    # Protect bright highlights from clipping before bloom
    img_f = _soft_tone_rolloff(img_f)

    # 4. Highlight-Only Halation Bloom (shadow_guard keeps pure blacks #000 fog-free!)
    hal_amt = float(max(0.0, min(1.0, halation)))
    if bloom > 0.02 or hal_amt > 0.05:
        h, w = img_f.shape[:2]
        bright = np.clip((img_f - 0.66) * 2.7, 0.0, 1.0)
        small = cv2.resize(bright, (max(1, w // 4), max(1, h // 4)), interpolation=cv2.INTER_AREA)
        glow_l = cv2.GaussianBlur(small, (0, 0), sigmaX=4.5, sigmaY=4.5)
        glow_s = cv2.GaussianBlur(small, (0, 0), sigmaX=1.6, sigmaY=1.6)
        glow_small = glow_l * 0.65 + glow_s * 0.35
        if hal_amt > 0.05:
            wide_hal = cv2.GaussianBlur(small, (0, 0), sigmaX=9.5, sigmaY=9.5)
            hal_tint = np.array([0.85, 0.65, 1.15], dtype=np.float32) if effective_mode in ("amber_inferno", "fiery_bloom", "berserk_red", "channel_4k_noir") else np.array([1.15, 0.85, 1.05], dtype=np.float32)
            glow_small = glow_small + wide_hal * hal_tint * (hal_amt * 0.55)
        glow = cv2.resize(glow_small, (w, h), interpolation=cv2.INTER_LINEAR)
        lum_cur = (0.114 * img_f[..., 0] + 0.587 * img_f[..., 1] + 0.299 * img_f[..., 2])[..., None]
        shadow_guard = np.clip((lum_cur - 0.05) * 3.8, 0.15, 1.0)
        strength = min(bloom, 1.2) * 0.52 + hal_amt * 0.16
        img_f = np.clip(1.0 - (1.0 - img_f) * (1.0 - np.clip(glow * strength * shadow_guard, 0.0, 0.85)), 0.0, 1.0)

    return (np.clip(img_f, 0.0, 1.0) * 255.0).astype(np.uint8)


def apply_beat_motion_and_transitions(
    frame_bgr: np.ndarray,
    frame_idx: int,
    t_sec: float,
    beat_decay: float,
    cut_progress: float,
    effects: dict[str, Any],
    prev_frame_bgr: np.ndarray | None = None,
) -> np.ndarray:
    """Apply bass zoom pulse, damped camera shake, whip/spin transitions, echo ghost trails & RGB split."""
    h, w = frame_bgr.shape[:2]
    out = frame_bgr

    zoom_pulse = float(effects.get("zoom_pulse", 0.0))
    shake_amt = float(effects.get("camera_shake", 0.0))
    trans_style = effects.get("transition_style", "whip_zoom")
    rgb_amt = float(effects.get("rgb_split", 0.0))

    # Crisp fast cut transition (~0.16s = 5 frames at 30fps so characters stay sharp quickly!)
    in_trans = cut_progress < 0.16
    trans_strength = max(0.0, 1.0 - (cut_progress / 0.16)) if in_trans else 0.0

    spin_ang = 0.0
    if trans_strength > 0.06:
        if trans_style == "vertical_smear":
            k = max(3, int(round(trans_strength * 28)) | 1)
            kernel = np.zeros((k, k), dtype=np.float32)
            kernel[:, k // 2] = 1.0 / k
            out = cv2.filter2D(out, -1, kernel)
        elif trans_style == "whip_zoom":
            z1 = 1.0 + trans_strength * 0.12
            z2 = 1.0 + trans_strength * 0.22
            m1 = cv2.getRotationMatrix2D((w / 2, h / 2), 0, z1)
            m2 = cv2.getRotationMatrix2D((w / 2, h / 2), 0, z2)
            b1 = cv2.warpAffine(out, m1, (w, h), borderMode=cv2.BORDER_REFLECT_101)
            b2 = cv2.warpAffine(out, m2, (w, h), borderMode=cv2.BORDER_REFLECT_101)
            out = cv2.addWeighted(out, 0.55, cv2.addWeighted(b1, 0.55, b2, 0.45, 0), 0.45, 0)
        elif trans_style == "whip_slide":
            # Smooth mirror-padded horizontal directional whip slide with motion blur
            slide_dx = trans_strength * w * (0.28 if (int(t_sec * 2) % 2 == 0) else -0.28)
            M_sl = np.float32([[1.0, 0.0, slide_dx], [0.0, 1.0, 0.0]])
            sl = cv2.warpAffine(out, M_sl, (w, h), borderMode=cv2.BORDER_REFLECT_101)
            k = max(3, int(round(trans_strength * 24)) | 1)
            kernel = np.zeros((k, k), dtype=np.float32)
            kernel[k // 2, :] = 1.0 / k
            out = cv2.filter2D(sl, -1, kernel)
        elif trans_style == "spin_zoom":
            spin_dir = 1.0 if (int(t_sec * 2) % 2 == 0) else -1.0
            spin_ang = spin_dir * trans_strength * 5.5
        elif trans_style == "rgb_glitch":
            shift_px = int(trans_strength * 18)
            if shift_px > 1:
                glitched = out.copy()
                for band in range(0, h, max(20, h // 12)):
                    if ((band + frame_idx * 17) % 4) == 0:
                        offset = shift_px if ((band // 20) % 2 == 0) else -shift_px
                        glitched[band : band + 16] = np.roll(out[band : band + 16], offset, axis=1)
                out = glitched

    # Zoom Pulse + Camera Shake + Spin-Zoom
    scale = 1.0 + zoom_pulse * beat_decay + (0.07 * trans_strength if trans_style in ("whip_zoom", "spin_zoom") else 0.0)
    dx = 0.0
    dy = 0.0
    angle = spin_ang
    if shake_amt > 0.01 and beat_decay > 0.08:
        amp = shake_amt * beat_decay * (w * 0.016)
        dx = math.sin(frame_idx * 2.7 + t_sec * 31.0) * amp
        dy = math.cos(frame_idx * 3.3 + t_sec * 27.0) * amp
        angle += math.sin(frame_idx * 1.9) * (shake_amt * beat_decay * 1.4)

    if abs(scale - 1.0) > 0.002 or abs(dx) > 0.3 or abs(dy) > 0.3 or abs(angle) > 0.05:
        M = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), angle, scale)
        M[0, 2] += dx
        M[1, 2] += dy
        out = cv2.warpAffine(out, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)

    # Optic Compensation Lens-Warp (After Effects wide-angle snap on beat drops)
    optic_amt = float(effects.get("optic_warp", 0.0))
    if optic_amt > 0.04 and beat_decay > 0.12:
        k_warp = optic_amt * beat_decay * 0.24
        if (w, h) not in _OPTIC_BASE_CACHE:
            cy_f, cx_f = h / 2.0, w / 2.0
            yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
            nx = (xx - cx_f) / (w * 0.5)
            ny = (yy - cy_f) / (h * 0.5)
            r2 = nx * nx + ny * ny
            _OPTIC_BASE_CACHE[(w, h)] = (xx - cx_f, yy - cy_f, r2)
        dx_m, dy_m, r2_m = _OPTIC_BASE_CACHE[(w, h)]
        factor = 1.0 - k_warp * r2_m
        map_x = (w * 0.5) + dx_m * factor
        map_y = (h * 0.5) + dy_m * factor
        out = cv2.remap(out, map_x, map_y, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)

    # Translucent Echo Ghosting Trail (Twixtor / RSMB spectral lag clone on motion & beats)
    echo_amt = float(effects.get("echo_ghost", 0.0))
    if echo_amt > 0.04 and prev_frame_bgr is not None and prev_frame_bgr.shape[:2] == (h, w):
        M_g = cv2.getRotationMatrix2D((w * 0.5, h * 0.5), 0.0, 1.045)
        ghost = cv2.warpAffine(prev_frame_bgr, M_g, (w, h), borderMode=cv2.BORDER_REFLECT_101)
        # Subtle spectral cyan-violet edge tint on ghost clone
        g_f = ghost.astype(np.float32)
        g_f[..., 0] = np.clip(g_f[..., 0] * 1.12, 0, 255)
        g_f[..., 1] = g_f[..., 1] * 0.90
        ghost = g_f.astype(np.uint8)
        g_alpha = min(0.32, echo_amt * (0.14 + 0.24 * max(beat_decay, trans_strength)))
        out = cv2.addWeighted(out, 1.0 - g_alpha, ghost, g_alpha, 0)

    effective_rgb = rgb_amt * max(beat_decay, trans_strength * 1.1)
    if effective_rgb > 0.12:
        px = max(1, int(round(effective_rgb * (w * 0.010))))
        b, g, r = cv2.split(out)
        r_s = np.roll(r, px, axis=1)
        b_s = np.roll(b, -px, axis=1)
        out = cv2.merge([b_s, g, r_s])

    return out


def _get_white_pill_sprite(text: str, w: int) -> tuple[np.ndarray, np.ndarray]:
    """Render viral rounded white-pill top hook caption (O2wsoprJT0o 22K-view GTA5 Short style)."""
    key = ("whitepill", text, w)
    if key in _TEXT_SPRITE_CACHE:
        return _TEXT_SPRITE_CACHE[key]
    font_sz = max(18, int(w * 0.044))
    font = _pick_font(font_sz)
    lines = [ln.strip() for ln in text.split("|") if ln.strip()][:2]
    if not lines:
        lines = [text.strip()]
    tmp = ImageDraw.Draw(Image.new("RGBA", (10, 10)))
    line_metrics = []
    max_tw = 0
    for ln in lines:
        bb = tmp.textbbox((0, 0), ln, font=font)
        tw, th = bb[2] - bb[0], bb[3] - bb[1]
        line_metrics.append((ln, tw, th))
        max_tw = max(max_tw, tw)
    pad_x = max(18, int(w * 0.036))
    pad_y = max(10, int(w * 0.018))
    gap_y = max(6, int(font_sz * 0.28))
    box_w = min(int(w * 0.90), max_tw + pad_x * 2)
    box_h = sum(m[2] for m in line_metrics) + gap_y * (len(line_metrics) - 1) + pad_y * 2 + 6
    canvas = Image.new("RGBA", (box_w + 16, box_h + 16), (0, 0, 0, 0))
    d = ImageDraw.Draw(canvas)
    rad = max(12, int(font_sz * 0.45))
    # Soft drop shadow
    d.rounded_rectangle([10, 11, box_w + 10, box_h + 11], radius=rad, fill=(0, 0, 0, 115))
    # Crisp white pill card
    d.rounded_rectangle([8, 8, box_w + 8, box_h + 8], radius=rad, fill=(252, 253, 255, 250))
    cy = 8 + pad_y
    for ln, tw, th in line_metrics:
        tx = 8 + (box_w - tw) // 2
        d.text((tx, cy - 2), ln, font=font, fill=(14, 18, 28, 255))
        cy += th + gap_y
    arr = np.array(canvas)
    return _cache_sprite(key, (cv2.cvtColor(arr[..., :3], cv2.COLOR_RGB2BGR), (arr[..., 3:4].astype(np.float32)) / 255.0))


def apply_overlays_and_particles(
    frame_bgr: np.ndarray,
    frame_idx: int,
    t_sec: float,
    strong_beat_decay: float,
    last_strong_beat_t: float,
    effects: dict[str, Any],
    cut_progress: float = 1.0,
    eye_xy: tuple[float, float] = (0.5, 0.44),
    total_dur: float = 12.0,
) -> np.ndarray:
    """Apply Saber neon edge trace, eye flare, shockwaves, particles, impact frames, flashes & kinetic text."""
    h, w = frame_bgr.shape[:2]
    out = frame_bgr
    pre_drop = float(effects.get("pre_drop_sec", 0.0) or 0.0)

    # 0. Exact blackout transition moment for Anime -> Manga B&W Morph (eJgVEmzMvzk style)
    if effects.get("cc_mode") == "anime_to_manga":
        morph_t = max(0.8, total_dur * float(np.clip(float(effects.get("manga_morph_at", 0.38)), 0.15, 0.75)))
        if abs(t_sec - morph_t) < 0.085:
            return (out.astype(np.float32) * 0.06).astype(np.uint8)

    # 0b-pre. Dramatic Act 1 -> Act 2 Brief Cinema Dip right before Phonk drops (0.10s crisp dip, never dead black!)
    if pre_drop > 0.35 and (pre_drop - 0.09) <= t_sec <= (pre_drop + 0.02):
        return (out.astype(np.float32) * 0.16).astype(np.uint8)

    # 0a. Clean Anime Impact Flash (NEVER ruin opening hook 0.0-0.8s! Subtle crisp edge flash on major drop hits only)
    if (
        effects.get("impact_frames")
        and t_sec >= max(0.85, pre_drop)
        and strong_beat_decay > 0.955
    ):
        gray_i = cv2.cvtColor(out, cv2.COLOR_BGR2GRAY)
        clahe_i = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8)).apply(gray_i)
        edges_i = cv2.Canny(clahe_i, 70, 170)
        # Clean monochrome manga flash (never blotchy black/white blobs!)
        mono = cv2.cvtColor(np.clip(clahe_i.astype(np.float32) * 1.18 + 18, 0, 255).astype(np.uint8), cv2.COLOR_GRAY2BGR)
        mono[edges_i > 0] = (255, 255, 255)
        return cv2.addWeighted(out, 0.25, mono, 0.75, 0)

    # 0b. Saber Neon Edge Outline / Rainbow Aura Contour (TUCA DONKA 80M & If ykyk 6.7M)
    saber_mode = effects.get("saber_outline", "none")
    if saber_mode and saber_mode != "none":
        hw, hh = max(1, w // 2), max(1, h // 2)
        sm = cv2.resize(out, (hw, hh), interpolation=cv2.INTER_AREA)
        g_sm = cv2.cvtColor(sm, cv2.COLOR_BGR2GRAY)
        edges = cv2.Canny(g_sm, 85, 195)
        edges = cv2.dilate(edges, np.ones((2, 2), np.uint8))
        if saber_mode == "rainbow":
            hue_shift = (t_sec * 110.0) % 180.0
            hsv_c = np.uint8([[[int(hue_shift), 235, 255]]])
            col_bgr = tuple(int(c) for c in cv2.cvtColor(hsv_c, cv2.COLOR_HSV2BGR)[0, 0])
        else:
            palette = {
                "cyan": (255, 225, 65),
                "violet": (255, 95, 200),
                "crimson": (70, 65, 255),
                "gold": (75, 205, 255),
            }
            col_bgr = palette.get(saber_mode, (255, 225, 65))
        saber_layer = np.zeros((hh, hw, 3), dtype=np.uint8)
        saber_layer[edges > 0] = col_bgr
        saber_glow = cv2.GaussianBlur(saber_layer, (0, 0), sigmaX=3.2, sigmaY=3.2)
        saber_comb = cv2.addWeighted(saber_layer, 0.45, saber_glow, 0.90, 0)
        saber_full = cv2.resize(saber_comb, (w, h), interpolation=cv2.INTER_LINEAR)
        s_strength = 0.24 + 0.34 * strong_beat_decay
        out = cv2.add(out, (saber_full.astype(np.float32) * s_strength).astype(np.uint8))

    # 0c. Isolated Eye Glow Anamorphic Streak (ODNOGO 15M & Shadow Monarch 14M)
    if effects.get("eye_flare") and t_sec >= max(0.0, pre_drop) and strong_beat_decay > 0.25:
        hw, hh = max(1, w // 2), max(1, h // 2)
        ex = int(np.clip(eye_xy[0], 0.15, 0.85) * hw)
        ey = int(np.clip(eye_xy[1], 0.15, 0.80) * hh)
        fl_layer = np.zeros((hh, hw, 3), dtype=np.uint8)
        streak_w = int(hw * (0.22 + 0.14 * strong_beat_decay))
        col_fl = (255, 235, 110) if saber_mode in ("none", "cyan") else (255, 125, 235)
        cv2.line(fl_layer, (max(0, ex - streak_w), ey), (min(hw - 1, ex + streak_w), ey), col_fl, 2, lineType=cv2.LINE_AA)
        cv2.circle(fl_layer, (ex, ey), max(3, int(hw * 0.015)), (255, 255, 255), -1, lineType=cv2.LINE_AA)
        fl_glow = cv2.GaussianBlur(fl_layer, (0, 0), sigmaX=7.0, sigmaY=2.2)
        fl_full = cv2.resize(cv2.addWeighted(fl_layer, 0.55, fl_glow, 1.0, 0), (w, h), interpolation=cv2.INTER_LINEAR)
        out = cv2.add(out, (fl_full.astype(np.float32) * min(0.85, strong_beat_decay * 0.95)).astype(np.uint8))

    # 1. Soft Glowing Shockwave Rings (half-res blurred additive blend — no sharp bullseye!)
    if effects.get("shockwave_rings") and last_strong_beat_t >= 0:
        dt = t_sec - last_strong_beat_t
        if 0.0 <= dt <= 0.55:
            prog = dt / 0.55
            hw, hh = max(1, w // 2), max(1, h // 2)
            ring_layer = np.zeros((hh, hw, 3), dtype=np.uint8)
            cx, cy = hw // 2, int(hh * 0.48)
            for ring_i in range(2):
                r_prog = prog - ring_i * 0.16
                if 0.05 < r_prog < 1.0:
                    radius = int((0.18 + r_prog * 0.58) * max(hw, hh))
                    thick = max(2, int((1.0 - r_prog) * (hw * 0.022)))
                    cv2.circle(ring_layer, (cx, cy), radius, (255, 200, 120), thick, lineType=cv2.LINE_AA)
            ring_glow = cv2.GaussianBlur(ring_layer, (0, 0), sigmaX=5.0, sigmaY=5.0)
            ring_full = cv2.resize(ring_glow, (w, h), interpolation=cv2.INTER_LINEAR)
            alpha = (1.0 - prog) * 0.48
            out = cv2.add(out, (ring_full.astype(np.float32) * alpha).astype(np.uint8))

    # 2. Particles (half-res additive glow, keeping center character face clean!)
    ptype = effects.get("particles", "none")
    if ptype and ptype != "none":
        hw, hh = max(1, w // 2), max(1, h // 2)
        p_layer = np.zeros((hh, hw, 3), dtype=np.uint8)
        if ptype == "bubbles":
            for i in range(22):
                seed = i * 97.13
                px = int(((math.sin(seed) * 0.5 + 0.5 + 0.04 * math.sin(t_sec * 1.8 + i)) % 1.0) * hw)
                py = int((((seed * 0.37) - t_sec * (0.14 + (i % 5) * 0.04)) % 1.0) * hh)
                rad = max(2, int((0.004 + (i % 4) * 0.003) * hw))
                if i % 3 == 0:
                    cv2.circle(p_layer, (px, py), rad, (255, 215, 110), -1, lineType=cv2.LINE_AA)
                else:
                    cv2.circle(p_layer, (px, py), rad + 2, (255, 195, 80), 1, lineType=cv2.LINE_AA)
            p_glow = cv2.GaussianBlur(p_layer, (0, 0), sigmaX=2.5)
            p_full = cv2.resize(cv2.addWeighted(p_layer, 0.55, p_glow, 0.80, 0), (w, h), interpolation=cv2.INTER_LINEAR)
            out = cv2.add(out, p_full)

        elif ptype == "embers":
            for i in range(28):
                seed = i * 53.7
                px = int(((math.sin(seed) * 0.5 + 0.5 + 0.06 * math.sin(t_sec * 2.6 + i)) % 1.0) * hw)
                py = int((((seed * 0.41) - t_sec * (0.22 + (i % 6) * 0.05)) % 1.0) * hh)
                rad = max(1, int((0.003 + (i % 3) * 0.002) * hw))
                color = (60, 150, 255) if i % 2 == 0 else (120, 225, 255)
                cv2.circle(p_layer, (px, py), rad, color, -1, lineType=cv2.LINE_AA)
            p_glow = cv2.GaussianBlur(p_layer, (0, 0), sigmaX=3.0)
            p_full = cv2.resize(cv2.addWeighted(p_layer, 0.65, p_glow, 0.85, 0), (w, h), interpolation=cv2.INTER_LINEAR)
            out = cv2.add(out, p_full)

        elif ptype == "snow":
            for i in range(30):
                seed = i * 71.9
                px = int(((math.cos(seed) * 0.5 + 0.5 + t_sec * 0.05 + 0.03 * math.sin(t_sec * 2 + i)) % 1.0) * hw)
                py = int((((seed * 0.29) + t_sec * (0.16 + (i % 4) * 0.04)) % 1.0) * hh)
                rad = max(1, int((0.002 + (i % 3) * 0.002) * hw))
                cv2.circle(p_layer, (px, py), rad, (255, 240, 225), -1, lineType=cv2.LINE_AA)
            p_full = cv2.resize(p_layer, (w, h), interpolation=cv2.INTER_LINEAR)
            out = cv2.add(out, (p_full.astype(np.float32) * 0.55).astype(np.uint8))

        elif ptype == "speed_lines":
            # Additive white/cyan anime action streaks ONLY around outer border (never darkening face!)
            cx, cy = hw // 2, hh // 2
            n_lines = 40
            for i in range(n_lines):
                ang = (2.0 * math.pi * i / n_lines) + (frame_idx % 3) * 0.025
                inner = (0.46 + 0.06 * math.sin(i * 3.1 + frame_idx * 0.9)) * max(hw, hh) * 0.72
                outer = 0.85 * max(hw, hh)
                x1 = int(cx + math.cos(ang) * inner)
                y1 = int(cy + math.sin(ang) * inner)
                x2 = int(cx + math.cos(ang) * outer)
                y2 = int(cy + math.sin(ang) * outer)
                cv2.line(p_layer, (x1, y1), (x2, y2), (255, 245, 235), 1, lineType=cv2.LINE_AA)
            p_glow = cv2.GaussianBlur(p_layer, (0, 0), sigmaX=1.5)
            p_full = cv2.resize(p_glow, (w, h), interpolation=cv2.INTER_LINEAR)
            alpha = 0.16 + 0.28 * strong_beat_decay
            out = cv2.add(out, (p_full.astype(np.float32) * alpha).astype(np.uint8))

    # 3. Subtle CRT Horizontal Scanlines (capped at 0.35 attenuation so character stays crystal clear)
    crt = float(effects.get("crt_scanlines", 0.0))
    if crt > 0.02:
        step = 4 if h >= 1000 else 3
        scan_mask = np.ones((h, 1, 1), dtype=np.float32)
        scan_mask[::step, 0, 0] = 1.0 - min(0.35, crt * 0.35)
        out = (out.astype(np.float32) * scan_mask).astype(np.uint8)

    # 4. Subtle Framing Vignette (capped gently so edges keep visible atmospheric depth!) & Film Grain
    vig = float(effects.get("vignette", 0.0))
    grain = float(effects.get("film_grain", 0.0))
    if vig > 0.02 or grain > 0.02:
        out_f = out.astype(np.float32)
        if vig > 0.02:
            v_mask = _get_vignette(w, h)
            out_f = out_f * (1.0 - v_mask * min(0.36, vig * 0.52))
        if grain > 0.02:
            rng = np.random.default_rng(frame_idx + 17)
            noise = rng.normal(0.0, grain * 22.0, (h // 2, w // 2, 1)).astype(np.float32)
            noise = cv2.resize(noise, (w, h), interpolation=cv2.INTER_NEAREST)[..., None]
            out_f = out_f + noise
        out = np.clip(out_f, 0.0, 255.0).astype(np.uint8)

    # 5. Beat-Sync Flash (never blackout frame 0.0s hook!)
    flash_mode = effects.get("flash_mode", "none")
    if flash_mode == "blackout" and t_sec >= 0.65 and strong_beat_decay > 0.93:
        out = (out.astype(np.float32) * 0.14).astype(np.uint8)
    elif flash_mode == "white" and t_sec >= 0.55 and strong_beat_decay > 0.72:
        alpha = (strong_beat_decay - 0.72) / 0.28 * 0.42
        out = cv2.addWeighted(out, 1.0 - alpha, np.full_like(out, 255), alpha, 0)
    elif flash_mode == "magenta_strobe" and t_sec >= 0.55 and strong_beat_decay > 0.65:
        alpha = (strong_beat_decay - 0.65) / 0.35 * 0.40
        magenta = np.full_like(out, (235, 70, 255))
        out = cv2.addWeighted(out, 1.0 - alpha, magenta, alpha, 0)
    elif flash_mode == "exposure" and strong_beat_decay > 0.50:
        gain = 1.0 + (strong_beat_decay - 0.50) * 0.36
        out = np.clip(out.astype(np.float32) * gain, 0.0, 255.0).astype(np.uint8)

    # 5b. Top White Hook Banner Text or Editorial Kinetic Header (supports *HIGHLIGHT* accent words)
    hook_txt = (effects.get("hook_text") or "").strip()
    if hook_txt:
        is_white_bar = effects.get("framing") == "hook_banner"
        if is_white_bar:
            hbgr, halpha = _get_kinetic_caption_sprite(
                hook_txt, w, max(22, int(w * 0.056)),
                base_fill=(15, 18, 28, 255), accent_fill=(220, 35, 75, 255),
                stroke_w=0, cache_tag="hook_bar",
            )
            _blend_sprite(out, hbgr, halpha, 0, max(6, (int(h * 0.17) - hbgr.shape[0]) // 2))
        else:
            hbgr, halpha = _get_kinetic_caption_sprite(
                hook_txt, w, max(22, int(w * 0.056)),
                base_fill=(248, 250, 252, 245), accent_fill=(70, 235, 255, 255),
                stroke_w=4, cache_tag="hook_float",
            )
            _blend_sprite(out, hbgr, halpha, 0, int(h * 0.05))

    # 5c. Pre-Drop Buildup Dialogue Caption (EXACT Whisper word-timings OR even word-by-word neon OR phrase)
    pre_cap = (effects.get("pre_drop_caption") or "").strip()
    pre_words = effects.get("pre_drop_words") or []
    if pre_drop > 0.1 and t_sec < (pre_drop - 0.12) and (pre_cap or pre_words):
        wbw = bool(effects.get("pre_drop_word_by_word", False))
        disp_cap = ""
        accent_c = (110, 255, 165, 255)
        if pre_words and isinstance(pre_words, list):
            # Sync word-by-word directly to real Whisper speech timestamps!
            active_w = None
            for wi, wobj in enumerate(pre_words):
                ws = float(wobj.get("start", 0.0))
                we = float(wobj.get("end", ws + 0.45))
                if ws <= t_sec <= we + 0.25:
                    active_w = wobj.get("word", "")
                    break
            if not active_w and t_sec <= float(pre_words[-1].get("end", pre_drop)) + 0.35:
                # Hold last started word briefly between pauses
                started = [wobj for wobj in pre_words if float(wobj.get("start", 0.0)) <= t_sec]
                if started:
                    active_w = started[-1].get("word", "")
            if active_w:
                disp_cap = f"*{active_w.upper()}*"
                accent_c = (61, 200, 255, 255)  # Electric Amber-Gold (BGR) neon pop
                wbw = True
        elif wbw and pre_cap:
            words = [wd for wd in pre_cap.replace("*", "").split() if wd]
            if words:
                idx_w = min(len(words) - 1, int((t_sec / max(0.2, pre_drop - 0.12)) * len(words)))
                disp_cap = f"*{words[idx_w].upper()}*"
            accent_c = (110, 255, 165, 255)
        else:
            disp_cap = pre_cap
            accent_c = (75, 235, 255, 255)

        if disp_cap:
            pbgr, palpha = _get_kinetic_caption_sprite(
                disp_cap, w, max(28, int(w * (0.092 if wbw else 0.068))),
                base_fill=(252, 252, 255, 252), accent_fill=accent_c,
                stroke_w=7 if wbw else 5, cache_tag="precap_wbw" if wbw else "precap_k",
            )
            pop_sc = 1.0 + 0.07 * strong_beat_decay
            if abs(pop_sc - 1.0) > 0.015:
                nw, nh = max(4, int(pbgr.shape[1] * pop_sc)), max(4, int(pbgr.shape[0] * pop_sc))
                pbgr = cv2.resize(pbgr, (nw, nh), interpolation=cv2.INTER_LINEAR)
                palpha = cv2.resize(palpha, (nw, nh), interpolation=cv2.INTER_LINEAR)[..., None]
            # Place cleanly in lower-third (73% height) — NEVER covering character's face/eyes!
            _blend_sprite(out, pbgr, palpha, (w - pbgr.shape[1]) // 2, int(h * 0.72))

    # 5c-2. Viral White-Pill Top Hook Text (O2wsoprJT0o 22K-view formula)
    pill_txt = (effects.get("hook_pill_text") or "").strip()
    if pill_txt:
        wb, wa = _get_white_pill_sprite(pill_txt, w)
        _blend_sprite(out, wb, wa, (w - wb.shape[1]) // 2, int(h * 0.125))

    # 5c-3. Animated Countdown Overlay (lower safe-zone so character face stays 100% clean!)
    cd_sec = float(effects.get("countdown_sec", 0.0) or 0.0)
    if cd_sec >= 1.0:
        cd_start = max(0.0, pre_drop if pre_drop > 0.5 else 1.2)
        if cd_start <= t_sec < cd_start + cd_sec:
            rem = int(math.ceil(cd_start + cd_sec - t_sec))
            cd_txt = f"{rem}"
            cb, ca = _get_kinetic_caption_sprite(
                f"*{cd_txt}*", w, max(44, int(w * 0.135)),
                base_fill=(255, 255, 255, 255), accent_fill=(255, 200, 61, 255),
                stroke_w=6, cache_tag="cd_num",
            )
            _blend_sprite(out, cb, ca, (w - cb.shape[1]) // 2, int(h * 0.72))
            lbl_b, lbl_a = _get_kinetic_caption_sprite(
                "DROP IN", w, max(16, int(w * 0.044)),
                base_fill=(248, 250, 252, 240), accent_fill=(255, 200, 61, 255),
                stroke_w=3, cache_tag="cd_lbl",
            )
            _blend_sprite(out, lbl_b, lbl_a, (w - lbl_b.shape[1]) // 2, int(h * 0.675))

    # 5d. Gamified AURA+ / Counter HUD (6.9M QFPG30spDtQ style — triggers after pre_drop)
    if effects.get("aura_counter") and t_sec >= max(0.0, pre_drop):
        akey = ("aurabadge", w)
        if akey not in _TEXT_SPRITE_CACHE:
            afont = _pick_font(max(22, int(w * 0.065)))
            pil_a = Image.new("RGBA", (int(w * 0.45), int(w * 0.16)), (0, 0, 0, 0))
            da = ImageDraw.Draw(pil_a)
            da.text((16, 12), "AURA +", font=afont, fill=(80, 235, 255, 245), stroke_width=3, stroke_fill=(10, 14, 24, 255))
            rot_a = pil_a.rotate(-8, resample=Image.Resampling.BICUBIC, expand=True)
            arr = np.array(rot_a)
            _TEXT_SPRITE_CACHE[akey] = (cv2.cvtColor(arr[..., :3], cv2.COLOR_RGB2BGR), (arr[..., 3:4].astype(np.float32)) / 255.0)
        abgr, aalpha = _TEXT_SPRITE_CACHE[akey]
        _blend_sprite(out, abgr, aalpha, int(w * 0.56), int(h * 0.21))

        aura_val = 1000 + int((t_sec - pre_drop) * 340 + strong_beat_decay * 120)
        cv2.putText(
            out,
            f"AURA : {aura_val}",
            (int(w * 0.07), int(h * 0.78)),
            cv2.FONT_HERSHEY_DUPLEX,
            max(0.55, w / 900.0),
            (10, 15, 25),
            5,
            cv2.LINE_AA,
        )
        cv2.putText(
            out,
            f"AURA : {aura_val}",
            (int(w * 0.07), int(h * 0.78)),
            cv2.FONT_HERSHEY_DUPLEX,
            max(0.55, w / 900.0),
            (255, 235, 110),
            2,
            cv2.LINE_AA,
        )

    # 5e. Subtle Creator Watermark above YouTube Shorts bottom UI
    wm = (effects.get("watermark_text") or "").strip()
    if wm:
        cv2.putText(
            out,
            wm,
            (int(w * 0.05), int(h * 0.84)),
            cv2.FONT_HERSHEY_SIMPLEX,
            max(0.42, w / 1150.0),
            (240, 245, 255),
            1,
            cv2.LINE_AA,
        )

    # 6. Optional 3D-style Impact Text & Kanji Stamp (safe upper zone)
    impact_text = (effects.get("impact_text") or "").strip()
    impact_t = float(effects.get("impact_text_time", 2.0))
    kanji = (effects.get("kanji_stamp") or "").strip()

    if impact_text and impact_t > 0 and impact_t <= t_sec <= impact_t + 1.35:
        age = t_sec - impact_t
        pop = min(1.0, age / 0.14)
        scale_t = 0.80 + 0.22 * math.sin(pop * math.pi * 0.75)
        bgr_s, alpha_s = _get_impact_sprite(impact_text, effects.get("impact_text_style", "fiery_3d"), w)
        if abs(scale_t - 1.0) > 0.03:
            nw = max(4, int(bgr_s.shape[1] * scale_t))
            nh = max(4, int(bgr_s.shape[0] * scale_t))
            bgr_s = cv2.resize(bgr_s, (nw, nh), interpolation=cv2.INTER_LINEAR)
            alpha_s = cv2.resize(alpha_s, (nw, nh), interpolation=cv2.INTER_LINEAR)[..., None]
        if age > 1.05:
            fade = max(0.0, 1.0 - (age - 1.05) / 0.30)
            alpha_s = alpha_s * fade
        tx = (w - bgr_s.shape[1]) // 2
        ty = int(h * 0.10)
        _blend_sprite(out, bgr_s, alpha_s, tx, ty)

    if kanji:
        kbgr, kalpha = _get_kanji_sprite(kanji, w)
        _blend_sprite(out, kbgr, kalpha, int(w * 0.05), int(h * 0.09))

    return out


def render_single_frame_vfx(
    frame_bgr: np.ndarray,
    out_w: int,
    out_h: int,
    effects: dict[str, Any],
    t_sec: float = 2.1,
    beat_decay: float = 0.65,
    strong_beat_decay: float = 0.30,
    cut_progress: float = 0.08,
    clip_index: int = 0,
    subject_x: float | None = None,
    subject_y: float | None = None,
) -> np.ndarray:
    """Full single-frame VFX pipeline (used for both live preview and final render)."""
    framing = effects.get("framing", "wide_aura")
    track_modes = ("smart_crop", "hook_banner", "square_box", "wide_aura", "blur_bg", "tall_zoom", "pip_card", "mirror_stack")
    if subject_x is not None and subject_y is not None:
        sx, sy = subject_x, subject_y
    elif framing in track_modes:
        est_x, est_y = estimate_subject_center([frame_bgr])
        sx = subject_x if subject_x is not None else est_x
        sy = subject_y if subject_y is not None else est_y
    else:
        sx = subject_x if subject_x is not None else 0.5
        sy = subject_y if subject_y is not None else 0.46
    framed = fit_frame_to_vertical(
        frame_bgr,
        out_w,
        out_h,
        framing=framing,
        subject_x=sx,
        subject_y=sy,
        trim_subtitles=bool(effects.get("trim_subtitles", True)),
        frame_zoom=float(effects.get("frame_zoom", 1.0)),
        frame_pan_x=float(effects.get("frame_pan_x", 0.0)),
        frame_offset_y=float(effects.get("frame_offset_y", 0.0)),
    )
    graded = apply_color_grade(
        framed,
        cc_mode=effects.get("cc_mode", "fiery_bloom"),
        contrast=float(effects.get("contrast", 1.25)),
        saturation=float(effects.get("saturation", 1.25)),
        sharpen=float(effects.get("sharpen", 0.45)),
        bloom=float(effects.get("bloom", 0.55)),
        selective_hue=effects.get("selective_hue", "orange_red"),
        clip_index=clip_index,
        halation=float(effects.get("halation", 0.25)),
        t_sec=t_sec,
        total_dur=float(effects.get("duration", 12.0)),
        manga_morph_at=float(effects.get("manga_morph_at", 0.38)),
    )
    moved = apply_beat_motion_and_transitions(
        graded,
        frame_idx=int(t_sec * 30),
        t_sec=t_sec,
        beat_decay=beat_decay,
        cut_progress=cut_progress,
        effects=effects,
    )
    final = apply_overlays_and_particles(
        moved,
        frame_idx=int(t_sec * 30),
        t_sec=t_sec,
        strong_beat_decay=strong_beat_decay,
        last_strong_beat_t=t_sec - 0.15 if effects.get("shockwave_rings") else -1.0,
        effects=effects,
        cut_progress=cut_progress,
        eye_xy=(0.5, max(0.24, sy - 0.04)),
        total_dur=float(effects.get("duration", 12.0)),
    )
    return final
