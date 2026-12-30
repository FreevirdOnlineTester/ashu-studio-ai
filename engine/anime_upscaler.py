"""Lightweight Local Real-ESRGAN AnimeVideo v3 ONNX Upscaler (CPU-safe, zero PyTorch bloat)."""

from __future__ import annotations

import threading
from pathlib import Path
from typing import Any

import cv2
import numpy as np

MODEL_PATH = Path(__file__).resolve().parent.parent / "models" / "realesr_animevideov3.onnx"
_SESSION: Any = None
_TRIED = False
_LOCK = threading.Lock()


def is_upscaler_ready() -> bool:
    return MODEL_PATH.exists() and MODEL_PATH.stat().st_size > 100_000


def _get_session() -> Any:
    global _SESSION, _TRIED
    if _TRIED:
        return _SESSION
    with _LOCK:
        if _TRIED:
            return _SESSION
        _TRIED = True
        if not is_upscaler_ready():
            return None
        try:
            import onnxruntime as ort

            _SESSION = ort.InferenceSession(str(MODEL_PATH), providers=["CPUExecutionProvider"])
        except Exception:
            _SESSION = None
    return _SESSION


def enhance_anime_frame(frame_bgr: np.ndarray, max_input_side: int = 360) -> np.ndarray:
    """Enhance a low/medium-res anime frame with Real-ESRGAN AnimeVideo v3 ONNX (fast on CPU for previews/hooks)."""
    sess = _get_session()
    if sess is None or frame_bgr is None or frame_bgr.size == 0:
        return frame_bgr
    try:
        orig_h, orig_w = frame_bgr.shape[:2]
        scale = min(1.0, float(max_input_side) / max(1, max(orig_h, orig_w)))
        iw = max(32, int(round(orig_w * scale)))
        ih = max(32, int(round(orig_h * scale)))
        sm = cv2.resize(frame_bgr, (iw, ih), interpolation=cv2.INTER_AREA)
        rgb = cv2.cvtColor(sm, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        inp = np.transpose(rgb, (2, 0, 1))[None, ...]
        inp_name = sess.get_inputs()[0].name
        out = sess.run(None, {inp_name: inp})[0][0]
        out = np.transpose(np.clip(out, 0.0, 1.0), (1, 2, 0))
        out_u8 = cv2.cvtColor((out * 255.0).astype(np.uint8), cv2.COLOR_RGB2BGR)
        if out_u8.shape[:2] != (orig_h, orig_w):
            out_u8 = cv2.resize(out_u8, (orig_w, orig_h), interpolation=cv2.INTER_AREA)
        # Subtle blend (55% AI upscale + 45% original) keeps natural anime line thickness crisp & artifact-free
        return cv2.addWeighted(frame_bgr, 0.45, out_u8, 0.55, 0)
    except Exception:
        return frame_bgr
