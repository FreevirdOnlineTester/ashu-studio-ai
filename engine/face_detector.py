"""Local ONNX Anime + Realistic Face & Expression Analyzer (no network required)."""

from __future__ import annotations

import threading
from pathlib import Path
from typing import Any

import cv2
import numpy as np

MODELS_DIR = Path(__file__).resolve().parent.parent / "models"
ANIME_MODEL_PATH = MODELS_DIR / "anime_face_v1.4_n.onnx"
YUNET_MODEL_PATH = MODELS_DIR / "face_detection_yunet_2023mar.onnx"

_LOCK = threading.Lock()
_ANIME_SESSION: Any = None
_ANIME_LOAD_TRIED = False
_YUNET_DETECTOR: Any = None
_YUNET_SIZE: tuple[int, int] = (0, 0)
_YUNET_AVAILABLE: bool | None = None

try:
    if hasattr(cv2, "setLogLevel") and hasattr(cv2, "LOG_LEVEL_ERROR"):
        cv2.setLogLevel(cv2.LOG_LEVEL_ERROR)
except Exception:
    pass


def _get_anime_session() -> Any:
    """Lazy-load cached YOLOv8n anime face ONNX session via onnxruntime."""
    global _ANIME_SESSION, _ANIME_LOAD_TRIED
    if _ANIME_LOAD_TRIED:
        return _ANIME_SESSION
    with _LOCK:
        if _ANIME_LOAD_TRIED:
            return _ANIME_SESSION
        _ANIME_LOAD_TRIED = True
        model_file = ANIME_MODEL_PATH
        if not model_file.exists():
            try:
                import huggingface_hub

                dl = huggingface_hub.hf_hub_download(
                    repo_id="deepghs/anime_face_detection",
                    filename="face_detect_v1.4_n/model.onnx",
                )
                model_file = Path(dl)
            except Exception:
                model_file = ANIME_MODEL_PATH

        if model_file.exists():
            try:
                import onnxruntime as ort

                _ANIME_SESSION = ort.InferenceSession(
                    str(model_file),
                    providers=["CPUExecutionProvider"],
                )
            except Exception:
                _ANIME_SESSION = None
    return _ANIME_SESSION


def _detect_yunet(frame_bgr: np.ndarray, conf_thresh: float = 0.62) -> list[dict[str, float]]:
    """Detect realistic/3D human faces (e.g. GTA 6) using bundled OpenCV YuNet ONNX."""
    global _YUNET_DETECTOR, _YUNET_SIZE, _YUNET_AVAILABLE
    if _YUNET_AVAILABLE is False or not hasattr(cv2, "FaceDetectorYN") or not YUNET_MODEL_PATH.exists():
        _YUNET_AVAILABLE = False
        return []

    fh, fw = frame_bgr.shape[:2]
    scale = min(1.0, 480.0 / max(1, max(fw, fh)))
    sw = max(64, int(round(fw * scale)))
    sh = max(64, int(round(fh * scale)))
    small = cv2.resize(frame_bgr, (sw, sh), interpolation=cv2.INTER_LINEAR)

    try:
        with _LOCK:
            if _YUNET_DETECTOR is None:
                _YUNET_DETECTOR = cv2.FaceDetectorYN.create(
                    str(YUNET_MODEL_PATH),
                    "",
                    (sw, sh),
                    score_threshold=conf_thresh,
                    nms_threshold=0.35,
                    top_k=10,
                )
                _YUNET_SIZE = (sw, sh)
                _YUNET_AVAILABLE = True
            elif _YUNET_SIZE != (sw, sh):
                _YUNET_DETECTOR.setInputSize((sw, sh))
                _YUNET_SIZE = (sw, sh)
            _YUNET_DETECTOR.setScoreThreshold(conf_thresh)
            _, raw = _YUNET_DETECTOR.detect(small)
    except Exception:
        return []

    if raw is None or len(raw) == 0:
        return []

    faces: list[dict[str, float]] = []
    for row in raw:
        bx, by, bw, bh = row[0] / scale, row[1] / scale, row[2] / scale, row[3] / scale
        score = float(row[14]) if len(row) > 14 else 0.7
        if bw <= 6 or bh <= 6:
            continue
        x1 = max(0.0, float(bx))
        y1 = max(0.0, float(by))
        x2 = min(float(fw), float(bx + bw))
        y2 = min(float(fh), float(by + bh))
        # YuNet landmarks: row[4..7] are right/left eye in scaled coords
        if len(row) >= 8:
            eye_y_px = ((float(row[5]) + float(row[7])) * 0.5) / scale
        else:
            eye_y_px = y1 + (y2 - y1) * 0.42
        faces.append(
            {
                "x1": x1,
                "y1": y1,
                "x2": x2,
                "y2": y2,
                "cx": float(np.clip(((x1 + x2) * 0.5) / fw, 0.0, 1.0)),
                "cy": float(np.clip(((y1 + y2) * 0.5) / fh, 0.0, 1.0)),
                "eye_y": float(np.clip(eye_y_px / fh, 0.0, 1.0)),
                "w_ratio": float((x2 - x1) / max(1, fw)),
                "h_ratio": float((y2 - y1) / max(1, fh)),
                "conf": score,
                "kind": 1.0,  # realistic
            }
        )
    return faces


def _pick_yolo_input_size(fw: int, fh: int) -> tuple[int, int]:
    """Compute aspect-preserving stride-32 dimensions around ~448px long side."""
    if fw >= fh:
        inp_w = 448
        inp_h = max(160, int(round((448.0 * fh / max(1, fw)) / 32.0)) * 32)
    else:
        inp_h = 448
        inp_w = max(160, int(round((448.0 * fw / max(1, fh)) / 32.0)) * 32)
    return inp_w, inp_h


def detect_faces_in_frame(
    frame_bgr: np.ndarray,
    conf_thresh: float = 0.42,
    allow_realistic: bool = True,
) -> list[dict[str, float]]:
    """Detect anime faces (primary) or realistic faces (fallback) in a BGR frame."""
    if frame_bgr is None or frame_bgr.size == 0:
        return []

    fh, fw = frame_bgr.shape[:2]
    sess = _get_anime_session()
    faces: list[dict[str, float]] = []

    if sess is not None:
        inp_w, inp_h = _pick_yolo_input_size(fw, fh)
        img = cv2.resize(frame_bgr, (inp_w, inp_h), interpolation=cv2.INTER_LINEAR)
        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        tensor = np.transpose(rgb, (2, 0, 1))[None, ...]
        try:
            preds = sess.run(None, {"images": tensor})[0][0].T  # (N, 5): cx, cy, bw, bh, conf
        except Exception:
            preds = np.empty((0, 5), dtype=np.float32)

        if len(preds) > 0:
            preds = preds[preds[:, 4] >= conf_thresh]
        if len(preds) > 0:
            boxes: list[list[int]] = []
            scores: list[float] = []
            sx = fw / float(inp_w)
            sy = fh / float(inp_h)
            for cx, cy, bw, bh, conf in preds:
                x1 = int(round((cx - bw * 0.5) * sx))
                y1 = int(round((cy - bh * 0.5) * sy))
                w_px = max(1, int(round(bw * sx)))
                h_px = max(1, int(round(bh * sy)))
                boxes.append([x1, y1, w_px, h_px])
                scores.append(float(conf))

            idxs = cv2.dnn.NMSBoxes(boxes, scores, conf_thresh, 0.45)
            if len(idxs) > 0:
                for i in np.array(idxs).ravel():
                    bx, by, bw_p, bh_p = boxes[i]
                    x1 = max(0.0, float(bx))
                    y1 = max(0.0, float(by))
                    x2 = min(float(fw), float(bx + bw_p))
                    y2 = min(float(fh), float(by + bh_p))
                    w_r = (x2 - x1) / max(1, fw)
                    h_r = (y2 - y1) / max(1, fh)
                    if w_r < 0.03 or h_r < 0.04:
                        continue
                    eye_y_px = y1 + (y2 - y1) * 0.42
                    faces.append(
                        {
                            "x1": x1,
                            "y1": y1,
                            "x2": x2,
                            "y2": y2,
                            "cx": float(np.clip(((x1 + x2) * 0.5) / fw, 0.0, 1.0)),
                            "cy": float(np.clip(((y1 + y2) * 0.5) / fh, 0.0, 1.0)),
                            "eye_y": float(np.clip(eye_y_px / fh, 0.0, 1.0)),
                            "w_ratio": float(w_r),
                            "h_ratio": float(h_r),
                            "conf": scores[i],
                            "kind": 0.0,  # anime
                        }
                    )

    if not faces and allow_realistic:
        faces = _detect_yunet(frame_bgr, conf_thresh=max(0.55, conf_thresh))

    # Sort best face first: confidence * ideal medium/close size weight
    faces.sort(
        key=lambda f: f["conf"] * (1.0 if 0.14 <= f["h_ratio"] <= 0.68 else 0.72) * min(0.65, f["h_ratio"] + 0.15),
        reverse=True,
    )
    return faces


def score_character_expression(
    frame_bgr: np.ndarray,
    faces: list[dict[str, float]] | None = None,
    motion: float = 5.0,
) -> dict[str, Any]:
    """Score frame suitability for character expression Shorts (high score = crisp clear face + expression)."""
    if faces is None:
        faces = detect_faces_in_frame(frame_bgr)

    fh, fw = frame_bgr.shape[:2]
    small = cv2.resize(frame_bgr, (192, 108), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    brightness = float(np.mean(gray))
    contrast_sd = float(np.std(gray))
    overexp = float(np.mean(gray > 234))
    underexp = float(np.mean(gray < 20))

    if brightness < 24.0 or brightness > 205.0 or contrast_sd < 20.0 or overexp > 0.30 or underexp > 0.75:
        return {"score": 0.2, "has_face": False, "cx": 0.5, "eye_y": 0.45, "conf": 0.0}

    if faces:
        best = faces[0]
        x1 = max(0, int(best["x1"]))
        y1 = max(0, int(best["y1"]))
        x2 = min(fw, int(best["x2"]))
        y2 = min(fh, int(best["y2"]))
        crop = frame_bgr[y1:y2, x1:x2]
        if crop.size == 0:
            return {"score": 1.0, "has_face": False, "cx": 0.5, "eye_y": 0.45, "conf": 0.0}

        # Downscale face crop so sharpness & eye expression check stays ultra fast
        c_small = cv2.resize(crop, (96, 96), interpolation=cv2.INTER_AREA)
        c_gray = cv2.cvtColor(c_small, cv2.COLOR_BGR2GRAY)
        c_hsv = cv2.cvtColor(c_small, cv2.COLOR_BGR2HSV).astype(np.float32)

        sharp = float(cv2.Laplacian(c_gray, cv2.CV_32F).var())
        c_bright = float(np.mean(c_gray))
        c_std = float(np.std(c_gray))

        # Upper-half eye expression / glowing eye energy zone
        eye_band_gray = c_gray[12:56, 8:88]
        eye_contrast = float(np.std(eye_band_gray)) if eye_band_gray.size > 0 else 0.0
        eye_hsv = c_hsv[12:56, 8:88]
        glow_eye = float(np.mean((eye_hsv[..., 1] > 95) & (eye_hsv[..., 2] > 185))) if eye_hsv.size > 0 else 0.0

        h_r = best["h_ratio"]
        # Penalize zoomed-in cheek/chin macros (> 0.78) and tiny far-away background faces (< 0.11)
        if 0.15 <= h_r <= 0.65:
            size_score = 24.0
        elif 0.10 <= h_r < 0.15 or 0.65 < h_r <= 0.76:
            size_score = 16.0
        elif h_r > 0.76:
            size_score = 7.0
        else:
            size_score = 8.0

        # Penalize heavily clipped faces on the border
        margin_pen = 0.0
        if x1 <= fw * 0.015 or x2 >= fw * 0.985 or y1 <= fh * 0.01:
            margin_pen = 6.0

        sharp_score = min(sharp, 420.0) * 0.045
        expr_score = min(eye_contrast, 75.0) * 0.22 + glow_eye * 28.0 + (6.0 if 35.0 <= c_bright <= 205.0 and c_std > 22.0 else 0.0)
        motion_bonus = min(max(0.0, motion), 18.0) * 0.45
        multi_face_bonus = min(len(faces) - 1, 2) * 3.0

        total = best["conf"] * 56.0 + size_score + sharp_score + expr_score + motion_bonus + multi_face_bonus - margin_pen
        return {
            "score": float(max(45.0, total)),
            "has_face": True,
            "cx": best["cx"],
            "eye_y": best["eye_y"],
            "h_ratio": h_r,
            "conf": best["conf"],
        }

    # No face detected -> non-face action/aura fallback strictly capped below face shots
    hsv_s = cv2.cvtColor(small, cv2.COLOR_BGR2HSV).astype(np.float32)
    sat = hsv_s[..., 1] / 255.0
    val = hsv_s[..., 2] / 255.0
    vivid_ratio = float(np.mean((sat > 0.36) & (val > 0.25) & (val < 0.92)))
    non_face_score = vivid_ratio * 20.0 + min(max(0.0, motion), 18.0) * 0.6 + (contrast_sd / 64.0) * 6.0
    return {
        "score": float(min(36.0, non_face_score)),
        "has_face": False,
        "cx": 0.5,
        "eye_y": 0.45,
        "h_ratio": 0.0,
        "conf": 0.0,
    }


def _heuristic_subject_x(frames: list[np.ndarray]) -> float:
    """Fallback Sobel + saturation + skin column saliency when no face box is found."""
    h, w = frames[0].shape[:2]
    y0, y1 = int(h * 0.08), int(h * 0.88)
    scores_x = np.zeros(w, dtype=np.float32)
    for fr in frames[:6]:
        roi = fr[y0:y1, :]
        gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
        mag = np.sqrt(gx * gx + gy * gy)
        hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV).astype(np.float32)
        hue = hsv[..., 0]
        sat = hsv[..., 1] / 255.0
        val = hsv[..., 2] / 255.0
        mid_vis = np.exp(-((val - 0.52) ** 2) / 0.14)
        skin_mask = (((hue <= 20) | (hue >= 165)) & (sat > 0.14) & (sat < 0.68) & (val > 0.35)).astype(np.float32)
        col_score = (mag / (np.max(mag) + 1e-6)) * 0.50 + (sat * mid_vis) * 0.30 + skin_mask * 0.45
        scores_x += np.mean(col_score, axis=0)
    k = max(15, int(w * 0.12) | 1)
    smoothed = cv2.GaussianBlur(scores_x.reshape(1, -1), (k, 1), 0).ravel()
    center_bias = 1.0 - 0.18 * ((np.linspace(-1.0, 1.0, w)) ** 2)
    smoothed *= center_bias
    best_x = int(np.argmax(smoothed))
    return float(np.clip(best_x / max(1, w), 0.20, 0.80))


def estimate_subject_center(frames: list[np.ndarray]) -> tuple[float, float]:
    """Estimate optimal (cx, cy) centered cleanly on detected character faces & eyes."""
    if not frames:
        return (0.5, 0.45)

    h, w = frames[0].shape[:2]
    if h >= w:
        # Even for vertical clips, return eye_y if a face is detected so zoomed crops preserve eyes
        for fr in frames[:3]:
            faces = detect_faces_in_frame(fr)
            if faces:
                b = faces[0]
                return (b["cx"], float(np.clip(b["eye_y"] + 0.05, 0.22, 0.78)))
        return (0.5, 0.46)

    cxs: list[float] = []
    cys: list[float] = []
    weights: list[float] = []
    for fr in frames[:6]:
        faces = detect_faces_in_frame(fr)
        if faces:
            b = faces[0]
            wt = max(0.2, b["conf"]) * (1.2 if 0.14 <= b["h_ratio"] <= 0.70 else 0.75)
            cxs.append(b["cx"])
            # Position slightly below eyes so hair/crown fits above and chin/chest below
            cys.append(float(np.clip(b["eye_y"] + 0.06, 0.24, 0.72)))
            weights.append(wt)

    if cxs:
        w_arr = np.array(weights, dtype=np.float32)
        cx_avg = float(np.sum(np.array(cxs, dtype=np.float32) * w_arr) / np.sum(w_arr))
        cy_avg = float(np.sum(np.array(cys, dtype=np.float32) * w_arr) / np.sum(w_arr))
        return (float(np.clip(cx_avg, 0.14, 0.86)), float(np.clip(cy_avg, 0.24, 0.74)))

    return (_heuristic_subject_x(frames), 0.46)
