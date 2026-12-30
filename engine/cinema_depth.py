"""Cinema HDR Auto-Exposure, LAB Depth Micro-Contrast, Emotional Tone & DIS Optical-Flow Twixtor Engine."""

from __future__ import annotations

import cv2
import numpy as np

_DIS_FLOW = None
_CLAHE_L = cv2.createCLAHE(clipLimit=1.65, tileGridSize=(8, 8))
_FLOW_LOCK_INIT = False


def _get_dis_flow():
    """Lazy-init OpenCV DIS Optical Flow (ULTRAFAST) for silky, ghost-free Twixtor slow-motion."""
    global _DIS_FLOW, _FLOW_LOCK_INIT
    if _FLOW_LOCK_INIT:
        return _DIS_FLOW
    _FLOW_LOCK_INIT = True
    try:
        if hasattr(cv2, "DISOpticalFlow_create"):
            preset = getattr(cv2, "DISOPTICAL_FLOW_PRESET_ULTRAFAST", 0)
            _DIS_FLOW = cv2.DISOpticalFlow_create(preset)
    except Exception:
        _DIS_FLOW = None
    return _DIS_FLOW


def apply_adaptive_exposure_and_depth(
    frame_bgr: np.ndarray,
    target_luma: float = 82.0,
    depth_strength: float = 0.42,
    lift_shadows: bool = True,
) -> np.ndarray:
    """Adaptively lift dark anime/gaming scenes into crystal-clear cinema HDR with natural skin & 3D depth.

    Prevents pitch-black void frames on dark dungeon/night scenes while keeping bright daylight scenes rich
    and un-washed. Operates in LAB space so hue & anime skin tones remain faithful.
    """
    if frame_bgr is None or frame_bgr.size == 0:
        return frame_bgr

    # Fast luminance estimate on downsampled copy
    sm = cv2.resize(frame_bgr, (128, 72), interpolation=cv2.INTER_AREA)
    gray_sm = cv2.cvtColor(sm, cv2.COLOR_BGR2GRAY).astype(np.float32)
    mean_l = float(np.mean(gray_sm))
    p50_l = float(np.percentile(gray_sm, 50))
    p90_l = float(np.percentile(gray_sm, 90))
    eff_l = mean_l * 0.55 + p50_l * 0.45

    # Compute smooth adaptive gamma + delicate shadow floor (visible detail + rich deep cinema contrast, NO milky haze!)
    gamma = 1.0
    toe_lift = 0.0
    if lift_shadows and eff_l < target_luma:
        deficit = (target_luma - eff_l) / max(1.0, target_luma)
        gamma = float(np.clip(1.0 - deficit * 0.48, 0.56, 0.96))
        toe_lift = float(np.clip(deficit * 0.022, 0.0, 0.020))
    elif eff_l > 168.0:
        # Bright glare frame -> gentle filmic pull-down so details never blow out
        excess = (eff_l - 168.0) / 87.0
        gamma = float(np.clip(1.0 + excess * 0.24, 1.0, 1.24))

    # Build fast 256-entry LUT (zero heavy float pow per pixel!)
    lut_x = np.linspace(0.0, 1.0, 256, dtype=np.float32)
    lut_y = np.power(np.clip(lut_x, 0.0, 1.0), gamma)
    if toe_lift > 0.002:
        # Soft velvety shadow floor lift without washing bright highlights
        lut_y = toe_lift + (1.0 - toe_lift) * lut_y
    # Gentle filmic highlight protection when p90 is very bright
    if p90_l > 218.0:
        lut_y = np.where(lut_y > 0.78, 0.78 + (lut_y - 0.78) / (1.0 + (lut_y - 0.78) * 1.6), lut_y)
    lut = np.clip(lut_y * 255.0, 0, 255).astype(np.uint8)
    lifted = cv2.LUT(frame_bgr, lut)

    # LAB-space gentle CLAHE micro-contrast strictly on L channel -> crisp 3D depth & eye sparkle!
    ds = float(np.clip(depth_strength, 0.0, 0.75))
    if ds > 0.04:
        lab = cv2.cvtColor(lifted, cv2.COLOR_BGR2LAB)
        l_ch, a_ch, b_ch = cv2.split(lab)
        l_enh = _CLAHE_L.apply(l_ch)
        l_out = cv2.addWeighted(l_ch, 1.0 - ds, l_enh, ds, 0)
        lifted = cv2.cvtColor(cv2.merge([l_out, a_ch, b_ch]), cv2.COLOR_LAB2BGR)

    # Subtle atmospheric cinema split-tone (warm highlights + airy deep slate-blue shadows, never dead black!)
    out_f = lifted.astype(np.float32) / 255.0
    lum = (0.114 * out_f[..., 0] + 0.587 * out_f[..., 1] + 0.299 * out_f[..., 2])[..., None]
    shadow_w = np.clip(1.0 - lum * 2.2, 0.0, 1.0)
    hi_w = np.clip((lum - 0.52) * 1.8, 0.0, 1.0)
    # Cool slate-indigo shadow tint (+0.025 B, +0.012 G) + subtle warm peach highlight (+0.018 R, +0.008 G)
    out_f[..., 0] = np.clip(out_f[..., 0] + shadow_w[..., 0] * 0.028 - hi_w[..., 0] * 0.008, 0.0, 1.0)
    out_f[..., 1] = np.clip(out_f[..., 1] + shadow_w[..., 0] * 0.012 + hi_w[..., 0] * 0.006, 0.0, 1.0)
    out_f[..., 2] = np.clip(out_f[..., 2] + hi_w[..., 0] * 0.020, 0.0, 1.0)
    return (out_f * 255.0).astype(np.uint8)


def twixtor_optical_flow_blend(
    frame_a: np.ndarray,
    frame_b: np.ndarray,
    alpha: float,
) -> np.ndarray:
    """Silky Twixtor-style slow-motion frame interpolation using OpenCV DIS Optical Flow.

    Falls back to frame_a cleanly across hard cuts or if flow fails, avoiding ghosting artifacts.
    """
    t = float(np.clip(alpha, 0.0, 1.0))
    if t <= 0.06:
        return frame_a
    if t >= 0.94:
        return frame_b

    h, w = frame_a.shape[:2]
    # Run flow at compact proxy resolution (~320px wide) for blazing speed on CPU
    pw = 320
    ph = max(64, int(round(h * (pw / max(1, w)))))
    sa = cv2.resize(frame_a, (pw, ph), interpolation=cv2.INTER_AREA)
    sb = cv2.resize(frame_b, (pw, ph), interpolation=cv2.INTER_AREA)

    # Hard-cut safety guard: never morph across two completely different shots!
    mad = float(np.mean(np.abs(sa.astype(np.float32) - sb.astype(np.float32))))
    if mad > 26.0:
        return frame_a if t < 0.5 else frame_b

    dis = _get_dis_flow()
    if dis is None:
        return cv2.addWeighted(frame_a, 1.0 - t, frame_b, t, 0)

    try:
        ga = cv2.cvtColor(sa, cv2.COLOR_BGR2GRAY)
        gb = cv2.cvtColor(sb, cv2.COLOR_BGR2GRAY)
        flow_sm = dis.calc(ga, gb, None)
        # Upscale flow vectors to full frame resolution
        scale_x = float(w) / float(pw)
        scale_y = float(h) / float(ph)
        flow = cv2.resize(flow_sm, (w, h), interpolation=cv2.INTER_LINEAR)
        flow[..., 0] *= scale_x
        flow[..., 1] *= scale_y

        # Clamp extreme spurious motion vectors to keep anime outlines razor-clean
        flow = np.clip(flow, -w * 0.08, w * 0.08)

        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        map_ax = xx - flow[..., 0] * t
        map_ay = yy - flow[..., 1] * t
        map_bx = xx + flow[..., 0] * (1.0 - t)
        map_by = yy + flow[..., 1] * (1.0 - t)

        wa = cv2.remap(frame_a, map_ax, map_ay, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
        wb = cv2.remap(frame_b, map_bx, map_by, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
        return cv2.addWeighted(wa, 1.0 - t, wb, t, 0)
    except Exception:
        return cv2.addWeighted(frame_a, 1.0 - t, frame_b, t, 0)


def is_frame_well_lit(frame_bgr: np.ndarray, min_mean: float = 38.0) -> bool:
    """Return True if frame has enough visible luminance & detail (never dead-black dungeon wall)."""
    if frame_bgr is None or frame_bgr.size == 0:
        return False
    sm = cv2.resize(frame_bgr, (96, 54), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(sm, cv2.COLOR_BGR2GRAY)
    mean_l = float(np.mean(gray))
    std_l = float(np.std(gray))
    p90 = float(np.percentile(gray, 90))
    # Allow dramatic dark scenes ONLY if there's real bright subject/eye detail (p90 > 115 & contrast > 26)
    if mean_l >= min_mean and std_l >= 18.0:
        return True
    if mean_l >= 24.0 and p90 >= 120.0 and std_l >= 28.0:
        return True
    return False
