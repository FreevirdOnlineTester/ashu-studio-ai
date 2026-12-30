"""One-command setup script for Ashu Studio AI.

Downloads all 8 local ONNX AI models, 3 Google Display Fonts, and generates
the 8 royalty-free drop SFX WAV files so the GitHub repository stays lightweight.
Safe to re-run: existing files are skipped.
"""

from __future__ import annotations

import pathlib
import sys

import httpx
import numpy as np
import soundfile as sf

BASE_DIR = pathlib.Path(__file__).resolve().parent.parent
MODELS_DIR = BASE_DIR / "models"
FONTS_DIR = BASE_DIR / "storage" / "fonts"
SFX_DIR = BASE_DIR / "storage" / "sfx"
MUSIC_DIR = BASE_DIR / "storage" / "music"
MUSIC_SAFE_DIR = BASE_DIR / "storage" / "music_safe"
for _d in (MODELS_DIR, FONTS_DIR, SFX_DIR, MUSIC_DIR, MUSIC_SAFE_DIR):
    _d.mkdir(parents=True, exist_ok=True)

MODEL_URLS: dict[str, list[str]] = {
    "anime_head_latest_s.onnx": [
        "https://huggingface.co/deepghs/anime_head_detection/resolve/main/head_detect_v2.0_s_yv11/model.onnx",
    ],
    "anime_person_v1.3_s.onnx": [
        "https://huggingface.co/deepghs/anime_person_detection/resolve/main/person_detect_v1.3_s/model.onnx",
    ],
    "anime_face_v1.4_n.onnx": [
        "https://huggingface.co/deepghs/anime_face_detection/resolve/main/face_detect_v1.4_n/model.onnx",
    ],
    "face_detection_yunet_2023mar.onnx": [
        "https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx",
    ],
    "yolov8n.onnx": [
        "https://huggingface.co/Kalray/yolov8/resolve/main/yolov8n.onnx",
    ],
    "silero_vad.onnx": [
        "https://github.com/snakers4/silero-vad/raw/master/src/silero_vad/data/silero_vad.onnx",
        "https://huggingface.co/snakers4/silero-vad/resolve/main/silero_vad.onnx",
    ],
    "realesr_animevideov3.onnx": [
        "https://huggingface.co/tumuyan/realesr-animevideov3-onnx/resolve/main/realesr-animevideov3.onnx",
        "https://huggingface.co/spaces/Nick088/Real-ESRGAN_Pytorch/resolve/main/weights/realesr-animevideov3.onnx",
    ],
    "uvr_vocal_iso.onnx": [
        "https://huggingface.co/Politrees/UVR_resources/resolve/main/models/MDXNet/Kim_Vocal_2.onnx",
    ],
}

FONT_URLS: dict[str, str] = {
    "Poppins-ExtraBold.ttf": "https://github.com/google/fonts/raw/main/ofl/poppins/Poppins-ExtraBold.ttf",
    "Anton-Regular.ttf": "https://github.com/google/fonts/raw/main/ofl/anton/Anton-Regular.ttf",
    "BebasNeue-Regular.ttf": "https://github.com/google/fonts/raw/main/ofl/bebasneue/BebasNeue-Regular.ttf",
}


def download_file(client: httpx.Client, dest: pathlib.Path, urls: list[str], min_bytes: int = 20_000) -> bool:
    if dest.exists() and dest.stat().st_size >= min_bytes:
        print(f"  [SKIP] {dest.name} ({dest.stat().st_size / 1_048_576:.2f} MB)")
        return True
    for url in urls:
        try:
            print(f"  [GET ] {dest.name} ...")
            with client.stream("GET", url) as r:
                if r.status_code != 200:
                    continue
                tmp = dest.with_suffix(dest.suffix + ".part")
                with tmp.open("wb") as f:
                    for chunk in r.iter_bytes(65536):
                        f.write(chunk)
                if tmp.stat().st_size >= min_bytes:
                    tmp.replace(dest)
                    print(f"  [ OK ] {dest.name} ({dest.stat().st_size / 1_048_576:.2f} MB)")
                    return True
                tmp.unlink(missing_ok=True)
        except Exception as exc:
            print(f"  [WARN] {dest.name} failed from {url}: {exc}")
    print(f"  [MISS] {dest.name} — please retry or check internet.")
    return False


def generate_sfx_pack() -> None:
    sr = 44100
    rng = np.random.default_rng(7)

    def _save(name: str, data: np.ndarray) -> None:
        out = SFX_DIR / name
        if out.exists() and out.stat().st_size > 1000:
            print(f"  [SKIP] sfx/{name}")
            return
        arr = np.asarray(data, dtype=np.float32)
        peak = float(np.max(np.abs(arr))) or 1.0
        sf.write(str(out), np.clip(arr / peak * 0.88, -1.0, 1.0), sr, subtype="PCM_16")
        print(f"  [ OK ] sfx/{name}")

    # 1. drop_boom.wav
    t = np.linspace(0, 1.2, int(sr * 1.2), endpoint=False)
    freq = 135 * np.exp(-t * 6.0) + 32
    _save("drop_boom.wav", np.tanh(np.sin(2 * np.pi * np.cumsum(freq) / sr) * 2.0) * np.exp(-t * 3.2))

    # 2. whoosh.wav
    t = np.linspace(0, 0.55, int(sr * 0.55), endpoint=False)
    n = np.convolve(rng.standard_normal(len(t)), np.ones(12) / 12, mode="same")
    _save("whoosh.wav", n * np.sin(np.pi * t / 0.55) ** 2.0)

    # 3. heartbeat_riser.wav
    t = np.linspace(0, 1.8, int(sr * 1.8), endpoint=False)
    hb = np.zeros_like(t)
    for pos, amp in [(0.15, 0.55), (0.34, 0.35), (0.72, 0.72), (0.90, 0.45), (1.22, 0.90), (1.38, 0.58), (1.60, 1.0)]:
        dt = t - pos
        m = dt >= 0
        hb[m] += amp * np.exp(-dt[m] * 18.0) * np.sin(2 * np.pi * (62 - 22 * np.minimum(dt[m], 0.12) / 0.12) * dt[m])
    riser = np.convolve(rng.standard_normal(len(t)), np.ones(18) / 18, mode="same") * (t / 1.8) ** 2.4 * 0.25
    _save("heartbeat_riser.wav", hb + riser)

    # 4. reverse_cymbal.wav
    t = np.linspace(0, 1.1, int(sr * 1.1), endpoint=False)
    env = (t / 1.1) ** 3.2
    env[-220:] *= np.linspace(1.0, 0.0, 220)
    ring = np.sin(2 * np.pi * 4200 * t) * 0.08 + np.sin(2 * np.pi * 6350 * t) * 0.06
    _save("reverse_cymbal.wav", (np.diff(rng.standard_normal(len(t)), prepend=0) * 0.65 + ring) * env)

    # 5. sub_stop.wav
    t = np.linspace(0, 0.42, int(sr * 0.42), endpoint=False)
    freq = 140 * np.exp(-t * 8.5) + 28
    _save("sub_stop.wav", np.tanh(np.sin(2 * np.pi * np.cumsum(freq) / sr) * 1.8) * np.exp(-t * 5.2) * (1 - np.exp(-t * 180)))

    # 6. anime_shine.wav
    t = np.linspace(0, 0.9, int(sr * 0.9), endpoint=False)
    chime = sum(np.sin(2 * np.pi * f * t + i) * (0.4 / (i + 1)) for i, f in enumerate([1567.98, 2093.0, 2637.0, 3135.96, 4186.0]))
    _save("anime_shine.wav", chime * np.exp(-t * 3.8) * (1 - np.exp(-t * 95)))

    # 7. sword_hit.wav
    t = np.linspace(0, 0.55, int(sr * 0.55), endpoint=False)
    metal = (np.sin(2 * np.pi * 2450 * t) * 0.45 + np.sin(2 * np.pi * 3880 * t) * 0.35 + np.sin(2 * np.pi * 5920 * t) * 0.2) * np.exp(-t * 11.0)
    body = np.sin(2 * np.pi * (160 - 95 * np.minimum(t, 0.15) / 0.15) * t) * np.exp(-t * 16.0) * 0.8
    _save("sword_hit.wav", (np.diff(rng.standard_normal(len(t)), prepend=0) * 0.35 + metal * 0.6) * np.exp(-t * 22.0) * (1 - np.exp(-t * 450)) + body)

    # 8. ui_pop.wav
    t = np.linspace(0, 0.14, int(sr * 0.14), endpoint=False)
    freq = 580 * np.exp(-t * 28.0) + 180
    _save("ui_pop.wav", np.sin(2 * np.pi * np.cumsum(freq) / sr) * np.exp(-t * 36.0) * (1 - np.exp(-t * 600)))


def main() -> int:
    print("=== Ashu Studio AI — First-Time Asset Setup ===")
    with httpx.Client(follow_redirects=True, timeout=180.0) as client:
        print("\n[1/3] Downloading ONNX AI Models (~170 MB total)...")
        ok_m = sum(download_file(client, MODELS_DIR / fn, urls, min_bytes=150_000) for fn, urls in MODEL_URLS.items())
        print(f"Models ready: {ok_m}/{len(MODEL_URLS)}")

        print("\n[2/3] Downloading Google Display Fonts...")
        ok_f = sum(download_file(client, FONTS_DIR / fn, [u], min_bytes=20_000) for fn, u in FONT_URLS.items())
        print(f"Fonts ready: {ok_f}/{len(FONT_URLS)}")

    print("\n[3/3] Generating 8 Royalty-Free Pro Drop SFX WAVs...")
    generate_sfx_pack()
    print("\nSetup complete! Add your own music MP3s to storage/music_safe/ (or storage/music/) and launch start.bat.")
    return 0 if ok_m >= 6 else 1


if __name__ == "__main__":
    sys.exit(main())
