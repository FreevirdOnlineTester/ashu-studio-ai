"""Studio-Grade Anime Vocal/OST Isolation via UVR Kim_Vocal_2 MDX-Net ONNX (Zero PyTorch Bloat!).

Separates pure character voice (acapella) from the anime episode's original background music
so Act 1 dialogue NEVER clashes with the Phonk bass bed! Runs fast on CPU for short 6-11s Act 1 clips.
"""

from __future__ import annotations

import subprocess
import tempfile
import threading
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf

MODEL_PATH = Path(__file__).resolve().parent.parent / "models" / "uvr_vocal_iso.onnx"

_LOCK = threading.Lock()
_SESS: Any = None
_TRIED = False

# Standard Kim_Vocal_2 MDX-Net parameters (verified against [B, 4, 3072, 256])
_SR = 44100
_N_FFT = 7680
_HOP = 1024
_DIM_F = 3072
_DIM_T = 256
_CHUNK_FRAMES = (_DIM_T - 1) * _HOP  # 261120 samples (~5.92s)
_WINDOW = np.hanning(_N_FFT).astype(np.float32)


def is_vocal_iso_ready() -> bool:
    return MODEL_PATH.exists() and MODEL_PATH.stat().st_size > 10_000_000


def _get_session() -> Any:
    global _SESS, _TRIED
    if _TRIED:
        return _SESS
    with _LOCK:
        if _TRIED:
            return _SESS
        _TRIED = True
        if not is_vocal_iso_ready():
            return None
        try:
            import onnxruntime as ort

            _SESS = ort.InferenceSession(str(MODEL_PATH), providers=["CPUExecutionProvider"])
        except Exception:
            _SESS = None
    return _SESS


def _stft_2d(sig: np.ndarray) -> np.ndarray:
    """Centered Hann-windowed STFT returning shape (F, T) complex64."""
    pad = _N_FFT // 2
    padded = np.pad(sig, (pad, pad), mode="reflect")
    n_frames = 1 + (len(padded) - _N_FFT) // _HOP
    # Strided framing (fast vectorized NumPy)
    stride = padded.strides[0]
    frames = np.lib.stride_tricks.as_strided(
        padded, shape=(n_frames, _N_FFT), strides=(_HOP * stride, stride)
    )
    spec = np.fft.rfft(frames * _WINDOW, axis=1).T  # (n_fft//2+1, n_frames)
    return spec.astype(np.complex64)


def _istft_2d(spec: np.ndarray, out_len: int) -> np.ndarray:
    """Overlap-add inverse STFT matching _stft_2d."""
    frames = np.fft.irfft(spec.T, n=_N_FFT, axis=1).astype(np.float32) * _WINDOW
    pad = _N_FFT // 2
    total = _N_FFT + (frames.shape[0] - 1) * _HOP
    y = np.zeros(total, dtype=np.float32)
    wsum = np.zeros(total, dtype=np.float32)
    win_sq = _WINDOW * _WINDOW
    for i in range(frames.shape[0]):
        s = i * _HOP
        y[s : s + _N_FFT] += frames[i]
        wsum[s : s + _N_FFT] += win_sq
    mask = wsum > 1e-6
    y[mask] /= wsum[mask]
    return y[pad : pad + out_len]


def _separate_chunk_stereo(sess: Any, stereo_2xn: np.ndarray) -> np.ndarray:
    """Run one MDX-Net chunk (2, <=_CHUNK_FRAMES) through Kim_Vocal_2 ONNX."""
    orig_len = stereo_2xn.shape[1]
    need_len = _CHUNK_FRAMES
    if orig_len < need_len:
        pad_r = need_len - orig_len
        chunk = np.pad(stereo_2xn, ((0, 0), (0, pad_r)), mode="constant")
    else:
        chunk = stereo_2xn[:, :need_len]

    spec_l = _stft_2d(chunk[0])
    spec_r = _stft_2d(chunk[1])
    # Fit exact DIM_T frames
    t_len = spec_l.shape[1]
    if t_len < _DIM_T:
        spec_l = np.pad(spec_l, ((0, 0), (0, _DIM_T - t_len)))
        spec_r = np.pad(spec_r, ((0, 0), (0, _DIM_T - t_len)))
    else:
        spec_l = spec_l[:, :_DIM_T]
        spec_r = spec_r[:, :_DIM_T]

    inp = np.stack([
        spec_l[:_DIM_F].real,
        spec_l[:_DIM_F].imag,
        spec_r[:_DIM_F].real,
        spec_r[:_DIM_F].imag,
    ], axis=0)[None, ...].astype(np.float32)

    out = sess.run(None, {"input": inp})[0][0]  # (4, 3072, 256)
    full_l = np.zeros((_N_FFT // 2 + 1, _DIM_T), dtype=np.complex64)
    full_r = np.zeros((_N_FFT // 2 + 1, _DIM_T), dtype=np.complex64)
    full_l[:_DIM_F] = out[0] + 1j * out[1]
    full_r[:_DIM_F] = out[2] + 1j * out[3]

    vl = _istft_2d(full_l, need_len)[:orig_len]
    vr = _istft_2d(full_r, need_len)[:orig_len]
    return np.stack([vl, vr], axis=0)


def isolate_anime_vocals_uvr(
    video_path: Path,
    out_wav: Path,
    start_s: float,
    dur_s: float,
    audio_idx: int = 0,
    keep_sfx_blend: float = 0.08,
) -> bool:
    """Extract & isolate clean Act 1 anime character voice (removes original episode OST!)."""
    sess = _get_session()
    if sess is None:
        return False
    with tempfile.TemporaryDirectory() as td:
        raw_wav = Path(td) / "raw.wav"
        r = subprocess.run([
            "ffmpeg", "-y", "-v", "error",
            "-ss", f"{max(0.0, start_s):.3f}", "-t", f"{max(0.5, dur_s):.3f}",
            "-i", str(video_path),
            "-map", f"0:a:{audio_idx}", "-vn", "-ac", "2", "-ar", str(_SR),
            str(raw_wav),
        ], capture_output=True, timeout=25)
        if r.returncode != 0 or not raw_wav.exists() or raw_wav.stat().st_size < 16000:
            return False

        try:
            audio, sr = sf.read(str(raw_wav), dtype="float32")
            if sr != _SR:
                return False
            if audio.ndim == 1:
                audio = np.stack([audio, audio], axis=1)
            mix = audio.T  # (2, N)
            n = mix.shape[1]
            # Overlap-add chunks with gentle 0.5s crossfade for seamless >5.9s dialogue windows!
            hop_c = _CHUNK_FRAMES - int(0.5 * _SR)
            acc = np.zeros_like(mix)
            wsum = np.zeros(n, dtype=np.float32)
            pos = 0
            while pos < n:
                end = min(n, pos + _CHUNK_FRAMES)
                seg = mix[:, pos:end]
                voc = _separate_chunk_stereo(sess, seg)
                w = np.ones(end - pos, dtype=np.float32)
                fade = min(int(0.25 * _SR), (end - pos) // 4)
                if pos > 0 and fade > 16:
                    w[:fade] = np.linspace(0.0, 1.0, fade, dtype=np.float32)
                if end < n and fade > 16:
                    w[-fade:] = np.linspace(1.0, 0.0, fade, dtype=np.float32)
                acc[:, pos:end] += voc * w[None, :]
                wsum[pos:end] += w
                if end >= n:
                    break
                pos += hop_c
            wsum = np.maximum(wsum, 1e-6)
            voc_out = acc / wsum[None, :]
            # Keep tiny 8% natural ambient/SFX blend so voice feels grounded, never robotic/empty
            blended = voc_out * (1.0 - keep_sfx_blend) + mix * keep_sfx_blend
            blended = np.clip(blended, -1.0, 1.0)
            out_wav.parent.mkdir(parents=True, exist_ok=True)
            sf.write(str(out_wav), blended.T, _SR, subtype="PCM_16")
            return out_wav.exists() and out_wav.stat().st_size > 16000
        except Exception:
            return False
