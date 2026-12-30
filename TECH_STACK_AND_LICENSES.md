# Ashu Studio AI — Tech Stack, Authors, Versions & Licenses
Updated: **2026-12-30** · 100% Local Processing (No Cloud API)

## 1. Core Backend, Media & Web Stack
| Tech / Library | Installed Version | Author / Org | Release / Era | License | Role in Project |
|---|---|---|---|---|---|
| Python | 3.12.10 | Python Software Foundation (Guido van Rossum) | 1991 (3.12: Oct 2023) | PSF-2.0 | Backend & AI engine |
| FastAPI | 0.168.0 | Sebastián Ramírez (`tiangolo`) | Dec 2018 | MIT | REST API & web routes |
| Uvicorn | 0.56.0 | Tom Christie / Encode | 2018 | BSD-3-Clause | Local ASGI server (`127.0.0.1:8000`) |
| Pydantic | 2.14.4 | Samuel Colvin | 2017 | MIT | Request validation |
| HTTPX | 0.29.0 | Tom Christie / Encode | 2019 | BSD-3-Clause | Ollama API calls & downloads |
| FFmpeg | 9.0.2-full_build (`gyan.dev`) | Fabrice Bellard & FFmpeg Team | Dec 2000 | GPL / LGPL | Hardware `h264_qsv` encode, mux, EQ & loudness |
| HTML5 / CSS3 / Vanilla JS | — | W3C / WHATWG | — | Open Web Standards | Zero-framework Light-Mode UI |

## 2. Computer Vision, Audio & AI Processing Libraries
| Library | Installed Version | Author / Org | Release / Era | License | Role in Project |
|---|---|---|---|---|---|
| ONNX Runtime | 1.31.1 | Microsoft | Dec 2018 | MIT | CPU inference for all 7 `.onnx` models |
| OpenCV (`cv2`) | 5.1.0 | Intel / OpenCV.org | 2000 | Apache-2.0 | Decode, 4:3 blur-BG, optical flow, LUT grade |
| NumPy | 2.5.4 | Travis Oliphant & NumPy Team | 2006 | BSD-3-Clause | Frame arrays & DSP math |
| SciPy | 1.18.1 | Enthought / SciPy Developers | 2001 | BSD-3-Clause | Audio filters & peak detection |
| Pillow (`PIL`) | 13.0.0 | Alex Clark & Contributors | 2010 | MIT-CMU | Viral titles & kinetic captions |
| faster-whisper | 1.2.1 | Guillaume Klein (SYSTRAN) | 2023 | MIT | Local STT + word timestamps |
| Librosa | 1.0.1 | Brian McFee & Dev Team | 2013 | ISC | BPM, beat grid & drop detection |
| SoundFile | 0.14.0 | Bastian Bechtold | 2013 | BSD-3-Clause | WAV read/write for VAD & SFX |
| PySceneDetect | 0.7.4 | Brandon Castellano | 2014 | BSD-3-Clause | Scene cut boundary detection |
| yt-dlp | 2026.12.12 | `yt-dlp` Community | 2021 | Unlicense | Music & reference study download |
| edge-tts | 7.4.3 | `ranygh` | 2021 | LGPL-3.0 / MIT | Neural voiceover hook mode |

## 3. Local ONNX AI Models (`models/` — 7 Active)
| Model File | Author / Source | Release / Era | License | Role |
|---|---|---|---|---|
| `anime_head_latest_s.onnx` | `deepghs` (`anime_head_detection`, YOLOv11s) | 2024–2025 | AGPL-3.0 / Check HF card | Side-profile & screaming anime heads |
| `anime_person_v1.3_s.onnx` | `deepghs` (`anime_person_detection`) | 2023–2024 | Check HF card | Full-body anime framing anchor |
| `anime_face_v1.4_n.onnx` | `deepghs` (`anime_face_detection`) | 2023–2024 | Check HF card | Fast anime face & eye fallback |
| `face_detection_yunet_2023mar.onnx` | OpenCV Zoo (Shiqi Yu et al.) | Mar 2023 | MIT | Realistic / 3D gaming faces |
| `yolov8n.onnx` | Ultralytics (Kalray HF ONNX) | Jan 2023 | AGPL-3.0 | Realistic gaming person fallback |
| `silero_vad.onnx` | Silero Team | 2020–2024 | MIT | Real speech vs SFX/music gating |
| `realesr_animevideov3.onnx` | Xintao Wang (`Real-ESRGAN`) | 2022 | BSD-3-Clause | 4K Cover Thumbnail sharpening |

## 4. Ollama Local AI Director Team (`Ollama v0.40.26` — MIT)
| Model | Author / Org | License | Role |
|---|---|---|---|
| `qwen3-vl:2b-instruct` | Alibaba Cloud (Qwen Team) | Apache-2.0 | Vision Director |
| `qwen2.5:3b` | Alibaba Cloud (Qwen Team) | Qwen License (check HF) | Quote Brain & top hook |
| `qwen3:8b` | Alibaba Cloud (Qwen Team) | Apache-2.0 | Viral Title, Description & SEO Tags |
| `moondream:latest` | `vikhyat` (Moondream) | Apache-2.0 | Fast Vision Scout fallback |

## 5. Fonts, SFX & Audio Notes
- **Poppins** (Indian Type Foundry / Google Fonts) — **SIL OFL 1.1**
- **Anton** (Vernon Adams / Google Fonts) — **SIL OFL 1.1**
- **Bebas Neue** (Ryoichi Tsunekawa / Dharma Type / Google Fonts) — **SIL OFL 1.1**
- **7 SFX WAVs (`storage/sfx/`):** Generated locally via Python (`NumPy` + `SoundFile`) — **100% original / royalty-free**.
- **15 Viral Phonk Tracks (`storage/music/`):** Belong to their respective artists/labels (`Kordhell`, `DVRST`, `INTERWORLD`, `Hensonn`, `MoonDeity`, `PlayaPhonk`, `Ghostface Playa`, `MUPP`, `LXST CXNTURY`, `Kaito Shoma`, etc.) — subject to YouTube Content-ID / music licensing on upload.
- **Custom Application Code (`Ashu Studio AI`):** Created locally on **2026-12-30**.
