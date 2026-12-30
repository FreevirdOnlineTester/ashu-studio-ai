# Ashu Studio AI — Lean Local Models & Pro Editing Skills

100% local, zero cloud API cost. Only actively used models & fonts are kept.

## Active ONNX Models (`models/` — 7 models)
| Model | Purpose |
|---|---|
| `anime_head_latest_s.onnx` | `deepghs` YOLOv11s anime head detector (handles profiles, back views & screaming!) |
| `anime_person_v1.3_s.onnx` | `deepghs` anime full-body detector v1.3s (for framing anchor & cover selection) |
| `anime_face_v1.4_n.onnx` | Fast anime face & eye tracking fallback |
| `face_detection_yunet_2023mar.onnx` | Realistic & 3D gaming face tracking (`GTA 6`, `THE FINALS`, `ARC Raiders`) |
| `yolov8n.onnx` | Realistic/gaming full-body fallback |
| `silero_vad.onnx` | Neural Voice Activity Detection (separates real dialogue from SFX/music/screams) |
| `realesr_animevideov3.onnx` | Real-ESRGAN AnimeVideo v3 super-resolution (sharpens Peak-Aura Cover JPGs) |

## Viral Display Fonts (`storage/fonts/`)
`Anton-Regular.ttf` (primary viral kinetic captions) · `Poppins-ExtraBold.ttf` (fallback)

## Active Ollama AI Roles (`http://127.0.0.1:11434`)
- `qwen3-vl:2b-instruct` (vision director) · `qwen2.5:3b` (quote brain) · `qwen3:8b` (viral titles) · `moondream:latest` (fast vision scout)

## Core Editing Pipeline (`engine/`)
- `smart_camera.py`: 100% consistent `4:3` (`1080×810`) sharp foreground over same-video softly blurred `9:16` backdrop (zero blank bars, zero layout jumping!)
- `story_editor.py`: Contiguous `Story Arc -> Drop` & `Gaming Auto-Climax`, ALL-CAPS `Anton` kinetic captions, 7-SFX layered drops, Peak-Aura Cover JPG
- `pro_skills.py`: Silero VAD, Never-Repeat Scene Memory (`_used_scenes.json`), Auto Mood-to-Phonk Song Matcher
- `cinema_depth.py`: Adaptive shadow-lift HDR depth + DIS optical-flow Twixtor slow-mo

## Pro SFX Pack (`storage/sfx/` — 7 WAVs)
`drop_boom.wav`, `whoosh.wav`, `heartbeat_riser.wav`, `reverse_cymbal.wav`, `sub_stop.wav`, `anime_shine.wav`, `sword_hit.wav`
