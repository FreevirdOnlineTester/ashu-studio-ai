# Ashu Studio AI — Autonomous YouTube Shorts Director

![Local AI](https://img.shields.io/badge/100%25-Local%20%26%20Free-10b981?style=flat-square)
![Python](https://img.shields.io/badge/Python-3.10%2B-4f46e5?style=flat-square)
![FastAPI](https://img.shields.io/badge/FastAPI-Uvicorn-0ea5e9?style=flat-square)
![ONNX](https://img.shields.io/badge/ONNX%20Models-8%20Active-f59e0b?style=flat-square)
![License](https://img.shields.io/badge/License-MIT-64748b?style=flat-square)

**100% local, zero-cloud-API web app** that turns full anime episodes (`1080p MKV/MP4`) and gaming gameplay clips (`GTA 6`, `THE FINALS`, `ARC Raiders`, etc.) into high-retention vertical **`1080×1920` YouTube Shorts** — complete with **isolated anime vocals**, **viral kinetic captions**, **mood-matched Phonk drops**, **4K-sharpened covers**, and **SEO Title / Description / Tags / Pinned Comment**.

Built for **Ashu Plays (`@AshuPlays-hp`)** · Clean Light-Mode UI powered by Google Font **Poppins**.

---

## 📸 Screenshots

### 🎬 Studio Workspace (Auto-All Shorts + Safe Zone + Viral Upload Pack)
![Ashu Studio AI — Studio Tab](docs/screenshots/studio_ui.png)

### 🎨 Sample Output — Consistent `4:3` Bright Canvas Blur & Viral Typography
![Sample Output Styles](docs/screenshots/output_styles.jpg)

### ✨ Styles & Guide Tab
![Styles and Guide Tab](docs/screenshots/styles_guide.png)

### 🧠 Project & Tech Tab (Single Unified Live Stack & Licenses Table)
![Project and Tech Tab](docs/screenshots/project_tech.png)

---

## ✨ Key Features

- **Zero-Count Auto Generation:** Upload one or multiple episodes/clips (or paste a **YouTube URL** up to `15 min`) and click **`Auto-Generate All Viral Shorts`** — automatically finds and edits every strong, non-overlapping scene (up to `12` per batch) and streams them live into the UI.
- **3 Edit Modes:**
  - `🎬 Story Arc → Drop`: Contiguous `18–26s` dramatic scene (loud `-13 dB` voice buildup → drop → climax).
  - `🔥 AI Voice Hook`: Neural trailer voiceover (`edge-tts`) → sub-boom drop → aura montage.
  - `⚡ Pure Phonk`: Fast beat-synced cuts for high-BPM action & clutches.
- **Multi-Audio MKV Language Selector:** Choose `Auto`, `EN`, `HI`, or `JA` directly in Step 02.
- **Studio Vocal Isolation (`UVR Kim_Vocal_2` ONNX):** Strips original anime background music from Act 1 in ~`5s` on CPU (zero PyTorch bloat!) so dialogue never clashes with your Phonk drop.
- **Consistent `4:3` Bright Canvas Blur (`1080×810`):** Zero jarring layout jumps and zero chopped faces — paired with a natural bright CapCut-style same-video blurred backdrop.
- **Viral 2025–2026 Typography:**
  - Anime Dark Aura: Tracked kicker + glowing **Bebas Neue** title + ice-cyan active-word pill.
  - Shonen Fire/Hype: Blazing amber-gold title + gold active-word pill.
  - Gaming Clutches: Crisp floating **White Hook Pill** + emerald active-word pill.
  - Submagic/Hormozi **Anton** ALL-CAPS `2–3` word kinetic captions with spring pop-in.
- **Pro Retention Effects:**
  - Exact **Drop-to-Cut Snap** (`±0.85s`)
  - **2-frame Drop Flash + Micro RGB Split**
  - **`0.65s` Flow-Edit Velocity Dip** (`DISOpticalFlow` smooth slow-mo)
  - **Character Aura Rim-Glow** (Sobel edge bloom in scene accent color)
  - **Pattern-Interrupt Zoom** on long holds (`>2.4s`)
  - **Seamless Flash-Loop Ending** (`>100%` replay retention)
  - **8-SFX Layered Drop Mix + FFmpeg Sidechain Ducking** (`-9.0 dB` mastered output)
- **Built-in Creator Workflow:**
  - **Right-side vertical list** with **Title, Description, Tags & Hashtags, Pinned Comment** (each with 1-click Copy + `Copy All`).
  - **1-Click Fast Song Swap** (`~2s`, `-c:v copy` — no video re-encode!).
  - **`📱 Safe Zone` overlay toggle** to preview YouTube Shorts UI buttons before uploading.
  - **4K-Enhanced Cover JPG** (`Real-ESRGAN AnimeVideo v3`, prioritizes `YOLOv11s` anime heads over flame walls).
  - **Exports `.srt` Captions + `_timeline.json`** alongside every Short for CapCut / Premiere / DaVinci.
  - **1-Click YouTube Studio & Instagram Reels Share:**
    - **Zero-Key Mode (Day 1 Ready):** `▶ YT Studio` copies Title + Description + Tags + Pinned Comment and opens YouTube Studio; `◎ IG Reels` generates a native Reels caption (auto-removes `#shorts`, adds `#reels` hashtags) and opens Instagram.
    - **Official API Mode (Optional):** Connect **YouTube Data API v3** (`storage/secrets/youtube_client_secret.json`) to upload directly as a **Private Draft**, or configure **Meta Instagram Graph API** (`storage/secrets/social_config.json`, requires Business/Creator account + public HTTPS video URL). All credentials remain strictly local & gitignored in `storage/secrets/`.
  - **Never-Repeat Scene Memory** + **Live Feedback Loop (`🔥` / `😐`)** + **Cancel / Stop button** + **Completion Chime & Browser Notification**.
- **3 Clean Tabs:** `🎬 Studio` · `✨ Styles & Guide` · `🧠 Project & Tech` (single non-duplicate live version & license dashboard).

---

## 🚀 Quick Start (Windows 1-Click)

1. **Prerequisites** (one-time):
   - **Python 3.10+** — https://www.python.org/downloads/ *(check **"Add Python to PATH"**)*
   - **FFmpeg** — open PowerShell and run:
     ```powershell
     winget install Gyan.FFmpeg
     ```
2. **Download / Clone:**
   ```powershell
   git clone https://github.com/FreevirdOnlineTester/ashu-studio-ai.git
   cd ashu-studio-ai
   ```
3. **Double-click `Ashu_Studio_AI.bat`** *(or `start.bat`)*.
   - Automatically installs Python packages (`requirements.txt`).
   - Automatically runs `scripts/setup_models.py` to download the **8 ONNX AI models**, **3 Google Display Fonts**, and generate all **8 royalty-free SFX WAVs**.
   - Launches the server at **`http://127.0.0.1:8000`** and opens your browser automatically!

---

## 🛠️ Manual Setup (CLI / Cross-Platform)

```bash
git clone https://github.com/FreevirdOnlineTester/ashu-studio-ai.git
cd ashu-studio-ai

# 1. Create virtual environment (recommended)
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# Linux / macOS:
# source .venv/bin/activate

# 2. Install Python dependencies
pip install -r requirements.txt

# 3. Download 8 ONNX models + 3 fonts + generate 8 royalty-free SFX
python scripts/setup_models.py

# 4. Run the web app
python app.py
```

Open **`http://127.0.0.1:8000`** in your browser.

---

## 🧠 Optional: Local Ollama Multi-AI Director

The app works without Ollama, but installing **Ollama** (https://ollama.com) unlocks automatic **Vision Scene Ranking**, **Goosebumps Quote/Hook Selection**, and **High-CTR Title/Description/SEO Tags Generation**:

```powershell
ollama pull qwen3-vl:2b-instruct   # Vision Director (scene ranking)
ollama pull qwen2.5:3b             # Quote Brain & top hook line
ollama pull qwen3:8b               # Viral Title, Desc & SEO Tags writer
ollama pull moondream:latest       # Fast Vision Scout fallback
```

---

## 🎵 Adding Music (Important Copyright Note)

For legal/licensing reasons, **third-party copyrighted Phonk MP3s are not included** in this repository.

- **Monetization-safe (recommended):** Place royalty-free / copyright-safe tracks in **`storage/music_safe/`**. The app automatically prefers this folder and marks outputs with a green **`Safe Audio`** badge.
- **Custom library:** Drop your own `.mp3` / `.wav` tracks in **`storage/music/`**. The app automatically detects BPM and bass drops using `librosa` and caches them in `_beat_cache.json`.
- If no tracks are added, the app automatically synthesizes offline 808 Phonk beats.

---

## 🔗 Connect YouTube & Instagram (Upload & Share)

- **Day 1 (Zero API Keys Required):**
  - Click **`▶ YT Studio`** on any ready Short to copy Title + Description + Tags + Pinned Comment and open YouTube Studio.
  - Click **`◎ IG Reels`** on any ready Short to copy a native Instagram Reels caption (auto-removes `#shorts`, adds `#reels` hashtags) and open Instagram.
- **Official YouTube Data API v3 (Direct Private Draft Upload):**
  1. `google-api-python-client` & `google-auth-oauthlib` are included in `requirements.txt` (auto-installed by `Ashu_Studio_AI.bat`).
  2. Download **OAuth 2.0 Desktop** JSON from Google Cloud Console (enable **YouTube Data API v3**).
  3. Open **`🧠 Project & Tech`** → click **`📄 Upload OAuth JSON`** → click **`Connect YouTube`** to sign in once! *(Also accessible from the **`🔗 Connect YT/IG`** button in `Studio`.)*
- **Official Meta Instagram Graph API (Direct Reels Publish):**
  - Requires an **Instagram Business/Creator account**, long-lived Meta Graph API token, and a **public HTTPS base URL** pointing at `/media/renders/<file>` (local `127.0.0.1` videos cannot be pulled by Meta servers directly).
  - Configure inside **`🧠 Project & Tech`** → **`Save Instagram`**. All credentials stay local & gitignored in `storage/secrets/`.

---

## ⚡ Hardware Notes

- Runs **100% on CPU** (no NVIDIA GPU required; tested on Intel `i5-12400`, `32 GB RAM`).
- Automatically detects **Intel QuickSync (`h264_qsv`)** for fast hardware H.264 encoding, falling back cleanly to `libx264`.
- Typical `24s` `1080×1920` `30fps` Short renders in **`~45–75 seconds`**.

---

## 📁 Project Structure

```text
ashu-studio-ai/
├── Ashu_Studio_AI.bat          # 1-click Windows launcher (auto-setup + browser open)
├── start.bat                   # Shortcut calling Ashu_Studio_AI.bat
├── app.py                      # FastAPI backend & auto-all render pipeline
├── requirements.txt            # Python dependencies
├── scripts/
│   └── setup_models.py         # Downloads 8 ONNX models, 3 fonts & generates 8 SFX
├── engine/
│   ├── story_editor.py         # Story Arc / Gaming Climax, FX, SRT & fast song swap
│   ├── smart_camera.py         # Consistent 4:3 bright canvas blur + YOLOv11s anchor
│   ├── viral_typography.py     # Top hook titles & Submagic/Hormozi pill captions
│   ├── vocal_iso.py            # UVR Kim_Vocal_2 ONNX vocal/OST isolation
│   ├── pro_skills.py           # Silero VAD, Never-Repeat memory, Mood-to-Phonk
│   ├── ollama_director.py      # Multi-model local Ollama director
│   ├── cinema_depth.py         # Adaptive shadow-lift HDR + DIS optical flow
│   ├── anime_upscaler.py       # Real-ESRGAN AnimeVideo v3 ONNX upscaler
│   ├── face_detector.py        # Anime Face + OpenCV YuNet detector
│   ├── moment_analyzer.py      # Episode audio energy & motion scanner
│   ├── phonk_library.py        # Beat/drop analyzer & offline synth fallback
│   ├── renderer.py             # Pure Phonk / AI Voice Hook renderer
│   ├── presets.py              # 21 channel-tuned category presets
│   ├── vfx.py                  # Color grades, beat motion & overlays
│   ├── voice_hooks.py          # edge-tts neural trailer voiceover generator
│   └── social_publisher.py     # YouTube Data API v3 & Instagram Graph API publisher
├── static/
│   ├── index.html              # 3-tab Light-Mode Poppins web UI
│   ├── styles.css
│   └── app.js
├── tests/
│   └── smoke_test.py           # Automated syntax, asset & API smoke tests
├── models/                     # Populated by setup_models.py (gitignored)
├── storage/                    # Uploads, renders, music, sfx, fonts (gitignored)
├── TECH_STACK_AND_LICENSES.md  # Full authors, versions, dates & licenses
├── EDIT_SKILLS.md              # Active local models & skills inventory
└── LICENSE                     # MIT License
```

---

## 🧪 Verification / Tests

```powershell
# Syntax & asset check
python tests/smoke_test.py

# Full live API check (while app is running)
python tests/smoke_test.py --api

# Fresh start: clear uploads, renders, previews & scene memory (keeps models/music/SFX/fonts)
python scripts/reset_cache.py
```

---

## 📜 License & Credits

- Custom app code is released under the **MIT License** — see [LICENSE](LICENSE).
- Third-party libraries, ONNX models, Ollama models, and Google Fonts carry their respective open-source/community licenses — see [TECH_STACK_AND_LICENSES.md](TECH_STACK_AND_LICENSES.md).
- Users are responsible for complying with copyright rules for any uploaded videos or music.
