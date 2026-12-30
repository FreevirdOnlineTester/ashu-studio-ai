const state = {
  categories: [],
  category: "demon_slayer",
  videos: [],
  quality: "fast",
  audioLang: "auto",
  editStyle: "dialogue_aura",
  pollTimer: null,
  activeJobId: null,
  isUploading: false,
  lastOutputFiles: [],
  allHistory: [],
  social: { youtube_connected: false, instagram_configured: false, instagram_public_url_set: false },
};

const $ = (s) => document.querySelector(s);
const $$ = (s) => Array.from(document.querySelectorAll(s));

async function api(url, opts = {}) {
  const res = await fetch(url, opts);
  if (!res.ok) {
    let msg = `Error ${res.status}`;
    try {
      const d = await res.json();
      msg = d.detail || msg;
    } catch {}
    throw new Error(msg);
  }
  return res.json();
}

async function init() {
  bindEvents();
  const [catData, aiData, socData] = await Promise.all([
    api("/api/categories"),
    api("/api/ai-status").catch(() => null),
    api("/api/social/status").catch(() => null),
    loadVideos(),
    loadHistory(),
  ]);
  if (socData) renderSocialStatus(socData);
  state.categories = catData.categories || [];
  renderCategories();
  updateGoButton();

  const txt = $("#ollamaBadgeTxt");
  const modTxt = $("#modelsBadgeTxt");
  if (txt && aiData) {
    const nOllama = aiData.ollama?.installed?.length || 0;
    txt.textContent = aiData.ollama?.running
      ? `Ollama Multi-AI (${nOllama} models)`
      : "Local AI Ready";
  }
  if (modTxt && aiData) {
    const nModels = aiData.models?.length || 0;
    const nSfx = aiData.sfx_count || 0;
    modTxt.textContent = `${nModels} ONNX · ${nSfx} SFX · Never-Repeat`;
  }
  if (aiData) renderStackTab(aiData);
  const fxEl = $("#fxGuideGrid");
  if (fxEl) {
    fxEl.innerHTML = FX_RETENTION_GUIDE.map(([ico, title, desc]) =>
      `<div class="skill-box"><div class="skill-ico">${ico}</div><div class="skill-title">${title}</div><div class="skill-desc">${desc}</div></div>`
    ).join("");
  }
}

const FX_RETENTION_GUIDE = [
  ["⚡", "Drop Flash + Micro RGB Split", "Exact Phonk drop cut aur top 2 hardest hits pe 2-frame crisp white flash + tiny chromatic aberration (sirf video box ke andar, zero blur!)."],
  ["🌊", "Flow-Edit Velocity Dip", "DIS Optical Flow se drop ke baad 0.65s smooth 0.58× slow-mo dip phir snappy real-time catch-up (After Effects Flow Edit look)."],
  ["🔁", "Seamless Loop Flash Ending", "Sleepy fade-to-black ke bajaye last 4 frames crisp bass-flash pe khatam hokar 0.0s se jud jaate hain → >100% replay retention!"],
  ["🎯", "Pattern-Interrupt Zoom", "Agar koi single shot 2.4s se zyada hold kare to har 2.2s pe subtle 1.00 → 1.03 snap push viewer ka focus reset karta hai."],
  ["🔔", "Hook Title UI Pop SFX", "0.04s pe top hook title enter hote waqt soft tactile ui_pop.wav (-20 dB) premium feel deta hai."],
  ["✨", "Character Aura Rim-Glow", "Drop ke pehle 2.2s mein scene accent color (cyan / gold / emerald) mein Sobel edge rim-glow pulse karta hai."],
  ["🔗", "Direct YouTube URL Import", "Trailer/gameplay/clip download kiye bina direct URL paste karo (yt-dlp max 15m) aur seedha queue mein edit karo."],
  ["📝", "SRT + Timeline JSON Export", "Har MP4 ke saath standard .srt subtitle file aur _timeline.json save hota hai CapCut / Premiere / DaVinci mein tweak karne ke liye."],
];

const PRO_SKILLS_GUIDE = [
  ["🎬", "Story Arc & Gaming Climax", "story_editor.py", "Anime mein contiguous dialogue buildup → drop → climax pick karta hai; gaming mein explosions/gunshots/clutch spikes."],
  ["📐", "Consistent 4:3 Blur-BG", "smart_camera.py", "0.0s se end tak exact 1080×810 sharp frame + same-video blurred ambient glow — zero jumping, zero blank bars."],
  ["🔤", "Viral Typography Engine", "viral_typography.py", "Bebas Neue dual-font header / Gaming white hook pill + Submagic/Hormozi Anton active-word glowing pill with spring pop."],
  ["🎵", "Auto Mood-to-Phonk Matcher", "pro_skills.py", "Emotional scenes → slowed reverb, dark aura → Murder In My Mind, fights/gaming → Brazilian Phonk auto-select karta hai."],
  ["🔊", "7-SFX Layered Drop Master", "storage/sfx/", "Heartbeat riser, reverse cymbal, sub-stop, whoosh, drop boom aur anime shine/sword hit ko -13dB voice / -9.5dB Phonk ke saath mix karta hai."],
  ["🔁", "Never-Repeat Scene Memory", "_used_scenes.json", "Har video ke used timestamps yaad rakhta hai taaki next run pe hamesha brand-new scene bane."],
  ["⚡", "Auto-Count All Unique Shorts", "app.py", "Koi count selector nahi — episode/clip scan karke saare strong non-overlapping Shorts (max 12) ek click mein bana deta hai."],
  ["🎙️", "Whisper Base Word Timing", "faster-whisper", "Exact spoken word timestamps aur clean 2–3 word phrase chunks nikalta hai (+1.1s tail padding so words never clip)."],
  ["🌅", "HDR Cinema Shadow Depth", "cinema_depth.py", "Dark scenes ko LAB/gamma adaptive lift se rescue karta hai bina highlights uddaye, plus QSV hardware encoding."],
];

function renderStackTab(aiData) {
  const models = aiData.models || [];
  const ollama = aiData.ollama || {};
  const roles = ollama.roles || {};
  const musicList = aiData.music_list || [];
  const sfxList = aiData.sfx_list || [];
  const fontsList = aiData.fonts_list || [];
  const pySkills = aiData.skills || {};

  // 1. Compact Creator KPI pills
  $("#stackKpis").innerHTML = `
    <div class="ckpi"><b>${models.length}</b><span>ONNX Models</span></div>
    <div class="ckpi"><b>${ollama.running ? Object.keys(roles).length : 0}</b><span>Ollama Roles</span></div>
    <div class="ckpi"><b>${musicList.length}</b><span>Phonk Tracks</span></div>
    <div class="ckpi"><b>${sfxList.length}</b><span>Drop SFX</span></div>
  `;

  // 2. SINGLE unified table — every model, library, font & SFX listed EXACTLY ONCE!
  const isModelOn = (fn) => models.includes(fn);
  const roleModel = (k) => roles[k] || "";
  const isPyOn = (k) => Boolean(pySkills[k]);
  const sfxNames = sfxList.map((s) => s.replace(".wav", "")).join(", ") || "drop_boom, whoosh";
  const fontNames = fontsList.map((f) => f.replace(".ttf", "")).join(", ") || "Anton, BebasNeue, Poppins";

  const groups = [
    [`AI Vision & Audio Models (${models.length} Active ONNX)`, [
      ["anime_head_latest_s.onnx", "YOLOv11s", "deepghs (HF) · 2024–25", "AGPL-3.0 / HF*", "Side-profile & screaming anime heads lock karta hai", isModelOn("anime_head_latest_s.onnx")],
      ["anime_person_v1.3_s.onnx", "v1.3s", "deepghs (HF) · 2023–24", "Check HF*", "Wide & group fight shots mein full anime body framing anchor", isModelOn("anime_person_v1.3_s.onnx")],
      ["anime_face_v1.4_n.onnx", "v1.4n", "deepghs (HF) · 2023–24", "Check HF*", "Fast anime close-up face & eye fallback tracker", isModelOn("anime_face_v1.4_n.onnx")],
      ["face_detection_yunet_2023mar.onnx", "2023mar", "OpenCV Zoo (Shiqi Yu) · Mar 2023", "MIT", "GTA 6, THE FINALS, ARC Raiders 3D/realistic faces", isModelOn("face_detection_yunet_2023mar.onnx")],
      ["yolov8n.onnx", "v8n", "Ultralytics / Kalray · Jan 2023", "AGPL-3.0", "Realistic gaming & non-anime person fallback", isModelOn("yolov8n.onnx")],
      ["silero_vad.onnx", "v5", "Silero Team · 2020–24", "MIT", "Real dialogue ko screams/SFX/music se alag karta hai", isModelOn("silero_vad.onnx")],
      ["realesr_animevideov3.onnx", "v3", "Xintao Wang · 2022", "BSD-3-Clause", "Hero Cover Thumbnail JPG ko 4K crisp banata hai", isModelOn("realesr_animevideov3.onnx")],
      ["uvr_vocal_iso.onnx (Kim_Vocal_2)", "MDX-Net", "UVR5 / KimberleyJSN · 2023", "MIT", "Anime OST music hata kar pure character voice (acapella) nikalta hai", Boolean(aiData.vocal_iso_ready)],
    ]],
    ["Ollama Local Director Team (Ollama v0.40.26 · MIT)", [
      [roleModel("vision_director") || "qwen3-vl:2b-instruct", "2B", "Alibaba Cloud (Qwen) · 2025", "Apache-2.0", "Vision Director — best aura scenes visually rank karta hai", Boolean(roleModel("vision_director"))],
      [roleModel("quote_brain") || "qwen2.5:3b", "3B", "Alibaba Cloud (Qwen) · 2024", "Qwen License*", "Quote Brain — goosebumps dialogue & top hook pick karta hai", Boolean(roleModel("quote_brain"))],
      [roleModel("title_writer") || "qwen3:8b", "8B", "Alibaba Cloud (Qwen) · 2025", "Apache-2.0", "Viral Title, Description & 8–10 SEO tags likhta hai", Boolean(roleModel("title_writer"))],
      [roleModel("vision_scout") || "moondream:latest", "1.8B", "vikhyat (Moondream) · 2024", "Apache-2.0", "Fast Vision Scout & lightweight backup check", Boolean(roleModel("vision_scout"))],
    ]],
    ["Core Backend, Media & AI Libraries", [
      ["Python", "3.12.10", "PSF · 1991 (3.12: 2023)", "PSF-2.0", "Main backend & editing engine", true],
      ["FastAPI", aiData.tech_versions?.fastapi || "0.168.0", "Sebastián Ramírez · 2018", "MIT", "REST API & web server routes", true],
      ["Uvicorn", aiData.tech_versions?.uvicorn || "0.56.0", "Tom Christie / Encode · 2018", "BSD-3-Clause", "Local server (127.0.0.1:8000)", true],
      ["Pydantic / HTTPX", `${aiData.tech_versions?.pydantic || "—"} / ${aiData.tech_versions?.httpx || "—"}`, "S. Colvin / T. Christie", "MIT / BSD-3", "Validation & local Ollama HTTP calls", true],
      ["FFmpeg", "9.0.2-full", "FFmpeg Team · 2000", "GPL / LGPL", "Hardware h264_qsv encode, sidechain duck, mux & EQ", true],
      ["ONNX Runtime", aiData.tech_versions?.["onnxruntime"] || "—", "Microsoft · 2018", "MIT", `CPU runtime for all ${models.length} ONNX models`, isPyOn("onnxruntime")],
      ["OpenCV (cv2)", aiData.tech_versions?.opencv || "—", "Intel / OpenCV.org · 2000", "Apache-2.0", "Frame decode, 4:3 blur-BG, optical flow & LUTs", isPyOn("cv2")],
      ["NumPy / SciPy", `${aiData.tech_versions?.numpy || "—"} / ${aiData.tech_versions?.scipy || "—"}`, "Oliphant / SciPy Devs · 2001+", "BSD-3-Clause", "Matrix video ops & audio DSP filters", true],
      ["Pillow (PIL)", aiData.tech_versions?.pillow || "—", "Alex Clark & Team · 2010", "MIT-CMU", "Viral top hook title & kinetic caption drawing", true],
      ["faster-whisper", `${aiData.tech_versions?.["faster-whisper"] || "—"} (${aiData.whisper_model || "small"})`, "Guillaume Klein · 2023", "MIT", "Local speech-to-text + word timestamps", isPyOn("faster_whisper")],
      ["Librosa", aiData.tech_versions?.librosa || "—", "Brian McFee & Team · 2013", "ISC", "BPM detection, beat grid & Phonk drop timing", isPyOn("librosa")],
      ["SoundFile", aiData.tech_versions?.soundfile || "—", "Bastian Bechtold · 2013", "BSD-3-Clause", "WAV read/write for VAD & SFX", isPyOn("soundfile")],
      ["PySceneDetect", aiData.tech_versions?.scenedetect || "—", "Brandon Castellano · 2014", "BSD-3-Clause", "Clean shot cut boundary detection", isPyOn("scenedetect")],
      ["yt-dlp / edge-tts", `${aiData.tech_versions?.["yt-dlp"] || "—"} / ${aiData.tech_versions?.["edge-tts"] || "—"}`, "yt-dlp / ranygh · 2021", "Unlicense / LGPL", "Phonk research & neural voiceover hook mode", true],
      ["auto-editor", aiData.tech_versions?.["auto-editor"] || "31.14.0", "WyattBlue · 2020", "Unlicense", "Dead-air / silent pause trimming skill", Boolean(aiData.auto_editor_ready)],
      ["HTML5 / CSS3 / JS", "Vanilla", "W3C / WHATWG", "Open Standard", "Zero-framework Light-Mode Poppins UI", true],
    ]],
    ["Fonts & Original Audio Assets", [
      ["Display Fonts", `${fontsList.length} TTFs`, "Google Fonts (ITF / V. Adams / Dharma)", "SIL OFL 1.1", fontNames, true],
      ["Pro Drop SFX Pack", `${sfxList.length} WAVs`, "Generated locally (NumPy) · 2026-12-30", "100% Original", sfxNames, true],
    ]],
  ];

  const licEl = $("#licensesWrap");
  if (licEl) {
    licEl.innerHTML = `
      <div class="lic-scroll">
        <table class="lic-tbl">
          <thead><tr><th>Name</th><th>Version</th><th>Author / Release</th><th>License</th><th>Role / Kaam</th><th>Status</th></tr></thead>
          <tbody>
            ${groups.map(([gName, rows]) => `
              <tr class="lic-grp"><td colspan="6">${gName}</td></tr>
              ${rows.map(([n, v, a, l, role, on]) => `
                <tr>
                  <td>${n}</td>
                  <td>${v}</td>
                  <td>${a}</td>
                  <td><span class="lic-badge">${l}</span></td>
                  <td>${role}</td>
                  <td><span class="${on ? "pill-on" : "pill-off"}">${on ? "ACTIVE" : "OFF"}</span></td>
                </tr>
              `).join("")}
            `).join("")}
          </tbody>
        </table>
      </div>
      <div class="lic-note">
        <strong>Note:</strong> Community fine-tunes marked <b>*</b> (Ultralytics / Qwen) should be checked on Hugging Face before commercial redistribution. Downloaded Phonk tracks below belong to their respective artists/labels and may trigger YouTube Content-ID claims. Full copy saved in <code>TECH_STACK_AND_LICENSES.md</code>.
      </div>
    `;
  }

  // 3. Editing pipeline skills (zero duplicate model rows)
  $("#skillsGrid").innerHTML = PRO_SKILLS_GUIDE.map(([ico, title, file, desc]) =>
    `<div class="skill-box"><div class="skill-ico">${ico}</div><div class="skill-title">${title}</div><div class="skill-file">${file}</div><div class="skill-desc">${desc}</div></div>`
  ).join("");

  // 4. Viral Phonk music library
  $("#musicTableWrap").innerHTML = `
    <table class="music-tbl">
      <thead><tr><th>Track</th><th>BPM</th><th>Drop</th><th>Length</th></tr></thead>
      <tbody>${musicList.map((t) => `<tr><td>${t.title}</td><td class="num">${t.bpm || "—"}</td><td class="num">${Number(t.drop_at || 0).toFixed(1)}s</td><td>${Number(t.duration || 0).toFixed(0)}s</td></tr>`).join("")}</tbody>
    </table>
  `;
}

function renderCategories() {
  const grid = $("#categoryGrid");
  grid.innerHTML = "";

  const makeCard = (c) => {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = `cat-card ${c.id === state.category ? "active" : ""}`;
    btn.innerHTML = `
      <span class="cat-emoji">${c.emoji}</span>
      <div class="cat-text">
        <div class="cat-name">${c.label}</div>
      </div>
    `;
    btn.onclick = () => {
      state.category = c.id;
      renderCategories();
    };
    return btn;
  };

  const animeCats = state.categories.filter((c) => (c.group || "anime") === "anime");
  const gamingCats = state.categories.filter((c) => c.group === "gaming");

  if (animeCats.length) {
    const h = document.createElement("div");
    h.className = "cat-group-label";
    h.textContent = "ANIME EDITS";
    grid.appendChild(h);
    animeCats.forEach((c) => grid.appendChild(makeCard(c)));
  }
  if (gamingCats.length) {
    const h = document.createElement("div");
    h.className = "cat-group-label";
    h.textContent = "GAMING CLUTCHES";
    grid.appendChild(h);
    gamingCats.forEach((c) => grid.appendChild(makeCard(c)));
  }
}

async function loadVideos() {
  const data = await api("/api/videos");
  state.videos = data.videos || [];
  renderFiles();
  updateGoButton();
}

function renderFiles() {
  const list = $("#fileList");
  list.innerHTML = "";
  $("#btnClearUploads")?.classList.toggle("hidden", state.videos.length < 2);
  for (const v of state.videos) {
    const row = document.createElement("div");
    row.className = "file-chip";
    row.innerHTML = `
      <img src="${v.thumb_url || ""}" alt="" />
      <div class="file-info">
        <div class="file-name" title="${v.filename}">${v.filename}</div>
        <div class="file-meta">${v.width}×${v.height} · ${formatDur(v.duration)}</div>
      </div>
      <button type="button" class="file-rm" title="Remove">✕</button>
    `;
    row.querySelector(".file-rm").onclick = async () => {
      await api(`/api/videos/${encodeURIComponent(v.filename)}`, { method: "DELETE" });
      await loadVideos();
    };
    list.appendChild(row);
  }
}

function formatDur(sec) {
  const s = Math.round(Number(sec || 0));
  if (s < 60) return `${s}s`;
  return `${Math.floor(s / 60)}m ${String(s % 60).padStart(2, "0")}s`;
}

function updateGoButton() {
  const btn = $("#btnAutoEdit");
  btn.disabled = state.isUploading || state.videos.length === 0;
  if (state.isUploading) {
    btn.textContent = "Uploading footage...";
  } else if (state.videos.length === 0) {
    btn.textContent = "Upload a video to start";
  } else {
    btn.textContent = "✨ Auto-Generate All Viral Shorts";
  }
}

function updateStageChips(stageText) {
  const t = (stageText || "").toLowerCase();
  const order = ["scan", "vad", "camera", "phonk", "render", "title"];
  let activeIdx = 0;
  if (t.includes("title") || t.includes("mastering")) activeIdx = 5;
  else if (t.includes("rendering") || t.includes("mixing") || t.includes("editing")) activeIdx = 4;
  else if (t.includes("phonk") || t.includes("beat") || t.includes("mood")) activeIdx = 3;
  else if (t.includes("camera") || t.includes("yolov8") || t.includes("u2net") || t.includes("atomic")) activeIdx = 2;
  else if (t.includes("whisper") || t.includes("vad") || t.includes("voice") || t.includes("ollama")) activeIdx = 1;
  else if (t.includes("scan") || t.includes("analys") || t.includes("clutch") || t.includes("spike")) activeIdx = 0;
  if (t.includes("done")) activeIdx = 6;

  $$("#stageChips span").forEach((el) => {
    const idx = order.indexOf(el.dataset.s);
    el.classList.toggle("done", idx < activeIdx);
    el.classList.toggle("active", idx === activeIdx);
  });
}

async function uploadFiles(files) {
  if (!files || !files.length) return;
  state.isUploading = true;
  updateGoButton();
  try {
    const fd = new FormData();
    for (const f of files) fd.append("files", f);
    await api("/api/videos/upload", { method: "POST", body: fd });
    await loadVideos();
  } catch (err) {
    alert(`Upload failed: ${err.message}`);
  } finally {
    state.isUploading = false;
    updateGoButton();
  }
}

function _playDoneChime(count) {
  try {
    const ctx = new (window.AudioContext || window.webkitAudioContext)();
    [523.25, 659.25, 783.99].forEach((freq, i) => {
      const o = ctx.createOscillator();
      const g = ctx.createGain();
      o.type = "sine";
      o.frequency.value = freq;
      g.gain.setValueAtTime(0.001, ctx.currentTime + i * 0.09);
      g.gain.exponentialRampToValueAtTime(0.11, ctx.currentTime + i * 0.09 + 0.03);
      g.gain.exponentialRampToValueAtTime(0.0001, ctx.currentTime + i * 0.09 + 0.45);
      o.connect(g);
      g.connect(ctx.destination);
      o.start(ctx.currentTime + i * 0.09);
      o.stop(ctx.currentTime + i * 0.09 + 0.48);
    });
  } catch {}
  if ("Notification" in window && Notification.permission === "granted") {
    try { new Notification("Ashu Studio AI", { body: `${count} viral Short${count > 1 ? "s" : ""} ready to download!` }); } catch {}
  }
}

async function startAutoEdit() {
  if (!state.videos.length) return;
  if ("Notification" in window && Notification.permission === "default") {
    try { Notification.requestPermission(); } catch {}
  }
  const btn = $("#btnAutoEdit");
  btn.disabled = true;
  btn.textContent = "⏳ Directing your Short...";
  $("#progressCard").classList.remove("hidden");
  $("#progStage").textContent = "Waking local AI director team...";
  $("#progPct").textContent = "3%";
  $("#progFill").style.width = "3%";
  updateStageChips("scan");
  $("#emptyOutput").classList.add("hidden");
  $("#outputGrid").innerHTML = "";
  $("#btnClearOutputs").classList.add("hidden");
  $("#btnDownloadAllZip").classList.add("hidden");

  try {
    const res = await api("/api/auto-edit", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        video_filenames: state.videos.map((v) => v.filename),
        category: state.category,
        count: 0,
        quality: state.quality,
        edit_style: state.editStyle,
        audio_lang: state.audioLang,
      }),
    });
    state.activeJobId = res.job_id;
    pollJob(res.job_id);
  } catch (err) {
    btn.disabled = false;
    updateGoButton();
    $("#progStage").textContent = `Error: ${err.message}`;
  }
}

function pollJob(jobId) {
  clearInterval(state.pollTimer);
  state.pollTimer = setInterval(async () => {
    try {
      const job = await api(`/api/render/${jobId}`);
      $("#progStage").textContent = job.stage || "Editing...";
      $("#progPct").textContent = `${job.percent}%`;
      $("#progFill").style.width = `${job.percent}%`;
      updateStageChips(job.stage || "");
      if (job.results?.length) renderOutputs(job.results);
      if (job.status === "done") {
        clearInterval(state.pollTimer);
        state.activeJobId = null;
        updateStageChips("done");
        updateGoButton();
        $("#btnClearOutputs").classList.remove("hidden");
        _playDoneChime(job.results?.length || 1);
        await loadHistory();
      } else if (job.status === "cancelled") {
        clearInterval(state.pollTimer);
        state.activeJobId = null;
        $("#progStage").textContent = "Cancelled — completed Shorts kept below.";
        updateGoButton();
        await loadHistory();
      } else if (job.status === "error") {
        clearInterval(state.pollTimer);
        state.activeJobId = null;
        updateGoButton();
        alert(`Auto-edit failed: ${job.error}`);
      }
    } catch {}
  }, 850);
}

function _showToast(msg) {
  const t = $("#toast");
  if (!t) return;
  t.textContent = msg;
  t.classList.remove("hidden");
  clearTimeout(window._toastTimer);
  window._toastTimer = setTimeout(() => t.classList.add("hidden"), 3200);
}

function renderSocialStatus(soc) {
  state.social = soc || {};
  const ytB = $("#ytConnBadge");
  const igB = $("#igConnBadge");
  const jumpBtn = $("#btnJumpSocial");
  if (ytB) {
    ytB.textContent = soc.youtube_connected ? "Connected ✓" : (soc.youtube_secret_present ? "Ready to Sign-In" : "Copy+Open Mode");
    ytB.className = soc.youtube_connected ? "pill-on" : "pill-off";
  }
  const setStep = (rowSel, statSel, ok, okTxt, failTxt) => {
    const r = $(rowSel);
    const s = $(statSel);
    if (r) r.classList.toggle("done", !!ok);
    if (s) s.textContent = ok ? okTxt : failTxt;
  };
  setStep("#ytStepLibs", "#ytStepLibsStat", soc.youtube_libs_installed, "Installed ✓", "Missing");
  setStep("#ytStepSecret", "#ytStepSecretStat", soc.youtube_secret_present, "Uploaded ✓", "Upload JSON");
  setStep("#ytStepAuth", "#ytStepAuthStat", soc.youtube_connected, "Connected ✓", "Click Connect");
  if ($("#btnConnectYt")) {
    $("#btnConnectYt").disabled = !soc.youtube_secret_present || !soc.youtube_libs_installed;
  }
  if (jumpBtn) {
    const anyOn = soc.youtube_connected || (soc.instagram_configured && soc.instagram_public_url_set);
    jumpBtn.textContent = anyOn ? "🔗 YT/IG Ready ✓" : "🔗 Connect YT/IG";
    jumpBtn.classList.toggle("connected", anyOn);
  }
  $("#btnDisconnectYt")?.classList.toggle("hidden", !soc.youtube_connected);
  if (igB) {
    igB.textContent = soc.instagram_configured ? (soc.instagram_public_url_set ? "API Ready ✓" : "Token Saved") : "Copy+Open Mode";
    igB.className = soc.instagram_configured ? "pill-on" : "pill-off";
  }
  $("#btnDisconnectIg")?.classList.toggle("hidden", !soc.instagram_configured);
  if ($("#igUserId") && soc.ig_user_id) $("#igUserId").value = soc.ig_user_id;
  if ($("#igPublicUrl") && soc.ig_public_base_url) $("#igPublicUrl").value = soc.ig_public_base_url;
}

function _buildIgCaptionClient(yt, songLabel, category) {
  const title = yt.title || `${category || "Anime"} Edit`;
  const pin = yt.pinned_comment || "";
  const rawHash = (yt.hashtags || "").split(/\s+/).filter((t) => t.startsWith("#") && !["#shorts", "#youtubeshorts"].includes(t.toLowerCase()));
  const extras = ["#reels", "#instagramreels", "#animeedits", "#phonk", "#viralreels", "#explorepage"];
  extras.forEach((ex) => { if (!rawHash.some((t) => t.toLowerCase() === ex)) rawHash.push(ex); });
  return [title, pin ? `\n${pin}` : "", songLabel ? `\nMusic: ${songLabel}` : "", `\n\n${rawHash.slice(0, 12).join(" ")}`].join("");
}

function _copyWithFlash(btn, text, origLabel) {
  navigator.clipboard?.writeText(text || "");
  btn.textContent = "Copied ✓";
  setTimeout(() => (btn.textContent = origLabel), 1200);
}

function renderOutputs(items) {
  $("#emptyOutput").classList.add("hidden");
  state.lastOutputFiles = items.map((x) => x.filename);
  $("#btnDownloadAllZip").classList.toggle("hidden", items.length < 2);
  $("#btnClearOutputs")?.classList.toggle("hidden", items.length === 0);
  const list = $("#outputGrid");
  list.innerHTML = "";
  items.forEach((item, idx) => {
    const row = document.createElement("div");
    row.className = "out-row";
    const yt = item.youtube || {};
    const ytTitle = yt.title || "";
    const ytDesc = yt.description || "";
    const ytTags = yt.tags || "";
    const ytHash = yt.hashtags || "";
    const ytPin = yt.pinned_comment || "";
    const tagsCombined = [ytTags, ytHash].filter(Boolean).join("\n");
    const posterAttr = item.cover_url ? `poster="${item.cover_url}"` : "";
    const esc = (s) => String(s || "").replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));

    row.innerHTML = `
      <div class="vid-wrap">
        <button type="button" class="sz-toggle" title="Toggle YouTube Shorts UI Safe Zone">📱 Safe Zone</button>
        <video src="${item.url}" ${posterAttr} controls loop playsinline></video>
        <div class="safe-zone"><div class="sz-right"></div><div class="sz-bottom">YT SHORTS UI ZONE</div></div>
      </div>
      <div class="out-body">
        <div class="out-top">
          <span class="out-ok">● Short #${idx + 1} · ${item.duration ? `${item.duration}s` : `${item.size_mb || ""} MB`}${item.bpm ? ` · ${item.bpm} BPM` : ""}</span>
          <div style="display:flex;gap:5px;flex-wrap:wrap;align-items:center;">
            ${item.hook_title ? `<span class="out-hook">${esc(item.hook_title)}</span>` : ""}
            <span class="cid-pill ${item.music_safe ? "safe" : ""}">${item.music_safe ? "Safe Audio" : "Content-ID Check"}</span>
          </div>
        </div>
        <div class="out-meta">🎵 <span class="song-lbl">${esc(item.song_label || "Viral Phonk")}</span> ${item.style_label ? `· ${esc(item.style_label)}` : ""}</div>

        <div class="meta-box">
          <div class="meta-head"><span class="meta-lbl">Title</span><button type="button" class="mini-copy" data-k="title">Copy</button></div>
          <div class="meta-val title-val">${esc(ytTitle || item.filename)}</div>
        </div>

        <div class="meta-box">
          <div class="meta-head"><span class="meta-lbl">Description</span><button type="button" class="mini-copy" data-k="desc">Copy</button></div>
          <div class="meta-val">${esc(ytDesc || "—")}</div>
        </div>

        <div class="meta-box">
          <div class="meta-head"><span class="meta-lbl">Tags &amp; Hashtags</span><button type="button" class="mini-copy" data-k="tags">Copy</button></div>
          <div class="meta-val tags-val">${esc(tagsCombined || "—")}</div>
        </div>

        ${ytPin ? `<div class="meta-box"><div class="meta-head"><span class="meta-lbl">Pinned Comment Hook</span><button type="button" class="mini-copy" data-k="pin">Copy</button></div><div class="meta-val">${esc(ytPin)}</div></div>` : ""}

        <div class="out-btns">
          <a class="btn-dl" href="${item.url}" download="${item.filename}">⬇ MP4</a>
          ${item.cover_url ? `<a class="btn-sec" href="${item.cover_url}" download="${item.cover_filename || 'cover.jpg'}">🖼 Cover</a>` : ""}
          ${item.srt_url ? `<a class="btn-sec" href="${item.srt_url}" download="${item.srt_filename || 'captions.srt'}" title="Download SRT captions for CapCut / Premiere">📝 SRT</a>` : ""}
          ${item.can_swap_song ? `<button type="button" class="btn-sec btn-swap" title="Swap Phonk track in ~2s without re-rendering">🎵 Swap</button>` : ""}
          <button type="button" class="btn-sec btn-copy-all">Copy All</button>
          <button type="button" class="btn-yt" title="Upload Private Draft or copy all details & open YouTube Studio">▶ YT Studio</button>
          <button type="button" class="btn-ig" title="Publish Reel via API or copy Reels caption & open Instagram">◎ IG Reels</button>
          <button type="button" class="fb-btn ${item.rating === "viral" ? "active-viral" : ""}" data-r="viral" title="Mark viral so AI favors this song/hook">🔥</button>
          <button type="button" class="fb-btn ${item.rating === "avg" ? "active-avg" : ""}" data-r="avg" title="Mark average">😐</button>
        </div>
      </div>
    `;
    const vidWrap = row.querySelector(".vid-wrap");
    row.querySelector(".sz-toggle").onclick = () => vidWrap.classList.toggle("show-safe");
    row.querySelector('[data-k="title"]').onclick = (e) => _copyWithFlash(e.currentTarget, ytTitle, "Copy");
    row.querySelector('[data-k="desc"]').onclick = (e) => _copyWithFlash(e.currentTarget, ytDesc, "Copy");
    row.querySelector('[data-k="tags"]').onclick = (e) => _copyWithFlash(e.currentTarget, ytTags || ytHash, "Copy");
    row.querySelector('[data-k="pin"]')?.addEventListener("click", (e) => _copyWithFlash(e.currentTarget, ytPin, "Copy"));
    row.querySelector(".btn-copy-all").onclick = (e) => _copyWithFlash(e.currentTarget, `TITLE:\n${ytTitle}\n\nDESCRIPTION:\n${ytDesc}\n\nTAGS:\n${ytTags}\n\nPINNED COMMENT:\n${ytPin}`, "Copy All");
    row.querySelector(".btn-yt").onclick = async (e) => {
      const btn = e.currentTarget;
      const ytPack = `TITLE:\n${ytTitle}\n\nDESCRIPTION:\n${ytDesc}\n\nTAGS:\n${ytTags}\n\nPINNED COMMENT:\n${ytPin}`;
      if (state.social?.youtube_connected) {
        btn.disabled = true;
        btn.textContent = "Uploading...";
        try {
          const r = await api(`/api/renders/${encodeURIComponent(item.filename)}/publish/youtube`, {
            method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ privacy: "private" }),
          });
          _showToast("Uploaded to YouTube as Private Draft!");
          window.open(r.url || "https://studio.youtube.com/", "_blank", "noopener");
        } catch (err) {
          _showToast(`API upload failed — copied details instead (${err.message})`);
          navigator.clipboard?.writeText(ytPack);
          window.open("https://studio.youtube.com/", "_blank", "noopener");
        } finally {
          btn.disabled = false;
          btn.textContent = "▶ YT Studio";
        }
      } else {
        navigator.clipboard?.writeText(ytPack);
        _showToast("YT Title, Desc & Tags copied! Paste in YT Studio.");
        window.open("https://studio.youtube.com/", "_blank", "noopener");
      }
    };
    row.querySelector(".btn-ig").onclick = async (e) => {
      const btn = e.currentTarget;
      const igCap = yt.instagram_caption || _buildIgCaptionClient(yt, item.song_label || "", item.category || "Anime");
      if (state.social?.instagram_configured && state.social?.instagram_public_url_set) {
        btn.disabled = true;
        btn.textContent = "Posting...";
        try {
          await api(`/api/renders/${encodeURIComponent(item.filename)}/publish/instagram`, { method: "POST" });
          _showToast("Reel published to Instagram!");
        } catch (err) {
          navigator.clipboard?.writeText(igCap);
          _showToast(`Copied Reels caption — post manually (${err.message})`);
          window.open("https://www.instagram.com/", "_blank", "noopener");
        } finally {
          btn.disabled = false;
          btn.textContent = "◎ IG Reels";
        }
      } else {
        navigator.clipboard?.writeText(igCap);
        _showToast("Instagram Reels caption copied! Paste while posting.");
        window.open("https://www.instagram.com/", "_blank", "noopener");
      }
    };
    row.querySelector(".btn-swap")?.addEventListener("click", async (e) => {
      const btn = e.currentTarget;
      btn.disabled = true;
      btn.textContent = "Swapping...";
      try {
        const res = await api(`/api/renders/${encodeURIComponent(item.filename)}/swap-song`, {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ song_filename: "" }),
        });
        row.querySelector("video").src = res.url;
        row.querySelector(".song-lbl").textContent = `${res.song_label} (${res.bpm} BPM)`;
        btn.textContent = "Swapped ✓";
        setTimeout(() => { btn.textContent = "🎵 Swap"; btn.disabled = false; }, 1400);
      } catch (err) {
        alert(`Song swap failed: ${err.message}`);
        btn.textContent = "🎵 Swap";
        btn.disabled = false;
      }
    });
    row.querySelectorAll(".fb-btn").forEach((fb) => {
      fb.onclick = async () => {
        const rating = fb.dataset.r;
        await api("/api/feedback", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ filename: item.filename, rating }),
        });
        row.querySelectorAll(".fb-btn").forEach((x) => x.classList.remove("active-viral", "active-avg"));
        fb.classList.add(rating === "viral" ? "active-viral" : "active-avg");
      };
    });
    list.appendChild(row);
  });
}

function renderHistoryGrid() {
  const q = ($("#histSearch")?.value || "").trim().toLowerCase();
  const filtered = state.allHistory.filter((r) => {
    if (!q) return true;
    const hay = `${r.filename} ${r.category || ""} ${r.youtube?.title || ""} ${r.song_label || ""}`.toLowerCase();
    return hay.includes(q);
  });
  const grid = $("#historyGrid");
  grid.innerHTML = "";
  for (const r of filtered.slice(0, 24)) {
    const el = document.createElement("div");
    el.className = "hist-item";
    const posterAttr = r.cover_url ? `poster="${r.cover_url}"` : "";
    const ttl = r.youtube?.title || r.filename;
    el.innerHTML = `
      <video src="${r.url}" ${posterAttr} controls preload="metadata"></video>
      <div class="hist-meta" title="${ttl}">${ttl} · ${r.size_mb} MB</div>
      <div class="hist-actions">
        <a class="hist-dl" href="${r.url}" download="${r.filename}">⬇ MP4</a>
        ${r.cover_url ? `<a class="hist-del" href="${r.cover_url}" download title="Cover JPG">🖼</a>` : ""}
        <button type="button" class="hist-del btn-del" title="Delete">✕</button>
      </div>
    `;
    el.querySelector(".btn-del").onclick = async () => {
      if (!confirm(`Delete ${r.filename}?`)) return;
      await api(`/api/renders/${encodeURIComponent(r.filename)}`, { method: "DELETE" });
      await loadHistory();
    };
    grid.appendChild(el);
  }
}

async function loadHistory() {
  const data = await api("/api/renders");
  const list = data.renders || [];
  state.allHistory = list;
  $("#histCount").textContent = String(list.length);
  if (!state.lastOutputFiles.length) {
    const withMeta = list.filter((r) => r.youtube && r.youtube.title).slice(0, 5);
    if (withMeta.length) renderOutputs(withMeta);
  }
  renderHistoryGrid();
}

function bindEvents() {
  $$(".top-tab").forEach((btn) => {
    btn.onclick = () => {
      const target = btn.dataset.tab;
      $$(".top-tab").forEach((b) => {
        const isAct = b.dataset.tab === target;
        b.classList.toggle("active", isAct);
        b.setAttribute("aria-selected", isAct ? "true" : "false");
      });
      $("#tabStudio")?.classList.toggle("hidden", target !== "studio");
      $("#tabStyles")?.classList.toggle("hidden", target !== "styles");
      $("#tabStack")?.classList.toggle("hidden", target !== "stack");
    };
  });

  $("#btnFetchUrl")?.addEventListener("click", async () => {
    const inp = $("#ytUrlInput");
    const btn = $("#btnFetchUrl");
    const url = (inp?.value || "").trim();
    if (!url) return;
    btn.disabled = true;
    btn.textContent = "Fetching...";
    try {
      await api("/api/videos/from-url", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ url }),
      });
      inp.value = "";
      await loadVideos();
    } catch (err) {
      alert(`URL fetch failed: ${err.message}`);
    } finally {
      btn.disabled = false;
      btn.textContent = "Fetch";
    }
  });

  const dz = $("#dropzone");
  $("#fileInput").onchange = (e) => {
    uploadFiles(e.target.files);
    e.target.value = "";
  };
  dz.ondragover = (e) => { e.preventDefault(); dz.classList.add("dragover"); };
  dz.ondragleave = () => dz.classList.remove("dragover");
  dz.ondrop = (e) => {
    e.preventDefault();
    dz.classList.remove("dragover");
    uploadFiles(e.dataTransfer.files);
  };

  $$("#styleSeg .mode-card").forEach((b) => {
    b.onclick = () => {
      $$("#styleSeg .mode-card").forEach((x) => x.classList.remove("active"));
      b.classList.add("active");
      state.editStyle = b.dataset.style;
    };
  });
  $$("#langSeg .seg-btn").forEach((b) => {
    b.onclick = () => {
      $$("#langSeg .seg-btn").forEach((x) => x.classList.remove("active"));
      b.classList.add("active");
      state.audioLang = b.dataset.lang;
    };
  });
  $$("#qualSeg .seg-btn").forEach((b) => {
    b.onclick = () => {
      $$("#qualSeg .seg-btn").forEach((x) => x.classList.remove("active"));
      b.classList.add("active");
      state.quality = b.dataset.qual;
    };
  });
  $("#btnCancelJob")?.addEventListener("click", async () => {
    if (!state.activeJobId) return;
    await api(`/api/render/${state.activeJobId}/cancel`, { method: "POST" });
  });
  $("#histSearch")?.addEventListener("input", renderHistoryGrid);
  $("#btnJumpSocial")?.addEventListener("click", () => {
    const tabBtn = document.querySelector('.top-tab[data-tab="stack"]');
    tabBtn?.click();
    setTimeout(() => $("#ytConnBadge")?.closest(".stack-card")?.scrollIntoView({ behavior: "smooth", block: "center" }), 80);
  });
  $("#btnOpenRendersFolder")?.addEventListener("click", async () => {
    try {
      await api("/api/renders/open-folder", { method: "POST" });
      _showToast("Opened renders folder — drag MP4 straight into YT Studio or IG!");
    } catch (err) {
      alert(err.message);
    }
  });
  $("#ytSecretInput")?.addEventListener("change", async (e) => {
    const file = e.target.files?.[0];
    e.target.value = "";
    if (!file) return;
    const fd = new FormData();
    fd.append("file", file);
    try {
      const soc = await api("/api/social/youtube/secret", { method: "POST", body: fd });
      renderSocialStatus(soc);
      _showToast("OAuth JSON saved locally! Now click Connect YouTube.");
    } catch (err) {
      alert(err.message);
    }
  });
  $("#btnConnectYt")?.addEventListener("click", async () => {
    try {
      const soc = await api("/api/social/youtube/connect", { method: "POST" });
      renderSocialStatus(soc);
      _showToast("YouTube connected!");
    } catch (err) {
      alert(err.message);
    }
  });
  $("#btnDisconnectYt")?.addEventListener("click", async () => {
    renderSocialStatus(await api("/api/social/youtube/disconnect", { method: "POST" }));
    _showToast("YouTube disconnected.");
  });
  $("#btnSaveIg")?.addEventListener("click", async () => {
    try {
      const soc = await api("/api/social/instagram/config", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          ig_user_id: $("#igUserId").value.trim(),
          ig_access_token: $("#igToken").value.trim(),
          ig_public_base_url: $("#igPublicUrl").value.trim(),
        }),
      });
      $("#igToken").value = "";
      renderSocialStatus(soc);
      _showToast("Instagram settings saved locally!");
    } catch (err) {
      alert(err.message);
    }
  });
  $("#btnDisconnectIg")?.addEventListener("click", async () => {
    renderSocialStatus(await api("/api/social/instagram/disconnect", { method: "POST" }));
    _showToast("Instagram disconnected.");
  });

  $("#btnAutoEdit").onclick = startAutoEdit;
  $("#btnResetMemory")?.addEventListener("click", async (e) => {
    e.preventDefault();
    e.stopPropagation();
    await api("/api/memory/reset", { method: "POST" });
    const btn = $("#btnResetMemory");
    btn.textContent = "Memory Cleared ✓";
    setTimeout(() => (btn.textContent = "Reset Scene Memory"), 1500);
  });
  $("#btnClearUploads")?.addEventListener("click", async () => {
    if (!confirm("Remove all uploaded videos from the queue?")) return;
    await api("/api/videos/clear-all", { method: "POST" });
    await loadVideos();
  });
  $("#btnClearOutputs").onclick = () => {
    $("#outputGrid").innerHTML = "";
    $("#emptyOutput").classList.remove("hidden");
    $("#progressCard").classList.add("hidden");
    $("#btnClearOutputs").classList.add("hidden");
    $("#btnDownloadAllZip").classList.add("hidden");
    state.lastOutputFiles = [];
  };
  $("#btnDownloadAllZip").addEventListener("click", async () => {
    if (!state.lastOutputFiles.length) return;
    const btn = $("#btnDownloadAllZip");
    btn.disabled = true;
    btn.textContent = "Zipping...";
    try {
      const res = await fetch("/api/renders/zip", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ filenames: state.lastOutputFiles }),
      });
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      const blob = await res.blob();
      const url = URL.createObjectURL(blob);
      const a = document.createElement("a");
      a.href = url;
      a.download = "ashu_shorts_pack.zip";
      a.click();
      URL.revokeObjectURL(url);
    } catch (err) {
      alert(`ZIP failed: ${err.message}`);
    } finally {
      btn.disabled = false;
      btn.textContent = "⬇ ZIP Pack";
    }
  });
}

init();
