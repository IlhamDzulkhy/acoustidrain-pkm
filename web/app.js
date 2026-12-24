/* ============================================================================
 * AcoustiDrain AI — Frontend Studio Controller
 * Pure Vanilla JS + Web Audio API + WebSocket + HTML5 Canvas (100% Offline-Ready)
 * ============================================================================ */

const STATE = {
  report: null,
  liveMicActive: false,
  alarmEnabled: false,
  lastBeepTime: 0,
  ws: null,
  audioCtx: null,
  mediaStream: null,
  scriptNode: null,
  ringBuffer: null,
  ringWritePos: 0,
  ringFilled: 0,
  streamTimer: null,
  riskHistory: [],
  specBuffer: [],
  // Studio Recorder
  recActive: false,
  recChunks: [],
  recSampleRate: 16000,
  recStartTime: 0,
  recTimerId: null,
  recAudioCtx: null,
  recStream: null,
  recNode: null,
  // Progressive Demo
  progRunning: false,
  progTimer: null,
};

const CLASS_COLORS = {
  lancar: "#10b981",
  tersumbat_sebagian: "#f59e0b",
  tersumbat_berat: "#ef4444",
  hening: "#64748b",
};

const $ = (id) => document.getElementById(id);

function showToast(msg, durationMs = 3400) {
  const t = $("toast");
  t.textContent = msg;
  t.classList.add("show");
  clearTimeout(t._timer);
  t._timer = setTimeout(() => t.classList.remove("show"), durationMs);
}

/* ============================================================================
 * Navigation Tabs
 * ============================================================================ */
document.querySelectorAll(".nav-btn").forEach((btn) => {
  btn.addEventListener("click", () => {
    const target = btn.dataset.tab;
    document.querySelectorAll(".nav-btn").forEach((b) => b.classList.remove("active"));
    document.querySelectorAll(".tab-panel").forEach((p) => p.classList.remove("active"));
    btn.classList.add("active");
    $(`tab-${target}`).classList.add("active");
    if (target === "dataset") refreshDataset();
    if (target === "train") refreshModelReport();
  });
});

/* ============================================================================
 * Pure JS 16-bit PCM WAV Encoder (Lossless, Cross-Browser)
 * ============================================================================ */
function encodeWavBlob(floatSamples, sampleRate) {
  const numSamples = floatSamples.length;
  const buffer = new ArrayBuffer(44 + numSamples * 2);
  const view = new DataView(buffer);

  const writeStr = (offset, str) => {
    for (let i = 0; i < str.length; i++) view.setUint8(offset + i, str.charCodeAt(i));
  };
  writeStr(0, "RIFF");
  view.setUint32(4, 36 + numSamples * 2, true);
  writeStr(8, "WAVE");
  writeStr(12, "fmt ");
  view.setUint32(16, 16, true);
  view.setUint16(20, 1, true); // PCM
  view.setUint16(22, 1, true); // Mono
  view.setUint32(24, sampleRate, true);
  view.setUint32(28, sampleRate * 2, true);
  view.setUint16(32, 2, true);
  view.setUint16(34, 16, true);
  writeStr(36, "data");
  view.setUint32(40, numSamples * 2, true);

  let offset = 44;
  for (let i = 0; i < numSamples; i++) {
    const s = Math.max(-1, Math.min(1, floatSamples[i]));
    view.setInt16(offset, s < 0 ? s * 0x8000 : s * 0x7fff, true);
    offset += 2;
  }
  return new Blob([buffer], { type: "audio/wav" });
}

function concatFloat32(chunks) {
  const total = chunks.reduce((acc, c) => acc + c.length, 0);
  const out = new Float32Array(total);
  let pos = 0;
  for (const c of chunks) {
    out.set(c, pos);
    pos += c.length;
  }
  return out;
}

/* ============================================================================
 * Initialization & Status Sync
 * ============================================================================ */
async function refreshStatus() {
  try {
    const res = await fetch("/api/status");
    const data = await res.json();

    const pm = $("pill-model");
    const pmt = $("pill-model-text");
    if (data.model_ready && data.model_summary) {
      pm.className = "pill ok";
      pmt.textContent = `AI Siap · Akurasi ${(data.model_summary.accuracy * 100).toFixed(1)}%`;
    } else {
      pm.className = "pill warn";
      pmt.textContent = "Model Belum Dilatih";
    }

    const pn = $("pill-noise");
    const pnt = $("pill-noise-text");
    if (data.noise_profile && data.noise_profile.active) {
      pn.className = "pill active-cyan";
      pnt.textContent = `Noise Filter: Aktif (${data.noise_profile.rms_dbfs} dBFS)`;
      $("noise-status-box").textContent = `Aktif: ${data.noise_profile.name} (Lantai bising: ${data.noise_profile.rms_dbfs} dBFS)`;
    } else {
      pn.className = "pill";
      pnt.textContent = "Noise Filter: Off";
      $("noise-status-box").textContent = "Status Noise Profile: Belum dikalibrasi";
    }

    renderDatasetSummary(data.dataset);
    await refreshModelReport();
  } catch (err) {
    console.error("Status error:", err);
  }
}

/* ============================================================================
 * TAB 1: LIVE MONITORING & VISUALIZERS
 * ============================================================================ */
function triggerAlertTone(isCritical) {
  if (!STATE.alarmEnabled) return;
  const now = Date.now();
  if (now - STATE.lastBeepTime < (isCritical ? 1400 : 3200)) return;
  STATE.lastBeepTime = now;
  try {
    const ctx = new (window.AudioContext || window.webkitAudioContext)();
    const osc = ctx.createOscillator();
    const gain = ctx.createGain();
    osc.type = isCritical ? "sawtooth" : "triangle";
    osc.frequency.value = isCritical ? 880 : 540;
    gain.gain.setValueAtTime(0.08, ctx.currentTime);
    gain.gain.exponentialRampToValueAtTime(0.001, ctx.currentTime + 0.25);
    osc.connect(gain);
    gain.connect(ctx.destination);
    osc.start();
    osc.stop(ctx.currentTime + 0.26);
    setTimeout(() => ctx.close(), 350);
  } catch (_) {}
}

function updateLiveUI(data) {
  if (!data || data.error) {
    if (data && data.error) showToast(data.error);
    return;
  }

  const sm = data.smoothed || {
    state: data.predicted_class,
    label: data.predicted_label,
    severity: data.severity,
    color: data.color,
    risk_score: data.risk_score,
    probabilities: data.probabilities,
    trend: "Stabil",
    action: data.action,
  };

  // Status Card Styling
  const card = $("live-status-card");
  card.classList.remove("sev-normal", "sev-warning", "sev-critical");
  const beaconMap = {
    lancar: ["sev-normal", "💧"],
    tersumbat_sebagian: ["sev-warning", "⚠️"],
    tersumbat_berat: ["sev-critical", "🚨"],
    hening: ["", "🔇"],
  };
  const [sevCls, icon] = beaconMap[sm.state] || ["", "🌊"];
  if (sevCls) card.classList.add(sevCls);

  $("live-beacon").textContent = icon;
  $("live-status-label").textContent = sm.label;
  $("live-status-label").style.color = sm.color || "#f1f5f9";
  $("live-latency").textContent = `${data.inference_ms ?? 0} ms`;
  $("live-confidence").textContent = `Keyakinan: ${(data.confidence * 100).toFixed(1)}%`;
  $("live-consensus").textContent = data.consensus_pct != null ? `Konsensus 5-Model: ${data.consensus_pct}%` : "Konsensus: —";

  const anom = data.anomaly || { is_anomaly: false };
  $("live-anomaly").textContent = anom.is_anomaly ? "OOD: Gangguan Luar!" : "OOD: Aliran Valid";
  $("live-anomaly").style.color = anom.is_anomaly ? "#fcd34d" : "#6ee7b7";
  $("live-action-banner").textContent = sm.action || data.action || "";

  if (sm.state === "tersumbat_berat") triggerAlertTone(true);
  else if (sm.state === "tersumbat_sebagian") triggerAlertTone(false);

  // Risk Circular Gauge
  const risk = Number(sm.risk_score || 0);
  const circ = 314.16;
  const offset = circ * (1 - Math.max(0, Math.min(100, risk)) / 100);
  const ring = $("risk-ring");
  ring.style.strokeDashoffset = offset.toFixed(1);
  ring.style.stroke = risk >= 70 ? "#ef4444" : risk >= 35 ? "#f59e0b" : "#10b981";
  $("risk-text").textContent = `${Math.round(risk)}%`;
  $("live-trend").textContent = sm.trend || "Stabil";

  // Probability Bars
  const p = sm.probabilities || {};
  const p0 = Math.round((p.lancar || 0) * 100);
  const p1 = Math.round((p.tersumbat_sebagian || 0) * 100);
  const p2 = Math.round((p.tersumbat_berat || 0) * 100);
  $("prob-lancar-txt").textContent = `${p0}%`;
  $("prob-lancar-bar").style.width = `${p0}%`;
  $("prob-sebagian-txt").textContent = `${p1}%`;
  $("prob-sebagian-bar").style.width = `${p1}%`;
  $("prob-berat-txt").textContent = `${p2}%`;
  $("prob-berat-bar").style.width = `${p2}%`;

  // Telemetry & Physics Metrics
  const tel = data.telemetry;
  if (tel) {
    const sq = tel.signal_quality;
    const ph = tel.physics;
    $("live-rms-tag").textContent = `${sq.rms_dbfs} dBFS`;
    $("live-quality-grade").textContent = sq.quality_grade;
    $("m-centroid").textContent = `${ph.spectral_centroid_hz} Hz`;
    $("m-lfhf").textContent = `${ph.lf_hf_ratio_db >= 0 ? "+" : ""}${ph.lf_hf_ratio_db} dB`;
    $("m-gurgle").textContent = `${ph.gurgle_index_pct}%`;
    $("m-vortex").textContent = `${ph.vortex_index_pct}%`;
    $("m-rmscv").textContent = `${ph.rms_cv}`;
    $("m-snr").textContent = `${sq.snr_db} dB`;

    drawWaveform(tel.waveform || [], sm.color || "#38bdf8");
    pushSpectrogram(tel.mel_column || []);
    drawSubbands(tel.subbands || []);
  }

  // XAI Reasons
  const xaiEl = $("live-xai-list");
  xaiEl.innerHTML = (data.xai_reasons || []).map((r) => `<li>• ${escapeHtml(r)}</li>`).join("");

  // 5-Model Votes
  const votes = data.model_votes || {};
  $("live-vote-chips").innerHTML = Object.entries(votes)
    .map(([name, v]) => {
      const col = CLASS_COLORS[v.predicted_class] || "#94a3b8";
      return `<span class="vote-chip" style="border-color:${col}66;color:${col};">${name}: ${v.predicted_label} (${Math.round(v.confidence * 100)}%)</span>`;
    })
    .join("");

  // 2D PCA Live Radar
  if (STATE.report && STATE.report.pca_points) {
    drawPcaMap("canvas-pca-live", STATE.report.pca_points, data.pca_point);
  }

  // Risk Timeline History
  if (data.status !== "silent") {
    STATE.riskHistory.push({ t: data.timestamp || "", risk, color: sm.color });
    if (STATE.riskHistory.length > 70) STATE.riskHistory.shift();
    drawRiskHistory();
  }

  // Alert Feed
  if (data.recent_alerts && data.recent_alerts.length) {
    $("live-alert-feed").innerHTML = data.recent_alerts
      .map(
        (a) =>
          `<div class="alert-item ${a.level}"><strong>[${a.time}] ${escapeHtml(a.title)}</strong><div style="color:#94a3b8;margin-top:2px;">${escapeHtml(a.detail)}</div></div>`
      )
      .join("");
  }
}

/* Canvas Renderers */
function drawWaveform(samples, strokeColor) {
  const cv = $("canvas-waveform");
  const ctx = cv.getContext("2d");
  const w = cv.width, h = cv.height;
  ctx.fillStyle = "#050a12";
  ctx.fillRect(0, 0, w, h);

  // Center line
  ctx.strokeStyle = "rgba(148,163,184,0.16)";
  ctx.beginPath();
  ctx.moveTo(0, h / 2);
  ctx.lineTo(w, h / 2);
  ctx.stroke();

  if (!samples.length) return;
  ctx.strokeStyle = strokeColor;
  ctx.lineWidth = 2;
  ctx.beginPath();
  for (let i = 0; i < samples.length; i++) {
    const x = (i / (samples.length - 1)) * w;
    const y = h / 2 - samples[i] * (h * 0.44);
    if (i === 0) ctx.moveTo(x, y);
    else ctx.lineTo(x, y);
  }
  ctx.stroke();
}

function heatColor(v) {
  // Hydro-acoustic magma/cyan palette (0 -> dark navy, 0.5 -> cyan/teal, 0.8 -> amber, 1 -> hot white/red)
  const x = Math.max(0, Math.min(1, v));
  let r, g, b;
  if (x < 0.35) {
    const k = x / 0.35;
    r = Math.round(5 + k * 10);
    g = Math.round(12 + k * 80);
    b = Math.round(28 + k * 120);
  } else if (x < 0.7) {
    const k = (x - 0.35) / 0.35;
    r = Math.round(15 + k * 230);
    g = Math.round(92 + k * 115);
    b = Math.round(148 - k * 80);
  } else {
    const k = (x - 0.7) / 0.3;
    r = Math.round(245 + k * 10);
    g = Math.round(207 - k * 145);
    b = Math.round(68 - k * 30);
  }
  return `rgb(${r},${g},${b})`;
}

function pushSpectrogram(melCol) {
  if (!melCol.length) return;
  STATE.specBuffer.push(melCol);
  if (STATE.specBuffer.length > 60) STATE.specBuffer.shift();

  const cv = $("canvas-spectrogram");
  const ctx = cv.getContext("2d");
  const w = cv.width, h = cv.height;
  ctx.fillStyle = "#050a12";
  ctx.fillRect(0, 0, w, h);

  const cols = STATE.specBuffer.length;
  const colW = w / 60;
  const bins = melCol.length;
  const binH = h / bins;

  for (let c = 0; c < cols; c++) {
    const arr = STATE.specBuffer[c];
    const x = w - (cols - c) * colW;
    for (let b = 0; b < bins; b++) {
      ctx.fillStyle = heatColor(arr[b]);
      ctx.fillRect(x, h - (b + 1) * binH, colW + 0.8, binH + 0.8);
    }
  }
}

function drawSubbands(subbands) {
  const cv = $("canvas-subbands");
  const ctx = cv.getContext("2d");
  const w = cv.width, h = cv.height;
  ctx.fillStyle = "#050a12";
  ctx.fillRect(0, 0, w, h);
  if (!subbands.length) return;

  const padL = 12, padB = 26, padT = 14;
  const plotH = h - padB - padT;
  const barSlot = (w - padL * 2) / subbands.length;
  const barW = barSlot * 0.68;
  const maxE = Math.max(0.35, ...subbands.map((s) => s.energy));
  const bandColors = ["#ef4444", "#f97316", "#f59e0b", "#eab308", "#06b6d4", "#0ea5e9", "#3b82f6", "#8b5cf6"];

  subbands.forEach((sb, i) => {
    const x = padL + i * barSlot + (barSlot - barW) / 2;
    const bh = Math.max(3, (sb.energy / maxE) * plotH);
    const y = h - padB - bh;
    ctx.fillStyle = bandColors[i % bandColors.length];
    ctx.fillRect(x, y, barW, bh);

    ctx.fillStyle = "#94a3b8";
    ctx.font = "10px Consolas, monospace";
    ctx.textAlign = "center";
    const shortLbl = sb.range.split("-")[0].replace(" Hz", "");
    ctx.fillText(shortLbl, x + barW / 2, h - 9);
  });
}

function drawRiskHistory() {
  const cv = $("canvas-risk-history");
  const ctx = cv.getContext("2d");
  const w = cv.width, h = cv.height;
  ctx.fillStyle = "#050a12";
  ctx.fillRect(0, 0, w, h);

  // Threshold dashed lines (40% warning, 75% critical)
  const yWarn = h - 0.4 * h;
  const yCrit = h - 0.75 * h;
  ctx.setLineDash([4, 4]);
  ctx.strokeStyle = "rgba(245,158,11,0.45)";
  ctx.beginPath(); ctx.moveTo(0, yWarn); ctx.lineTo(w, yWarn); ctx.stroke();
  ctx.strokeStyle = "rgba(239,68,68,0.5)";
  ctx.beginPath(); ctx.moveTo(0, yCrit); ctx.lineTo(w, yCrit); ctx.stroke();
  ctx.setLineDash([]);

  const pts = STATE.riskHistory;
  if (pts.length < 2) return;
  ctx.strokeStyle = "#38bdf8";
  ctx.lineWidth = 2.4;
  ctx.beginPath();
  pts.forEach((pt, idx) => {
    const x = (idx / Math.max(1, pts.length - 1)) * w;
    const y = h - (pt.risk / 100) * (h - 12) - 6;
    if (idx === 0) ctx.moveTo(x, y);
    else ctx.lineTo(x, y);
  });
  ctx.stroke();

  const last = pts[pts.length - 1];
  const lx = w - 3;
  const ly = h - (last.risk / 100) * (h - 12) - 6;
  ctx.fillStyle = last.color || "#38bdf8";
  ctx.beginPath();
  ctx.arc(lx, ly, 4.5, 0, Math.PI * 2);
  ctx.fill();
}

function drawPcaMap(canvasId, points, livePoint = null) {
  const cv = $(canvasId);
  if (!cv) return;
  const ctx = cv.getContext("2d");
  const w = cv.width, h = cv.height;
  ctx.fillStyle = "#050a12";
  ctx.fillRect(0, 0, w, h);

  if (!points || !points.length) return;
  let minX = Infinity, maxX = -Infinity, minY = Infinity, maxY = -Infinity;
  points.forEach((p) => {
    minX = Math.min(minX, p.x); maxX = Math.max(maxX, p.x);
    minY = Math.min(minY, p.y); maxY = Math.max(maxY, p.y);
  });
  if (livePoint) {
    minX = Math.min(minX, livePoint.x); maxX = Math.max(maxX, livePoint.x);
    minY = Math.min(minY, livePoint.y); maxY = Math.max(maxY, livePoint.y);
  }
  const pad = 22;
  const sx = (x) => pad + ((x - minX) / Math.max(maxX - minX, 1e-4)) * (w - pad * 2);
  const sy = (y) => h - pad - ((y - minY) / Math.max(maxY - minY, 1e-4)) * (h - pad * 2);

  // Subtle crosshairs
  ctx.strokeStyle = "rgba(148,163,184,0.1)";
  ctx.beginPath();
  ctx.moveTo(w / 2, 0); ctx.lineTo(w / 2, h);
  ctx.moveTo(0, h / 2); ctx.lineTo(w, h / 2);
  ctx.stroke();

  // Cluster dots
  points.forEach((p) => {
    ctx.fillStyle = (CLASS_COLORS[p.class] || "#94a3b8") + "bb";
    ctx.beginPath();
    ctx.arc(sx(p.x), sy(p.y), canvasId === "canvas-pca-eval" ? 4.4 : 3.2, 0, Math.PI * 2);
    ctx.fill();
  });

  // Live Radar Dot
  if (livePoint) {
    const lx = sx(livePoint.x), ly = sy(livePoint.y);
    ctx.strokeStyle = "rgba(56,189,248,0.85)";
    ctx.lineWidth = 2;
    ctx.beginPath(); ctx.arc(lx, ly, 11, 0, Math.PI * 2); ctx.stroke();
    ctx.fillStyle = "#ffffff";
    ctx.beginPath(); ctx.arc(lx, ly, 5, 0, Math.PI * 2); ctx.fill();
  }

  // Mini Legend
  const legend = [
    ["Lancar", "#10b981"],
    ["Sebagian", "#f59e0b"],
    ["Berat", "#ef4444"],
  ];
  ctx.font = "11px Segoe UI, sans-serif";
  legend.forEach(([txt, col], idx) => {
    const lx = 12 + idx * 78;
    ctx.fillStyle = col;
    ctx.beginPath(); ctx.arc(lx, 12, 4, 0, Math.PI * 2); ctx.fill();
    ctx.fillStyle = "#cbd5e1";
    ctx.fillText(txt, lx + 8, 16);
  });
}

/* Live Microphone Streaming over WebSocket */
async function toggleLiveMic() {
  if (STATE.liveMicActive) {
    stopLiveMic();
    return;
  }
  stopLiveProgressiveDemo();

  try {
    const stream = await navigator.mediaDevices.getUserMedia({
      audio: { echoCancellation: false, noiseSuppression: false, autoGainControl: false },
    });
    const audioCtx = new (window.AudioContext || window.webkitAudioContext)();
    const sr = audioCtx.sampleRate;
    const winSamples = Math.round(sr * 1.5);

    STATE.ringBuffer = new Float32Array(winSamples);
    STATE.ringWritePos = 0;
    STATE.ringFilled = 0;
    STATE.audioCtx = audioCtx;
    STATE.mediaStream = stream;

    const source = audioCtx.createMediaStreamSource(stream);
    const processor = audioCtx.createScriptProcessor(4096, 1, 1);
    processor.onaudioprocess = (ev) => {
      const inp = ev.inputBuffer.getChannelData(0);
      const rb = STATE.ringBuffer;
      for (let i = 0; i < inp.length; i++) {
        rb[STATE.ringWritePos] = inp[i];
        STATE.ringWritePos = (STATE.ringWritePos + 1) % rb.length;
      }
      STATE.ringFilled = Math.min(rb.length, STATE.ringFilled + inp.length);
    };
    source.connect(processor);
    processor.connect(audioCtx.destination);
    STATE.scriptNode = processor;

    const proto = location.protocol === "https:" ? "wss" : "ws";
    const ws = new WebSocket(`${proto}://${location.host}/ws/live`);
    STATE.ws = ws;

    ws.onopen = () => {
      ws.send(JSON.stringify({ type: "config", sample_rate: sr }));
      STATE.streamTimer = setInterval(() => {
        if (ws.readyState !== WebSocket.OPEN || STATE.ringFilled < sr * 0.6) return;
        // Linearize circular ring buffer into chronological Float32Array
        const rb = STATE.ringBuffer;
        const linear = new Float32Array(rb.length);
        const tailLen = rb.length - STATE.ringWritePos;
        linear.set(rb.subarray(STATE.ringWritePos), 0);
        linear.set(rb.subarray(0, STATE.ringWritePos), tailLen);
        ws.send(linear.buffer);
      }, 420);
      showToast("🎙️ Mikrofon Live Aktif — Mendeteksi pola akustik pipa PVC...");
    };

    ws.onmessage = (ev) => {
      try {
        updateLiveUI(JSON.parse(ev.data));
      } catch (e) {
        console.error(e);
      }
    };

    ws.onerror = () => showToast("Koneksi WebSocket terganggu.");
    STATE.liveMicActive = true;
    $("btn-mic-toggle").textContent = "⏹️ Hentikan Mikrofon Live";
    $("btn-mic-toggle").classList.remove("btn-primary");
    $("btn-mic-toggle").classList.add("btn-recording");
  } catch (err) {
    showToast(`Gagal mengakses mikrofon: ${err.message}`);
  }
}

function stopLiveMic() {
  clearInterval(STATE.streamTimer);
  if (STATE.ws) { try { STATE.ws.close(); } catch (_) {} STATE.ws = null; }
  if (STATE.scriptNode) { try { STATE.scriptNode.disconnect(); } catch (_) {} STATE.scriptNode = null; }
  if (STATE.mediaStream) { STATE.mediaStream.getTracks().forEach((t) => t.stop()); STATE.mediaStream = null; }
  if (STATE.audioCtx) { try { STATE.audioCtx.close(); } catch (_) {} STATE.audioCtx = null; }
  STATE.liveMicActive = false;
  $("btn-mic-toggle").textContent = "🎙️ Mulai Mikrofon Live";
  $("btn-mic-toggle").classList.remove("btn-recording");
  $("btn-mic-toggle").classList.add("btn-primary");
}

/* Instant Simulation Buttons in Live Dashboard */
async function runLiveSim(condition) {
  try {
    const res = await fetch(`/api/predict/simulate?condition=${encodeURIComponent(condition)}`, { method: "POST" });
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || "Gagal prediksi");
    updateLiveUI(data);
  } catch (err) {
    showToast(err.message);
  }
}

async function runLiveProgressiveDemo() {
  if (STATE.progRunning) {
    stopLiveProgressiveDemo();
    return;
  }
  stopLiveMic();
  await fetch("/api/tracker/reset", { method: "POST" });
  STATE.riskHistory = [];
  STATE.specBuffer = [];

  STATE.progRunning = true;
  $("btn-live-prog").textContent = "⏹️ Stop Demo Progresif";
  $("btn-live-prog").classList.add("btn-recording");
  showToast("▶ Memutar skenario progresif: Lancar → Tersumbat Sebagian → Tersumbat Berat!");

  // Play audible progressive WAV in parallel while feeding sequential phases to AI
  const audioEl = new Audio(`/api/simulate/sample?condition=progressive&duration=18&t=${Date.now()}`);
  STATE._progAudio = audioEl;
  audioEl.play().catch(() => {});

  const sequence = [
    "lancar", "lancar", "lancar", "lancar", "lancar", "lancar",
    "tersumbat_sebagian", "tersumbat_sebagian", "tersumbat_sebagian", "tersumbat_sebagian", "tersumbat_sebagian", "tersumbat_sebagian",
    "tersumbat_berat", "tersumbat_berat", "tersumbat_berat", "tersumbat_berat", "tersumbat_berat", "tersumbat_berat",
  ];
  let step = 0;
  const tick = async () => {
    if (!STATE.progRunning || step >= sequence.length) {
      stopLiveProgressiveDemo();
      return;
    }
    await runLiveSim(sequence[step++]);
    STATE.progTimer = setTimeout(tick, 950);
  };
  tick();
}

function stopLiveProgressiveDemo() {
  STATE.progRunning = false;
  clearTimeout(STATE.progTimer);
  if (STATE._progAudio) {
    STATE._progAudio.pause();
    STATE._progAudio = null;
  }
  $("btn-live-prog").textContent = "▶ Demo Progresif + Audio";
  $("btn-live-prog").classList.remove("btn-recording");
}

$("btn-mic-toggle").addEventListener("click", toggleLiveMic);
$("btn-alarm-toggle").addEventListener("click", () => {
  STATE.alarmEnabled = !STATE.alarmEnabled;
  $("btn-alarm-toggle").textContent = STATE.alarmEnabled ? "🔔 Alarm Suara: Aktif" : "🔕 Alarm Suara: Off";
  $("btn-alarm-toggle").classList.toggle("btn-amber", STATE.alarmEnabled);
});
$("btn-reset-tracker").addEventListener("click", async () => {
  await fetch("/api/tracker/reset", { method: "POST" });
  STATE.riskHistory = [];
  STATE.specBuffer = [];
  drawRiskHistory();
  $("live-alert-feed").innerHTML = '<div class="alert-item">Riwayat sesi telah direset.</div>';
  showToast("Grafik & riwayat sesi direset.");
});

/* ============================================================================
 * TAB 2: STUDIO REKAM & DATASET PIPA PVC
 * ============================================================================ */
async function startStudioRecording() {
  if (STATE.recActive) return;
  stopLiveMic();
  try {
    const stream = await navigator.mediaDevices.getUserMedia({
      audio: { echoCancellation: false, noiseSuppression: false, autoGainControl: false },
    });
    const ctx = new (window.AudioContext || window.webkitAudioContext)();
    STATE.recAudioCtx = ctx;
    STATE.recStream = stream;
    STATE.recSampleRate = ctx.sampleRate;
    STATE.recChunks = [];
    STATE.recActive = true;
    STATE.recStartTime = performance.now();

    const src = ctx.createMediaStreamSource(stream);
    const proc = ctx.createScriptProcessor(4096, 1, 1);
    proc.onaudioprocess = (ev) => {
      if (!STATE.recActive) return;
      const inp = ev.inputBuffer.getChannelData(0);
      STATE.recChunks.push(new Float32Array(inp));
      // Compute VU meter RMS
      let sum = 0;
      for (let i = 0; i < inp.length; i++) sum += inp[i] * inp[i];
      const rms = Math.sqrt(sum / inp.length);
      const pct = Math.min(100, Math.round(rms * 380));
      $("rec-vu-fill").style.width = `${pct}%`;
    };
    src.connect(proc);
    proc.connect(ctx.destination);
    STATE.recNode = proc;

    const targetDur = parseFloat($("rec-duration").value) || 10;
    $("btn-start-record").disabled = true;
    $("btn-stop-record").disabled = false;
    $("btn-start-record").classList.add("btn-recording");

    STATE.recTimerId = setInterval(() => {
      const elapsed = (performance.now() - STATE.recStartTime) / 1000;
      $("rec-timer").textContent = `${elapsed.toFixed(1)} / ${targetDur} dtk`;
      if (elapsed >= targetDur) stopAndSaveRecording();
    }, 100);
  } catch (err) {
    showToast(`Gagal memulai perekaman: ${err.message}`);
  }
}

async function stopAndSaveRecording() {
  if (!STATE.recActive) return;
  STATE.recActive = false;
  clearInterval(STATE.recTimerId);
  $("rec-vu-fill").style.width = "0%";
  $("btn-start-record").disabled = false;
  $("btn-stop-record").disabled = true;
  $("btn-start-record").classList.remove("btn-recording");

  if (STATE.recNode) { try { STATE.recNode.disconnect(); } catch (_) {} }
  if (STATE.recStream) { STATE.recStream.getTracks().forEach((t) => t.stop()); }
  if (STATE.recAudioCtx) { try { STATE.recAudioCtx.close(); } catch (_) {} }

  const samples = concatFloat32(STATE.recChunks);
  if (samples.length < STATE.recSampleRate * 0.5) {
    showToast("Rekaman terlalu pendek (< 0.5 detik).");
    return;
  }

  const wavBlob = encodeWavBlob(samples, STATE.recSampleRate);
  const fd = new FormData();
  fd.append("file", wavBlob, "pvc_recording.wav");
  fd.append("label", $("rec-label").value);
  fd.append("notes", $("rec-notes").value || "Rekaman langsung mikrofon pipa PVC");
  fd.append("source", "real");

  showToast("Menyimpan rekaman pipa PVC...");
  const res = await fetch("/api/dataset/record", { method: "POST", body: fd });
  const data = await res.json();
  if (!res.ok) {
    showToast(data.detail || "Gagal menyimpan rekaman.");
    return;
  }
  $("rec-timer").textContent = "Tersimpan ✓";
  renderDatasetSummary(data.summary);
  showToast(`✓ Rekaman '${data.recording.label_display}' (${data.recording.duration_sec} dtk) tersimpan!`);
}

async function calibrateAmbientNoise() {
  stopLiveMic();
  try {
    const stream = await navigator.mediaDevices.getUserMedia({
      audio: { echoCancellation: false, noiseSuppression: false, autoGainControl: false },
    });
    const ctx = new (window.AudioContext || window.webkitAudioContext)();
    const chunks = [];
    const src = ctx.createMediaStreamSource(stream);
    const proc = ctx.createScriptProcessor(4096, 1, 1);
    proc.onaudioprocess = (ev) => chunks.push(new Float32Array(ev.inputBuffer.getChannelData(0)));
    src.connect(proc);
    proc.connect(ctx.destination);

    $("btn-cal-noise").disabled = true;
    $("btn-cal-noise").textContent = "⏳ Merekam Noise Lingkungan (3 dtk)...";

    setTimeout(async () => {
      proc.disconnect();
      stream.getTracks().forEach((t) => t.stop());
      const sr = ctx.sampleRate;
      ctx.close();

      const wavBlob = encodeWavBlob(concatFloat32(chunks), sr);
      const fd = new FormData();
      fd.append("file", wavBlob, "ambient_noise.wav");
      fd.append("name", "Kalibrasi Mikrofon Pipa Kering");
      const res = await fetch("/api/noise/calibrate", { method: "POST", body: fd });
      const data = await res.json();
      $("btn-cal-noise").disabled = false;
      $("btn-cal-noise").textContent = "🎙️ Rekam Noise Lingkungan (3 dtk)";
      if (res.ok) {
        showToast(`✓ Profil noise aktif (${data.noise_profile.rms_dbfs} dBFS). Spectral Subtraction siap!`);
        refreshStatus();
      } else {
        showToast(data.detail || "Gagal kalibrasi noise.");
      }
    }, 3000);
  } catch (err) {
    showToast(`Gagal mengakses mikrofon: ${err.message}`);
  }
}

function playSimAudio(condition) {
  const player = $("sim-audio-player");
  player.src = `/api/simulate/sample?condition=${encodeURIComponent(condition)}&duration=5&t=${Date.now()}`;
  player.play().catch(() => {});
}

async function refreshDataset() {
  const res = await fetch("/api/dataset");
  const data = await res.json();
  renderDatasetSummary(data);
}

function renderDatasetSummary(summary) {
  if (!summary) return;
  const filterSrc = $("dataset-filter-source")?.value || "all";

  // 3 Class Balance Cards
  const cardsEl = $("dataset-balance-cards");
  if (cardsEl && summary.per_class) {
    cardsEl.innerHTML = Object.entries(summary.per_class)
      .map(
        ([cls, info]) => `
        <div class="card" style="border-top: 3px solid ${info.color};">
          <div class="card-header" style="margin-bottom:6px;">
            <span class="card-title">${escapeHtml(info.label)}</span>
            <span class="badge badge-${cls}">${info.total_clips} klip</span>
          </div>
          <div class="kpi-val" style="color:${info.color};font-size:1.45rem;">${info.total_duration_sec} dtk</div>
          <div class="kpi-label">Asli PVC: <strong>${info.real_clips}</strong> · Simulasi: <strong>${info.synthetic_clips}</strong> · Jendela AI: <strong>${info.total_windows}</strong></div>
        </div>`
      )
      .join("");
  }

  // Recordings Table
  const tbody = $("dataset-tbody");
  if (!tbody) return;
  const rows = (summary.recordings || []).filter((r) => filterSrc === "all" || r.source === filterSrc);
  if (!rows.length) {
    tbody.innerHTML = '<tr><td colspan="7" style="text-align:center;color:#94a3b8;padding:24px;">Belum ada rekaman pada filter ini. Rekam dari pipa PVC atau generate dataset simulasi di atas.</td></tr>';
    return;
  }

  tbody.innerHTML = rows
    .map(
      (r) => `
      <tr>
        <td><span class="badge badge-${r.label}">${escapeHtml(r.label_display)}</span></td>
        <td><span class="badge badge-${r.source}">${r.source === "real" ? "ASLI PVC" : "SIMULASI"}</span></td>
        <td><code>${r.duration_sec}s</code> · ${r.n_windows} frame</td>
        <td>${escapeHtml(r.signal_quality?.quality_grade || "—")} <small style="color:#94a3b8;">(SNR ${r.signal_quality?.snr_db ?? 0} dB)</small></td>
        <td style="max-width:220px;color:#cbd5e1;">${escapeHtml(r.notes || "—")}</td>
        <td><audio controls preload="none" src="/api/dataset/audio/${encodeURIComponent(r.id)}" style="height:28px;width:185px;"></audio></td>
        <td><button class="btn btn-sm btn-danger" onclick="deleteClip('${encodeURIComponent(r.id)}')">Hapus</button></td>
      </tr>`
    )
    .join("");
}

async function deleteClip(recId) {
  const res = await fetch(`/api/dataset/${recId}`, { method: "DELETE" });
  const data = await res.json();
  if (res.ok) {
    renderDatasetSummary(data.summary);
    showToast("Rekaman dihapus.");
  }
}

$("btn-start-record").addEventListener("click", startStudioRecording);
$("btn-stop-record").addEventListener("click", stopAndSaveRecording);
$("btn-cal-noise").addEventListener("click", calibrateAmbientNoise);
$("btn-clear-noise").addEventListener("click", async () => {
  await fetch("/api/noise/calibrate", { method: "DELETE" });
  showToast("Filter noise dimatikan.");
  refreshStatus();
});
$("btn-upload-wav").addEventListener("click", async () => {
  const file = $("upload-wav-input").files[0];
  if (!file) { showToast("Pilih file .wav terlebih dahulu."); return; }
  const fd = new FormData();
  fd.append("file", file);
  fd.append("label", $("rec-label").value);
  fd.append("notes", $("rec-notes").value || `Upload file: ${file.name}`);
  fd.append("source", "real");
  const res = await fetch("/api/dataset/record", { method: "POST", body: fd });
  const data = await res.json();
  if (res.ok) {
    renderDatasetSummary(data.summary);
    $("upload-wav-input").value = "";
    showToast(`✓ File '${file.name}' ditambahkan ke dataset!`);
  } else {
    showToast(data.detail || "Gagal upload WAV.");
  }
});
$("btn-gen-demo").addEventListener("click", async () => {
  $("btn-gen-demo").disabled = true;
  $("btn-gen-demo").textContent = "⏳ Menghasilkan simulasi fisika...";
  const res = await fetch("/api/dataset/generate-demo", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ clips_per_class: 10, duration_sec: 5.0, replace_existing_synthetic: true }),
  });
  const data = await res.json();
  $("btn-gen-demo").disabled = false;
  $("btn-gen-demo").textContent = "⚡ Generate 30 Klip Simulasi (10/Kelas)";
  if (res.ok) {
    renderDatasetSummary(data.summary);
    showToast(`✓ ${data.created_count} klip simulasi fisika siap untuk pelatihan AI!`);
  }
});
$("btn-clear-sim").addEventListener("click", async () => {
  const res = await fetch("/api/dataset/clear", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ source_filter: "synthetic" }),
  });
  const data = await res.json();
  if (res.ok) {
    renderDatasetSummary(data.summary);
    showToast(`${data.removed} klip simulasi dihapus.`);
  }
});
$("dataset-filter-source").addEventListener("change", refreshDataset);

/* ============================================================================
 * TAB 3: AUTO-ML TRAINING & EVALUATION
 * ============================================================================ */
async function refreshModelReport() {
  const res = await fetch("/api/model/report");
  const data = await res.json();
  if (!data.model_ready || !data.report) return;
  STATE.report = data.report;
  renderEvaluationReport(data.report);
}

function renderEvaluationReport(r) {
  const em = r.ensemble_metrics;
  $("kpi-acc").textContent = `${(em.accuracy * 100).toFixed(1)}%`;
  $("kpi-f1").textContent = `${(em.macro_f1 * 100).toFixed(1)}%`;
  $("kpi-windows").textContent = `${r.n_windows_clean} / ${r.n_features}`;
  $("kpi-tinyml").textContent = `${((r.tinyml_distilled_accuracy || 0) * 100).toFixed(1)}%`;
  $("eval-cv-badge").textContent = r.cv_strategy;

  // Leaderboard
  $("leaderboard-tbody").innerHTML = (r.leaderboard || [])
    .map(
      (row) => `
      <tr class="${row.is_ensemble ? "highlight-row" : ""}">
        <td>${row.is_ensemble ? "⭐ " : ""}${escapeHtml(row.model)}</td>
        <td><strong>${(row.accuracy * 100).toFixed(2)}%</strong></td>
        <td><strong>${(row.macro_f1 * 100).toFixed(2)}%</strong></td>
        <td>${(row.macro_precision * 100).toFixed(2)}%</td>
        <td>${(row.macro_recall * 100).toFixed(2)}%</td>
        <td><code>${row.avg_inference_ms} ms</code></td>
      </tr>`
    )
    .join("");

  // 3x3 Confusion Matrix
  const labels = ["Lancar", "Sebagian", "Berat"];
  const cm = em.confusion_matrix || [[0, 0, 0], [0, 0, 0], [0, 0, 0]];
  const maxVal = Math.max(1, ...cm.flat());
  let html = `<div></div>` + labels.map((l) => `<div class="cm-head">Pred: ${l}</div>`).join("");
  cm.forEach((row, rIdx) => {
    html += `<div class="cm-head" style="text-align:right;padding-right:6px;">Akt: ${labels[rIdx]}</div>`;
    row.forEach((val, cIdx) => {
      const intensity = val / maxVal;
      const bg =
        rIdx === cIdx
          ? `rgba(16, 185, 129, ${0.14 + intensity * 0.52})`
          : val > 0
            ? `rgba(239, 68, 68, ${0.16 + intensity * 0.55})`
            : "rgba(15, 23, 42, 0.7)";
      html += `<div class="cm-cell" style="background:${bg};">${val}</div>`;
    });
  });
  $("cm-container").innerHTML = html;

  // Top-12 Feature Importances
  const fis = (r.feature_importances || []).slice(0, 12);
  const maxImp = Math.max(0.001, ...fis.map((f) => f.importance));
  $("fi-container").innerHTML = fis
    .map((f) => {
      const pct = Math.round((f.importance / maxImp) * 100);
      return `
      <div class="fi-row">
        <div class="fi-head">
          <span><strong>${escapeHtml(f.label_id)}</strong> <small style="color:#64748b;">[${escapeHtml(f.group)}]</small></span>
          <code>${(f.importance * 100).toFixed(2)}%</code>
        </div>
        <div class="bar-track"><div class="bar-fill" style="width:${pct}%;background:linear-gradient(90deg,#06b6d4,#3b82f6);"></div></div>
        <div class="fi-desc">${escapeHtml(f.physics)}</div>
      </div>`;
    })
    .join("");

  // PCA Maps
  if (r.pca_variance_explained) {
    const v0 = (r.pca_variance_explained[0] * 100).toFixed(1);
    const v1 = (r.pca_variance_explained[1] * 100).toFixed(1);
    $("pca-var-tag").textContent = `PC1 (${v0}%) + PC2 (${v1}%)`;
  }
  drawPcaMap("canvas-pca-eval", r.pca_points || []);
  drawPcaMap("canvas-pca-live", r.pca_points || []);
}

$("btn-train-model").addEventListener("click", async () => {
  const btn = $("btn-train-model");
  btn.disabled = true;
  btn.textContent = "⏳ Melatih 5 Model & Validasi CV...";
  $("train-status-msg").textContent = "Sedang mengekstrak 111 fitur hidro-akustik, menjalankan augmentasi fisika, dan memvalidasi 5 model dengan anti-leakage CV...";

  try {
    const payload = {
      source_filter: $("train-source").value,
      window_sec: parseFloat($("train-window").value),
      hop_sec: 0.35,
      use_augmentation: $("train-aug").value === "true",
      aug_variants: 2,
    };
    const res = await fetch("/api/train", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || "Pelatihan gagal");

    STATE.report = data.report;
    renderEvaluationReport(data.report);
    refreshStatus();
    $("train-status-msg").textContent = `✓ Selesai dalam ${data.report.train_duration_sec} detik! Akurasi Meta-Ensemble: ${(data.report.ensemble_metrics.accuracy * 100).toFixed(2)}% (${data.report.cv_strategy}).`;
    showToast("🚀 Model Meta-Ensemble berhasil dilatih & langsung aktif!");
  } catch (err) {
    $("train-status-msg").textContent = `Gagal: ${err.message}`;
    showToast(err.message, 5000);
  } finally {
    btn.disabled = false;
    btn.textContent = "🚀 Latih Model Ensemble";
  }
});

/* ============================================================================
 * TAB 4: BATCH TIMELINE & EARLY-WARNING LEAD TIME
 * ============================================================================ */
async function runBatchAnalysis(demoMode) {
  const fd = new FormData();
  fd.append("demo_progressive", demoMode ? "true" : "false");
  fd.append("window_sec", "1.5");
  fd.append("hop_sec", "0.4");

  if (!demoMode) {
    const f = $("batch-file-input").files[0];
    if (!f) { showToast("Pilih file WAV terlebih dahulu."); return; }
    fd.append("file", f);
  }

  showToast("Menganalisis timeline audio per jendela waktu...");
  const res = await fetch("/api/analyze/batch", { method: "POST", body: fd });
  const data = await res.json();
  if (!res.ok) { showToast(data.detail || "Gagal menganalisis file."); return; }

  $("batch-chart-title").textContent = `Timeline Deteksi Dini: ${data.source_name} (${data.duration_sec} dtk)`;
  $("b-early-t").textContent = data.first_early_warning_sec != null ? `${data.first_early_warning_sec} dtk` : "Tidak Ada";
  $("b-crit-t").textContent = data.first_critical_blockage_sec != null ? `${data.first_critical_blockage_sec} dtk` : "Tidak Ada";
  $("b-lead-t").textContent = data.early_warning_lead_time_sec != null ? `+${data.early_warning_lead_time_sec} dtk` : "—";
  $("b-peak-risk").textContent = `${data.peak_risk_score}%`;

  drawBatchTimeline(data.timeline || [], data.first_early_warning_sec, data.first_critical_blockage_sec);

  $("batch-tbody").innerHTML = (data.timeline || [])
    .map(
      (pt) => `
      <tr>
        <td><code>${pt.t_sec.toFixed(1)}s</code></td>
        <td><span class="badge badge-${pt.state}">${escapeHtml(pt.label)}</span></td>
        <td><strong>${pt.risk_score}%</strong></td>
        <td>${Math.round(pt.p_lancar * 100)}%</td>
        <td>${Math.round(pt.p_sebagian * 100)}%</td>
        <td>${Math.round(pt.p_berat * 100)}%</td>
        <td>${pt.centroid_hz} Hz</td>
        <td>${pt.lf_hf_db >= 0 ? "+" : ""}${pt.lf_hf_db}</td>
        <td>${pt.gurgle_pct}%</td>
      </tr>`
    )
    .join("");
  showToast("✓ Analisis timeline deteksi dini selesai!");
}

function drawBatchTimeline(timeline, earlyT, critT) {
  const cv = $("canvas-batch-timeline");
  const ctx = cv.getContext("2d");
  const w = cv.width, h = cv.height;
  ctx.fillStyle = "#050a12";
  ctx.fillRect(0, 0, w, h);
  if (timeline.length < 2) return;

  const padL = 44, padR = 20, padT = 24, padB = 30;
  const plotW = w - padL - padR;
  const plotH = h - padT - padB;
  const maxT = timeline[timeline.length - 1].t_sec || 1;
  const xOf = (t) => padL + (t / maxT) * plotW;
  const yOf = (val01) => padT + (1 - val01) * plotH;

  // Grid lines
  ctx.strokeStyle = "rgba(148,163,184,0.14)";
  ctx.fillStyle = "#94a3b8";
  ctx.font = "11px Consolas, monospace";
  [0, 0.25, 0.5, 0.75, 1.0].forEach((v) => {
    const y = yOf(v);
    ctx.beginPath(); ctx.moveTo(padL, y); ctx.lineTo(w - padR, y); ctx.stroke();
    ctx.fillText(`${Math.round(v * 100)}%`, 6, y + 4);
  });

  // Vertical Early Warning & Critical onset markers
  if (earlyT != null) {
    const x = xOf(earlyT);
    ctx.strokeStyle = "#f59e0b";
    ctx.setLineDash([5, 4]);
    ctx.beginPath(); ctx.moveTo(x, padT); ctx.lineTo(x, h - padB); ctx.stroke();
    ctx.fillStyle = "#fcd34d";
    ctx.fillText(`Deteksi Dini (${earlyT}s)`, x + 6, padT + 14);
  }
  if (critT != null) {
    const x = xOf(critT);
    ctx.strokeStyle = "#ef4444";
    ctx.setLineDash([5, 4]);
    ctx.beginPath(); ctx.moveTo(x, padT); ctx.lineTo(x, h - padB); ctx.stroke();
    ctx.fillStyle = "#fca5a5";
    ctx.fillText(`Kritis (${critT}s)`, x + 6, padT + 30);
  }
  ctx.setLineDash([]);

  const drawSeries = (getter, color, width = 2) => {
    ctx.strokeStyle = color;
    ctx.lineWidth = width;
    ctx.beginPath();
    timeline.forEach((pt, i) => {
      const x = xOf(pt.t_sec);
      const y = yOf(getter(pt));
      if (i === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    });
    ctx.stroke();
  };

  drawSeries((pt) => pt.p_lancar, "rgba(16,185,129,0.75)", 2);
  drawSeries((pt) => pt.p_sebagian, "rgba(245,158,11,0.85)", 2);
  drawSeries((pt) => pt.p_berat, "rgba(239,68,68,0.85)", 2);
  drawSeries((pt) => pt.risk_score / 100, "#38bdf8", 3.2);

  // X-axis labels
  ctx.fillStyle = "#94a3b8";
  const ticks = 6;
  for (let i = 0; i <= ticks; i++) {
    const t = (maxT * i) / ticks;
    ctx.fillText(`${t.toFixed(1)}s`, xOf(t) - 12, h - 10);
  }
}

$("btn-batch-upload").addEventListener("click", () => runBatchAnalysis(false));
$("btn-batch-demo").addEventListener("click", () => runBatchAnalysis(true));

function escapeHtml(s) {
  return String(s ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

// Kick off on load
refreshStatus();
