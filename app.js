/* ============================================================================
 * AcoustiDrain AI — Standalone GitHub Pages Studio Controller
 * 100% Client-Side: Live Web Audio API Mic + In-Browser ML Training + Visualizers
 * ============================================================================ */

const E = window.AcoustiDrainEngine;

const APP = {
  recordings: [], // { id, label, label_display, source, duration_sec, n_windows, notes, signal_quality, samples, url }
  model: null,
  noiseProfile: null,
  tracker: E.createTracker(0.48),
  liveMicActive: false,
  alarmEnabled: false,
  lastBeepTime: 0,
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
  progAudio: null,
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

function downloadTextFile(filename, text, mime = "text/plain") {
  const blob = new Blob([text], { type: mime });
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  a.remove();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}

function escapeHtml(s) {
  return String(s ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

function concatFloat32(chunks) {
  const total = chunks.reduce((acc, c) => acc + c.length, 0);
  const out = new Float32Array(total);
  let pos = 0;
  for (const c of chunks) { out.set(c, pos); pos += c.length; }
  return out;
}

/* ---------------- Navigation Tabs ---------------- */
document.querySelectorAll(".nav-btn").forEach((btn) => {
  btn.addEventListener("click", () => {
    const target = btn.dataset.tab;
    document.querySelectorAll(".nav-btn").forEach((b) => b.classList.remove("active"));
    document.querySelectorAll(".tab-panel").forEach((p) => p.classList.remove("active"));
    btn.classList.add("active");
    $(`tab-${target}`).classList.add("active");
    if (target === "dataset") renderDatasetUI();
    if (target === "train" && APP.model) renderEvaluationReport(APP.model.report);
  });
});

/* ---------------- Dataset Helpers ---------------- */
function addRecordingToStore(samples16k, label, source, notes) {
  const meta = E.CLASS_META[label];
  const { telemetry } = E.extractFeaturesAndTelemetry(samples16k, APP.noiseProfile);
  const wavBuf = E.encodeWavArrayBuffer(samples16k, E.SAMPLE_RATE);
  const url = URL.createObjectURL(new Blob([wavBuf], { type: "audio/wav" }));
  const rec = {
    id: `${label}_${Date.now()}_${Math.random().toString(36).slice(2, 6)}`,
    label,
    label_display: meta.label,
    source,
    duration_sec: Number((samples16k.length / E.SAMPLE_RATE).toFixed(2)),
    n_windows: E.sliceAudioWindows(samples16k, 1.5, 0.45).length,
    notes: notes || "",
    signal_quality: telemetry.signal_quality,
    samples: samples16k,
    url,
  };
  APP.recordings.unshift(rec);
  return rec;
}

function generateDemoDataset(clipsPerClass = 8, durationSec = 4.5, replaceSynthetic = true) {
  if (replaceSynthetic) clearRecordings("synthetic");
  E.CLASSES.forEach((cls, ci) => {
    for (let i = 0; i < clipsPerClass; i++) {
      const seed = 2026 + ci * 1000 + i * 19;
      const samples = E.synthesizeFlow(cls, durationSec, seed);
      addRecordingToStore(samples, cls, "synthetic", `Simulasi Fisika Pipa PVC #${i + 1} — ${E.CLASS_META[cls].label}`);
    }
  });
  renderDatasetUI();
}

function clearRecordings(sourceFilter) {
  const kept = [];
  let removed = 0;
  for (const r of APP.recordings) {
    if (sourceFilter === "all" || r.source === sourceFilter) {
      if (r.url) URL.revokeObjectURL(r.url);
      removed++;
    } else {
      kept.push(r);
    }
  }
  APP.recordings = kept;
  renderDatasetUI();
  return removed;
}

function deleteClip(recId) {
  const idx = APP.recordings.findIndex((r) => r.id === recId);
  if (idx >= 0) {
    if (APP.recordings[idx].url) URL.revokeObjectURL(APP.recordings[idx].url);
    APP.recordings.splice(idx, 1);
    renderDatasetUI();
    showToast("Rekaman dihapus.");
  }
}

function updateHeaderPills() {
  const pm = $("pill-model");
  const pmt = $("pill-model-text");
  if (APP.model) {
    pm.className = "pill ok";
    pmt.textContent = `AI Siap · Akurasi ${(APP.model.report.ensemble_metrics.accuracy * 100).toFixed(1)}%`;
  } else {
    pm.className = "pill warn";
    pmt.textContent = "Menyiapkan Model...";
  }
  const pn = $("pill-noise");
  const pnt = $("pill-noise-text");
  if (APP.noiseProfile && APP.noiseProfile.active) {
    pn.className = "pill active-cyan";
    pnt.textContent = `Noise Filter: Aktif (${APP.noiseProfile.rms_dbfs} dBFS)`;
    $("noise-status-box").textContent = `Aktif: ${APP.noiseProfile.name} (${APP.noiseProfile.rms_dbfs} dBFS)`;
  } else {
    pn.className = "pill";
    pnt.textContent = "Noise Filter: Off";
    $("noise-status-box").textContent = "Status Noise Profile: Belum dikalibrasi";
  }
}

/* ---------------- Tab 1: Live Monitoring & Visualizers ---------------- */
function triggerAlertTone(isCritical) {
  if (!APP.alarmEnabled) return;
  const now = Date.now();
  if (now - APP.lastBeepTime < (isCritical ? 1400 : 3200)) return;
  APP.lastBeepTime = now;
  try {
    const ctx = new (window.AudioContext || window.webkitAudioContext)();
    const osc = ctx.createOscillator();
    const gain = ctx.createGain();
    osc.type = isCritical ? "sawtooth" : "triangle";
    osc.frequency.value = isCritical ? 880 : 540;
    gain.gain.setValueAtTime(0.08, ctx.currentTime);
    gain.gain.exponentialRampToValueAtTime(0.001, ctx.currentTime + 0.25);
    osc.connect(gain); gain.connect(ctx.destination);
    osc.start(); osc.stop(ctx.currentTime + 0.26);
    setTimeout(() => ctx.close(), 350);
  } catch (_) {}
}

function updateLiveUI(data) {
  if (!data) return;
  const sm = data.smoothed;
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
  $("live-consensus").textContent = data.consensus_pct != null ? `Konsensus 4-Model: ${data.consensus_pct}%` : "Konsensus: —";

  const anom = data.anomaly || { is_anomaly: false };
  $("live-anomaly").textContent = anom.is_anomaly ? "OOD: Gangguan Luar!" : "OOD: Aliran Valid";
  $("live-anomaly").style.color = anom.is_anomaly ? "#fcd34d" : "#6ee7b7";
  $("live-action-banner").textContent = sm.action || data.action || "";

  if (sm.state === "tersumbat_berat") triggerAlertTone(true);
  else if (sm.state === "tersumbat_sebagian") triggerAlertTone(false);

  const risk = Number(sm.risk_score || 0);
  const circ = 314.16;
  const ring = $("risk-ring");
  ring.style.strokeDashoffset = (circ * (1 - Math.max(0, Math.min(100, risk)) / 100)).toFixed(1);
  ring.style.stroke = risk >= 70 ? "#ef4444" : risk >= 35 ? "#f59e0b" : "#10b981";
  $("risk-text").textContent = `${Math.round(risk)}%`;
  $("live-trend").textContent = sm.trend || "Stabil";

  const p = sm.probabilities || {};
  const p0 = Math.round((p.lancar || 0) * 100);
  const p1 = Math.round((p.tersumbat_sebagian || 0) * 100);
  const p2 = Math.round((p.tersumbat_berat || 0) * 100);
  $("prob-lancar-txt").textContent = `${p0}%`; $("prob-lancar-bar").style.width = `${p0}%`;
  $("prob-sebagian-txt").textContent = `${p1}%`; $("prob-sebagian-bar").style.width = `${p1}%`;
  $("prob-berat-txt").textContent = `${p2}%`; $("prob-berat-bar").style.width = `${p2}%`;

  const tel = data.telemetry;
  if (tel) {
    const sq = tel.signal_quality, ph = tel.physics;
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

  $("live-xai-list").innerHTML = (data.xai_reasons || []).map((r) => `<li>• ${escapeHtml(r)}</li>`).join("");
  $("live-vote-chips").innerHTML = Object.entries(data.model_votes || {})
    .map(([name, v]) => {
      const col = CLASS_COLORS[v.predicted_class] || "#94a3b8";
      return `<span class="vote-chip" style="border-color:${col}66;color:${col};">${name}: ${v.predicted_label} (${Math.round(v.confidence * 100)}%)</span>`;
    })
    .join("");

  if (APP.model && APP.model.report.pca_points) {
    drawPcaMap("canvas-pca-live", APP.model.report.pca_points, data.pca_point);
  }
  if (data.status !== "silent") {
    APP.riskHistory.push({ t: data.timestamp || "", risk, color: sm.color });
    if (APP.riskHistory.length > 70) APP.riskHistory.shift();
    drawRiskHistory();
  }
  if (data.recent_alerts && data.recent_alerts.length) {
    $("live-alert-feed").innerHTML = data.recent_alerts
      .map((a) => `<div class="alert-item ${a.level}"><strong>[${a.time}] ${escapeHtml(a.title)}</strong><div style="color:#94a3b8;margin-top:2px;">${escapeHtml(a.detail)}</div></div>`)
      .join("");
  }
}

/* Canvas Renderers */
function drawWaveform(samples, strokeColor) {
  const cv = $("canvas-waveform"), ctx = cv.getContext("2d"), w = cv.width, h = cv.height;
  ctx.fillStyle = "#050a12"; ctx.fillRect(0, 0, w, h);
  ctx.strokeStyle = "rgba(148,163,184,0.16)"; ctx.beginPath(); ctx.moveTo(0, h / 2); ctx.lineTo(w, h / 2); ctx.stroke();
  if (!samples.length) return;
  ctx.strokeStyle = strokeColor; ctx.lineWidth = 2; ctx.beginPath();
  for (let i = 0; i < samples.length; i++) {
    const x = (i / (samples.length - 1)) * w;
    const y = h / 2 - samples[i] * (h * 0.44);
    if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
  }
  ctx.stroke();
}

function heatColor(v) {
  const x = Math.max(0, Math.min(1, v));
  let r, g, b;
  if (x < 0.35) { const k = x / 0.35; r = Math.round(5 + k * 10); g = Math.round(12 + k * 80); b = Math.round(28 + k * 120); }
  else if (x < 0.7) { const k = (x - 0.35) / 0.35; r = Math.round(15 + k * 230); g = Math.round(92 + k * 115); b = Math.round(148 - k * 80); }
  else { const k = (x - 0.7) / 0.3; r = Math.round(245 + k * 10); g = Math.round(207 - k * 145); b = Math.round(68 - k * 30); }
  return `rgb(${r},${g},${b})`;
}

function pushSpectrogram(melCol) {
  if (!melCol.length) return;
  APP.specBuffer.push(melCol);
  if (APP.specBuffer.length > 60) APP.specBuffer.shift();
  const cv = $("canvas-spectrogram"), ctx = cv.getContext("2d"), w = cv.width, h = cv.height;
  ctx.fillStyle = "#050a12"; ctx.fillRect(0, 0, w, h);
  const cols = APP.specBuffer.length, colW = w / 60, bins = melCol.length, binH = h / bins;
  for (let c = 0; c < cols; c++) {
    const arr = APP.specBuffer[c], x = w - (cols - c) * colW;
    for (let b = 0; b < bins; b++) {
      ctx.fillStyle = heatColor(arr[b]);
      ctx.fillRect(x, h - (b + 1) * binH, colW + 0.8, binH + 0.8);
    }
  }
}

function drawSubbands(subbands) {
  const cv = $("canvas-subbands"), ctx = cv.getContext("2d"), w = cv.width, h = cv.height;
  ctx.fillStyle = "#050a12"; ctx.fillRect(0, 0, w, h);
  if (!subbands.length) return;
  const padL = 12, padB = 26, padT = 14, plotH = h - padB - padT;
  const barSlot = (w - padL * 2) / subbands.length, barW = barSlot * 0.68;
  const maxE = Math.max(0.35, ...subbands.map((s) => s.energy));
  const bandColors = ["#ef4444", "#f97316", "#f59e0b", "#eab308", "#06b6d4", "#0ea5e9", "#3b82f6", "#8b5cf6"];
  subbands.forEach((sb, i) => {
    const x = padL + i * barSlot + (barSlot - barW) / 2;
    const bh = Math.max(3, (sb.energy / maxE) * plotH);
    ctx.fillStyle = bandColors[i % bandColors.length];
    ctx.fillRect(x, h - padB - bh, barW, bh);
    ctx.fillStyle = "#94a3b8"; ctx.font = "10px Consolas, monospace"; ctx.textAlign = "center";
    ctx.fillText(sb.range.split("-")[0], x + barW / 2, h - 9);
  });
}

function drawRiskHistory() {
  const cv = $("canvas-risk-history"), ctx = cv.getContext("2d"), w = cv.width, h = cv.height;
  ctx.fillStyle = "#050a12"; ctx.fillRect(0, 0, w, h);
  ctx.setLineDash([4, 4]);
  ctx.strokeStyle = "rgba(245,158,11,0.45)"; ctx.beginPath(); ctx.moveTo(0, h * 0.6); ctx.lineTo(w, h * 0.6); ctx.stroke();
  ctx.strokeStyle = "rgba(239,68,68,0.5)"; ctx.beginPath(); ctx.moveTo(0, h * 0.25); ctx.lineTo(w, h * 0.25); ctx.stroke();
  ctx.setLineDash([]);
  const pts = APP.riskHistory;
  if (pts.length < 2) return;
  ctx.strokeStyle = "#38bdf8"; ctx.lineWidth = 2.4; ctx.beginPath();
  pts.forEach((pt, idx) => {
    const x = (idx / Math.max(1, pts.length - 1)) * w;
    const y = h - (pt.risk / 100) * (h - 12) - 6;
    if (idx === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
  });
  ctx.stroke();
  const last = pts[pts.length - 1];
  ctx.fillStyle = last.color || "#38bdf8";
  ctx.beginPath(); ctx.arc(w - 3, h - (last.risk / 100) * (h - 12) - 6, 4.5, 0, Math.PI * 2); ctx.fill();
}

function drawPcaMap(canvasId, points, livePoint = null) {
  const cv = $(canvasId); if (!cv) return;
  const ctx = cv.getContext("2d"), w = cv.width, h = cv.height;
  ctx.fillStyle = "#050a12"; ctx.fillRect(0, 0, w, h);
  if (!points || !points.length) return;
  let minX = Infinity, maxX = -Infinity, minY = Infinity, maxY = -Infinity;
  points.forEach((p) => { minX = Math.min(minX, p.x); maxX = Math.max(maxX, p.x); minY = Math.min(minY, p.y); maxY = Math.max(maxY, p.y); });
  if (livePoint) { minX = Math.min(minX, livePoint.x); maxX = Math.max(maxX, livePoint.x); minY = Math.min(minY, livePoint.y); maxY = Math.max(maxY, livePoint.y); }
  const pad = 22;
  const sx = (x) => pad + ((x - minX) / Math.max(maxX - minX, 1e-4)) * (w - pad * 2);
  const sy = (y) => h - pad - ((y - minY) / Math.max(maxY - minY, 1e-4)) * (h - pad * 2);
  ctx.strokeStyle = "rgba(148,163,184,0.1)";
  ctx.beginPath(); ctx.moveTo(w / 2, 0); ctx.lineTo(w / 2, h); ctx.moveTo(0, h / 2); ctx.lineTo(w, h / 2); ctx.stroke();
  points.forEach((p) => {
    ctx.fillStyle = (CLASS_COLORS[p.class] || "#94a3b8") + "bb";
    ctx.beginPath(); ctx.arc(sx(p.x), sy(p.y), canvasId === "canvas-pca-eval" ? 4.4 : 3.2, 0, Math.PI * 2); ctx.fill();
  });
  if (livePoint) {
    const lx = sx(livePoint.x), ly = sy(livePoint.y);
    ctx.strokeStyle = "rgba(56,189,248,0.9)"; ctx.lineWidth = 2;
    ctx.beginPath(); ctx.arc(lx, ly, 11, 0, Math.PI * 2); ctx.stroke();
    ctx.fillStyle = "#ffffff"; ctx.beginPath(); ctx.arc(lx, ly, 5, 0, Math.PI * 2); ctx.fill();
  }
  ctx.font = "11px Segoe UI, sans-serif";
  [["Lancar", "#10b981"], ["Sebagian", "#f59e0b"], ["Berat", "#ef4444"]].forEach(([txt, col], idx) => {
    const lx = 12 + idx * 78;
    ctx.fillStyle = col; ctx.beginPath(); ctx.arc(lx, 12, 4, 0, Math.PI * 2); ctx.fill();
    ctx.fillStyle = "#cbd5e1"; ctx.fillText(txt, lx + 8, 16);
  });
}

/* Live Microphone Inference (100% Browser Web Audio API) */
async function toggleLiveMic() {
  if (APP.liveMicActive) { stopLiveMic(); return; }
  stopLiveProgressiveDemo();
  if (!APP.model) { showToast("Model AI sedang disiapkan..."); return; }

  try {
    const stream = await navigator.mediaDevices.getUserMedia({
      audio: { echoCancellation: false, noiseSuppression: false, autoGainControl: false },
    });
    const audioCtx = new (window.AudioContext || window.webkitAudioContext)();
    const sr = audioCtx.sampleRate;
    const winSamples = Math.round(sr * 1.5);
    APP.ringBuffer = new Float32Array(winSamples);
    APP.ringWritePos = 0; APP.ringFilled = 0;
    APP.audioCtx = audioCtx; APP.mediaStream = stream;

    const source = audioCtx.createMediaStreamSource(stream);
    const proc = audioCtx.createScriptProcessor(4096, 1, 1);
    proc.onaudioprocess = (ev) => {
      const inp = ev.inputBuffer.getChannelData(0);
      const rb = APP.ringBuffer;
      for (let i = 0; i < inp.length; i++) {
        rb[APP.ringWritePos] = inp[i];
        APP.ringWritePos = (APP.ringWritePos + 1) % rb.length;
      }
      APP.ringFilled = Math.min(rb.length, APP.ringFilled + inp.length);
    };
    source.connect(proc); proc.connect(audioCtx.destination);
    APP.scriptNode = proc;

    APP.streamTimer = setInterval(() => {
      if (APP.ringFilled < sr * 0.6 || !APP.model) return;
      const rb = APP.ringBuffer;
      const linear = new Float32Array(rb.length);
      const tailLen = rb.length - APP.ringWritePos;
      linear.set(rb.subarray(APP.ringWritePos), 0);
      linear.set(rb.subarray(0, APP.ringWritePos), tailLen);
      const resampled = E.resampleLinear(linear, sr, E.SAMPLE_RATE);
      const pred = APP.model.predictAudio(resampled, APP.noiseProfile);
      updateLiveUI(APP.tracker.update(pred));
    }, 450);

    APP.liveMicActive = true;
    $("btn-mic-toggle").textContent = "⏹️ Hentikan Mikrofon Live";
    $("btn-mic-toggle").classList.remove("btn-primary");
    $("btn-mic-toggle").classList.add("btn-recording");
    showToast("🎙️ Mikrofon Live Aktif langsung di browser! Mendeteksi pola akustik...");
  } catch (err) {
    showToast(`Gagal mengakses mikrofon: ${err.message}`);
  }
}

function stopLiveMic() {
  clearInterval(APP.streamTimer);
  if (APP.scriptNode) { try { APP.scriptNode.disconnect(); } catch (_) {} APP.scriptNode = null; }
  if (APP.mediaStream) { APP.mediaStream.getTracks().forEach((t) => t.stop()); APP.mediaStream = null; }
  if (APP.audioCtx) { try { APP.audioCtx.close(); } catch (_) {} APP.audioCtx = null; }
  APP.liveMicActive = false;
  $("btn-mic-toggle").textContent = "🎙️ Mulai Mikrofon Live";
  $("btn-mic-toggle").classList.remove("btn-recording");
  $("btn-mic-toggle").classList.add("btn-primary");
}

function runLiveSim(condition) {
  if (!APP.model) { showToast("Model AI belum siap."); return; }
  const samples = E.synthesizeFlow(condition, 1.5, null);
  const pred = APP.model.predictAudio(samples, APP.noiseProfile);
  updateLiveUI(APP.tracker.update(pred));
}

function runLiveProgressiveDemo() {
  if (APP.progRunning) { stopLiveProgressiveDemo(); return; }
  if (!APP.model) { showToast("Model AI belum siap."); return; }
  stopLiveMic();
  APP.tracker.reset();
  APP.riskHistory = []; APP.specBuffer = [];

  APP.progRunning = true;
  $("btn-live-prog").textContent = "⏹️ Stop Demo Progresif";
  $("btn-live-prog").classList.add("btn-recording");
  showToast("▶ Memutar skenario progresif: Lancar → Tersumbat Sebagian → Tersumbat Berat!");

  const progSamples = E.synthesizeProgressiveScenario(6.0, Date.now() % 100000);
  const wavUrl = URL.createObjectURL(new Blob([E.encodeWavArrayBuffer(progSamples, E.SAMPLE_RATE)], { type: "audio/wav" }));
  const audioEl = new Audio(wavUrl);
  APP.progAudio = audioEl;
  APP.progWavUrl = wavUrl;
  audioEl.play().catch(() => {});

  const winN = Math.round(1.5 * E.SAMPLE_RATE);
  const stepN = Math.round(0.85 * E.SAMPLE_RATE);
  let pos = 0;

  const tick = () => {
    if (!APP.progRunning || pos + winN > progSamples.length) {
      stopLiveProgressiveDemo();
      return;
    }
    const seg = progSamples.subarray(pos, pos + winN);
    const pred = APP.model.predictAudio(seg, APP.noiseProfile);
    updateLiveUI(APP.tracker.update(pred));
    pos += stepN;
    APP.progTimer = setTimeout(tick, 850);
  };
  tick();
}

function stopLiveProgressiveDemo() {
  APP.progRunning = false;
  clearTimeout(APP.progTimer);
  if (APP.progAudio) { APP.progAudio.pause(); APP.progAudio = null; }
  if (APP.progWavUrl) { URL.revokeObjectURL(APP.progWavUrl); APP.progWavUrl = null; }
  $("btn-live-prog").textContent = "▶ Demo Progresif + Audio";
  $("btn-live-prog").classList.remove("btn-recording");
}

$("btn-mic-toggle").addEventListener("click", toggleLiveMic);
$("btn-alarm-toggle").addEventListener("click", () => {
  APP.alarmEnabled = !APP.alarmEnabled;
  $("btn-alarm-toggle").textContent = APP.alarmEnabled ? "🔔 Alarm Suara: Aktif" : "🔕 Alarm Suara: Off";
  $("btn-alarm-toggle").classList.toggle("btn-amber", APP.alarmEnabled);
});
$("btn-reset-tracker").addEventListener("click", () => {
  APP.tracker.reset();
  APP.riskHistory = []; APP.specBuffer = [];
  drawRiskHistory();
  $("live-alert-feed").innerHTML = '<div class="alert-item">Riwayat sesi telah direset.</div>';
  showToast("Grafik & riwayat sesi direset.");
});
$("btn-export-csv").addEventListener("click", () => {
  downloadTextFile("acoustidrain_telemetry_log.csv", APP.tracker.exportCSV(), "text/csv");
  showToast("✓ Log telemetri CSV berhasil diunduh!");
});

/* ---------------- Tab 2: Studio Recorder & Dataset ---------------- */
async function startStudioRecording() {
  if (APP.recActive) return;
  stopLiveMic();
  try {
    const stream = await navigator.mediaDevices.getUserMedia({
      audio: { echoCancellation: false, noiseSuppression: false, autoGainControl: false },
    });
    const ctx = new (window.AudioContext || window.webkitAudioContext)();
    APP.recAudioCtx = ctx; APP.recStream = stream; APP.recSampleRate = ctx.sampleRate;
    APP.recChunks = []; APP.recActive = true; APP.recStartTime = performance.now();

    const src = ctx.createMediaStreamSource(stream);
    const proc = ctx.createScriptProcessor(4096, 1, 1);
    proc.onaudioprocess = (ev) => {
      if (!APP.recActive) return;
      const inp = ev.inputBuffer.getChannelData(0);
      APP.recChunks.push(new Float32Array(inp));
      let s = 0; for (let i = 0; i < inp.length; i++) s += inp[i] * inp[i];
      $("rec-vu-fill").style.width = `${Math.min(100, Math.round(Math.sqrt(s / inp.length) * 380))}%`;
    };
    src.connect(proc); proc.connect(ctx.destination); APP.recNode = proc;

    const targetDur = parseFloat($("rec-duration").value) || 8;
    $("btn-start-record").disabled = true; $("btn-stop-record").disabled = false;
    $("btn-start-record").classList.add("btn-recording");

    APP.recTimerId = setInterval(() => {
      const el = (performance.now() - APP.recStartTime) / 1000;
      $("rec-timer").textContent = `${el.toFixed(1)} / ${targetDur} dtk`;
      if (el >= targetDur) stopAndSaveRecording();
    }, 100);
  } catch (err) {
    showToast(`Gagal memulai perekaman: ${err.message}`);
  }
}

function stopAndSaveRecording() {
  if (!APP.recActive) return;
  APP.recActive = false; clearInterval(APP.recTimerId);
  $("rec-vu-fill").style.width = "0%";
  $("btn-start-record").disabled = false; $("btn-stop-record").disabled = true;
  $("btn-start-record").classList.remove("btn-recording");
  if (APP.recNode) { try { APP.recNode.disconnect(); } catch (_) {} }
  if (APP.recStream) APP.recStream.getTracks().forEach((t) => t.stop());
  if (APP.recAudioCtx) { try { APP.recAudioCtx.close(); } catch (_) {} }

  const raw = concatFloat32(APP.recChunks);
  if (raw.length < APP.recSampleRate * 0.5) { showToast("Rekaman terlalu pendek (< 0.5 detik)."); return; }
  const samples16k = E.resampleLinear(raw, APP.recSampleRate, E.SAMPLE_RATE);
  const label = $("rec-label").value;
  const notes = $("rec-notes").value || "Rekaman langsung mikrofon pipa PVC";
  const rec = addRecordingToStore(samples16k, label, "real", notes);
  $("rec-timer").textContent = "Tersimpan ✓";
  renderDatasetUI();
  showToast(`✓ Rekaman '${rec.label_display}' (${rec.duration_sec} dtk) tersimpan!`);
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
    src.connect(proc); proc.connect(ctx.destination);

    $("btn-cal-noise").disabled = true;
    $("btn-cal-noise").textContent = "⏳ Merekam Noise Lingkungan (3 dtk)...";

    setTimeout(() => {
      proc.disconnect(); stream.getTracks().forEach((t) => t.stop());
      const sr = ctx.sampleRate; ctx.close();
      const s16 = E.resampleLinear(concatFloat32(chunks), sr, E.SAMPLE_RATE);
      APP.noiseProfile = E.estimateNoiseProfile(s16, "Kalibrasi Pipa Kering");
      $("btn-cal-noise").disabled = false;
      $("btn-cal-noise").textContent = "🎙️ Rekam Noise Lingkungan (3 dtk)";
      updateHeaderPills();
      showToast(`✓ Profil noise aktif (${APP.noiseProfile.rms_dbfs} dBFS). Spectral Subtraction menyala!`);
    }, 3000);
  } catch (err) {
    showToast(`Gagal mengakses mikrofon: ${err.message}`);
  }
}

function playSimAudio(condition) {
  const player = $("sim-audio-player");
  const samples = E.synthesizeFlow(condition, 4.5, null);
  const url = URL.createObjectURL(new Blob([E.encodeWavArrayBuffer(samples, E.SAMPLE_RATE)], { type: "audio/wav" }));
  player.src = url;
  player.play().catch(() => {});
}

function renderDatasetUI() {
  const filterSrc = $("dataset-filter-source")?.value || "all";
  const cardsEl = $("dataset-balance-cards");
  if (cardsEl) {
    cardsEl.innerHTML = E.CLASSES.map((cls) => {
      const meta = E.CLASS_META[cls];
      const items = APP.recordings.filter((r) => r.label === cls);
      const realC = items.filter((r) => r.source === "real").length;
      const synC = items.filter((r) => r.source === "synthetic").length;
      const dur = items.reduce((a, r) => a + r.duration_sec, 0).toFixed(1);
      const wins = items.reduce((a, r) => a + r.n_windows, 0);
      return `
        <div class="card" style="border-top:3px solid ${meta.color};">
          <div class="card-header" style="margin-bottom:6px;">
            <span class="card-title">${meta.label}</span>
            <span class="badge badge-${cls}">${items.length} klip</span>
          </div>
          <div class="kpi-val" style="color:${meta.color};font-size:1.45rem;">${dur} dtk</div>
          <div class="kpi-label">Asli PVC: <strong>${realC}</strong> · Simulasi: <strong>${synC}</strong> · Jendela AI: <strong>${wins}</strong></div>
        </div>`;
    }).join("");
  }

  const tbody = $("dataset-tbody");
  if (!tbody) return;
  const rows = APP.recordings.filter((r) => filterSrc === "all" || r.source === filterSrc);
  if (!rows.length) {
    tbody.innerHTML = '<tr><td colspan="7" style="text-align:center;color:#94a3b8;padding:24px;">Belum ada rekaman pada filter ini.</td></tr>';
    return;
  }
  tbody.innerHTML = rows
    .map((r) => `
      <tr>
        <td><span class="badge badge-${r.label}">${escapeHtml(r.label_display)}</span></td>
        <td><span class="badge badge-${r.source}">${r.source === "real" ? "ASLI PVC" : "SIMULASI"}</span></td>
        <td><code>${r.duration_sec}s</code> · ${r.n_windows} frame</td>
        <td>${escapeHtml(r.signal_quality?.quality_grade || "—")} <small style="color:#94a3b8;">(SNR ${r.signal_quality?.snr_db ?? 0} dB)</small></td>
        <td style="max-width:220px;color:#cbd5e1;">${escapeHtml(r.notes || "—")}</td>
        <td><audio controls preload="none" src="${r.url}" style="height:28px;width:185px;"></audio></td>
        <td><button class="btn btn-sm btn-danger" onclick="deleteClip('${r.id}')">Hapus</button></td>
      </tr>`)
    .join("");
}

$("btn-start-record").addEventListener("click", startStudioRecording);
$("btn-stop-record").addEventListener("click", stopAndSaveRecording);
$("btn-cal-noise").addEventListener("click", calibrateAmbientNoise);
$("btn-clear-noise").addEventListener("click", () => {
  APP.noiseProfile = null; updateHeaderPills(); showToast("Filter noise dimatikan.");
});
$("btn-upload-wav").addEventListener("click", async () => {
  const f = $("upload-wav-input").files[0];
  if (!f) { showToast("Pilih file .wav terlebih dahulu."); return; }
  try {
    const samples = E.decodeWavArrayBuffer(await f.arrayBuffer());
    addRecordingToStore(samples, $("rec-label").value, "real", $("rec-notes").value || `Upload: ${f.name}`);
    $("upload-wav-input").value = "";
    renderDatasetUI();
    showToast(`✓ File '${f.name}' ditambahkan ke dataset!`);
  } catch (err) {
    showToast(`Gagal membaca WAV: ${err.message}`);
  }
});
$("btn-gen-demo").addEventListener("click", () => {
  generateDemoDataset(8, 4.5, true);
  showToast("✓ 24 klip simulasi fisika pipa PVC siap untuk pelatihan AI!");
});
$("btn-clear-sim").addEventListener("click", () => {
  const n = clearRecordings("synthetic");
  showToast(`${n} klip simulasi dihapus.`);
});
$("dataset-filter-source").addEventListener("change", renderDatasetUI);

/* ---------------- Tab 3: Auto-ML Training & Evaluation ---------------- */
function runTraining(sourceFilter, windowSec, useAug) {
  const subset = APP.recordings.filter((r) => sourceFilter === "all" || r.source === sourceFilter);
  const trained = E.trainMetaEnsemble(subset, {
    windowSec,
    hopSec: 0.45,
    useAugmentation: useAug,
    augVariants: useAug ? 1 : 0,
    noiseProfile: APP.noiseProfile,
  });
  APP.model = trained;
  APP.tracker.reset();
  renderEvaluationReport(trained.report);
  updateHeaderPills();
  return trained.report;
}

function renderEvaluationReport(r) {
  const em = r.ensemble_metrics;
  $("kpi-acc").textContent = `${(em.accuracy * 100).toFixed(1)}%`;
  $("kpi-f1").textContent = `${(em.macro_f1 * 100).toFixed(1)}%`;
  $("kpi-windows").textContent = `${r.n_windows_clean} / ${r.n_features}`;
  $("kpi-tinyml").textContent = `${((r.tinyml_distilled_accuracy || 0) * 100).toFixed(1)}%`;
  $("eval-cv-badge").textContent = r.cv_strategy;

  $("leaderboard-tbody").innerHTML = r.leaderboard
    .map((row) => `
      <tr class="${row.is_ensemble ? "highlight-row" : ""}">
        <td>${row.is_ensemble ? "⭐ " : ""}${escapeHtml(row.model)}</td>
        <td><strong>${(row.accuracy * 100).toFixed(2)}%</strong></td>
        <td><strong>${(row.macro_f1 * 100).toFixed(2)}%</strong></td>
        <td>${(row.macro_precision * 100).toFixed(2)}%</td>
        <td>${(row.macro_recall * 100).toFixed(2)}%</td>
        <td><code>${row.avg_inference_ms} ms</code></td>
      </tr>`)
    .join("");

  const labels = ["Lancar", "Sebagian", "Berat"];
  const cm = em.confusion_matrix;
  const maxVal = Math.max(1, ...cm.flat());
  let html = `<div></div>` + labels.map((l) => `<div class="cm-head">Pred: ${l}</div>`).join("");
  cm.forEach((row, rIdx) => {
    html += `<div class="cm-head" style="text-align:right;padding-right:6px;">Akt: ${labels[rIdx]}</div>`;
    row.forEach((val, cIdx) => {
      const inten = val / maxVal;
      const bg = rIdx === cIdx ? `rgba(16,185,129,${0.14 + inten * 0.52})` : val > 0 ? `rgba(239,68,68,${0.16 + inten * 0.55})` : "rgba(15,23,42,0.7)";
      html += `<div class="cm-cell" style="background:${bg};">${val}</div>`;
    });
  });
  $("cm-container").innerHTML = html;

  const fis = r.feature_importances.slice(0, 12);
  const maxImp = Math.max(0.001, ...fis.map((f) => f.importance));
  $("fi-container").innerHTML = fis
    .map((f) => `
      <div class="fi-row">
        <div class="fi-head">
          <span><strong>${escapeHtml(f.label_id)}</strong> <small style="color:#64748b;">[${escapeHtml(f.group)}]</small></span>
          <code>${(f.importance * 100).toFixed(2)}%</code>
        </div>
        <div class="bar-track"><div class="bar-fill" style="width:${Math.round((f.importance / maxImp) * 100)}%;background:linear-gradient(90deg,#06b6d4,#3b82f6);"></div></div>
        <div class="fi-desc">${escapeHtml(f.physics)}</div>
      </div>`)
    .join("");

  $("pca-var-tag").textContent = `PC1 (${(r.pca_variance_explained[0] * 100).toFixed(1)}%) + PC2 (${(r.pca_variance_explained[1] * 100).toFixed(1)}%)`;
  drawPcaMap("canvas-pca-eval", r.pca_points);
  drawPcaMap("canvas-pca-live", r.pca_points);
}

$("btn-train-model").addEventListener("click", () => {
  const btn = $("btn-train-model");
  btn.disabled = true; btn.textContent = "⏳ Melatih 4 Model di Browser...";
  $("train-status-msg").textContent = "Mengekstrak 74 fitur hidro-akustik, augmentasi fisika, dan menjalankan StratifiedGroupKFold...";
  setTimeout(() => {
    try {
      const rep = runTraining($("train-source").value, parseFloat($("train-window").value), $("train-aug").value === "true");
      $("train-status-msg").textContent = `✓ Selesai dalam ${rep.train_duration_sec} detik langsung di browser! Akurasi Meta-Ensemble: ${(rep.ensemble_metrics.accuracy * 100).toFixed(2)}% (${rep.cv_strategy}).`;
      showToast("🚀 Model 4-Ensemble berhasil dilatih & langsung aktif!");
    } catch (err) {
      $("train-status-msg").textContent = `Gagal: ${err.message}`;
      showToast(err.message, 4500);
    } finally {
      btn.disabled = false; btn.textContent = "🚀 Latih Model Ensemble";
    }
  }, 50);
});

$("btn-download-tinyml").addEventListener("click", () => {
  if (!APP.model) { showToast("Latih model terlebih dahulu."); return; }
  downloadTextFile("acoustidrain_tinyml.h", APP.model.exportTinyMLHeader(), "text/plain");
  showToast("✓ File TinyML C++ (acoustidrain_tinyml.h) siap untuk ESP32!");
});

/* ---------------- Tab 4: Batch Timeline Analyzer ---------------- */
async function runBatch(demoMode) {
  if (!APP.model) { showToast("Model AI belum siap."); return; }
  let samples, name;
  if (demoMode) {
    samples = E.synthesizeProgressiveScenario(6.0, 2026);
    name = "Simulasi Progresif Pipa PVC (Lancar → Sebagian → Berat)";
  } else {
    const f = $("batch-file-input").files[0];
    if (!f) { showToast("Pilih file WAV terlebih dahulu."); return; }
    try {
      samples = E.decodeWavArrayBuffer(await f.arrayBuffer());
      name = f.name;
    } catch (err) {
      showToast(`Gagal membaca WAV: ${err.message}`); return;
    }
  }
  const res = E.analyzeTimeline(samples, APP.model, APP.noiseProfile, 1.5, 0.4);
  $("batch-chart-title").textContent = `Timeline Deteksi Dini: ${name} (${res.duration_sec} dtk)`;
  $("b-early-t").textContent = res.first_early_warning_sec != null ? `${res.first_early_warning_sec} dtk` : "Tidak Ada";
  $("b-crit-t").textContent = res.first_critical_blockage_sec != null ? `${res.first_critical_blockage_sec} dtk` : "Tidak Ada";
  $("b-lead-t").textContent = res.early_warning_lead_time_sec != null ? `+${res.early_warning_lead_time_sec} dtk` : "—";
  $("b-peak-risk").textContent = `${res.peak_risk_score}%`;

  drawBatchTimeline(res.timeline, res.first_early_warning_sec, res.first_critical_blockage_sec);
  $("batch-tbody").innerHTML = res.timeline
    .map((pt) => `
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
      </tr>`)
    .join("");
  showToast("✓ Analisis timeline deteksi dini selesai!");
}

function drawBatchTimeline(timeline, earlyT, critT) {
  const cv = $("canvas-batch-timeline"), ctx = cv.getContext("2d"), w = cv.width, h = cv.height;
  ctx.fillStyle = "#050a12"; ctx.fillRect(0, 0, w, h);
  if (timeline.length < 2) return;
  const padL = 44, padR = 20, padT = 24, padB = 30, plotW = w - padL - padR, plotH = h - padT - padB;
  const maxT = timeline[timeline.length - 1].t_sec || 1;
  const xOf = (t) => padL + (t / maxT) * plotW;
  const yOf = (v) => padT + (1 - v) * plotH;

  ctx.strokeStyle = "rgba(148,163,184,0.14)"; ctx.fillStyle = "#94a3b8"; ctx.font = "11px Consolas, monospace";
  [0, 0.25, 0.5, 0.75, 1].forEach((v) => {
    const y = yOf(v); ctx.beginPath(); ctx.moveTo(padL, y); ctx.lineTo(w - padR, y); ctx.stroke();
    ctx.fillText(`${Math.round(v * 100)}%`, 6, y + 4);
  });
  if (earlyT != null) {
    const x = xOf(earlyT); ctx.strokeStyle = "#f59e0b"; ctx.setLineDash([5, 4]);
    ctx.beginPath(); ctx.moveTo(x, padT); ctx.lineTo(x, h - padB); ctx.stroke();
    ctx.fillStyle = "#fcd34d"; ctx.fillText(`Deteksi Dini (${earlyT}s)`, x + 6, padT + 14);
  }
  if (critT != null) {
    const x = xOf(critT); ctx.strokeStyle = "#ef4444"; ctx.setLineDash([5, 4]);
    ctx.beginPath(); ctx.moveTo(x, padT); ctx.lineTo(x, h - padB); ctx.stroke();
    ctx.fillStyle = "#fca5a5"; ctx.fillText(`Kritis (${critT}s)`, x + 6, padT + 30);
  }
  ctx.setLineDash([]);
  const drawSeries = (getter, col, lw) => {
    ctx.strokeStyle = col; ctx.lineWidth = lw; ctx.beginPath();
    timeline.forEach((pt, i) => { const x = xOf(pt.t_sec), y = yOf(getter(pt)); if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y); });
    ctx.stroke();
  };
  drawSeries((pt) => pt.p_lancar, "rgba(16,185,129,0.75)", 2);
  drawSeries((pt) => pt.p_sebagian, "rgba(245,158,11,0.85)", 2);
  drawSeries((pt) => pt.p_berat, "rgba(239,68,68,0.85)", 2);
  drawSeries((pt) => pt.risk_score / 100, "#38bdf8", 3.2);
  ctx.fillStyle = "#94a3b8";
  for (let i = 0; i <= 6; i++) { const t = (maxT * i) / 6; ctx.fillText(`${t.toFixed(1)}s`, xOf(t) - 12, h - 10); }
}

$("btn-batch-upload").addEventListener("click", () => runBatch(false));
$("btn-batch-demo").addEventListener("click", () => runBatch(true));

/* ---------------- Auto-Bootstrap Ready-to-Use AI on Page Load ---------------- */
window.addEventListener("DOMContentLoaded", () => {
  setTimeout(() => {
    generateDemoDataset(6, 3.6, true);
    const rep = runTraining("all", 1.5, false);
    showToast(`🌊 AcoustiDrain AI siap! 4-Model Ensemble aktif (${(rep.ensemble_metrics.accuracy * 100).toFixed(1)}% CV dalam ${rep.train_duration_sec} dtk).`, 4200);
  }, 60);
});
