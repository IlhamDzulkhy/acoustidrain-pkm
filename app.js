/* ============================================================================
 * AcoustiDrain — Standalone Web Controller (100% Client-Side)
 * Light Editorial UI + Web Audio API Mic + In-Browser ML + Scientific Charts
 * ============================================================================ */

const E = window.AcoustiDrainEngine;

const ICON_MIC = '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M12 2a3 3 0 0 0-3 3v7a3 3 0 0 0 6 0V5a3 3 0 0 0-3-3Z"/><path d="M19 10v2a7 7 0 0 1-14 0v-2"/><line x1="12" y1="19" x2="12" y2="22"/></svg>';
const ICON_STOP = '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><rect x="6" y="6" width="12" height="12" rx="2"/></svg>';
const ICON_PLAY = '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><polygon points="6 3 20 12 6 21 6 3"/></svg>';

const APP = {
  recordings: [],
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
  recActive: false,
  recChunks: [],
  recSampleRate: 16000,
  recStartTime: 0,
  recTimerId: null,
  recAudioCtx: null,
  recStream: null,
  recNode: null,
  progRunning: false,
  progTimer: null,
  progAudio: null,
  progWavUrl: null,
};

const CLASS_INK = {
  lancar: "#15803d",
  tersumbat_sebagian: "#b45309",
  tersumbat_berat: "#b91c1c",
  hening: "#475569",
};

const CLASS_STROKE = {
  lancar: "#16a34a",
  tersumbat_sebagian: "#d97706",
  tersumbat_berat: "#dc2626",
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
      addRecordingToStore(samples, cls, "synthetic", `Contoh simulasi pipa PVC #${i + 1} (${E.CLASS_META[cls].label})`);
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
    pmt.textContent = `Sistem Siap · ${(APP.model.report.ensemble_metrics.accuracy * 100).toFixed(1)}%`;
  } else {
    pm.className = "pill warn";
    pmt.textContent = "Menyiapkan sistem...";
  }
  const pn = $("pill-noise");
  const pnt = $("pill-noise-text");
  if (APP.noiseProfile && APP.noiseProfile.active) {
    pn.className = "pill active-cyan";
    pnt.textContent = `Filter Bising: Aktif (${APP.noiseProfile.rms_dbfs} dBFS)`;
    $("noise-status-box").textContent = `Aktif — ${APP.noiseProfile.name} (${APP.noiseProfile.rms_dbfs} dBFS)`;
  } else {
    pn.className = "pill";
    pnt.textContent = "Filter Bising: Mati";
    $("noise-status-box").textContent = "Filter bising belum diaktifkan";
  }
}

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

  const badgeMap = {
    lancar: ["sev-normal", "AMAN"],
    tersumbat_sebagian: ["sev-warning", "WASPADA"],
    tersumbat_berat: ["sev-critical", "BAHAYA"],
    hening: ["", "HENING"],
  };
  const [sevCls, shortCode] = badgeMap[sm.state] || ["", "SIAP"];
  if (sevCls) card.classList.add(sevCls);

  const inkColor = CLASS_INK[sm.state] || "#0f172a";
  const strokeColor = CLASS_STROKE[sm.state] || "#0f4c81";

  $("live-beacon").textContent = shortCode;
  $("live-status-label").textContent = sm.label;
  $("live-status-label").style.color = inkColor;
  $("live-latency").textContent = `${data.inference_ms ?? 0} ms`;
  $("live-confidence").textContent = `Keyakinan: ${(data.confidence * 100).toFixed(1)}%`;
  $("live-consensus").textContent = data.consensus_pct != null ? `Kesepakatan 4 Model: ${data.consensus_pct}%` : "Kesepakatan: —";

  const anom = data.anomaly || { is_anomaly: false };
  $("live-anomaly").textContent = anom.is_anomaly ? "Sinyal: Gangguan Luar" : "Sinyal: Aliran Valid";
  $("live-anomaly").style.color = anom.is_anomaly ? "#b45309" : "#15803d";
  $("live-action-banner").textContent = sm.action || data.action || "";

  if (sm.state === "tersumbat_berat") triggerAlertTone(true);
  else if (sm.state === "tersumbat_sebagian") triggerAlertTone(false);

  const risk = Number(sm.risk_score || 0);
  const circ = 301.59;
  const ring = $("risk-ring");
  ring.style.strokeDashoffset = (circ * (1 - Math.max(0, Math.min(100, risk)) / 100)).toFixed(1);
  ring.style.stroke = risk >= 70 ? "#dc2626" : risk >= 35 ? "#d97706" : "#16a34a";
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

    drawWaveform(tel.waveform || [], strokeColor);
    pushSpectrogram(tel.mel_column || []);
    drawSubbands(tel.subbands || []);
  }

  $("live-xai-list").innerHTML = (data.xai_reasons || []).map((r) => `<li>${escapeHtml(r)}</li>`).join("");
  $("live-vote-chips").innerHTML = Object.entries(data.model_votes || {})
    .map(([name, v]) => {
      const col = CLASS_INK[v.predicted_class] || "#475569";
      const brd = CLASS_STROKE[v.predicted_class] || "#cbd5e1";
      return `<span class="vote-chip" style="border-color:${brd}66;color:${col};">${escapeHtml(name)}: ${escapeHtml(v.predicted_label)} (${Math.round(v.confidence * 100)}%)</span>`;
    })
    .join("");

  if (APP.model && APP.model.report.pca_points) {
    drawPcaMap("canvas-pca-live", APP.model.report.pca_points, data.pca_point);
  }
  if (data.status !== "silent") {
    APP.riskHistory.push({ t: data.timestamp || "", risk, color: strokeColor });
    if (APP.riskHistory.length > 70) APP.riskHistory.shift();
    drawRiskHistory();
  }
  if (data.recent_alerts && data.recent_alerts.length) {
    $("live-alert-feed").innerHTML = data.recent_alerts
      .map((a) => `<div class="alert-item ${a.level}"><strong>[${a.time}] ${escapeHtml(a.title)}</strong><div class="alert-detail">${escapeHtml(a.detail)}</div></div>`)
      .join("");
  }
}

function drawWaveform(samples, strokeColor) {
  const cv = $("canvas-waveform");
  if (!cv) return;
  const ctx = cv.getContext("2d"), w = cv.width, h = cv.height;
  ctx.fillStyle = "#fafbfd";
  ctx.fillRect(0, 0, w, h);

  ctx.strokeStyle = "#e2e8f0";
  ctx.lineWidth = 1;
  ctx.beginPath();
  ctx.moveTo(0, h * 0.25); ctx.lineTo(w, h * 0.25);
  ctx.moveTo(0, h * 0.75); ctx.lineTo(w, h * 0.75);
  ctx.stroke();

  ctx.strokeStyle = "#cbd5e1";
  ctx.beginPath();
  ctx.moveTo(0, h / 2); ctx.lineTo(w, h / 2);
  ctx.stroke();

  if (!samples.length) return;
  ctx.strokeStyle = strokeColor || "#0f4c81";
  ctx.lineWidth = 1.9;
  ctx.beginPath();
  for (let i = 0; i < samples.length; i++) {
    const x = (i / (samples.length - 1)) * w;
    const y = h / 2 - samples[i] * (h * 0.43);
    if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
  }
  ctx.stroke();
}

function heatColor(v) {
  const x = Math.max(0, Math.min(1, v));
  let r, g, b;
  if (x < 0.35) {
    const k = x / 0.35;
    r = Math.round(241 - k * 105);
    g = Math.round(245 - k * 55);
    b = Math.round(249 - k * 4);
  } else if (x < 0.72) {
    const k = (x - 0.35) / 0.37;
    r = Math.round(136 - k * 116);
    g = Math.round(190 - k * 112);
    b = Math.round(245 - k * 60);
  } else {
    const k = (x - 0.72) / 0.28;
    r = Math.round(20 + k * 175);
    g = Math.round(78 - k * 40);
    b = Math.round(185 - k * 150);
  }
  return `rgb(${r},${g},${b})`;
}

function pushSpectrogram(melCol) {
  if (!melCol.length) return;
  APP.specBuffer.push(melCol);
  if (APP.specBuffer.length > 60) APP.specBuffer.shift();
  const cv = $("canvas-spectrogram");
  if (!cv) return;
  const ctx = cv.getContext("2d"), w = cv.width, h = cv.height;
  ctx.fillStyle = "#fafbfd";
  ctx.fillRect(0, 0, w, h);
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
  const cv = $("canvas-subbands");
  if (!cv) return;
  const ctx = cv.getContext("2d"), w = cv.width, h = cv.height;
  ctx.fillStyle = "#fafbfd";
  ctx.fillRect(0, 0, w, h);
  if (!subbands.length) return;

  const padL = 12, padB = 26, padT = 14, plotH = h - padB - padT;
  ctx.strokeStyle = "#e2e8f0";
  ctx.lineWidth = 1;
  [0.25, 0.5, 0.75, 1].forEach((f) => {
    const gy = h - padB - f * plotH;
    ctx.beginPath(); ctx.moveTo(padL, gy); ctx.lineTo(w - padL, gy); ctx.stroke();
  });

  const barSlot = (w - padL * 2) / subbands.length, barW = barSlot * 0.62;
  const maxE = Math.max(0.35, ...subbands.map((s) => s.energy));
  const bandColors = ["#dc2626", "#ea580c", "#d97706", "#ca8a04", "#0284c7", "#2563eb", "#1d4ed8", "#4338ca"];
  subbands.forEach((sb, i) => {
    const x = padL + i * barSlot + (barSlot - barW) / 2;
    const bh = Math.max(3, (sb.energy / maxE) * plotH);
    ctx.fillStyle = bandColors[i % bandColors.length];
    ctx.fillRect(x, h - padB - bh, barW, bh);
    ctx.fillStyle = "#475569";
    ctx.font = "10px -apple-system, Segoe UI, sans-serif";
    ctx.textAlign = "center";
    ctx.fillText(sb.range.split("-")[0], x + barW / 2, h - 9);
  });
}

function drawRiskHistory() {
  const cv = $("canvas-risk-history");
  if (!cv) return;
  const ctx = cv.getContext("2d"), w = cv.width, h = cv.height;
  ctx.fillStyle = "#fafbfd";
  ctx.fillRect(0, 0, w, h);

  const padL = 34, padR = 10, padT = 10, padB = 10;
  const plotW = w - padL - padR, plotH = h - padT - padB;
  const yOf = (pct) => padT + (1 - pct / 100) * plotH;

  ctx.fillStyle = "rgba(220, 38, 38, 0.06)";
  ctx.fillRect(padL, yOf(100), plotW, yOf(75) - yOf(100));
  ctx.fillStyle = "rgba(217, 119, 6, 0.06)";
  ctx.fillRect(padL, yOf(75), plotW, yOf(40) - yOf(75));
  ctx.fillStyle = "rgba(22, 163, 74, 0.05)";
  ctx.fillRect(padL, yOf(40), plotW, yOf(0) - yOf(40));

  ctx.setLineDash([4, 4]);
  ctx.strokeStyle = "rgba(180, 83, 9, 0.45)";
  ctx.beginPath(); ctx.moveTo(padL, yOf(40)); ctx.lineTo(w - padR, yOf(40)); ctx.stroke();
  ctx.strokeStyle = "rgba(185, 28, 28, 0.45)";
  ctx.beginPath(); ctx.moveTo(padL, yOf(75)); ctx.lineTo(w - padR, yOf(75)); ctx.stroke();
  ctx.setLineDash([]);

  ctx.fillStyle = "#64748b";
  ctx.font = "10px -apple-system, Segoe UI, sans-serif";
  ctx.textAlign = "right";
  ctx.fillText("100%", padL - 4, yOf(100) + 4);
  ctx.fillText("75%", padL - 4, yOf(75) + 3);
  ctx.fillText("40%", padL - 4, yOf(40) + 3);
  ctx.fillText("0%", padL - 4, yOf(0));

  ctx.textAlign = "left";
  ctx.fillStyle = "#b45309"; ctx.fillText("Waspada", padL + 6, yOf(40) - 4);
  ctx.fillStyle = "#b91c1c"; ctx.fillText("Bahaya", padL + 6, yOf(75) - 4);

  const pts = APP.riskHistory;
  if (pts.length < 2) return;
  ctx.strokeStyle = "#0f4c81";
  ctx.lineWidth = 2.2;
  ctx.beginPath();
  pts.forEach((pt, idx) => {
    const x = padL + (idx / Math.max(1, pts.length - 1)) * plotW;
    const y = yOf(pt.risk);
    if (idx === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
  });
  ctx.stroke();

  const last = pts[pts.length - 1];
  const lx = padL + plotW, ly = yOf(last.risk);
  ctx.fillStyle = "#ffffff";
  ctx.beginPath(); ctx.arc(lx, ly, 6, 0, Math.PI * 2); ctx.fill();
  ctx.fillStyle = last.color || "#0f4c81";
  ctx.beginPath(); ctx.arc(lx, ly, 4.2, 0, Math.PI * 2); ctx.fill();
}

function drawPcaMap(canvasId, points, livePoint = null) {
  const cv = $(canvasId);
  if (!cv) return;
  const ctx = cv.getContext("2d"), w = cv.width, h = cv.height;
  ctx.fillStyle = "#fafbfd";
  ctx.fillRect(0, 0, w, h);
  if (!points || !points.length) return;

  let minX = Infinity, maxX = -Infinity, minY = Infinity, maxY = -Infinity;
  points.forEach((p) => { minX = Math.min(minX, p.x); maxX = Math.max(maxX, p.x); minY = Math.min(minY, p.y); maxY = Math.max(maxY, p.y); });
  if (livePoint) { minX = Math.min(minX, livePoint.x); maxX = Math.max(maxX, livePoint.x); minY = Math.min(minY, livePoint.y); maxY = Math.max(maxY, livePoint.y); }

  const padT = 28, pad = 22;
  const sx = (x) => pad + ((x - minX) / Math.max(maxX - minX, 1e-4)) * (w - pad * 2);
  const sy = (y) => h - pad - ((y - minY) / Math.max(maxY - minY, 1e-4)) * (h - pad - padT);

  ctx.strokeStyle = "#e2e8f0";
  ctx.lineWidth = 1;
  ctx.beginPath();
  ctx.moveTo(w / 2, padT); ctx.lineTo(w / 2, h - pad);
  ctx.moveTo(pad, (h + padT - pad) / 2); ctx.lineTo(w - pad, (h + padT - pad) / 2);
  ctx.stroke();

  points.forEach((p) => {
    ctx.fillStyle = (CLASS_STROKE[p.class] || "#64748b") + "bb";
    ctx.beginPath();
    ctx.arc(sx(p.x), sy(p.y), canvasId === "canvas-pca-eval" ? 4.3 : 3.4, 0, Math.PI * 2);
    ctx.fill();
  });

  if (livePoint) {
    const lx = sx(livePoint.x), ly = sy(livePoint.y);
    ctx.fillStyle = "#ffffff";
    ctx.beginPath(); ctx.arc(lx, ly, 8.5, 0, Math.PI * 2); ctx.fill();
    ctx.strokeStyle = "#0f172a"; ctx.lineWidth = 2.2;
    ctx.beginPath(); ctx.arc(lx, ly, 8.5, 0, Math.PI * 2); ctx.stroke();
    ctx.fillStyle = "#0f4c81";
    ctx.beginPath(); ctx.arc(lx, ly, 4.2, 0, Math.PI * 2); ctx.fill();
  }

  ctx.font = "600 11px -apple-system, Segoe UI, sans-serif";
  ctx.textAlign = "left";
  [["Lancar", "#16a34a"], ["Sebagian", "#d97706"], ["Berat", "#dc2626"]].forEach(([txt, col], idx) => {
    const lx = 14 + idx * 82;
    ctx.fillStyle = col;
    ctx.beginPath(); ctx.arc(lx, 14, 4, 0, Math.PI * 2); ctx.fill();
    ctx.fillStyle = "#334155";
    ctx.fillText(txt, lx + 8, 18);
  });
}

async function toggleLiveMic() {
  if (APP.liveMicActive) { stopLiveMic(); return; }
  stopLiveProgressiveDemo();
  if (!APP.model) { showToast("Sistem sedang disiapkan, mohon tunggu sebentar."); return; }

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
    $("btn-mic-toggle").innerHTML = `${ICON_STOP} Hentikan Mikrofon`;
    $("btn-mic-toggle").classList.remove("btn-primary");
    $("btn-mic-toggle").classList.add("btn-recording");
    showToast("Mikrofon aktif. Sistem sedang memantau suara aliran air.");
  } catch (err) {
    showToast(`Tidak dapat mengakses mikrofon: ${err.message}`);
  }
}

function stopLiveMic() {
  clearInterval(APP.streamTimer);
  if (APP.scriptNode) { try { APP.scriptNode.disconnect(); } catch (_) {} APP.scriptNode = null; }
  if (APP.mediaStream) { APP.mediaStream.getTracks().forEach((t) => t.stop()); APP.mediaStream = null; }
  if (APP.audioCtx) { try { APP.audioCtx.close(); } catch (_) {} APP.audioCtx = null; }
  APP.liveMicActive = false;
  $("btn-mic-toggle").innerHTML = `${ICON_MIC} Aktifkan Mikrofon`;
  $("btn-mic-toggle").classList.remove("btn-recording");
  $("btn-mic-toggle").classList.add("btn-primary");
}

function runLiveSim(condition) {
  if (!APP.model) { showToast("Sistem belum siap."); return; }
  const samples = E.synthesizeFlow(condition, 1.5, null);
  const pred = APP.model.predictAudio(samples, APP.noiseProfile);
  updateLiveUI(APP.tracker.update(pred));
}

function runLiveProgressiveDemo() {
  if (APP.progRunning) { stopLiveProgressiveDemo(); return; }
  if (!APP.model) { showToast("Sistem belum siap."); return; }
  stopLiveMic();
  APP.tracker.reset();
  APP.riskHistory = []; APP.specBuffer = [];

  APP.progRunning = true;
  $("btn-live-prog").innerHTML = `${ICON_STOP} Hentikan Simulasi`;
  $("btn-live-prog").classList.add("btn-recording");
  showToast("Memutar simulasi bertahap: Lancar -> Tersumbat Sebagian -> Tersumbat Berat.");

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
  $("btn-live-prog").innerHTML = `${ICON_PLAY} Putar Simulasi Bertahap`;
  $("btn-live-prog").classList.remove("btn-recording");
}

$("btn-mic-toggle").addEventListener("click", toggleLiveMic);
$("btn-alarm-toggle").addEventListener("click", () => {
  APP.alarmEnabled = !APP.alarmEnabled;
  $("btn-alarm-toggle").textContent = APP.alarmEnabled ? "Alarm Suara: Aktif" : "Alarm Suara: Mati";
  $("btn-alarm-toggle").classList.toggle("btn-amber", APP.alarmEnabled);
});
$("btn-reset-tracker").addEventListener("click", () => {
  APP.tracker.reset();
  APP.riskHistory = []; APP.specBuffer = [];
  drawRiskHistory();
  drawWaveform([], "#0f4c81");
  $("live-alert-feed").innerHTML = '<div class="alert-item">Riwayat sesi telah dikosongkan.</div>';
  showToast("Grafik dan riwayat peringatan direset.");
});
$("btn-export-csv").addEventListener("click", () => {
  downloadTextFile("acoustidrain_log_pemantauan.csv", APP.tracker.exportCSV(), "text/csv");
  showToast("File log CSV berhasil diunduh.");
});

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
  if (raw.length < APP.recSampleRate * 0.5) { showToast("Rekaman terlalu singkat (minimal 0,5 detik)."); return; }
  const samples16k = E.resampleLinear(raw, APP.recSampleRate, E.SAMPLE_RATE);
  const label = $("rec-label").value;
  const notes = $("rec-notes").value || "Rekaman langsung pipa PVC";
  const rec = addRecordingToStore(samples16k, label, "real", notes);
  $("rec-timer").textContent = "Tersimpan";
  renderDatasetUI();
  showToast(`Rekaman '${rec.label_display}' (${rec.duration_sec} detik) berhasil disimpan.`);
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
    $("btn-cal-noise").textContent = "Merekam suara ruangan (3 dtk)...";

    setTimeout(() => {
      proc.disconnect(); stream.getTracks().forEach((t) => t.stop());
      const sr = ctx.sampleRate; ctx.close();
      const s16 = E.resampleLinear(concatFloat32(chunks), sr, E.SAMPLE_RATE);
      APP.noiseProfile = E.estimateNoiseProfile(s16, "Kalibrasi Pipa Kering");
      $("btn-cal-noise").disabled = false;
      $("btn-cal-noise").textContent = "Rekam Suara Ruangan (3 dtk)";
      updateHeaderPills();
      showToast(`Kalibrasi selesai (${APP.noiseProfile.rms_dbfs} dBFS). Filter kebisingan aktif.`);
    }, 3000);
  } catch (err) {
    showToast(`Tidak dapat mengakses mikrofon: ${err.message}`);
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
      const stroke = CLASS_STROKE[cls] || "#0f4c81";
      const ink = CLASS_INK[cls] || "#0f172a";
      return `
        <div class="card" style="border-top:3px solid ${stroke};">
          <div class="card-header" style="margin-bottom:6px;">
            <span class="card-title">${escapeHtml(meta.label)}</span>
            <span class="badge badge-${cls}">${items.length} rekaman</span>
          </div>
          <div class="kpi-val" style="color:${ink};font-size:1.45rem;">${dur} dtk</div>
          <div class="kpi-label">Asli PVC: <strong>${realC}</strong> · Simulasi: <strong>${synC}</strong> · Potongan uji: <strong>${wins}</strong></div>
        </div>`;
    }).join("");
  }

  const tbody = $("dataset-tbody");
  if (!tbody) return;
  const rows = APP.recordings.filter((r) => filterSrc === "all" || r.source === filterSrc);
  if (!rows.length) {
    tbody.innerHTML = '<tr><td colspan="7" style="text-align:center;color:#64748b;padding:24px;">Belum ada rekaman pada pilihan filter ini.</td></tr>';
    return;
  }
  tbody.innerHTML = rows
    .map((r) => `
      <tr>
        <td><span class="badge badge-${r.label}">${escapeHtml(r.label_display)}</span></td>
        <td><span class="badge badge-${r.source}">${r.source === "real" ? "Asli PVC" : "Simulasi"}</span></td>
        <td><code>${r.duration_sec}s</code> · ${r.n_windows} potong</td>
        <td>${escapeHtml(r.signal_quality?.quality_grade || "—")} <small style="color:#64748b;">(SNR ${r.signal_quality?.snr_db ?? 0} dB)</small></td>
        <td style="max-width:220px;color:#334155;">${escapeHtml(r.notes || "—")}</td>
        <td><audio controls preload="none" src="${r.url}" style="height:28px;width:180px;"></audio></td>
        <td><button class="btn btn-sm btn-danger" onclick="deleteClip('${r.id}')">Hapus</button></td>
      </tr>`)
    .join("");
}

$("btn-start-record").addEventListener("click", startStudioRecording);
$("btn-stop-record").addEventListener("click", stopAndSaveRecording);
$("btn-cal-noise").addEventListener("click", calibrateAmbientNoise);
$("btn-clear-noise").addEventListener("click", () => {
  APP.noiseProfile = null; updateHeaderPills(); showToast("Filter kebisingan dimatikan.");
});
$("btn-upload-wav").addEventListener("click", async () => {
  const f = $("upload-wav-input").files[0];
  if (!f) { showToast("Pilih file .wav terlebih dahulu."); return; }
  try {
    const samples = E.decodeWavArrayBuffer(await f.arrayBuffer());
    addRecordingToStore(samples, $("rec-label").value, "real", $("rec-notes").value || `Unggahan: ${f.name}`);
    $("upload-wav-input").value = "";
    renderDatasetUI();
    showToast(`File '${f.name}' berhasil ditambahkan.`);
  } catch (err) {
    showToast(`Gagal membaca file WAV: ${err.message}`);
  }
});
$("btn-gen-demo").addEventListener("click", () => {
  generateDemoDataset(8, 4.5, true);
  showToast("24 contoh simulasi pipa PVC berhasil dibuat.");
});
$("btn-clear-sim").addEventListener("click", () => {
  const n = clearRecordings("synthetic");
  showToast(`${n} contoh simulasi dihapus.`);
});
$("dataset-filter-source").addEventListener("change", renderDatasetUI);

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
        <td>${escapeHtml(row.model)}${row.is_ensemble ? ' <span class="badge badge-real" style="margin-left:6px;">Utama</span>' : ""}</td>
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
  let html = `<div></div>` + labels.map((l) => `<div class="cm-head">Tebak: ${l}</div>`).join("");
  cm.forEach((row, rIdx) => {
    html += `<div class="cm-head" style="text-align:right;padding-right:6px;">Asli: ${labels[rIdx]}</div>`;
    row.forEach((val, cIdx) => {
      const inten = val / maxVal;
      let bg = "#f8fafc", color = "#94a3b8";
      if (rIdx === cIdx && val > 0) {
        bg = `rgba(22, 163, 74, ${0.12 + inten * 0.30})`;
        color = "#14532d";
      } else if (val > 0) {
        bg = `rgba(220, 38, 38, ${0.12 + inten * 0.32})`;
        color = "#7f1d1d";
      }
      html += `<div class="cm-cell" style="background:${bg};color:${color};">${val}</div>`;
    });
  });
  $("cm-container").innerHTML = html;

  const fis = r.feature_importances.slice(0, 12);
  const maxImp = Math.max(0.001, ...fis.map((f) => f.importance));
  $("fi-container").innerHTML = fis
    .map((f) => `
      <div class="fi-row">
        <div class="fi-head">
          <span><strong>${escapeHtml(f.label_id)}</strong> <small style="color:#64748b;">(${escapeHtml(f.group)})</small></span>
          <code>${(f.importance * 100).toFixed(2)}%</code>
        </div>
        <div class="bar-track"><div class="bar-fill" style="width:${Math.round((f.importance / maxImp) * 100)}%;background:#0f4c81;"></div></div>
        <div class="fi-desc">${escapeHtml(f.physics)}</div>
      </div>`)
    .join("");

  $("pca-var-tag").textContent = `PC1 (${(r.pca_variance_explained[0] * 100).toFixed(1)}%) + PC2 (${(r.pca_variance_explained[1] * 100).toFixed(1)}%)`;
  drawPcaMap("canvas-pca-eval", r.pca_points);
  drawPcaMap("canvas-pca-live", r.pca_points);
}

$("btn-train-model").addEventListener("click", () => {
  const btn = $("btn-train-model");
  btn.disabled = true; btn.textContent = "Sedang melatih...";
  $("train-status-msg").textContent = "Memproses 74 ciri suara aliran air dan menjalankan uji silang 4 model...";
  setTimeout(() => {
    try {
      const rep = runTraining($("train-source").value, parseFloat($("train-window").value), $("train-aug").value === "true");
      $("train-status-msg").textContent = `Pelatihan selesai dalam ${rep.train_duration_sec} detik. Akurasi gabungan: ${(rep.ensemble_metrics.accuracy * 100).toFixed(2)}% (${rep.cv_strategy}).`;
      showToast("Model baru berhasil dilatih dan langsung aktif.");
    } catch (err) {
      $("train-status-msg").textContent = `Gagal: ${err.message}`;
      showToast(err.message, 4500);
    } finally {
      btn.disabled = false; btn.textContent = "Latih Ulang Sistem";
    }
  }, 50);
});

$("btn-download-tinyml").addEventListener("click", () => {
  if (!APP.model) { showToast("Latih sistem terlebih dahulu."); return; }
  downloadTextFile("acoustidrain_tinyml.h", APP.model.exportTinyMLHeader(), "text/plain");
  showToast("File kode ESP32 (acoustidrain_tinyml.h) berhasil diunduh.");
});

async function runBatch(demoMode) {
  if (!APP.model) { showToast("Sistem belum siap."); return; }
  let samples, name;
  if (demoMode) {
    samples = E.synthesizeProgressiveScenario(6.0, 2026);
    name = "Simulasi Bertahap (Lancar -> Sebagian -> Berat)";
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
  $("batch-chart-title").textContent = `Hasil Uji: ${name} (${res.duration_sec} dtk)`;
  $("b-early-t").textContent = res.first_early_warning_sec != null ? `${res.first_early_warning_sec} dtk` : "Tidak ada";
  $("b-crit-t").textContent = res.first_critical_blockage_sec != null ? `${res.first_critical_blockage_sec} dtk` : "Tidak ada";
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
  showToast("Analisis rekaman selesai.");
}

function drawBatchTimeline(timeline, earlyT, critT) {
  const cv = $("canvas-batch-timeline");
  if (!cv) return;
  const ctx = cv.getContext("2d"), w = cv.width, h = cv.height;
  ctx.fillStyle = "#fafbfd";
  ctx.fillRect(0, 0, w, h);
  if (timeline.length < 2) return;

  const padL = 46, padR = 20, padT = 26, padB = 30, plotW = w - padL - padR, plotH = h - padT - padB;
  const maxT = timeline[timeline.length - 1].t_sec || 1;
  const xOf = (t) => padL + (t / maxT) * plotW;
  const yOf = (v) => padT + (1 - v) * plotH;

  ctx.strokeStyle = "#e2e8f0";
  ctx.lineWidth = 1;
  ctx.fillStyle = "#475569";
  ctx.font = "11px -apple-system, Segoe UI, sans-serif";
  ctx.textAlign = "right";
  [0, 0.25, 0.5, 0.75, 1].forEach((v) => {
    const y = yOf(v);
    ctx.beginPath(); ctx.moveTo(padL, y); ctx.lineTo(w - padR, y); ctx.stroke();
    ctx.fillText(`${Math.round(v * 100)}%`, padL - 6, y + 4);
  });

  const drawMarker = (tVal, color, bg, label, yOffset) => {
    const x = xOf(tVal);
    ctx.strokeStyle = color;
    ctx.lineWidth = 1.6;
    ctx.setLineDash([5, 4]);
    ctx.beginPath(); ctx.moveTo(x, padT); ctx.lineTo(x, h - padB); ctx.stroke();
    ctx.setLineDash([]);
    ctx.font = "600 11px -apple-system, Segoe UI, sans-serif";
    const tw = ctx.measureText(label).width + 12;
    const bx = Math.min(w - padR - tw, x + 5);
    ctx.fillStyle = bg;
    ctx.fillRect(bx, yOffset - 12, tw, 17);
    ctx.fillStyle = color;
    ctx.textAlign = "left";
    ctx.fillText(label, bx + 6, yOffset);
  };

  if (earlyT != null) drawMarker(earlyT, "#b45309", "#fffbeb", `Peringatan Dini (${earlyT}s)`, padT + 13);
  if (critT != null) drawMarker(critT, "#b91c1c", "#fef2f2", `Sumbatan Berat (${critT}s)`, padT + 34);

  const drawSeries = (getter, col, lw) => {
    ctx.strokeStyle = col; ctx.lineWidth = lw; ctx.beginPath();
    timeline.forEach((pt, i) => {
      const x = xOf(pt.t_sec), y = yOf(getter(pt));
      if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
    });
    ctx.stroke();
  };
  drawSeries((pt) => pt.p_lancar, "#16a34a", 1.8);
  drawSeries((pt) => pt.p_sebagian, "#d97706", 1.8);
  drawSeries((pt) => pt.p_berat, "#dc2626", 1.8);
  drawSeries((pt) => pt.risk_score / 100, "#0f4c81", 2.8);

  ctx.fillStyle = "#475569";
  ctx.textAlign = "center";
  ctx.font = "11px -apple-system, Segoe UI, sans-serif";
  for (let i = 0; i <= 6; i++) {
    const t = (maxT * i) / 6;
    ctx.fillText(`${t.toFixed(1)} dtk`, xOf(t), h - 10);
  }
}

$("btn-batch-upload").addEventListener("click", () => runBatch(false));
$("btn-batch-demo").addEventListener("click", () => runBatch(true));

window.addEventListener("DOMContentLoaded", () => {
  drawRiskHistory();
  drawWaveform([], "#0f4c81");
  setTimeout(() => {
    generateDemoDataset(6, 3.6, true);
    const rep = runTraining("all", 1.5, false);
    showToast(`Sistem siap digunakan (akurasi uji ${(rep.ensemble_metrics.accuracy * 100).toFixed(1)}% dalam ${rep.train_duration_sec} dtk).`, 3800);
  }, 60);
});
