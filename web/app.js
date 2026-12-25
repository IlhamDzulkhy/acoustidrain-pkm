/* ============================================================================
 * AcoustiDrain — Local Studio Controller (FastAPI + WebSocket)
 * Light Editorial UI + Web Audio API Mic + Scientific Charts
 * ============================================================================ */

const ICON_MIC = '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M12 2a3 3 0 0 0-3 3v7a3 3 0 0 0 6 0V5a3 3 0 0 0-3-3Z"/><path d="M19 10v2a7 7 0 0 1-14 0v-2"/><line x1="12" y1="19" x2="12" y2="22"/></svg>';
const ICON_STOP = '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><rect x="6" y="6" width="12" height="12" rx="2"/></svg>';
const ICON_PLAY = '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><polygon points="6 3 20 12 6 21 6 3"/></svg>';

const STATE = {
  report: null, liveMicActive: false, alarmEnabled: false, lastBeepTime: 0,
  ws: null, audioCtx: null, mediaStream: null, scriptNode: null,
  ringBuffer: null, ringWritePos: 0, ringFilled: 0, streamTimer: null,
  riskHistory: [], specBuffer: [],
  recActive: false, recChunks: [], recSampleRate: 16000, recStartTime: 0,
  recTimerId: null, recAudioCtx: null, recStream: null, recNode: null,
  progRunning: false, progTimer: null,
};

const CLASS_INK = { lancar: "#15803d", tersumbat_sebagian: "#b45309", tersumbat_berat: "#b91c1c", hening: "#475569" };
const CLASS_STROKE = { lancar: "#16a34a", tersumbat_sebagian: "#d97706", tersumbat_berat: "#dc2626", hening: "#64748b" };
const $ = (id) => document.getElementById(id);

function showToast(msg, durationMs = 3400) {
  const t = $("toast"); t.textContent = msg; t.classList.add("show");
  clearTimeout(t._timer); t._timer = setTimeout(() => t.classList.remove("show"), durationMs);
}

document.querySelectorAll(".nav-btn").forEach((btn) => {
  btn.addEventListener("click", () => {
    const target = btn.dataset.tab;
    document.querySelectorAll(".nav-btn").forEach((b) => b.classList.remove("active"));
    document.querySelectorAll(".tab-panel").forEach((p) => p.classList.remove("active"));
    btn.classList.add("active"); $(`tab-${target}`).classList.add("active");
    if (target === "dataset") refreshDataset();
    if (target === "train") refreshModelReport();
  });
});

function encodeWavBlob(floatSamples, sampleRate) {
  const numSamples = floatSamples.length, buffer = new ArrayBuffer(44 + numSamples * 2), view = new DataView(buffer);
  const writeStr = (o, s) => { for (let i = 0; i < s.length; i++) view.setUint8(o + i, s.charCodeAt(i)); };
  writeStr(0, "RIFF"); view.setUint32(4, 36 + numSamples * 2, true); writeStr(8, "WAVE");
  writeStr(12, "fmt "); view.setUint32(16, 16, true); view.setUint16(20, 1, true); view.setUint16(22, 1, true);
  view.setUint32(24, sampleRate, true); view.setUint32(28, sampleRate * 2, true);
  view.setUint16(32, 2, true); view.setUint16(34, 16, true);
  writeStr(36, "data"); view.setUint32(40, numSamples * 2, true);
  let offset = 44;
  for (let i = 0; i < numSamples; i++) {
    const s = Math.max(-1, Math.min(1, floatSamples[i]));
    view.setInt16(offset, s < 0 ? s * 0x8000 : s * 0x7fff, true);
    offset += 2;
  }
  return new Blob([buffer], { type: "audio/wav" });
}

function concatFloat32(chunks) {
  const total = chunks.reduce((acc, c) => acc + c.length, 0), out = new Float32Array(total);
  let pos = 0; for (const c of chunks) { out.set(c, pos); pos += c.length; }
  return out;
}

async function refreshStatus() {
  try {
    const res = await fetch("/api/status"), data = await res.json();
    const pm = $("pill-model"), pmt = $("pill-model-text");
    if (data.model_ready && data.model_summary) { pm.className = "pill ok"; pmt.textContent = `Sistem Siap · ${(data.model_summary.accuracy * 100).toFixed(1)}%`; }
    else { pm.className = "pill warn"; pmt.textContent = "Model belum dilatih"; }
    const pn = $("pill-noise"), pnt = $("pill-noise-text");
    if (data.noise_profile && data.noise_profile.active) {
      pn.className = "pill active-cyan"; pnt.textContent = `Filter Bising: Aktif (${data.noise_profile.rms_dbfs} dBFS)`;
      $("noise-status-box").textContent = `Aktif — ${data.noise_profile.name} (${data.noise_profile.rms_dbfs} dBFS)`;
    } else {
      pn.className = "pill"; pnt.textContent = "Filter Bising: Mati";
      $("noise-status-box").textContent = "Filter bising belum diaktifkan";
    }
    renderDatasetSummary(data.dataset); await refreshModelReport();
  } catch (err) { console.error("Status error:", err); }
}

function triggerAlertTone(isCritical) {
  if (!STATE.alarmEnabled) return;
  const now = Date.now(); if (now - STATE.lastBeepTime < (isCritical ? 1400 : 3200)) return;
  STATE.lastBeepTime = now;
  try {
    const ctx = new (window.AudioContext || window.webkitAudioContext)(), osc = ctx.createOscillator(), gain = ctx.createGain();
    osc.type = isCritical ? "sawtooth" : "triangle"; osc.frequency.value = isCritical ? 880 : 540;
    gain.gain.setValueAtTime(0.08, ctx.currentTime); gain.gain.exponentialRampToValueAtTime(0.001, ctx.currentTime + 0.25);
    osc.connect(gain); gain.connect(ctx.destination); osc.start(); osc.stop(ctx.currentTime + 0.26);
    setTimeout(() => ctx.close(), 350);
  } catch (_) {}
}

function updateLiveUI(data) {
  if (!data || data.error) { if (data && data.error) showToast(data.error); return; }
  const sm = data.smoothed || { state: data.predicted_class, label: data.predicted_label, severity: data.severity, color: data.color, risk_score: data.risk_score, probabilities: data.probabilities, trend: "Stabil", action: data.action };
  const card = $("live-status-card"); card.classList.remove("sev-normal", "sev-warning", "sev-critical");
  const badgeMap = { lancar: ["sev-normal", "AMAN"], tersumbat_sebagian: ["sev-warning", "WASPADA"], tersumbat_berat: ["sev-critical", "BAHAYA"], hening: ["", "HENING"] };
  const [sevCls, shortCode] = badgeMap[sm.state] || ["", "SIAP"];
  if (sevCls) card.classList.add(sevCls);

  const inkColor = CLASS_INK[sm.state] || "#0f172a", strokeColor = CLASS_STROKE[sm.state] || "#0f4c81";
  $("live-beacon").textContent = shortCode;
  $("live-status-label").textContent = sm.label; $("live-status-label").style.color = inkColor;
  $("live-latency").textContent = `${data.inference_ms ?? 0} ms`;
  $("live-confidence").textContent = `Keyakinan: ${(data.confidence * 100).toFixed(1)}%`;
  $("live-consensus").textContent = data.consensus_pct != null ? `Kesepakatan 5 Model: ${data.consensus_pct}%` : "Kesepakatan: —";

  const anom = data.anomaly || { is_anomaly: false };
  $("live-anomaly").textContent = anom.is_anomaly ? "Sinyal: Gangguan Luar" : "Sinyal: Aliran Valid";
  $("live-anomaly").style.color = anom.is_anomaly ? "#b45309" : "#15803d";
  $("live-action-banner").textContent = sm.action || data.action || "";

  if (sm.state === "tersumbat_berat") triggerAlertTone(true);
  else if (sm.state === "tersumbat_sebagian") triggerAlertTone(false);

  const risk = Number(sm.risk_score || 0), circ = 301.59, ring = $("risk-ring");
  ring.style.strokeDashoffset = (circ * (1 - Math.max(0, Math.min(100, risk)) / 100)).toFixed(1);
  ring.style.stroke = risk >= 70 ? "#dc2626" : risk >= 35 ? "#d97706" : "#16a34a";
  $("risk-text").textContent = `${Math.round(risk)}%`; $("live-trend").textContent = sm.trend || "Stabil";

  const p = sm.probabilities || {};
  const p0 = Math.round((p.lancar || 0) * 100), p1 = Math.round((p.tersumbat_sebagian || 0) * 100), p2 = Math.round((p.tersumbat_berat || 0) * 100);
  $("prob-lancar-txt").textContent = `${p0}%`; $("prob-lancar-bar").style.width = `${p0}%`;
  $("prob-sebagian-txt").textContent = `${p1}%`; $("prob-sebagian-bar").style.width = `${p1}%`;
  $("prob-berat-txt").textContent = `${p2}%`; $("prob-berat-bar").style.width = `${p2}%`;

  const tel = data.telemetry;
  if (tel) {
    const sq = tel.signal_quality, ph = tel.physics;
    $("live-rms-tag").textContent = `${sq.rms_dbfs} dBFS`; $("live-quality-grade").textContent = sq.quality_grade;
    $("m-centroid").textContent = `${ph.spectral_centroid_hz} Hz`;
    $("m-lfhf").textContent = `${ph.lf_hf_ratio_db >= 0 ? "+" : ""}${ph.lf_hf_ratio_db} dB`;
    $("m-gurgle").textContent = `${ph.gurgle_index_pct}%`; $("m-vortex").textContent = `${ph.vortex_index_pct}%`;
    $("m-rmscv").textContent = `${ph.rms_cv}`; $("m-snr").textContent = `${sq.snr_db} dB`;
    drawWaveform(tel.waveform || [], strokeColor); pushSpectrogram(tel.mel_column || []); drawSubbands(tel.subbands || []);
  }

  $("live-xai-list").innerHTML = (data.xai_reasons || []).map((r) => `<li>${escapeHtml(r)}</li>`).join("");
  $("live-vote-chips").innerHTML = Object.entries(data.model_votes || {}).map(([name, v]) => `<span class="vote-chip" style="border-color:${(CLASS_STROKE[v.predicted_class] || "#cbd5e1")}66;color:${CLASS_INK[v.predicted_class] || "#475569"};">${escapeHtml(name)}: ${escapeHtml(v.predicted_label)} (${Math.round(v.confidence * 100)}%)</span>`).join("");

  if (STATE.report && STATE.report.pca_points) drawPcaMap("canvas-pca-live", STATE.report.pca_points, data.pca_point);
  if (data.status !== "silent") {
    STATE.riskHistory.push({ t: data.timestamp || "", risk, color: strokeColor });
    if (STATE.riskHistory.length > 70) STATE.riskHistory.shift();
    drawRiskHistory();
  }
  if (data.recent_alerts && data.recent_alerts.length) {
    $("live-alert-feed").innerHTML = data.recent_alerts.map((a) => `<div class="alert-item ${a.level}"><strong>[${a.time}] ${escapeHtml(a.title)}</strong><div class="alert-detail">${escapeHtml(a.detail)}</div></div>`).join("");
  }
}

function drawWaveform(samples, strokeColor) {
  const cv = $("canvas-waveform"); if (!cv) return;
  const ctx = cv.getContext("2d"), w = cv.width, h = cv.height;
  ctx.fillStyle = "#fafbfd"; ctx.fillRect(0, 0, w, h);
  ctx.strokeStyle = "#e2e8f0"; ctx.lineWidth = 1;
  ctx.beginPath(); ctx.moveTo(0, h * 0.25); ctx.lineTo(w, h * 0.25); ctx.moveTo(0, h * 0.75); ctx.lineTo(w, h * 0.75); ctx.stroke();
  ctx.strokeStyle = "#cbd5e1"; ctx.beginPath(); ctx.moveTo(0, h / 2); ctx.lineTo(w, h / 2); ctx.stroke();
  if (!samples.length) return;
  ctx.strokeStyle = strokeColor || "#0f4c81"; ctx.lineWidth = 1.9; ctx.beginPath();
  for (let i = 0; i < samples.length; i++) { const x = (i / (samples.length - 1)) * w, y = h / 2 - samples[i] * (h * 0.43); if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y); }
  ctx.stroke();
}

function heatColor(v) {
  const x = Math.max(0, Math.min(1, v)); let r, g, b;
  if (x < 0.35) { const k = x / 0.35; r = Math.round(241 - k * 105); g = Math.round(245 - k * 55); b = Math.round(249 - k * 4); }
  else if (x < 0.72) { const k = (x - 0.35) / 0.37; r = Math.round(136 - k * 116); g = Math.round(190 - k * 112); b = Math.round(245 - k * 60); }
  else { const k = (x - 0.72) / 0.28; r = Math.round(20 + k * 175); g = Math.round(78 - k * 40); b = Math.round(185 - k * 150); }
  return `rgb(${r},${g},${b})`;
}

function pushSpectrogram(melCol) {
  if (!melCol.length) return;
  STATE.specBuffer.push(melCol); if (STATE.specBuffer.length > 60) STATE.specBuffer.shift();
  const cv = $("canvas-spectrogram"); if (!cv) return;
  const ctx = cv.getContext("2d"), w = cv.width, h = cv.height;
  ctx.fillStyle = "#fafbfd"; ctx.fillRect(0, 0, w, h);
  const cols = STATE.specBuffer.length, colW = w / 60, bins = melCol.length, binH = h / bins;
  for (let c = 0; c < cols; c++) {
    const arr = STATE.specBuffer[c], x = w - (cols - c) * colW;
    for (let b = 0; b < bins; b++) { ctx.fillStyle = heatColor(arr[b]); ctx.fillRect(x, h - (b + 1) * binH, colW + 0.8, binH + 0.8); }
  }
}

function drawSubbands(subbands) {
  const cv = $("canvas-subbands"); if (!cv) return;
  const ctx = cv.getContext("2d"), w = cv.width, h = cv.height;
  ctx.fillStyle = "#fafbfd"; ctx.fillRect(0, 0, w, h); if (!subbands.length) return;
  const padL = 12, padB = 26, padT = 14, plotH = h - padB - padT;
  ctx.strokeStyle = "#e2e8f0"; ctx.lineWidth = 1;
  [0.25, 0.5, 0.75, 1].forEach((f) => { const gy = h - padB - f * plotH; ctx.beginPath(); ctx.moveTo(padL, gy); ctx.lineTo(w - padL, gy); ctx.stroke(); });
  const barSlot = (w - padL * 2) / subbands.length, barW = barSlot * 0.62, maxE = Math.max(0.35, ...subbands.map((s) => s.energy));
  const bandColors = ["#dc2626", "#ea580c", "#d97706", "#ca8a04", "#0284c7", "#2563eb", "#1d4ed8", "#4338ca"];
  subbands.forEach((sb, i) => {
    const x = padL + i * barSlot + (barSlot - barW) / 2, bh = Math.max(3, (sb.energy / maxE) * plotH);
    ctx.fillStyle = bandColors[i % bandColors.length]; ctx.fillRect(x, h - padB - bh, barW, bh);
    ctx.fillStyle = "#475569"; ctx.font = "10px -apple-system, Segoe UI, sans-serif"; ctx.textAlign = "center";
    ctx.fillText(sb.range.split("-")[0].replace(" Hz", ""), x + barW / 2, h - 9);
  });
}

function drawRiskHistory() {
  const cv = $("canvas-risk-history"); if (!cv) return;
  const ctx = cv.getContext("2d"), w = cv.width, h = cv.height;
  ctx.fillStyle = "#fafbfd"; ctx.fillRect(0, 0, w, h);
  const padL = 34, padR = 10, padT = 10, padB = 10, plotW = w - padL - padR, plotH = h - padT - padB;
  const yOf = (pct) => padT + (1 - pct / 100) * plotH;
  ctx.fillStyle = "rgba(220, 38, 38, 0.06)"; ctx.fillRect(padL, yOf(100), plotW, yOf(75) - yOf(100));
  ctx.fillStyle = "rgba(217, 119, 6, 0.06)"; ctx.fillRect(padL, yOf(75), plotW, yOf(40) - yOf(75));
  ctx.fillStyle = "rgba(22, 163, 74, 0.05)"; ctx.fillRect(padL, yOf(40), plotW, yOf(0) - yOf(40));
  ctx.setLineDash([4, 4]);
  ctx.strokeStyle = "rgba(180, 83, 9, 0.45)"; ctx.beginPath(); ctx.moveTo(padL, yOf(40)); ctx.lineTo(w - padR, yOf(40)); ctx.stroke();
  ctx.strokeStyle = "rgba(185, 28, 28, 0.45)"; ctx.beginPath(); ctx.moveTo(padL, yOf(75)); ctx.lineTo(w - padR, yOf(75)); ctx.stroke();
  ctx.setLineDash([]);
  ctx.fillStyle = "#64748b"; ctx.font = "10px -apple-system, Segoe UI, sans-serif"; ctx.textAlign = "right";
  ctx.fillText("100%", padL - 4, yOf(100) + 4); ctx.fillText("75%", padL - 4, yOf(75) + 3);
  ctx.fillText("40%", padL - 4, yOf(40) + 3); ctx.fillText("0%", padL - 4, yOf(0));
  ctx.textAlign = "left";
  ctx.fillStyle = "#b45309"; ctx.fillText("Waspada", padL + 6, yOf(40) - 4);
  ctx.fillStyle = "#b91c1c"; ctx.fillText("Bahaya", padL + 6, yOf(75) - 4);
  const pts = STATE.riskHistory; if (pts.length < 2) return;
  ctx.strokeStyle = "#0f4c81"; ctx.lineWidth = 2.2; ctx.beginPath();
  pts.forEach((pt, idx) => { const x = padL + (idx / Math.max(1, pts.length - 1)) * plotW, y = yOf(pt.risk); if (idx === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y); });
  ctx.stroke();
  const last = pts[pts.length - 1], lx = padL + plotW, ly = yOf(last.risk);
  ctx.fillStyle = "#ffffff"; ctx.beginPath(); ctx.arc(lx, ly, 6, 0, Math.PI * 2); ctx.fill();
  ctx.fillStyle = last.color || "#0f4c81"; ctx.beginPath(); ctx.arc(lx, ly, 4.2, 0, Math.PI * 2); ctx.fill();
}

function drawPcaMap(canvasId, points, livePoint = null) {
  const cv = $(canvasId); if (!cv) return;
  const ctx = cv.getContext("2d"), w = cv.width, h = cv.height;
  ctx.fillStyle = "#fafbfd"; ctx.fillRect(0, 0, w, h); if (!points || !points.length) return;
  let minX = Infinity, maxX = -Infinity, minY = Infinity, maxY = -Infinity;
  points.forEach((p) => { minX = Math.min(minX, p.x); maxX = Math.max(maxX, p.x); minY = Math.min(minY, p.y); maxY = Math.max(maxY, p.y); });
  if (livePoint) { minX = Math.min(minX, livePoint.x); maxX = Math.max(maxX, livePoint.x); minY = Math.min(minY, livePoint.y); maxY = Math.max(maxY, livePoint.y); }
  const padT = 28, pad = 22;
  const sx = (x) => pad + ((x - minX) / Math.max(maxX - minX, 1e-4)) * (w - pad * 2);
  const sy = (y) => h - pad - ((y - minY) / Math.max(maxY - minY, 1e-4)) * (h - pad - padT);
  ctx.strokeStyle = "#e2e8f0"; ctx.lineWidth = 1;
  ctx.beginPath(); ctx.moveTo(w / 2, padT); ctx.lineTo(w / 2, h - pad); ctx.moveTo(pad, (h + padT - pad) / 2); ctx.lineTo(w - pad, (h + padT - pad) / 2); ctx.stroke();
  points.forEach((p) => { ctx.fillStyle = (CLASS_STROKE[p.class] || "#64748b") + "bb"; ctx.beginPath(); ctx.arc(sx(p.x), sy(p.y), canvasId === "canvas-pca-eval" ? 4.3 : 3.4, 0, Math.PI * 2); ctx.fill(); });
  if (livePoint) {
    const lx = sx(livePoint.x), ly = sy(livePoint.y);
    ctx.fillStyle = "#ffffff"; ctx.beginPath(); ctx.arc(lx, ly, 8.5, 0, Math.PI * 2); ctx.fill();
    ctx.strokeStyle = "#0f172a"; ctx.lineWidth = 2.2; ctx.beginPath(); ctx.arc(lx, ly, 8.5, 0, Math.PI * 2); ctx.stroke();
    ctx.fillStyle = "#0f4c81"; ctx.beginPath(); ctx.arc(lx, ly, 4.2, 0, Math.PI * 2); ctx.fill();
  }
  ctx.font = "600 11px -apple-system, Segoe UI, sans-serif"; ctx.textAlign = "left";
  [["Lancar", "#16a34a"], ["Sebagian", "#d97706"], ["Berat", "#dc2626"]].forEach(([txt, col], idx) => {
    const lx = 14 + idx * 82;
    ctx.fillStyle = col; ctx.beginPath(); ctx.arc(lx, 14, 4, 0, Math.PI * 2); ctx.fill();
    ctx.fillStyle = "#334155"; ctx.fillText(txt, lx + 8, 18);
  });
}

async function toggleLiveMic() {
  if (STATE.liveMicActive) { stopLiveMic(); return; }
  stopLiveProgressiveDemo();
  try {
    const stream = await navigator.mediaDevices.getUserMedia({ audio: { echoCancellation: false, noiseSuppression: false, autoGainControl: false } });
    const audioCtx = new (window.AudioContext || window.webkitAudioContext)(), sr = audioCtx.sampleRate, winSamples = Math.round(sr * 1.5);
    STATE.ringBuffer = new Float32Array(winSamples); STATE.ringWritePos = 0; STATE.ringFilled = 0; STATE.audioCtx = audioCtx; STATE.mediaStream = stream;
    const source = audioCtx.createMediaStreamSource(stream), processor = audioCtx.createScriptProcessor(4096, 1, 1);
    processor.onaudioprocess = (ev) => {
      const inp = ev.inputBuffer.getChannelData(0), rb = STATE.ringBuffer;
      for (let i = 0; i < inp.length; i++) { rb[STATE.ringWritePos] = inp[i]; STATE.ringWritePos = (STATE.ringWritePos + 1) % rb.length; }
      STATE.ringFilled = Math.min(rb.length, STATE.ringFilled + inp.length);
    };
    source.connect(processor); processor.connect(audioCtx.destination); STATE.scriptNode = processor;
    const proto = location.protocol === "https:" ? "wss" : "ws";
    const ws = new WebSocket(`${proto}://${location.host}/ws/live`); STATE.ws = ws;
    ws.onopen = () => {
      ws.send(JSON.stringify({ type: "config", sample_rate: sr }));
      STATE.streamTimer = setInterval(() => {
        if (ws.readyState !== WebSocket.OPEN || STATE.ringFilled < sr * 0.6) return;
        const rb = STATE.ringBuffer, linear = new Float32Array(rb.length), tailLen = rb.length - STATE.ringWritePos;
        linear.set(rb.subarray(STATE.ringWritePos), 0); linear.set(rb.subarray(0, STATE.ringWritePos), tailLen);
        ws.send(linear.buffer);
      }, 420);
      showToast("Mikrofon aktif. Sistem sedang memantau suara aliran air.");
    };
    ws.onmessage = (ev) => { try { updateLiveUI(JSON.parse(ev.data)); } catch (e) { console.error(e); } };
    ws.onerror = () => showToast("Koneksi ke server terganggu.");
    STATE.liveMicActive = true;
    $("btn-mic-toggle").innerHTML = `${ICON_STOP} Hentikan Mikrofon`;
    $("btn-mic-toggle").classList.remove("btn-primary"); $("btn-mic-toggle").classList.add("btn-recording");
  } catch (err) { showToast(`Tidak dapat mengakses mikrofon: ${err.message}`); }
}

function stopLiveMic() {
  clearInterval(STATE.streamTimer);
  if (STATE.ws) { try { STATE.ws.close(); } catch (_) {} STATE.ws = null; }
  if (STATE.scriptNode) { try { STATE.scriptNode.disconnect(); } catch (_) {} STATE.scriptNode = null; }
  if (STATE.mediaStream) { STATE.mediaStream.getTracks().forEach((t) => t.stop()); STATE.mediaStream = null; }
  if (STATE.audioCtx) { try { STATE.audioCtx.close(); } catch (_) {} STATE.audioCtx = null; }
  STATE.liveMicActive = false;
  $("btn-mic-toggle").innerHTML = `${ICON_MIC} Aktifkan Mikrofon`;
  $("btn-mic-toggle").classList.remove("btn-recording"); $("btn-mic-toggle").classList.add("btn-primary");
}

async function runLiveSim(condition) {
  try {
    const res = await fetch(`/api/predict/simulate?condition=${encodeURIComponent(condition)}`, { method: "POST" });
    const data = await res.json(); if (!res.ok) throw new Error(data.detail || "Gagal prediksi");
    updateLiveUI(data);
  } catch (err) { showToast(err.message); }
}

async function runLiveProgressiveDemo() {
  if (STATE.progRunning) { stopLiveProgressiveDemo(); return; }
  stopLiveMic(); await fetch("/api/tracker/reset", { method: "POST" }); STATE.riskHistory = []; STATE.specBuffer = [];
  STATE.progRunning = true;
  $("btn-live-prog").innerHTML = `${ICON_STOP} Hentikan Simulasi`; $("btn-live-prog").classList.add("btn-recording");
  showToast("Memutar simulasi bertahap: Lancar -> Tersumbat Sebagian -> Tersumbat Berat.");
  const audioEl = new Audio(`/api/simulate/sample?condition=progressive&duration=18&t=${Date.now()}`);
  STATE._progAudio = audioEl; audioEl.play().catch(() => {});
  const sequence = ["lancar","lancar","lancar","lancar","lancar","lancar","tersumbat_sebagian","tersumbat_sebagian","tersumbat_sebagian","tersumbat_sebagian","tersumbat_sebagian","tersumbat_sebagian","tersumbat_berat","tersumbat_berat","tersumbat_berat","tersumbat_berat","tersumbat_berat","tersumbat_berat"];
  let step = 0;
  const tick = async () => { if (!STATE.progRunning || step >= sequence.length) { stopLiveProgressiveDemo(); return; } await runLiveSim(sequence[step++]); STATE.progTimer = setTimeout(tick, 950); };
  tick();
}

function stopLiveProgressiveDemo() {
  STATE.progRunning = false; clearTimeout(STATE.progTimer);
  if (STATE._progAudio) { STATE._progAudio.pause(); STATE._progAudio = null; }
  $("btn-live-prog").innerHTML = `${ICON_PLAY} Putar Simulasi Bertahap`; $("btn-live-prog").classList.remove("btn-recording");
}

$("btn-mic-toggle").addEventListener("click", toggleLiveMic);
$("btn-alarm-toggle").addEventListener("click", () => {
  STATE.alarmEnabled = !STATE.alarmEnabled;
  $("btn-alarm-toggle").textContent = STATE.alarmEnabled ? "Alarm Suara: Aktif" : "Alarm Suara: Mati";
  $("btn-alarm-toggle").classList.toggle("btn-amber", STATE.alarmEnabled);
});
$("btn-reset-tracker").addEventListener("click", async () => {
  await fetch("/api/tracker/reset", { method: "POST" });
  STATE.riskHistory = []; STATE.specBuffer = []; drawRiskHistory(); drawWaveform([], "#0f4c81");
  $("live-alert-feed").innerHTML = '<div class="alert-item">Riwayat sesi telah dikosongkan.</div>';
  showToast("Grafik dan riwayat peringatan direset.");
});

async function startStudioRecording() {
  if (STATE.recActive) return; stopLiveMic();
  try {
    const stream = await navigator.mediaDevices.getUserMedia({ audio: { echoCancellation: false, noiseSuppression: false, autoGainControl: false } });
    const ctx = new (window.AudioContext || window.webkitAudioContext)();
    STATE.recAudioCtx = ctx; STATE.recStream = stream; STATE.recSampleRate = ctx.sampleRate; STATE.recChunks = []; STATE.recActive = true; STATE.recStartTime = performance.now();
    const src = ctx.createMediaStreamSource(stream), proc = ctx.createScriptProcessor(4096, 1, 1);
    proc.onaudioprocess = (ev) => {
      if (!STATE.recActive) return;
      const inp = ev.inputBuffer.getChannelData(0); STATE.recChunks.push(new Float32Array(inp));
      let sum = 0; for (let i = 0; i < inp.length; i++) sum += inp[i] * inp[i];
      $("rec-vu-fill").style.width = `${Math.min(100, Math.round(Math.sqrt(sum / inp.length) * 380))}%`;
    };
    src.connect(proc); proc.connect(ctx.destination); STATE.recNode = proc;
    const targetDur = parseFloat($("rec-duration").value) || 10;
    $("btn-start-record").disabled = true; $("btn-stop-record").disabled = false; $("btn-start-record").classList.add("btn-recording");
    STATE.recTimerId = setInterval(() => {
      const elapsed = (performance.now() - STATE.recStartTime) / 1000;
      $("rec-timer").textContent = `${elapsed.toFixed(1)} / ${targetDur} dtk`;
      if (elapsed >= targetDur) stopAndSaveRecording();
    }, 100);
  } catch (err) { showToast(`Gagal memulai perekaman: ${err.message}`); }
}

async function stopAndSaveRecording() {
  if (!STATE.recActive) return;
  STATE.recActive = false; clearInterval(STATE.recTimerId); $("rec-vu-fill").style.width = "0%";
  $("btn-start-record").disabled = false; $("btn-stop-record").disabled = true; $("btn-start-record").classList.remove("btn-recording");
  if (STATE.recNode) { try { STATE.recNode.disconnect(); } catch (_) {} }
  if (STATE.recStream) STATE.recStream.getTracks().forEach((t) => t.stop());
  if (STATE.recAudioCtx) { try { STATE.recAudioCtx.close(); } catch (_) {} }
  const samples = concatFloat32(STATE.recChunks);
  if (samples.length < STATE.recSampleRate * 0.5) { showToast("Rekaman terlalu singkat (minimal 0,5 detik)."); return; }
  const fd = new FormData();
  fd.append("file", encodeWavBlob(samples, STATE.recSampleRate), "pvc_recording.wav");
  fd.append("label", $("rec-label").value); fd.append("notes", $("rec-notes").value || "Rekaman langsung pipa PVC"); fd.append("source", "real");
  showToast("Menyimpan rekaman pipa PVC...");
  const res = await fetch("/api/dataset/record", { method: "POST", body: fd }), data = await res.json();
  if (!res.ok) { showToast(data.detail || "Gagal menyimpan rekaman."); return; }
  $("rec-timer").textContent = "Tersimpan"; renderDatasetSummary(data.summary);
  showToast(`Rekaman '${data.recording.label_display}' (${data.recording.duration_sec} detik) berhasil disimpan.`);
}

async function calibrateAmbientNoise() {
  stopLiveMic();
  try {
    const stream = await navigator.mediaDevices.getUserMedia({ audio: { echoCancellation: false, noiseSuppression: false, autoGainControl: false } });
    const ctx = new (window.AudioContext || window.webkitAudioContext)(), chunks = [];
    const src = ctx.createMediaStreamSource(stream), proc = ctx.createScriptProcessor(4096, 1, 1);
    proc.onaudioprocess = (ev) => chunks.push(new Float32Array(ev.inputBuffer.getChannelData(0)));
    src.connect(proc); proc.connect(ctx.destination);
    $("btn-cal-noise").disabled = true; $("btn-cal-noise").textContent = "Merekam suara ruangan (3 dtk)...";
    setTimeout(async () => {
      proc.disconnect(); stream.getTracks().forEach((t) => t.stop());
      const sr = ctx.sampleRate; ctx.close();
      const fd = new FormData(); fd.append("file", encodeWavBlob(concatFloat32(chunks), sr), "ambient_noise.wav"); fd.append("name", "Kalibrasi Pipa Kering");
      const res = await fetch("/api/noise/calibrate", { method: "POST", body: fd }), data = await res.json();
      $("btn-cal-noise").disabled = false; $("btn-cal-noise").textContent = "Rekam Suara Ruangan (3 dtk)";
      if (res.ok) { showToast(`Kalibrasi selesai (${data.noise_profile.rms_dbfs} dBFS). Filter kebisingan aktif.`); refreshStatus(); }
      else showToast(data.detail || "Gagal kalibrasi.");
    }, 3000);
  } catch (err) { showToast(`Tidak dapat mengakses mikrofon: ${err.message}`); }
}

function playSimAudio(condition) {
  const player = $("sim-audio-player");
  player.src = `/api/simulate/sample?condition=${encodeURIComponent(condition)}&duration=5&t=${Date.now()}`;
  player.play().catch(() => {});
}

async function refreshDataset() { const res = await fetch("/api/dataset"); renderDatasetSummary(await res.json()); }

function renderDatasetSummary(summary) {
  if (!summary) return;
  const filterSrc = $("dataset-filter-source")?.value || "all", cardsEl = $("dataset-balance-cards");
  if (cardsEl && summary.per_class) {
    cardsEl.innerHTML = Object.entries(summary.per_class).map(([cls, info]) => `<div class="card" style="border-top: 3px solid ${CLASS_STROKE[cls] || "#0f4c81"};"><div class="card-header" style="margin-bottom:6px;"><span class="card-title">${escapeHtml(info.label)}</span><span class="badge badge-${cls}">${info.total_clips} rekaman</span></div><div class="kpi-val" style="color:${CLASS_INK[cls] || "#0f172a"};font-size:1.45rem;">${info.total_duration_sec} dtk</div><div class="kpi-label">Asli PVC: <strong>${info.real_clips}</strong> · Simulasi: <strong>${info.synthetic_clips}</strong> · Potongan uji: <strong>${info.total_windows}</strong></div></div>`).join("");
  }
  const tbody = $("dataset-tbody"); if (!tbody) return;
  const rows = (summary.recordings || []).filter((r) => filterSrc === "all" || r.source === filterSrc);
  if (!rows.length) { tbody.innerHTML = '<tr><td colspan="7" style="text-align:center;color:#64748b;padding:24px;">Belum ada rekaman pada pilihan filter ini.</td></tr>'; return; }
  tbody.innerHTML = rows.map((r) => `<tr><td><span class="badge badge-${r.label}">${escapeHtml(r.label_display)}</span></td><td><span class="badge badge-${r.source}">${r.source === "real" ? "Asli PVC" : "Simulasi"}</span></td><td><code>${r.duration_sec}s</code> · ${r.n_windows} potong</td><td>${escapeHtml(r.signal_quality?.quality_grade || "—")} <small style="color:#64748b;">(SNR ${r.signal_quality?.snr_db ?? 0} dB)</small></td><td style="max-width:220px;color:#334155;">${escapeHtml(r.notes || "—")}</td><td><audio controls preload="none" src="/api/dataset/audio/${encodeURIComponent(r.id)}" style="height:28px;width:180px;"></audio></td><td><button class="btn btn-sm btn-danger" onclick="deleteClip('${encodeURIComponent(r.id)}')">Hapus</button></td></tr>`).join("");
}

async function deleteClip(recId) {
  const res = await fetch(`/api/dataset/${recId}`, { method: "DELETE" }), data = await res.json();
  if (res.ok) { renderDatasetSummary(data.summary); showToast("Rekaman dihapus."); }
}

$("btn-start-record").addEventListener("click", startStudioRecording);
$("btn-stop-record").addEventListener("click", stopAndSaveRecording);
$("btn-cal-noise").addEventListener("click", calibrateAmbientNoise);
$("btn-clear-noise").addEventListener("click", async () => { await fetch("/api/noise/calibrate", { method: "DELETE" }); showToast("Filter kebisingan dimatikan."); refreshStatus(); });
$("btn-upload-wav").addEventListener("click", async () => {
  const file = $("upload-wav-input").files[0]; if (!file) { showToast("Pilih file .wav terlebih dahulu."); return; }
  const fd = new FormData(); fd.append("file", file); fd.append("label", $("rec-label").value); fd.append("notes", $("rec-notes").value || `Unggahan: ${file.name}`); fd.append("source", "real");
  const res = await fetch("/api/dataset/record", { method: "POST", body: fd }), data = await res.json();
  if (res.ok) { renderDatasetSummary(data.summary); $("upload-wav-input").value = ""; showToast(`File '${file.name}' berhasil ditambahkan.`); }
  else showToast(data.detail || "Gagal menambahkan file WAV.");
});
$("btn-gen-demo").addEventListener("click", async () => {
  $("btn-gen-demo").disabled = true; $("btn-gen-demo").textContent = "Membuat contoh simulasi...";
  const res = await fetch("/api/dataset/generate-demo", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ clips_per_class: 10, duration_sec: 5.0, replace_existing_synthetic: true }) });
  const data = await res.json(); $("btn-gen-demo").disabled = false; $("btn-gen-demo").textContent = "Buat 30 Contoh Simulasi";
  if (res.ok) { renderDatasetSummary(data.summary); showToast(`${data.created_count} contoh simulasi berhasil dibuat.`); }
});
$("btn-clear-sim").addEventListener("click", async () => {
  const res = await fetch("/api/dataset/clear", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ source_filter: "synthetic" }) });
  const data = await res.json(); if (res.ok) { renderDatasetSummary(data.summary); showToast(`${data.removed} contoh simulasi dihapus.`); }
});
$("dataset-filter-source").addEventListener("change", refreshDataset);

async function refreshModelReport() {
  const res = await fetch("/api/model/report"), data = await res.json();
  if (!data.model_ready || !data.report) return;
  STATE.report = data.report; renderEvaluationReport(data.report);
}

function renderEvaluationReport(r) {
  const em = r.ensemble_metrics;
  $("kpi-acc").textContent = `${(em.accuracy * 100).toFixed(1)}%`; $("kpi-f1").textContent = `${(em.macro_f1 * 100).toFixed(1)}%`;
  $("kpi-windows").textContent = `${r.n_windows_clean} / ${r.n_features}`; $("kpi-tinyml").textContent = `${((r.tinyml_distilled_accuracy || 0) * 100).toFixed(1)}%`;
  $("eval-cv-badge").textContent = r.cv_strategy;

  $("leaderboard-tbody").innerHTML = (r.leaderboard || []).map((row) => `<tr class="${row.is_ensemble ? "highlight-row" : ""}"><td>${escapeHtml(row.model)}${row.is_ensemble ? ' <span class="badge badge-real" style="margin-left:6px;">Utama</span>' : ""}</td><td><strong>${(row.accuracy * 100).toFixed(2)}%</strong></td><td><strong>${(row.macro_f1 * 100).toFixed(2)}%</strong></td><td>${(row.macro_precision * 100).toFixed(2)}%</td><td>${(row.macro_recall * 100).toFixed(2)}%</td><td><code>${row.avg_inference_ms} ms</code></td></tr>`).join("");

  const labels = ["Lancar", "Sebagian", "Berat"], cm = em.confusion_matrix || [[0,0,0],[0,0,0],[0,0,0]], maxVal = Math.max(1, ...cm.flat());
  let html = `<div></div>` + labels.map((l) => `<div class="cm-head">Tebak: ${l}</div>`).join("");
  cm.forEach((row, rIdx) => {
    html += `<div class="cm-head" style="text-align:right;padding-right:6px;">Asli: ${labels[rIdx]}</div>`;
    row.forEach((val, cIdx) => {
      const intensity = val / maxVal; let bg = "#f8fafc", color = "#94a3b8";
      if (rIdx === cIdx && val > 0) { bg = `rgba(22, 163, 74, ${0.12 + intensity * 0.30})`; color = "#14532d"; }
      else if (val > 0) { bg = `rgba(220, 38, 38, ${0.12 + intensity * 0.32})`; color = "#7f1d1d"; }
      html += `<div class="cm-cell" style="background:${bg};color:${color};">${val}</div>`;
    });
  });
  $("cm-container").innerHTML = html;

  const fis = (r.feature_importances || []).slice(0, 12), maxImp = Math.max(0.001, ...fis.map((f) => f.importance));
  $("fi-container").innerHTML = fis.map((f) => `<div class="fi-row"><div class="fi-head"><span><strong>${escapeHtml(f.label_id)}</strong> <small style="color:#64748b;">(${escapeHtml(f.group)})</small></span><code>${(f.importance * 100).toFixed(2)}%</code></div><div class="bar-track"><div class="bar-fill" style="width:${Math.round((f.importance / maxImp) * 100)}%;background:#0f4c81;"></div></div><div class="fi-desc">${escapeHtml(f.physics)}</div></div>`).join("");

  if (r.pca_variance_explained) $("pca-var-tag").textContent = `PC1 (${(r.pca_variance_explained[0] * 100).toFixed(1)}%) + PC2 (${(r.pca_variance_explained[1] * 100).toFixed(1)}%)`;
  drawPcaMap("canvas-pca-eval", r.pca_points || []); drawPcaMap("canvas-pca-live", r.pca_points || []);
}

$("btn-train-model").addEventListener("click", async () => {
  const btn = $("btn-train-model"); btn.disabled = true; btn.textContent = "Sedang melatih...";
  $("train-status-msg").textContent = "Memproses 111 ciri suara aliran air dan menjalankan uji silang 5 model...";
  try {
    const res = await fetch("/api/train", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ source_filter: $("train-source").value, window_sec: parseFloat($("train-window").value), hop_sec: 0.35, use_augmentation: $("train-aug").value === "true", aug_variants: 2 }) });
    const data = await res.json(); if (!res.ok) throw new Error(data.detail || "Pelatihan gagal");
    STATE.report = data.report; renderEvaluationReport(data.report); refreshStatus();
    $("train-status-msg").textContent = `Pelatihan selesai dalam ${data.report.train_duration_sec} detik. Akurasi gabungan: ${(data.report.ensemble_metrics.accuracy * 100).toFixed(2)}% (${data.report.cv_strategy}).`;
    showToast("Model baru berhasil dilatih dan langsung aktif.");
  } catch (err) { $("train-status-msg").textContent = `Gagal: ${err.message}`; showToast(err.message, 5000); }
  finally { btn.disabled = false; btn.textContent = "Latih Ulang Sistem"; }
});

async function runBatchAnalysis(demoMode) {
  const fd = new FormData(); fd.append("demo_progressive", demoMode ? "true" : "false"); fd.append("window_sec", "1.5"); fd.append("hop_sec", "0.4");
  if (!demoMode) { const f = $("batch-file-input").files[0]; if (!f) { showToast("Pilih file WAV terlebih dahulu."); return; } fd.append("file", f); }
  showToast("Menganalisis rekaman dari waktu ke waktu...");
  const res = await fetch("/api/analyze/batch", { method: "POST", body: fd }), data = await res.json();
  if (!res.ok) { showToast(data.detail || "Gagal menganalisis file."); return; }
  $("batch-chart-title").textContent = `Hasil Uji: ${data.source_name} (${data.duration_sec} dtk)`;
  $("b-early-t").textContent = data.first_early_warning_sec != null ? `${data.first_early_warning_sec} dtk` : "Tidak ada";
  $("b-crit-t").textContent = data.first_critical_blockage_sec != null ? `${data.first_critical_blockage_sec} dtk` : "Tidak ada";
  $("b-lead-t").textContent = data.early_warning_lead_time_sec != null ? `+${data.early_warning_lead_time_sec} dtk` : "—";
  $("b-peak-risk").textContent = `${data.peak_risk_score}%`;
  drawBatchTimeline(data.timeline || [], data.first_early_warning_sec, data.first_critical_blockage_sec);
  $("batch-tbody").innerHTML = (data.timeline || []).map((pt) => `<tr><td><code>${pt.t_sec.toFixed(1)}s</code></td><td><span class="badge badge-${pt.state}">${escapeHtml(pt.label)}</span></td><td><strong>${pt.risk_score}%</strong></td><td>${Math.round(pt.p_lancar * 100)}%</td><td>${Math.round(pt.p_sebagian * 100)}%</td><td>${Math.round(pt.p_berat * 100)}%</td><td>${pt.centroid_hz} Hz</td><td>${pt.lf_hf_db >= 0 ? "+" : ""}${pt.lf_hf_db}</td><td>${pt.gurgle_pct}%</td></tr>`).join("");
  showToast("Analisis rekaman selesai.");
}

function drawBatchTimeline(timeline, earlyT, critT) {
  const cv = $("canvas-batch-timeline"); if (!cv) return;
  const ctx = cv.getContext("2d"), w = cv.width, h = cv.height;
  ctx.fillStyle = "#fafbfd"; ctx.fillRect(0, 0, w, h); if (timeline.length < 2) return;
  const padL = 46, padR = 20, padT = 26, padB = 30, plotW = w - padL - padR, plotH = h - padT - padB;
  const maxT = timeline[timeline.length - 1].t_sec || 1;
  const xOf = (t) => padL + (t / maxT) * plotW, yOf = (val01) => padT + (1 - val01) * plotH;
  ctx.strokeStyle = "#e2e8f0"; ctx.lineWidth = 1; ctx.fillStyle = "#475569"; ctx.font = "11px -apple-system, Segoe UI, sans-serif"; ctx.textAlign = "right";
  [0, 0.25, 0.5, 0.75, 1.0].forEach((v) => { const y = yOf(v); ctx.beginPath(); ctx.moveTo(padL, y); ctx.lineTo(w - padR, y); ctx.stroke(); ctx.fillText(`${Math.round(v * 100)}%`, padL - 6, y + 4); });
  const drawMarker = (tVal, color, bg, label, yOffset) => {
    const x = xOf(tVal); ctx.strokeStyle = color; ctx.lineWidth = 1.6; ctx.setLineDash([5, 4]);
    ctx.beginPath(); ctx.moveTo(x, padT); ctx.lineTo(x, h - padB); ctx.stroke(); ctx.setLineDash([]);
    ctx.font = "600 11px -apple-system, Segoe UI, sans-serif";
    const tw = ctx.measureText(label).width + 12, bx = Math.min(w - padR - tw, x + 5);
    ctx.fillStyle = bg; ctx.fillRect(bx, yOffset - 12, tw, 17);
    ctx.fillStyle = color; ctx.textAlign = "left"; ctx.fillText(label, bx + 6, yOffset);
  };
  if (earlyT != null) drawMarker(earlyT, "#b45309", "#fffbeb", `Peringatan Dini (${earlyT}s)`, padT + 13);
  if (critT != null) drawMarker(critT, "#b91c1c", "#fef2f2", `Sumbatan Berat (${critT}s)`, padT + 34);
  const drawSeries = (getter, color, width = 1.8) => {
    ctx.strokeStyle = color; ctx.lineWidth = width; ctx.beginPath();
    timeline.forEach((pt, i) => { const x = xOf(pt.t_sec), y = yOf(getter(pt)); if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y); });
    ctx.stroke();
  };
  drawSeries((pt) => pt.p_lancar, "#16a34a", 1.8); drawSeries((pt) => pt.p_sebagian, "#d97706", 1.8);
  drawSeries((pt) => pt.p_berat, "#dc2626", 1.8); drawSeries((pt) => pt.risk_score / 100, "#0f4c81", 2.8);
  ctx.fillStyle = "#475569"; ctx.textAlign = "center"; ctx.font = "11px -apple-system, Segoe UI, sans-serif";
  for (let i = 0; i <= 6; i++) { const t = (maxT * i) / 6; ctx.fillText(`${t.toFixed(1)} dtk`, xOf(t), h - 10); }
}

$("btn-batch-upload").addEventListener("click", () => runBatchAnalysis(false));
$("btn-batch-demo").addEventListener("click", () => runBatchAnalysis(true));

function escapeHtml(s) {
  return String(s ?? "").replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;").replace(/"/g, "&quot;");
}

drawRiskHistory();
drawWaveform([], "#0f4c81");
refreshStatus();
