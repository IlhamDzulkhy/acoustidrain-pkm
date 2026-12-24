/* ============================================================================
 * AcoustiDrain AI — Pure Browser Hydro-Acoustic DSP & 4-Model Meta-Ensemble Engine
 * Runs 100% client-side on GitHub Pages (zero backend, works on Laptop & Mobile!)
 *
 * Includes:
 *   1. Radix-2 FFT + Slaney Mel Filterbank (40 mels) + DCT-II MFCCs (20 + 13 Delta)
 *   2. 4th-order Biquad Bandpass (40 Hz - 7.5 kHz) + Adaptive Spectral Subtraction
 *   3. 74 Physics-Informed Hydro-Acoustic Features (LF/HF, Mid/High, 8 Sub-bands,
 *      Spectral Centroid/Bandwidth/Rolloff/Flatness/Entropy/Flux, RMS CV, Crest,
 *      Kurtosis, ZCR, 4-band Envelope Modulation Spectrum, Gurgling Autocorrelation,
 *      Intermittency Index, Tonality Peak Ratio)
 *   4. Physics-Based PVC Pipe Water Flow Synthesizer (Lancar, Sebagian, Berat, Progresif)
 *   5. 4-Model Meta-Ensemble ML Engine:
 *        - RandomForest (28 Gini CART trees)
 *        - ExtraTrees (34 randomized-split trees)
 *        - DeepMLP_NeuralNet (2-hidden-layer 56->28->3 with Adam + Cosine LR)
 *        - RegularizedSoftmax_OOD (L2 Softmax + Shrinkage Mahalanobis OOD Guard)
 *   6. Leak-Free StratifiedGroupKFold CV + Training-Fold Acoustic Augmentation
 *   7. 2D PCA Cluster Projection (Power-Iteration SVD) + Live XAI + TinyML C++ Export
 * ============================================================================ */

(function (global) {
  "use strict";

  const SAMPLE_RATE = 16000;
  const N_FFT = 512;
  const HOP_LEN = 160; // 10 ms
  const WIN_LEN = 400; // 25 ms
  const N_MELS = 40;
  const N_MFCC = 16;
  const EPS = 1e-10;

  const CLASSES = ["lancar", "tersumbat_sebagian", "tersumbat_berat"];
  const CLASS_META = {
    lancar: {
      id: 0,
      key: "lancar",
      label: "Lancar",
      risk_weight: 0,
      severity: "normal",
      color: "#10b981",
      short_desc: "Aliran air stabil, spektrum pita lebar merata, tanpa gejala pusaran atau penyumbatan.",
      action: "Kondisi normal. Lanjutkan pemantauan berkala.",
    },
    tersumbat_sebagian: {
      id: 1,
      key: "tersumbat_sebagian",
      label: "Tersumbat Sebagian",
      risk_weight: 50,
      severity: "warning",
      color: "#f59e0b",
      short_desc: "Terdeteksi gangguan sampah/sedimen parsial (vortex shedding & percikan turbulen).",
      action: "PERINGATAN DINI: Jadwalkan inspeksi & pembersihan gorong-gorong sebelum hujan deras.",
    },
    tersumbat_berat: {
      id: 2,
      key: "tersumbat_berat",
      label: "Tersumbat Berat",
      risk_weight: 100,
      severity: "critical",
      color: "#ef4444",
      short_desc: "Aliran tercekik parah! Terdeteksi gejala gurgling, kavitasi udara, & resonansi rongga rendah.",
      action: "BAHAYA BANJIR DINI: Lakukan pembersihan darurat segera sebelum luapan terjadi!",
    },
  };

  const HYDRO_SUBBANDS = [
    ["sub_pipe_res", 40, 120, "Resonansi Pipa (40-120 Hz)"],
    ["sub_gurgle_f0", 120, 250, "Gurgling F0 (120-250 Hz)"],
    ["sub_cavity_harm", 250, 500, "Harmonik Rongga (250-500 Hz)"],
    ["sub_vortex", 500, 1000, "Vortex Shedding (500-1000 Hz)"],
    ["sub_splash_core", 1000, 2000, "Inti Percikan (1-2 kHz)"],
    ["sub_turb_flow", 2000, 4000, "Aliran Turbulen (2-4 kHz)"],
    ["sub_fine_spray", 4000, 6000, "Aerasi Halus (4-6 kHz)"],
    ["sub_hiss", 6000, 7500, "Desis Tinggi (6-7.5 kHz)"],
  ];

  const MOD_BANDS = [
    ["mod_gulp_slow", 0.5, 2.0, "Modulasi Gulping Lambat (0.5-2 Hz)"],
    ["mod_gurgle_mid", 2.0, 5.0, "Modulasi Gurgling Cepat (2-5 Hz)"],
    ["mod_eddy_pulse", 5.0, 12.0, "Denyut Pusaran / Eddy (5-12 Hz)"],
    ["mod_chatter", 12.0, 25.0, "Getaran Percikan Cepat (12-25 Hz)"],
  ];

  /* ---------------- Deterministic PRNG (Mulberry32) ---------------- */
  function createRng(seed) {
    let a = (seed >>> 0) || 1337;
    return {
      random() {
        a |= 0;
        a = (a + 0x6d2b79f5) | 0;
        let t = Math.imul(a ^ (a >>> 15), 1 | a);
        t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
        return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
      },
      uniform(lo, hi) {
        return lo + (hi - lo) * this.random();
      },
      int(lo, hiExclusive) {
        return lo + Math.floor(this.random() * Math.max(1, hiExclusive - lo));
      },
      randn() {
        const u1 = Math.max(1e-7, this.random());
        const u2 = this.random();
        return Math.sqrt(-2.0 * Math.log(u1)) * Math.cos(2.0 * Math.PI * u2);
      },
    };
  }

  /* ---------------- Feature Metadata (74 Physics Features) ---------------- */
  function buildFeatureMetadata() {
    const meta = [];
    for (let i = 1; i <= N_MFCC; i++) {
      meta.push({ name: `mfcc_${i}_mean`, label_id: `MFCC-${i} (Rata-rata)`, group: "MFCC Timbre", physics: "Profil selubung spektral (timbre) suara aliran air dalam pipa PVC." });
    }
    for (let i = 1; i <= N_MFCC; i++) {
      meta.push({ name: `mfcc_${i}_std`, label_id: `MFCC-${i} (Fluktuasi)`, group: "MFCC Timbre", physics: "Variabilitas warna bunyi air akibat perubahan turbulensi sesaat." });
    }
    for (let i = 1; i <= 10; i++) {
      meta.push({ name: `dmfcc_${i}_std`, label_id: `Delta MFCC-${i} (Dinamika)`, group: "Dinamika Spektral", physics: "Kecepatan transisi spektrum akibat pusaran (vortex) dan percikan sampah." });
    }
    for (const [key, lo, hi, desc] of HYDRO_SUBBANDS) {
      meta.push({ name: key, label_id: desc, group: "Sub-Band Hidro-Akustik", physics: `Proporsi energi akustik pada pita ${lo}-${hi} Hz.` });
    }
    meta.push(
      { name: "lf_hf_ratio", label_id: "Rasio Energi Rendah/Tinggi (LF/HF)", group: "Indeks Hidro-Akustik", physics: "Meningkat tajam saat tersumbat berat (resonansi <400 Hz dominan atas desis >1.5 kHz)." },
      { name: "mid_high_ratio", label_id: "Rasio Energi Menengah/Tinggi (Mid/HF)", group: "Indeks Hidro-Akustik", physics: "Meningkat saat tersumbat sebagian akibat vortex shedding 300-1500 Hz." },
      { name: "low_mid_ratio", label_id: "Rasio Energi Rendah/Menengah (LF/Mid)", group: "Indeks Hidro-Akustik", physics: "Membedakan gurgling sumbatan berat (<300 Hz) vs pusaran sumbatan parsial." },
      { name: "spectral_centroid_mean", label_id: "Spectral Centroid (Rata-rata Hz)", group: "Bentuk Spektral", physics: "Pusat massa frekuensi suara air; turun drastis saat aliran tercekik." },
      { name: "spectral_centroid_std", label_id: "Spectral Centroid (Variasi Hz)", group: "Bentuk Spektral", physics: "Ketidakstabilan pusat frekuensi akibat percikan & gelembung intermiten." },
      { name: "spectral_bandwidth_mean", label_id: "Spectral Bandwidth (Hz)", group: "Bentuk Spektral", physics: "Lebar sebaran frekuensi bunyi aliran air." },
      { name: "spectral_rolloff_85", label_id: "Spectral Rolloff 85% (Hz)", group: "Bentuk Spektral", physics: "Batas frekuensi yang menampung 85% total energi aliran." },
      { name: "spectral_rolloff_95", label_id: "Spectral Rolloff 95% (Hz)", group: "Bentuk Spektral", physics: "Batas frekuensi tinggi (95% energi); turun saat aliran tersumbat." },
      { name: "spectral_flatness_mean", label_id: "Spectral Flatness / Wiener Entropy", group: "Bentuk Spektral", physics: "Tinggi pada aliran lancar (pita lebar rata), turun saat ada puncak tonal/resonansi." },
      { name: "spectral_entropy_mean", label_id: "Entropi Spektral (Rata-rata)", group: "Bentuk Spektral", physics: "Keteraturan energi spektrum; turun tajam saat resonansi sumbatan mendominasi." },
      { name: "spectral_flux_mean", label_id: "Spectral Flux (Turbulensi)", group: "Bentuk Spektral", physics: "Kecepatan perubahan spektrum akibat turbulensi & percikan sampah." },
      { name: "spectral_flux_std", label_id: "Spectral Flux (Variasi)", group: "Bentuk Spektral", physics: "Ketidakseragaman hentakan turbulensi air." },
      { name: "tonality_peak_ratio", label_id: "Rasio Puncak Resonansi Tonal", group: "Indeks Hidro-Akustik", physics: "Rasio puncak frekuensi dominan terhadap median spektrum (resonansi rongga pipa)." },
      { name: "rms_mean", label_id: "Energi RMS Relatif", group: "Domain Waktu", physics: "Intensitas akustik rata-rata sinyal ternormalisasi." },
      { name: "rms_std", label_id: "Fluktuasi Energi RMS", group: "Domain Waktu", physics: "Besarnya naik-turun volume aliran air." },
      { name: "rms_cv", label_id: "Koefisien Variasi Amplitudo (RMS CV)", group: "Domain Waktu", physics: "Indikator kuat ketidakstabilan debit; rendah saat lancar, tinggi saat tercekik." },
      { name: "crest_factor", label_id: "Crest Factor (Puncak/RMS)", group: "Domain Waktu", physics: "Menangkap impuls tajam gelembung udara & percikan pada hambatan." },
      { name: "env_kurtosis", label_id: "Kurtosis Selubung Amplitudo", group: "Domain Waktu", physics: "Ketajaman letupan/impuls aliran (tinggi saat gurgling)." },
      { name: "zcr_mean", label_id: "Zero-Crossing Rate (Rata-rata)", group: "Domain Waktu", physics: "Kepadatan osilasi frekuensi tinggi; turun drastis saat tersumbat berat." },
      { name: "zcr_std", label_id: "Zero-Crossing Rate (Variasi)", group: "Domain Waktu", physics: "Fluktuasi frekuensi dominan sesaat pada gelombang suara." },
      { name: "mod_gulp_slow", label_id: "Modulasi Gulping Lambat (0.5-2 Hz)", group: "Modulasi & Ritme", physics: "Ritme gulping lambat 0.5-2 Hz khas aliran tersumbat berat." },
      { name: "mod_gurgle_mid", label_id: "Modulasi Gurgling Cepat (2-5 Hz)", group: "Modulasi & Ritme", physics: "Ritme gurgling 2-5 Hz akibat kantong udara melewati sumbatan." },
      { name: "mod_eddy_pulse", label_id: "Denyut Pusaran / Eddy (5-12 Hz)", group: "Modulasi & Ritme", physics: "Modulasi pusaran 5-12 Hz khas sumbatan sebagian." },
      { name: "mod_chatter", label_id: "Getaran Percikan Cepat (12-25 Hz)", group: "Modulasi & Ritme", physics: "Percikan cepat 12-25 Hz pada tumpukan sampah." },
      { name: "gurgle_periodicity", label_id: "Periodisitas Gurgling (Autokorelasi)", group: "Modulasi & Ritme", physics: "Keteraturan irama 'glug-glug' (0.67-6.7 Hz) khas pipa tersumbat berat." },
      { name: "intermittency_index", label_id: "Indeks Intermitensi Aliran", group: "Modulasi & Ritme", physics: "Persentase waktu aliran melemah/terputus karena kantong udara & sumbatan." }
    );
    return meta;
  }

  const FEATURE_METADATA = buildFeatureMetadata();
  const FEATURE_NAMES = FEATURE_METADATA.map((m) => m.name);
  const FEATURE_MAP = Object.fromEntries(FEATURE_METADATA.map((m) => [m.name, m]));

  /* ---------------- Fast Radix-2 FFT + Precomputed Tables ---------------- */
  const BIT_REV = new Uint16Array(N_FFT);
  for (let i = 0; i < N_FFT; i++) {
    let x = i, r = 0;
    for (let b = 0; b < 9; b++) {
      r = (r << 1) | (x & 1);
      x >>= 1;
    }
    BIT_REV[i] = r;
  }

  const COS_TAB = new Float32Array(N_FFT / 2);
  const SIN_TAB = new Float32Array(N_FFT / 2);
  for (let i = 0; i < N_FFT / 2; i++) {
    const ang = (-2.0 * Math.PI * i) / N_FFT;
    COS_TAB[i] = Math.cos(ang);
    SIN_TAB[i] = Math.sin(ang);
  }

  const HANN_WIN = new Float32Array(WIN_LEN);
  for (let i = 0; i < WIN_LEN; i++) {
    HANN_WIN[i] = 0.5 * (1.0 - Math.cos((2.0 * Math.PI * i) / (WIN_LEN - 1)));
  }

  function fftReal512(input, outMag) {
    const re = new Float32Array(N_FFT);
    const im = new Float32Array(N_FFT);
    for (let i = 0; i < N_FFT; i++) {
      re[BIT_REV[i]] = i < input.length ? input[i] : 0.0;
    }
    for (let size = 2; size <= N_FFT; size <<= 1) {
      const half = size >> 1;
      const step = N_FFT / size;
      for (let i = 0; i < N_FFT; i += size) {
        let k = 0;
        for (let j = i; j < i + half; j++) {
          const wr = COS_TAB[k];
          const wi = SIN_TAB[k];
          const l = j + half;
          const tr = wr * re[l] - wi * im[l];
          const ti = wr * im[l] + wi * re[l];
          re[l] = re[j] - tr;
          im[l] = im[j] - ti;
          re[j] += tr;
          im[j] += ti;
          k += step;
        }
      }
    }
    const nBins = N_FFT / 2 + 1;
    for (let i = 0; i < nBins; i++) {
      outMag[i] = Math.sqrt(re[i] * re[i] + im[i] * im[i]);
    }
  }

  const FFT_FREQS = new Float32Array(N_FFT / 2 + 1);
  for (let i = 0; i < FFT_FREQS.length; i++) FFT_FREQS[i] = (i * SAMPLE_RATE) / N_FFT;

  // Precompute Slaney Mel Filterbank (40 x 257) and DCT-II matrix (16 x 40)
  const MEL_FB = (() => {
    const hzToMel = (hz) => 2595.0 * Math.log10(1.0 + hz / 700.0);
    const melToHz = (m) => 700.0 * (Math.pow(10.0, m / 2595.0) - 1.0);
    const mMin = hzToMel(40.0);
    const mMax = hzToMel(7500.0);
    const hzPts = new Float32Array(N_MELS + 2);
    for (let i = 0; i < N_MELS + 2; i++) {
      hzPts[i] = melToHz(mMin + ((mMax - mMin) * i) / (N_MELS + 1));
    }
    const nBins = N_FFT / 2 + 1;
    const fb = [];
    for (let m = 0; m < N_MELS; m++) {
      const row = new Float32Array(nBins);
      const fl = hzPts[m], fc = hzPts[m + 1], fr = hzPts[m + 2];
      const enorm = 2.0 / Math.max(fr - fl, EPS);
      for (let k = 0; k < nBins; k++) {
        const f = FFT_FREQS[k];
        const lo = (f - fl) / Math.max(fc - fl, EPS);
        const hi = (fr - f) / Math.max(fr - fc, EPS);
        row[k] = Math.max(0.0, Math.min(lo, hi)) * enorm;
      }
      fb.push(row);
    }
    return fb;
  })();

  const DCT_MAT = (() => {
    const mat = [];
    const scale0 = Math.sqrt(1.0 / N_MELS);
    const scaleK = Math.sqrt(2.0 / N_MELS);
    for (let k = 0; k < N_MFCC; k++) {
      const row = new Float32Array(N_MELS);
      const s = k === 0 ? scale0 : scaleK;
      for (let n = 0; n < N_MELS; n++) {
        row[n] = s * Math.cos((Math.PI * k * (n + 0.5)) / N_MELS);
      }
      mat.push(row);
    }
    return mat;
  })();

  /* ---------------- Audio Resampling & Biquad Filters ---------------- */
  function resampleLinear(samples, origSr, targetSr = SAMPLE_RATE) {
    if (!samples || !samples.length) return new Float32Array(0);
    if (origSr === targetSr) return new Float32Array(samples);
    const ratio = origSr / targetSr;
    const outLen = Math.max(1, Math.round(samples.length / ratio));
    const out = new Float32Array(outLen);
    for (let i = 0; i < outLen; i++) {
      const srcPos = i * ratio;
      const i0 = Math.floor(srcPos);
      const i1 = Math.min(samples.length - 1, i0 + 1);
      const frac = srcPos - i0;
      out[i] = samples[i0] * (1.0 - frac) + samples[i1] * frac;
    }
    return out;
  }

  function applyBiquad(x, b0, b1, b2, a1, a2) {
    const out = new Float32Array(x.length);
    let x1 = 0, x2 = 0, y1 = 0, y2 = 0;
    for (let i = 0; i < x.length; i++) {
      const x0 = x[i];
      const y0 = b0 * x0 + b1 * x1 + b2 * x2 - a1 * y1 - a2 * y2;
      out[i] = y0;
      x2 = x1; x1 = x0;
      y2 = y1; y1 = y0;
    }
    return out;
  }

  function makeBiquadCoeffs(type, freqHz, q, sr = SAMPLE_RATE) {
    const f = Math.max(15, Math.min(sr * 0.47, freqHz));
    const w0 = (2.0 * Math.PI * f) / sr;
    const c = Math.cos(w0);
    const s = Math.sin(w0);
    const alpha = s / (2.0 * Math.max(0.2, q));
    let b0, b1, b2, a0, a1, a2;
    if (type === "highpass") {
      b0 = (1 + c) / 2; b1 = -(1 + c); b2 = (1 + c) / 2;
      a0 = 1 + alpha; a1 = -2 * c; a2 = 1 - alpha;
    } else if (type === "lowpass") {
      b0 = (1 - c) / 2; b1 = 1 - c; b2 = (1 - c) / 2;
      a0 = 1 + alpha; a1 = -2 * c; a2 = 1 - alpha;
    } else {
      // Constant-peak bandpass
      b0 = s / 2; b1 = 0; b2 = -s / 2;
      a0 = 1 + alpha; a1 = -2 * c; a2 = 1 - alpha;
    }
    return [b0 / a0, b1 / a0, b2 / a0, a1 / a0, a2 / a0];
  }

  function bandpassFilter(x, lowHz, highHz, sr = SAMPLE_RATE) {
    const hp = makeBiquadCoeffs("highpass", lowHz, 0.707, sr);
    const lp = makeBiquadCoeffs("lowpass", highHz, 0.707, sr);
    let y = applyBiquad(x, ...hp);
    y = applyBiquad(y, ...lp);
    return y;
  }

  function resonantBand(x, centerHz, q, sr = SAMPLE_RATE) {
    const bp = makeBiquadCoeffs("bandpass", centerHz, q, sr);
    return applyBiquad(x, ...bp);
  }

  function preprocessAudio(raw, sr = SAMPLE_RATE) {
    const n = raw.length;
    if (!n) return new Float32Array(0);
    let mean = 0;
    for (let i = 0; i < n; i++) mean += raw[i];
    mean /= n;
    const centered = new Float32Array(n);
    for (let i = 0; i < n; i++) centered[i] = Number.isFinite(raw[i]) ? raw[i] - mean : 0;
    return bandpassFilter(centered, 42.0, 7400.0, sr);
  }

  /* ---------------- Noise Profile & Spectral Subtraction ---------------- */
  function estimateNoiseProfile(rawAudio, name = "Kalibrasi Lingkungan") {
    const clean = preprocessAudio(rawAudio, SAMPLE_RATE);
    let sumSq = 0;
    for (let i = 0; i < clean.length; i++) sumSq += clean[i] * clean[i];
    const rms = Math.sqrt(sumSq / Math.max(1, clean.length) + EPS);
    const rmsDbfs = 20.0 * Math.log10(Math.max(rms, 1e-6));

    const nFrames = Math.max(1, Math.floor((clean.length - WIN_LEN) / HOP_LEN) + 1);
    const nBins = N_FFT / 2 + 1;
    const magBins = Array.from({ length: nBins }, () => []);
    const frameBuf = new Float32Array(WIN_LEN);
    const mag = new Float32Array(nBins);

    for (let t = 0; t < nFrames; t++) {
      const off = t * HOP_LEN;
      for (let i = 0; i < WIN_LEN; i++) frameBuf[i] = (clean[off + i] || 0) * HANN_WIN[i];
      fftReal512(frameBuf, mag);
      for (let k = 0; k < nBins; k++) magBins[k].push(mag[k]);
    }
    const magP75 = new Float32Array(nBins);
    for (let k = 0; k < nBins; k++) {
      const arr = magBins[k].sort((a, b) => a - b);
      magP75[k] = arr[Math.min(arr.length - 1, Math.floor(arr.length * 0.75))] || 0;
    }
    return { active: true, name, rms_dbfs: Number(rmsDbfs.toFixed(2)), magP75 };
  }

  /* ---------------- 74-Feature Physics-Informed DSP Extractor ---------------- */
  function extractFeaturesAndTelemetry(rawAudio, noiseProfile = null, silenceDbfs = -48.0) {
    const filtered = preprocessAudio(rawAudio, SAMPLE_RATE);
    const n = filtered.length;
    let sumSq = 0, peak = 0, clipped = 0;
    for (let i = 0; i < n; i++) {
      const a = Math.abs(rawAudio[i] || 0);
      if (a > peak) peak = a;
      if (a >= 0.985) clipped++;
      sumSq += filtered[i] * filtered[i];
    }
    const rmsRaw = Math.sqrt(sumSq / Math.max(1, n) + EPS);
    const rmsDbfs = 20.0 * Math.log10(Math.max(rmsRaw, 1e-6));
    const clippingPct = (clipped / Math.max(1, n)) * 100.0;

    // Gain-invariant normalization for pattern shape learning
    const normScale = 1.0 / Math.max(rmsRaw, 1e-4);
    const xNorm = new Float32Array(n);
    for (let i = 0; i < n; i++) xNorm[i] = filtered[i] * normScale;

    const nFrames = Math.max(1, Math.floor((Math.max(n, WIN_LEN) - WIN_LEN) / HOP_LEN) + 1);
    const nBins = N_FFT / 2 + 1;

    const frameRms = new Float32Array(nFrames);
    const frameRawRms = new Float32Array(nFrames);
    const frameZcr = new Float32Array(nFrames);
    const frameCentroid = new Float32Array(nFrames);
    const frameBw = new Float32Array(nFrames);
    const frameRolloff85 = new Float32Array(nFrames);
    const frameRolloff95 = new Float32Array(nFrames);
    const frameFlatness = new Float32Array(nFrames);
    const frameEntropy = new Float32Array(nFrames);
    const frameFlux = new Float32Array(Math.max(1, nFrames - 1));

    const meanPower = new Float64Array(nBins);
    const meanLogMel = new Float64Array(N_MELS);
    const mfccSeq = Array.from({ length: N_MFCC }, () => new Float32Array(nFrames));

    const frameBuf = new Float32Array(WIN_LEN);
    const mag = new Float32Array(nBins);
    const prevNormMag = new Float32Array(nBins);
    const logMelBuf = new Float32Array(N_MELS);
    const log2Bins = Math.log2(nBins);

    for (let t = 0; t < nFrames; t++) {
      const off = t * HOP_LEN;
      let fSumSq = 0, fRawSumSq = 0, zc = 0;
      for (let i = 0; i < WIN_LEN; i++) {
        const s = off + i < n ? xNorm[off + i] : 0;
        const srw = off + i < n ? filtered[off + i] : 0;
        frameBuf[i] = srw * HANN_WIN[i];
        fSumSq += s * s;
        fRawSumSq += srw * srw;
        if (i > 0) {
          const prevS = off + i - 1 < n ? xNorm[off + i - 1] : 0;
          if ((s >= 0 && prevS < 0) || (s < 0 && prevS >= 0)) zc++;
        }
      }
      frameRms[t] = Math.sqrt(fSumSq / WIN_LEN + EPS);
      frameRawRms[t] = Math.sqrt(fRawSumSq / WIN_LEN + EPS);
      frameZcr[t] = zc / (WIN_LEN - 1);

      fftReal512(frameBuf, mag);

      // Apply spectral subtraction if calibrated
      if (noiseProfile && noiseProfile.active && noiseProfile.magP75) {
        for (let k = 0; k < nBins; k++) {
          mag[k] = Math.max(mag[k] - 1.12 * noiseProfile.magP75[k], 0.08 * mag[k]);
        }
      }

      // Frame magnitude normalization (gain-invariant spectrum)
      let magNorm2 = EPS;
      for (let k = 0; k < nBins; k++) magNorm2 += mag[k] * mag[k];
      const magNorm = Math.sqrt(magNorm2);

      let pSum = EPS, cNum = 0, logSum = 0;
      for (let k = 0; k < nBins; k++) {
        const mn = mag[k] / magNorm;
        const p = mn * mn;
        meanPower[k] += p;
        pSum += p;
        cNum += FFT_FREQS[k] * p;
        logSum += Math.log(p + EPS);

        if (t > 0) {
          const d = mn - prevNormMag[k];
          if (d > 0) frameFlux[t - 1] += d * d;
        }
        prevNormMag[k] = mn;
      }
      if (t > 0) frameFlux[t - 1] = Math.sqrt(frameFlux[t - 1]);

      const cent = cNum / pSum;
      frameCentroid[t] = cent;

      let bwNum = 0, ent = 0, cum = 0, r85 = 7500, r95 = 7500, got85 = false, got95 = false;
      for (let k = 0; k < nBins; k++) {
        const mn = prevNormMag[k];
        const prob = (mn * mn) / pSum;
        const df = FFT_FREQS[k] - cent;
        bwNum += df * df * prob;
        ent -= prob * Math.log2(prob + EPS);
        cum += prob;
        if (!got85 && cum >= 0.85) { r85 = FFT_FREQS[k]; got85 = true; }
        if (!got95 && cum >= 0.95) { r95 = FFT_FREQS[k]; got95 = true; }
      }
      frameBw[t] = Math.sqrt(bwNum + EPS);
      frameRolloff85[t] = r85;
      frameRolloff95[t] = r95;
      frameEntropy[t] = ent / log2Bins;
      frameFlatness[t] = Math.exp(logSum / nBins) / (pSum / nBins + EPS);

      // Mel energies & MFCCs
      for (let m = 0; m < N_MELS; m++) {
        const fbRow = MEL_FB[m];
        let e = EPS;
        for (let k = 0; k < nBins; k++) {
          const w = fbRow[k];
          if (w > 0) e += w * prevNormMag[k] * prevNormMag[k];
        }
        const lm = Math.log10(e);
        logMelBuf[m] = lm;
        meanLogMel[m] += lm;
      }
      for (let c = 0; c < N_MFCC; c++) {
        const dRow = DCT_MAT[c];
        let s = 0;
        for (let m = 0; m < N_MELS; m++) s += dRow[m] * logMelBuf[m];
        mfccSeq[c][t] = s;
      }
    }

    for (let k = 0; k < nBins; k++) meanPower[k] /= nFrames;
    for (let m = 0; m < N_MELS; m++) meanLogMel[m] /= nFrames;

    // SNR & Silence Gate
    const sortedRawRms = Array.from(frameRawRms).sort((a, b) => a - b);
    const quietFloor = sortedRawRms[Math.floor(sortedRawRms.length * 0.1)] || 1e-6;
    const noiseDbfs = noiseProfile && noiseProfile.active ? noiseProfile.rms_dbfs : 20.0 * Math.log10(Math.max(quietFloor, 1e-6));
    const snrDb = Math.max(0.0, rmsDbfs - noiseDbfs);
    const effThresh = noiseProfile && noiseProfile.active ? Math.max(silenceDbfs, noiseProfile.rms_dbfs + 3.0) : silenceDbfs;
    const isSilent = rmsDbfs < effThresh;
    const qualityGrade = isSilent
      ? "Hening / Tidak Ada Aliran"
      : clippingPct > 2.0
        ? "Terlalu Keras (Clipping — Jauhkan Mikrofon)"
        : snrDb >= 12.0 || rmsDbfs >= -28.0
          ? "Sangat Baik"
          : rmsDbfs >= -38.0
            ? "Baik"
            : "Lemah (Dekatkan Mikrofon ke Pipa PVC)";

    // MFCC mean, std, and Delta-MFCC std
    const mfccMeans = new Float32Array(N_MFCC);
    const mfccStds = new Float32Array(N_MFCC);
    const dmfccStds = new Float32Array(10);
    for (let c = 0; c < N_MFCC; c++) {
      const [mu, sd] = meanStd(mfccSeq[c]);
      mfccMeans[c] = mu;
      mfccStds[c] = sd;
      if (c < 10) {
        const d = new Float32Array(nFrames);
        for (let t = 0; t < nFrames; t++) {
          const tPrev = Math.max(0, t - 2);
          const tNext = Math.min(nFrames - 1, t + 2);
          d[t] = (mfccSeq[c][tNext] - mfccSeq[c][tPrev]) / 4.0;
        }
        dmfccStds[c] = meanStd(d)[1];
      }
    }

    // 8 Hydro-Acoustic Sub-Bands
    let totalPower = EPS;
    for (let k = 0; k < nBins; k++) totalPower += meanPower[k];
    const subbandRatios = [];
    const subbandObjects = [];
    for (const [key, lo, hi, desc] of HYDRO_SUBBANDS) {
      let s = 0;
      for (let k = 0; k < nBins; k++) {
        if (FFT_FREQS[k] >= lo && FFT_FREQS[k] < hi) s += meanPower[k];
      }
      const r = s / totalPower;
      subbandRatios.push(r);
      subbandObjects.push({ key, label: desc.split("(")[0].trim(), range: `${lo}-${hi} Hz`, energy: Number(r.toFixed(4)) });
    }

    // Hydro-acoustic frequency ratios (dB)
    const bandPow = (lo, hi) => {
      let s = EPS;
      for (let k = 0; k < nBins; k++) if (FFT_FREQS[k] >= lo && FFT_FREQS[k] < hi) s += meanPower[k];
      return s;
    };
    const lfHf = 10.0 * Math.log10(bandPow(40, 400) / bandPow(1500, 7501));
    const midHigh = 10.0 * Math.log10(bandPow(300, 1500) / bandPow(2000, 7501));
    const lowMid = 10.0 * Math.log10(bandPow(40, 300) / bandPow(300, 1500));

    // Tonality Peak Ratio (80 - 2000 Hz)
    const resVals = [];
    for (let k = 0; k < nBins; k++) if (FFT_FREQS[k] >= 80 && FFT_FREQS[k] <= 2000) resVals.push(meanPower[k]);
    resVals.sort((a, b) => a - b);
    const tonalityDb = resVals.length
      ? 10.0 * Math.log10((resVals[resVals.length - 1] + EPS) / (resVals[Math.floor(resVals.length / 2)] + EPS))
      : 0.0;

    // Spectral summary stats
    const [centMean, centStd] = meanStd(frameCentroid);
    const [bwMean] = meanStd(frameBw);
    const [r85Mean] = meanStd(frameRolloff85);
    const [r95Mean] = meanStd(frameRolloff95);
    const [flatMean] = meanStd(frameFlatness);
    const [entMean] = meanStd(frameEntropy);
    const [fluxMean, fluxStd] = meanStd(frameFlux);

    // Time-domain & Envelope Modulation Spectrum (envSr = 100 Hz)
    const [rmsMean, rmsStd] = meanStd(frameRms);
    const rmsCv = rmsStd / Math.max(rmsMean, EPS);
    let maxAbsNorm = 0;
    for (let i = 0; i < n; i++) { const a = Math.abs(xNorm[i]); if (a > maxAbsNorm) maxAbsNorm = a; }
    const crestFactor = maxAbsNorm; // since RMS(xNorm) ≈ 1
    let m4 = 0;
    for (let t = 0; t < nFrames; t++) { const d = frameRms[t] - rmsMean; m4 += d * d * d * d; }
    const envKurt = rmsStd > 1e-6 ? m4 / (nFrames * Math.pow(rmsStd, 4)) - 3.0 : 0.0;
    const [zcrMean, zcrStd] = meanStd(frameZcr);

    // Envelope Modulation Spectrum via DFT on centered envelope (nFrames ~ 150)
    const envSr = SAMPLE_RATE / HOP_LEN; // 100 Hz
    const envC = new Float32Array(nFrames);
    for (let t = 0; t < nFrames; t++) envC[t] = (frameRms[t] - rmsMean) * (0.5 - 0.5 * Math.cos((2 * Math.PI * t) / Math.max(1, nFrames - 1)));
    const maxK = Math.min(Math.floor(nFrames / 2), Math.ceil((26.0 * nFrames) / envSr));
    const modPow = new Float32Array(maxK + 1);
    let modTotal = EPS;
    for (let k = 1; k <= maxK; k++) {
      let re = 0, im = 0;
      const w = (2.0 * Math.PI * k) / nFrames;
      for (let t = 0; t < nFrames; t++) {
        re += envC[t] * Math.cos(w * t);
        im -= envC[t] * Math.sin(w * t);
      }
      modPow[k] = re * re + im * im;
      const freq = (k * envSr) / nFrames;
      if (freq >= 0.3) modTotal += modPow[k];
    }
    const modRatios = MOD_BANDS.map(([, lo, hi]) => {
      let s = 0;
      for (let k = 1; k <= maxK; k++) {
        const freq = (k * envSr) / nFrames;
        if (freq >= lo && freq < hi) s += modPow[k];
      }
      return s / modTotal;
    });

    // Gurgling Autocorrelation Periodicity (lags 0.15s - 1.20s -> 15..120 frames)
    let gurglePeriodicity = 0;
    if (nFrames >= 30) {
      let ac0 = EPS;
      for (let t = 0; t < nFrames; t++) ac0 += (frameRms[t] - rmsMean) * (frameRms[t] - rmsMean);
      const lagMin = Math.max(1, Math.floor(0.15 * envSr));
      const lagMax = Math.min(nFrames - 5, Math.floor(1.2 * envSr));
      for (let lag = lagMin; lag <= lagMax; lag++) {
        let s = 0;
        for (let t = 0; t < nFrames - lag; t++) s += (frameRms[t] - rmsMean) * (frameRms[t + lag] - rmsMean);
        const r = s / ac0;
        if (r > gurglePeriodicity) gurglePeriodicity = r;
      }
    }

    // Intermittency Index
    let quietCount = 0;
    for (let t = 0; t < nFrames; t++) if (frameRms[t] < 0.45 * rmsMean) quietCount++;
    const intermittency = quietCount / nFrames;

    // Assemble ordered 74-element feature vector
    const feats = new Float64Array(FEATURE_NAMES.length);
    let idx = 0;
    for (let i = 0; i < N_MFCC; i++) feats[idx++] = mfccMeans[i];
    for (let i = 0; i < N_MFCC; i++) feats[idx++] = mfccStds[i];
    for (let i = 0; i < 10; i++) feats[idx++] = dmfccStds[i];
    for (let i = 0; i < subbandRatios.length; i++) feats[idx++] = subbandRatios[i];
    const tail = [
      lfHf, midHigh, lowMid,
      centMean, centStd, bwMean, r85Mean, r95Mean, flatMean, entMean, fluxMean, fluxStd, tonalityDb,
      rmsMean, rmsStd, rmsCv, crestFactor, envKurt, zcrMean, zcrStd,
      modRatios[0], modRatios[1], modRatios[2], modRatios[3], gurglePeriodicity, intermittency,
    ];
    for (const v of tail) feats[idx++] = Number.isFinite(v) ? v : 0;

    // Visual telemetry
    const wf = [];
    for (let i = 0; i < 128; i++) {
      const p = Math.min(n - 1, Math.floor((i * (n - 1)) / 127));
      wf.push(Number((filtered[p] || 0).toFixed(4)));
    }
    let melMin = Infinity, melMax = -Infinity;
    for (let m = 0; m < N_MELS; m++) {
      if (meanLogMel[m] < melMin) melMin = meanLogMel[m];
      if (meanLogMel[m] > melMax) melMax = meanLogMel[m];
    }
    const melCol = [];
    for (let m = 0; m < N_MELS; m++) {
      melCol.push(Number(clamp01((meanLogMel[m] - melMin) / Math.max(melMax - melMin, 1e-4)).toFixed(3)));
    }

    // Calibrated physics-grounded Gurgling & Vortex indices
    const lfShare = subbandRatios[0] + subbandRatios[1] + subbandRatios[2];
    const depthFactor = clamp01((rmsCv - 0.06) / 0.42);
    const lfFactor = clamp01(lfShare / 0.45);
    const gurgleRaw = (modRatios[0] + modRatios[1]) * 0.75 + Math.max(0, gurglePeriodicity) * 0.45 + intermittency * 0.65;
    const gurgleScore = clamp01(gurgleRaw * (0.25 + 0.75 * depthFactor) * (0.15 + 0.85 * lfFactor));
    const vortexDepth = Math.max(0.15, clamp01((rmsCv - 0.05) / 0.25));
    const vortexScore = clamp01(((subbandRatios[3] + subbandRatios[4]) * 1.45 + modRatios[2] * 0.65) * vortexDepth);

    const telemetry = {
      signal_quality: {
        rms: Number(rmsRaw.toFixed(6)),
        rms_dbfs: Number(rmsDbfs.toFixed(2)),
        peak: Number(peak.toFixed(4)),
        clipping_pct: Number(clippingPct.toFixed(2)),
        snr_db: Number(snrDb.toFixed(2)),
        is_silent: isSilent,
        quality_grade: qualityGrade,
      },
      subbands: subbandObjects,
      mel_column: melCol,
      waveform: wf,
      physics: {
        spectral_centroid_hz: Number(centMean.toFixed(1)),
        spectral_rolloff_hz: Number(r85Mean.toFixed(1)),
        lf_hf_ratio_db: Number(lfHf.toFixed(2)),
        mid_high_ratio_db: Number(midHigh.toFixed(2)),
        spectral_flux: Number(fluxMean.toFixed(4)),
        spectral_entropy: Number(entMean.toFixed(3)),
        rms_cv: Number(rmsCv.toFixed(3)),
        crest_factor: Number(crestFactor.toFixed(2)),
        gurgle_periodicity: Number(gurglePeriodicity.toFixed(3)),
        intermittency_pct: Number((intermittency * 100).toFixed(1)),
        gurgle_index_pct: Number((gurgleScore * 100).toFixed(1)),
        vortex_index_pct: Number((vortexScore * 100).toFixed(1)),
        mod_low_hz_pct: Number(((modRatios[0] + modRatios[1]) * 100).toFixed(1)),
        tonality_db: Number(tonalityDb.toFixed(2)),
      },
    };
    return { feats, telemetry };
  }

  function meanStd(arr) {
    const n = arr.length;
    if (!n) return [0, 0];
    let s = 0;
    for (let i = 0; i < n; i++) s += arr[i];
    const mu = s / n;
    let v = 0;
    for (let i = 0; i < n; i++) { const d = arr[i] - mu; v += d * d; }
    return [mu, Math.sqrt(v / n)];
  }

  function clamp01(v) { return Math.max(0, Math.min(1, v)); }

  function sliceAudioWindows(audio, windowSec = 1.5, hopSec = 0.4) {
    const winN = Math.round(windowSec * SAMPLE_RATE);
    const hopN = Math.max(1, Math.round(hopSec * SAMPLE_RATE));
    if (audio.length <= winN) {
      const out = new Float32Array(winN);
      for (let i = 0; i < winN; i++) out[i] = audio[i % Math.max(1, audio.length)] || 0;
      return [out];
    }
    const wins = [];
    for (let pos = 0; pos + winN <= audio.length; pos += hopN) {
      wins.push(audio.subarray(pos, pos + winN));
    }
    return wins;
  }

  /* ---------------- Physics-Based PVC Pipe Water Flow Synthesizer ---------------- */
  function makePinkNoise(n, rng) {
    // Paul Kellet's high-accuracy pinking filter (blazing fast O(N)!)
    const out = new Float32Array(n);
    let b0 = 0, b1 = 0, b2 = 0, b3 = 0, b4 = 0, b5 = 0, b6 = 0;
    let sumSq = EPS;
    for (let i = 0; i < n; i++) {
      const w = rng.randn();
      b0 = 0.99886 * b0 + w * 0.0555179;
      b1 = 0.99332 * b1 + w * 0.0750759;
      b2 = 0.96900 * b2 + w * 0.1538520;
      b3 = 0.86650 * b3 + w * 0.3104856;
      b4 = 0.55000 * b4 + w * 0.5329522;
      b5 = -0.7616 * b5 - w * 0.0168980;
      const p = b0 + b1 + b2 + b3 + b4 + b5 + b6 + w * 0.5362;
      b6 = w * 0.115926;
      out[i] = p;
      sumSq += p * p;
    }
    const scale = 1.0 / Math.sqrt(sumSq / n);
    for (let i = 0; i < n; i++) out[i] *= scale;
    return out;
  }

  function addPvcAcoustics(sig, pipeResHz, rng) {
    const n = sig.length;
    const res1 = resonantBand(sig, pipeResHz, 3.5);
    const ambient = bandpassFilter(makePinkNoise(n, rng), 55, 850);
    const ambLvl = rng.uniform(0.015, 0.045);
    const out = new Float32Array(n);
    let pk = EPS;
    for (let i = 0; i < n; i++) {
      const v = sig[i] + 0.14 * res1[i] + ambLvl * ambient[i];
      out[i] = v;
      if (Math.abs(v) > pk) pk = Math.abs(v);
    }
    const targetPk = rng.uniform(0.48, 0.86);
    const sc = targetPk / pk;
    for (let i = 0; i < n; i++) out[i] *= sc;
    return out;
  }

  function synthesizeFlow(condition, durationSec = 4.0, seed = null) {
    const rng = createRng(seed == null ? Math.floor(Math.random() * 1e9) : seed);
    const n = Math.round(durationSec * SAMPLE_RATE);
    const pipeResHz = rng.uniform(165, 285);

    if (condition === "lancar") {
      const white = new Float32Array(n);
      for (let i = 0; i < n; i++) white[i] = rng.randn();
      const pink = makePinkNoise(n, rng);
      const rushHi = bandpassFilter(white, rng.uniform(1400, 2100), rng.uniform(5200, 6800));
      const rushMid = bandpassFilter(pink, rng.uniform(550, 900), rng.uniform(2200, 3200));
      const bed = bandpassFilter(pink, 140, 480);

      const fMod = rng.uniform(0.4, 1.3);
      const ph0 = rng.uniform(0, 6.28);
      const aMod = rng.uniform(0.05, 0.12);
      const wHi = rng.uniform(0.58, 0.78), wMid = rng.uniform(0.4, 0.58), wBed = rng.uniform(0.08, 0.15);
      const sig = new Float32Array(n);
      for (let i = 0; i < n; i++) {
        const env = 1.0 + aMod * Math.sin((2.0 * Math.PI * fMod * i) / SAMPLE_RATE + ph0);
        sig[i] = env * (wHi * rushHi[i] + wMid * rushMid[i] + wBed * bed[i]);
      }
      return addPvcAcoustics(sig, pipeResHz, rng);
    }

    if (condition === "tersumbat_sebagian") {
      const white = new Float32Array(n);
      for (let i = 0; i < n; i++) white[i] = rng.randn();
      const pink = makePinkNoise(n, rng);
      const rushHi = bandpassFilter(white, 2100, 5600);
      const vCenter = rng.uniform(540, 1180);
      const vBand = bandpassFilter(pink, vCenter * 0.62, vCenter * 1.48);
      const vTone = resonantBand(pink, vCenter, rng.uniform(3.5, 6.0));
      const lowBack = bandpassFilter(pink, 120, 420);

      // Impulsive splashes against partial debris
      const splash = new Float32Array(n);
      const nSplashes = Math.floor(durationSec * rng.uniform(7, 13));
      for (let s = 0; s < nSplashes; s++) {
        const start = rng.int(0, Math.max(1, n - Math.floor(0.09 * SAMPLE_RATE)));
        const dur = Math.floor(rng.uniform(0.025, 0.08) * SAMPLE_RATE);
        const fSp = rng.uniform(780, 2500);
        const tau = rng.uniform(0.012, 0.03);
        const amp = rng.uniform(0.4, 0.95);
        for (let k = 0; k < dur && start + k < n; k++) {
          const tt = k / SAMPLE_RATE;
          splash[start + k] += amp * Math.exp(-tt / tau) * (0.65 * Math.sin(2 * Math.PI * fSp * tt) + 0.65 * rng.randn());
        }
      }
      const splashFilt = bandpassFilter(splash, 480, 3300);

      const eddyF = rng.uniform(4.2, 10.2);
      const ph1 = rng.uniform(0, 6.28), ph2 = rng.uniform(0, 6.28);
      const aEddy = rng.uniform(0.28, 0.44);
      const wHi = rng.uniform(0.22, 0.34), wV = rng.uniform(0.65, 0.85), wT = rng.uniform(0.26, 0.42), wL = rng.uniform(0.25, 0.40), wSp = rng.uniform(0.48, 0.78);
      const sig = new Float32Array(n);
      for (let i = 0; i < n; i++) {
        const t = i / SAMPLE_RATE;
        const env = Math.max(0.35, 1.0 + aEddy * Math.sin(2 * Math.PI * eddyF * t + ph1) + 0.22 * Math.sin(2 * Math.PI * eddyF * 0.47 * t + ph2));
        sig[i] = env * (wHi * rushHi[i] + wV * vBand[i] + wT * vTone[i] + wL * lowBack[i]) + wSp * splashFilt[i];
      }
      return addPvcAcoustics(sig, pipeResHz, rng);
    }

    if (condition === "tersumbat_berat") {
      const pink = makePinkNoise(n, rng);
      const white = new Float32Array(n);
      for (let i = 0; i < n; i++) white[i] = rng.randn();
      const cavF0 = rng.uniform(95, 225);
      const cavLow = bandpassFilter(pink, 55, 350);
      const cavRes = resonantBand(pink, cavF0, rng.uniform(4.5, 7.5));
      const mufMid = bandpassFilter(pink, 320, 1050);
      const weakHi = bandpassFilter(white, 1700, 4000);

      // Minnaert rising-pitch gurgling bubbles ("glug-glug")
      const gurgle = new Float32Array(n);
      const gulpRate = rng.uniform(1.8, 4.0);
      let cursor = Math.floor(rng.uniform(0.05, 0.22) * SAMPLE_RATE);
      while (cursor < n - Math.floor(0.14 * SAMPLE_RATE)) {
        const dur = Math.floor(rng.uniform(0.075, 0.15) * SAMPLE_RATE);
        const fStart = rng.uniform(115, 255);
        const fEnd = fStart * rng.uniform(1.45, 2.3);
        const tau = rng.uniform(0.035, 0.07);
        const amp = rng.uniform(0.8, 1.35);
        const durSec = dur / SAMPLE_RATE;
        for (let k = 0; k < dur && cursor + k < n; k++) {
          const tt = k / SAMPLE_RATE;
          const phase = 2 * Math.PI * (fStart * tt + 0.5 * (fEnd - fStart) * (tt * tt) / Math.max(durSec, 1e-3));
          const envB = Math.sin((Math.PI * tt) / Math.max(durSec, 1e-3)) * Math.exp(-tt / tau);
          gurgle[cursor + k] += amp * envB * (Math.sin(phase) + 0.35 * Math.sin(2 * phase));
        }
        cursor += Math.max(Math.floor(0.11 * SAMPLE_RATE), Math.floor((1.0 / gulpRate) * rng.uniform(0.62, 1.35) * SAMPLE_RATE));
      }

      const surgeHz = rng.uniform(0.9, 2.4);
      const ph0 = rng.uniform(0, 6.28);
      const wCL = rng.uniform(0.85, 1.15), wCR = rng.uniform(0.45, 0.72), wM = rng.uniform(0.16, 0.30), wH = rng.uniform(0.04, 0.10), wG = rng.uniform(0.88, 1.28);
      const sig = new Float32Array(n);
      for (let i = 0; i < n; i++) {
        const sw = 0.5 + 0.5 * Math.sin((2 * Math.PI * surgeHz * i) / SAMPLE_RATE + ph0);
        const choke = 0.14 + 0.86 * Math.pow(sw, 2.2);
        sig[i] = choke * (wCL * cavLow[i] + wCR * cavRes[i] + wM * mufMid[i] + wH * weakHi[i]) + wG * gurgle[i];
      }
      return addPvcAcoustics(sig, pipeResHz, rng);
    }

    throw new Error(`Unknown condition: ${condition}`);
  }

  function synthesizeProgressiveScenario(stageSec = 6.0, seed = 2026) {
    const s0 = synthesizeFlow("lancar", stageSec, seed);
    const s1 = synthesizeFlow("tersumbat_sebagian", stageSec, seed + 1);
    const s2 = synthesizeFlow("tersumbat_berat", stageSec, seed + 2);
    const fadeN = Math.floor(0.8 * SAMPLE_RATE);
    const totalLen = s0.length + s1.length + s2.length - 2 * fadeN;
    const out = new Float32Array(totalLen);
    let p = 0;
    for (let i = 0; i < s0.length - fadeN; i++) out[p++] = s0[i];
    for (let i = 0; i < fadeN; i++) {
      const k = i / fadeN;
      out[p++] = s0[s0.length - fadeN + i] * (1 - k) + s1[i] * k;
    }
    for (let i = fadeN; i < s1.length - fadeN; i++) out[p++] = s1[i];
    for (let i = 0; i < fadeN; i++) {
      const k = i / fadeN;
      out[p++] = s1[s1.length - fadeN + i] * (1 - k) + s2[i] * k;
    }
    for (let i = fadeN; i < s2.length; i++) out[p++] = s2[i];
    return out;
  }

  /* ---------------- Physics-Preserving Acoustic Augmentation ---------------- */
  function augmentWindow(win, nVariants, rng) {
    const n = win.length;
    let sumSq = EPS;
    for (let i = 0; i < n; i++) sumSq += win[i] * win[i];
    const sigRms = Math.sqrt(sumSq / n);
    const variants = [];
    for (let v = 0; v < nVariants; v++) {
      const shift = rng.int(0, n);
      const snrDb = rng.uniform(13, 25);
      const noiseRms = sigRms / Math.pow(10, snrDb / 20);
      const gain = Math.pow(10, rng.uniform(-5.5, 5.5) / 20);
      const pink = makePinkNoise(n, rng);
      const out = new Float32Array(n);
      for (let i = 0; i < n; i++) {
        const val = (win[(i + shift) % n] + pink[i] * noiseRms) * gain;
        out[i] = Math.max(-1, Math.min(1, val));
      }
      variants.push(out);
    }
    return variants;
  }

  /* ============================================================================
   * 4-Model Meta-Ensemble ML Core (Pure JS: RF + ExtraTrees + Deep MLP + Softmax/OOD)
   * ============================================================================ */
  function softmax3(z0, z1, z2) {
    const m = Math.max(z0, z1, z2);
    const e0 = Math.exp(Math.max(-40, z0 - m));
    const e1 = Math.exp(Math.max(-40, z1 - m));
    const e2 = Math.exp(Math.max(-40, z2 - m));
    const s = e0 + e1 + e2 + EPS;
    return [e0 / s, e1 / s, e2 / s];
  }

  function fitScaler(X) {
    const n = X.length, d = X[0].length;
    const mean = new Float64Array(d);
    const std = new Float64Array(d);
    for (let j = 0; j < d; j++) {
      let s = 0;
      for (let i = 0; i < n; i++) s += X[i][j];
      mean[j] = s / n;
      let v = 0;
      for (let i = 0; i < n; i++) { const diff = X[i][j] - mean[j]; v += diff * diff; }
      std[j] = Math.sqrt(v / n) > 1e-6 ? Math.sqrt(v / n) : 1.0;
    }
    return {
      mean,
      std,
      transformRow(row) {
        const out = new Float64Array(d);
        for (let j = 0; j < d; j++) out[j] = Math.max(-8, Math.min(8, (row[j] - mean[j]) / std[j]));
        return out;
      },
      transform(mat) { return mat.map((r) => this.transformRow(r)); },
    };
  }

  /* --- Model 1 & 2: CART Decision Tree (powers RF, ExtraTrees, TinyML C++ Export) --- */
  function trainCartTree(X, y, opts) {
    const { maxDepth = 8, minLeaf = 2, maxFeatures = null, randomized = false, nThresh = 8, seed = 42 } = opts;
    const rng = createRng(seed);
    const n = X.length, d = X[0].length;
    const kFeat = maxFeatures || d;
    const countsAll = [0, 0, 0];
    for (let i = 0; i < n; i++) countsAll[y[i]]++;
    const cw = countsAll.map((c) => n / Math.max(3 * c, 1));
    const importances = new Float64Array(d);

    function grow(indices, depth) {
      const cnt = [0, 0, 0];
      for (const idx of indices) cnt[y[idx]] += cw[y[idx]];
      const tot = cnt[0] + cnt[1] + cnt[2] + EPS;
      const probs = [cnt[0] / tot, cnt[1] / tot, cnt[2] / tot];
      if (depth >= maxDepth || indices.length < 2 * minLeaf || Math.max(...probs) >= 0.998) {
        return { isLeaf: true, probs };
      }
      const pGini = 1.0 - (probs[0] * probs[0] + probs[1] * probs[1] + probs[2] * probs[2]);

      // Sample feature subset
      const featPool = [];
      if (kFeat >= d) {
        for (let j = 0; j < d; j++) featPool.push(j);
      } else {
        const used = new Set();
        while (featPool.length < kFeat) {
          const f = rng.int(0, d);
          if (!used.has(f)) { used.add(f); featPool.push(f); }
        }
      }

      let bestGain = 1e-7, bestF = -1, bestTh = 0;
      for (const f of featPool) {
        let lo = Infinity, hi = -Infinity;
        for (const idx of indices) {
          const v = X[idx][f];
          if (v < lo) lo = v;
          if (v > hi) hi = v;
        }
        if (hi - lo < 1e-9) continue;

        const thresholds = [];
        if (randomized) {
          for (let t = 0; t < 4; t++) thresholds.push(rng.uniform(lo, hi));
        } else {
          for (let t = 1; t <= nThresh; t++) thresholds.push(lo + ((hi - lo) * t) / (nThresh + 1));
        }

        for (const th of thresholds) {
          let l0 = 0, l1 = 0, l2 = 0, nL = 0;
          for (const idx of indices) {
            if (X[idx][f] <= th) {
              nL++;
              const c = y[idx];
              if (c === 0) l0 += cw[0];
              else if (c === 1) l1 += cw[1];
              else l2 += cw[2];
            }
          }
          const nR = indices.length - nL;
          if (nL < minLeaf || nR < minLeaf) continue;
          const r0 = cnt[0] - l0, r1 = cnt[1] - l1, r2 = cnt[2] - l2;
          const wL = l0 + l1 + l2 + EPS, wR = r0 + r1 + r2 + EPS;
          const gL = 1.0 - ((l0 * l0 + l1 * l1 + l2 * l2) / (wL * wL));
          const gR = 1.0 - ((r0 * r0 + r1 * r1 + r2 * r2) / (wR * wR));
          const gain = tot * (pGini - (wL * gL + wR * gR) / tot);
          if (gain > bestGain) { bestGain = gain; bestF = f; bestTh = th; }
        }
      }

      if (bestF < 0) return { isLeaf: true, probs };
      importances[bestF] += bestGain;
      const leftIdx = [], rightIdx = [];
      for (const idx of indices) {
        if (X[idx][bestF] <= bestTh) leftIdx.push(idx);
        else rightIdx.push(idx);
      }
      return {
        isLeaf: false,
        probs,
        feature: bestF,
        threshold: bestTh,
        left: grow(leftIdx, depth + 1),
        right: grow(rightIdx, depth + 1),
      };
    }

    const allIdx = Array.from({ length: n }, (_, i) => i);
    const root = grow(allIdx, 0);
    let impSum = EPS;
    for (let j = 0; j < d; j++) impSum += importances[j];
    for (let j = 0; j < d; j++) importances[j] /= impSum;

    return {
      root,
      importances,
      predictRow(row) {
        let node = root;
        while (!node.isLeaf) node = row[node.feature] <= node.threshold ? node.left : node.right;
        return node.probs;
      },
    };
  }

  function trainForest(X, y, nTrees, randomized, bootstrap, seed) {
    const rng = createRng(seed);
    const n = X.length, d = X[0].length;
    const maxF = Math.max(5, Math.round(Math.sqrt(d) * 1.3));
    const trees = [];
    const imp = new Float64Array(d);
    for (let t = 0; t < nTrees; t++) {
      let Xb = X, yb = y;
      if (bootstrap) {
        Xb = new Array(n); yb = new Int32Array(n);
        for (let i = 0; i < n; i++) { const k = rng.int(0, n); Xb[i] = X[k]; yb[i] = y[k]; }
      }
      const tree = trainCartTree(Xb, yb, { maxDepth: 8, minLeaf: 1, maxFeatures: maxF, randomized, nThresh: 6, seed: seed + t * 37 });
      trees.push(tree);
      for (let j = 0; j < d; j++) imp[j] += tree.importances[j];
    }
    let s = EPS;
    for (let j = 0; j < d; j++) s += imp[j];
    for (let j = 0; j < d; j++) imp[j] /= s;

    return {
      importances: imp,
      predictProba(Xmat) {
        return Xmat.map((row) => {
          let p0 = 0, p1 = 0, p2 = 0;
          for (const tr of trees) {
            const p = tr.predictRow(row);
            p0 += p[0]; p1 += p[1]; p2 += p[2];
          }
          return [p0 / trees.length, p1 / trees.length, p2 / trees.length];
        });
      },
    };
  }

  /* --- Model 3: Deep 2-Hidden-Layer MLP Neural Network (Adam + Cosine LR) --- */
  function trainDeepMLP(X, y, seed = 104) {
    const rng = createRng(seed);
    const scaler = fitScaler(X);
    const Xs = scaler.transform(X);
    const n = Xs.length, d = Xs[0].length;
    const h1 = 56, h2 = 28, cOut = 3;

    const initW = (rows, cols) => {
      const sc = Math.sqrt(2.0 / rows);
      const w = new Float64Array(rows * cols);
      for (let i = 0; i < w.length; i++) w[i] = rng.randn() * sc;
      return w;
    };
    const W1 = initW(d, h1), b1 = new Float64Array(h1);
    const W2 = initW(h1, h2), b2 = new Float64Array(h2);
    const W3 = initW(h2, cOut), b3 = new Float64Array(cOut);

    const params = [W1, b1, W2, b2, W3, b3];
    const mArr = params.map((p) => new Float64Array(p.length));
    const vArr = params.map((p) => new Float64Array(p.length));
    const gArr = params.map((p) => new Float64Array(p.length));

    const epochs = 40;
    const bs = Math.min(48, n);
    const baseLr = 0.0045;
    const wd = 0.0015;
    let step = 0;

    const a1 = new Float64Array(h1), z1 = new Float64Array(h1);
    const a2 = new Float64Array(h2), z2 = new Float64Array(h2);
    const da2 = new Float64Array(h2), da1 = new Float64Array(h1);
    const order = Array.from({ length: n }, (_, i) => i);

    for (let ep = 0; ep < epochs; ep++) {
      // Fisher-Yates shuffle
      for (let i = n - 1; i > 0; i--) {
        const j = rng.int(0, i + 1);
        const tmp = order[i]; order[i] = order[j]; order[j] = tmp;
      }
      const lr = baseLr * (0.08 + 0.92 * 0.5 * (1 + Math.cos((Math.PI * ep) / epochs)));

      for (let start = 0; start < n; start += bs) {
        const end = Math.min(n, start + bs);
        const blen = end - start;
        for (const g of gArr) g.fill(0);

        for (let bi = start; bi < end; bi++) {
          const idx = order[bi];
          const x = Xs[idx];
          const cls = y[idx];

          // Forward
          for (let j = 0; j < h1; j++) {
            let s = b1[j];
            for (let i = 0; i < d; i++) s += x[i] * W1[i * h1 + j];
            z1[j] = s; a1[j] = s > 0 ? s : 0.05 * s;
          }
          for (let j = 0; j < h2; j++) {
            let s = b2[j];
            for (let i = 0; i < h1; i++) s += a1[i] * W2[i * h2 + j];
            z2[j] = s; a2[j] = s > 0 ? s : 0.05 * s;
          }
          let l0 = b3[0], l1 = b3[1], l2 = b3[2];
          for (let i = 0; i < h2; i++) {
            l0 += a2[i] * W3[i * 3];
            l1 += a2[i] * W3[i * 3 + 1];
            l2 += a2[i] * W3[i * 3 + 2];
          }
          const pr = softmax3(l0, l1, l2);
          // Label smoothing 0.03
          const dz3 = [
            (pr[0] - (cls === 0 ? 0.98 : 0.01)) / blen,
            (pr[1] - (cls === 1 ? 0.98 : 0.01)) / blen,
            (pr[2] - (cls === 2 ? 0.98 : 0.01)) / blen,
          ];

          // Backward Layer 3
          gArr[5][0] += dz3[0]; gArr[5][1] += dz3[1]; gArr[5][2] += dz3[2];
          for (let i = 0; i < h2; i++) {
            gArr[4][i * 3] += a2[i] * dz3[0];
            gArr[4][i * 3 + 1] += a2[i] * dz3[1];
            gArr[4][i * 3 + 2] += a2[i] * dz3[2];
            const dh = W3[i * 3] * dz3[0] + W3[i * 3 + 1] * dz3[1] + W3[i * 3 + 2] * dz3[2];
            da2[i] = z2[i] > 0 ? dh : 0.05 * dh;
          }
          // Backward Layer 2
          for (let j = 0; j < h2; j++) gArr[3][j] += da2[j];
          for (let i = 0; i < h1; i++) {
            let dh = 0;
            for (let j = 0; j < h2; j++) {
              gArr[2][i * h2 + j] += a1[i] * da2[j];
              dh += W2[i * h2 + j] * da2[j];
            }
            da1[i] = z1[i] > 0 ? dh : 0.05 * dh;
          }
          // Backward Layer 1
          for (let j = 0; j < h1; j++) gArr[1][j] += da1[j];
          for (let i = 0; i < d; i++) {
            const xi = x[i];
            for (let j = 0; j < h1; j++) gArr[0][i * h1 + j] += xi * da1[j];
          }
        }

        // AdamW update
        step++;
        const bc1 = 1 - Math.pow(0.9, step);
        const bc2 = 1 - Math.pow(0.999, step);
        for (let pIdx = 0; pIdx < params.length; pIdx++) {
          const P = params[pIdx], G = gArr[pIdx], M = mArr[pIdx], V = vArr[pIdx];
          const isWeight = pIdx % 2 === 0;
          for (let k = 0; k < P.length; k++) {
            const g = G[k] + (isWeight ? wd * P[k] : 0);
            M[k] = 0.9 * M[k] + 0.1 * g;
            V[k] = 0.999 * V[k] + 0.001 * g * g;
            P[k] -= (lr * (M[k] / bc1)) / (Math.sqrt(V[k] / bc2) + 1e-8);
          }
        }
      }
    }

    return {
      predictProba(Xmat) {
        return Xmat.map((row) => {
          const x = scaler.transformRow(row);
          for (let j = 0; j < h1; j++) {
            let s = b1[j];
            for (let i = 0; i < d; i++) s += x[i] * W1[i * h1 + j];
            a1[j] = s > 0 ? s : 0.05 * s;
          }
          for (let j = 0; j < h2; j++) {
            let s = b2[j];
            for (let i = 0; i < h1; i++) s += a1[i] * W2[i * h2 + j];
            a2[j] = s > 0 ? s : 0.05 * s;
          }
          let l0 = b3[0], l1 = b3[1], l2 = b3[2];
          for (let i = 0; i < h2; i++) {
            l0 += a2[i] * W3[i * 3];
            l1 += a2[i] * W3[i * 3 + 1];
            l2 += a2[i] * W3[i * 3 + 2];
          }
          return softmax3(l0, l1, l2);
        });
      },
    };
  }

  /* --- Model 4: L2-Regularized Multinomial Softmax + Shrinkage Mahalanobis OOD Guard --- */
  function trainSoftmaxAndOOD(X, y) {
    const scaler = fitScaler(X);
    const Xs = scaler.transform(X);
    const n = Xs.length, d = Xs[0].length;
    const W = new Float64Array(d * 3);
    const b = new Float64Array(3);
    const lr = 0.18, reg = 0.015;

    for (let it = 0; it < 160; it++) {
      const gW = new Float64Array(d * 3);
      const gb = new Float64Array(3);
      for (let i = 0; i < n; i++) {
        const x = Xs[i], cls = y[i];
        let l0 = b[0], l1 = b[1], l2 = b[2];
        for (let j = 0; j < d; j++) {
          l0 += x[j] * W[j * 3];
          l1 += x[j] * W[j * 3 + 1];
          l2 += x[j] * W[j * 3 + 2];
        }
        const pr = softmax3(l0, l1, l2);
        const d0 = (pr[0] - (cls === 0 ? 1 : 0)) / n;
        const d1 = (pr[1] - (cls === 1 ? 1 : 0)) / n;
        const d2 = (pr[2] - (cls === 2 ? 1 : 0)) / n;
        gb[0] += d0; gb[1] += d1; gb[2] += d2;
        for (let j = 0; j < d; j++) {
          gW[j * 3] += x[j] * d0;
          gW[j * 3 + 1] += x[j] * d1;
          gW[j * 3 + 2] += x[j] * d2;
        }
      }
      for (let k = 0; k < W.length; k++) W[k] -= lr * (gW[k] + reg * W[k]);
      for (let c = 0; c < 3; c++) b[c] -= lr * gb[c];
    }

    // Diagonal-shrinkage Mahalanobis OOD Guard
    const means = [new Float64Array(d), new Float64Array(d), new Float64Array(d)];
    const vars = [new Float64Array(d), new Float64Array(d), new Float64Array(d)];
    const cnts = [0, 0, 0];
    for (let i = 0; i < n; i++) {
      const c = y[i]; cnts[c]++;
      for (let j = 0; j < d; j++) means[c][j] += Xs[i][j];
    }
    for (let c = 0; c < 3; c++) {
      for (let j = 0; j < d; j++) means[c][j] /= Math.max(1, cnts[c]);
    }
    for (let i = 0; i < n; i++) {
      const c = y[i];
      for (let j = 0; j < d; j++) {
        const diff = Xs[i][j] - means[c][j];
        vars[c][j] += diff * diff;
      }
    }
    for (let c = 0; c < 3; c++) {
      for (let j = 0; j < d; j++) vars[c][j] = vars[c][j] / Math.max(1, cnts[c]) + 0.35;
    }

    const minDist = (row) => {
      const x = scaler.transformRow(row);
      let best = Infinity;
      for (let c = 0; c < 3; c++) {
        let s = 0;
        for (let j = 0; j < d; j++) {
          const df = x[j] - means[c][j];
          s += (df * df) / vars[c][j];
        }
        const dist = Math.sqrt(s / d);
        if (dist < best) best = dist;
      }
      return best;
    };
    const trainDists = X.map(minDist).sort((a, b) => a - b);
    const oodThresh = (trainDists[Math.floor(trainDists.length * 0.98)] || 2.0) * 1.55;

    return {
      predictProba(Xmat) {
        return Xmat.map((row) => {
          const x = scaler.transformRow(row);
          let l0 = b[0], l1 = b[1], l2 = b[2];
          for (let j = 0; j < d; j++) {
            l0 += x[j] * W[j * 3];
            l1 += x[j] * W[j * 3 + 1];
            l2 += x[j] * W[j * 3 + 2];
          }
          return softmax3(l0, l1, l2);
        });
      },
      checkOOD(row) {
        const dist = minDist(row);
        return {
          is_anomaly: dist > oodThresh,
          score: Number(((oodThresh - dist) / Math.max(oodThresh, 1e-4)).toFixed(3)),
        };
      },
    };
  }

  /* --- 2D PCA via Power Iteration on Standardized Covariance Matrix --- */
  function fitPCA2D(X) {
    const scaler = fitScaler(X);
    const Xs = scaler.transform(X);
    const n = Xs.length, d = Xs[0].length;
    const cov = new Float64Array(d * d);
    for (let i = 0; i < n; i++) {
      const x = Xs[i];
      for (let a = 0; a < d; a++) {
        const xa = x[a];
        for (let b = a; b < d; b++) cov[a * d + b] += xa * x[b];
      }
    }
    let trace = EPS;
    for (let a = 0; a < d; a++) {
      for (let b = a; b < d; b++) {
        const v = cov[a * d + b] / Math.max(1, n - 1);
        cov[a * d + b] = v;
        cov[b * d + a] = v;
      }
      trace += cov[a * d + a];
    }

    function powerVec(mat, ortho = null) {
      const v = new Float64Array(d);
      for (let i = 0; i < d; i++) v[i] = Math.sin(i * 1.7 + (ortho ? 2.3 : 0.4));
      let eig = 1;
      for (let it = 0; it < 45; it++) {
        const nv = new Float64Array(d);
        for (let a = 0; a < d; a++) {
          let s = 0;
          for (let b = 0; b < d; b++) s += mat[a * d + b] * v[b];
          nv[a] = s;
        }
        if (ortho) {
          let dot = 0;
          for (let i = 0; i < d; i++) dot += nv[i] * ortho[i];
          for (let i = 0; i < d; i++) nv[i] -= dot * ortho[i];
        }
        let norm = EPS;
        for (let i = 0; i < d; i++) norm += nv[i] * nv[i];
        eig = Math.sqrt(norm);
        for (let i = 0; i < d; i++) v[i] = nv[i] / eig;
      }
      return { vec: v, eig };
    }

    const p1 = powerVec(cov, null);
    const cov2 = Float64Array.from(cov);
    for (let a = 0; a < d; a++) {
      for (let b = 0; b < d; b++) cov2[a * d + b] -= p1.eig * p1.vec[a] * p1.vec[b];
    }
    const p2 = powerVec(cov2, p1.vec);

    const projectRow = (row) => {
      const x = scaler.transformRow(row);
      let c1 = 0, c2 = 0;
      for (let i = 0; i < d; i++) { c1 += x[i] * p1.vec[i]; c2 += x[i] * p2.vec[i]; }
      return { x: Number(c1.toFixed(3)), y: Number(c2.toFixed(3)) };
    };
    return {
      variance_explained: [Number((p1.eig / trace).toFixed(4)), Number((p2.eig / trace).toFixed(4))],
      projectRow,
    };
  }

  /* ---------------- Anti-Leakage StratifiedGroupKFold & Metrics ---------------- */
  function stratifiedGroupKFold(y, groups, nSplits) {
    const n = y.length;
    const foldOf = new Int32Array(n);
    for (let c = 0; c < 3; c++) {
      const grpCounts = new Map();
      for (let i = 0; i < n; i++) {
        if (y[i] === c) grpCounts.set(groups[i], (grpCounts.get(groups[i]) || 0) + 1);
      }
      const sorted = Array.from(grpCounts.entries()).sort((a, b) => b[1] - a[1] || a[0] - b[0]);
      const loads = new Array(nSplits).fill(0);
      for (const [g, sz] of sorted) {
        let bestF = 0;
        for (let f = 1; f < nSplits; f++) if (loads[f] < loads[bestF]) bestF = f;
        for (let i = 0; i < n; i++) if (groups[i] === g) foldOf[i] = bestF;
        loads[bestF] += sz;
      }
    }
    const splits = [];
    for (let f = 0; f < nSplits; f++) {
      const tr = [], va = [];
      for (let i = 0; i < n; i++) (foldOf[i] === f ? va : tr).push(i);
      if (tr.length && va.length) splits.push([tr, va]);
    }
    return splits;
  }

  function computeMetrics(yTrue, yPred) {
    const cm = [[0, 0, 0], [0, 0, 0], [0, 0, 0]];
    for (let i = 0; i < yTrue.length; i++) cm[yTrue[i]][yPred[i]]++;
    const acc = (cm[0][0] + cm[1][1] + cm[2][2]) / Math.max(1, yTrue.length);
    const ps = [], rs = [], f1s = [];
    for (let c = 0; c < 3; c++) {
      const tp = cm[c][c];
      const fp = cm[0][c] + cm[1][c] + cm[2][c] - tp;
      const fn = cm[c][0] + cm[c][1] + cm[c][2] - tp;
      const p = tp + fp > 0 ? tp / (tp + fp) : 0;
      const r = tp + fn > 0 ? tp / (tp + fn) : 0;
      ps.push(p); rs.push(r); f1s.push(p + r > 0 ? (2 * p * r) / (p + r) : 0);
    }
    return {
      accuracy: Number(acc.toFixed(4)),
      macro_f1: Number(((f1s[0] + f1s[1] + f1s[2]) / 3).toFixed(4)),
      macro_precision: Number(((ps[0] + ps[1] + ps[2]) / 3).toFixed(4)),
      macro_recall: Number(((rs[0] + rs[1] + rs[2]) / 3).toFixed(4)),
      confusion_matrix: cm,
    };
  }

  /* ---------------- Full Meta-Ensemble Trainer & Inference Wrapper ---------------- */
  function trainMetaEnsemble(recordings, options = {}) {
    const t0 = performance.now();
    const windowSec = options.windowSec || 1.5;
    const hopSec = options.hopSec || 0.45;
    const useAug = options.useAugmentation !== false;
    const augVariants = useAug ? (options.augVariants || 1) : 0;
    const noiseProfile = options.noiseProfile || null;

    const windows = [];
    const yArr = [];
    const grpArr = [];
    const clipIds = [];

    recordings.forEach((rec, gIdx) => {
      const clsId = CLASSES.indexOf(rec.label);
      if (clsId < 0) return;
      const slices = sliceAudioWindows(rec.samples, windowSec, hopSec);
      for (const w of slices) {
        windows.push(w);
        yArr.push(clsId);
        grpArr.push(gIdx);
        clipIds.push(rec.id);
      }
    });

    const y = Int32Array.from(yArr);
    const groups = Int32Array.from(grpArr);
    const clsSets = [new Set(), new Set(), new Set()];
    for (let i = 0; i < y.length; i++) clsSets[y[i]].add(groups[i]);
    if (clsSets.some((s) => s.size === 0)) {
      throw new Error("Dataset belum lengkap! Pastikan ketiga kondisi (Lancar, Tersumbat Sebagian, Tersumbat Berat) memiliki minimal 2 rekaman.");
    }

    const minClips = Math.min(clsSets[0].size, clsSets[1].size, clsSets[2].size);
    let splits, cvStrategy, leakageSafe;
    if (minClips >= 3) {
      const k = Math.min(5, minClips);
      splits = stratifiedGroupKFold(y, groups, k);
      cvStrategy = `StratifiedGroupKFold (${k}-Fold per Rekaman — Anti-Leakage)`;
      leakageSafe = true;
    } else {
      const k = Math.min(4, Math.min(...[0, 1, 2].map((c) => yArr.filter((v) => v === c).length)));
      if (k < 2) throw new Error("Durasi rekaman terlalu sedikit. Rekam minimal 3 detik per kondisi.");
      splits = [];
      for (let f = 0; f < k; f++) {
        const tr = [], va = [];
        for (let i = 0; i < y.length; i++) (i % k === f ? va : tr).push(i);
        splits.push([tr, va]);
      }
      cvStrategy = `StratifiedKFold (${k}-Fold — Tambah >=3 rekaman/kelas untuk GroupKFold)`;
      leakageSafe = false;
    }

    const Xclean = windows.map((w) => extractFeaturesAndTelemetry(w, noiseProfile).feats);
    const rngAug = createRng(2026);
    const augBank = augVariants > 0
      ? windows.map((w) => augmentWindow(w, augVariants, rngAug).map((aw) => extractFeaturesAndTelemetry(aw, noiseProfile).feats))
      : null;

    const gather = (idxs) => {
      const Xo = [], yo = [];
      for (const i of idxs) {
        Xo.push(Xclean[i]); yo.push(y[i]);
        if (augBank) {
          for (const ax of augBank[i]) { Xo.push(ax); yo.push(y[i]); }
        }
      }
      return { X: Xo, y: Int32Array.from(yo) };
    };

    const modelBuilders = {
      RandomForest: (Xtr, ytr, s) => trainForest(Xtr, ytr, 16, false, true, s),
      ExtraTrees: (Xtr, ytr, s) => trainForest(Xtr, ytr, 20, true, false, s + 101),
      MLP_NeuralNet: (Xtr, ytr, s) => trainDeepMLP(Xtr, ytr, s + 202),
      Softmax_Mahalanobis: (Xtr, ytr) => trainSoftmaxAndOOD(Xtr, ytr),
    };
    const modelNames = Object.keys(modelBuilders);
    const oof = Object.fromEntries(modelNames.map((m) => [m, new Array(y.length)]));
    const inferMs = Object.fromEntries(modelNames.map((m) => [m, []]));

    splits.forEach(([trIdx, vaIdx], fIdx) => {
      const tr = gather(trIdx);
      const Xva = vaIdx.map((i) => Xclean[i]);
      for (const name of modelNames) {
        const clf = modelBuilders[name](tr.X, tr.y, 42 + fIdx * 17);
        const ti = performance.now();
        const probs = clf.predictProba(Xva);
        inferMs[name].push((performance.now() - ti) / Math.max(1, vaIdx.length));
        vaIdx.forEach((origI, k) => { oof[name][origI] = probs[k]; });
      }
    });

    const leaderboard = [];
    const f1Map = {};
    for (const name of modelNames) {
      const preds = oof[name].map((p) => (p[0] >= p[1] && p[0] >= p[2] ? 0 : p[1] >= p[2] ? 1 : 2));
      const m = computeMetrics(y, preds);
      f1Map[name] = m.macro_f1;
      const avgMs = inferMs[name].reduce((a, b) => a + b, 0) / Math.max(1, inferMs[name].length);
      leaderboard.push({ model: name, is_ensemble: false, ...m, avg_inference_ms: Number(avgMs.toFixed(3)) });
    }

    // Softmax-sharpened Macro-F1 weights
    const maxF1 = Math.max(...modelNames.map((n) => f1Map[n]));
    const rawW = modelNames.map((n) => Math.exp((f1Map[n] - maxF1) * 12.0));
    const sumW = rawW.reduce((a, b) => a + b, 0);
    const weights = {};
    modelNames.forEach((n, i) => { weights[n] = rawW[i] / sumW; });

    const ensPreds = yArr.map((_, i) => {
      let p0 = 0, p1 = 0, p2 = 0;
      for (const n of modelNames) {
        const p = oof[n][i];
        p0 += weights[n] * p[0]; p1 += weights[n] * p[1]; p2 += weights[n] * p[2];
      }
      return p0 >= p1 && p0 >= p2 ? 0 : p1 >= p2 ? 1 : 2;
    });
    const ensMetrics = computeMetrics(y, ensPreds);
    const ensMs = leaderboard.reduce((acc, r) => acc + r.avg_inference_ms, 0);
    leaderboard.push({
      model: "AcoustiDrain Meta-Ensemble (4-Model)",
      is_ensemble: true,
      ...ensMetrics,
      avg_inference_ms: Number(ensMs.toFixed(3)),
    });
    leaderboard.sort((a, b) => b.macro_f1 - a.macro_f1 || b.accuracy - a.accuracy);

    // Refit final production models on 100% of dataset
    const full = gather(Array.from({ length: y.length }, (_, i) => i));
    const finalModels = {};
    for (const name of modelNames) finalModels[name] = modelBuilders[name](full.X, full.y, 42);
    const oodGuard = finalModels.Softmax_Mahalanobis;

    // 2D PCA Cluster Map
    const pca = fitPCA2D(Xclean);
    const step = Math.max(1, Math.floor(y.length / 220));
    const pcaPoints = [];
    for (let i = 0; i < y.length; i += step) {
      const pt = pca.projectRow(Xclean[i]);
      pcaPoints.push({ x: pt.x, y: pt.y, class: CLASSES[y[i]], label: CLASS_META[CLASSES[y[i]]].label });
    }

    // Feature Importances (RF + ExtraTrees average)
    const d = FEATURE_NAMES.length;
    const avgImp = new Float64Array(d);
    for (let j = 0; j < d; j++) {
      avgImp[j] = 0.5 * (finalModels.RandomForest.importances[j] + finalModels.ExtraTrees.importances[j]);
    }
    const fiList = Array.from({ length: d }, (_, j) => ({
      name: FEATURE_NAMES[j],
      label_id: FEATURE_METADATA[j].label_id,
      group: FEATURE_METADATA[j].group,
      physics: FEATURE_METADATA[j].physics,
      importance: Number(avgImp[j].toFixed(5)),
    })).sort((a, b) => b.importance - a.importance).slice(0, 14);

    // Per-class baseline mean/std for live XAI Z-score reasons
    const classMeans = {}, classStds = {};
    for (let c = 0; c < 3; c++) {
      const rows = Xclean.filter((_, i) => y[i] === c);
      const sc = fitScaler(rows);
      classMeans[CLASSES[c]] = sc.mean;
      classStds[CLASSES[c]] = sc.std;
    }

    // Distill TinyML Decision Tree (12 ESP32 lightweight features)
    const tinyFeats = [
      "lf_hf_ratio", "mid_high_ratio", "low_mid_ratio", "spectral_centroid_mean",
      "spectral_rolloff_85", "spectral_entropy_mean", "spectral_flux_mean", "rms_cv",
      "zcr_mean", "mod_gulp_slow", "mod_gurgle_mid", "intermittency_index",
    ];
    const tinyIdx = tinyFeats.map((fn) => FEATURE_NAMES.indexOf(fn));
    const XtinyFull = full.X.map((r) => tinyIdx.map((idx) => r[idx]));
    const XtinyClean = Xclean.map((r) => tinyIdx.map((idx) => r[idx]));
    const tinyTree = trainCartTree(XtinyFull, full.y, { maxDepth: 5, minLeaf: 2, randomized: false, nThresh: 14, seed: 42 });
    const tinyPreds = XtinyClean.map((r) => {
      const p = tinyTree.predictRow(r);
      return p[0] >= p[1] && p[0] >= p[2] ? 0 : p[1] >= p[2] ? 1 : 2;
    });
    const tinyAcc = computeMetrics(y, tinyPreds).accuracy;

    const report = {
      trained_at: new Date().toLocaleTimeString("id-ID"),
      cv_strategy: cvStrategy,
      leakage_safe: leakageSafe,
      n_recordings: recordings.length,
      n_windows_clean: y.length,
      n_windows_trained: full.X.length,
      n_features: FEATURE_NAMES.length,
      train_duration_sec: Number(((performance.now() - t0) / 1000).toFixed(2)),
      ensemble_weights: weights,
      ensemble_metrics: ensMetrics,
      leaderboard,
      feature_importances: fiList,
      pca_variance_explained: pca.variance_explained,
      pca_points: pcaPoints,
      tinyml_distilled_accuracy: tinyAcc,
    };

    function explain(feats, predKey, tel) {
      const reasons = [];
      const ph = tel.physics;
      if (predKey === "tersumbat_berat") {
        reasons.push(`Rasio frekuensi rendah/tinggi (LF/HF = ${ph.lf_hf_ratio_db >= 0 ? "+" : ""}${ph.lf_hf_ratio_db} dB) & pusat frekuensi rendah (${ph.spectral_centroid_hz} Hz) menandakan aliran tercekik dan resonansi rongga pipa.`);
        reasons.push(`Indeks Gurgling mencapai ${ph.gurgle_index_pct}% (modulasi 0.5–5 Hz: ${ph.mod_low_hz_pct}%, intermitensi: ${ph.intermittency_pct}%) — khas kantong udara 'glug-glug' akibat sumbatan berat.`);
      } else if (predKey === "tersumbat_sebagian") {
        reasons.push(`Indeks Pusaran / Vortex (${ph.vortex_index_pct}%) dan rasio Mid/High (${ph.mid_high_ratio_db >= 0 ? "+" : ""}${ph.mid_high_ratio_db} dB) meningkat — air menabrak hambatan sampah parsial di dalam pipa.`);
        reasons.push(`Fluktuasi amplitudo (RMS CV = ${ph.rms_cv}) dan Spectral Flux (${ph.spectral_flux}) menunjukkan turbulensi serta percikan tidak merata akibat akumulasi sampah dini.`);
      } else {
        reasons.push(`Spektrum aliran stabil pada frekuensi menengah-tinggi (Centroid ${ph.spectral_centroid_hz} Hz, Entropi ${ph.spectral_entropy}) tanpa dominasi resonansi sumbatan.`);
        reasons.push(`Fluktuasi aliran rendah (RMS CV = ${ph.rms_cv}, Intermitensi = ${ph.intermittency_pct}%) menunjukkan air mengalir lancar dan kontinyu.`);
      }
      if (predKey !== "lancar" && classMeans.lancar) {
        const watch = ["lf_hf_ratio", "mid_high_ratio", "spectral_centroid_mean", "rms_cv", "intermittency_index", "spectral_flux_mean"];
        let bestZ = 0, bestTxt = "";
        for (const fn of watch) {
          const j = FEATURE_NAMES.indexOf(fn);
          const z = (feats[j] - classMeans.lancar[j]) / Math.max(classStds.lancar[j], 1e-4);
          if (Math.abs(z) > Math.abs(bestZ)) {
            bestZ = z;
            bestTxt = `Deviasi terbesar dari baseline Lancar: ${FEATURE_MAP[fn].label_id} (${Math.abs(z).toFixed(1)} sigma ${z > 0 ? "lebih tinggi" : "lebih rendah"}).`;
          }
        }
        if (bestTxt) reasons.push(bestTxt);
      }
      return reasons;
    }

    function predictAudio(audio, activeNoise = null, silenceDbfs = -48.0) {
      const ti = performance.now();
      const { feats, telemetry } = extractFeaturesAndTelemetry(audio, activeNoise, silenceDbfs);
      if (telemetry.signal_quality.is_silent) {
        return {
          status: "silent",
          predicted_class: "hening",
          predicted_label: "Hening / Tidak Ada Aliran",
          severity: "idle",
          color: "#64748b",
          confidence: 1.0,
          probabilities: { lancar: 0, tersumbat_sebagian: 0, tersumbat_berat: 0 },
          risk_score: 0,
          model_votes: {},
          anomaly: { is_anomaly: false, score: 0, note: "Pipa hening / tidak ada aliran air." },
          pca_point: null,
          xai_reasons: ["Level audio di bawah ambang aktivitas aliran (pipa kering atau aliran berhenti)."],
          action: "Menunggu aliran air terdeteksi pada pipa PVC.",
          telemetry,
          inference_ms: Number((performance.now() - ti).toFixed(2)),
        };
      }

      let b0 = 0, b1 = 0, b2 = 0;
      const votes = {};
      for (const name of modelNames) {
        const p = finalModels[name].predictProba([feats])[0];
        const w = weights[name];
        b0 += w * p[0]; b1 += w * p[1]; b2 += w * p[2];
        const top = p[0] >= p[1] && p[0] >= p[2] ? 0 : p[1] >= p[2] ? 1 : 2;
        votes[name] = {
          predicted_class: CLASSES[top],
          predicted_label: CLASS_META[CLASSES[top]].label,
          confidence: Number(p[top].toFixed(4)),
          weight: Number(w.toFixed(3)),
        };
      }
      const predIdx = b0 >= b1 && b0 >= b2 ? 0 : b1 >= b2 ? 1 : 2;
      const predKey = CLASSES[predIdx];
      const meta = CLASS_META[predKey];
      const risk = Number((b1 * 50 + b2 * 100).toFixed(1));
      const agree = Object.values(votes).filter((v) => v.predicted_class === predKey).length;
      const ood = oodGuard.checkOOD(feats);

      return {
        status: "active",
        predicted_class: predKey,
        predicted_label: meta.label,
        severity: meta.severity,
        color: meta.color,
        confidence: Number([b0, b1, b2][predIdx].toFixed(4)),
        consensus_pct: Number(((100 * agree) / modelNames.length).toFixed(1)),
        probabilities: { lancar: Number(b0.toFixed(4)), tersumbat_sebagian: Number(b1.toFixed(4)), tersumbat_berat: Number(b2.toFixed(4)) },
        risk_score: risk,
        model_votes: votes,
        anomaly: {
          is_anomaly: ood.is_anomaly,
          score: ood.score,
          note: ood.is_anomaly ? "Gangguan akustik di luar pola latih." : "Pola akustik aliran air valid.",
        },
        pca_point: pca.projectRow(feats),
        xai_reasons: explain(feats, predKey, telemetry),
        action: meta.action,
        telemetry,
        inference_ms: Number((performance.now() - ti).toFixed(2)),
      };
    }

    function exportTinyMLHeader() {
      const lines = [
        "// ============================================================================",
        "// AcoustiDrain AI — Distilled TinyML Edge Classifier (Auto-Generated in Browser)",
        `// Target Hardware: ESP32 / STM32 / Arduino + INMP441 I2S MEMS Microphone`,
        `// Distilled Accuracy on 12 Lightweight Hydro-Acoustic Features: ${(tinyAcc * 100).toFixed(1)}%`,
        "// ============================================================================",
        "#pragma once",
        "#include <stdint.h>",
        "",
        "enum CulvertState : uint8_t { STATE_LANCAR = 0, STATE_TERSUMBAT_SEBAGIAN = 1, STATE_TERSUMBAT_BERAT = 2 };",
        "",
      ];
      tinyFeats.forEach((fn, i) => lines.push(`// f[${i}] = ${fn}`));
      lines.push("", "inline CulvertState acoustidrain_predict_edge(const float* f) {");
      const enums = ["STATE_LANCAR", "STATE_TERSUMBAT_SEBAGIAN", "STATE_TERSUMBAT_BERAT"];
      const walk = (node, depth) => {
        const pad = "  ".repeat(depth);
        if (node.isLeaf) {
          const c = node.probs[0] >= node.probs[1] && node.probs[0] >= node.probs[2] ? 0 : node.probs[1] >= node.probs[2] ? 1 : 2;
          lines.push(`${pad}return ${enums[c]};`);
          return;
        }
        lines.push(`${pad}if (f[${node.feature}] <= ${node.threshold.toFixed(6)}f) { // ${tinyFeats[node.feature]}`);
        walk(node.left, depth + 1);
        lines.push(`${pad}} else {`);
        walk(node.right, depth + 1);
        lines.push(`${pad}}`);
      };
      walk(tinyTree.root, 1);
      lines.push("}", "");
      return lines.join("\n");
    }

    return { report, predictAudio, exportTinyMLHeader };
  }

  /* ---------------- Temporal EMA Tracker & Batch Timeline Analyzer ---------------- */
  function createTracker(emaAlpha = 0.48) {
    let ema = { lancar: 1, tersumbat_sebagian: 0, tersumbat_berat: 0 };
    let init = false;
    let lastState = "hening";
    let history = [];
    let alerts = [];

    return {
      reset() {
        ema = { lancar: 1, tersumbat_sebagian: 0, tersumbat_berat: 0 };
        init = false; lastState = "hening"; history = []; alerts = [];
      },
      update(raw) {
        const nowStr = new Date().toLocaleTimeString("id-ID", { hour12: false });
        if (raw.status === "silent") {
          return {
            ...raw,
            timestamp: nowStr,
            smoothed: {
              state: "hening", label: "Hening / Tidak Ada Aliran", severity: "idle",
              color: "#64748b", risk_score: 0, probabilities: { lancar: 0, tersumbat_sebagian: 0, tersumbat_berat: 0 },
              trend: "Menunggu Aliran", action: raw.action,
            },
            recent_alerts: alerts.slice(0, 12),
          };
        }
        const p = raw.probabilities;
        if (!init) { ema = { ...p }; init = true; }
        else {
          for (const c of CLASSES) ema[c] = emaAlpha * p[c] + (1 - emaAlpha) * ema[c];
        }
        const tot = ema.lancar + ema.tersumbat_sebagian + ema.tersumbat_berat || 1;
        const smP = {
          lancar: Number((ema.lancar / tot).toFixed(4)),
          tersumbat_sebagian: Number((ema.tersumbat_sebagian / tot).toFixed(4)),
          tersumbat_berat: Number((ema.tersumbat_berat / tot).toFixed(4)),
        };
        const smState = CLASSES.reduce((best, c) => (smP[c] > smP[best] ? c : best), "lancar");
        const meta = CLASS_META[smState];
        const smRisk = Number((smP.tersumbat_sebagian * 50 + smP.tersumbat_berat * 100).toFixed(1));

        let trend = "Stabil";
        if (history.length >= 4) {
          const delta = smRisk - history[history.length - 4].risk_score;
          if (delta >= 12) trend = "Meningkat Cepat (Akumulasi Sumbatan!)";
          else if (delta >= 4) trend = "Meningkat";
          else if (delta <= -8) trend = "Membaik / Sumbatan Terurai";
        }
        if (smState !== lastState) {
          if (smState === "tersumbat_sebagian") {
            alerts.unshift({ time: nowStr, level: "warning", title: "PERINGATAN DINI: Sumbatan Sebagian Terdeteksi", detail: `Risiko ${smRisk}% — Pusaran sampah mulai menghambat pipa PVC.` });
          } else if (smState === "tersumbat_berat") {
            alerts.unshift({ time: nowStr, level: "critical", title: "BAHAYA KRITIS: Gorong-Gorong Tersumbat Berat!", detail: `Risiko ${smRisk}% — Pola gurgling & resonansi rendah terdeteksi.` });
          } else if (smState === "lancar" && (lastState === "tersumbat_sebagian" || lastState === "tersumbat_berat")) {
            alerts.unshift({ time: nowStr, level: "normal", title: "PEMULIHAN: Aliran Kembali Lancar", detail: `Risiko turun ke ${smRisk}%.` });
          }
          if (alerts.length > 50) alerts.pop();
          lastState = smState;
        }
        const ph = raw.telemetry.physics;
        const sq = raw.telemetry.signal_quality;
        history.push({
          time: nowStr, state: smState, label: meta.label, risk_score: smRisk,
          p_lancar: smP.lancar, p_sebagian: smP.tersumbat_sebagian, p_berat: smP.tersumbat_berat,
          centroid_hz: ph.spectral_centroid_hz, lf_hf_db: ph.lf_hf_ratio_db,
          gurgle_pct: ph.gurgle_index_pct, vortex_pct: ph.vortex_index_pct,
          rms_dbfs: sq.rms_dbfs, snr_db: sq.snr_db,
        });
        if (history.length > 400) history.shift();

        return {
          ...raw,
          timestamp: nowStr,
          smoothed: {
            state: smState, label: meta.label, severity: meta.severity, color: meta.color,
            risk_score: smRisk, probabilities: smP, trend, action: meta.action,
          },
          recent_alerts: alerts.slice(0, 12),
        };
      },
      exportCSV() {
        const hdr = ["time", "state", "label", "risk_score", "p_lancar", "p_sebagian", "p_berat", "centroid_hz", "lf_hf_db", "gurgle_pct", "vortex_pct", "rms_dbfs", "snr_db"];
        return [hdr.join(","), ...history.map((r) => hdr.map((k) => r[k]).join(","))].join("\n");
      },
    };
  }

  function analyzeTimeline(samples, model, noiseProfile = null, windowSec = 1.5, hopSec = 0.4) {
    const winN = Math.round(windowSec * SAMPLE_RATE);
    const hopN = Math.max(1, Math.round(hopSec * SAMPLE_RATE));
    const tracker = createTracker(0.55);
    const timeline = [];
    for (let pos = 0; pos + winN <= samples.length; pos += hopN) {
      const seg = samples.subarray(pos, pos + winN);
      const centerT = Number(((pos + 0.5 * winN) / SAMPLE_RATE).toFixed(2));
      const raw = model.predictAudio(seg, noiseProfile);
      const tr = tracker.update(raw);
      const sm = tr.smoothed;
      const ph = raw.telemetry.physics;
      timeline.push({
        t_sec: centerT, state: sm.state, label: sm.label, risk_score: sm.risk_score,
        p_lancar: sm.probabilities.lancar, p_sebagian: sm.probabilities.tersumbat_sebagian, p_berat: sm.probabilities.tersumbat_berat,
        centroid_hz: ph.spectral_centroid_hz, lf_hf_db: ph.lf_hf_ratio_db, gurgle_pct: ph.gurgle_index_pct,
      });
    }
    let earlyT = null, critT = null, peakRisk = 0;
    for (const pt of timeline) {
      if (pt.risk_score > peakRisk) peakRisk = pt.risk_score;
      if (earlyT === null && (pt.state === "tersumbat_sebagian" || pt.state === "tersumbat_berat")) earlyT = pt.t_sec;
      if (critT === null && pt.state === "tersumbat_berat") critT = pt.t_sec;
    }
    const leadT = earlyT !== null && critT !== null && critT >= earlyT ? Number((critT - earlyT).toFixed(2)) : null;
    return {
      duration_sec: Number((samples.length / SAMPLE_RATE).toFixed(2)),
      first_early_warning_sec: earlyT,
      first_critical_blockage_sec: critT,
      early_warning_lead_time_sec: leadT,
      peak_risk_score: Number(peakRisk.toFixed(1)),
      timeline,
    };
  }

  /* ---------------- Pure JS WAV Encode & Decode ---------------- */
  function encodeWavArrayBuffer(samples, sampleRate = SAMPLE_RATE) {
    const n = samples.length;
    const buf = new ArrayBuffer(44 + n * 2);
    const v = new DataView(buf);
    const wStr = (o, s) => { for (let i = 0; i < s.length; i++) v.setUint8(o + i, s.charCodeAt(i)); };
    wStr(0, "RIFF"); v.setUint32(4, 36 + n * 2, true); wStr(8, "WAVE");
    wStr(12, "fmt "); v.setUint32(16, 16, true); v.setUint16(20, 1, true); v.setUint16(22, 1, true);
    v.setUint32(24, sampleRate, true); v.setUint32(28, sampleRate * 2, true);
    v.setUint16(32, 2, true); v.setUint16(34, 16, true);
    wStr(36, "data"); v.setUint32(40, n * 2, true);
    let off = 44;
    for (let i = 0; i < n; i++) {
      const s = Math.max(-1, Math.min(1, samples[i]));
      v.setInt16(off, s < 0 ? s * 0x8000 : s * 0x7fff, true);
      off += 2;
    }
    return buf;
  }

  function decodeWavArrayBuffer(arrayBuffer) {
    const v = new DataView(arrayBuffer);
    const channels = v.getUint16(22, true);
    const sr = v.getUint32(24, true);
    const bits = v.getUint16(34, true);
    // Find "data" chunk
    let offset = 12;
    while (offset + 8 < v.byteLength) {
      const id = String.fromCharCode(v.getUint8(offset), v.getUint8(offset + 1), v.getUint8(offset + 2), v.getUint8(offset + 3));
      const size = v.getUint32(offset + 4, true);
      if (id === "data") {
        const start = offset + 8;
        const bytesPerSample = bits / 8;
        const frameCount = Math.floor(Math.min(size, v.byteLength - start) / (bytesPerSample * channels));
        const mono = new Float32Array(frameCount);
        for (let i = 0; i < frameCount; i++) {
          let sum = 0;
          for (let ch = 0; ch < channels; ch++) {
            const p = start + (i * channels + ch) * bytesPerSample;
            if (bits === 16) sum += v.getInt16(p, true) / 32768;
            else if (bits === 32) sum += v.getFloat32(p, true);
            else if (bits === 8) sum += (v.getUint8(p) - 128) / 128;
          }
          mono[i] = sum / channels;
        }
        return resampleLinear(mono, sr, SAMPLE_RATE);
      }
      offset += 8 + size + (size % 2);
    }
    throw new Error("Format WAV tidak valid (chunk data tidak ditemukan).");
  }

  global.AcoustiDrainEngine = {
    SAMPLE_RATE,
    CLASSES,
    CLASS_META,
    FEATURE_NAMES,
    FEATURE_METADATA,
    resampleLinear,
    estimateNoiseProfile,
    extractFeaturesAndTelemetry,
    sliceAudioWindows,
    synthesizeFlow,
    synthesizeProgressiveScenario,
    trainMetaEnsemble,
    createTracker,
    analyzeTimeline,
    encodeWavArrayBuffer,
    decodeWavArrayBuffer,
  };
})(typeof window !== "undefined" ? window : globalThis);
