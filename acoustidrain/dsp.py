"""Physics-Informed Hydro-Acoustic Digital Signal Processing (DSP) Engine.

Extracts 111 physically interpretable acoustic features specifically engineered
for pipe/culvert water-flow diagnostics:
  - 20 MFCCs (mean, std) + 13 Delta-MFCC std + 13 Delta2-MFCC std
  - 8 Hydro-Acoustic Sub-band Energy Ratios (40 Hz - 7.5 kHz)
  - 3 Fluid-Dynamics Spectral Ratios (LF/HF, Mid/High, Low/Mid)
  - Spectral Shape & Turbulence Descriptors (Centroid, Bandwidth, Rolloff,
    Flatness, Entropy, Flux, 6-band Spectral Contrast)
  - Time-Domain & Envelope Modulation Dynamics (Gurgling Periodicity,
    Intermittency Index, Envelope Modulation Spectrum 0.5-25 Hz, Crest Factor,
    Kurtosis, Skewness, ZCR, Tonality Peak Ratio)
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from scipy.fftpack import dct
from scipy.signal import butter, sosfiltfilt, stft
from scipy.stats import kurtosis, skew

from .config import (
    ACTIVE_NOISE_PATH,
    BANDPASS_HIGH_HZ,
    BANDPASS_LOW_HZ,
    CLIPPING_THRESHOLD,
    DEFAULT_SILENCE_DBFS,
    HOP_LENGTH,
    HYDRO_SUBBANDS,
    MODULATION_BANDS,
    N_FFT,
    N_MELS,
    N_MFCC,
    SAMPLE_RATE,
    WIN_LENGTH,
)

EPS = 1e-10


@dataclass
class NoiseProfile:
    """Stationary background noise spectral floor for adaptive subtraction."""

    mag_median: np.ndarray
    mag_p75: np.ndarray
    rms_dbfs: float
    sample_rate: int = SAMPLE_RATE
    name: str = "active_ambient"

    def save(self, path: Path = ACTIVE_NOISE_PATH) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(
            path,
            mag_median=self.mag_median,
            mag_p75=self.mag_p75,
            rms_dbfs=np.array([self.rms_dbfs], dtype=np.float32),
            sample_rate=np.array([self.sample_rate], dtype=np.int32),
            name=np.array([self.name]),
        )

    @classmethod
    def load(cls, path: Path = ACTIVE_NOISE_PATH) -> Optional["NoiseProfile"]:
        if not path.exists():
            return None
        data = np.load(path, allow_pickle=False)
        return cls(
            mag_median=data["mag_median"].astype(np.float32),
            mag_p75=data["mag_p75"].astype(np.float32),
            rms_dbfs=float(data["rms_dbfs"][0]),
            sample_rate=int(data["sample_rate"][0]),
            name=str(data["name"][0]),
        )


def _hz_to_mel(hz: np.ndarray | float) -> np.ndarray | float:
    return 2595.0 * np.log10(1.0 + np.asarray(hz) / 700.0)


def _mel_to_hz(mel: np.ndarray | float) -> np.ndarray | float:
    return 700.0 * (10.0 ** (np.asarray(mel) / 2595.0) - 1.0)


@lru_cache(maxsize=8)
def get_bandpass_sos(sr: int = SAMPLE_RATE) -> np.ndarray:
    """4th-order Butterworth bandpass filter removing infrasound rumble & aliasing."""
    nyq = 0.5 * sr
    low = max(20.0, BANDPASS_LOW_HZ) / nyq
    high = min(nyq * 0.96, BANDPASS_HIGH_HZ) / nyq
    return butter(4, [low, high], btype="bandpass", output="sos")


@lru_cache(maxsize=8)
def get_mel_filterbank(
    sr: int = SAMPLE_RATE,
    n_fft: int = N_FFT,
    n_mels: int = N_MELS,
    fmin: float = BANDPASS_LOW_HZ,
    fmax: float = BANDPASS_HIGH_HZ,
) -> np.ndarray:
    """Construct Slaney-normalized Mel filterbank matrix of shape (n_mels, n_fft//2 + 1)."""
    n_freqs = n_fft // 2 + 1
    mel_pts = np.linspace(_hz_to_mel(fmin), _hz_to_mel(min(fmax, sr * 0.49)), n_mels + 2)
    hz_pts = _mel_to_hz(mel_pts)
    fft_freqs = np.linspace(0.0, sr / 2.0, n_freqs)

    fb = np.zeros((n_mels, n_freqs), dtype=np.float32)
    for m in range(n_mels):
        f_left, f_center, f_right = hz_pts[m], hz_pts[m + 1], hz_pts[m + 2]
        lower = (fft_freqs - f_left) / max(f_center - f_left, EPS)
        upper = (f_right - fft_freqs) / max(f_right - f_center, EPS)
        fb[m] = np.maximum(0.0, np.minimum(lower, upper))
        enorm = 2.0 / max(f_right - f_left, EPS)
        fb[m] *= enorm
    return fb


def preprocess_audio(audio: np.ndarray, sr: int = SAMPLE_RATE) -> np.ndarray:
    """Remove DC offset and apply hydro-acoustic bandpass filter."""
    x = np.asarray(audio, dtype=np.float32)
    if x.size == 0:
        return x
    x = x - float(np.mean(x))
    if x.size >= 64:
        sos = get_bandpass_sos(sr)
        x = sosfiltfilt(sos, x).astype(np.float32)
    return np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)


def compute_stft_mag(audio: np.ndarray, sr: int = SAMPLE_RATE) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute STFT magnitude spectrogram with Hann window."""
    if audio.size < WIN_LENGTH:
        audio = np.pad(audio, (0, WIN_LENGTH - audio.size))
    freqs, times, Zxx = stft(
        audio,
        fs=sr,
        window="hann",
        nperseg=WIN_LENGTH,
        noverlap=WIN_LENGTH - HOP_LENGTH,
        nfft=N_FFT,
        boundary="zeros",
        padded=True,
    )
    mag = np.abs(Zxx).astype(np.float32)
    return freqs.astype(np.float32), times.astype(np.float32), mag


def estimate_noise_profile(audio: np.ndarray, sr: int = SAMPLE_RATE, name: str = "ambient") -> NoiseProfile:
    """Build stationary background noise profile from a dry/ambient recording."""
    clean = preprocess_audio(audio, sr)
    rms = float(np.sqrt(np.mean(clean ** 2) + EPS))
    rms_dbfs = float(20.0 * np.log10(max(rms, 1e-6)))
    _, _, mag = compute_stft_mag(clean, sr)
    mag_median = np.median(mag, axis=1).astype(np.float32)
    mag_p75 = np.percentile(mag, 75, axis=1).astype(np.float32)
    return NoiseProfile(
        mag_median=mag_median,
        mag_p75=mag_p75,
        rms_dbfs=rms_dbfs,
        sample_rate=sr,
        name=name,
    )


def apply_spectral_subtraction(
    mag: np.ndarray,
    noise_profile: Optional[NoiseProfile],
    alpha: float = 1.15,
    floor_ratio: float = 0.08,
) -> np.ndarray:
    """Suppress stationary ambient noise while preventing musical-noise artifacts."""
    if noise_profile is None or noise_profile.mag_p75.shape[0] != mag.shape[0]:
        return mag
    noise_floor = noise_profile.mag_p75[:, None]
    cleaned = np.maximum(mag - alpha * noise_floor, floor_ratio * mag)
    return cleaned.astype(np.float32)


def compute_signal_quality(
    raw_audio: np.ndarray,
    filtered_audio: np.ndarray,
    noise_profile: Optional[NoiseProfile] = None,
    silence_dbfs: float = DEFAULT_SILENCE_DBFS,
) -> Dict[str, Any]:
    """Evaluate RMS loudness, clipping distortion, SNR, and flow-activity gate."""
    raw = np.asarray(raw_audio, dtype=np.float32)
    filt = np.asarray(filtered_audio, dtype=np.float32)
    rms = float(np.sqrt(np.mean(filt ** 2) + EPS))
    rms_dbfs = float(20.0 * np.log10(max(rms, 1e-6)))
    peak = float(np.max(np.abs(raw))) if raw.size else 0.0
    clipping_pct = float(np.mean(np.abs(raw) >= CLIPPING_THRESHOLD) * 100.0) if raw.size else 0.0

    # Vectorized frame-level RMS for SNR estimation
    frame_len = WIN_LENGTH
    n_frames = max(1, filt.size // HOP_LENGTH)
    needed = (n_frames - 1) * HOP_LENGTH + frame_len
    padded = np.pad(filt, (0, max(0, needed - filt.size)))
    frames = np.lib.stride_tricks.sliding_window_view(padded, frame_len)[::HOP_LENGTH][:n_frames]
    frame_rms = np.sqrt(np.mean(frames ** 2, axis=1) + EPS).astype(np.float32)
    if noise_profile is not None:
        noise_dbfs = noise_profile.rms_dbfs
    else:
        quiet_floor = float(np.percentile(frame_rms, 10))
        noise_dbfs = float(20.0 * np.log10(max(quiet_floor, 1e-6)))

    snr_db = float(max(0.0, rms_dbfs - noise_dbfs))
    effective_threshold = max(silence_dbfs, noise_profile.rms_dbfs + 3.0) if noise_profile is not None else silence_dbfs
    is_silent = bool(rms_dbfs < effective_threshold)

    if is_silent:
        quality_grade = "Hening / Tidak Ada Aliran"
    elif clipping_pct > 2.0:
        quality_grade = "Terlalu Keras (Clipping — Jauhkan Mikrofon)"
    elif snr_db >= 12.0 or rms_dbfs >= -28.0:
        quality_grade = "Sangat Baik"
    elif rms_dbfs >= -38.0:
        quality_grade = "Baik"
    else:
        quality_grade = "Lemah (Dekatkan Mikrofon ke Pipa PVC)"

    return {
        "rms": round(rms, 6),
        "rms_dbfs": round(rms_dbfs, 2),
        "peak": round(peak, 4),
        "clipping_pct": round(clipping_pct, 2),
        "snr_db": round(snr_db, 2),
        "is_silent": is_silent,
        "quality_grade": quality_grade,
    }


def _delta(matrix: np.ndarray, width: int = 5) -> np.ndarray:
    """Compute first-order Savitzky-like temporal delta along axis=1."""
    T = matrix.shape[1]
    if T < 3:
        return np.zeros_like(matrix)
    half = min(width // 2, T - 1)
    padded = np.pad(matrix, ((0, 0), (half, half)), mode="edge")
    denom = 2.0 * sum(n * n for n in range(1, half + 1))
    out = np.zeros_like(matrix, dtype=np.float32)
    for n in range(1, half + 1):
        out += n * (padded[:, half + n : half + n + T] - padded[:, half - n : half - n + T])
    return out / max(denom, EPS)


def build_feature_metadata() -> List[Dict[str, str]]:
    """Return ordered metadata for all 111 physics-informed acoustic features."""
    meta: List[Dict[str, str]] = []
    for i in range(1, N_MFCC + 1):
        meta.append({
            "name": f"mfcc_{i:02d}_mean",
            "label_id": f"MFCC-{i} (Rata-rata)",
            "group": "MFCC Timbre",
            "physics": "Profil selubung spektral (timbre) suara aliran air dalam pipa PVC.",
        })
    for i in range(1, N_MFCC + 1):
        meta.append({
            "name": f"mfcc_{i:02d}_std",
            "label_id": f"MFCC-{i} (Fluktuasi)",
            "group": "MFCC Timbre",
            "physics": "Variabilitas warna bunyi air akibat perubahan turbulensi sesaat.",
        })
    for i in range(1, 14):
        meta.append({
            "name": f"dmfcc_{i:02d}_std",
            "label_id": f"Delta MFCC-{i} (Dinamika)",
            "group": "Dinamika Spektral",
            "physics": "Kecepatan transisi spektrum akibat pusaran (vortex) dan percikan sampah.",
        })
    for i in range(1, 14):
        meta.append({
            "name": f"ddmfcc_{i:02d}_std",
            "label_id": f"Delta2 MFCC-{i} (Akselerasi)",
            "group": "Dinamika Spektral",
            "physics": "Percepatan perubahan akustik (pecahnya gelembung udara & kavitasi).",
        })
    for key, f_lo, f_hi, desc in HYDRO_SUBBANDS:
        meta.append({
            "name": key,
            "label_id": desc,
            "group": "Sub-Band Hidro-Akustik",
            "physics": f"Proporsi energi akustik pada pita {int(f_lo)}-{int(f_hi)} Hz.",
        })
    meta.extend([
        {
            "name": "lf_hf_ratio",
            "label_id": "Rasio Energi Rendah/Tinggi (LF/HF)",
            "group": "Indeks Hidro-Akustik",
            "physics": "Meningkat tajam saat tersumbat berat (resonansi <400 Hz dominan atas desis >1.5 kHz).",
        },
        {
            "name": "mid_high_ratio",
            "label_id": "Rasio Energi Menengah/Tinggi (Mid/HF)",
            "group": "Indeks Hidro-Akustik",
            "physics": "Meningkat saat tersumbat sebagian akibat vortex shedding 300-1500 Hz.",
        },
        {
            "name": "low_mid_ratio",
            "label_id": "Rasio Energi Rendah/Menengah (LF/Mid)",
            "group": "Indeks Hidro-Akustik",
            "physics": "Membedakan gurgling sumbatan berat (<300 Hz) vs pusaran sumbatan parsial.",
        },
        {
            "name": "spectral_centroid_mean",
            "label_id": "Spectral Centroid (Rata-rata Hz)",
            "group": "Bentuk Spektral",
            "physics": "Pusat massa frekuensi suara air; turun drastis saat aliran tercekik.",
        },
        {
            "name": "spectral_centroid_std",
            "label_id": "Spectral Centroid (Variasi Hz)",
            "group": "Bentuk Spektral",
            "physics": "Ketidakstabilan pusat frekuensi akibat percikan & gelembung intermiten.",
        },
        {
            "name": "spectral_bandwidth_mean",
            "label_id": "Spectral Bandwidth (Rata-rata Hz)",
            "group": "Bentuk Spektral",
            "physics": "Lebar sebaran frekuensi bunyi aliran air.",
        },
        {
            "name": "spectral_bandwidth_std",
            "label_id": "Spectral Bandwidth (Variasi Hz)",
            "group": "Bentuk Spektral",
            "physics": "Fluktuasi lebar pita spektrum selama jendela pengamatan.",
        },
        {
            "name": "spectral_rolloff_85",
            "label_id": "Spectral Rolloff 85% (Hz)",
            "group": "Bentuk Spektral",
            "physics": "Batas frekuensi yang menampung 85% total energi aliran.",
        },
        {
            "name": "spectral_rolloff_95",
            "label_id": "Spectral Rolloff 95% (Hz)",
            "group": "Bentuk Spektral",
            "physics": "Batas frekuensi tinggi (95% energi); sensitif terhadap hilangnya aliran bebas.",
        },
        {
            "name": "spectral_flatness_mean",
            "label_id": "Spectral Flatness / Wiener Entropy",
            "group": "Bentuk Spektral",
            "physics": "Tinggi pada aliran lancar (pita lebar rata), turun saat ada puncak tonal/resonansi.",
        },
        {
            "name": "spectral_flatness_std",
            "label_id": "Variasi Spectral Flatness",
            "group": "Bentuk Spektral",
            "physics": "Perubahan antara fase berisik merata dan fase resonansi/gelembung.",
        },
        {
            "name": "spectral_entropy_mean",
            "label_id": "Entropi Spektral (Rata-rata)",
            "group": "Bentuk Spektral",
            "physics": "Mengukur keteraturan energi spektrum; turun saat resonansi sumbatan mendominasi.",
        },
        {
            "name": "spectral_entropy_std",
            "label_id": "Entropi Spektral (Variasi)",
            "group": "Bentuk Spektral",
            "physics": "Fluktuasi kompleksitas spektral antar frame 10 ms.",
        },
        {
            "name": "spectral_flux_mean",
            "label_id": "Spectral Flux (Turbulensi Rata-rata)",
            "group": "Bentuk Spektral",
            "physics": "Kecepatan perubahan spektrum; tinggi pada aliran turbulen & percikan sampah.",
        },
        {
            "name": "spectral_flux_std",
            "label_id": "Spectral Flux (Variasi)",
            "group": "Bentuk Spektral",
            "physics": "Ketidakseragaman hentakan turbulensi air.",
        },
        {
            "name": "spectral_flux_p90",
            "label_id": "Spectral Flux Persentil-90 (Lonjakan)",
            "group": "Bentuk Spektral",
            "physics": "Menangkap puncak transien percikan/letupan gelembung terkuat.",
        },
    ])
    contrast_bands = ["40-200 Hz", "200-500 Hz", "500-1k Hz", "1-2k Hz", "2-4k Hz", "4-7.5k Hz"]
    for idx, bname in enumerate(contrast_bands):
        meta.append({
            "name": f"spectral_contrast_{idx}",
            "label_id": f"Kontras Spektral ({bname})",
            "group": "Kontras Spektral",
            "physics": f"Selisih puncak-lembah energi pada pita {bname}; menangkap resonansi tonal.",
        })
    meta.extend([
        {
            "name": "rms_mean",
            "label_id": "Energi RMS Relatif (Rata-rata)",
            "group": "Domain Waktu",
            "physics": "Intensitas akustik rata-rata sinyal ternormalisasi.",
        },
        {
            "name": "rms_std",
            "label_id": "Fluktuasi Energi RMS",
            "group": "Domain Waktu",
            "physics": "Besarnya naik-turun volume aliran air.",
        },
        {
            "name": "rms_cv",
            "label_id": "Koefisien Variasi Amplitudo (RMS CV)",
            "group": "Domain Waktu",
            "physics": "Indikator kuat ketidakstabilan debit; rendah saat lancar, tinggi saat tercekik.",
        },
        {
            "name": "crest_factor",
            "label_id": "Crest Factor (Rasio Puncak/RMS)",
            "group": "Domain Waktu",
            "physics": "Menangkap impuls tajam gelembung udara & percikan pada hambatan.",
        },
        {
            "name": "env_kurtosis",
            "label_id": "Kurtosis Selubung Amplitudo",
            "group": "Domain Waktu",
            "physics": "Mengukur ketajaman letupan/impuls aliran (sangat tinggi saat gurgling).",
        },
        {
            "name": "env_skewness",
            "label_id": "Skewness Selubung Amplitudo",
            "group": "Domain Waktu",
            "physics": "Asimetri distribusi amplitudo akibat semburan aliran terhambat.",
        },
        {
            "name": "zcr_mean",
            "label_id": "Zero-Crossing Rate (Rata-rata)",
            "group": "Domain Waktu",
            "physics": "Kepadatan osilasi frekuensi tinggi; menurun saat aliran tersumbat berat.",
        },
        {
            "name": "zcr_std",
            "label_id": "Zero-Crossing Rate (Variasi)",
            "group": "Domain Waktu",
            "physics": "Fluktuasi frekuensi dominan sesaat pada gelombang suara.",
        },
    ])
    for key, f_lo, f_hi, desc in MODULATION_BANDS:
        meta.append({
            "name": key,
            "label_id": desc,
            "group": "Modulasi & Ritme",
            "physics": f"Kekuatan ritme modulasi amplitudo {f_lo}-{f_hi} Hz (detektor gurgling & pusaran).",
        })
    meta.extend([
        {
            "name": "gurgle_periodicity",
            "label_id": "Periodisitas Gurgling (Autokorelasi)",
            "group": "Modulasi & Ritme",
            "physics": "Keteraturan irama 'glug-glug' (0.67-6.7 Hz) khas pipa tersumbat berat.",
        },
        {
            "name": "intermittency_index",
            "label_id": "Indeks Intermitensi Aliran",
            "group": "Modulasi & Ritme",
            "physics": "Persentase waktu aliran melemah/terputus karena kantong udara & sumbatan.",
        },
        {
            "name": "tonality_peak_ratio",
            "label_id": "Rasio Puncak Resonansi Tonal",
            "group": "Indeks Hidro-Akustik",
            "physics": "Rasio puncak frekuensi dominan terhadap median spektrum (resonansi rongga pipa).",
        },
    ])
    return meta


FEATURE_METADATA: List[Dict[str, str]] = build_feature_metadata()
FEATURE_NAMES: List[str] = [m["name"] for m in FEATURE_METADATA]
FEATURE_MAP: Dict[str, Dict[str, str]] = {m["name"]: m for m in FEATURE_METADATA}


def extract_features_and_telemetry(
    audio: np.ndarray,
    sr: int = SAMPLE_RATE,
    noise_profile: Optional[NoiseProfile] = None,
    silence_dbfs: float = DEFAULT_SILENCE_DBFS,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Extract 111 physics-informed acoustic features + UI visual telemetry.

    Gain normalization is applied internally before spectral extraction so the
    classifier focuses on *acoustic pattern shape* rather than absolute mic
    volume/distance, while absolute loudness is preserved in `signal_quality`.
    """
    raw = np.asarray(audio, dtype=np.float32)
    filtered = preprocess_audio(raw, sr)
    quality = compute_signal_quality(raw, filtered, noise_profile=noise_profile, silence_dbfs=silence_dbfs)

    # STFT before RMS normalization so spectral subtraction matches noise profile scale
    freqs, _, mag_raw = compute_stft_mag(filtered, sr)
    mag = apply_spectral_subtraction(mag_raw, noise_profile)

    # Gain-invariant normalization for pattern recognition
    rms_norm = float(np.sqrt(np.mean(filtered ** 2) + EPS))
    x_norm = filtered / max(rms_norm, 1e-4)
    mag_scale = float(np.sqrt(np.mean(mag ** 2) + EPS))
    mag_n = mag / max(mag_scale, 1e-6)
    power = mag_n ** 2  # shape: (F, T)

    # 1. Mel-Spectrogram & 20 MFCCs + Delta + Delta2
    mel_fb = get_mel_filterbank(sr, N_FFT, N_MELS)
    mel_spec = np.dot(mel_fb, power) + EPS  # (N_MELS, T)
    log_mel = np.log10(mel_spec)
    mfccs = dct(log_mel, type=2, axis=0, norm="ortho")[:N_MFCC]  # (20, T)
    dmfccs = _delta(mfccs[:13])
    ddmfccs = _delta(dmfccs)

    mfcc_mean = np.mean(mfccs, axis=1)
    mfcc_std = np.std(mfccs, axis=1)
    dmfcc_std = np.std(dmfccs, axis=1)
    ddmfcc_std = np.std(ddmfccs, axis=1)

    # 2. 8 Hydro-Acoustic Sub-Band Energy Ratios
    total_power = np.sum(power) + EPS
    subband_ratios = []
    subband_dict = {}
    for key, f_lo, f_hi, _ in HYDRO_SUBBANDS:
        mask = (freqs >= f_lo) & (freqs < f_hi)
        ratio = float(np.sum(power[mask]) / total_power) if np.any(mask) else 0.0
        subband_ratios.append(ratio)
        subband_dict[key] = round(ratio, 4)

    # 3. Physics-Informed Hydro-Acoustic Frequency Ratios (in dB)
    e_lf = float(np.sum(power[(freqs >= 40.0) & (freqs < 400.0)])) + EPS
    e_low300 = float(np.sum(power[(freqs >= 40.0) & (freqs < 300.0)])) + EPS
    e_mid = float(np.sum(power[(freqs >= 300.0) & (freqs < 1500.0)])) + EPS
    e_hf1500 = float(np.sum(power[(freqs >= 1500.0) & (freqs <= 7500.0)])) + EPS
    e_hf2000 = float(np.sum(power[(freqs >= 2000.0) & (freqs <= 7500.0)])) + EPS

    lf_hf_ratio = float(10.0 * np.log10(e_lf / e_hf1500))
    mid_high_ratio = float(10.0 * np.log10(e_mid / e_hf2000))
    low_mid_ratio = float(10.0 * np.log10(e_low300 / e_mid))

    # 4. Spectral Shape & Turbulence Descriptors
    frame_power_sum = np.sum(power, axis=0) + EPS  # (T,)
    prob_spec = power / frame_power_sum[None, :]

    centroid = np.sum(freqs[:, None] * prob_spec, axis=0)
    bandwidth = np.sqrt(np.sum(((freqs[:, None] - centroid[None, :]) ** 2) * prob_spec, axis=0) + EPS)

    cumsum_power = np.cumsum(prob_spec, axis=0)
    idx_85 = np.argmax(cumsum_power >= 0.85, axis=0)
    idx_95 = np.argmax(cumsum_power >= 0.95, axis=0)
    rolloff_85 = float(np.mean(freqs[idx_85]))
    rolloff_95 = float(np.mean(freqs[idx_95]))

    geo_mean = np.exp(np.mean(np.log(power + EPS), axis=0))
    arith_mean = np.mean(power, axis=0) + EPS
    flatness = geo_mean / arith_mean

    spec_entropy = -np.sum(prob_spec * np.log2(prob_spec + EPS), axis=0) / np.log2(power.shape[0])

    # Spectral Flux (positive frame-to-frame normalized magnitude differences)
    mag_frame_norm = mag_n / (np.linalg.norm(mag_n, axis=0, keepdims=True) + EPS)
    if mag_frame_norm.shape[1] > 1:
        diff = np.diff(mag_frame_norm, axis=1)
        flux = np.sqrt(np.sum(np.maximum(diff, 0.0) ** 2, axis=0))
    else:
        flux = np.array([0.0], dtype=np.float32)

    # 6-Band Spectral Contrast (90th percentile - 10th percentile in log power)
    contrast_edges = [40.0, 200.0, 500.0, 1000.0, 2000.0, 4000.0, 7500.0]
    spec_contrasts = []
    mean_log_power = 10.0 * np.log10(np.mean(power, axis=1) + EPS)
    for b in range(6):
        bmask = (freqs >= contrast_edges[b]) & (freqs < contrast_edges[b + 1])
        vals = mean_log_power[bmask]
        if vals.size >= 2:
            spec_contrasts.append(float(np.percentile(vals, 90) - np.percentile(vals, 10)))
        else:
            spec_contrasts.append(0.0)

    # 5. Vectorized Time-Domain & Envelope Modulation Dynamics (100 Hz envelope rate = 10 ms hop)
    n_frames = max(1, x_norm.size // HOP_LENGTH)
    needed = (n_frames - 1) * HOP_LENGTH + WIN_LENGTH
    padded_x = np.pad(x_norm, (0, max(0, needed - x_norm.size)))
    x_frames = np.lib.stride_tricks.sliding_window_view(padded_x, WIN_LENGTH)[::HOP_LENGTH][:n_frames]
    frame_rms = np.sqrt(np.mean(x_frames ** 2, axis=1) + EPS).astype(np.float32)
    signs = np.signbit(x_frames)
    frame_zcr = np.mean(signs[:, 1:] != signs[:, :-1], axis=1).astype(np.float32)

    rms_mean = float(np.mean(frame_rms))
    rms_std = float(np.std(frame_rms))
    rms_cv = float(rms_std / max(rms_mean, EPS))
    crest_factor = float(np.max(np.abs(x_norm)) / max(float(np.sqrt(np.mean(x_norm ** 2) + EPS)), EPS))
    env_kurt = float(kurtosis(frame_rms, fisher=True, bias=False)) if frame_rms.size > 4 else 0.0
    env_skew = float(skew(frame_rms, bias=False)) if frame_rms.size > 4 else 0.0
    zcr_mean = float(np.mean(frame_zcr))
    zcr_std = float(np.std(frame_zcr))

    # Envelope Modulation Spectrum (EMS) at env_sr = sr / HOP_LENGTH = 100 Hz
    env_sr = sr / float(HOP_LENGTH)
    env_centered = frame_rms - rms_mean
    if env_centered.size >= 16:
        win_env = np.hanning(env_centered.size)
        env_fft = np.abs(np.fft.rfft(env_centered * win_env)) ** 2
        env_freqs = np.fft.rfftfreq(env_centered.size, d=1.0 / env_sr)
        env_total = float(np.sum(env_fft[env_freqs >= 0.3])) + EPS
        mod_ratios = []
        for _, m_lo, m_hi, _ in MODULATION_BANDS:
            mmask = (env_freqs >= m_lo) & (env_freqs < m_hi)
            mod_ratios.append(float(np.sum(env_fft[mmask]) / env_total) if np.any(mmask) else 0.0)
    else:
        mod_ratios = [0.0, 0.0, 0.0, 0.0]

    # Gurgling Periodicity via normalized autocorrelation of envelope (lags 0.15s - 1.2s)
    gurgle_periodicity = 0.0
    if env_centered.size >= 30 and float(np.var(env_centered)) > 1e-8:
        ac = np.correlate(env_centered, env_centered, mode="full")
        ac = ac[ac.size // 2 :]
        ac = ac / max(float(ac[0]), EPS)
        lag_min = max(1, int(0.15 * env_sr))
        lag_max = min(ac.size - 1, int(1.20 * env_sr))
        if lag_max > lag_min:
            gurgle_periodicity = float(np.max(ac[lag_min:lag_max]))

    # Intermittency Index (fraction of frames dropping below 45% mean RMS)
    intermittency_index = float(np.mean(frame_rms < (0.45 * rms_mean)))

    # Tonality Peak Ratio in pipe/cavity resonance band (80 - 2000 Hz)
    mean_power_f = np.mean(power, axis=1)
    res_mask = (freqs >= 80.0) & (freqs <= 2000.0)
    res_vals = mean_power_f[res_mask]
    tonality_peak_ratio = float(10.0 * np.log10((np.max(res_vals) + EPS) / (np.median(res_vals) + EPS))) if res_vals.size else 0.0

    # Assemble strictly ordered 111-element feature vector
    feats = np.concatenate([
        mfcc_mean,
        mfcc_std,
        dmfcc_std,
        ddmfcc_std,
        np.array(subband_ratios, dtype=np.float32),
        np.array([
            lf_hf_ratio,
            mid_high_ratio,
            low_mid_ratio,
            float(np.mean(centroid)),
            float(np.std(centroid)),
            float(np.mean(bandwidth)),
            float(np.std(bandwidth)),
            rolloff_85,
            rolloff_95,
            float(np.mean(flatness)),
            float(np.std(flatness)),
            float(np.mean(spec_entropy)),
            float(np.std(spec_entropy)),
            float(np.mean(flux)),
            float(np.std(flux)),
            float(np.percentile(flux, 90)),
        ], dtype=np.float32),
        np.array(spec_contrasts, dtype=np.float32),
        np.array([
            rms_mean,
            rms_std,
            rms_cv,
            crest_factor,
            env_kurt,
            env_skew,
            zcr_mean,
            zcr_std,
        ], dtype=np.float32),
        np.array(mod_ratios, dtype=np.float32),
        np.array([
            gurgle_periodicity,
            intermittency_index,
            tonality_peak_ratio,
        ], dtype=np.float32),
    ]).astype(np.float32)

    feats = np.nan_to_num(feats, nan=0.0, posinf=0.0, neginf=0.0)
    assert feats.shape[0] == len(FEATURE_NAMES), f"Feature count mismatch: {feats.shape[0]} vs {len(FEATURE_NAMES)}"

    # Compact visual telemetry for live dashboard rendering
    # Downsample waveform to 128 points & Mel spectrum mean column (40 bins normalized 0..1)
    wf_idx = np.linspace(0, max(0, filtered.size - 1), 128).astype(int)
    waveform_128 = [round(float(v), 4) for v in filtered[wf_idx]] if filtered.size else [0.0] * 128

    mel_col = np.mean(log_mel, axis=1)
    mel_min, mel_max = float(np.min(mel_col)), float(np.max(mel_col))
    mel_norm = ((mel_col - mel_min) / max(mel_max - mel_min, 1e-4)).clip(0.0, 1.0)

    # Human-interpretable hydro-acoustic physics indicators for Live XAI panel
    # True gurgling requires low-freq modulation (0.5-5 Hz) + deep amplitude surging (rms_cv) + low-freq cavity energy
    lf_share = subband_ratios[0] + subband_ratios[1] + subband_ratios[2]
    depth_factor = float(np.clip((rms_cv - 0.06) / 0.42, 0.0, 1.0))
    lf_factor = float(np.clip(lf_share / 0.45, 0.0, 1.0))
    gurgle_raw = (mod_ratios[0] + mod_ratios[1]) * 0.75 + max(0.0, gurgle_periodicity) * 0.45 + intermittency_index * 0.65
    gurgle_score = float(np.clip(gurgle_raw * (0.25 + 0.75 * depth_factor) * (0.15 + 0.85 * lf_factor), 0.0, 1.0))

    vortex_depth = float(np.clip((rms_cv - 0.05) / 0.25, 0.15, 1.0))
    vortex_score = float(np.clip(((subband_ratios[3] + subband_ratios[4]) * 1.45 + mod_ratios[2] * 0.65) * vortex_depth, 0.0, 1.0))

    telemetry = {
        "signal_quality": quality,
        "subbands": [
            {"key": key, "label": desc.split("(")[0].strip(), "range": f"{int(lo)}-{int(hi)} Hz", "energy": round(val, 4)}
            for (key, lo, hi, desc), val in zip(HYDRO_SUBBANDS, subband_ratios)
        ],
        "mel_column": [round(float(v), 3) for v in mel_norm],
        "waveform": waveform_128,
        "physics": {
            "spectral_centroid_hz": round(float(np.mean(centroid)), 1),
            "spectral_rolloff_hz": round(rolloff_85, 1),
            "lf_hf_ratio_db": round(lf_hf_ratio, 2),
            "mid_high_ratio_db": round(mid_high_ratio, 2),
            "spectral_flux": round(float(np.mean(flux)), 4),
            "spectral_entropy": round(float(np.mean(spec_entropy)), 3),
            "rms_cv": round(rms_cv, 3),
            "crest_factor": round(crest_factor, 2),
            "gurgle_periodicity": round(gurgle_periodicity, 3),
            "intermittency_pct": round(intermittency_index * 100.0, 1),
            "gurgle_index_pct": round(gurgle_score * 100.0, 1),
            "vortex_index_pct": round(vortex_score * 100.0, 1),
            "mod_low_hz_pct": round((mod_ratios[0] + mod_ratios[1]) * 100.0, 1),
            "tonality_db": round(tonality_peak_ratio, 2),
        },
    }
    return feats, telemetry


def extract_features(
    audio: np.ndarray,
    sr: int = SAMPLE_RATE,
    noise_profile: Optional[NoiseProfile] = None,
) -> np.ndarray:
    """Fast wrapper returning only the 111-element feature vector."""
    feats, _ = extract_features_and_telemetry(audio, sr=sr, noise_profile=noise_profile)
    return feats


def slice_audio_windows(
    audio: np.ndarray,
    sr: int = SAMPLE_RATE,
    window_sec: float = 1.5,
    hop_sec: float = 0.35,
) -> List[np.ndarray]:
    """Slice an audio recording into overlapping analysis windows."""
    win_samples = int(round(window_sec * sr))
    hop_samples = max(1, int(round(hop_sec * sr)))
    if audio.size <= win_samples:
        padded = np.pad(audio, (0, max(0, win_samples - audio.size)), mode="wrap")
        return [padded[:win_samples]]

    windows: List[np.ndarray] = []
    pos = 0
    while pos + win_samples <= audio.size:
        windows.append(audio[pos : pos + win_samples])
        pos += hop_samples

    # Include final tail window if substantial audio remains
    if audio.size - pos >= int(0.6 * win_samples):
        windows.append(audio[-win_samples:])
    return windows
