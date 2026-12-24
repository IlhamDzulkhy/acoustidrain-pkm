"""Physics-Inspired Hydro-Acoustic Water Flow Synthesizer for PVC Culvert Pipes.

Simulates realistic audible soundscapes of water flowing through a PVC pipe
under three hydraulic regimes (plus ambient noise and progressive clogging):
  1. Lancar (Clear Flow): Steady broadband turbulent wall friction & smooth wash.
  2. Tersumbat Sebagian (Partial Blockage): Vortex shedding tonal bands,
     eddy pulsing (4-12 Hz), and impulsive splashing against debris.
  3. Tersumbat Berat (Heavy Blockage): Choked flow, Helmholtz cavity resonance
     (80-320 Hz), intermittent surging, and Minnaert-like gurgling bubble sweeps.
"""

from __future__ import annotations

from typing import Optional

import numpy as np
from scipy.signal import butter, iirpeak, sosfilt, lfilter

from .config import SAMPLE_RATE


def _pink_noise(n: int, rng: np.random.Generator) -> np.ndarray:
    """Generate 1/f pink noise via spectral shaping."""
    white = rng.standard_normal(n)
    spec = np.fft.rfft(white)
    freqs = np.fft.rfftfreq(n, d=1.0 / SAMPLE_RATE)
    scale = 1.0 / np.maximum(freqs, 25.0) ** 0.55
    scale[0] = 0.0
    pink = np.fft.irfft(spec * scale, n=n)
    pink /= max(float(np.std(pink)), 1e-6)
    return pink.astype(np.float32)


def _bandpass(x: np.ndarray, low_hz: float, high_hz: float, order: int = 3, sr: int = SAMPLE_RATE) -> np.ndarray:
    nyq = 0.5 * sr
    lo = np.clip(low_hz / nyq, 0.002, 0.95)
    hi = np.clip(high_hz / nyq, lo + 0.005, 0.98)
    sos = butter(order, [lo, hi], btype="bandpass", output="sos")
    return sosfilt(sos, x).astype(np.float32)


def _resonant_peak(x: np.ndarray, center_hz: float, q: float = 4.0, sr: int = SAMPLE_RATE) -> np.ndarray:
    w0 = np.clip(center_hz / (0.5 * sr), 0.005, 0.95)
    b, a = iirpeak(w0, Q=q)
    return lfilter(b, a, x).astype(np.float32)


def _add_pvc_pipe_acoustics(x: np.ndarray, pipe_res_hz: float, rng: np.random.Generator, sr: int = SAMPLE_RATE) -> np.ndarray:
    """Impart subtle cylindrical PVC pipe wall resonance + ambient urban floor."""
    res1 = _resonant_peak(x, pipe_res_hz, q=3.5, sr=sr)
    res2 = _resonant_peak(x, min(pipe_res_hz * 2.02, 6500.0), q=4.5, sr=sr)
    ambient = _bandpass(_pink_noise(x.size, rng), 50.0, 900.0, order=2, sr=sr)
    ambient_level = float(rng.uniform(0.015, 0.05))
    out = x + 0.14 * res1 + 0.08 * res2 + ambient_level * ambient
    peak = float(np.max(np.abs(out)))
    if peak > 0.0:
        target_peak = float(rng.uniform(0.45, 0.85))
        out = out * (target_peak / peak)
    return out.astype(np.float32)


def synthesize_ambient_noise(duration_sec: float = 3.0, sr: int = SAMPLE_RATE, seed: Optional[int] = None) -> np.ndarray:
    """Synthesize dry culvert / room ambient background noise (distant traffic + AC hum)."""
    rng = np.random.default_rng(seed)
    n = int(round(duration_sec * sr))
    t = np.arange(n, dtype=np.float32) / sr
    pink = _bandpass(_pink_noise(n, rng), 45.0, 1200.0, order=2, sr=sr)
    hum = 0.04 * np.sin(2.0 * np.pi * 50.0 * t) + 0.02 * np.sin(2.0 * np.pi * 100.0 * t)
    sig = 0.018 * pink + 0.006 * hum
    return sig.astype(np.float32)


def synthesize_flow(
    condition: str,
    duration_sec: float = 6.0,
    sr: int = SAMPLE_RATE,
    seed: Optional[int] = None,
) -> np.ndarray:
    """Generate physics-grounded synthetic PVC pipe water flow audio.

    Args:
        condition: One of 'lancar', 'tersumbat_sebagian', 'tersumbat_berat'.
        duration_sec: Clip length in seconds.
        sr: Sample rate (default 16 kHz).
        seed: Optional RNG seed for reproducibility.
    """
    rng = np.random.default_rng(seed)
    n = int(round(duration_sec * sr))
    t = np.arange(n, dtype=np.float32) / sr
    pipe_res_hz = float(rng.uniform(160.0, 290.0))

    if condition == "lancar":
        # Smooth continuous broadband flow: strong 900 Hz - 5.8 kHz wash, stable envelope
        white = rng.standard_normal(n).astype(np.float32)
        pink = _pink_noise(n, rng)
        rush_high = _bandpass(white, float(rng.uniform(1400.0, 2100.0)), float(rng.uniform(5200.0, 6800.0)), order=3, sr=sr)
        rush_mid = _bandpass(pink, float(rng.uniform(550.0, 900.0)), float(rng.uniform(2200.0, 3200.0)), order=3, sr=sr)
        wall_bed = _bandpass(pink, 140.0, 500.0, order=2, sr=sr)

        # Very gentle, smooth turbulent undulation (low variance -> low RMS CV)
        slow_mod = 1.0 + float(rng.uniform(0.05, 0.13)) * np.sin(2.0 * np.pi * float(rng.uniform(0.4, 1.4)) * t + rng.uniform(0, 6.28))
        micro_mod = 1.0 + 0.06 * _bandpass(rng.standard_normal(n).astype(np.float32), 0.5, 4.0, order=2, sr=sr)
        env = np.clip(slow_mod * micro_mod, 0.72, 1.32)

        sig = env * (
            float(rng.uniform(0.55, 0.75)) * rush_high
            + float(rng.uniform(0.42, 0.62)) * rush_mid
            + float(rng.uniform(0.08, 0.16)) * wall_bed
        )
        return _add_pvc_pipe_acoustics(sig, pipe_res_hz, rng, sr)

    if condition == "tersumbat_sebagian":
        # Partial debris obstruction: vortex shedding peaks (400-1400 Hz),
        # eddy pulsing (3.5-11 Hz), and intermittent impulsive splashes.
        white = rng.standard_normal(n).astype(np.float32)
        pink = _pink_noise(n, rng)

        # Reduced smooth high flow + strong turbulent mid-band vortex noise
        rush_high = _bandpass(white, 2000.0, 5600.0, order=3, sr=sr)
        vortex_center = float(rng.uniform(520.0, 1180.0))
        vortex_band = _bandpass(pink, vortex_center * 0.62, vortex_center * 1.48, order=4, sr=sr)
        vortex_tone = _resonant_peak(pink, vortex_center, q=float(rng.uniform(3.5, 6.5)), sr=sr)
        backpressure_low = _bandpass(pink, 110.0, 420.0, order=3, sr=sr)

        # Eddy pulsing envelope (4-11 Hz)
        eddy_freq = float(rng.uniform(4.2, 10.5))
        eddy_env = (
            1.0
            + float(rng.uniform(0.28, 0.45)) * np.sin(2.0 * np.pi * eddy_freq * t + rng.uniform(0, 6.28))
            + 0.22 * np.sin(2.0 * np.pi * (eddy_freq * 0.47) * t + rng.uniform(0, 6.28))
        )
        eddy_env = np.clip(eddy_env, 0.35, 1.75)

        # Impulsive splash / debris chattering events (Poisson rate ~6-14 splashes/sec)
        splash_sig = np.zeros(n, dtype=np.float32)
        n_splashes = int(duration_sec * float(rng.uniform(7.0, 14.0)))
        for _ in range(n_splashes):
            start = int(rng.integers(0, max(1, n - int(0.09 * sr))))
            dur = int(rng.uniform(0.025, 0.085) * sr)
            end = min(n, start + dur)
            tt = np.arange(end - start, dtype=np.float32) / sr
            f_splash = float(rng.uniform(750.0, 2600.0))
            decay = np.exp(-tt / float(rng.uniform(0.012, 0.032)))
            burst_noise = rng.standard_normal(end - start).astype(np.float32)
            burst = decay * (0.6 * np.sin(2.0 * np.pi * f_splash * tt) + 0.7 * burst_noise)
            splash_sig[start:end] += float(rng.uniform(0.35, 0.95)) * burst
        splash_sig = _bandpass(splash_sig, 450.0, 3400.0, order=3, sr=sr)

        sig = (
            eddy_env * (
                float(rng.uniform(0.22, 0.36)) * rush_high
                + float(rng.uniform(0.62, 0.85)) * vortex_band
                + float(rng.uniform(0.25, 0.42)) * vortex_tone
                + float(rng.uniform(0.26, 0.42)) * backpressure_low
            )
            + float(rng.uniform(0.45, 0.75)) * splash_sig
        )
        return _add_pvc_pipe_acoustics(sig, pipe_res_hz, rng, sr)

    if condition == "tersumbat_berat":
        # Heavily clogged / choked culvert: low-frequency Helmholtz cavity resonance
        # (<380 Hz), intermittent choking/surging, and rhythmic air-pocket gurgling.
        pink = _pink_noise(n, rng)
        white = rng.standard_normal(n).astype(np.float32)

        cavity_f0 = float(rng.uniform(95.0, 230.0))
        cavity_low = _bandpass(pink, 55.0, 360.0, order=4, sr=sr)
        cavity_res = _resonant_peak(pink, cavity_f0, q=float(rng.uniform(4.5, 8.0)), sr=sr)
        muffled_mid = _bandpass(pink, 320.0, 1100.0, order=3, sr=sr)
        weak_trickle = _bandpass(white, 1600.0, 4200.0, order=3, sr=sr)

        # Intermittent choked surging gate (aliran terputus-putus, 0.7 - 2.6 Hz)
        surge_hz = float(rng.uniform(0.85, 2.5))
        phase_jitter = 0.6 * np.cumsum(_bandpass(rng.standard_normal(n).astype(np.float32), 0.2, 1.5, order=2, sr=sr)) / sr
        surge_wave = 0.5 + 0.5 * np.sin(2.0 * np.pi * surge_hz * t + phase_jitter + rng.uniform(0, 6.28))
        # Nonlinear shaping creates quiet choked pauses + heavy gulps
        choke_env = (0.14 + 0.86 * (surge_wave ** 2.2)).astype(np.float32)

        # Minnaert bubble / gurgling "glug-glug" events (upward pitch-swept damped sinusoids!)
        gurgle_sig = np.zeros(n, dtype=np.float32)
        gulp_rate = float(rng.uniform(1.8, 4.2))
        cursor = int(rng.uniform(0.05, 0.25) * sr)
        while cursor < n - int(0.14 * sr):
            dur = int(rng.uniform(0.075, 0.16) * sr)
            end = min(n, cursor + dur)
            tt = np.arange(end - cursor, dtype=np.float32) / sr
            f_start = float(rng.uniform(115.0, 260.0))
            f_end = f_start * float(rng.uniform(1.45, 2.35))
            # Instantaneous rising bubble chirp (classic gurgling signature!)
            inst_phase = 2.0 * np.pi * (f_start * tt + 0.5 * (f_end - f_start) * (tt ** 2) / max(tt[-1], 1e-3))
            env_b = np.sin(np.pi * tt / max(tt[-1], 1e-3)) * np.exp(-tt / float(rng.uniform(0.035, 0.075)))
            bubble = env_b * (np.sin(inst_phase) + 0.35 * np.sin(2.0 * inst_phase))
            gurgle_sig[cursor:end] += float(rng.uniform(0.75, 1.35)) * bubble
            step = int((1.0 / gulp_rate) * float(rng.uniform(0.62, 1.38)) * sr)
            cursor += max(int(0.11 * sr), step)

        sig = (
            choke_env * (
                float(rng.uniform(0.85, 1.15)) * cavity_low
                + float(rng.uniform(0.45, 0.72)) * cavity_res
                + float(rng.uniform(0.18, 0.32)) * muffled_mid
                + float(rng.uniform(0.04, 0.11)) * weak_trickle
            )
            + float(rng.uniform(0.85, 1.25)) * gurgle_sig
        )
        return _add_pvc_pipe_acoustics(sig, pipe_res_hz, rng, sr)

    raise ValueError(f"Unknown hydraulic condition: {condition}")


def synthesize_progressive_scenario(
    stage_duration_sec: float = 6.0,
    sr: int = SAMPLE_RATE,
    seed: Optional[int] = 42,
) -> np.ndarray:
    """Synthesize a continuous progressive clogging sequence:
    Lancar -> Tersumbat Sebagian -> Tersumbat Berat with smooth crossfades.
    Ideal for demonstrating early warning lead-time before flood overflow!
    """
    s0 = synthesize_flow("lancar", duration_sec=stage_duration_sec, sr=sr, seed=seed)
    s1 = synthesize_flow("tersumbat_sebagian", duration_sec=stage_duration_sec, sr=sr, seed=None if seed is None else seed + 1)
    s2 = synthesize_flow("tersumbat_berat", duration_sec=stage_duration_sec, sr=sr, seed=None if seed is None else seed + 2)

    fade_n = int(0.8 * sr)
    fade_out = np.linspace(1.0, 0.0, fade_n, dtype=np.float32)
    fade_in = np.linspace(0.0, 1.0, fade_n, dtype=np.float32)

    part01 = np.concatenate([
        s0[:-fade_n],
        s0[-fade_n:] * fade_out + s1[:fade_n] * fade_in,
        s1[fade_n:-fade_n],
        s1[-fade_n:] * fade_out + s2[:fade_n] * fade_in,
        s2[fade_n:],
    ])
    peak = float(np.max(np.abs(part01)))
    if peak > 0.95:
        part01 = part01 * (0.9 / peak)
    return part01.astype(np.float32)
