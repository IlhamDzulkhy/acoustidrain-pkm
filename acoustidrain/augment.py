"""Physics-Preserving Acoustic Data Augmentation for Small-to-Medium PVC Datasets.

Applied strictly inside training splits (never validation/test) so even
15-30 seconds of PVC pipe recording per class trains a noise-robust model.
"""

from __future__ import annotations

from typing import List

import numpy as np
from scipy.signal import lfilter, resample_poly

from .config import SAMPLE_RATE


def _pink_noise(n: int, rng: np.random.Generator) -> np.ndarray:
    white = rng.standard_normal(n)
    spec = np.fft.rfft(white)
    freqs = np.fft.rfftfreq(n, d=1.0 / SAMPLE_RATE)
    scale = 1.0 / np.maximum(freqs, 25.0) ** 0.55
    scale[0] = 0.0
    out = np.fft.irfft(spec * scale, n=n)
    out /= max(float(np.std(out)), 1e-6)
    return out.astype(np.float32)


def _apply_spectral_tilt(x: np.ndarray, alpha: float) -> np.ndarray:
    """Apply subtle spectral tilt simulating mic angle or waterproof membrane variations."""
    if abs(alpha) < 1e-3:
        return x
    if alpha > 0:
        # Gentle high-frequency emphasis
        return lfilter([1.0, -alpha], [1.0], x).astype(np.float32)
    # Gentle low-frequency emphasis (membrane damping)
    a = abs(alpha)
    return lfilter([1.0 - a], [1.0, -a], x).astype(np.float32)


def augment_window(
    window: np.ndarray,
    n_variants: int = 3,
    rng: np.random.Generator | None = None,
) -> List[np.ndarray]:
    """Generate physics-safe augmented copies of an audio analysis window."""
    if rng is None:
        rng = np.random.default_rng()
    n = window.size
    sig_rms = float(np.sqrt(np.mean(window ** 2) + 1e-10))
    variants: List[np.ndarray] = []

    for _ in range(n_variants):
        y = window.copy()

        # 1. Random circular time shift (preserves rhythmic gurgling & modulation)
        shift = int(rng.integers(-n // 4, n // 4))
        y = np.roll(y, shift)

        # 2. Slight flow-velocity / pitch stretch (+/- 5%)
        if rng.random() < 0.65:
            up = int(rng.integers(95, 106))
            stretched = resample_poly(y.astype(np.float64), up, 100).astype(np.float32)
            if stretched.size >= n:
                start = int(rng.integers(0, stretched.size - n + 1))
                y = stretched[start : start + n]
            else:
                y = np.pad(stretched, (0, n - stretched.size), mode="wrap")

        # 3. Subtle spectral tilt (simulates microphone position / waterproofing film)
        if rng.random() < 0.7:
            tilt = float(rng.uniform(-0.28, 0.25))
            y = _apply_spectral_tilt(y, tilt)

        # 4. Urban / ambient pink background noise injection (SNR 12 - 26 dB)
        if rng.random() < 0.85:
            snr_db = float(rng.uniform(12.0, 26.0))
            noise = _pink_noise(n, rng)
            noise_rms = sig_rms / (10.0 ** (snr_db / 20.0))
            y = y + noise * noise_rms

        # 5. Random gain variation (-6 dB to +6 dB)
        gain_db = float(rng.uniform(-6.0, 6.0))
        y = y * (10.0 ** (gain_db / 20.0))
        y = np.clip(y, -1.0, 1.0).astype(np.float32)
        variants.append(y)

    return variants
