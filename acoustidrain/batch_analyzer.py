"""Offline / Batch Timeline Analyzer for Long PVC Pipe Audio Recordings.

Slices a recording across time to measure:
  - Second-by-second condition probabilities & Blockage Risk Index (BRI)
  - Exact timestamp of Early Warning detection (Tersumbat Sebagian)
  - Exact timestamp of Critical Blockage detection (Tersumbat Berat)
  - Proactive Early-Warning Lead Time (delta between early & critical states)
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

import numpy as np

from .config import CLASS_META, CLASSES, SAMPLE_RATE
from .dsp import NoiseProfile
from .ml_engine import AcoustiDrainEnsemble
from .tracker import EarlyWarningTracker


def analyze_audio_timeline(
    audio: np.ndarray,
    ensemble: AcoustiDrainEnsemble,
    sr: int = SAMPLE_RATE,
    window_sec: float = 1.5,
    hop_sec: float = 0.4,
    noise_profile: Optional[NoiseProfile] = None,
) -> Dict[str, Any]:
    """Run sliding-window ensemble inference across a full audio file."""
    win_n = int(round(window_sec * sr))
    hop_n = max(1, int(round(hop_sec * sr)))
    duration_sec = round(float(audio.size) / float(sr), 2)

    if audio.size < win_n:
        audio = np.pad(audio, (0, win_n - audio.size), mode="wrap")

    tracker = EarlyWarningTracker(ema_alpha=0.55)
    timeline: List[Dict[str, Any]] = []
    pos = 0
    while pos + win_n <= audio.size:
        seg = audio[pos : pos + win_n]
        center_t = round((pos + 0.5 * win_n) / float(sr), 2)
        raw = ensemble.predict_audio(seg, sr=sr, noise_profile=noise_profile)
        tracked = tracker.update(raw)
        sm = tracked["smoothed"]
        ph = raw["telemetry"]["physics"]
        timeline.append({
            "t_sec": center_t,
            "state": sm["state"],
            "label": sm["label"],
            "color": sm["color"],
            "risk_score": sm["risk_score"],
            "p_lancar": sm["probabilities"].get("lancar", 0.0),
            "p_sebagian": sm["probabilities"].get("tersumbat_sebagian", 0.0),
            "p_berat": sm["probabilities"].get("tersumbat_berat", 0.0),
            "centroid_hz": ph["spectral_centroid_hz"],
            "lf_hf_db": ph["lf_hf_ratio_db"],
            "gurgle_pct": ph["gurgle_index_pct"],
            "vortex_pct": ph["vortex_index_pct"],
            "is_anomaly": raw["anomaly"]["is_anomaly"],
        })
        pos += hop_n

    # Compute summary statistics & early-warning lead time
    counts = {c: 0 for c in CLASSES}
    counts["hening"] = 0
    first_partial_t: Optional[float] = None
    first_heavy_t: Optional[float] = None
    peak_risk = 0.0

    for pt in timeline:
        st = pt["state"]
        counts[st] = counts.get(st, 0) + 1
        peak_risk = max(peak_risk, float(pt["risk_score"]))
        if first_partial_t is None and st in ("tersumbat_sebagian", "tersumbat_berat"):
            first_partial_t = pt["t_sec"]
        if first_heavy_t is None and st == "tersumbat_berat":
            first_heavy_t = pt["t_sec"]

    lead_time_sec = None
    if first_partial_t is not None and first_heavy_t is not None and first_heavy_t >= first_partial_t:
        lead_time_sec = round(first_heavy_t - first_partial_t, 2)

    active_total = max(1, sum(counts[c] for c in CLASSES))
    distribution_pct = {c: round(100.0 * counts[c] / active_total, 1) for c in CLASSES}
    dominant_cls = max(CLASSES, key=lambda c: counts[c]) if timeline else "lancar"

    return {
        "duration_sec": duration_sec,
        "n_windows": len(timeline),
        "window_sec": window_sec,
        "hop_sec": hop_sec,
        "dominant_class": dominant_cls,
        "dominant_label": CLASS_META[dominant_cls]["label"],
        "peak_risk_score": round(peak_risk, 1),
        "first_early_warning_sec": first_partial_t,
        "first_critical_blockage_sec": first_heavy_t,
        "early_warning_lead_time_sec": lead_time_sec,
        "distribution_pct": distribution_pct,
        "timeline": timeline,
    }
