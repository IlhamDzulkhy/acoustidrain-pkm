"""Temporal Hysteresis, Predictive Risk Trend Tracker & Early Warning Logger.

Prevents single-frame false alarms from momentary splashes by fusing live
ensemble probabilities over time using Exponential Moving Average (EMA),
tracking blockage progression rate, and recording CSV-exportable telemetry.
"""

from __future__ import annotations

import csv
import io
from collections import deque
from datetime import datetime
from typing import Any, Deque, Dict, List

from .config import CLASS_META, CLASSES


class EarlyWarningTracker:
    """Stateful real-time risk smoothing and flood-precursor alert engine."""

    def __init__(self, ema_alpha: float = 0.45, max_history: int = 400):
        self.ema_alpha = ema_alpha
        self.max_history = max_history
        self.reset()

    def reset(self) -> None:
        self.ema_probs: Dict[str, float] = {c: (1.0 if c == "lancar" else 0.0) for c in CLASSES}
        self.initialized = False
        self.last_state = "hening"
        self.history: Deque[Dict[str, Any]] = deque(maxlen=self.max_history)
        self.alerts: Deque[Dict[str, Any]] = deque(maxlen=80)
        self.consecutive_warning = 0
        self.consecutive_critical = 0

    def update(self, raw_pred: Dict[str, Any]) -> Dict[str, Any]:
        """Apply temporal smoothing to a raw inference dict and emit early-warning metadata."""
        now_str = datetime.now().strftime("%H:%M:%S")
        now_iso = datetime.now().isoformat(timespec="seconds")

        if raw_pred.get("status") == "silent":
            self.consecutive_warning = 0
            self.consecutive_critical = 0
            out = dict(raw_pred)
            out["smoothed"] = {
                "state": "hening",
                "label": "Hening / Tidak Ada Aliran",
                "severity": "idle",
                "color": "#64748b",
                "risk_score": 0.0,
                "probabilities": {c: 0.0 for c in CLASSES},
                "trend": "Menunggu Aliran",
                "trend_delta": 0.0,
                "alarm_active": False,
            }
            out["timestamp"] = now_str
            return out

        probs = raw_pred["probabilities"]
        if not self.initialized:
            self.ema_probs = {c: float(probs[c]) for c in CLASSES}
            self.initialized = True
        else:
            a = self.ema_alpha
            for c in CLASSES:
                self.ema_probs[c] = a * float(probs[c]) + (1.0 - a) * self.ema_probs[c]

        # Normalize smoothed probabilities
        total = sum(self.ema_probs.values()) or 1.0
        sm_probs = {c: round(self.ema_probs[c] / total, 4) for c in CLASSES}
        sm_state = max(CLASSES, key=lambda c: sm_probs[c])
        sm_meta = CLASS_META[sm_state]

        sm_risk = round(
            sm_probs["lancar"] * 0.0
            + sm_probs["tersumbat_sebagian"] * 50.0
            + sm_probs["tersumbat_berat"] * 100.0,
            1,
        )

        # Compute trend compared to ~5 frames ago
        trend = "Stabil"
        trend_delta = 0.0
        if len(self.history) >= 4:
            past_risk = float(self.history[-4]["risk_score"])
            trend_delta = round(sm_risk - past_risk, 1)
            if trend_delta >= 12.0:
                trend = "Meningkat Cepat (Akumulasi Sumbatan!)"
            elif trend_delta >= 4.0:
                trend = "Meningkat"
            elif trend_delta <= -8.0:
                trend = "Membaik / Sumbatan Terurai"

        # Hysteresis confirmation counters
        if sm_state == "tersumbat_berat":
            self.consecutive_critical += 1
            self.consecutive_warning += 1
        elif sm_state == "tersumbat_sebagian":
            self.consecutive_warning += 1
            self.consecutive_critical = 0
        else:
            self.consecutive_warning = 0
            self.consecutive_critical = 0

        alarm_active = self.consecutive_warning >= 2 or sm_risk >= 45.0

        # Emit alert log entry on state escalation
        if sm_state != self.last_state:
            if sm_state == "tersumbat_sebagian":
                self.alerts.appendleft({
                    "time": now_str,
                    "iso": now_iso,
                    "level": "warning",
                    "title": "PERINGATAN DINI: Sumbatan Sebagian Terdeteksi",
                    "detail": f"Indeks Risiko {sm_risk:.0f}% — Pusaran/sampah mulai menghambat pipa PVC sebelum air meluap.",
                })
            elif sm_state == "tersumbat_berat":
                self.alerts.appendleft({
                    "time": now_str,
                    "iso": now_iso,
                    "level": "critical",
                    "title": "BAHAYA KRITIS: Gorong-Gorong Tersumbat Berat!",
                    "detail": f"Indeks Risiko {sm_risk:.0f}% — Pola gurgling & resonansi rongga rendah terdeteksi. Potensi banjir tinggi!",
                })
            elif sm_state == "lancar" and self.last_state in ("tersumbat_sebagian", "tersumbat_berat"):
                self.alerts.appendleft({
                    "time": now_str,
                    "iso": now_iso,
                    "level": "normal",
                    "title": "PEMULIHAN: Aliran Kembali Lancar",
                    "detail": f"Indeks Risiko turun ke {sm_risk:.0f}% — Hambatan pada saluran telah berkurang.",
                })
            self.last_state = sm_state

        ph = raw_pred["telemetry"]["physics"]
        sq = raw_pred["telemetry"]["signal_quality"]
        record = {
            "time": now_str,
            "iso": now_iso,
            "state": sm_state,
            "label": sm_meta["label"],
            "risk_score": sm_risk,
            "p_lancar": sm_probs["lancar"],
            "p_sebagian": sm_probs["tersumbat_sebagian"],
            "p_berat": sm_probs["tersumbat_berat"],
            "centroid_hz": ph["spectral_centroid_hz"],
            "lf_hf_db": ph["lf_hf_ratio_db"],
            "gurgle_pct": ph["gurgle_index_pct"],
            "vortex_pct": ph["vortex_index_pct"],
            "rms_dbfs": sq["rms_dbfs"],
            "snr_db": sq["snr_db"],
        }
        self.history.append(record)

        out = dict(raw_pred)
        out["timestamp"] = now_str
        out["smoothed"] = {
            "state": sm_state,
            "label": sm_meta["label"],
            "severity": sm_meta["severity"],
            "color": sm_meta["color"],
            "risk_score": sm_risk,
            "probabilities": sm_probs,
            "trend": trend,
            "trend_delta": trend_delta,
            "alarm_active": alarm_active,
            "action": sm_meta["action"],
        }
        out["recent_alerts"] = list(self.alerts)[:12]
        return out

    def export_csv(self) -> str:
        """Export live monitoring telemetry log as CSV for PKM experimental tables."""
        buf = io.StringIO()
        fieldnames = [
            "iso",
            "state",
            "label",
            "risk_score",
            "p_lancar",
            "p_sebagian",
            "p_berat",
            "centroid_hz",
            "lf_hf_db",
            "gurgle_pct",
            "vortex_pct",
            "rms_dbfs",
            "snr_db",
        ]
        writer = csv.DictWriter(buf, fieldnames=fieldnames)
        writer.writeheader()
        for row in self.history:
            writer.writerow({k: row.get(k, "") for k in fieldnames})
        return buf.getvalue()
