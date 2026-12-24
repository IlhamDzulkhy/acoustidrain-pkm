"""One-click launcher for AcoustiDrain AI Studio.

Automatically bootstraps a physics-simulated starter dataset & trained
Meta-Ensemble model on first launch so the application is immediately ready
to use for live microphone testing or PKM demonstration.
"""

from __future__ import annotations

import argparse
import threading
import time
import webbrowser

import uvicorn

from acoustidrain.config import ACTIVE_MODEL_PATH, ensure_directories
from acoustidrain.dataset import generate_synthetic_demo_dataset, get_dataset_summary
from acoustidrain.ml_engine import train_meta_ensemble


def bootstrap_if_needed() -> None:
    """Ensure a ready-to-use baseline ensemble exists on first run."""
    ensure_directories()
    summary = get_dataset_summary()
    if summary["total_clips"] == 0:
        print("[AcoustiDrain AI] Menyiapkan dataset simulasi fisika awal (30 klip Pipa PVC)...")
        generate_synthetic_demo_dataset(clips_per_class=10, duration_sec=5.0)
    if not ACTIVE_MODEL_PATH.exists():
        print("[AcoustiDrain AI] Melatih 5-Model Meta-Ensemble awal...")
        _, report = train_meta_ensemble(source_filter="all", use_augmentation=True, aug_variants=2)
        acc = report["ensemble_metrics"]["accuracy"] * 100.0
        f1 = report["ensemble_metrics"]["macro_f1"] * 100.0
        print(f"[AcoustiDrain AI] Model siap! Akurasi OOF CV: {acc:.2f}% | Macro-F1: {f1:.2f}%")


def main() -> None:
    parser = argparse.ArgumentParser(description="AcoustiDrain AI — Early Culvert Clogging Detection Server")
    parser.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8088, help="Bind port (default: 8088)")
    parser.add_argument("--no-browser", action="store_true", help="Do not auto-open browser")
    parser.add_argument("--bootstrap-only", action="store_true", help="Bootstrap dataset & model then exit")
    args = parser.parse_args()

    bootstrap_if_needed()
    if args.bootstrap_only:
        return

    url = f"http://{args.host}:{args.port}"
    print(f"\n============================================================")
    print(f"  AcoustiDrain AI Studio berjalan di: {url}")
    print(f"  Tekan Ctrl+C untuk menghentikan server.")
    print(f"============================================================\n")

    if not args.no_browser:
        def _open() -> None:
            time.sleep(1.3)
            webbrowser.open(url)
        threading.Thread(target=_open, daemon=True).start()

    uvicorn.run("acoustidrain.server:app", host=args.host, port=args.port, reload=False)


if __name__ == "__main__":
    main()
