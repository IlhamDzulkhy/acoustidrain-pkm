"""Comprehensive Automated Verification Suite for AcoustiDrain AI."""

from __future__ import annotations

import json
import threading
import time
import urllib.request

import numpy as np
import uvicorn

from acoustidrain.augment import augment_window
from acoustidrain.batch_analyzer import analyze_audio_timeline
from acoustidrain.config import CLASSES, SAMPLE_RATE
from acoustidrain.dataset import generate_synthetic_demo_dataset
from acoustidrain.dsp import (
    FEATURE_NAMES,
    estimate_noise_profile,
    extract_features_and_telemetry,
)
from acoustidrain.ml_engine import AcoustiDrainEnsemble, export_tinyml_header, train_meta_ensemble
from acoustidrain.server import STATE, app
from acoustidrain.simulator import (
    synthesize_ambient_noise,
    synthesize_flow,
    synthesize_progressive_scenario,
)


def test_dsp_features_and_physics_invariants() -> None:
    amb = synthesize_ambient_noise(duration_sec=3.0, sr=SAMPLE_RATE, seed=10)
    nprof = estimate_noise_profile(amb, sr=SAMPLE_RATE, name="test_ambient")

    a_clear = synthesize_flow("lancar", duration_sec=2.0, sr=SAMPLE_RATE, seed=101)
    a_partial = synthesize_flow("tersumbat_sebagian", duration_sec=2.0, sr=SAMPLE_RATE, seed=102)
    a_heavy = synthesize_flow("tersumbat_berat", duration_sec=2.0, sr=SAMPLE_RATE, seed=103)

    f0, t0 = extract_features_and_telemetry(a_clear, sr=SAMPLE_RATE, noise_profile=nprof)
    f1, t1 = extract_features_and_telemetry(a_partial, sr=SAMPLE_RATE, noise_profile=nprof)
    f2, t2 = extract_features_and_telemetry(a_heavy, sr=SAMPLE_RATE, noise_profile=nprof)

    assert f0.shape == (len(FEATURE_NAMES),)
    assert np.all(np.isfinite(f0)) and np.all(np.isfinite(f1)) and np.all(np.isfinite(f2))

    # Physics invariant 1: Heavy blockage shifts energy heavily to low frequencies (higher LF/HF dB)
    assert t2["physics"]["lf_hf_ratio_db"] > t0["physics"]["lf_hf_ratio_db"], (
        f"Expected heavy LF/HF ({t2['physics']['lf_hf_ratio_db']}) > clear ({t0['physics']['lf_hf_ratio_db']})"
    )
    # Physics invariant 2: Clear flow has higher spectral centroid than heavily choked flow
    assert t0["physics"]["spectral_centroid_hz"] > t2["physics"]["spectral_centroid_hz"], (
        f"Expected clear centroid ({t0['physics']['spectral_centroid_hz']}) > heavy ({t2['physics']['spectral_centroid_hz']})"
    )
    # Physics invariant 3: Augmentation produces finite clipped variants
    augs = augment_window(a_partial[: int(1.5 * SAMPLE_RATE)], n_variants=3, rng=np.random.default_rng(7))
    assert len(augs) == 3
    for w in augs:
        assert w.size == int(1.5 * SAMPLE_RATE)
        assert np.all(np.isfinite(w)) and np.max(np.abs(w)) <= 1.0 + 1e-5
    print("[PASS] DSP feature extraction (111 features) & hydro-acoustic physics invariants")


def test_training_and_unseen_inference() -> None:
    generate_synthetic_demo_dataset(clips_per_class=10, duration_sec=5.0, replace_existing_synthetic=True, seed_base=2026)
    ensemble, report = train_meta_ensemble(
        source_filter="all",
        window_sec=1.5,
        hop_sec=0.4,
        use_augmentation=True,
        aug_variants=2,
        random_state=42,
    )

    acc = report["ensemble_metrics"]["accuracy"]
    f1 = report["ensemble_metrics"]["macro_f1"]
    assert report["leakage_safe"] is True
    assert acc >= 0.90, f"Expected OOF CV accuracy >= 0.90, got {acc}"
    assert f1 >= 0.90, f"Expected OOF Macro-F1 >= 0.90, got {f1}"

    # Test on completely unseen seeds
    correct = 0
    total = 0
    for cls in CLASSES:
        for s in range(9000, 9006):
            audio = synthesize_flow(cls, duration_sec=1.5, sr=SAMPLE_RATE, seed=s)
            pred = ensemble.predict_audio(audio, sr=SAMPLE_RATE)
            assert pred["status"] == "active"
            assert pred["inference_ms"] < 250.0
            if pred["predicted_class"] == cls:
                correct += 1
            total += 1
    unseen_acc = correct / total
    assert unseen_acc >= 0.88, f"Expected unseen generalization >= 0.88, got {unseen_acc:.2f}"

    # Verify TinyML C++ header export
    hdr_path = export_tinyml_header(ensemble)
    hdr_text = hdr_path.read_text(encoding="utf-8")
    assert "acoustidrain_predict_edge" in hdr_text and "STATE_TERSUMBAT_BERAT" in hdr_text
    print(f"[PASS] 5-Model Meta-Ensemble OOF Acc={acc*100:.2f}%, F1={f1*100:.2f}%, Unseen={unseen_acc*100:.1f}%, TinyML OK")


def test_progressive_early_warning_lead_time() -> None:
    ensemble = AcoustiDrainEnsemble.load()
    assert ensemble is not None
    prog = synthesize_progressive_scenario(stage_duration_sec=6.0, sr=SAMPLE_RATE, seed=777)
    res = analyze_audio_timeline(prog, ensemble, sr=SAMPLE_RATE, window_sec=1.5, hop_sec=0.4)
    assert res["first_early_warning_sec"] is not None
    assert res["first_critical_blockage_sec"] is not None
    assert res["early_warning_lead_time_sec"] is not None and res["early_warning_lead_time_sec"] >= 2.0, (
        f"Expected positive early-warning lead time >= 2s, got {res['early_warning_lead_time_sec']}"
    )
    print(
        f"[PASS] Progressive Early Warning: early={res['first_early_warning_sec']}s, "
        f"critical={res['first_critical_blockage_sec']}s, lead_time=+{res['early_warning_lead_time_sec']}s"
    )


def test_fastapi_endpoints() -> None:
    # Start real uvicorn server in a background daemon thread and probe all endpoints
    STATE.ensemble = AcoustiDrainEnsemble.load()
    port = 18088
    config = uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning")
    server = uvicorn.Server(config)
    th = threading.Thread(target=server.run, daemon=True)
    th.start()

    base = f"http://127.0.0.1:{port}"
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    for _ in range(40):
        try:
            with opener.open(f"{base}/api/status", timeout=2) as resp:
                if resp.status == 200:
                    break
        except Exception:
            time.sleep(0.15)

    try:
        with opener.open(f"{base}/", timeout=5) as r:
            body = r.read().decode("utf-8")
            assert r.status == 200 and "AcoustiDrain AI" in body

        with opener.open(f"{base}/api/status", timeout=5) as r:
            st = json.loads(r.read().decode("utf-8"))
            assert r.status == 200 and st["model_ready"] is True

        req_sim = urllib.request.Request(f"{base}/api/predict/simulate?condition=tersumbat_berat", method="POST")
        with opener.open(req_sim, timeout=5) as r:
            js = json.loads(r.read().decode("utf-8"))
            assert r.status == 200 and js["status"] == "active" and "smoothed" in js and len(js["xai_reasons"]) >= 2

        with opener.open(f"{base}/api/model/report", timeout=5) as r:
            rep = json.loads(r.read().decode("utf-8"))
            assert r.status == 200 and rep["model_ready"] is True

        with opener.open(f"{base}/api/model/tinyml", timeout=5) as r:
            tiny = r.read().decode("utf-8")
            assert r.status == 200 and "acoustidrain_predict_edge" in tiny

        with opener.open(f"{base}/api/simulate/sample?condition=lancar&duration=2", timeout=5) as r:
            wav_b = r.read()
            assert r.status == 200 and wav_b[:4] == b"RIFF"

        req_batch = urllib.request.Request(
            f"{base}/api/analyze/batch",
            data=b"demo_progressive=true",
            headers={"Content-Type": "application/x-www-form-urlencoded"},
            method="POST",
        )
        with opener.open(req_batch, timeout=15) as r:
            bjs = json.loads(r.read().decode("utf-8"))
            assert r.status == 200 and bjs["ok"] is True and bjs["early_warning_lead_time_sec"] is not None

        with opener.open(f"{base}/api/tracker/export-csv", timeout=5) as r:
            csv_txt = r.read().decode("utf-8")
            assert r.status == 200 and "risk_score" in csv_txt

        print("[PASS] All live FastAPI REST endpoints verified cleanly over HTTP")
    finally:
        server.should_exit = True
        th.join(timeout=3)


if __name__ == "__main__":
    test_dsp_features_and_physics_invariants()
    test_training_and_unseen_inference()
    test_progressive_early_warning_lead_time()
    test_fastapi_endpoints()
    print("\nALL TESTS PASSED SUCCESSFULLY!")
