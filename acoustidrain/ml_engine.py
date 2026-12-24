"""Multi-Model Hydro-Acoustic Meta-Ensemble ML Engine, XAI, and Edge Exporter.

Combines 5 diverse machine learning architectures into a CV-weighted Meta-Ensemble
powered by our zero-dependency NumPy+SciPy SOTA core (`ml_core.py`):
  1. RandomForest        (Bagged Decision Trees)
  2. ExtraTrees          (Extremely Randomized Subspace Forest)
  3. GradientBoosting    (Multi-class Softmax Gradient Boosted Trees)
  4. RBF_Kernel_SVM      (RBF-Kernel Smooth-SVM via L-BFGS-B)
  5. DeepMLP_NeuralNet   (3-Hidden-Layer Neural Net with AdamW + Cosine LR)
  + Shrinkage QDA + Mahalanobis Distance Out-of-Distribution (OOD) Guard
  + SVD 2D Acoustic Radar Projection & Distilled ESP32 TinyML C++ Header
"""

from __future__ import annotations

import json
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import joblib
import numpy as np

from .augment import augment_window
from .config import (
    ACTIVE_MODEL_PATH,
    ACTIVE_REPORT_PATH,
    CLASS_META,
    CLASSES,
    DEFAULT_HOP_SEC,
    DEFAULT_WINDOW_SEC,
    EXPORTS_DIR,
    SAMPLE_RATE,
    ensure_directories,
)
from .dataset import load_windowed_dataset
from .dsp import (
    FEATURE_MAP,
    FEATURE_NAMES,
    NoiseProfile,
    extract_features,
    extract_features_and_telemetry,
)
from .ml_core import (
    DeepMLPClassifier,
    DistilledCARTTree,
    ForestEnsembleClassifier,
    GradientBoostedClassifier,
    NumpyPCA,
    RBFKernelClassifier,
    ShrinkageQDAClassifier,
    _TreeNode,
    compute_classification_metrics,
    stratified_group_kfold_splits,
    stratified_kfold_splits,
)


def _build_base_models(random_state: int = 42) -> Dict[str, Any]:
    """Instantiate 5 diverse SOTA model families tuned for speed & accuracy."""
    return {
        "RandomForest": ForestEnsembleClassifier(
            n_estimators=36,
            max_depth=9,
            min_samples_leaf=1,
            randomized=False,
            bootstrap=True,
            random_state=random_state,
        ),
        "ExtraTrees": ForestEnsembleClassifier(
            n_estimators=44,
            max_depth=10,
            min_samples_leaf=1,
            randomized=True,
            bootstrap=False,
            random_state=random_state + 101,
        ),
        "GradientBoosting": GradientBoostedClassifier(
            n_estimators=26,
            learning_rate=0.16,
            max_depth=3,
            subsample=0.82,
            random_state=random_state + 202,
        ),
        "SVM_RBF": RBFKernelClassifier(
            C=5.0,
            max_anchors=280,
            random_state=random_state + 303,
        ),
        "MLP_NeuralNet": DeepMLPClassifier(
            hidden_sizes=(128, 64, 32),
            epochs=85,
            batch_size=64,
            lr=3.8e-3,
            weight_decay=1.5e-3,
            label_smoothing=0.03,
            random_state=random_state + 404,
        ),
    }


def _format_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, Any]:
    m = compute_classification_metrics(y_true, y_pred, n_classes=len(CLASSES))
    p_arr, r_arr, f_arr, s_arr = m.pop("per_class_arrays")
    per_class = {}
    for idx, cls in enumerate(CLASSES):
        per_class[cls] = {
            "label": CLASS_META[cls]["label"],
            "precision": round(float(p_arr[idx]), 4),
            "recall": round(float(r_arr[idx]), 4),
            "f1": round(float(f_arr[idx]), 4),
            "support": int(s_arr[idx]),
        }
    m["per_class"] = per_class
    return m


def _extract_batch(windows: List[np.ndarray], noise_profile: Optional[NoiseProfile]) -> np.ndarray:
    return np.vstack([extract_features(w, sr=SAMPLE_RATE, noise_profile=noise_profile) for w in windows]).astype(np.float32)


def _augment_training_set(
    windows: List[np.ndarray],
    labels: np.ndarray,
    n_variants: int,
    noise_profile: Optional[NoiseProfile],
    seed: int,
) -> Tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    all_feats = []
    all_labels = []
    for w, y in zip(windows, labels):
        all_feats.append(extract_features(w, sr=SAMPLE_RATE, noise_profile=noise_profile))
        all_labels.append(int(y))
        if n_variants > 0:
            for aug_w in augment_window(w, n_variants=n_variants, rng=rng):
                all_feats.append(extract_features(aug_w, sr=SAMPLE_RATE, noise_profile=noise_profile))
                all_labels.append(int(y))
    return np.vstack(all_feats).astype(np.float32), np.array(all_labels, dtype=np.int32)


class AcoustiDrainEnsemble:
    """Loaded meta-ensemble bundle with live inference, XAI, Mahalanobis OOD guard, and PCA map."""

    def __init__(self, bundle: Dict[str, Any]):
        self.bundle = bundle
        self.models: Dict[str, Any] = bundle["models"]
        self.weights: Dict[str, float] = bundle["weights"]
        self.ood_guard: ShrinkageQDAClassifier = bundle["ood_guard"]
        self.pca: NumpyPCA = bundle["pca"]
        self.class_feature_means: Dict[str, np.ndarray] = bundle["class_feature_means"]
        self.class_feature_stds: Dict[str, np.ndarray] = bundle["class_feature_stds"]
        self.global_feature_importances: List[Dict[str, Any]] = bundle["feature_importances"]
        self.report: Dict[str, Any] = bundle["report"]
        self.feature_names: List[str] = bundle["feature_names"]
        self.window_sec: float = float(bundle.get("window_sec", DEFAULT_WINDOW_SEC))

    def predict_from_features(self, feat_vec: np.ndarray, telemetry: Dict[str, Any]) -> Dict[str, Any]:
        """Run full multi-model ensemble inference + Mahalanobis OOD guard + Live XAI + 2D PCA."""
        t0 = time.perf_counter()
        x = np.asarray(feat_vec, dtype=np.float64).reshape(1, -1)

        if telemetry["signal_quality"]["is_silent"]:
            return {
                "status": "silent",
                "predicted_class": "hening",
                "predicted_label": "Hening / Tidak Ada Aliran",
                "severity": "idle",
                "color": "#64748b",
                "confidence": 1.0,
                "probabilities": {c: 0.0 for c in CLASSES},
                "risk_score": 0.0,
                "model_votes": {},
                "anomaly": {"is_anomaly": False, "score": 0.0, "note": "Pipa hening / tidak ada aliran air."},
                "pca_point": None,
                "xai_reasons": [
                    "Level audio berada di bawah ambang aktivitas aliran air (pipa kering atau aliran berhenti)."
                ],
                "action": "Menunggu aliran air terdeteksi pada pipa PVC.",
                "telemetry": telemetry,
                "inference_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            }

        blended = np.zeros(len(CLASSES), dtype=np.float64)
        model_votes: Dict[str, Dict[str, Any]] = {}
        weight_sum = 0.0

        for name, clf in self.models.items():
            w = float(self.weights.get(name, 0.2))
            probs = clf.predict_proba(x)[0]
            blended += w * probs
            weight_sum += w
            top_idx = int(np.argmax(probs))
            model_votes[name] = {
                "predicted_class": CLASSES[top_idx],
                "predicted_label": CLASS_META[CLASSES[top_idx]]["label"],
                "confidence": round(float(probs[top_idx]), 4),
                "weight": round(w, 3),
            }

        blended = blended / max(weight_sum, 1e-8)
        pred_idx = int(np.argmax(blended))
        pred_key = CLASSES[pred_idx]
        meta = CLASS_META[pred_key]

        risk_score = float(
            blended[0] * CLASS_META["lancar"]["risk_weight"]
            + blended[1] * CLASS_META["tersumbat_sebagian"]["risk_weight"]
            + blended[2] * CLASS_META["tersumbat_berat"]["risk_weight"]
        )

        # Mahalanobis Out-of-Distribution (OOD) Guard
        ood_flags, ood_scores = self.ood_guard.ood_score(x)
        is_anomaly = bool(ood_flags[0])
        ood_raw = float(ood_scores[0])
        anomaly_note = (
            "Peringatan: Pola akustik berada di luar distribusi latih (mungkin suara luar/ketukan pipa)."
            if is_anomaly
            else "Pola akustik konsisten dengan distribusi aliran air terlatih."
        )

        # 2D Acoustic Radar coordinates
        pca_xy = self.pca.transform(x)[0]
        pca_point = {"x": round(float(pca_xy[0]), 3), "y": round(float(pca_xy[1]), 3)}

        xai_reasons = self._explain_prediction(feat_vec, pred_key, telemetry)

        agree_count = sum(1 for v in model_votes.values() if v["predicted_class"] == pred_key)
        consensus_pct = round(100.0 * agree_count / max(1, len(model_votes)), 1)

        return {
            "status": "active",
            "predicted_class": pred_key,
            "predicted_label": meta["label"],
            "severity": meta["severity"],
            "color": meta["color"],
            "confidence": round(float(blended[pred_idx]), 4),
            "consensus_pct": consensus_pct,
            "probabilities": {CLASSES[i]: round(float(blended[i]), 4) for i in range(len(CLASSES))},
            "risk_score": round(risk_score, 1),
            "model_votes": model_votes,
            "anomaly": {
                "is_anomaly": is_anomaly,
                "score": round(ood_raw, 4),
                "note": anomaly_note,
            },
            "pca_point": pca_point,
            "xai_reasons": xai_reasons,
            "action": meta["action"],
            "short_desc": meta["short_desc"],
            "telemetry": telemetry,
            "inference_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }

    def predict_audio(
        self,
        audio: np.ndarray,
        sr: int = SAMPLE_RATE,
        noise_profile: Optional[NoiseProfile] = None,
        silence_dbfs: float = -48.0,
    ) -> Dict[str, Any]:
        feats, telemetry = extract_features_and_telemetry(
            audio, sr=sr, noise_profile=noise_profile, silence_dbfs=silence_dbfs
        )
        return self.predict_from_features(feats, telemetry)

    def _explain_prediction(
        self, feat_vec: np.ndarray, pred_key: str, telemetry: Dict[str, Any]
    ) -> List[str]:
        reasons: List[str] = []
        ph = telemetry["physics"]
        lancar_mean = self.class_feature_means.get("lancar")
        lancar_std = self.class_feature_stds.get("lancar")

        if pred_key == "tersumbat_berat":
            reasons.append(
                f"Rasio frekuensi rendah/tinggi (LF/HF = {ph['lf_hf_ratio_db']:+.1f} dB) & pusat frekuensi rendah ({ph['spectral_centroid_hz']:.0f} Hz) menandakan aliran tercekik dan resonansi rongga pipa."
            )
            reasons.append(
                f"Indeks Gurgling mencapai {ph['gurgle_index_pct']:.0f}% (modulasi 0.5–5 Hz: {ph['mod_low_hz_pct']:.0f}%, intermitensi: {ph['intermittency_pct']:.0f}%) — khas kantong udara 'glug-glug' akibat sumbatan berat."
            )
        elif pred_key == "tersumbat_sebagian":
            reasons.append(
                f"Indeks Pusaran / Vortex ({ph['vortex_index_pct']:.0f}%) dan rasio Mid/High ({ph['mid_high_ratio_db']:+.1f} dB) meningkat — menandakan air menabrak hambatan parsial di dalam pipa."
            )
            reasons.append(
                f"Fluktuasi amplitudo (RMS CV = {ph['rms_cv']:.2f}) dan Spectral Flux ({ph['spectral_flux']:.3f}) menunjukkan turbulensi serta percikan tidak merata akibat penumpukan sampah awal."
            )
        else:
            reasons.append(
                f"Spektrum aliran stabil pada frekuensi menengah-tinggi (Centroid {ph['spectral_centroid_hz']:.0f} Hz, Entropi {ph['spectral_entropy']:.2f}) tanpa dominasi resonansi sumbatan."
            )
            reasons.append(
                f"Fluktuasi aliran rendah (RMS CV = {ph['rms_cv']:.2f}, Intermitensi = {ph['intermittency_pct']:.0f}%) menunjukkan debit air mengalir lancar dan kontinyu."
            )

        if lancar_mean is not None and lancar_std is not None and pred_key != "lancar":
            key_indices = [
                FEATURE_NAMES.index(k)
                for k in ["lf_hf_ratio", "mid_high_ratio", "spectral_centroid_mean", "rms_cv", "mod_gurgle_mid", "intermittency_index", "spectral_flux_mean"]
                if k in FEATURE_NAMES
            ]
            best_z = 0.0
            best_desc = ""
            for idx in key_indices:
                z = (float(feat_vec[idx]) - float(lancar_mean[idx])) / max(float(lancar_std[idx]), 1e-4)
                if abs(z) > abs(best_z):
                    best_z = z
                    fname = FEATURE_NAMES[idx]
                    label_id = FEATURE_MAP[fname]["label_id"]
                    direction = "lebih tinggi" if z > 0 else "lebih rendah"
                    best_desc = f"Deviasi terbesar dari baseline Lancar: {label_id} ({abs(z):.1f} sigma {direction})."
            if best_desc:
                reasons.append(best_desc)

        return reasons

    def save(self, path: Path = ACTIVE_MODEL_PATH) -> Path:
        ensure_directories()
        joblib.dump(self.bundle, path, compress=3)
        ACTIVE_REPORT_PATH.write_text(json.dumps(self.report, indent=2, ensure_ascii=False), encoding="utf-8")
        return path

    @classmethod
    def load(cls, path: Path = ACTIVE_MODEL_PATH) -> Optional["AcoustiDrainEnsemble"]:
        if not path.exists():
            return None
        bundle = joblib.load(path)
        return cls(bundle)


def train_meta_ensemble(
    source_filter: str = "all",
    window_sec: float = DEFAULT_WINDOW_SEC,
    hop_sec: float = DEFAULT_HOP_SEC,
    use_augmentation: bool = True,
    aug_variants: int = 2,
    noise_profile: Optional[NoiseProfile] = None,
    random_state: int = 42,
) -> Tuple[AcoustiDrainEnsemble, Dict[str, Any]]:
    """Train, cross-validate (anti-leakage), benchmark, and persist the 5-Model Meta-Ensemble."""
    t_start = time.perf_counter()
    ensure_directories()

    windows, y, groups, clip_ids = load_windowed_dataset(
        source_filter=source_filter,
        window_sec=window_sec,
        hop_sec=hop_sec,
        noise_profile=noise_profile,
    )

    unique_classes = set(int(c) for c in np.unique(y))
    if len(unique_classes) < 3:
        missing = [CLASS_META[CLASSES[i]]["label"] for i in range(3) if i not in unique_classes]
        raise ValueError(
            f"Dataset belum lengkap! Kelas yang masih kosong: {', '.join(missing)}. "
            "Rekam atau generate minimal 2 klip untuk setiap kondisi (Lancar, Tersumbat Sebagian, Tersumbat Berat)."
        )

    clips_per_class = [len(set(groups[y == i].tolist())) for i in range(3)]
    min_clips_per_class = min(clips_per_class)
    if min_clips_per_class >= 3:
        n_splits = min(5, min_clips_per_class)
        split_iter = stratified_group_kfold_splits(y, groups, n_splits=n_splits)
        cv_strategy = f"StratifiedGroupKFold ({n_splits}-Fold per Rekaman — Bebas Data Leakage)"
        leakage_safe = True
    else:
        n_splits = min(5, int(min(np.sum(y == i) for i in range(3))))
        if n_splits < 2:
            raise ValueError("Jumlah jendela audio terlalu sedikit untuk pelatihan. Rekam minimal 3 detik per kondisi.")
        split_iter = stratified_kfold_splits(y, n_splits=n_splits, random_state=random_state)
        cv_strategy = f"StratifiedKFold ({n_splits}-Fold — Rekomendasi: tambah ≥3 rekaman terpisah per kelas)"
        leakage_safe = False

    X_clean = _extract_batch(windows, noise_profile=noise_profile)

    # Pre-compute per-window augmented features once (strictly window-local, zero cross-fold leakage!)
    aug_bank_X: Optional[List[np.ndarray]] = None
    if use_augmentation and aug_variants > 0:
        rng_aug = np.random.default_rng(random_state + 777)
        aug_bank_X = []
        for w in windows:
            augs = augment_window(w, n_variants=aug_variants, rng=rng_aug)
            aug_bank_X.append(
                np.vstack([extract_features(aw, sr=SAMPLE_RATE, noise_profile=noise_profile) for aw in augs]).astype(np.float32)
            )

    def _gather_train_fold(indices: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        if aug_bank_X is None:
            return X_clean[indices], y[indices]
        parts_x = [X_clean[indices]]
        parts_y = [y[indices]]
        for idx in indices:
            ax = aug_bank_X[int(idx)]
            parts_x.append(ax)
            parts_y.append(np.full(ax.shape[0], int(y[int(idx)]), dtype=np.int32))
        return np.vstack(parts_x).astype(np.float32), np.concatenate(parts_y).astype(np.int32)

    model_names = list(_build_base_models(random_state).keys())
    oof_probs: Dict[str, np.ndarray] = {m: np.zeros((len(y), 3), dtype=np.float64) for m in model_names}
    infer_times: Dict[str, List[float]] = {m: [] for m in model_names}

    for fold_idx, (tr_idx, va_idx) in enumerate(split_iter):
        X_tr, y_tr_aug = _gather_train_fold(tr_idx)
        X_va = X_clean[va_idx]
        fold_models = _build_base_models(random_state + fold_idx * 13)

        for name, clf in fold_models.items():
            clf.fit(X_tr, y_tr_aug)
            t0 = time.perf_counter()
            probs = clf.predict_proba(X_va)
            elapsed_ms = (time.perf_counter() - t0) * 1000.0 / max(1, len(va_idx))
            infer_times[name].append(elapsed_ms)
            oof_probs[name][va_idx] = probs

    # Benchmark each base learner
    leaderboard: List[Dict[str, Any]] = []
    f1_scores: Dict[str, float] = {}
    for name in model_names:
        y_pred = np.argmax(oof_probs[name], axis=1)
        m = _format_metrics(y, y_pred)
        f1_scores[name] = m["macro_f1"]
        leaderboard.append({
            "model": name,
            "is_ensemble": False,
            "accuracy": m["accuracy"],
            "macro_f1": m["macro_f1"],
            "macro_precision": m["macro_precision"],
            "macro_recall": m["macro_recall"],
            "avg_inference_ms": round(float(np.mean(infer_times[name])), 3),
        })

    # Softmax-sharpened Macro-F1 Ensemble Weights
    f1_vec = np.array([f1_scores[n] for n in model_names], dtype=np.float64)
    shifted = (f1_vec - np.max(f1_vec)) * 12.0
    raw_w = np.exp(shifted)
    norm_w = raw_w / np.sum(raw_w)
    weights = {n: float(w) for n, w in zip(model_names, norm_w)}

    ens_oof = np.zeros((len(y), 3), dtype=np.float64)
    for name in model_names:
        ens_oof += weights[name] * oof_probs[name]
    ens_pred = np.argmax(ens_oof, axis=1)
    ens_metrics = _format_metrics(y, ens_pred)

    total_ens_ms = round(sum(float(np.mean(infer_times[n])) for n in model_names), 3)
    leaderboard.append({
        "model": "AcoustiDrain Meta-Ensemble (5-Model)",
        "is_ensemble": True,
        "accuracy": ens_metrics["accuracy"],
        "macro_f1": ens_metrics["macro_f1"],
        "macro_precision": ens_metrics["macro_precision"],
        "macro_recall": ens_metrics["macro_recall"],
        "avg_inference_ms": total_ens_ms,
    })
    leaderboard.sort(key=lambda r: (r["macro_f1"], r["accuracy"]), reverse=True)

    # Refit final production models on 100% of dataset
    X_full, y_full = _gather_train_fold(np.arange(len(y)))

    final_models = _build_base_models(random_state)
    for clf in final_models.values():
        clf.fit(X_full, y_full)

    # Fit Mahalanobis Out-of-Distribution (OOD) Guard on clean features
    ood_guard = ShrinkageQDAClassifier(reg_alpha=0.28).fit(X_clean, y)

    # Fit Exact SVD 2D Acoustic Radar Projection
    pca = NumpyPCA(n_components=2)
    coords_2d = pca.fit_transform(X_clean)
    var_ratio = pca.explained_variance_ratio_

    step = max(1, len(y) // 240)
    pca_points = [
        {
            "x": round(float(coords_2d[i, 0]), 3),
            "y": round(float(coords_2d[i, 1]), 3),
            "class": CLASSES[int(y[i])],
            "label": CLASS_META[CLASSES[int(y[i])]]["label"],
            "clip_id": clip_ids[i],
        }
        for i in range(0, len(y), step)
    ]

    # Global Feature Importances (averaged across RandomForest, ExtraTrees, and GradientBoosting)
    rf_imp = final_models["RandomForest"].feature_importances_
    et_imp = final_models["ExtraTrees"].feature_importances_
    gb_imp = final_models["GradientBoosting"].feature_importances_
    avg_imp = (rf_imp + et_imp + gb_imp) / 3.0
    top_idx = np.argsort(avg_imp)[::-1][:15]
    feature_importances = []
    for idx in top_idx:
        fname = FEATURE_NAMES[int(idx)]
        fmeta = FEATURE_MAP[fname]
        feature_importances.append({
            "name": fname,
            "label_id": fmeta["label_id"],
            "group": fmeta["group"],
            "physics": fmeta["physics"],
            "importance": round(float(avg_imp[idx]), 5),
        })

    # Per-class baseline stats for live XAI Z-score reasons
    class_feature_means = {}
    class_feature_stds = {}
    for c_idx, cls in enumerate(CLASSES):
        c_rows = X_clean[y == c_idx]
        class_feature_means[cls] = np.mean(c_rows, axis=0).astype(np.float32)
        class_feature_stds[cls] = np.std(c_rows, axis=0).astype(np.float32)

    # Distill lightweight TinyML Decision Tree on 16 ESP32-friendly hydro-acoustic features
    tiny_features_names = [
        "lf_hf_ratio",
        "mid_high_ratio",
        "low_mid_ratio",
        "spectral_centroid_mean",
        "spectral_rolloff_85",
        "spectral_flatness_mean",
        "spectral_entropy_mean",
        "spectral_flux_mean",
        "rms_cv",
        "crest_factor",
        "zcr_mean",
        "mod_gulp_slow",
        "mod_gurgle_mid",
        "mod_eddy_pulse",
        "gurgle_periodicity",
        "intermittency_index",
    ]
    tiny_idx = [FEATURE_NAMES.index(fn) for fn in tiny_features_names]
    tiny_tree = DistilledCARTTree(
        max_depth=5, min_samples_leaf=3, randomized=False, n_thresholds=16, random_state=random_state
    )
    tiny_tree.fit(X_full[:, tiny_idx], y_full)
    tiny_acc = compute_classification_metrics(y, tiny_tree.predict(X_clean[:, tiny_idx]))["accuracy"]

    train_duration_sec = round(time.perf_counter() - t_start, 2)

    report = {
        "trained_at": datetime.now().isoformat(timespec="seconds"),
        "source_filter": source_filter,
        "cv_strategy": cv_strategy,
        "leakage_safe": leakage_safe,
        "window_sec": window_sec,
        "hop_sec": hop_sec,
        "use_augmentation": use_augmentation,
        "aug_variants": aug_variants if use_augmentation else 0,
        "n_recordings": int(len(set(clip_ids))),
        "n_windows_clean": int(len(y)),
        "n_windows_trained": int(len(y_full)),
        "n_features": len(FEATURE_NAMES),
        "train_duration_sec": train_duration_sec,
        "ensemble_weights": {k: round(v, 4) for k, v in weights.items()},
        "ensemble_metrics": ens_metrics,
        "leaderboard": leaderboard,
        "feature_importances": feature_importances,
        "pca_variance_explained": [round(float(var_ratio[0]), 4), round(float(var_ratio[1]), 4)],
        "pca_points": pca_points,
        "tinyml_distilled_accuracy": tiny_acc,
        "tinyml_features": tiny_features_names,
    }

    bundle = {
        "models": final_models,
        "weights": weights,
        "ood_guard": ood_guard,
        "pca": pca,
        "class_feature_means": class_feature_means,
        "class_feature_stds": class_feature_stds,
        "feature_importances": feature_importances,
        "tiny_tree": tiny_tree,
        "tiny_features_names": tiny_features_names,
        "feature_names": FEATURE_NAMES,
        "window_sec": window_sec,
        "report": report,
    }

    ensemble = AcoustiDrainEnsemble(bundle)
    ensemble.save()
    export_tinyml_header(ensemble)
    return ensemble, report


def export_tinyml_header(ensemble: AcoustiDrainEnsemble, out_path: Optional[Path] = None) -> Path:
    """Export distilled Decision Tree classifier as a zero-dependency C++ header for ESP32/Arduino."""
    ensure_directories()
    target = out_path or (EXPORTS_DIR / "acoustidrain_tinyml.h")
    tree_clf: DistilledCARTTree = ensemble.bundle["tiny_tree"]
    feat_names: List[str] = ensemble.bundle["tiny_features_names"]

    lines = [
        "// ============================================================================",
        "// AcoustiDrain AI — Distilled TinyML Edge Classifier (Auto-Generated)",
        f"// Generated: {datetime.now().isoformat(timespec='seconds')}",
        "// Target Hardware: ESP32 / STM32 / Arduino + INMP441 I2S MEMS Microphone",
        f"// Distilled Accuracy on 16 Lightweight Hydro-Acoustic Features: {ensemble.report.get('tinyml_distilled_accuracy', 0)*100:.1f}%",
        "// Classes: 0 = LANCAR, 1 = TERSUMBAT_SEBAGIAN, 2 = TERSUMBAT_BERAT",
        "// ============================================================================",
        "#pragma once",
        "#include <stdint.h>",
        "",
        "enum CulvertState : uint8_t {",
        "  STATE_LANCAR = 0,",
        "  STATE_TERSUMBAT_SEBAGIAN = 1,",
        "  STATE_TERSUMBAT_BERAT = 2",
        "};",
        "",
        f"static const int ACOUSTIDRAIN_NUM_FEATURES = {len(feat_names)};",
        "// Expected feature array order:",
    ]
    for i, fn in enumerate(feat_names):
        lines.append(f"//   f[{i:2d}] = {fn}")
    lines.extend([
        "",
        "inline CulvertState acoustidrain_predict_edge(const float* f) {",
    ])

    enum_names = ["STATE_LANCAR", "STATE_TERSUMBAT_SEBAGIAN", "STATE_TERSUMBAT_BERAT"]

    def recurse(node: Optional[_TreeNode], depth: int) -> None:
        indent = "  " * depth
        if node is None or node.is_leaf:
            cls_idx = int(np.argmax(node.probs)) if node is not None else 0
            lines.append(f"{indent}return {enum_names[cls_idx]};")
            return
        lines.append(f"{indent}if (f[{node.feature}] <= {node.threshold:.6f}f) {{ // {feat_names[node.feature]}")
        recurse(node.left, depth + 1)
        lines.append(f"{indent}}} else {{")
        recurse(node.right, depth + 1)
        lines.append(f"{indent}}}")

    recurse(tree_clf.root_, 1)
    lines.append("}")
    lines.append("")

    target.write_text("\n".join(lines), encoding="utf-8")
    return target
