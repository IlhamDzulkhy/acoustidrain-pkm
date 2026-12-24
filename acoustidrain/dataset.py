"""Dataset & Recording Manager for Real PVC Pipe Recordings and Demo Simulations."""

from __future__ import annotations

import json
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from .audio_io import load_wav_file, save_wav_file
from .config import (
    CLASS_META,
    CLASSES,
    DATASET_INDEX_PATH,
    DEFAULT_HOP_SEC,
    DEFAULT_WINDOW_SEC,
    RECORDINGS_DIR,
    SAMPLE_RATE,
    ensure_directories,
)
from .dsp import (
    NoiseProfile,
    compute_signal_quality,
    extract_features,
    preprocess_audio,
    slice_audio_windows,
)
from .simulator import synthesize_flow


def _load_index() -> List[Dict[str, Any]]:
    ensure_directories()
    if not DATASET_INDEX_PATH.exists():
        return []
    try:
        items = json.loads(DATASET_INDEX_PATH.read_text(encoding="utf-8"))
        # Filter out entries whose wav files were deleted manually
        valid = [it for it in items if (RECORDINGS_DIR / it["label"] / it["filename"]).exists()]
        return valid
    except Exception:
        return []


def _save_index(items: List[Dict[str, Any]]) -> None:
    ensure_directories()
    DATASET_INDEX_PATH.write_text(json.dumps(items, indent=2, ensure_ascii=False), encoding="utf-8")


def add_recording(
    audio: np.ndarray,
    label: str,
    source: str = "real",
    notes: str = "",
    sr: int = SAMPLE_RATE,
    noise_profile: Optional[NoiseProfile] = None,
) -> Dict[str, Any]:
    """Save an audio recording to disk and register it in the dataset index."""
    if label not in CLASSES:
        raise ValueError(f"Label tidak valid: {label}. Harus salah satu dari {CLASSES}")
    ensure_directories()

    rec_id = f"{label}_{datetime.now().strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}"
    filename = f"{rec_id}.wav"
    out_path = RECORDINGS_DIR / label / filename
    save_wav_file(out_path, audio, sr=sr)

    filtered = preprocess_audio(audio, sr)
    quality = compute_signal_quality(audio, filtered, noise_profile=noise_profile)
    duration_sec = round(float(audio.size) / float(sr), 2)
    n_windows = len(slice_audio_windows(audio, sr=sr, window_sec=DEFAULT_WINDOW_SEC, hop_sec=DEFAULT_HOP_SEC))

    record = {
        "id": rec_id,
        "label": label,
        "label_display": CLASS_META[label]["label"],
        "source": source,  # "real" or "synthetic"
        "filename": filename,
        "duration_sec": duration_sec,
        "n_windows": n_windows,
        "notes": notes.strip(),
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "signal_quality": quality,
    }
    items = _load_index()
    items.insert(0, record)
    _save_index(items)
    return record


def list_recordings(source_filter: str = "all") -> List[Dict[str, Any]]:
    """List recordings filtered by source ('all', 'real', 'synthetic')."""
    items = _load_index()
    if source_filter in ("real", "synthetic"):
        items = [it for it in items if it.get("source") == source_filter]
    return items


def get_recording_path(rec_id: str) -> Optional[Path]:
    """Resolve full WAV path for a recording id."""
    for it in _load_index():
        if it["id"] == rec_id:
            p = RECORDINGS_DIR / it["label"] / it["filename"]
            return p if p.exists() else None
    return None


def delete_recording(rec_id: str) -> bool:
    """Delete a single recording from disk and index."""
    items = _load_index()
    remaining = []
    deleted = False
    for it in items:
        if it["id"] == rec_id:
            p = RECORDINGS_DIR / it["label"] / it["filename"]
            if p.exists():
                p.unlink()
            deleted = True
        else:
            remaining.append(it)
    if deleted:
        _save_index(remaining)
    return deleted


def clear_recordings(source_filter: str = "synthetic") -> int:
    """Remove recordings matching source_filter ('synthetic', 'real', or 'all')."""
    items = _load_index()
    kept = []
    removed = 0
    for it in items:
        should_remove = source_filter == "all" or it.get("source") == source_filter
        if should_remove:
            p = RECORDINGS_DIR / it["label"] / it["filename"]
            if p.exists():
                p.unlink()
            removed += 1
        else:
            kept.append(it)
    _save_index(kept)
    return removed


def get_dataset_summary() -> Dict[str, Any]:
    """Compute counts, total duration, balance status, and readiness per class."""
    items = _load_index()
    per_class: Dict[str, Dict[str, Any]] = {}
    for cls in CLASSES:
        cls_items = [it for it in items if it["label"] == cls]
        real_items = [it for it in cls_items if it.get("source") == "real"]
        syn_items = [it for it in cls_items if it.get("source") == "synthetic"]
        per_class[cls] = {
            "label": CLASS_META[cls]["label"],
            "color": CLASS_META[cls]["color"],
            "total_clips": len(cls_items),
            "real_clips": len(real_items),
            "synthetic_clips": len(syn_items),
            "total_duration_sec": round(sum(float(it["duration_sec"]) for it in cls_items), 1),
            "total_windows": sum(int(it.get("n_windows", 1)) for it in cls_items),
        }

    total_real = sum(v["real_clips"] for v in per_class.values())
    total_syn = sum(v["synthetic_clips"] for v in per_class.values())
    ready_all = all(v["total_clips"] >= 2 for v in per_class.values())
    ready_real = all(v["real_clips"] >= 2 for v in per_class.values())

    return {
        "total_clips": len(items),
        "total_real_clips": total_real,
        "total_synthetic_clips": total_syn,
        "ready_to_train_all": ready_all,
        "ready_to_train_real": ready_real,
        "per_class": per_class,
        "recordings": items,
    }


def generate_synthetic_demo_dataset(
    clips_per_class: int = 10,
    duration_sec: float = 5.0,
    replace_existing_synthetic: bool = True,
    seed_base: int = 2026,
) -> Dict[str, Any]:
    """Generate a balanced physics-simulated PVC dataset for instant testing & PKM demo."""
    if replace_existing_synthetic:
        clear_recordings("synthetic")

    created = []
    for c_idx, cls in enumerate(CLASSES):
        for i in range(clips_per_class):
            seed = seed_base + c_idx * 1000 + i * 17
            audio = synthesize_flow(cls, duration_sec=duration_sec, sr=SAMPLE_RATE, seed=seed)
            note = f"Simulasi Fisika Pipa PVC #{i + 1} — {CLASS_META[cls]['label']}"
            rec = add_recording(audio, label=cls, source="synthetic", notes=note, sr=SAMPLE_RATE)
            created.append(rec)

    return {
        "created_count": len(created),
        "clips_per_class": clips_per_class,
        "duration_sec": duration_sec,
        "summary": get_dataset_summary(),
    }


def load_windowed_dataset(
    source_filter: str = "all",
    window_sec: float = DEFAULT_WINDOW_SEC,
    hop_sec: float = DEFAULT_HOP_SEC,
    noise_profile: Optional[NoiseProfile] = None,
) -> Tuple[List[np.ndarray], np.ndarray, np.ndarray, List[str]]:
    """Load raw audio windows, class indices, recording group IDs, and clip IDs.

    Returning raw windows + group IDs allows strict recording-level CV splits
    AND training-only audio augmentation without any data leakage!
    """
    items = list_recordings(source_filter)
    windows: List[np.ndarray] = []
    labels: List[int] = []
    groups: List[int] = []
    clip_ids: List[str] = []

    for g_idx, it in enumerate(items):
        wav_path = RECORDINGS_DIR / it["label"] / it["filename"]
        if not wav_path.exists():
            continue
        audio, sr = load_wav_file(wav_path, target_sr=SAMPLE_RATE)
        cls_id = CLASSES.index(it["label"])
        slices = slice_audio_windows(audio, sr=sr, window_sec=window_sec, hop_sec=hop_sec)
        for w in slices:
            windows.append(w)
            labels.append(cls_id)
            groups.append(g_idx)
            clip_ids.append(it["id"])

    return windows, np.array(labels, dtype=np.int32), np.array(groups, dtype=np.int32), clip_ids


def extract_feature_matrix(
    windows: List[np.ndarray],
    noise_profile: Optional[NoiseProfile] = None,
) -> np.ndarray:
    """Vectorized extraction of 111-feature matrix for a list of audio windows."""
    if not windows:
        return np.empty((0, 0), dtype=np.float32)
    rows = [extract_features(w, sr=SAMPLE_RATE, noise_profile=noise_profile) for w in windows]
    return np.vstack(rows).astype(np.float32)
