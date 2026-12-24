"""Audio I/O utilities for WAV files, raw PCM buffers, and resampling."""

from __future__ import annotations

import io
import wave
from math import gcd
from pathlib import Path
from typing import Tuple

import numpy as np
from scipy.io import wavfile
from scipy.signal import resample_poly

from .config import SAMPLE_RATE


def to_mono_float32(samples: np.ndarray) -> np.ndarray:
    """Convert any integer or float audio array to mono float32 in [-1.0, 1.0]."""
    arr = np.asarray(samples)
    if arr.ndim == 2:
        arr = arr.mean(axis=1)
    elif arr.ndim > 2:
        arr = arr.reshape(-1)

    if np.issubdtype(arr.dtype, np.integer):
        info = np.iinfo(arr.dtype)
        scale = float(max(abs(info.min), abs(info.max)))
        arr = arr.astype(np.float32) / scale
    else:
        arr = arr.astype(np.float32)

    # Guard against NaN/Inf
    arr = np.nan_to_num(arr, nan=0.0, posinf=1.0, neginf=-1.0)
    peak = float(np.max(np.abs(arr))) if arr.size else 0.0
    if peak > 1.0:
        arr = arr / peak
    return arr


def resample_audio(audio: np.ndarray, orig_sr: int, target_sr: int = SAMPLE_RATE) -> np.ndarray:
    """High-quality polyphase resampling to target sample rate."""
    if orig_sr == target_sr or audio.size == 0:
        return audio.astype(np.float32)
    g = gcd(int(orig_sr), int(target_sr))
    up = int(target_sr) // g
    down = int(orig_sr) // g
    resampled = resample_poly(audio.astype(np.float64), up, down)
    return resampled.astype(np.float32)


def load_wav_bytes(data: bytes, target_sr: int = SAMPLE_RATE) -> Tuple[np.ndarray, int]:
    """Decode WAV bytes into mono float32 resampled to target_sr."""
    bio = io.BytesIO(data)
    try:
        sr, samples = wavfile.read(bio)
        audio = to_mono_float32(samples)
        return resample_audio(audio, sr, target_sr), target_sr
    except Exception:
        # Fallback to Python wave module for non-standard WAV headers
        bio.seek(0)
        with wave.open(bio, "rb") as wf:
            n_channels = wf.getnchannels()
            sampwidth = wf.getsampwidth()
            sr = wf.getframerate()
            raw = wf.readframes(wf.getnframes())

        if sampwidth == 2:
            samples = np.frombuffer(raw, dtype=np.int16)
        elif sampwidth == 4:
            samples = np.frombuffer(raw, dtype=np.int32)
        elif sampwidth == 1:
            samples = (np.frombuffer(raw, dtype=np.uint8).astype(np.int16) - 128) * 256
        else:
            raise ValueError(f"Unsupported WAV sample width: {sampwidth} bytes")

        if n_channels > 1:
            samples = samples.reshape(-1, n_channels)
        audio = to_mono_float32(samples)
        return resample_audio(audio, sr, target_sr), target_sr


def load_wav_file(path: Path | str, target_sr: int = SAMPLE_RATE) -> Tuple[np.ndarray, int]:
    """Load WAV file from disk as mono float32 at target_sr."""
    raw = Path(path).read_bytes()
    return load_wav_bytes(raw, target_sr=target_sr)


def save_wav_file(path: Path | str, audio: np.ndarray, sr: int = SAMPLE_RATE) -> Path:
    """Save mono float32 audio array as 16-bit PCM WAV file."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    clipped = np.clip(np.asarray(audio, dtype=np.float32), -1.0, 1.0)
    pcm16 = (clipped * 32767.0).astype(np.int16)
    wavfile.write(str(out), int(sr), pcm16)
    return out


def encode_wav_bytes(audio: np.ndarray, sr: int = SAMPLE_RATE) -> bytes:
    """Encode mono float32 audio array into in-memory 16-bit PCM WAV bytes."""
    bio = io.BytesIO()
    clipped = np.clip(np.asarray(audio, dtype=np.float32), -1.0, 1.0)
    pcm16 = (clipped * 32767.0).astype(np.int16)
    wavfile.write(bio, int(sr), pcm16)
    return bio.getvalue()


def decode_float32_buffer(raw_bytes: bytes, orig_sr: int, target_sr: int = SAMPLE_RATE) -> np.ndarray:
    """Decode raw IEEE float32 little-endian PCM chunks sent from Web Audio API."""
    arr = np.frombuffer(raw_bytes, dtype="<f4").copy()
    arr = np.nan_to_num(arr, nan=0.0, posinf=1.0, neginf=-1.0)
    return resample_audio(arr, orig_sr, target_sr)
