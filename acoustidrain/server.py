"""FastAPI + WebSocket Real-Time Hydro-Acoustic Server for AcoustiDrain AI."""

from __future__ import annotations

import json
import threading
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, Query, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse, PlainTextResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from . import __app_name__, __version__
from .audio_io import decode_float32_buffer, encode_wav_bytes, load_wav_bytes
from .batch_analyzer import analyze_audio_timeline
from .config import (
    ACTIVE_MODEL_PATH,
    ACTIVE_NOISE_PATH,
    CLASS_META,
    CLASSES,
    DEFAULT_HOP_SEC,
    DEFAULT_SILENCE_DBFS,
    DEFAULT_WINDOW_SEC,
    EXPORTS_DIR,
    SAMPLE_RATE,
    WEB_DIR,
    ensure_directories,
)
from .dataset import (
    add_recording,
    clear_recordings,
    delete_recording,
    generate_synthetic_demo_dataset,
    get_dataset_summary,
    get_recording_path,
)
from .dsp import NoiseProfile, estimate_noise_profile
from .ml_engine import AcoustiDrainEnsemble, export_tinyml_header, train_meta_ensemble
from .simulator import synthesize_ambient_noise, synthesize_flow, synthesize_progressive_scenario
from .tracker import EarlyWarningTracker

ensure_directories()

app = FastAPI(
    title=f"{__app_name__} API",
    version=__version__,
    description="Sistem Deteksi Dini Sumbatan Gorong-Gorong Berbasis Pola Akustik & Machine Learning",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

if WEB_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(WEB_DIR)), name="static")


class RuntimeState:
    """Thread-safe container holding the active ensemble, noise profile, and live tracker."""

    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.ensemble: Optional[AcoustiDrainEnsemble] = AcoustiDrainEnsemble.load(ACTIVE_MODEL_PATH)
        self.noise_profile: Optional[NoiseProfile] = NoiseProfile.load(ACTIVE_NOISE_PATH)
        self.tracker = EarlyWarningTracker(ema_alpha=0.45)
        self.silence_dbfs: float = DEFAULT_SILENCE_DBFS


STATE = RuntimeState()


class TrainRequest(BaseModel):
    source_filter: str = "all"
    window_sec: float = DEFAULT_WINDOW_SEC
    hop_sec: float = DEFAULT_HOP_SEC
    use_augmentation: bool = True
    aug_variants: int = 2


class DemoDatasetRequest(BaseModel):
    clips_per_class: int = 10
    duration_sec: float = 5.0
    replace_existing_synthetic: bool = True


class ClearDatasetRequest(BaseModel):
    source_filter: str = "synthetic"


class SettingsRequest(BaseModel):
    silence_dbfs: float = DEFAULT_SILENCE_DBFS
    ema_alpha: float = 0.45


@app.get("/", response_class=HTMLResponse)
def serve_home() -> HTMLResponse:
    index_path = WEB_DIR / "index.html"
    if not index_path.exists():
        return HTMLResponse("<h1>AcoustiDrain AI</h1><p>UI belum ditemukan di folder web/.</p>")
    return HTMLResponse(index_path.read_text(encoding="utf-8"))


@app.get("/api/status")
def api_status() -> Dict[str, Any]:
    with STATE.lock:
        has_model = STATE.ensemble is not None
        report = STATE.ensemble.report if STATE.ensemble is not None else None
        np_info = (
            {
                "active": True,
                "name": STATE.noise_profile.name,
                "rms_dbfs": round(STATE.noise_profile.rms_dbfs, 2),
            }
            if STATE.noise_profile is not None
            else {"active": False}
        )
        settings = {
            "silence_dbfs": STATE.silence_dbfs,
            "ema_alpha": STATE.tracker.ema_alpha,
        }

    return {
        "app_name": __app_name__,
        "version": __version__,
        "sample_rate": SAMPLE_RATE,
        "classes": [CLASS_META[c] for c in CLASSES],
        "model_ready": has_model,
        "model_summary": {
            "trained_at": report["trained_at"],
            "accuracy": report["ensemble_metrics"]["accuracy"],
            "macro_f1": report["ensemble_metrics"]["macro_f1"],
            "source_filter": report["source_filter"],
            "n_recordings": report["n_recordings"],
            "n_windows_clean": report["n_windows_clean"],
            "n_features": report["n_features"],
            "cv_strategy": report["cv_strategy"],
        }
        if report
        else None,
        "noise_profile": np_info,
        "settings": settings,
        "dataset": get_dataset_summary(),
    }


@app.post("/api/settings")
def api_update_settings(req: SettingsRequest) -> Dict[str, Any]:
    with STATE.lock:
        STATE.silence_dbfs = float(np.clip(req.silence_dbfs, -70.0, -15.0))
        STATE.tracker.ema_alpha = float(np.clip(req.ema_alpha, 0.1, 1.0))
    return {"ok": True, "silence_dbfs": STATE.silence_dbfs, "ema_alpha": STATE.tracker.ema_alpha}


@app.get("/api/dataset")
def api_get_dataset() -> Dict[str, Any]:
    return get_dataset_summary()


@app.post("/api/dataset/record")
async def api_upload_recording(
    file: UploadFile = File(...),
    label: str = Form(...),
    notes: str = Form(""),
    source: str = Form("real"),
) -> Dict[str, Any]:
    if label not in CLASSES:
        raise HTTPException(status_code=400, detail=f"Label tidak valid: {label}")
    raw = await file.read()
    if len(raw) < 44:
        raise HTTPException(status_code=400, detail="File audio terlalu pendek atau kosong.")
    try:
        audio, sr = load_wav_bytes(raw, target_sr=SAMPLE_RATE)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Gagal membaca file WAV: {exc}") from exc

    if audio.size < int(0.5 * sr):
        raise HTTPException(status_code=400, detail="Durasi audio minimal 0.5 detik.")

    rec = add_recording(
        audio=audio,
        label=label,
        source=source if source in ("real", "synthetic") else "real",
        notes=notes,
        sr=sr,
        noise_profile=STATE.noise_profile,
    )
    return {"ok": True, "recording": rec, "summary": get_dataset_summary()}


@app.delete("/api/dataset/{rec_id}")
def api_delete_recording(rec_id: str) -> Dict[str, Any]:
    ok = delete_recording(rec_id)
    if not ok:
        raise HTTPException(status_code=404, detail="Rekaman tidak ditemukan.")
    return {"ok": True, "summary": get_dataset_summary()}


@app.post("/api/dataset/clear")
def api_clear_dataset(req: ClearDatasetRequest) -> Dict[str, Any]:
    removed = clear_recordings(req.source_filter)
    return {"ok": True, "removed": removed, "summary": get_dataset_summary()}


@app.get("/api/dataset/audio/{rec_id}")
def api_stream_recording(rec_id: str) -> FileResponse:
    p = get_recording_path(rec_id)
    if p is None:
        raise HTTPException(status_code=404, detail="File audio tidak ditemukan.")
    return FileResponse(str(p), media_type="audio/wav", filename=p.name)


@app.post("/api/dataset/generate-demo")
def api_generate_demo(req: DemoDatasetRequest) -> Dict[str, Any]:
    clips = int(np.clip(req.clips_per_class, 3, 25))
    dur = float(np.clip(req.duration_sec, 2.5, 12.0))
    res = generate_synthetic_demo_dataset(
        clips_per_class=clips,
        duration_sec=dur,
        replace_existing_synthetic=req.replace_existing_synthetic,
    )
    return {"ok": True, **res}


@app.post("/api/noise/calibrate")
async def api_calibrate_noise(
    file: UploadFile = File(...),
    name: str = Form("Lingkungan Pipa PVC"),
) -> Dict[str, Any]:
    raw = await file.read()
    try:
        audio, sr = load_wav_bytes(raw, target_sr=SAMPLE_RATE)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Gagal membaca WAV noise: {exc}") from exc

    profile = estimate_noise_profile(audio, sr=sr, name=name)
    profile.save(ACTIVE_NOISE_PATH)
    with STATE.lock:
        STATE.noise_profile = profile
    return {
        "ok": True,
        "noise_profile": {"active": True, "name": profile.name, "rms_dbfs": round(profile.rms_dbfs, 2)},
    }


@app.delete("/api/noise/calibrate")
def api_clear_noise() -> Dict[str, Any]:
    if ACTIVE_NOISE_PATH.exists():
        ACTIVE_NOISE_PATH.unlink()
    with STATE.lock:
        STATE.noise_profile = None
    return {"ok": True, "noise_profile": {"active": False}}


@app.post("/api/train")
def api_train(req: TrainRequest) -> Dict[str, Any]:
    try:
        ensemble, report = train_meta_ensemble(
            source_filter=req.source_filter,
            window_sec=float(np.clip(req.window_sec, 0.8, 3.0)),
            hop_sec=float(np.clip(req.hop_sec, 0.2, 1.5)),
            use_augmentation=req.use_augmentation,
            aug_variants=int(np.clip(req.aug_variants, 0, 5)),
            noise_profile=STATE.noise_profile,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Gagal melatih model: {exc}") from exc

    with STATE.lock:
        STATE.ensemble = ensemble
        STATE.tracker.reset()

    return {"ok": True, "report": report}


@app.get("/api/model/report")
def api_model_report() -> Dict[str, Any]:
    with STATE.lock:
        if STATE.ensemble is None:
            return {"model_ready": False, "report": None}
        return {"model_ready": True, "report": STATE.ensemble.report}


@app.get("/api/model/tinyml")
def api_download_tinyml() -> FileResponse:
    with STATE.lock:
        if STATE.ensemble is None:
            raise HTTPException(status_code=400, detail="Belum ada model terlatih untuk diekspor ke TinyML.")
        path = export_tinyml_header(STATE.ensemble, EXPORTS_DIR / "acoustidrain_tinyml.h")
    return FileResponse(str(path), media_type="text/plain", filename="acoustidrain_tinyml.h")


@app.post("/api/predict/window")
async def api_predict_window(
    file: UploadFile = File(...),
    use_smoothing: bool = Form(True),
) -> Dict[str, Any]:
    with STATE.lock:
        ensemble = STATE.ensemble
        noise_profile = STATE.noise_profile
        silence_dbfs = STATE.silence_dbfs

    if ensemble is None:
        raise HTTPException(status_code=400, detail="Model AI belum dilatih. Buka tab 'Latih & Evaluasi AI' terlebih dahulu.")

    raw = await file.read()
    try:
        audio, sr = load_wav_bytes(raw, target_sr=SAMPLE_RATE)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Gagal membaca audio: {exc}") from exc

    pred = ensemble.predict_audio(audio, sr=sr, noise_profile=noise_profile, silence_dbfs=silence_dbfs)
    if use_smoothing:
        with STATE.lock:
            return STATE.tracker.update(pred)
    return pred


@app.post("/api/predict/simulate")
def api_predict_simulated_condition(condition: str = Query("lancar")) -> Dict[str, Any]:
    """Synthesize a fresh PVC pipe audio window for a chosen condition and classify it live."""
    if condition not in (*CLASSES, "ambient"):
        raise HTTPException(status_code=400, detail=f"Kondisi tidak dikenal: {condition}")
    with STATE.lock:
        ensemble = STATE.ensemble
        noise_profile = STATE.noise_profile
        silence_dbfs = STATE.silence_dbfs

    if ensemble is None:
        raise HTTPException(status_code=400, detail="Model AI belum dilatih.")

    if condition == "ambient":
        audio = synthesize_ambient_noise(duration_sec=1.5, sr=SAMPLE_RATE)
    else:
        audio = synthesize_flow(condition, duration_sec=1.5, sr=SAMPLE_RATE)

    pred = ensemble.predict_audio(audio, sr=SAMPLE_RATE, noise_profile=noise_profile, silence_dbfs=silence_dbfs)
    with STATE.lock:
        return STATE.tracker.update(pred)


@app.get("/api/simulate/sample")
def api_get_simulated_wav(
    condition: str = Query("lancar"),
    duration: float = Query(4.0),
) -> Response:
    """Return playable WAV bytes synthesized from the hydro-acoustic PVC simulator."""
    dur = float(np.clip(duration, 1.5, 24.0))
    if condition == "progressive":
        audio = synthesize_progressive_scenario(stage_duration_sec=max(2.5, dur / 3.0), sr=SAMPLE_RATE, seed=None)
    elif condition == "ambient":
        audio = synthesize_ambient_noise(duration_sec=dur, sr=SAMPLE_RATE)
    elif condition in CLASSES:
        audio = synthesize_flow(condition, duration_sec=dur, sr=SAMPLE_RATE)
    else:
        raise HTTPException(status_code=400, detail=f"Kondisi tidak valid: {condition}")

    wav_bytes = encode_wav_bytes(audio, sr=SAMPLE_RATE)
    return Response(content=wav_bytes, media_type="audio/wav")


@app.post("/api/analyze/batch")
async def api_batch_analyze(
    file: Optional[UploadFile] = File(None),
    demo_progressive: bool = Form(False),
    window_sec: float = Form(1.5),
    hop_sec: float = Form(0.4),
) -> Dict[str, Any]:
    with STATE.lock:
        ensemble = STATE.ensemble
        noise_profile = STATE.noise_profile

    if ensemble is None:
        raise HTTPException(status_code=400, detail="Model AI belum dilatih.")

    if demo_progressive or file is None:
        audio = synthesize_progressive_scenario(stage_duration_sec=6.0, sr=SAMPLE_RATE, seed=2026)
        source_name = "Simulasi Progresif Pipa PVC (Lancar → Sebagian → Berat)"
    else:
        raw = await file.read()
        try:
            audio, _ = load_wav_bytes(raw, target_sr=SAMPLE_RATE)
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Gagal membaca WAV: {exc}") from exc
        source_name = file.filename or "rekaman_uji.wav"

    res = analyze_audio_timeline(
        audio=audio,
        ensemble=ensemble,
        sr=SAMPLE_RATE,
        window_sec=float(np.clip(window_sec, 0.8, 3.0)),
        hop_sec=float(np.clip(hop_sec, 0.2, 1.5)),
        noise_profile=noise_profile,
    )
    return {"ok": True, "source_name": source_name, **res}


@app.post("/api/tracker/reset")
def api_tracker_reset() -> Dict[str, Any]:
    with STATE.lock:
        STATE.tracker.reset()
    return {"ok": True}


@app.get("/api/tracker/export-csv")
def api_tracker_export_csv() -> PlainTextResponse:
    with STATE.lock:
        csv_text = STATE.tracker.export_csv()
    return PlainTextResponse(
        content=csv_text,
        media_type="text/csv",
        headers={"Content-Disposition": 'attachment; filename="acoustidrain_telemetry_log.csv"'},
    )


@app.websocket("/ws/live")
async def ws_live_stream(websocket: WebSocket) -> None:
    """Real-time audio streaming endpoint for Browser Web Audio API microphone capture.

    Protocol:
      - Client sends a JSON control message: {"type": "config", "sample_rate": 48000}
      - Client periodically sends binary frames of raw Float32 PCM (1.5s sliding window)
      - Server immediately returns JSON prediction + telemetry + smoothed risk + alerts.
    """
    await websocket.accept()
    client_sr = SAMPLE_RATE
    try:
        while True:
            msg = await websocket.receive()
            if msg["type"] == "websocket.disconnect":
                break
            if "text" in msg and msg["text"] is not None:
                try:
                    ctrl = json.loads(msg["text"])
                    if ctrl.get("type") == "config":
                        client_sr = int(ctrl.get("sample_rate", SAMPLE_RATE))
                    elif ctrl.get("type") == "reset":
                        with STATE.lock:
                            STATE.tracker.reset()
                except Exception:
                    pass
                continue

            if "bytes" in msg and msg["bytes"] is not None:
                raw_bytes = msg["bytes"]
                with STATE.lock:
                    ensemble = STATE.ensemble
                    noise_profile = STATE.noise_profile
                    silence_dbfs = STATE.silence_dbfs

                if ensemble is None:
                    await websocket.send_json({"error": "Model AI belum dilatih."})
                    continue

                audio = decode_float32_buffer(raw_bytes, orig_sr=client_sr, target_sr=SAMPLE_RATE)
                if audio.size < int(0.3 * SAMPLE_RATE):
                    continue
                pred = ensemble.predict_audio(
                    audio, sr=SAMPLE_RATE, noise_profile=noise_profile, silence_dbfs=silence_dbfs
                )
                with STATE.lock:
                    tracked = STATE.tracker.update(pred)
                await websocket.send_json(tracked)
    except WebSocketDisconnect:
        pass
