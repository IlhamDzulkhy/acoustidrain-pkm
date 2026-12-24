"""Global configuration, class definitions, and filesystem paths."""

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
RECORDINGS_DIR = DATA_DIR / "recordings"
NOISE_PROFILES_DIR = DATA_DIR / "noise_profiles"
MODELS_DIR = BASE_DIR / "models"
EXPORTS_DIR = BASE_DIR / "exports"
DOCS_DIR = BASE_DIR / "docs"
WEB_DIR = BASE_DIR / "web"

# Audio & DSP parameters (16 kHz captures 40 Hz pipe resonance to 7.5 kHz splash turbulence)
SAMPLE_RATE = 16000
DEFAULT_WINDOW_SEC = 1.5
DEFAULT_HOP_SEC = 0.35
N_FFT = 512
HOP_LENGTH = 160       # 10 ms frame step
WIN_LENGTH = 400       # 25 ms frame length
N_MELS = 40
N_MFCC = 20
BANDPASS_LOW_HZ = 40.0
BANDPASS_HIGH_HZ = 7500.0

# Signal Activity / Flow Presence Gate (dBFS)
DEFAULT_SILENCE_DBFS = -48.0
CLIPPING_THRESHOLD = 0.985

# Three canonical culvert flow conditions
CLASSES = [
    "lancar",
    "tersumbat_sebagian",
    "tersumbat_berat",
]

CLASS_META = {
    "lancar": {
        "id": 0,
        "key": "lancar",
        "label": "Lancar",
        "label_en": "Clear / Smooth Flow",
        "risk_weight": 0.0,
        "severity": "normal",
        "color": "#10b981",
        "short_desc": "Aliran air stabil, spektrum pita lebar merata, tanpa gejala pusaran atau penyumbatan.",
        "action": "Kondisi normal. Lanjutkan pemantauan berkala.",
        "physics_signature": "Aliran laminar/turbulen ringan dinding pipa; energi merata 500 Hz - 4 kHz, varians amplitudo rendah.",
    },
    "tersumbat_sebagian": {
        "id": 1,
        "key": "tersumbat_sebagian",
        "label": "Tersumbat Sebagian",
        "label_en": "Partially Clogged",
        "risk_weight": 50.0,
        "severity": "warning",
        "color": "#f59e0b",
        "short_desc": "Terdeteksi gangguan sampah/sedimen parsial (vortex shedding & percikan turbulen).",
        "action": "PERINGATAN DINI: Jadwalkan inspeksi & pembersihan gorong-gorong sebelum hujan deras.",
        "physics_signature": "Peningkatan energi frekuensi menengah (300-1800 Hz), fluks spektral & modulasi pusaran (3-15 Hz) tinggi.",
    },
    "tersumbat_berat": {
        "id": 2,
        "key": "tersumbat_berat",
        "label": "Tersumbat Berat",
        "label_en": "Heavily Clogged",
        "risk_weight": 100.0,
        "severity": "critical",
        "color": "#ef4444",
        "short_desc": "Aliran tercekik parah! Terdeteksi gejala gurgling, kavitasi udara, & resonansi rongga rendah.",
        "action": "BAHAYA BANJIR DINI: Lakukan pembersihan darurat segera sebelum luapan terjadi!",
        "physics_signature": "Lonjakan rasio frekuensi rendah/tinggi (<400 Hz), modulasi gurgling ritmis (0.5-5 Hz), & aliran terputus-putus.",
    },
}

# Hydro-acoustic frequency sub-bands (Hz) aligned with pipe fluid mechanics
HYDRO_SUBBANDS = [
    ("sub_pipe_res", 40.0, 120.0, "Resonansi Pipa / Rongga Rendah (40-120 Hz)"),
    ("sub_gurgle_f0", 120.0, 250.0, "Fundamental Gurgling & Gelembung (120-250 Hz)"),
    ("sub_cavity_harm", 250.0, 500.0, "Harmonik Rongga & Backpressure (250-500 Hz)"),
    ("sub_vortex", 500.0, 1000.0, "Vortex Shedding / Pusaran Sampah (500-1000 Hz)"),
    ("sub_splash_core", 1000.0, 2000.0, "Inti Percikan & Benturan Air (1-2 kHz)"),
    ("sub_turb_flow", 2000.0, 4000.0, "Aliran Turbulen Dinding Pipa (2-4 kHz)"),
    ("sub_fine_spray", 4000.0, 6000.0, "Semprotan Halus & Aerasi (4-6 kHz)"),
    ("sub_hiss", 6000.0, 7500.0, "Desis Frekuensi Tinggi (6-7.5 kHz)"),
]

# Envelope modulation rhythm bands (Hz) for temporal blockage dynamics
MODULATION_BANDS = [
    ("mod_gulp_slow", 0.5, 2.0, "Modulasi Gulping Lambat (0.5-2 Hz)"),
    ("mod_gurgle_mid", 2.0, 5.0, "Modulasi Gurgling Cepat (2-5 Hz)"),
    ("mod_eddy_pulse", 5.0, 12.0, "Denyut Pusaran / Eddy (5-12 Hz)"),
    ("mod_chatter", 12.0, 25.0, "Getaran Percikan Cepat (12-25 Hz)"),
]

ACTIVE_MODEL_PATH = MODELS_DIR / "acoustidrain_ensemble.joblib"
ACTIVE_REPORT_PATH = MODELS_DIR / "training_report.json"
DATASET_INDEX_PATH = DATA_DIR / "dataset_index.json"
ACTIVE_NOISE_PATH = NOISE_PROFILES_DIR / "active_noise_profile.npz"


def ensure_directories() -> None:
    """Create all required project directories if missing."""
    for d in [DATA_DIR, RECORDINGS_DIR, NOISE_PROFILES_DIR, MODELS_DIR, EXPORTS_DIR, DOCS_DIR, WEB_DIR]:
        d.mkdir(parents=True, exist_ok=True)
    for cls in CLASSES:
        (RECORDINGS_DIR / cls).mkdir(parents=True, exist_ok=True)
