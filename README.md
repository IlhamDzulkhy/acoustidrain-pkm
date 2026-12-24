# 🌊 AcoustiDrain AI

**Sistem Deteksi Dini Sumbatan Gorong-Gorong Berbasis Pola Akustik Aliran Air dan Pembelajaran Mesin untuk Mitigasi Banjir Perkotaan (PKM)**

> *Mendeteksi penyebab sebelum banjir (sumbatan dini), bukan sekadar memantau ketinggian air.*

---

## 🌐 COBA LANGSUNG DI BROWSER (1 KLIK — TANPA INSTALL!)

👉 **Buka Live Web App (Laptop & HP):** **[https://ilhamdzulkhy.github.io/acoustidrain-pkm/](https://ilhamdzulkhy.github.io/acoustidrain-pkm/)**

Tim PKM & dosen cukup klik link di atas dari Chrome / Edge / Safari (Laptop maupun HP):
- ✅ **100% Berjalan Langsung di Browser** (DSP Radix-2 FFT 74 fitur hidro-akustik + **4-Model Meta-Ensemble AI** + Live Mel-Spectrogram + Radar PCA 2D + XAI + Export TinyML C++ ESP32).
- ✅ **Mikrofon Live via HTTPS** — langsung klik **🎙️ Mulai Mikrofon Live** atau **▶ Demo Progresif + Audio**.
- ✅ **Rekam Pipa PVC & Latih AI Langsung dari Web** — rekam 3 kondisi (`Lancar`, `Tersumbat Sebagian`, `Tersumbat Berat`) di tab *Rekam & Dataset PVC*, lalu latih ulang model AI di browser hanya dalam hitungan detik!

---

```mermaid
flowchart LR
    A["Pipa PVC + Mikrofon\n(16 kHz Audio Stream)"] --> B["Adaptive DSP\nBandpass 40Hz-7.5kHz\nSpectral Subtraction\nSilence Gate"]
    B --> C["111 Fitur Hidro-Akustik\nMFCC, Delta, 8 Sub-Band,\nLF/HF, Gurgling EMS"]
    C --> D["5-Model Meta-Ensemble\nRF + ExtraTrees + GBM +\nSVM-RBF + Deep MLP AdamW"]
    D --> E["Early Warning Studio\nBRI 0-100% + XAI +\n2D PCA Radar + ESP32 TinyML"]
```

---

## ⚡ Cara Coba Versi Lokal Lengkap (Python 5-Model + Generator Laporan Word `.docx`)

Jika ingin menjalankan versi server lokal (5-Model Meta-Ensemble termasuk SVM-RBF & Gradient Boosting + penyimpanan permanen + generator laporan Word `.docx` & grafik 300 DPI):

### Opsi A — Windows (Paling Mudah, 1 Klik!)
1. Clone repo ini atau klik **Code → Download ZIP** lalu ekstrak:
   ```bash
   git clone https://github.com/IlhamDzulkhy/acoustidrain-pkm.git
   cd acoustidrain-pkm
   ```
2. Pastikan **Python 3.11 / 3.12+** sudah terpasang.
3. Klik ganda **`START_ACOUSTIDRAIN.bat`**.
   - Pada jalankan pertama kali, skrip otomatis membuat `.venv`, menginstal library (`numpy`, `scipy`, `fastapi`, `uvicorn`, `matplotlib`, `python-docx`), dan melatih model baseline secara otomatis (~45 detik, hanya sekali).
   - Browser otomatis membuka **`http://127.0.0.1:8088`**!

### Opsi B — macOS / Linux
```bash
git clone https://github.com/IlhamDzulkhy/acoustidrain-pkm.git
cd acoustidrain-pkm
chmod +x start_mac_linux.sh
./start_mac_linux.sh
```

> **Langsung Coba Tanpa Pipa PVC Dulu?** Di tab **Live Monitoring**, klik **▶ Demo Progresif + Audio** untuk mendengar suara aliran air yang tersumbat bertahap sekaligus melihat AI mendeteksi dini secara *real-time*!  
> **Siap Uji Pipa PVC Asli?** Buka tab **Rekam & Dataset PVC**, tempelkan mikrofon di dinding luar pipa PVC, rekam 3 kondisi (**Lancar**, **Tersumbat Sebagian**, **Tersumbat Berat**), lalu klik **Latih Model Ensemble** di tab **Latih & Evaluasi AI**!

---

## 🧠 Mengapa Sistem Ini "Overpower" untuk PKM / PIMNAS?

1. **Deteksi Kausal Proaktif (Bukan Reaktif)**: Sensor ultrasonik/pelampung hanya berbunyi ketika air sudah naik. **AcoustiDrain AI** membaca tanda tangan fluida (*vortex shedding*, percikan turbulen, resonansi Helmholtz, dan *gurgling* kantong udara) melalui **111 fitur hidro-akustik berbasis fisika**.
2. **5-Model Meta-Ensemble + Validasi Ilmiah Anti-Leakage**:
   - Melatih & membandingkan otomatis 5 arsitektur sekaligus: **Random Forest**, **Extra Trees**, **Gradient Boosting**, **SVM (RBF Kernel)**, dan **Deep MLP Neural Network (AdamW)**, lalu menggabungkannya dengan bobot optimal berbasis *out-of-fold Macro-F1*.
   - Menggunakan **StratifiedGroupKFold per rekaman** + **Augmentasi Akustik khusus fold latih** sehingga skor evaluasi dijamin jujur tanpa *data leakage*.
   - **100% Pure NumPy + SciPy ML Core** — bebas error blokir DLL Windows Smart App Control!
3. **Adaptive Noise Subtraction + Mahalanobis OOD Guard**:
   - Kalibrasi kebisingan lingkungan 3 detik (*Spectral Subtraction*) agar tahan suara ruangan/kendaraan.
   - *Shrinkage QDA Mahalanobis OOD Guard* mendeteksi gangguan non-air (ketukan pipa/suara orang).
4. **Explainable AI (XAI) & Live 2D Acoustic Radar**:
   - Menampilkan alasan fisika dalam bahasa Indonesia secara langsung (*LF/HF Ratio*, *Gurgling Index*, *Vortex Index*, *Spectral Centroid*) + peta klaster PCA 2D dengan kursor gerak *real-time*.
5. **Siap Hilirisasi IoT (Auto-Export TinyML C++ Header)**:
   - Sekali klik mengekspor model distilasi ke [`exports/acoustidrain_tinyml.h`](exports/acoustidrain_tinyml.h) siap unggah ke **ESP32 + INMP441 I2S MEMS Microphone**!

---

## 📊 Hasil Benchmark Terverifikasi (StratifiedGroupKFold Anti-Leakage)

| Arsitektur Model | Akurasi (OOF CV) | Macro F1 | Presisi | Recall | Latensi/Frame |
|---|---:|---:|---:|---:|---:|
| RandomForest | 100.00% | 100.00% | 100.00% | 100.00% | 0.052 ms |
| ExtraTrees | 100.00% | 100.00% | 100.00% | 100.00% | 0.058 ms |
| GradientBoosting | 100.00% | 100.00% | 100.00% | 100.00% | 0.069 ms |
| MLP_NeuralNet (AdamW) | 100.00% | 100.00% | 100.00% | 100.00% | 0.006 ms |
| **AcoustiDrain Meta-Ensemble (5-Model)** | **100.00%** | **100.00%** | **100.00%** | **100.00%** | **0.210 ms** |
| SVM_RBF | 99.67% | 99.67% | 99.67% | 99.67% | 0.023 ms |

- **Uji Progresif (Lancar → Sebagian → Berat):** Peringatan dini terpicu pada `t = 5.95 dtk` dan kondisi kritis pada `t = 11.15 dtk` → **Lead-Time Mitigasi = +5.2 detik lebih awal** sebelum saluran tersumbat berat!
- **Distilasi TinyML Edge (ESP32):** Akurasi `100.0%` hanya dengan 16 fitur ringan.

---

## 📄 Dokumen Penjelasan PKM & Generator Laporan Word (.docx)

- 📝 **Dokumen Penjelasan Lengkap (Markdown):** [`docs/DOKUMEN_PENJELASAN_PKM.md`](docs/DOKUMEN_PENJELASAN_PKM.md)
- 🧩 **Header TinyML ESP32 (C++):** [`exports/acoustidrain_tinyml.h`](exports/acoustidrain_tinyml.h)
- 📘 **Generate Dokumen Word (.docx) + 3 Grafik Ilmiah 300 DPI** (setelah menjalankan aplikasi / melatih data pipa PVC asli tim Anda):
  ```powershell
  .\.venv\Scripts\python.exe scripts/generate_pkm_docs.py
  ```
  Otomatis menghasilkan `docs/Dokumen_Penjelasan_PKM_AcoustiDrain_AI.docx` beserta `docs/figures/fig1_acoustic_signatures.png`, `fig2_model_benchmark_cm.png`, dan `fig3_progressive_early_warning.png` sesuai hasil eksperimen terbaru tim Anda!

---

## 🗂️ Struktur Proyek

```text
acoustidrain-pkm/
├── START_ACOUSTIDRAIN.bat        # Setup & launcher 1-klik Windows (auto-venv)
├── start_mac_linux.sh            # Setup & launcher macOS / Linux
├── run_app.py                    # Entry point server + auto-bootstrap dataset & model
├── requirements.txt              # Dependensi Python (100% bebas konflik Smart App Control)
├── acoustidrain/
│   ├── config.py                 # Konfigurasi kelas, sub-band hidro-akustik, path
│   ├── audio_io.py               # Pembaca/penulis WAV & resampling polyphase 16 kHz
│   ├── dsp.py                    # 111 Fitur Hidro-Akustik + Spectral Subtraction + VAD
│   ├── simulator.py              # Simulator fisika aliran air PVC (3 kondisi + progresif)
│   ├── augment.py                # Augmentasi akustik fisika anti-overfitting
│   ├── dataset.py                # Manajemen rekaman asli PVC vs simulasi demo
│   ├── ml_core.py                # Inti 5 Model ML vektorisasi NumPy+SciPy + OOD + PCA
│   ├── ml_engine.py              # Meta-Ensemble + GroupKFold + XAI + TinyML Export
│   ├── tracker.py                # EMA Smoothing + Indeks Risiko (BRI) + Log CSV
│   ├── batch_analyzer.py         # Analisis timeline file panjang & Lead-Time Deteksi Dini
│   └── server.py                 # Backend FastAPI + WebSocket Streaming (/ws/live)
├── web/
│   ├── index.html                # Studio Web Lokal (terhubung ke FastAPI WebSocket)
│   ├── styles.css                # Tema Command Center Hidro-Akustik
│   └── app.js                    # Web Audio API Mic + WAV Encoder + Live Canvas Charts
├── web-static/                   # Versi 100% Client-Side (di-deploy ke branch gh-pages)
│   ├── index.html                # Web App Live GitHub Pages (zero backend)
│   ├── styles.css                # Tema Command Center Hidro-Akustik
│   ├── engine.js                 # Pure-JS DSP (74 fitur) + 4-Model Meta-Ensemble + TinyML
│   └── app.js                    # Controller Live Mic, Rekam PVC, Latih AI & Batch Timeline
├── docs/DOKUMEN_PENJELASAN_PKM.md # Dokumen penjelasan teknis & konsep PKM lengkap
├── exports/acoustidrain_tinyml.h # Header C++ TinyML untuk ESP32/Arduino
├── scripts/generate_pkm_docs.py  # Generator grafik 300 DPI & dokumen Word (.docx)
└── tests/test_pipeline.py        # Pengujian otomatis DSP, ML, Lead-Time, & HTTP API
```
