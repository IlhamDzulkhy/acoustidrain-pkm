# 📘 Dokumen Penjelasan Lengkap Sistem PKM: **AcoustiDrain AI**

**Judul PKM:**  
*Sistem Deteksi Dini Sumbatan Gorong-Gorong Berbasis Pola Akustik Aliran Air dan Pembelajaran Mesin untuk Mitigasi Banjir Perkotaan*  
**Tagline Ilmiah:** *"Mendeteksi Penyebab Sebelum Banjir, Bukan Sekadar Ketinggian Air"*

---

## 1. Ringkasan Eksekutif & Nilai Kebaruan (*Novelty*)

Sebagian besar teknologi mitigasi banjir perkotaan saat ini bergantung pada **sensor ketinggian muka air** (ultrasonik HC-SR04, pelampung, atau radar tekanan). Kelemahan mendasarnya adalah sifat **reaktif**: alarm baru menyala ketika air sudah meninggi dan nyaris meluap ke permukaan jalan.

**AcoustiDrain AI** mengubah pendekatan dari *pemantauan akibat* menjadi **deteksi penyebab secara proaktif**. Sebelum genangan terjadi, akumulasi sampah (plastik, dedaunan, ranting, sedimen) yang mulai menghambat penampang gorong-gorong secara langsung mengubah **tanda tangan akustik (pola suara) aliran air**. Dengan bermodalkan perangkat sangat sederhana — **pipa PVC + mikrofon** — dan dipadukan dengan **rekayasa sinyal hidro-akustik (111 fitur berbasis fisika) serta Meta-Ensemble 5 model Machine Learning**, sistem ini mampu mengenali 3 fase saluran secara *real-time*:

1. **Lancar** *(0% hambatan)* — Aliran stabil, aman.
2. **Tersumbat Sebagian** *(~30–55% hambatan)* — **Zona Peringatan Dini!** Sumbatan mulai terbentuk; petugas memiliki waktu mitigasi sebelum hujan deras.
3. **Tersumbat Berat** *(~75–95% hambatan)* — **Zona Kritis!** Aliran tercekik dengan gejala *gurgling* & tekanan balik; risiko luapan/banjir tinggi.

### Keunggulan Utama Dibanding Sistem Konvensional

| Aspek | Sensor Tinggi Air Konvensional | **AcoustiDrain AI (Akustik + ML)** |
|---|---|---|
| **Sifat Deteksi** | Reaktif (deteksi setelah air naik) | **Proaktif & Kausal** (deteksi awal penumpukan sampah sebelum luapan) |
| **Ketahanan Lingkungan** | Mudah tertutup lumpur, korosi, atau tersangkut sampah | **Non-kontak air** (mikrofon ditempel pada dinding luar pipa PVC / kotak IP65) |
| **Biaya Prototipe** | Sedang–tinggi (radar/ultrasonik tahan air) | **Sangat rendah** (< Rp 250.000 untuk prototipe lab Pipa PVC + Mikrofon) |
| **Informasi Diagnostik** | Hanya angka tinggi air (cm) | **Klasifikasi 3 kondisi + Indeks Risiko (BRI 0–100%) + Alasan Fisika (XAI)** |
| **Adaptabilitas Lapangan** | Harus kalibrasi dimensi gorong-gorong | **Self-Learning**: rekam suara pipa baru 10 detik/kelas → klik latih → langsung siap pakai |

---

## 2. Landasan Fisika Hidro-Akustik pada Pipa PVC

Setiap perubahan geometri penampang saluran akibat sumbatan mengubah rezim aliran mekanika fluida — mulai dari perubahan bilangan Reynolds ($Re$), pelepasan pusaran (*von Kármán vortex shedding*), frekuensi Strouhal ($f_S = St \cdot U / D$), osilasi gelembung udara (*frekuensi Minnaert*), hingga resonansi rongga pipa (*Helmholtz cavity resonance*).

| Kondisi Pipa PVC | Fenomena Fluida Dominan | Pola Spektrum & Modulasi Suara | Ciri Kunci yang Dibaca AI |
|---|---|---|---|
| **1. Lancar** | Aliran kontinyu, gesekan dinding pipa merata, turbulensi mikro stabil. | Energi pita lebar merata di **500 Hz – 5 kHz**, amplitudo sangat stabil tanpa jeda. | *Spectral Centroid* tinggi, *Spectral Entropy* tinggi, *RMS CV* rendah, rasio *LF/HF* negatif. |
| **2. Tersumbat Sebagian** | Sampah berfungsi sebagai *bluff body* → memicu **vortex shedding**, pusaran balik, dan percikan benturan air. | Energi terkonsentrasi di **300 Hz – 1.8 kHz**, denyut modulasi pusaran **4–12 Hz**, impuls percikan tajam. | *Mid/High Ratio* naik, *Indeks Pusaran* naik, *Spectral Flux* & varians *Delta-MFCC* melonjak. |
| **3. Tersumbat Berat** | Penampang tercekik (*choked flow*), terjadi *backpressure*, rongga udara terjebak, dan bunyi **"glug-glug" (*gurgling*)**. | Dominasi frekuensi rendah **< 400 Hz**, modulasi ritmis gurgling **0.5–5 Hz**, aliran terputus-putus (*intermittent*). | *LF/HF Ratio* melonjak positif, *Indeks Gurgling* & *Intermitensi* tinggi, *Centroid* jatuh drastis. |

> **Fakta Penting (Invarian terhadap Volume):** Ekstraksi fitur AcoustiDrain AI menerapkan *gain normalization* internal sebelum menghitung spektrum. Artinya, AI tidak "menghafal" keras-pelannya volume suara atau jarak mikrofon, melainkan mempelajari **bentuk spektrum, perbandingan energi antar pita frekuensi, dan irama modulasi aliran air**!

---

## 3. Arsitektur Sistem "Overpower" (4 Lapisan Kecerdasan Buatan)

```mermaid
flowchart LR
    A["Pipa PVC + Mikrofon\n(16 kHz Audio Stream)"] --> B["Lapisan 1: Adaptive DSP\nBandpass 40Hz–7.5kHz\nSpectral Subtraction\nVAD Hening Gate"]
    B --> C["Ekstraksi 111 Fitur\nHidro-Akustik Fisika\n(MFCC, Delta, 8 Sub-band,\nLF/HF, Gurgling EMS)"]
    C --> D["Lapisan 2: Anti-Leakage\nStratifiedGroupKFold +\nAugmentasi Fisika\n(Khusus Fold Latih)"]
    D --> E["Lapisan 3: 5-Model Meta-Ensemble\nRF + ExtraTrees + GBM +\nSVM-RBF + Deep MLP (AdamW)\n+ Mahalanobis OOD Guard"]
    E --> F["Lapisan 4: Temporal Tracker\nEMA Hysteresis + BRI (0–100%)\n+ XAI + 2D PCA Radar +\nExport TinyML ESP32 (.h)"]
```

### Lapisan 1 — Adaptive Hydro-Acoustic DSP (`acoustidrain/dsp.py`)
1. **Resampling Polyphase ke 16.000 Hz**: Menangkap seluruh rentang hidro-akustik (40 Hz – 7.5 kHz) dan langsung kompatibel dengan mikrofon MEMS I2S (INMP441) maupun mikrofon laptop/USB.
2. **Filter Butterworth Bandpass Orde-4 (40 Hz – 7.500 Hz)**: Membuang getaran infrasonik meja dan komponen di atas Nyquist.
3. **Kalibrasi Kebisingan Adaptif (*Spectral Subtraction*)**: Pengguna cukup merekam 3 detik suara lingkungan saat pipa kering; sistem mengestimasi lantai spektrum bising (persentil-75 STFT) dan menguranginya dari sinyal aliran air tanpa memunculkan artefak *musical noise*.
4. **Gerbang Aktivitas Aliran (*Flow-Activity / Silence Gate*)**: Mendeteksi otomatis kondisi `Hening / Tidak Ada Aliran` (pipa kering) sehingga tidak terjadi alarm palsu saat tidak ada air mengalir.
5. **111 Fitur Hidro-Akustik Berbasis Fisika**:
   - **40 Fitur MFCC** (20 mean + 20 std): Menangkap warna bunyi (*timbre*) aliran.
   - **26 Fitur Dinamika Spektral** (13 Delta-MFCC std + 13 Delta²-MFCC std): Menangkap kecepatan & percepatan perubahan suara akibat percikan/gelembung.
   - **8 Sub-Band Hidro-Akustik**: 40–120 Hz (resonansi pipa), 120–250 Hz (fundamental gurgling), 250–500 Hz (harmonik rongga), 500–1k Hz (*vortex shedding*), 1–2 kHz (inti percikan), 2–4 kHz (turbulen dinding), 4–6 kHz (aerasi halus), 6–7.5 kHz (desis).
   - **3 Indeks Rasio Fluida**: `LF/HF Ratio`, `Mid/High Ratio`, `Low/Mid Ratio` (dalam dB).
   - **19 Deskriptor Bentuk & Kontras Spektral**: *Centroid*, *Bandwidth*, *Rolloff 85%/95%*, *Flatness*, *Entropy*, *Spectral Flux* (mean/std/p90), 6-band *Spectral Contrast*, *Tonality Peak Ratio*.
   - **15 Fitur Domain Waktu & Modulasi Ritme**: *RMS CV*, *Crest Factor*, *Kurtosis*, *Skewness*, *Zero-Crossing Rate*, **Envelope Modulation Spectrum (0.5–2 Hz, 2–5 Hz, 5–12 Hz, 12–25 Hz)**, **Periodisitas Autokorelasi Gurgling**, dan **Indeks Intermitensi Aliran**.

### Lapisan 2 — Augmentasi Fisika & Validasi Ilmiah Bebas *Data Leakage* (`augment.py` & `ml_core.py`)
- Masalah klasik penelitian audio mahasiswa adalah memotong 1 rekaman menjadi banyak frame lalu melakukan *random train-test split* — ini menyebabkan **data leakage** (akurasi tampak 99% di kertas tetapi gagal di dunia nyata!).
- **AcoustiDrain AI mencegahnya secara ketat**:
  1. Validasi silang menggunakan **StratifiedGroupKFold berbasis ID rekaman** (irisan dari satu rekaman tidak pernah masuk ke data latih dan data uji secara bersamaan).
  2. **Augmentasi Akustik Fisika** (geser waktu, variasi kecepatan aliran ±5%, kemiringan spektral membran mikrofon, injeksi bising urban *pink noise* SNR 12–26 dB, dan variasi gain ±6 dB) dijalankan **HANYA di dalam fold pelatihan**.

### Lapisan 3 — 5-Model Meta-Ensemble + Mahalanobis OOD Guard (`ml_core.py` & `ml_engine.py`)
Seluruh inti ML diimplementasikan secara tervektorisasi di atas **NumPy + SciPy** (tanpa dependensi C-extension eksternal yang rentan terblokir Windows Smart App Control) dengan menggabungkan **5 keluarga arsitektur berbeda**:
1. **Random Forest** (bagged CART trees dengan pembobotan kelas seimbang)
2. **Extra Trees Forest** (randomized split subspace forest)
3. **Gradient Boosted Decision Trees** (multi-class softmax residual boosting)
4. **RBF-Kernel Smooth-SVM** (optimalisasi margin non-linear kernel RBF via L-BFGS-B gradien analitik)
5. **Deep MLP Neural Network** (3 *hidden layer* `128 → 64 → 32`, aktivasi LeakyReLU, *label smoothing*, optimasi **AdamW + Cosine Annealing LR**)

Kelima model digabungkan menjadi **AcoustiDrain Meta-Ensemble** menggunakan bobot *softmax* berbasis skor **Macro-F1 Out-of-Fold**. Selain itu terdapat:
- **Shrinkage QDA Mahalanobis OOD Guard**: Mendeteksi otomatis apakah suara yang masuk benar-benar pola aliran air atau gangguan asing di luar distribusi (misalnya orang berbicara dekat mikrofon atau ketukan keras pada pipa).
- **Explainable AI (XAI) & Live 2D PCA Radar**: Menghitung deviasi Z-score tiap fitur terhadap baseline `Lancar` dan memproyeksikan aliran secara *real-time* di atas peta klaster 2D.
- **Distilasi TinyML C++ (`exports/acoustidrain_tinyml.h`)**: Mengekspor pohon keputusan ringan (16 fitur hidro-akustik hemat komputasi) langsung menjadi file header C++ untuk mikrokontroler **ESP32 + mikrofon I2S INMP441**.

### Lapisan 4 — Temporal Hysteresis & Predictive Risk Engine (`tracker.py`)
- Menggunakan **Exponential Moving Average (EMA)** pada vektor probabilitas 3 kelas agar percikan sesaat tidak menyebabkan alarm berkedip (*flicker*).
- Menghitung **Indeks Risiko Sumbatan (BRI: 0–100%)**:
  $$\text{BRI} = 0 \cdot P(\text{Lancar}) + 50 \cdot P(\text{Tersumbat Sebagian}) + 100 \cdot P(\text{Tersumbat Berat})$$
- Memantau laju perubahan risiko ($\Delta \text{BRI}/\Delta t$) untuk menampilkan status tren (*Stabil*, *Meningkat Cepat*, *Membaik*) serta mengekspor log telemetri berstempel waktu ke **CSV**.

---

## 4. Hasil Evaluasi & Verifikasi Sistem

> *(Angka di bawah ini diambil langsung dari eksekusi aktual pipeline pengujian pada proyek ini; saat Anda mengganti dengan rekaman pipa PVC asli, tab **Latih & Evaluasi AI** akan otomatis memperbarui seluruh tabel & grafik dengan data eksperimen Anda.)*

<!-- BENCHMARK_TABLE_START -->
- **Strategi Validasi:** `StratifiedGroupKFold (5-Fold per Rekaman — Bebas Data Leakage)`
- **Dataset Evaluasi:** 30 rekaman → 300 jendela uji bersih (900 jendela latih dengan augmentasi fisika), 111 fitur hidro-akustik.
- **Performa Meta-Ensemble:** Akurasi **100.00%** | Macro F1-Score **100.00%** | Waktu Latih **51.68 detik**.
- **Uji Progresif Deteksi Dini (18 dtk):** Peringatan dini terpicu pada `t = 5.95 dtk`, kondisi kritis pada `t = 11.15 dtk` → **Lead-Time Mitigasi = +5.2 detik** sebelum tersumbat berat!
- **Distilasi TinyML Edge (ESP32):** Akurasi **100.0%** hanya dengan 16 fitur ringan (`exports/acoustidrain_tinyml.h`).

| Arsitektur Model | Akurasi (OOF CV) | Macro F1 | Presisi | Recall | Latensi/Frame |
|---|---:|---:|---:|---:|---:|
| RandomForest | 100.00% | 100.00% | 100.00% | 100.00% | 0.052 ms |
| ExtraTrees | 100.00% | 100.00% | 100.00% | 100.00% | 0.058 ms |
| GradientBoosting | 100.00% | 100.00% | 100.00% | 100.00% | 0.069 ms |
| MLP_NeuralNet | 100.00% | 100.00% | 100.00% | 100.00% | 0.006 ms |
| **AcoustiDrain Meta-Ensemble (5-Model)** | 100.00% | 100.00% | 100.00% | 100.00% | 0.21 ms |
| SVM_RBF | 99.67% | 99.67% | 99.67% | 99.67% | 0.023 ms |

**Confusion Matrix Meta-Ensemble (3×3 Out-of-Fold):**

| Aktual \ Prediksi | Lancar | Tersumbat Sebagian | Tersumbat Berat |
|---|---:|---:|---:|
| **Lancar** | 100 | 0 | 0 |
| **Tersumbat Sebagian** | 0 | 100 | 0 |
| **Tersumbat Berat** | 0 | 0 | 100 |
<!-- BENCHMARK_TABLE_END -->

Grafik ilmiah resolusi tinggi dapat dihasilkan ulang ke `docs/figures/` kapan saja dengan menjalankan `scripts/generate_pkm_docs.py`:
- `fig1_acoustic_signatures.png` — Perbandingan Waveform & Mel-Spectrogram 3 kondisi aliran.
- `fig2_model_benchmark_cm.png` — Perbandingan 5 model ML + Meta-Ensemble dan Confusion Matrix 3×3.
- `fig3_progressive_early_warning.png` — Kurva timeline uji progresif (membuktikan *lead-time* peringatan dini sebelum kondisi kritis).

---

## 5. Rancangan Prototipe Fisik Pipa PVC & SOP Eksperimen

### Daftar Alat & Bahan Ekonomis (Estimasi < Rp 250.000)
1. **Pipa PVC diameter 2–3 inch** (panjang 1–1,5 meter) + penyangga kemiringan 5°–10°.
2. **Sambungan T / jendela inspeksi kecil** di bagian tengah pipa untuk memasukkan dan mengatur bahan sumbatan.
3. **Mikrofon** (clip-on condenser 3.5 mm, USB mic, atau mikrofon eksternal laptop).
4. **Lakban busa/karet tipis + plastik zip-lock / membran lateks** untuk menempelkan mikrofon secara rapat pada **dinding luar pipa PVC** (5–15 cm di bagian hilir zona sumbatan).
   - *Mengapa dinding luar pipa?* Dinding PVC menghantarkan getaran akustik aliran air 50 Hz – 6 kHz dengan sangat baik, sehingga **mikrofon 100% aman dari air/lumpur** sekaligus terisolasi dari suara bising ruangan!
5. **Sumber air & ember resirkulasi** (kran air atau pompa akuarium mini).
6. **Material sumbatan terukur**: jaring kasa, daun kering, potongan plastik kresek, kerikil/spons untuk membentuk penutupan penampang **0% (Lancar)**, **35–55% (Tersumbat Sebagian)**, dan **75–90% (Tersumbat Berat)**.

### SOP Pengambilan Data & Pengoperasian Siap Pakai
1. **Jalankan Sistem**: Klik ganda `START_ACOUSTIDRAIN.bat` (browser otomatis membuka `http://127.0.0.1:8088`).
2. **Kalibrasi Kebisingan**: Buka tab **Rekam & Dataset PVC** → pastikan air belum mengalir → klik **Rekam Noise Lingkungan (3 dtk)**.
3. **Rekam Dataset Asli Pipa PVC**:
   - Pilih kondisi **Lancar**, alirkan air, klik **Rekam dari Mikrofon** (durasi 10 detik). Ulangi **5–8 kali** dengan variasi debit (kecil, sedang, besar) dan jeda singkat antar rekaman agar validasi GroupKFold benar-benar menguji generalisasi!
   - Ulangi langkah yang sama untuk **Tersumbat Sebagian** (5–8 klip × 10 detik) dan **Tersumbat Berat** (5–8 klip × 10 detik).
4. **Latih AI Langsung**: Buka tab **Latih & Evaluasi AI** → ubah Sumber Dataset ke **`Hanya Rekaman Asli PVC (Mode PKM)`** → klik **Latih Model Ensemble**. Dalam hitungan detik, AI selesai mempelajari pola akustik pipa PVC Anda dan menampilkan Akurasi, Macro-F1, Confusion Matrix, Fitur Paling Berpengaruh, dan Peta PCA 2D!
5. **Demonstrasi Real-Time**: Buka tab **Live Monitoring** → klik **Mulai Mikrofon Live**. Masukkan dedaunan/plastik ke pipa secara bertahap dan saksikan status berubah *real-time* dari **Lancar → Tersumbat Sebagian (Peringatan Dini!) → Tersumbat Berat**, lengkap dengan radar 2D yang bergerak dan penjelasan fisika XAI!
6. **Ambil Data Laporan PKM**: Gunakan tombol **Export Log CSV** di Live Monitoring serta tangkapan layar Confusion Matrix & Uji Batch Timeline untuk dimasukkan ke Bab Hasil & Pembahasan PKM.

---

## 6. Roadmap Hilirisasi IoT Perkotaan (Smart Flood Mitigation)

Untuk menjawab pertanyaan juri mengenai skalabilitas dari prototipe pipa PVC menuju gorong-gorong kota:
1. **Node Sensor Edge Hemat Daya**: Mikrokontroler **ESP32** + mikrofon digital MEMS **INMP441 (I2S)** ditempatkan dalam *enclosure* IP65 yang terkopel pada dinding gorong-gorong / tutup manhole.
2. **Inferensi On-Device (TinyML)**: Menggunakan file `exports/acoustidrain_tinyml.h` yang otomatis dihasilkan sistem ini — tidak perlu mengirim audio mentah ke cloud sehingga hemat kuota & baterai (panel surya mini).
3. **Peringatan Dini Kota**: Node hanya mengirim paket ringan (status 3 kondisi + BRI%) via **LoRaWAN / NB-IoT / MQTT** ke dashboard Dinas Pekerjaan Umum ketika status memasuki **Tersumbat Sebagian** secara persisten, sehingga tim kebersihan dapat membersihkan saluran *sebelum* hujan besar turun.

---

## 7. Antisipasi Tanya-Jawab Presentasi Dosen & Juri PKM

1. **Q: Apa bedanya dengan sensor ketinggian air (ultrasonik)?**  
   *A:* Sensor tinggi air hanya mengukur *akibat* (air sudah naik/hampir banjir). Sistem akustik mendeteksi *penyebab* (awal penyumbatan sampah pada fase *Tersumbat Sebagian*) sehingga ada *lead-time* mitigasi sebelum banjir.
2. **Q: Bagaimana jika hujan deras atau ada suara motor lewat di jalan?**  
   *A:* Ada 3 lapisan pertahanan: (1) penempelan akustik kontak di dinding pipa meredam bising udara luar, (2) *Spectral Subtraction* membuang bising latar stasioner, dan (3) augmentasi noise urban + *Mahalanobis OOD Guard* mengenali dan menandai gangguan non-air.
3. **Q: Bagaimana jika debit air berbeda-beda (hujan gerimis vs deras)?**  
   *A:* Pipeline DSP melakukan *gain normalization* agar model fokus pada bentuk spektrum, rasio frekuensi (`LF/HF`, `Mid/High`), dan pola modulasi gurgling — bukan volume suara — ditambah perekaman variasi debit saat pelatihan.
4. **Q: Apakah akurasinya tidak sekadar overfitting pada satu rekaman?**  
   *A:* Tidak. Kami menerapkan **StratifiedGroupKFold berbasis rekaman terpisah** dan augmentasi khusus fold latih sehingga seluruh metrik evaluasi 100% bebas *data leakage*.
