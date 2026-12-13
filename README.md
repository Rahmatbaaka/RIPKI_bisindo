# RIPKI — Riset Isyarat Pengenalan Kata Indonesia

**Sistem Pengenalan Bahasa Isyarat Indonesia (BISINDO) Dinamis dan Statis secara Real-Time Berbasis Web dengan TensorFlow.js**

- **Demo Aplikasi Web (Hugging Face Static Space):** https://huggingface.co/spaces/k4geyama/ripki-bisindo
- **Institusi:** Program Studi S1 Teknik Informatika, Universitas Negeri Surabaya (UNESA)
- **Mata Kuliah:** Kecerdasan Buatan (Dosen Pengampu: Dr. Yuni Yamasari, S.Kom., M.Kom.)

---

## 1. Gambaran Umum Proyek

**RIPKI** adalah sistem penerjemah Bahasa Isyarat Indonesia (BISINDO) ke dalam teks dan suara secara waktu nyata (*real-time*) yang berjalan langsung di peramban web tanpa memerlukan perangkat sarung tangan sensor (*sensor gloves*), instalasi aplikasi tambahan, maupun server inferensi eksternal.

Seluruh proses pelacakan kerangka tangan (*MediaPipe Hand Landmarker*) dan inferensi model *Deep Learning* (*TensorFlow.js GraphModel*) dieksekusi di sisi klien (*client-side inference*) melalui akselerasi WebGL/WebAssembly sehingga menjaga privasi aliran kamera pengguna dan menghilangkan latensi jaringan.

### Cakupan Mode Deteksi
1. **Mode Kata Dinamis (`29` Kelas — `45` Frame / ~1,5 detik):** Mengenali kosakata percakapan dasar BISINDO (`00_saya` hingga `28_salam_kenal`).
2. **Mode Huruf Alfabet (`26` Kelas — `20` Frame / ~0,67 detik):** Mengenali ejaan jari abjad `A–Z` (`00_a` hingga `25_z`) dan merangkainya secara otomatis menjadi kata utuh.
3. **Mode Angka BISINDO (`11` Kelas Konfigurasi / `10` Kelas Aktif — `20` Frame / ~0,67 detik):** Mengenali bilangan `01_1` hingga `10_10` pada model produksi aktif (`00_0` disiapkan pada konfigurasi dataset).

### Tim Pengembang (Universitas Negeri Surabaya)

| Nama Lengkap | NIM | Peran | Cakupan Modul |
| :--- | :--- | :--- | :--- |
| **Rifqi Ilham Rizqullah** | `25051204209` | *Computer Vision Engineer* | Akuisisi data webcam, ekstraksi 126 *landmark* 2 tangan, & validasi `.npy` (`bisindo_data_collector/`) |
| **Rahmat Hidayat** | `25051204070` | *Machine Learning Engineer* | Rekayasa 252 fitur, augmentasi data, komparasi 27 model RNN, & evaluasi (`training/`, `scripts/features.py`) |
| **Muhammad Ghazwan Caesaryan** | `25051204097` | *Backend & Deployment Engineer* | Konversi `.keras` ke `.tfjs`, uji paritas Python–JS, aset offline, & deployment HF Space (`scripts/`, `tests/`, `ripki_deploy/web/`) |
| **Izad Emil Laahut** | `25051204147` | *Frontend Engineer* | *Camera loop* browser, *sliding window*, filter *threshold/cooldown*, transkrip & TTS (`ripki_deploy/web/`) |

---

## 2. Arsitektur & Alur Pipeline Sistem

```text
[1. Akuisisi & Validasi Data: bisindo_data_collector/]
  Webcam (BGR -> RGB) -> MediaPipe HandLandmarker (2 tangan, 21 titik/tangan)
                      -> Vektor (126,) float32 [Left 0:63, Right 63:126]
                      -> Perekaman Sekuens .npy (T=45 Kata | T=20 Huruf/Angka)
                      -> Validasi Dataset (2.627 sampel tervalidasi)

[2. Pelatihan & Evaluasi Model: training/RIPKI.ipynb]
  File .npy (T, 126) -> SafeDataSplitter (70% Train / 15% Val / 15% Test)
                     -> MatrixAugmenter (6x variasi khusus data latih)
                     -> Feature Engineering (126 -> 252 fitur: Wrist-Center + Palm-Scale + Velocity)
                     -> Training 27 Model: Conv1D(128) + RNN (LSTM / BiLSTM / GRU) + Dual Pooling
                     -> Model Pemenang (.keras) + 85 Artefak Evaluasi (CSV, PNG, CM .npy, Report TXT)

[3. Uji Lokal, Konversi TF.js, & Uji Paritas: uji_model.py, scripts/, tests/]
  Model Kata (.keras) -> Uji Webcam Lokal Cepat (bisindo_data_collector/uji_model.py)
  3 Model Terbaik     -> scripts/convert_tfjs.py (Static Unrolled Graph) -> ripki_deploy/web/models/
  Python vs JS        -> tests/parity_check.mjs (4/4 kasus lulus, selisih maks 4.77e-7 < 1e-4)

[4. Aplikasi Web Lokal & Produksi: ripki_deploy/web/]
  Uji Web Lokal (HTTP Server) -> Deploy Hugging Face Static Space (sdk: static + Git LFS)
  Browser 640x480 -> camera.js (MediaPipe WASM/GPU) -> core.js (Resample + 252 Fitur)
                  -> translate.js (TF.js GraphModel + Threshold >=0,70 + 3-Streak + Cooldown 2s)
                  -> Transkrip Kalimat, Teks Besar, & Text-to-Speech (id-ID)
```

---

## 3. Ringkasan Hasil Eksperimen & Model Produksi

Sebanyak `2.627` berkas `.npy` (`1.525` kata, `802` huruf, `300` angka) dievaluasi pada `27` eksperimen (`3` arsitektur `LSTM`, `BiLSTM`, `GRU` × `3` varian *Baseline*, *Deep*, *Regularized* × `3` kategori). Seluruh kandidat mencapai kondisi *Good Fit* dengan selisih akurasi *train–val* pada rentang `-0,0365` hingga `+0,0257`.

| Kategori | Model Terpilih | Dimensi Input | Kelas Aktif | Test Accuracy | Top-3 Accuracy | Macro F1-Score | Ukuran Keras | Latensi Rata-rata |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Kata Dinamis** | `gru_baseline` | `(45, 252)` | `29` | **98,25%** (`225/229`) | **99,56%** | **0,9833** | `2,72 MB` | `221,85 ms` (`4,5 FPS`) |
| **Huruf Alfabet** | `lstm_baseline` | `(20, 252)` | `26` | **100,00%** (`121/121`) | **1,0000** | **1,0000** | `3,09 MB` | `112,29 ms` (`8,9 FPS`) |
| **Angka BISINDO** | `lstm_baseline` | `(20, 252)` | `10` (`1–10`) | **100,00%** (`45/45`) | **1,0000** | **1,0000** | `3,06 MB` | `103,09 ms` (`9,7 FPS`) |

**Uji Paritas Lintas Bahasa (`tests/parity_check.mjs`):** Seluruh `4` skenario pengujian (`T=45` penuh, `T=20` penuh, satu tangan nol, dan frame nol) lulus dengan selisih absolut maksimum **`4,77 × 10⁻⁷`** terhadap fungsi rujukan Python `scripts/features.py`.

---

## 4. Struktur Direktori

```text
RIPKI_Final/
├── bisindo_data_collector/        # Modul akuisisi webcam, ekstraksi landmark, validasi, & uji lokal Kata
│   ├── base_processor.py          # Kelas abstrak BaseProcessor
│   ├── config.py                  # Parameter kamera, target frame (45/20), & daftar kelas standar
│   ├── hand_extractor.py          # Ekstraktor 21 landmark × 2 tangan (126 fitur) berbasis MediaPipe
│   ├── dataset_recorder.py        # Perekam sekuens interaktif ke format .npy
│   ├── validate_dataset.py        # Pemeriksa integritas shape, NaN/Inf, & rasio frame kosong
│   ├── uji_model.py               # Skrip uji coba webcam lokal cepat untuk model Kata
│   ├── main.py                    # Entrypoint CLI perekaman dataset
│   └── hand_landmarker.task       # Bobot model MediaPipe HandLandmarker (float16)
├── training/                      # Notebook pelatihan & arsip hasil evaluasi
│   ├── RIPKI.ipynb                # Pipeline training 252 fitur, augmentasi 6x, & 27 model eksperimen
│   └── evaluation_results/        # Benchmark CSV, grafik *_history.png, *_report.txt, & *_cm.npy
├── scripts/                       # Skrip utilitas fitur, konversi TF.js, & pengunduh aset
│   ├── features.py                # Fungsi rujukan ekstraksi 252 fitur (wrist-palm-velocity)
│   ├── convert_tfjs.py            # Konverter .keras -> TF.js Static Unrolled GraphModel
│   └── setup_assets.py            # Pengunduh aset offline hand_landmarker.task untuk web
├── tests/                         # Pengujian otomatis kesamaan kalkulasi Python <-> JavaScript
│   ├── make_parity_fixture.py     # Pembangkit data uji acak dari Python
│   ├── parity_check.mjs           # Verifikator Node.js untuk core.js
│   └── parity_fixture.json        # Artefak data uji statis
└── ripki_deploy/web/              # Aplikasi web statis mandiri (siap lokal & Hugging Face Space)
    ├── index.html                 # Halaman SPA (Beranda, Terjemahkan, Panduan Kata, Batasan)
    ├── style.css                  # Gaya visual Neo-Brutalist Editorial
    ├── vocab.json                 # Daftar 29 kosakata aktif untuk panduan pengguna
    ├── js/
    │   ├── camera.js              # Stream kamera 640x480, mirroring, MediaPipe WASM/GPU, & sensor cahaya
    │   ├── core.js                # Resampling berbasis waktu & ekstraksi 252 fitur di browser
    │   ├── translate.js           # Sliding window, inferensi TF.js, 3-streak, cooldown, & TTS id-ID
    │   └── ui.js                  # Router SPA, layar penuh, & lencana status LIVE/STANDBY
    ├── models/{kata,huruf,angka}/ # Model TF.js (model.json, shard .bin, metadata.json)
    ├── vendor/                    # Pustaka lokal TF.js 4.22.0 & MediaPipe WASM (bebas CDN)
    ├── fonts/                     # Font lokal .woff2
    ├── .gitattributes             # Konfigurasi Git LFS untuk 19 berkas biner
    └── README.md                  # Metadata YAML Hugging Face Static Space (sdk: static)
```

---

## 5. Cara Penggunaan

### 5.1 Prasyarat & Instalasi Lingkungan

Pastikan **Python 3.10+** dan **Node.js 18+** (untuk pengujian paritas) sudah terpasang, lalu buat lingkungan virtual dan instal dependensi:

```bash
python -m venv .venv

# Aktivasi di Windows (PowerShell / Git Bash)
.venv\Scripts\activate
# Aktivasi di Linux / macOS
# source .venv/bin/activate

pip install numpy opencv-python mediapipe tensorflow tensorflowjs scikit-learn pandas matplotlib
```

### 5.2 Tahap 1 — Akuisisi & Validasi Dataset (`.npy`)

Jalankan skrip perekaman interaktif:

```bash
python bisindo_data_collector/main.py
```

- Pilih mode dataset pada terminal (`1` = Kata `45` frame, `2` = Huruf `20` frame, `3` = Angka `20` frame).
- Gunakan tombol kontrol pada jendela kamera:
  - **`R`**: Mulai hitung mundur 1 detik dan rekam 1 sampel `.npy`.
  - **`N` / `P`**: Pindah ke kelas berikutnya / sebelumnya.
  - **`Z`**: Hapus sampel terakhir yang baru direkam (*undo*).
  - **`Q`**: Keluar dari sesi perekaman.

Validasi seluruh berkas dataset yang terkumpul:

```bash
python bisindo_data_collector/validate_dataset.py
```

### 5.3 Tahap 2 — Pelatihan & Evaluasi Model

1. Buka dan jalankan `training/RIPKI.ipynb` (melalui Google Colab atau Jupyter Notebook).
2. Notebook akan menjalankan pemuatan data `.npy`, pembagian `70:15:15` sebelum augmentasi, augmentasi `6×` pada data latih, transformasi `126 → 252` fitur, serta pelatihan `27` model komparatif.
3. Simpan tiga bobot pemenang (`bisindo_kata_best.keras`, `bisindo_huruf_best.keras`, `bisindo_angka_best.keras`) beserta file `deployment_metadata_{mode}.json` ke direktori `models_src/`.

### 5.4 Tahap 3 — Uji Webcam Lokal Awal (Mode Kata)

Sebelum model dikonversi ke format web, lakukan pengujian cepat deteksi waktu nyata kategori Kata melalui webcam lokal:

```bash
python bisindo_data_collector/uji_model.py
```

*(Tekan `Q` pada jendela OpenCV untuk menutup pengujian).*

### 5.5 Tahap 4 — Konversi Model `.keras` ke `.tfjs` & Uji Paritas

Pastikan aset offline MediaPipe tersedia di folder web:

```bash
python scripts/setup_assets.py
```

Konversi ketiga model `.keras` menjadi graf statis TensorFlow.js (`unroll=True`) ke `ripki_deploy/web/models/`:

```bash
python scripts/convert_tfjs.py
```

Jalankan uji paritas untuk memverifikasi kesamaan nilai `252` fitur antara Python dan JavaScript:

```bash
node tests/parity_check.mjs
```

*(Pastikan keluaran menampilkan `4/4 OK` dengan `maxDiff < 1e-4`).*

### 5.6 Tahap 5 — Menjalankan & Menguji Aplikasi Web Secara Lokal

Jalankan server HTTP statis yang mengarah langsung ke direktori `ripki_deploy/web/`:

```bash
python -m http.server 8000 --directory ripki_deploy/web
```

Buka `http://localhost:8000` di peramban (Chrome/Edge/Firefox), lalu ikuti langkah penggunaan berikut:
1. Klik tombol **Mulai** pada halaman beranda dan pastikan indikator status model menunjukkan `Model: siap (3 model)`.
2. Pilih mode deteksi (**Kata**, **Huruf**, atau **Angka**) dan klik **Mulai kamera** (izinkan akses kamera pada peramban).
3. Peragakan isyarat di depan kamera pada jarak `~60–90 cm` dengan pencahayaan memadai; tahan pose akhir hingga `3` indikator konfirmasi terisi penuh dan hasil muncul di kotak transkrip.
4. Gunakan tombol utilitas pada kotak transkrip untuk menambah **Spasi**, **Hapus**, **Salin**, memperbesar tampilan melalui **Teks Besar**, atau membacakan kalimat melalui tombol **Ucapkan** (TTS Bahasa Indonesia).

### 5.7 Tahap 6 — Deployment ke Hugging Face Static Space

1. Buat Space baru di Hugging Face dengan memilih SDK **`Static`**.
2. Pastikan Git LFS aktif (`git lfs install`) agar seluruh berkas biner (`.bin`, `.wasm`, `.task`, `.woff2`) terunggah utuh sesuai aturan di `ripki_deploy/web/.gitattributes`.
3. Unggah seluruh isi folder `ripki_deploy/web/` ke repositori Space tersebut; halaman web akan otomatis aktif menggunakan `index.html`.

---

## 6. Referensi Utama

1. Alshanik, F., Aljunidi, S. Z., & Qawasmeh, E. (2025). Arabic sign language recognition with deep learning models and keypoint landmarks. *ELCVIA*, 25(2), 1–19.
2. Google AI Edge. (2024). *MediaPipe: Cross-platform, customizable ML solutions for live and streaming media*. https://github.com/google-ai-edge/mediapipe
3. Handhika, T., Zen, R. I. M., Murni, Lestari, D. P., & Sari, I. (2018). Gesture recognition for Indonesian Sign Language (BISINDO). *Journal of Physics: Conference Series*, 1028(1), 012173.
4. Kaffah, S. A., & Ramdhani, Y. (2023). Gesture recognition untuk deteksi bahasa isyarat BISINDO: Pendekatan MediaPipe dan Random Forest. *JOINTECS*, 8(3), 105–114.
5. Maritza, A. B., & Ardiansyah, R. (2026). Real-time Indonesian sign language recognition using long short-term memory and IndoBERT contextual modeling. *MALCOM*, 6(3), 1425–1436.
6. Purbojo, T., & Wijaya, A. P. (2025). Enhancing pose-based sign language recognition: A comparative study of preprocessing strategies with GRU and LSTM. *ASSET*, 7(2).
7. Subramanian, B., Olimov, B., Naik, S. M., Kim, S., Paul, K. H., & Kim, J. (2022). An integrated mediapipe-optimized GRU model for Indian sign language recognition. *Scientific Reports*, 12, 11964.
8. Vishweshwar-6. (2023). *Real-Time-Sign-Language-Interpreter*. https://github.com/Vishweshwar-6/Real-Time-Sign-Language-Interpreter
