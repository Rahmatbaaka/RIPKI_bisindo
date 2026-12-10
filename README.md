# RIPKI — Penerjemah Bahasa Isyarat BISINDO

Proyek deteksi bahasa isyarat BISINDO (Kata, Huruf, Angka) dengan inferensi produksi berbasis **Static Web (TensorFlow.js)** di `ripki_deploy/web/`.

## Struktur Folder

- `bisindo_data_collector/` — Perekaman landmark MediaPipe, validasi dataset `.npy`, dan uji model lokal (`main.py`, `validate_dataset.py`, `app.py`, `uji_model.py`).
- `training/` — Notebook training (`RIPKI.ipynb`) dan hasil evaluasi (`evaluation_results/`).
- `scripts/` — Utilitas lokal: `features.py` (ekstraksi 252 fitur rujukan), `convert_tfjs.py`, dan `setup_assets.py`.
- `models_src/` *(di-ignore Git)* — Model `.keras` dan `deployment_metadata_<mode>.json` sumber konversi TF.js, serta `legacy/`.
- `ripki_deploy/web/` — Aplikasi web statis mandiri (HTML/CSS/JS + model TF.js + MediaPipe WASM/task) siap upload ke Hugging Face Static Space.
- `_archive_flask/` *(di-ignore Git)* — Arsip legacy backend Flask.

## Setup Environment Lokal (Collector & Uji)

```powershell
python -m venv .venv
.venv\Scripts\pip install -r requirements-collector.txt
cd bisindo_data_collector
..\.venv\Scripts\python main.py
```

## Alur Training & Konversi TF.js

1. **Training**: Jalankan `training/RIPKI.ipynb` di Google Colab untuk melatih model 252 fitur. Setelah selesai, salin `bisindo_<mode>_best.keras` ke `models_src/` dan rename `deployment_metadata.json` menjadi `deployment_metadata_<mode>.json` (`kata`, `huruf`, `angka`).
2. **Konversi**: Gunakan venv terpisah/sementara dengan `requirements-convert.txt`, lalu jalankan:
   ```powershell
   python scripts/convert_tfjs.py
   ```
   Output statis akan ditulis ke `ripki_deploy/web/models/<mode>/` beserta `metadata.json`.
3. **Uji Paritas (Python ↔ JS)**:
   ```powershell
   python tests/make_parity_fixture.py
   node tests/parity_check.mjs
   ```

## Deploy ke Hugging Face Static Space

Folder `ripki_deploy/web/` sudah mandiri (`README.md` dengan `sdk: static` dan `.gitattributes` Git LFS). Upload isi folder `web/` saja ke Space:

```powershell
hf upload <user>/<space> ripki_deploy/web . --repo-type space
```

Alternatifnya, clone repositori Hugging Face Space lalu salin seluruh isi `ripki_deploy/web/` ke root clone tersebut dan `git push`.
