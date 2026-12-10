---
title: RIPKI - Penerjemah BISINDO
emoji: 🤟
colorFrom: yellow
colorTo: green
sdk: static
app_file: index.html
pinned: false
---

# RIPKI — Penerjemah Bahasa Isyarat BISINDO (Static Web)

Aplikasi web statis untuk penerjemahan BISINDO (Kata, Huruf, Angka) secara real-time di browser menggunakan **TensorFlow.js** dan **MediaPipe HandLandmarker**. Seluruh pemrosesan video dan inferensi model berjalan lokal di browser pengguna tanpa backend server.

Model statis di `models/<mode>/` dihasilkan dari `.keras` oleh `scripts/convert_tfjs.py` di repositori utama.
