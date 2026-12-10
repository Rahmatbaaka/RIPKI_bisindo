import glob
import os
import time
from collections import deque

os.environ["GLOG_minloglevel"] = "2"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

import cv2
import numpy as np
import streamlit as st
import tensorflow as tf

from hand_extractor import HandKeypointExtractor

# ==============================================================================
# 1. KONFIGURASI 3 MODEL & DAFTAR KELAS
# ==============================================================================
NUM_FEATURES = 126
MAX_BUFFER_FRAMES = 45

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

MODELS_CONFIG = {
    "kata": {
        "label": "Model Kata (Dinamis)",
        "icon": "💬",
        "model_dir": os.path.join(BASE_DIR, "..", "models_src", "legacy", "kata"),
        "time_steps": 45,
        "classes": [
            "00_saya", "01_kamu", "02_terima_kasih", "03_tolong", "04_halo",
            "05_maaf", "06_sama_sama", "07_permisi", "08_dia", "09_kita",
            "10_nama", "11_ya", "12_tidak", "13_baik", "14_makan",
            "15_minum", "16_mau", "17_pergi", "18_datang", "19_belajar",
            "20_mengerti", "21_apa", "22_siapa", "23_di_mana", "24_perkenalkan",
            "25_kopi", "26_assalamualaikum", "27_waalaikumussalam", "28_salam_kenal"
        ]
    },
    "huruf": {
        "label": "Model Huruf (Abjad A-Z)",
        "icon": "🔤",
        "model_dir": os.path.join(BASE_DIR, "..", "models_src", "legacy", "huruf"),
        "time_steps": 20,
        "classes": [f"{i:02d}_{chr(97 + i)}" for i in range(26)]
    },
    "angka": {
        "label": "Model Angka (1-10)",
        "icon": "🔢",
        "model_dir": os.path.join(BASE_DIR, "..", "models_src", "legacy", "angka"),
        "time_steps": 20,
        "classes": [f"{i:02d}_{i}" for i in range(1, 11)]
    }
}


def format_clean_label(raw_label: str) -> str:
    """Mengubah format '02_terima_kasih' atau '00_a' menjadi 'TERIMA KASIH' / 'A'."""
    if "_" in raw_label:
        raw_label = raw_label.split("_", 1)[1]
    return raw_label.replace("_", " ").upper()


def find_keras_file(folder_path: str) -> str | None:
    """Mencari file .keras pertama di dalam folder target."""
    if not os.path.exists(folder_path):
        return None
    keras_files = sorted(glob.glob(os.path.join(folder_path, "*.keras")))
    return keras_files[0] if keras_files else None


# ==============================================================================
# 2. CACHING RESOURCE (MODEL & MEDIAPIPE)
# ==============================================================================
@st.cache_resource(show_spinner="Memuat 3 Model BISINDO & MediaPipe...")
def load_all_resources():
    extractor = HandKeypointExtractor(
        detection_confidence=0.7,
        tracking_confidence=0.7
    )
    loaded_models = {}
    model_paths = {}

    for key, cfg in MODELS_CONFIG.items():
        path = find_keras_file(cfg["model_dir"])
        model_paths[key] = path
        if path and os.path.exists(path):
            loaded_models[key] = tf.keras.models.load_model(path, compile=False)
        else:
            loaded_models[key] = None

    return extractor, loaded_models, model_paths


def predict_fast(model, sequence_array: np.ndarray, class_names: list[str]) -> tuple[str, float]:
    """Inferensi cepat tanpa overhead model.predict() untuk real-time webcam."""
    input_tensor = tf.convert_to_tensor(
        np.expand_dims(sequence_array, axis=0), dtype=tf.float32
    )
    probs = model(input_tensor, training=False).numpy()[0]
    best_idx = int(np.argmax(probs))
    confidence = float(probs[best_idx])
    clean_label = format_clean_label(class_names[best_idx])
    return clean_label, confidence


# ==============================================================================
# 3. KONFIGURASI HALAMAN & SESSION STATE
# ==============================================================================
st.set_page_config(
    page_title="BISINDO Real-Time Translator (3 Model Simultan)",
    page_icon="🤟",
    layout="wide"
)

if "camera_active" not in st.session_state:
    st.session_state.camera_active = False
if "transcript" not in st.session_state:
    st.session_state.transcript = []
if "last_committed_token" not in st.session_state:
    st.session_state.last_committed_token = ""
if "last_commit_time" not in st.session_state:
    st.session_state.last_commit_time = 0.0

extractor, models, model_paths = load_all_resources()

# ==============================================================================
# 4. SIDEBAR KONTROL & STATUS MODEL
# ==============================================================================
with st.sidebar:
    st.header("⚙️ Pengaturan Deteksi")

    camera_index = st.number_input("Indeks Kamera", min_value=0, max_value=5, value=0, step=1)
    infer_interval = st.slider(
        "Interval Prediksi (Frame)",
        min_value=1,
        max_value=5,
        value=2,
        help="Menjalankan prediksi setiap N frame agar tampilan video tetap halus."
    )

    st.divider()
    st.subheader("🎯 Model Aktif & Threshold")

    active_flags = {}
    thresholds = {}
    default_thresh = {"kata": 0.75, "huruf": 0.75, "angka": 0.75}

    for key, cfg in MODELS_CONFIG.items():
        model_ready = models[key] is not None
        active_flags[key] = st.toggle(
            f"{cfg['icon']} {cfg['label']}",
            value=model_ready,
            disabled=not model_ready
        )
        thresholds[key] = st.slider(
            f"Min. Confidence {key.capitalize()}",
            min_value=0.40,
            max_value=0.98,
            value=default_thresh[key],
            step=0.02,
            key=f"thresh_{key}",
            disabled=not active_flags[key]
        )
        if model_ready:
            st.caption(f"✅ `{os.path.basename(model_paths[key])}`")
        else:
            st.caption(f"⚠️ File `.keras` belum ada di `{cfg['model_dir']}/`")

    st.divider()
    st.subheader("📝 Pengaturan Transkrip")
    stability_frames = st.slider(
        "Stabilitas Konsistensi (Prediksi)",
        min_value=2,
        max_value=12,
        value=4,
        help="Jumlah deteksi berturut-turut yang sama sebelum otomatis masuk ke kalimat."
    )
    cooldown_sec = st.slider(
        "Jeda Antar Kata/Huruf (Detik)",
        min_value=0.5,
        max_value=4.0,
        value=1.5,
        step=0.5
    )

# ==============================================================================
# 5. HEADER & TOMBOL KONTROL UTAMA
# ==============================================================================
st.title("🤟 Pengenalan Bahasa Isyarat BISINDO (3 Model Simultan)")
st.caption(
    "Mendeteksi **Kata (45 Frame)**, **Huruf A–Z (20 Frame)**, dan **Angka 1–10 (20 Frame)** "
    "secara bersamaan dalam satu aliran kamera."
)

ctrl_col1, ctrl_col2, ctrl_col3, ctrl_col4, ctrl_col5 = st.columns([1.2, 1.2, 1, 1, 1])

with ctrl_col1:
    if st.button("▶️ Mulai Kamera", type="primary", use_container_width=True, disabled=st.session_state.camera_active):
        st.session_state.camera_active = True
        st.rerun()

with ctrl_col2:
    if st.button("⏹️ Hentikan Kamera", use_container_width=True, disabled=not st.session_state.camera_active):
        st.session_state.camera_active = False
        st.rerun()

with ctrl_col3:
    if st.button("␣ Spasi", use_container_width=True):
        st.session_state.transcript.append(" ")

with ctrl_col4:
    if st.button("⌫ Hapus", use_container_width=True):
        if st.session_state.transcript:
            st.session_state.transcript.pop()

with ctrl_col5:
    if st.button("🗑️ Reset", use_container_width=True):
        st.session_state.transcript = []
        st.session_state.last_committed_token = ""

# ==============================================================================
# 6. TATA LETAK UTAMA (KAMERA DI KIRI, HASIL 3 MODEL DI KANAN)
# ==============================================================================
col_video, col_panel = st.columns([1.35, 1])

with col_video:
    video_placeholder = st.empty()
    buffer_status_placeholder = st.empty()

with col_panel:
    st.subheader("🏆 Hasil Terbaca Utama (Gabungan 3 Model)")
    winner_placeholder = st.empty()

    st.subheader("📊 Pembacaan Simultan Per Model")
    card_kata = st.empty()
    card_huruf = st.empty()
    card_angka = st.empty()

    st.subheader("💬 Susunan Kalimat / Ejaan")
    transcript_placeholder = st.empty()


def render_model_cards(preds: dict):
    """Memperbarui 3 kartu status model secara real-time."""
    card_containers = {"kata": card_kata, "huruf": card_huruf, "angka": card_angka}

    for key, container in card_containers.items():
        cfg = MODELS_CONFIG[key]
        info = preds[key]
        with container.container(border=True):
            c1, c2 = st.columns([2, 1])
            c1.markdown(f"**{cfg['icon']} {cfg['label']}**")
            c2.markdown(f"<div style='text-align:right; color:#888;'>{info['status']}</div>", unsafe_allow_html=True)

            if info["valid"]:
                st.markdown(f"### `{info['label']}` ({info['conf'] * 100:.1f}%)")
            else:
                st.markdown(f"### {info['label']}")
            st.progress(min(max(info["conf"], 0.0), 1.0))


def render_transcript():
    """Menampilkan hasil susunan kata, huruf, dan angka yang terkumpul."""
    joined_text = ""
    for item in st.session_state.transcript:
        if item == " ":
            joined_text += " "
        elif len(item) == 1 and item.isalpha():
            # Huruf berurutan digabung rapat seperti mengeja kata (misal: B-U-D-I -> BUDI)
            if joined_text and not joined_text.endswith(" ") and len(joined_text.split()[-1]) >= 1:
                joined_text += item
            else:
                joined_text += item
        else:
            # Kata utuh atau angka dipisahkan spasi otomatis
            if joined_text and not joined_text.endswith(" "):
                joined_text += " "
            joined_text += item + " "

    with transcript_placeholder.container(border=True):
        if joined_text.strip():
            st.markdown(f"## {joined_text}")
        else:
            st.info("Belum ada isyarat terkunci. Lakukan gerakan di depan kamera...")


# Tampilan awal sebelum kamera dinyalakan
default_preds = {
    k: {"label": "Menunggu Kamera...", "conf": 0.0, "valid": False, "status": "Standby"}
    for k in MODELS_CONFIG
}
render_model_cards(default_preds)
render_transcript()

with winner_placeholder.container(border=True):
    st.markdown("### ⏸️ Kamera Belum Aktif")
    st.caption("Klik tombol **▶️ Mulai Kamera** di atas untuk memulai pengujian langsung.")

# ==============================================================================
# 7. LOOP REAL-TIME WEBCAM & INFERENSI 3 MODEL SEKALIGUS
# ==============================================================================
if st.session_state.camera_active:
    cap = cv2.VideoCapture(int(camera_index))
    if not cap.isOpened():
        st.error(f"Gagal membuka kamera pada indeks {camera_index}. Coba ubah indeks kamera di sidebar.")
        st.session_state.camera_active = False
    else:
        sequence_buffer = deque(maxlen=MAX_BUFFER_FRAMES)
        frame_counter = 0
        candidate_token = ""
        candidate_streak = 0

        latest_preds = {
            k: {"label": "Mengumpulkan frame...", "conf": 0.0, "valid": False, "status": "Buffering"}
            for k in MODELS_CONFIG
        }
        winner_text = "Menunggu Tangan..."
        winner_sub = "Arahkan tangan ke depan kamera"

        try:
            while st.session_state.camera_active and cap.isOpened():
                ret, frame = cap.read()
                if not ret:
                    st.warning("Koneksi kamera terputus.")
                    break

                frame = cv2.flip(frame, 1)
                keypoints, results = extractor.process(frame)
                extractor.draw_landmarks(frame, results)

                hand_detected = bool(np.any(keypoints != 0.0))
                sequence_buffer.append(keypoints)
                frame_counter += 1

                if not hand_detected:
                    candidate_token = ""
                    candidate_streak = 0
                    winner_text = "Menunggu Tangan..."
                    winner_sub = "Tidak ada tangan terdeteksi di frame"
                    for k in MODELS_CONFIG:
                        latest_preds[k] = {
                            "label": "Tidak ada tangan",
                            "conf": 0.0,
                            "valid": False,
                            "status": "Idle"
                        }
                elif frame_counter % infer_interval == 0:
                    buf_len = len(sequence_buffer)
                    buf_list = list(sequence_buffer)
                    valid_candidates = []

                    for key, cfg in MODELS_CONFIG.items():
                        req_steps = cfg["time_steps"]
                        if not active_flags[key] or models[key] is None:
                            latest_preds[key] = {
                                "label": "Nonaktif",
                                "conf": 0.0,
                                "valid": False,
                                "status": "Off"
                            }
                            continue

                        if buf_len < req_steps:
                            latest_preds[key] = {
                                "label": f"Buffering ({buf_len}/{req_steps})",
                                "conf": buf_len / req_steps,
                                "valid": False,
                                "status": f"{buf_len}/{req_steps}f"
                            }
                            continue

                        seq_slice = np.array(buf_list[-req_steps:], dtype=np.float32)
                        pred_label, conf = predict_fast(models[key], seq_slice, cfg["classes"])

                        is_confident = conf >= thresholds[key]
                        latest_preds[key] = {
                            "label": pred_label if is_confident else f"Ragu ({pred_label})",
                            "conf": conf,
                            "valid": is_confident,
                            "status": f"{req_steps}f OK"
                        }

                        if is_confident:
                            valid_candidates.append((key, pred_label, conf))

                    # Pilih prediksi terbaik dari 3 model yang lolos threshold
                    if valid_candidates:
                        # Prioritaskan confidence tertinggi di antara model aktif
                        best_key, best_label, best_conf = max(valid_candidates, key=lambda x: x[2])
                        winner_text = f"{MODELS_CONFIG[best_key]['icon']} {best_label}"
                        winner_sub = f"Kategori: {best_key.upper()} | Keyakinan: {best_conf * 100:.1f}%"

                        # Filter stabilitas sebelum mengunci ke transkrip kalimat
                        token_signature = f"{best_key}:{best_label}"
                        if token_signature == candidate_token:
                            candidate_streak += 1
                        else:
                            candidate_token = token_signature
                            candidate_streak = 1

                        now = time.time()
                        if candidate_streak >= stability_frames:
                            if (
                                token_signature != st.session_state.last_committed_token
                                or (now - st.session_state.last_commit_time) >= cooldown_sec
                            ):
                                st.session_state.transcript.append(best_label)
                                st.session_state.last_committed_token = token_signature
                                st.session_state.last_commit_time = now
                                candidate_streak = 0
                    else:
                        candidate_token = ""
                        candidate_streak = 0
                        winner_text = "Menganalisis Gerakan..."
                        winner_sub = "Belum ada model mencapai ambang keyakinan"

                # Overlay ringan di frame kamera
                cv2.rectangle(frame, (10, 10), (630, 58), (20, 20, 20), -1)
                cv2.putText(
                    frame,
                    f"Terdeteksi: {winner_text.encode('ascii', 'ignore').decode().strip()}",
                    (22, 42),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.85,
                    (0, 255, 120),
                    2
                )

                frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                video_placeholder.image(frame_rgb, channels="RGB", use_container_width=True)
                buffer_status_placeholder.caption(
                    f"Buffer Sekuens: **{len(sequence_buffer)}/{MAX_BUFFER_FRAMES} frame** | "
                    f"Status Tangan: **{'Terdeteksi' if hand_detected else 'Kosong'}**"
                )

                with winner_placeholder.container(border=True):
                    st.markdown(f"## {winner_text}")
                    st.caption(winner_sub)

                render_model_cards(latest_preds)
                render_transcript()

                time.sleep(0.01)
        finally:
            cap.release()