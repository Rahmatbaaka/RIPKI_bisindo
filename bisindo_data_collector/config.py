countdown_seconds = 1
min_detection_confidence = 0.7
min_tracking_confidence = 0.7

bisindo_kata = [
    "00_saya", "01_kamu", "02_terima_kasih", "03_tolong", "04_halo",
    "05_maaf", "06_sama_sama", "07_permisi", "08_dia", "09_kita",
    "10_nama", "11_ya", "12_tidak", "13_baik", "14_makan",
    "15_minum", "16_mau", "17_pergi", "18_datang", "19_belajar",
    "20_mengerti", "21_apa", "22_siapa", "23_di_mana", "24_perkenalkan",
    "25_kopi", "26_assalamualaikum", "27_waalaikumussalam", "28_salam_kenal"
]

bisindo_huruf = [
    "00_a", "01_b", "02_c", "03_d", "04_e", "05_f", "06_g", "07_h",
    "08_i", "09_j", "10_k", "11_l", "12_m", "13_n", "14_o", "15_p",
    "16_q", "17_r", "18_s", "19_t", "20_u", "21_v", "22_w", "23_x",
    "24_y", "25_z"
]

bisindo_angka = [
    "00_0", "01_1", "02_2", "03_3", "04_4", "05_5",
    "06_6", "07_7", "08_8", "09_9", "10_10"
]

dataset_configs = {
    "kata": {
        "root_dir": "bisindo_dataset_words",
        "target_frames": 45,
        "classes": bisindo_kata
    },
    "huruf": {
        "root_dir": "bisindo_dataset_alphabet",
        "target_frames": 20,
        "classes": bisindo_huruf
    },
    "angka": {
        "root_dir": "bisindo_dataset_numbers",
        "target_frames": 20,
        "classes": bisindo_angka
    }
}

camera_width = 1920
camera_height = 1080
window_width = 3840
window_height = 2160