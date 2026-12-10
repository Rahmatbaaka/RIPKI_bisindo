import os
os.environ["GLOG_minloglevel"] = "2"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

import config
from hand_extractor import HandKeypointExtractor
from dataset_recorder import SequenceRecorder, DatasetManager


def select_dataset_mode():
    print("\n=== PILIH MODE PEREKAMAN DATASET BISINDO ===")
    print("1. kata  -> 30 Kata Dasar (45 frame / 1.5 detik)")
    print("2. huruf -> 26 Abjad A-Z  (20 frame / 0.65 detik)")
    print("3. angka -> 11 Angka 0-10 (20 frame / 0.65 detik)")

    choice = input("Masukkan pilihan (1/2/3): ").strip()
    mode_map = {"1": "kata", "2": "huruf", "3": "angka"}
    return mode_map.get(choice, "kata")


def main():
    person_id = "p1"
    start_class_index = 0

    mode = select_dataset_mode()
    selected_cfg = config.dataset_configs[mode]

    print(
        f"\n[AKTIF] Mode: {mode.upper()} | Folder: {selected_cfg['root_dir']} | "
        f"Target Frame: {selected_cfg['target_frames']} | Total Kelas: {len(selected_cfg['classes'])}"
    )

    extractor = HandKeypointExtractor(
        detection_confidence=config.min_detection_confidence,
        tracking_confidence=config.min_tracking_confidence
    )
    recorder = SequenceRecorder(
        keypoint_extractor=extractor,
        target_frames=selected_cfg["target_frames"]
    )
    manager = DatasetManager(
        root_dir=selected_cfg["root_dir"],
        class_list=selected_cfg["classes"],
        recorder=recorder,
        countdown_sec=config.countdown_seconds
    )

    manager.start_interactive_session(
        person_id=person_id,
        extractor=extractor,
        start_class_idx=start_class_index
    )


if __name__ == "__main__":
    main()