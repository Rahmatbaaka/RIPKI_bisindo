import os
import numpy as np
import config
from base_processor import BaseProcessor

class DatasetValidator(BaseProcessor):
    def __init__(self, expected_shape=(45, 126), zero_threshold=0.8):
        self._expected_shape = expected_shape
        self._zero_threshold = zero_threshold

    def process(self, data_input):
        try:
            matrix = np.load(data_input)
        except Exception as error:
            return False, f"File gagal dibaca ({error})"

        if matrix.shape != self._expected_shape:
            return False, f"Dimensi salah: {matrix.shape}, seharusnya {self._expected_shape}"

        if np.isnan(matrix).any() or np.isinf(matrix).any():
            return False, "Mengandung nilai NaN atau Infinity"

        zero_frames = np.all(matrix == 0, axis=1)
        zero_ratio = np.mean(zero_frames)

        if zero_ratio >= self._zero_threshold:
            return False, f"Tangan tidak terdeteksi pada {zero_ratio * 100:.1f}% frame"

        return True, "VALID"

    def validate_directory(self, mode_name, root_dir, class_list, target_frames, expected_files_per_class=16):
        self._expected_shape = (target_frames, 126)
        print(f"\n=== VALIDASI MODE: {mode_name.upper()} | Folder: {root_dir} {self._expected_shape} ===")

        if not os.path.exists(root_dir):
            print(f"[DILEWATI] Folder '{root_dir}' belum dibuat.")
            return 0, []

        total_files = 0
        invalid_files = []

        for class_name in class_list:
            class_path = os.path.join(root_dir, class_name)
            if not os.path.exists(class_path):
                print(f"[PERINGATAN] Sub-folder tidak ditemukan: {class_name}")
                continue

            npy_files = [f for f in os.listdir(class_path) if f.endswith(".npy")]
            total_files += len(npy_files)

            if len(npy_files) != expected_files_per_class:
                print(
                    f"[JUMLAH TIDAK SESUAI] {class_name}: "
                    f"ditemukan {len(npy_files)} file (target: {expected_files_per_class})"
                )

            for file_name in npy_files:
                file_path = os.path.join(class_path, file_name)
                is_valid, message = self.process(file_path)
                if not is_valid:
                    invalid_files.append((file_path, message))

        print(f"Ringkasan {mode_name.upper()} -> Diperiksa: {total_files} file | Bermasalah: {len(invalid_files)} file")
        return total_files, invalid_files

    def validate_all_modes(self, dataset_configs, expected_files_per_class=16):
        grand_total_files = 0
        all_invalid_files = []

        for mode_name, cfg in dataset_configs.items():
            total, invalids = self.validate_directory(
                mode_name=mode_name,
                root_dir=cfg["root_dir"],
                class_list=cfg["classes"],
                target_frames=cfg["target_frames"],
                expected_files_per_class=expected_files_per_class
            )
            grand_total_files += total
            all_invalid_files.extend(invalids)

        print("\n==================================================")
        print("RINGKASAN TOTAL SELURUH DATASET")
        print("==================================================")
        print(f"Total seluruh file diperiksa : {grand_total_files}")
        print(f"Total seluruh file bermasalah: {len(all_invalid_files)}")

        if all_invalid_files:
            print("\nDaftar file yang perlu direkam ulang:")
            for path, reason in all_invalid_files:
                print(f" - {path} -> {reason}")
        elif grand_total_files > 0:
            print("Seluruh file matriks valid dan siap diunggah ke Google Drive!")


if __name__ == "__main__":
    validator = DatasetValidator(zero_threshold=0.8)
    # Gunakan 16 untuk mengecek hasil rekaman 1 orang, atau 64 setelah digabung 4 orang
    validator.validate_all_modes(
        dataset_configs=config.dataset_configs,
        expected_files_per_class=16
    )