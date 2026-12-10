import os
import time
import cv2
import numpy as np
from base_processor import BaseProcessor


class SequenceRecorder(BaseProcessor):
    def __init__(self, keypoint_extractor, target_frames=45):
        self._extractor = keypoint_extractor
        self._target_frames = target_frames

    def process(self, data_input):
        video_capture = data_input
        sequence_buffer = []
        window_name = "BISINDO Data Collector"

        while len(sequence_buffer) < self._target_frames:
            success, frame = video_capture.read()
            if not success:
                continue

            frame = cv2.flip(frame, 1)
            frame_width = frame.shape[1]
            keypoints_vector, results = self._extractor.process(frame)
            sequence_buffer.append(keypoints_vector)

            self._extractor.draw_landmarks(frame, results)
            cv2.rectangle(frame, (0, 0), (frame_width, 45), (0, 0, 180), -1)
            cv2.putText(
                frame,
                f"MEREKAM: {len(sequence_buffer)}/{self._target_frames} frame",
                (15, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (255, 255, 255),
                2
            )
            cv2.imshow(window_name, frame)
            cv2.waitKey(1)

        return np.array(sequence_buffer, dtype=np.float32)


class DatasetManager:
    def __init__(self, root_dir, class_list, recorder, countdown_sec=3):
        self._root_dir = root_dir
        self._class_list = class_list
        self._recorder = recorder
        self._countdown_sec = countdown_sec
        self._last_saved_file = None
        self._setup_directories()

    def _setup_directories(self):
        os.makedirs(self._root_dir, exist_ok=True)
        for class_name in self._class_list:
            os.makedirs(os.path.join(self._root_dir, class_name), exist_ok=True)

    def _get_next_take_number(self, class_name, person_id):
        class_dir = os.path.join(self._root_dir, class_name)
        prefix = f"{class_name}_{person_id}_take_"
        existing_files = [
            f for f in os.listdir(class_dir)
            if f.startswith(prefix) and f.endswith(".npy")
        ]
        return len(existing_files) + 1

    def _run_countdown(self, video_capture, extractor, class_name, take_num):
        start_time = time.time()
        window_name = "BISINDO Data Collector"

        while True:
            elapsed = time.time() - start_time
            remaining = self._countdown_sec - int(elapsed)
            if remaining <= 0:
                break

            success, frame = video_capture.read()
            if not success:
                continue

            frame = cv2.flip(frame, 1)
            frame_width = frame.shape[1]
            _, results = extractor.process(frame)
            extractor.draw_landmarks(frame, results)

            cv2.rectangle(frame, (0, 0), (frame_width, 45), (0, 140, 255), -1)
            cv2.putText(
                frame,
                f"BERSIAP ({class_name} | Take {take_num}): {remaining}...",
                (15, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (255, 255, 255),
                2
            )
            cv2.imshow(window_name, frame)
            cv2.waitKey(1)

    def start_interactive_session(self, person_id, extractor, start_class_idx=0):
        window_name = "BISINDO Data Collector"
        cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(window_name, 1024, 768)

        video_capture = cv2.VideoCapture(1)
        current_idx = start_class_idx
        total_classes = len(self._class_list)

        while True:
            success, frame = video_capture.read()
            if not success:
                continue

            frame = cv2.flip(frame, 1)
            frame_width = frame.shape[1]
            _, results = extractor.process(frame)
            extractor.draw_landmarks(frame, results)

            class_name = self._class_list[current_idx]
            next_take = self._get_next_take_number(class_name, person_id)

            cv2.rectangle(frame, (0, 0), (frame_width, 75), (30, 30, 30), -1)
            cv2.putText(
                frame,
                f"Kelas [{current_idx + 1}/{total_classes}]: {class_name} | Take #{next_take}",
                (15, 28),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                (0, 255, 255),
                2
            )
            cv2.putText(
                frame,
                "[R] Rekam  [N] Next  [P] Prev  [Z] Hapus Terakhir  [Q] Keluar",
                (15, 58),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (220, 220, 220),
                1
            )
            cv2.imshow(window_name, frame)

            key = cv2.waitKey(1) & 0xFF
            if key == ord("r"):
                self._run_countdown(video_capture, extractor, class_name, next_take)
                sequence_matrix = self._recorder.process(video_capture)

                file_name = f"{class_name}_{person_id}_take_{next_take:02d}.npy"
                save_path = os.path.join(self._root_dir, class_name, file_name)
                np.save(save_path, sequence_matrix)
                self._last_saved_file = save_path
                print(f"[TERSIMPAN] {save_path} | Shape: {sequence_matrix.shape}")

            elif key == ord("n"):
                current_idx = (current_idx + 1) % total_classes

            elif key == ord("p"):
                current_idx = (current_idx - 1) % total_classes

            elif key == ord("z"):
                if self._last_saved_file and os.path.exists(self._last_saved_file):
                    os.remove(self._last_saved_file)
                    print(f"[DIHAPUS] {self._last_saved_file}")
                    self._last_saved_file = None

            elif key == ord("q"):
                break

        video_capture.release()
        extractor.release()
        cv2.destroyAllWindows()