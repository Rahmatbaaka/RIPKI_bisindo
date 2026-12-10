import os
import time
import urllib.request
import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
from base_processor import BaseProcessor


class HandKeypointExtractor(BaseProcessor):
    _MODEL_URL = (
        "https://storage.googleapis.com/mediapipe-models/"
        "hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"
    )
    _HAND_CONNECTIONS = (
        (0, 1), (1, 2), (2, 3), (3, 4),
        (0, 5), (5, 6), (6, 7), (7, 8),
        (5, 9), (9, 10), (10, 11), (11, 12),
        (9, 13), (13, 14), (14, 15), (15, 16),
        (13, 17), (0, 17), (17, 18), (18, 19), (19, 20)
    )

    def __init__(
        self,
        detection_confidence=0.7,
        tracking_confidence=0.7,
        model_path="hand_landmarker.task"
    ):
        self._model_path = model_path
        self._last_timestamp_ms = 0
        self._ensure_model_exists()

        base_options = python.BaseOptions(model_asset_path=self._model_path)
        options = vision.HandLandmarkerOptions(
            base_options=base_options,
            running_mode=vision.RunningMode.VIDEO,
            num_hands=2,
            min_hand_detection_confidence=detection_confidence,
            min_hand_presence_confidence=detection_confidence,
            min_tracking_confidence=tracking_confidence
        )
        self._landmarker = vision.HandLandmarker.create_from_options(options)

    def _ensure_model_exists(self):
        if not os.path.exists(self._model_path):
            print(f"[INFO] Mengunduh model '{self._model_path}'...")
            urllib.request.urlretrieve(self._MODEL_URL, self._model_path)
            print("[INFO] Model berhasil diunduh.")

    def _extract_hand_coordinates(self, results):
        left_hand = np.zeros(21 * 3, dtype=np.float32)
        right_hand = np.zeros(21 * 3, dtype=np.float32)

        if results.hand_landmarks and results.handedness:
            for hand_landmarks, handedness in zip(
                results.hand_landmarks, results.handedness
            ):
                hand_label = handedness[0].category_name
                coords = np.array(
                    [[lm.x, lm.y, lm.z] for lm in hand_landmarks],
                    dtype=np.float32
                ).flatten()

                if hand_label == "Left":
                    left_hand = coords
                elif hand_label == "Right":
                    right_hand = coords

        return np.concatenate([left_hand, right_hand])

    def process(self, data_input):
        frame_rgb = cv2.cvtColor(data_input, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame_rgb)

        current_ms = int(time.time() * 1000)
        if current_ms <= self._last_timestamp_ms:
            current_ms = self._last_timestamp_ms + 1
        self._last_timestamp_ms = current_ms

        results = self._landmarker.detect_for_video(mp_image, current_ms)
        keypoints_vector = self._extract_hand_coordinates(results)
        return keypoints_vector, results

    def draw_landmarks(self, frame, results):
        if not results.hand_landmarks:
            return

        height, width, _ = frame.shape
        for hand_landmarks in results.hand_landmarks:
            pixel_points = [
                (int(lm.x * width), int(lm.y * height))
                for lm in hand_landmarks
            ]

            for start_idx, end_idx in self._HAND_CONNECTIONS:
                cv2.line(
                    frame,
                    pixel_points[start_idx],
                    pixel_points[end_idx],
                    (255, 255, 255),
                    2
                )

            for point in pixel_points:
                cv2.circle(frame, point, 4, (0, 200, 0), -1)

    def release(self):
        self._landmarker.close()