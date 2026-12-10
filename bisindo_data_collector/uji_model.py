import os
import cv2
import numpy as np
import tensorflow as tf
import config
from hand_extractor import HandKeypointExtractor  


class RealtimeSignLanguageDetector:
    def __init__(self, model_path, class_names, time_steps=45, num_features=126, confidence_threshold=0.70):
        self._model = tf.keras.models.load_model(model_path)
        self._class_names = class_names
        self._time_steps = time_steps
        self._num_features = num_features
        self._confidence_threshold = confidence_threshold
        self._sequence_buffer = []

    def run_webcam(self, extractor, camera_index=0):
        cap = cv2.VideoCapture(camera_index)
        current_prediction = "Menunggu Gerakan..."
        confidence_score = 0.0

        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break

            frame = cv2.flip(frame, 1)
            keypoints, results = extractor.process(frame)
            extractor.draw_landmarks(frame, results)

            self._sequence_buffer.append(keypoints)
            if len(self._sequence_buffer) > self._time_steps:
                self._sequence_buffer.pop(0)

            if len(self._sequence_buffer) == self._time_steps:
                input_tensor = np.expand_dims(self._sequence_buffer, axis=0)
                predictions = self._model.predict(input_tensor, verbose=0)[0]

                predicted_idx = int(np.argmax(predictions))
                confidence_score = float(predictions[predicted_idx])

                if confidence_score >= self._confidence_threshold:
                    current_prediction = self._class_names[predicted_idx]
                else:
                    current_prediction = "Uncertain"

            cv2.putText(
                frame,
                f"Isyarat: {current_prediction} ({confidence_score * 100:.1f}%)",
                (20, 50),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.9,
                (0, 255, 0),
                2
            )
            cv2.imshow("Real-Time BISINDO Sign Language Detection", frame)

            if cv2.waitKey(10) & 0xFF == ord("q"):
                break

        cap.release()
        extractor.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    base_dir = os.path.dirname(os.path.abspath(__file__))
    extractor = HandKeypointExtractor()
    detector = RealtimeSignLanguageDetector(
        model_path=os.path.join(base_dir, "..", "models_src", "legacy", "kata", "best_gru_baseline_128.keras"),
        class_names=config.bisindo_kata,
        time_steps=45,
        num_features=126,
    )
    detector.run_webcam(extractor=extractor, camera_index=1)