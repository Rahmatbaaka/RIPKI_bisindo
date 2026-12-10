"""Rujukan Python fitur 252, harus identik dengan web/js/core.js extract252Features."""
import numpy as np

RAW_DIM = 126
FEATURE_DIM = 252


def extract_252_features(seq_126: np.ndarray) -> np.ndarray:
    """
    Konversi sequence koordinat mentah MediaPipe (T, 126) -> (T, 252):
    1. Wrist-centered (relatif terhadap landmark 0 per tangan)
    2. Palm-scale normalized (dibagi jarak wrist [0] ke MCP jari tengah [9])
    3. Velocity features (selisih posisi antar-frame t - (t-1), frame 0 = 0)
    """
    T = seq_126.shape[0]
    hands = seq_126.reshape(T, 2, 21, 3).copy()

    for t in range(T):
        for h in range(2):
            hand = hands[t, h]
            if not np.any(hand != 0):
                continue
            wrist = hand[0].copy()
            centered = hand - wrist
            palm_scale = float(np.linalg.norm(centered[9]))
            if palm_scale > 1e-6:
                centered = centered / palm_scale
            hands[t, h] = centered

    pos_features = hands.reshape(T, RAW_DIM)
    vel_features = np.zeros_like(pos_features)
    if T > 1:
        vel_features[1:] = pos_features[1:] - pos_features[:-1]

    return np.concatenate([pos_features, vel_features], axis=-1).astype(np.float32)
