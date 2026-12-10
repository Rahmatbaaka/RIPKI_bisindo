"""Unduh model tangan MediaPipe (hand_landmarker.task) ke ripki_deploy/web/vendor/mediapipe/. Cukup sekali."""
import urllib.request
from pathlib import Path

URL = "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"
ROOT = Path(__file__).resolve().parent.parent
DEST = ROOT / "ripki_deploy" / "web" / "vendor" / "mediapipe" / "hand_landmarker.task"

if DEST.exists():
    print("Sudah ada:", DEST)
else:
    print("Mengunduh", URL)
    urllib.request.urlretrieve(URL, DEST)
    print("Selesai:", DEST, DEST.stat().st_size // 1024, "KB")
