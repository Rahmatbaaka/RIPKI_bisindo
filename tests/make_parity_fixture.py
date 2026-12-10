"""Buat tests/parity_fixture.json untuk uji kesamaan fitur 252 antara Python dan JS."""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
from features import RAW_DIM, extract_252_features  # noqa: E402

rng = np.random.default_rng(7)


def make_case(steps: int, zero_right: bool = False, zero_frames: tuple[int, ...] = ()) -> dict:
    raw = rng.uniform(0.2, 0.8, size=(steps, RAW_DIM)).astype(np.float32)
    if zero_right:
        raw[:, 63:] = 0.0
    for idx in zero_frames:
        if 0 <= idx < steps:
            raw[idx, :] = 0.0
    raw = np.round(raw, 5).astype(np.float32)
    feats = extract_252_features(raw)
    return {"steps": steps, "raw": raw.tolist(), "features": feats.tolist()}


cases = [
    make_case(45),
    make_case(20),
    make_case(45, zero_right=True),
    make_case(20, zero_frames=(0, 3, 7, 19)),
]

out_path = Path(__file__).resolve().parent / "parity_fixture.json"
out_path.write_text(json.dumps(cases), encoding="utf-8")
print(f"Fixture ditulis: {out_path} ({len(cases)} kasus)")
