"""Konversi model BISINDO (.keras) ke format TensorFlow.js statis di ripki_deploy/web/models/."""
import argparse
import copy
import importlib.abc
import importlib.machinery
import json
import shutil
import sys
import tempfile
import types
from pathlib import Path

_STUB_ROOTS = (
    "tensorflow_decision_forests",
    "tensorflow_hub",
    "jax",
    "flax",
    "PyInquirer",
)


class _StubModule(types.ModuleType):
    def __getattr__(self, name: str):
        if name.startswith("__") and name.endswith("__"):
            raise AttributeError(name)
        sub = _StubModule(f"{self.__name__}.{name}")
        setattr(self, name, sub)
        return sub

    def __call__(self, *args, **kwargs):
        return None


class _OptionalPkgLoader(importlib.abc.Loader):
    def create_module(self, spec):
        mod = _StubModule(spec.name)
        mod.__path__ = []
        return mod

    def exec_module(self, module):
        pass


class _OptionalPkgFinder(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path, target=None):
        root = fullname.split(".", 1)[0]
        if root in _STUB_ROOTS:
            return importlib.machinery.ModuleSpec(
                fullname, _OptionalPkgLoader(), is_package=True
            )
        return None


sys.meta_path.append(_OptionalPkgFinder())

import numpy as np
import tensorflow as tf
from tensorflowjs.converters import convert_tf_saved_model

ROOT = Path(__file__).resolve().parent.parent
SRC_MODELS = ROOT / "models_src"
DST_MODELS = ROOT / "ripki_deploy" / "web" / "models"

MODES = ("kata", "huruf", "angka")


def _enable_unroll(obj) -> None:
    if isinstance(obj, dict):
        if "unroll" in obj:
            obj["unroll"] = True
        for v in obj.values():
            _enable_unroll(v)
    elif isinstance(obj, list):
        for item in obj:
            _enable_unroll(item)


def _to_static_unrolled_model(model: tf.keras.Model, seq_len: int, feat_dim: int) -> tf.keras.Model:
    cfg = copy.deepcopy(model.get_config())
    _enable_unroll(cfg)
    unrolled = model.__class__.from_config(cfg)
    dummy = np.zeros((1, seq_len, feat_dim), dtype=np.float32)
    unrolled(dummy, training=False)
    unrolled.set_weights(model.get_weights())

    rng = np.random.default_rng(42)
    sample = rng.standard_normal((1, seq_len, feat_dim)).astype(np.float32)
    p_orig = model(sample, training=False).numpy()
    p_unroll = unrolled(sample, training=False).numpy()
    max_diff = float(np.max(np.abs(p_orig - p_unroll)))
    if max_diff > 1e-4:
        raise RuntimeError(f"Selisih output terlalu besar setelah unroll: {max_diff}")
    return unrolled


def convert_all(src: Path = SRC_MODELS, dst: Path = DST_MODELS, modes: tuple[str, ...] = MODES) -> None:
    dst.mkdir(parents=True, exist_ok=True)

    for mode in modes:
        keras_path = src / f"bisindo_{mode}_best.keras"
        meta_path = src / f"deployment_metadata_{mode}.json"
        out_dir = dst / mode

        if not keras_path.exists():
            raise FileNotFoundError(f"Model tidak ditemukan: {keras_path}")
        if not meta_path.exists():
            raise FileNotFoundError(f"Metadata tidak ditemukan: {meta_path}")

        print(f"\n=== Mengonversi model [{mode}] ===")
        orig_model = tf.keras.models.load_model(keras_path)
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        seq_len, feat_dim = meta["input_shape"]

        static_model = _to_static_unrolled_model(orig_model, seq_len, feat_dim)

        if out_dir.exists():
            shutil.rmtree(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)

        @tf.function(
            input_signature=[
                tf.TensorSpec(shape=[1, seq_len, feat_dim], dtype=tf.float32, name="x")
            ]
        )
        def serve(x):
            return {"probs": static_model(x, training=False)}

        with tempfile.TemporaryDirectory() as tmp_dir:
            saved_model_dir = Path(tmp_dir) / "saved_model"
            tf.saved_model.save(
                static_model,
                str(saved_model_dir),
                signatures={"serving_default": serve},
            )
            convert_tf_saved_model(
                saved_model_dir=str(saved_model_dir),
                output_dir=str(out_dir),
            )

        model_json_text = (out_dir / "model.json").read_text(encoding="utf-8")
        if '"While"' in model_json_text or '"Exit"' in model_json_text:
            raise RuntimeError(f"Model [{mode}] masih mengandung dynamic op While/Exit!")

        shutil.copy2(meta_path, out_dir / "metadata.json")
        print(
            f"Selesai -> {out_dir} | Kelas: {len(meta['class_names'])} "
            f"| Shape: {meta['input_shape']} | Static Graph: OK"
        )

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Konversi model BISINDO (.keras) ke TF.js statis.")
    parser.add_argument("--src", type=Path, default=SRC_MODELS, help="Folder sumber .keras dan metadata JSON.")
    parser.add_argument("--out", type=Path, default=DST_MODELS, help="Folder output model TF.js.")
    parser.add_argument("--modes", nargs="+", default=list(MODES), help="Daftar mode yang dikonversi.")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    convert_all(src=args.src, dst=args.out, modes=tuple(args.modes))
    print(f"\nSemua model statis berhasil dikonversi ke {args.out}!")