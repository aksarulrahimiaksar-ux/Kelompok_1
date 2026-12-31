from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image
import tensorflow as tf

BASE_DIR = Path(__file__).resolve().parent
MODEL = BASE_DIR / "model_ikan.keras"
HASIL_JSON = BASE_DIR / "hasil.json"

DEFAULT_CLASSES = ["Segar", "Tidak Segar"]


def _baca_kelas() -> list[str]:
    if HASIL_JSON.exists():
        try:
            data = json.loads(HASIL_JSON.read_text(encoding="utf-8"))
            kelas = data.get("kelas")
            if isinstance(kelas, list) and len(kelas) >= 2:
                return [str(k) for k in kelas]
            per_kelas = data.get("akurasi_per_kelas")
            if isinstance(per_kelas, dict) and len(per_kelas) >= 2:
                return [str(k) for k in per_kelas.keys()]
        except Exception:
            pass
    return DEFAULT_CLASSES


def muat_model() -> tf.keras.Model:
    if not MODEL.exists():
        raise FileNotFoundError(f"File model tidak ditemukan: {MODEL}")
    return tf.keras.models.load_model(MODEL, compile=False)


def _ukuran_input_model(model: tf.keras.Model) -> tuple[int, int]:
    shape = getattr(model, "input_shape", None)
    if isinstance(shape, list) and shape:
        shape = shape[0]
    if isinstance(shape, (tuple, list)) and len(shape) >= 4:
        h = int(shape[1] or 224)
        w = int(shape[2] or 224)
        return (w, h)
    return (224, 224)


def prediksi(model: tf.keras.Model, gambar: Image.Image) -> tuple[str, float, dict[str, float]]:
    kelas = _baca_kelas()
    ukuran = _ukuran_input_model(model)

    img = gambar.convert("RGB").resize(ukuran)
    arr = np.asarray(img, dtype=np.float32)
    arr = tf.keras.applications.mobilenet_v2.preprocess_input(arr)
    batch = np.expand_dims(arr, axis=0)

    raw_pred = model.predict(batch, verbose=0)
    probs_arr = np.asarray(raw_pred, dtype=np.float64).reshape(-1)

    # Jika output binary (1 logit / 1 probabilitas)
    if probs_arr.size == 1:
        p_pos = float(probs_arr[0])
        if p_pos < 0.0 or p_pos > 1.0:
            p_pos = float(1.0 / (1.0 + np.exp(-p_pos)))
        probs = np.array([1.0 - p_pos, p_pos], dtype=np.float64)
    else:
        probs = probs_arr
        s = float(np.sum(probs))
        if s <= 0.0 or abs(s - 1.0) > 1e-2:
            exp_p = np.exp(probs - np.max(probs))
            probs = exp_p / float(np.sum(exp_p))

    if len(kelas) != probs.size:
        kelas = [f"Kelas {i}" for i in range(probs.size)]

    # Normalisasi ketat ke rentang [0.0, 1.0] agar aman untuk st.progress
    probs = np.clip(probs, 0.0, 1.0)
    total = float(np.sum(probs))
    if total > 0.0:
        probs = probs / total

    peluang: dict[str, float] = {
        label: float(probs[i]) for i, label in enumerate(kelas)
    }

    idx_terbaik = int(np.argmax(probs))
    label_terbaik = kelas[idx_terbaik]
    yakin = float(probs[idx_terbaik])
    return label_terbaik, yakin, peluang


def muat_ringkasan_hasil() -> dict[str, Any] | None:
    if not HASIL_JSON.exists():
        return None
    try:
        return json.loads(HASIL_JSON.read_text(encoding="utf-8"))
    except Exception:
        return None