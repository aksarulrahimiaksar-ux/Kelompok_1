import json
import os
from pathlib import Path
import urllib.request
import numpy as np
from PIL import Image
import tensorflow as tf

MODEL = Path("model_ikan.keras")
HASIL_PATH = Path("hasil.json")
DEFAULT_RELEASE_URL = ""  # isi URL releases/download/... jika tidak pakai Secrets


def _ambil_url_model() -> str:
    url = os.getenv("MODEL_IKAN_URL", "").strip()
    if url:
        return url
    try:
        import streamlit as st
        if "MODEL_IKAN_URL" in st.secrets:
            return str(st.secrets["MODEL_IKAN_URL"]).strip()
    except Exception:
        pass
    return DEFAULT_RELEASE_URL.strip()


def pastikan_model_ada(model_path=MODEL) -> Path:
    path = Path(model_path)
    if path.exists() and path.stat().st_size > 0:
        return path

    url = _ambil_url_model()
    if not url:
        raise FileNotFoundError(
            f"Model belum ada di {path} dan MODEL_IKAN_URL belum diatur."
        )

    tmp_path = Path(f"{path}.part")
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=180) as resp:
        status = getattr(resp, "status", 200)
        if status != 200:
            raise RuntimeError(f"Gagal mengunduh model (HTTP {status}).")
        data = resp.read()

    if not data:
        raise RuntimeError("File model yang diunduh kosong.")

    with open(tmp_path, "wb") as out:
        out.write(data)
    tmp_path.replace(path)
    return path


def muat_model(model_path=MODEL):
    path = pastikan_model_ada(model_path=model_path)
    return tf.keras.models.load_model(str(path), compile=False)


def muat_ringkasan_hasil(path=HASIL_PATH) -> dict:
    p = Path(path)
    if not p.exists():
        return {}
    with open(p, "r", encoding="utf-8") as f:
        return json.load(f)


def prediksi(model, img: Image.Image, target_size=(224, 224)):
    rgb = img.convert("RGB").resize(target_size)
    arr = np.asarray(rgb, dtype=np.float32) / 255.0
    arr = np.expand_dims(arr, axis=0)
    preds = model.predict(arr, verbose=0)
    return np.asarray(preds)[0]
