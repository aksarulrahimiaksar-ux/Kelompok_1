import os
import urllib.request
import tensorflow as tf

MODEL_PATH = "model_ikan.keras"
MODEL_URL = os.getenv("MODEL_IKAN_URL", "")


def _ambil_url_model() -> str:
    if MODEL_URL.strip():
        return MODEL_URL.strip()
    try:
        import streamlit as st
        if "MODEL_IKAN_URL" in st.secrets:
            return str(st.secrets["MODEL_IKAN_URL"]).strip()
    except Exception:
        pass
    return ""


def pastikan_model_ada(model_path: str = MODEL_PATH) -> str:
    if os.path.exists(model_path) and os.path.getsize(model_path) > 0:
        return model_path

    url = _ambil_url_model()
    if not url:
        raise FileNotFoundError(
            "Model belum ada di model_ikan.keras dan MODEL_IKAN_URL belum diatur."
        )

    tmp_path = f"{model_path}.part"
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=180) as resp, open(tmp_path, "wb") as out:
        out.write(resp.read())
    os.replace(tmp_path, model_path)
    return model_path


def muat_model(model_path: str = MODEL_PATH):
    path = pastikan_model_ada(model_path=model_path)
    return tf.keras.models.load_model(path, compile=False)
