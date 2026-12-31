"""Aplikasi web: streamlit run app.py"""
from __future__ import annotations

import streamlit as st
from PIL import Image

from model_util import MODEL, muat_model, muat_ringkasan_hasil, prediksi

st.set_page_config(page_title="Kesegaran Ikan", page_icon="🐟")
st.title("Klasifikasi Kesegaran Ikan")
st.write(
    "Unggah foto close-up **mata** atau **insang** ikan. Model MobileNetV2 "
    "akan menebak apakah ikan segar atau tidak segar."
)

if not MODEL.exists():
    st.error(
        f"Model belum ada di `{MODEL.name}`. Jalankan `python train.py`, "
        "atau salin berkas `model_ikan.keras` ke folder proyek ini."
    )
    st.stop()


@st.cache_resource
def _ambil_model():
    return muat_model()


try:
    model = _ambil_model()
except Exception as exc:
    st.error(f"Gagal memuat model: {exc}")
    st.stop()

with st.sidebar:
    st.header("Performa model")
    h = muat_ringkasan_hasil()
    if isinstance(h, dict):
        akurasi = h.get("akurasi")
        if isinstance(akurasi, dict) and "uji" in akurasi:
            try:
                st.metric("Akurasi data uji", f"{float(akurasi['uji']):.2%}")
            except (TypeError, ValueError):
                pass
        elif isinstance(akurasi, (int, float)):
            st.metric("Akurasi data uji", f"{float(akurasi):.2%}")

        per_kelas = h.get("akurasi_per_kelas")
        if isinstance(per_kelas, dict):
            for k, v in per_kelas.items():
                try:
                    st.metric(f"Kelas {k}", f"{float(v):.2%}")
                except (TypeError, ValueError):
                    continue
    st.caption(
        "Model dilatih pada foto ikan nila (tilapia). "
        "Hasil untuk jenis ikan lain belum teruji."
    )

cara = st.radio("Sumber foto", ["Unggah file", "Kamera"], horizontal=True)
if cara == "Kamera":
    f = st.camera_input("Ambil foto")
    foto = [f] if f else []
else:
    foto = st.file_uploader(
        "Pilih foto",
        ["jpg", "jpeg", "png"],
        accept_multiple_files=True,
    )

for f in foto:
    try:
        gambar = Image.open(f)
        label, yakin, peluang = prediksi(model, gambar)
    except Exception as exc:
        st.error(f"Gagal memproses `{getattr(f, 'name', 'foto')}`: {exc}")
        continue

    kiri, kanan = st.columns(2)
    kiri.image(gambar, caption=getattr(f, "name", "Foto"))
    with kanan:
        yakin_aman = float(max(0.0, min(1.0, yakin)))
        if yakin_aman < 0.70:
            st.warning(
                f"Kurang yakin, cenderung **{label}** ({yakin_aman:.1%}). "
                "Coba foto lebih dekat dan terang."
            )
        elif label.lower() == "segar":
            st.success(f"**Segar** ({yakin_aman:.1%})")
        else:
            st.error(f"**Tidak Segar** ({yakin_aman:.1%})")

        for k, v in peluang.items():
            nilai = float(max(0.0, min(1.0, v)))
            st.progress(nilai, text=f"{k}: {nilai:.1%}")

st.caption(
    "Hanya alat bantu. Tetap periksa bau, tekstur, dan lendir sebelum ikan dikonsumsi."
)