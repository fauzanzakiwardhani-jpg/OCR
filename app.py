"""Antarmuka Streamlit untuk verifikasi paket. Jalankan: streamlit run app.py"""
import csv, io, tempfile, threading
from pathlib import Path
import cv2
import numpy as np
import streamlit as st
from ocr_validator import LABELS, OCR, Validator, preprocess, write_csv

DB = Path(__file__).with_name("wilayah_indonesia.db")
ORDER = list(LABELS)  # salah rute tampil paling atas
BOX = {"MISSORT": st.error, "PERLU_CEK_MANUAL": st.warning, "VALID": st.success}

st.set_page_config(page_title="Verifikasi paket", page_icon="📦")


@st.cache_resource(show_spinner="Menyiapkan pembaca teks...")
def engines():
    if not DB.is_file():
        st.error("wilayah_indonesia.db tidak ditemukan. Jalankan build_db.py, lalu unggah hasilnya.")
        st.stop()
    return Validator(DB), OCR(), threading.Lock()


@st.cache_data(show_spinner=False, max_entries=100)
def check(data: bytes):
    validator, ocr, lock = engines()
    try:
        img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            raise ValueError("file bukan gambar yang bisa dibaca")
        images = preprocess(img)
        with lock:
            text = ocr.read(*images)
            return validator.validate(text)
    except Exception as e:
        return {"status": "PERLU_CEK_MANUAL", "kode_pos_terbaca": [], "wilayah_ditemukan": None,
                "raw_ocr_text": "", "alasan": f"Gagal diproses: {e}. Coba foto ulang."}


def show(r):
    symbol, label = LABELS[r["status"]]
    place = r["wilayah_ditemukan"] or {}
    parts = []
    for key in ("kecamatan", "kabupaten_kota", "provinsi"):
        v = place.get(key)
        if v:
            parts.append(", ".join(v) if isinstance(v, list) else v)
    with st.container(border=True):
        BOX[r["status"]](f"**{symbol}  {label}**")
        st.subheader(" / ".join(parts) or "Wilayah belum diketahui", anchor=False)
        st.write(f"Kode pos: {', '.join(r['kode_pos_terbaca']) or 'tidak terbaca'}")
        st.write(r["alasan"])
        st.caption(r["file"])
        with st.expander("Lihat teks terbaca"):
            st.text(r["raw_ocr_text"] or "(kosong)")


def to_csv(results):
    with tempfile.TemporaryDirectory() as d:
        path = Path(d) / "laporan.csv"
        write_csv(results, path)
        return path.read_bytes()


st.title("Verifikasi paket", anchor=False)
upload, camera = st.tabs(["Unggah foto", "Kamera"])
with upload:
    files = st.file_uploader("Foto resi", type=["jpg", "jpeg", "png", "webp", "bmp"],
                             accept_multiple_files=True)
with camera:
    # kamera baru diaktifkan bila diminta
    shot = st.camera_input("Foto label penerima") if st.toggle("Nyalakan kamera") else None

inputs = [(f.name, f.getvalue()) for f in files or []]
if shot:
    inputs.append(("kamera.jpg", shot.getvalue()))

if not inputs:
    st.info("Unggah foto resi atau ambil foto untuk mulai memeriksa.")
    st.stop()

results, bar = [], st.progress(0.0, "Membaca resi...")
for i, (name, data) in enumerate(inputs, 1):
    results.append({**check(data), "file": name})
    bar.progress(i / len(inputs), f"{i} dari {len(inputs)} resi dibaca")
bar.empty()

for col, status in zip(st.columns(3), ORDER):
    col.metric(LABELS[status][1], sum(r["status"] == status for r in results))
st.download_button("Unduh laporan CSV", to_csv(results), "laporan.csv", "text/csv")
for r in sorted(results, key=lambda r: ORDER.index(r["status"])):
    show(r)
