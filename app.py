"""Antarmuka Streamlit untuk verifikasi paket. Jalankan: streamlit run app.py"""
import csv, io, tempfile, threading
from html import escape
from pathlib import Path
import cv2
import numpy as np
import streamlit as st
from ocr_validator import OCR, Validator, preprocess, write_csv

DB = Path(__file__).with_name("wilayah_indonesia.db")
# Urutan = urutan tampil. Tiap status punya kata, ikon, dan warna; kontras teks >= 4,5:1
STATUS = {  # status: (perintah, ikon, latar, teks)
    "MISSORT": ("Pisahkan", "✕", "#b3261e", "#ffffff"),
    "PERLU_CEK_MANUAL": ("Cek manual", "!", "#ffd60a", "#000000"),
    "VALID": ("Lanjutkan", "✓", "#176b32", "#ffffff"),
}
ORDER = list(STATUS)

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
                "raw_ocr_text": "", "alasan": f"Foto tidak bisa diproses. Ambil ulang dengan seluruh label terlihat dan cukup terang. ({e})"}


def show(r):
    word, icon, bg, fg = STATUS[r["status"]]
    place = r["wilayah_ditemukan"] or {}
    text = lambda v: ", ".join(v) if isinstance(v, list) else (v or "")
    province = text(place.get("provinsi")) or "Tujuan belum diketahui"
    detail = [text(place.get("kabupaten_kota")),
              "Kode pos " + (", ".join(r["kode_pos_terbaca"]) or "tidak terbaca")]
    with st.container(border=True):
        # Satu blok besar: perintah dan tujuan terbaca sekilas dari jarak kerja
        st.html(
            f'<div style="background:{bg};color:{fg};border-radius:12px;padding:1rem 1.25rem;'
            f'overflow-wrap:anywhere"><div style="font-size:2rem;font-weight:700;line-height:1.2">'
            f'<span aria-hidden="true">{icon}</span> {word}</div>'
            f'<div style="font-size:1.375rem;font-weight:600">{escape(province)}</div></div>')
        st.markdown("**" + " · ".join(d for d in detail if d) + "**")
        st.write(r["alasan"])
        if r.get("tanda"):
            st.write(f":material/flag: Tandai: **{r['tanda'].lower()}**")
        st.caption(r["file"])
        with st.expander("Lihat teks terbaca"):
            st.text(r["raw_ocr_text"] or "(kosong)")


def to_csv(results):
    with tempfile.TemporaryDirectory() as d:
        path = Path(d) / "laporan.csv"
        write_csv(results, path)
        return path.read_bytes()


def reset():
    st.session_state.batch = st.session_state.get("batch", 0) + 1


st.html('<style>[data-testid^="stBaseButton"]{min-height:44px}</style>')
st.title("Verifikasi paket", anchor=False)
batch = st.session_state.get("batch", 0)
source = st.segmented_control("Sumber foto", ["Unggah", "Kamera"], default="Unggah")

inputs = []
if source == "Kamera":  # kamera hanya aktif saat dipilih
    shot = st.camera_input("Foto label penerima", key=f"cam{batch}")
    if shot:
        inputs.append(("kamera.jpg", shot.getvalue()))
else:
    files = st.file_uploader("Foto resi", type=["jpg", "jpeg", "png", "webp", "bmp"],
                             accept_multiple_files=True, key=f"file{batch}")
    inputs = [(f.name, f.getvalue()) for f in files or []]

if not inputs:
    st.caption("Ambil atau unggah foto resi. Pastikan alamat penerima terlihat penuh.")
    st.stop()

results, bar = [], st.progress(0.0, "Membaca resi...")
for i, (name, data) in enumerate(inputs, 1):
    results.append({**check(data), "file": name})
    bar.progress(i / len(inputs), f"{i} dari {len(inputs)} resi dibaca")
bar.empty()

if len(results) > 1:  # ringkasan hanya berguna untuk banyak resi
    st.subheader(" · ".join(
        f"{sum(r['status'] == s for r in results)} {STATUS[s][0].lower()}" for s in ORDER), anchor=False)
for r in sorted(results, key=lambda r: ORDER.index(r["status"])):
    show(r)

st.button("Periksa resi berikutnya", type="primary", on_click=reset, use_container_width=True)
st.download_button("Unduh laporan CSV", to_csv(results), "laporan.csv", "text/csv",
                   use_container_width=True)
