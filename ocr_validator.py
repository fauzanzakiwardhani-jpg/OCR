#!/usr/bin/env python3
"""Verifikasi label paket dan deteksi missort, 100% offline.

    python ocr_validator.py --image resi.jpg
    python ocr_validator.py --folder foto/ --report laporan.csv --html laporan.html
    python ocr_validator.py --camera 0
"""
import argparse, csv, difflib, html, json, os, re, shutil, sqlite3, sys
from datetime import datetime
from pathlib import Path
import cv2
import numpy as np

try:
    from rapidfuzz import fuzz, process
except ImportError:
    process = None

WHITELIST_PROV = {"32"}  # Jawa Barat
EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
ALIASES = {"jabar": "32", "jateng": "33", "jatim": "35", "dki jakarta": "31", "diy": "34"}


# ---------- Preprocessing ----------
def rotate(img, angle):
    h, w = img.shape[:2]
    m = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1)
    return cv2.warpAffine(img, m, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def skew_angle(gray):
    """Sudut (-15..15) yang membuat baris teks paling tegas (profil proyeksi)."""
    s = min(1.0, 800 / max(gray.shape))
    small = cv2.resize(gray, None, fx=s, fy=s)
    ink = cv2.adaptiveThreshold(small, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 31, 15)
    score = lambda a: float(np.var(rotate(ink, a).sum(axis=1, dtype=np.float64)))
    best = max(np.arange(-15, 15.1, 0.5), key=score)
    return float(best) if score(best) > score(0) * 1.05 else 0.0


def preprocess(img):
    scale = 1800 / max(img.shape[:2])
    img = cv2.resize(img, None, fx=scale, fy=scale,
                     interpolation=cv2.INTER_CUBIC if scale > 1 else cv2.INTER_AREA)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    gray = cv2.fastNlMeansDenoising(gray, None, 7, 7, 21)
    gray = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(gray)
    gray = rotate(gray, skew_angle(gray))
    binary = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 35, 15)
    return gray, binary


# ---------- OCR ----------
class OCR:
    def __init__(self):
        self.paddle = self.v3 = None
        os.environ.setdefault("PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK", "True")
        try:
            import paddleocr
            self.v3 = int(paddleocr.__version__.split(".")[0]) >= 3
            opts = (dict(use_doc_orientation_classify=False, use_doc_unwarping=False,
                         use_textline_orientation=True) if self.v3
                    else dict(use_angle_cls=True, show_log=False))
            self.paddle = paddleocr.PaddleOCR(lang="en", **opts)
        except Exception as e:  # tidak terpasang, atau model lokal belum ada
            print(f"PaddleOCR tidak tersedia ({type(e).__name__}); memakai Tesseract.", file=sys.stderr)
            import pytesseract

            # Deteksi otomatis path binary tesseract (Linux/Streamlit Cloud & Windows)
            tesseract_bin = shutil.which("tesseract")
            if not tesseract_bin:
                # Cek lokasi umum di Linux & Windows
                for candidate in (
                    "/usr/bin/tesseract",
                    "/usr/local/bin/tesseract",
                    r"C:\Program Files\Tesseract-OCR\tesseract.exe",
                    r"C:\Program Files (x86)\Tesseract-OCR\tesseract.exe",
                ):
                    if Path(candidate).is_file():
                        tesseract_bin = candidate
                        break

            if not tesseract_bin:
                raise RuntimeError(
                    "Binary tesseract-ocr tidak ditemukan di sistem. "
                    "Pastikan file packages.txt ada di root repo (berisi 'tesseract-ocr') "
                    "lalu lakukan Reboot app di Streamlit Cloud."
                )

            pytesseract.pytesseract.tesseract_cmd = tesseract_bin
            self.tess = pytesseract
            langs = pytesseract.get_languages(config="")
            self.lang = "+".join(x for x in ("ind", "eng") if x in langs) or "eng"

    def read(self, gray, binary):
        if self.paddle:
            bgr = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
            if self.v3:
                lines = [t for r in self.paddle.predict(bgr) for t in r["rec_texts"]]
            else:
                lines = [x[1][0] for page in self.paddle.ocr(bgr, cls=True) if page for x in page]
            return normalize("\n".join(lines))
        run = lambda im: normalize(self.tess.image_to_string(im, lang=self.lang, config="--psm 6"))
        text = run(binary)
        # Threshold kadang merusak huruf tipis: coba grayscale bila kode pos tak terbaca
        return text if zip_candidates(text) else run(gray)


def normalize(text):
    lines = (re.sub(r"[^\w\s.,:/()+-]", " ", ln) for ln in text.splitlines())
    return "\n".join(" ".join(ln.split()) for ln in lines if ln.strip())


# ---------- Ekstraksi ----------
def recipient_block(text):
    """Ambil bagian penerima agar alamat pengirim tidak ikut dinilai."""
    start = re.search(r"(?i)\b(penerima|kepada|tujuan|consignee)\b", text)
    if start:
        part = text[start.end():]
        return re.split(r"(?i)\b(?:pengirim|shipper|dari)\b", part)[0], True
    return text, not re.search(r"(?i)\b(pengirim|shipper)\b", text)


def zip_candidates(text):
    t = re.sub(r"(?:\+?62|\b0)\s?8[\d .-]{7,}\d", " ", text)            # telepon
    t = re.sub(r"(?i)\brp\.?\s*[\d.,]+", " ", t)                         # nominal
    t = re.sub(r"(?i)\b(?:resi|awb|connote|order)\b\W*(?:no\b\W*)?\w+", " ", t)
    t = re.sub(r"\b\d{6,}\b|\b\d+(?:-\d+){2,}\b", " ", t)
    return list(dict.fromkeys(re.findall(r"\b\d{5}\b", t)))


def clean_name(nm):
    return " ".join(re.sub(r"\(.*?\)|[^a-z ]", " ", nm.lower()).split())


def best_match(query, choices, cutoff):
    if query in choices:
        return query
    if len(query) < 6:
        return None
    if process:
        hit = process.extractOne(query, choices.keys(), scorer=fuzz.ratio, score_cutoff=cutoff * 100)
        return hit[0] if hit else None
    hit = difflib.get_close_matches(query, choices.keys(), n=1, cutoff=cutoff)
    return hit[0] if hit else None


def find_names(text, index, cutoff):
    """Cocokkan n-gram terpanjang lebih dulu, per baris. Hasil: himpunan id."""
    ids = set()
    for line in re.split(r"[\n,]", text.lower()):
        line = re.sub(r"\b(?:jl|ji|j1|jln|jin|jalan|gg|gang)\b\.?(?: +[a-z]+){1,2}", " ", line)  # nama jalan
        words = re.findall(r"[a-z]+", line)
        used = set()
        for n in (4, 3, 2, 1):
            for i in range(len(words) - n + 1):
                span = set(range(i, i + n))
                if span & used:
                    continue
                key = best_match(" ".join(words[i:i + n]), index, cutoff)
                if key:
                    ids |= index[key]
                    used |= span
    return ids


# ---------- Validasi ----------
QUERY = """SELECT v.nm desa, v.latitude, v.longitude, v.timezone, d.id did, d.nm kecamatan,
 r.id rid, r.nm kabkota, r.type, p.id pid, p.nm provinsi FROM villages v
 JOIN districts d ON d.id=v.district_id JOIN regencies r ON r.id=d.regency_id
 JOIN provinces p ON p.id=r.prov_id WHERE """


class Validator:
    def __init__(self, db_path):
        if not Path(db_path).is_file():
            sys.exit(f"{db_path} tidak ada. Jalankan build_db.py dulu.")
        self.con = sqlite3.connect(Path(db_path).resolve().as_uri() + "?mode=ro", uri=True, check_same_thread=False)
        self.con.row_factory = sqlite3.Row
        self.idx = {}
        for table in ("provinces", "regencies", "districts"):
            index = self.idx[table] = {}
            for i, nm in self.con.execute(f"SELECT id, nm FROM {table}"):
                index.setdefault(clean_name(nm), set()).add(i)
        for alias, pid in ALIASES.items():
            self.idx["provinces"].setdefault(alias, set()).add(pid)

    def rows(self, where, params):
        return [dict(r) for r in self.con.execute(QUERY + where, list(params))]

    def validate(self, raw):
        block, separated = recipient_block(raw)
        zips = zip_candidates(block)
        provs = find_names(block, self.idx["provinces"], 0.88)
        regs = find_names(block, self.idx["regencies"], 0.86)
        dists = find_names(block, self.idx["districts"], 0.88)
        by_zip = {z: self.rows("v.zip=?", [z]) for z in zips}
        rows = [r for rs in by_zip.values() for r in rs]

        def out(status, reason, found):
            return {"status": status, "kode_pos_terbaca": zips, "wilayah_ditemukan": summarize(found, block),
                    "raw_ocr_text": raw, "alasan": reason}

        if not rows:
            guess = []
            if dists:
                marks = ",".join("?" * len(dists))
                guess = [r for r in self.rows(f"d.id IN ({marks})", dists)
                         if (not regs or r["rid"] in regs) and (not provs or r["pid"] in provs)]
            why = "Kode pos tidak ada di database." if zips else "Kode pos 5 digit tidak terbaca."
            if guess:
                why += " Wilayah di bawah hanya dugaan dari teks."
            return out("PERLU_CEK_MANUAL", why, guess)

        pids = {r["pid"] for r in rows}
        conflicts = []
        if not separated:
            conflicts.append("Alamat penerima tidak bisa dipisahkan dari pengirim.")
        if len(pids) > 1:
            conflicts.append("Kode pos mengarah ke lebih dari satu provinsi.")
        if provs and not provs & pids:
            conflicts.append("Provinsi pada teks berbeda dengan provinsi kode pos.")
        rid_ok = regs & {r["rid"] for r in rows}
        did_ok = dists & {r["did"] for r in rows}
        if regs and not rid_ok and not did_ok:
            conflicts.append("Kabupaten/kota pada teks tidak cocok dengan kode pos.")
        # Kecamatan hanya dianggap tegas bila ditulis dengan awalan "Kec."
        named = " ".join(re.findall(r"(?i)\bkec(?:amatan)?\b\.? *([a-z]+(?: +[a-z]+)?)", block))
        kec = find_names(named, self.idx["districts"], 0.88)
        if kec and not kec & {r["did"] for r in rows}:
            conflicts.append("Kecamatan pada teks tidak cocok dengan kode pos.")
        if conflicts:
            return out("PERLU_CEK_MANUAL", " ".join(conflicts), rows)
        note = "" if (provs & pids or rid_ok or did_ok) else " Hanya berdasarkan kode pos."
        name = rows[0]["provinsi"]
        if pids <= WHITELIST_PROV:
            return out("VALID", f"Tujuan {name}, termasuk wilayah layanan.{note}", rows)
        return out("MISSORT", f"Tujuan {name}, di luar wilayah layanan.{note}", rows)


def summarize(rows, text):
    """Nilai tunggal bila pasti, daftar bila ada beberapa, None bila kosong."""
    if not rows:
        return None
    flat = f" {clean_name(text)} "
    named = [r for r in rows if f" {clean_name(r['desa'])} " in flat
             and clean_name(r["desa"]) != clean_name(r["kabkota"])]
    pick = lambda vals: (lambda u: u[0] if len(u) == 1 else (u or None))(
        sorted({v for v in vals if v is not None}))
    village = named if len({r["desa"] for r in named}) == 1 else (rows if len(rows) == 1 else [])
    exact = village[0] if village else {}
    return {"desa": exact.get("desa"), "kecamatan": pick(r["kecamatan"] for r in (village or rows)),
            "kabupaten_kota": pick(f"{r['type']} {r['kabkota']}" for r in rows),
            "provinsi": pick(r["provinsi"] for r in rows),
            "timezone": pick(r["timezone"] for r in rows),
            "latitude": exact.get("latitude"), "longitude": exact.get("longitude")}


# ---------- Laporan ----------
LABELS = {"MISSORT": ("✕", "Salah rute, pisahkan"), "PERLU_CEK_MANUAL": ("!", "Cek manual"),
          "VALID": ("✓", "Lanjut proses")}

CSS = """
:root{color-scheme:light dark;--bg:#f2f2f7;--card:#fff;--text:#000;--muted:#55555a;
--MISSORT:#b3261e;--PERLU_CEK_MANUAL:#7a4d00;--VALID:#176b32}
@media(prefers-color-scheme:dark){:root{--bg:#000;--card:#1c1c1e;--text:#fff;--muted:#aeaeb2;
--MISSORT:#ff8078;--PERLU_CEK_MANUAL:#ffd60a;--VALID:#30d158}}
body{margin:0;background:var(--bg);color:var(--text);
font:1.0625rem/1.45 -apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,sans-serif}
main{max-width:42rem;margin:auto;padding:1.5rem 1rem}
h1{font-size:2rem;margin:0}header p{color:var(--muted);margin:.25rem 0 1.5rem}
article{background:var(--card);border-radius:12px;padding:1rem;margin-bottom:.75rem}
h2{font-size:1.375rem;margin:0}p{margin:.5rem 0;overflow-wrap:anywhere}
.file,summary{color:var(--muted)}summary{min-height:44px;line-height:44px;cursor:pointer}
pre{white-space:pre-wrap;font-size:.9375rem}
"""


def write_html(results, path):
    esc = lambda v: html.escape(", ".join(v) if isinstance(v, list) else str(v or "-"))
    order = list(LABELS)
    cards = []
    for r in sorted(results, key=lambda r: order.index(r["status"])):
        symbol, label = LABELS[r["status"]]
        w = r["wilayah_ditemukan"] or {}
        place = " / ".join(esc(w[k]) for k in ("kecamatan", "kabupaten_kota", "provinsi") if w.get(k))
        cards.append(
            f'<article><h2 style="color:var(--{r["status"]})"><span aria-hidden="true">{symbol}</span> {label}</h2>'
            f'<p><strong>{place or "Wilayah belum diketahui"}</strong><br>Kode pos: {esc(r["kode_pos_terbaca"])}</p>'
            f'<p>{esc(r["alasan"])}</p><p class="file">{esc(r["file"])}</p>'
            f'<details><summary>Lihat teks terbaca</summary><pre>{esc(r["raw_ocr_text"])}</pre></details></article>')
    summary = ", ".join(f"{sum(r['status'] == s for r in results)} {LABELS[s][1].lower()}" for s in order)
    Path(path).write_text(
        '<!doctype html><html lang="id"><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width,initial-scale=1">'
        f'<title>Verifikasi paket</title><style>{CSS}</style><main><header><h1>Verifikasi paket</h1>'
        f'<p>{datetime.now():%d-%m-%Y %H:%M}. {summary}.</p></header>{"".join(cards)}</main></html>',
        encoding="utf-8")


def write_csv(results, path):
    keys = ["desa", "kecamatan", "kabupaten_kota", "provinsi", "timezone"]
    def safe(v):
        s = "; ".join(v) if isinstance(v, list) else str(v or "")
        return "'" + s if s.startswith(("=", "+", "-", "@")) else s
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["file", "status", "kode_pos", *keys, "alasan", "raw_ocr_text"])
        for r in results:
            place = r["wilayah_ditemukan"] or {}
            w.writerow(map(safe, [r["file"], r["status"], r["kode_pos_terbaca"],
                                  *(place.get(k) for k in keys), r["alasan"], r["raw_ocr_text"]]))


# ---------- CLI ----------
def capture(index):
    cam = cv2.VideoCapture(index)
    try:
        while True:
            ok, frame = cam.read()
            if not ok:
                sys.exit("Kamera tidak bisa dibaca.")
            cv2.imshow("Spasi: ambil foto | Esc: batal", frame)
            key = cv2.waitKey(1) & 0xFF
            if key == 32:
                return frame
            if key == 27:
                sys.exit("Dibatalkan.")
    finally:
        cam.release()
        cv2.destroyAllWindows()


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--image")
    src.add_argument("--folder")
    src.add_argument("--camera", type=int)
    ap.add_argument("--db", default="wilayah_indonesia.db")
    ap.add_argument("--report", help="simpan laporan CSV (default untuk --folder: laporan.csv)")
    ap.add_argument("--html", help="simpan laporan visual HTML")
    a = ap.parse_args()
    validator, ocr = Validator(a.db), OCR()
    if a.folder:
        paths = sorted(p for p in Path(a.folder).iterdir() if p.suffix.lower() in EXTS)
        if not paths:
            sys.exit("Tidak ada gambar di folder.")
    else:
        paths = [Path(a.image)] if a.image else [None]
    results = []
    for p in paths:
        try:
            img = capture(a.camera) if p is None else cv2.imdecode(np.fromfile(p, np.uint8), cv2.IMREAD_COLOR)
            if img is None:
                raise ValueError("gambar rusak atau bukan gambar")
            res = validator.validate(ocr.read(*preprocess(img)))
        except Exception as e:
            res = {"status": "PERLU_CEK_MANUAL", "kode_pos_terbaca": [], "wilayah_ditemukan": None,
                   "raw_ocr_text": "", "alasan": f"Gagal diproses: {e}"}
        res["file"] = p.name if p else "kamera"
        results.append(res)
        if a.folder:
            print(f"{' '.join(LABELS[res['status']]):<24} {res['file']}")
    if not a.folder:
        print(json.dumps(results[0], ensure_ascii=False, indent=2))
    report = a.report or ("laporan.csv" if a.folder else None)
    if report:
        write_csv(results, report)
    if a.html:
        write_html(results, a.html)


if __name__ == "__main__":
    main()
