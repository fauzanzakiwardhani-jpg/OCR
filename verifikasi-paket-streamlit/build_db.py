#!/usr/bin/env python3
"""Bangun wilayah_indonesia.db dari wilayah_indonesia_updated.zip (100% offline).

    python build_db.py [--zip wilayah_indonesia_updated.zip] [--db wilayah_indonesia.db]
    python build_db.py --csv-dir folder_csv      # jika CSV sudah diekstrak
"""
import argparse, os, sqlite3, sys, tempfile, zipfile
from pathlib import Path
import pandas as pd

SCHEMA = """
CREATE TABLE provinces(id TEXT PRIMARY KEY, nm TEXT NOT NULL);
CREATE TABLE regencies(id TEXT PRIMARY KEY, prov_id TEXT NOT NULL, nm TEXT NOT NULL,
  type TEXT NOT NULL, FOREIGN KEY (prov_id) REFERENCES provinces(id));
CREATE TABLE districts(id TEXT PRIMARY KEY, regency_id TEXT NOT NULL, nm TEXT NOT NULL,
  FOREIGN KEY (regency_id) REFERENCES regencies(id));
CREATE TABLE villages(id TEXT PRIMARY KEY, district_id TEXT NOT NULL, nm TEXT NOT NULL,
  zip TEXT NOT NULL, latitude REAL DEFAULT NULL, longitude REAL DEFAULT NULL,
  elevation INTEGER DEFAULT NULL, timezone TEXT DEFAULT NULL,
  FOREIGN KEY (district_id) REFERENCES districts(id));
"""
INDEXES = """
CREATE INDEX idx_regencies_prov ON regencies(prov_id);
CREATE INDEX idx_districts_regency ON districts(regency_id);
CREATE INDEX idx_villages_district ON villages(district_id);
CREATE INDEX idx_villages_zip ON villages(zip);
"""
FILES = ("prov", "kabkota", "kec", "desakel")


def load(folder):
    found = {}
    for name in FILES:
        hits = [p for p in Path(folder).rglob(f"{name}.csv") if "__MACOSX" not in p.parts]
        if not hits:
            sys.exit(f"{name}.csv tidak ditemukan di {folder}")
        # dtype=str menjaga nol pada id dan kode pos
        found[name] = pd.read_csv(hits[0], dtype=str, encoding="utf-8-sig",
                                  keep_default_na=False, na_values=[""])
    return (found[n] for n in FILES)


def build(folder, db_path):
    prov, kab, kec, desa = load(folder)
    # 11.1 -> 11.10 (nol belakang terpotong)
    kab["id"] = kab["id"].str.replace(r"^(\d{2}\.\d)$", r"\g<1>0", regex=True)
    kec["regency_id"] = kec["id"].str.rsplit(".", n=1).str[0]
    desa["district_id"] = desa["id"].str.rsplit(".", n=1).str[0]
    for col in ("latitude", "longitude"):
        desa[col] = pd.to_numeric(desa[col], errors="coerce")
    desa["elevation"] = pd.to_numeric(desa["elevation"], errors="coerce").round().astype("Int64")

    # Bangun ke file sementara agar database lama tetap utuh jika gagal
    tmp = Path(f"{db_path}.tmp")
    tmp.unlink(missing_ok=True)
    con = sqlite3.connect(tmp)
    try:
        con.execute("PRAGMA foreign_keys = ON")
        con.executescript(SCHEMA)
        for table, df, cols in (
            ("provinces", prov, ["id", "nm"]),
            ("regencies", kab, ["id", "prov_id", "nm", "type"]),
            ("districts", kec, ["id", "regency_id", "nm"]),
            ("villages", desa, ["id", "district_id", "nm", "zip", "latitude",
                                "longitude", "elevation", "timezone"]),
        ):
            # to_sql menyimpan NaN/NA sebagai NULL
            df[cols].to_sql(table, con, if_exists="append", index=False, chunksize=5000)
        con.executescript(INDEXES)
        con.commit()
        verify(con)
    finally:
        con.close()
    os.replace(tmp, db_path)
    print(f"Ukuran {db_path}: {os.path.getsize(db_path) / 1024**2:.2f} MB")


def verify(con):
    one = lambda q: con.execute(q).fetchone()[0]
    for t in ("provinces", "regencies", "districts", "villages"):
        print(f"{t:<10} {one(f'SELECT COUNT(*) FROM {t}'):>7,} baris")
    orphans = len(con.execute("PRAGMA foreign_key_check").fetchall())
    print(f"Orphan foreign key: {orphans}")
    if orphans:
        raise RuntimeError("Verifikasi foreign key gagal")
    filled = one("SELECT COUNT(*) FROM villages WHERE latitude IS NOT NULL AND longitude IS NOT NULL")
    print(f"Koordinat terisi: {filled:,} | NULL: {one('SELECT COUNT(*) FROM villages') - filled:,}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--zip", default="wilayah_indonesia_updated.zip")
    ap.add_argument("--csv-dir")
    ap.add_argument("--db", default="wilayah_indonesia.db")
    a = ap.parse_args()
    if a.csv_dir:
        build(a.csv_dir, a.db)
    else:
        if not Path(a.zip).is_file():
            sys.exit(f"{a.zip} tidak ditemukan. Pakai --zip atau --csv-dir.")
        with tempfile.TemporaryDirectory() as d, zipfile.ZipFile(a.zip) as z:
            z.extractall(d)
            build(d, a.db)
