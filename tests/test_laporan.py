"""Tes src/laporan.py: cek kualitas, laporan Markdown, teks bagikan."""
import pandas as pd

from src import laporan, muat_data
from tests.test_analisis import df  # noqa: F401  (fixture)


def _idx(hasil: pd.DataFrame) -> pd.DataFrame:
    return hasil.set_index("pemeriksaan")


def test_cek_kualitas_korpus_uji_bersih(df):
    hasil = _idx(laporan.cek_kualitas(df, pd.Timestamp("2024-01-01")))
    assert hasil.loc["Jumlah artikel", "nilai"] == str(len(df))
    assert (hasil["status"] == "ok").all(), hasil[hasil["status"] != "ok"]


def test_cek_kualitas_menangkap_masalah(df):
    rusak = df.copy()
    rusak.loc[1, "id"] = rusak.loc[0, "id"]
    rusak.loc[2, "url"] = rusak.loc[3, "url"]
    rusak.loc[4, "judul"] = None
    rusak.loc[5, "tanggal"] = pd.NaT
    rusak.loc[6, "tanggal"] = pd.Timestamp("2030-01-01")
    rusak.loc[7, "label_kelompok"] = "Aneh"
    rusak.loc[8:11, "kategori"] = "Lainnya"
    hasil = _idx(laporan.cek_kualitas(rusak, pd.Timestamp("2024-01-01")))
    assert hasil.loc["ID artikel ganda", "nilai"] == "1"
    assert hasil.loc["URL ganda", "nilai"] == "1"
    assert hasil.loc["Judul kosong", "status"] == "perhatian"
    assert hasil.loc["Tanggal kosong", "nilai"] == "1"
    assert hasil.loc["Tanggal di masa depan", "nilai"] == "1"
    assert hasil.loc["Kelompok label di luar daftar", "nilai"] == "1"
    assert hasil.loc["Kategori Lainnya", "nilai"].startswith("4 (")


def test_cek_kualitas_kosong(df):
    hasil = laporan.cek_kualitas(df.iloc[0:0])
    assert len(hasil) == 1 and hasil.iloc[0]["status"] == "perhatian"


def test_laporan_markdown_lengkap(df):
    teks = laporan.laporan_markdown(df, (2021, 2023))
    assert teks.startswith("# Disinfo Radar: arsip cek fakta 2021–2023")
    assert f"Artikel cek fakta: **{len(df)}** (" in teks
    assert "## Sebaran label" in teks and "| Salah |" in teks
    assert "## Kategori teratas" in teks and "| Kesehatan |" in teks and "| Bencana |" in teks


def test_laporan_markdown_kosong(df):
    assert "Tidak ada artikel" in laporan.laporan_markdown(df.iloc[0:0], (2020, 2020))


def test_teks_bagikan_lengkap_dan_dipotong(df):
    teks = laporan.teks_bagikan(df, (2021, 2023))
    assert teks.startswith(f"Disinfo Radar 2021–2023: {len(df)} artikel cek fakta, kategori terbanyak ")
    assert "berlabel penipuan." in teks and teks.endswith("#cekfakta #hoaks") and len(teks) <= 280
    pendek = laporan.teks_bagikan(df, (2021, 2023), batas=40)
    assert len(pendek) <= 40 and pendek.endswith("…")


def test_teks_bagikan_kosong(df):
    assert "tidak ada artikel" in laporan.teks_bagikan(df.iloc[0:0], (2020, 2020))


def test_angka_ribuan_memakai_titik(df):
    banyak = pd.concat([df] * (1200 // len(df) + 1), ignore_index=True)
    jumlah = f"1.{len(banyak) - 1000:03d}"
    assert f"- Artikel cek fakta: **{jumlah}** (" in laporan.laporan_markdown(banyak, (2024, 2026))
    assert f": {jumlah} artikel cek fakta" in laporan.teks_bagikan(banyak, (2024, 2026))
