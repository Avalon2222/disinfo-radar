"""Laporan dan pemeriksaan kualitas arsip cek fakta.

Fungsi murni (tanpa Streamlit) supaya mudah diuji: memeriksa kesehatan arsip artikel, menyusun laporan Markdown,
dan membuat teks ringkas yang siap dibagikan.
"""
from __future__ import annotations

import pandas as pd

from src import analisis
from src.muat_data import URUTAN_LABEL


def cek_kualitas(df: pd.DataFrame, sekarang: pd.Timestamp | None = None) -> pd.DataFrame:
    """Pemeriksaan kualitas arsip artikel: kolom pemeriksaan, nilai, status ("ok" / "perhatian")."""
    baris: list[tuple[str, str, str]] = []

    def catat(nama: str, nilai: int | float | str, bermasalah: bool) -> None:
        baris.append((nama, str(nilai), "perhatian" if bermasalah else "ok"))

    catat("Jumlah artikel", len(df), len(df) == 0)
    if df.empty:
        return pd.DataFrame(baris, columns=["pemeriksaan", "nilai", "status"])

    dobel = int(df["id"].duplicated().sum())
    catat("ID artikel ganda", dobel, dobel > 0)

    url_dobel = int(df["url"].fillna("").astype(str).str.strip().replace("", pd.NA).dropna().duplicated().sum())
    catat("URL ganda", url_dobel, url_dobel > 0)

    judul_kosong = int(df["judul"].fillna("").astype(str).str.strip().eq("").sum())
    catat("Judul kosong", judul_kosong, judul_kosong > 0)

    tanggal = pd.to_datetime(df["tanggal"], errors="coerce")
    tanggal_kosong = int(tanggal.isna().sum())
    catat("Tanggal kosong", tanggal_kosong, tanggal_kosong > 0)

    acuan = pd.Timestamp.now(tz="Asia/Jakarta") if sekarang is None else pd.Timestamp(sekarang)
    if tanggal.dt.tz is None:
        acuan = acuan.tz_localize(None) if acuan.tzinfo else acuan
    else:
        acuan = acuan.tz_localize(tanggal.dt.tz) if acuan.tzinfo is None else acuan.tz_convert(tanggal.dt.tz)
    masa_depan = int((tanggal > acuan).sum())
    catat("Tanggal di masa depan", masa_depan, masa_depan > 0)

    if "label_kelompok" in df.columns:
        lainnya = int((df["label_kelompok"] == "Lainnya").sum())
        catat("Label tidak dikenal (Lainnya)", f"{lainnya} ({lainnya / len(df) * 100:.0f}%)", lainnya / len(df) > 0.2)
        asing = int((~df["label_kelompok"].isin(URUTAN_LABEL)).sum())
        catat("Kelompok label di luar daftar", asing, asing > 0)

    kategori_lainnya = int((df["kategori"] == "Lainnya").sum())
    catat("Kategori Lainnya", f"{kategori_lainnya} ({kategori_lainnya / len(df) * 100:.0f}%)", kategori_lainnya / len(df) > 0.3)

    return pd.DataFrame(baris, columns=["pemeriksaan", "nilai", "status"])
