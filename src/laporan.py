"""Laporan dan pemeriksaan kualitas arsip cek fakta.

Fungsi murni (tanpa Streamlit) supaya mudah diuji: memeriksa kesehatan arsip artikel, menyusun laporan Markdown,
dan membuat teks ringkas yang siap dibagikan.
"""
from __future__ import annotations

import pandas as pd

from src import analisis
from src.angka_singkat import ribuan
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


def laporan_markdown(df: pd.DataFrame, rentang: tuple[int, int], n_teratas: int = 5) -> str:
    """Laporan Markdown: angka utama, sebaran label, kategori teratas, dan tokoh yang paling sering dicatut."""
    baris = [f"# Disinfo Radar: arsip cek fakta {rentang[0]}–{rentang[1]}", ""]
    if df.empty:
        baris.append("_Tidak ada artikel yang cocok dengan filter._")
        return "\n".join(baris)
    tanggal = pd.to_datetime(df["tanggal"], errors="coerce")
    baris += [
        f"- Artikel cek fakta: **{ribuan(len(df))}** ({tanggal.min():%d %b %Y} – {tanggal.max():%d %b %Y})",
        f"- Kategori berbeda: **{df['kategori'].nunique()}**; format judul terbanyak: **{df['format'].mode().iloc[0] if 'format' in df.columns and df['format'].notna().any() else '-'}**",
    ]
    for kalimat in analisis.temuan_cepat(df):
        baris.append(f"- {kalimat}")
    if "label_kelompok" in df.columns:
        label = df["label_kelompok"].value_counts().reindex(URUTAN_LABEL).dropna().astype(int)
        baris += ["", "## Sebaran label", "", "| Label | Artikel | Porsi |", "|---|---|---|"]
        baris += [f"| {nama} | {ribuan(v)} | {v / len(df) * 100:.0f}% |" for nama, v in label.items() if v > 0]
    kategori = df["kategori"].value_counts()
    kategori = kategori.reindex(sorted(kategori.index, key=lambda k: (-kategori[k], k))).head(n_teratas)
    baris += ["", "## Kategori teratas", "", "| Kategori | Artikel |", "|---|---|"]
    baris += [f"| {nama} | {ribuan(v)} |" for nama, v in kategori.items()]
    tokoh = analisis.tokoh_dicatut(df, n=n_teratas)
    if not tokoh.empty:
        baris += ["", "## Tokoh yang paling sering dicatut", "", "| Tokoh | Artikel |", "|---|---|"]
        baris += [f"| {t.tokoh} | {ribuan(int(t.artikel))} |" for t in tokoh.itertuples()]
    baris += ["", "_Sumber: arsip turnbackhoax.id (Mafindo); diolah di Disinfo Radar._"]
    return "\n".join(baris)


def teks_bagikan(df: pd.DataFrame, rentang: tuple[int, int], batas: int = 280) -> str:
    """Satu paragraf pendek (maks. `batas` karakter) yang merangkum filter saat ini, siap ditempel ke media sosial."""
    if df.empty:
        return f"Disinfo Radar {rentang[0]}–{rentang[1]}: tidak ada artikel cek fakta yang cocok dengan filter."
    kat = df["kategori"].value_counts()
    kat = kat.reindex(sorted(kat.index, key=lambda k: (-kat[k], k)))
    teks = f"Disinfo Radar {rentang[0]}–{rentang[1]}: {ribuan(len(df))} artikel cek fakta, kategori terbanyak {kat.index[0]} ({kat.iloc[0] / len(df) * 100:.0f}%)."
    if "label_kelompok" in df.columns:
        penipuan = (df["label_kelompok"] == "Penipuan").mean() * 100
        teks += f" {penipuan:.0f}% berlabel penipuan."
    tokoh = analisis.tokoh_dicatut(df, n=1)
    if not tokoh.empty:
        teks += f" Tokoh paling sering dicatut: {tokoh.loc[0, 'tokoh']}."
    teks += " #cekfakta #hoaks"
    if len(teks) > batas:
        teks = teks[: batas - 1].rstrip() + "…"
    return teks
