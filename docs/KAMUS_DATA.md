# 📒 Kamus data · Disinfo Radar

Dibuat otomatis dari isi folder `data/` pada 11 Des 2026 20:04 WIB dengan `python -m src.kamus_data`. 1 berkas data, 7 kolom, 14.786 baris. Jenis kolom: 1 angka bulat, 1 tanggal, 1 kategori, 4 teks.

| Berkas | Baris | Kolom | Jenis kolom |
|---|---:|---:|---|
| `hoaks_turnbackhoax.csv` | 14.786 | 7 | 1 angka bulat, 1 tanggal, 1 kategori, 4 teks |

## `hoaks_turnbackhoax.csv`

14.786 baris · 7 kolom

| Kolom | Jenis | Terisi | Unik | Min | Maks | Contoh |
|---|---|---:|---:|---|---|---|
| `id` | angka bulat | 14.786 | 14.786 | 4 | 37639 | 37639 · 37638 · 37631 |
| `tanggal` | tanggal | 14.786 | 2.896 | 2014-02-22 | 2026-12-07 | 2026-12-07 · 2026-12-06 · 2026-12-05 |
| `judul` | teks | 14.786 | 14.730 |  |  | [PENIPUAN] Program Bantuan Hari Raya Na… · [SALAH] Video "Iran Menyerang Radar Mil… · [SALAH] Prabowo Ancam Tidak Mau Jadi Pr… |
| `label` | teks | 14.786 | 34 |  |  | PENIPUAN · SALAH · PARODI |
| `kategori` | kategori | 14.786 | 18 |  |  | Uncategorized · Politik · Hadiah |
| `ringkasan` | teks | 12.674 (85.7%) | 9.121 |  |  | Faktanya, tidak ada informasi valid men… · Faktanya, video yang dibagikan adalah v… · Faktanya, tidak ada bukti Presiden Prab… |
| `url` | teks | 14.786 | 14.786 |  |  | https://turnbackhoax.id/articles/37639-… · https://turnbackhoax.id/articles/37638-… · https://turnbackhoax.id/articles/37631-… |
