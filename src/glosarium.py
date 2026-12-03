"""Glosarium istilah hoaks dan analisis teks.

APA: daftar istilah yang sering muncul di aplikasi beserta penjelasan singkatnya, plus pencarian yang
tidak peka huruf besar dan aksen. MENGAPA: banyak singkatan teknis di grafik dan tabel; pembaca baru
bisa langsung mencari artinya tanpa meninggalkan aplikasi.
"""
from __future__ import annotations

import unicodedata
from collections.abc import Mapping

GLOSARIUM: dict[str, str] = {
    'Hoaks': (
        'Informasi bohong yang sengaja dibuat seolah-olah benar.'
    ),
    'Misinformasi': (
        'Informasi salah yang disebarkan tanpa niat menipu.'
    ),
    'Disinformasi': (
        'Informasi salah yang sengaja disebarkan untuk menipu atau merugikan.'
    ),
    'Malinformasi': (
        'Informasi benar yang dipakai untuk merugikan, misalnya membocorkan data pribadi.'
    ),
    'Cek fakta': (
        'Proses memeriksa klaim dengan sumber yang bisa diverifikasi.'
    ),
    'TF-IDF': (
        'Bobot kata: sering muncul di satu dokumen tetapi jarang di dokumen lain berarti kata itu khas.'
    ),
    'Stopword': (
        "Kata umum seperti 'yang', 'dan', atau 'di' yang dibuang sebelum analisis karena tidak membawa makna topik."
    ),
    'NMF': (
        'Non-negative Matrix Factorization, metode untuk memecah kumpulan teks menjadi beberapa topik.'
    ),
    'K-Means': (
        'Metode pengelompokan yang membagi dokumen ke sejumlah klaster berdasarkan kemiripan.'
    ),
    'Topik': (
        'Kelompok kata yang sering muncul bersama dan menggambarkan satu tema hoaks.'
    ),
    'Word cloud': (
        'Gambar kata-kata dengan ukuran sesuai frekuensinya.'
    ),
    'Modus': (
        'Pola cara hoaks dikemas, misalnya foto lama yang diberi keterangan baru.'
    ),
}


def normalkan(teks: str) -> str:
    """Huruf kecil, tanpa aksen, spasi dirapikan: "  Café " -> "cafe"."""
    teks = unicodedata.normalize("NFKD", str(teks or ""))
    teks = "".join(c for c in teks if not unicodedata.combining(c))
    return " ".join(teks.casefold().split())


def cari_istilah(kueri: str, glosarium: Mapping[str, str] | None = None) -> list[tuple[str, str]]:
    """Istilah yang cocok dengan kueri, sebagai daftar (istilah, penjelasan).

    Cocok di nama istilah didahulukan, lalu cocok di penjelasan; masing-masing urut abjad.
    Kueri kosong mengembalikan seluruh glosarium dalam urutan abjad.
    """
    glosarium = GLOSARIUM if glosarium is None else glosarium
    urut = sorted(glosarium.items(), key=lambda kv: normalkan(kv[0]))
    k = normalkan(kueri)
    if not k:
        return urut
    di_nama = [kv for kv in urut if k in normalkan(kv[0])]
    di_arti = [kv for kv in urut if k not in normalkan(kv[0]) and k in normalkan(kv[1])]
    return di_nama + di_arti
