"""
src/analisis.py - Mesin NLP: TF-IDF, pengelompokan topik (NMF / K-Means), tren, kata naik, dan pencarian kemiripan
=====================================================================================================
Semua fungsi menerima/mengembalikan pandas atau numpy; tidak ada Streamlit di sini.

Alur utama:
    judul bersih (src/teks.py) -> TF-IDF (kata + pasangan kata) -> NMF (bawaan) atau K-Means (k topik)
    -> nama topik dari kata berbobot tertinggi di komponen / pusat klaster
    -> tren bulanan per klaster / kategori / label
    -> pencarian: cosine similarity antara klaim baru dan seluruh arsip
"""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.cluster import KMeans
from sklearn.decomposition import NMF
from sklearn.feature_extraction.text import TfidfVectorizer

from src import muat_data, teks
from src.angka_singkat import ribuan


# ----------------------------------------------------------------------------
# 1. TF-IDF
# ----------------------------------------------------------------------------
def bangun_tfidf(dokumen: list[str], min_df: int = 3, max_df: float = 0.5, max_fitur: int = 30000):
    """
    APA: ubah daftar judul bersih menjadi matriks TF-IDF (dokumen x kata).
    MENGAPA ngram (1,2): pasangan kata seperti "prabowo subianto" atau "kartu prakerja" lebih informatif
    daripada kata tunggalnya. min_df=3 membuang kata yang muncul di <3 judul (salah ketik, nama langka);
    max_df=0.5 membuang kata yang muncul di >50% judul (hampir pasti tidak membedakan topik).
    Teks sudah dibersihkan, sehingga tokenizer cukup str.split.
    """
    vec = TfidfVectorizer(
        tokenizer=str.split, preprocessor=None, lowercase=False, token_pattern=None,
        ngram_range=(1, 2), min_df=min_df, max_df=max_df, max_features=max_fitur, sublinear_tf=True,
    )
    X = vec.fit_transform(dokumen)
    return vec, X


# ----------------------------------------------------------------------------
# 2. Pengelompokan topik: NMF (bawaan) atau K-Means, plus penamaan klaster
# ----------------------------------------------------------------------------
METODE = ("NMF", "K-Means")


@dataclass
class ModelTopik:
    """
    Hasil pelatihan yang dipakai seluruh aplikasi, apa pun metodenya.

    - `label`     : nomor topik setiap dokumen (argmax bobot NMF, atau klaster K-Means)
    - `komponen`  : matriks (k x kata) yang menjadi dasar kata kunci: baris H untuk NMF, pusat klaster untuk K-Means
    - `model`     : objek sklearn (NMF atau KMeans) untuk memetakan dokumen baru
    """
    vectorizer: TfidfVectorizer
    X: sparse.csr_matrix
    model: object
    metode: str
    k: int
    label: np.ndarray
    komponen: np.ndarray
    kata_kunci: dict[int, list[tuple[str, float]]]
    nama: dict[int, str]

    def prediksi(self, V) -> np.ndarray:
        """Topik untuk vektor TF-IDF baru V (bentuk n x kata).

        Baris tanpa satu pun kata yang dikenal kosakata model mendapat -1: NMF memberinya bobot nol
        di semua topik (argmax lalu selalu jatuh ke topik 0) dan K-Means memilih pusat terdekat dari
        vektor nol, jadi topik apa pun yang keluar hanyalah kebetulan.
        """
        if self.metode == "NMF":
            hasil = self.model.transform(V).argmax(axis=1)
        else:
            hasil = self.model.predict(V)
        kosong = np.asarray(abs(V).sum(axis=1)).ravel() == 0
        return np.where(kosong, -1, hasil)

    def nama_topik(self, k: int) -> str:
        """Nama topik, termasuk untuk -1 (klaim tanpa kata yang dikenali)."""
        return self.nama.get(int(k), "(tidak dikenali)")


def klasterkan(X, k: int, seed: int = 42) -> KMeans:
    """K-Means pada vektor TF-IDF (sudah ternormalisasi L2, sehingga jarak Euclid ~ cosine)."""
    km = KMeans(n_clusters=k, n_init=5, random_state=seed, max_iter=300)
    km.fit(X)
    return km


def faktorkan(X, k: int, seed: int = 42) -> NMF:
    """
    APA: Non-negative Matrix Factorization: X (dokumen x kata) ≈ W (dokumen x topik) · H (topik x kata).
    MENGAPA bawaan: setiap dokumen mendapat bobot untuk semua topik, lalu diambil yang terbesar. Pada judul pendek
    hasilnya jauh lebih seimbang daripada K-Means, yang cenderung menumpuk 60-70% dokumen di satu klaster "sisa".
    init="nndsvda" membuat hasilnya deterministik dan cepat konvergen.
    """
    nmf = NMF(n_components=k, init="nndsvda", random_state=seed, max_iter=400)
    nmf.fit(X)
    return nmf


def kata_kunci_klaster(vec: TfidfVectorizer, komponen: np.ndarray, n: int = 10) -> dict[int, list[tuple[str, float]]]:
    """Kata dengan bobot terbesar di setiap baris `komponen` (pusat klaster / baris H) = ciri khas topik itu."""
    fitur = np.asarray(vec.get_feature_names_out())
    hasil = {}
    for i, baris in enumerate(komponen):
        # argsort(-baris) stabil: bobot seri tetap urut abjad kosakata (argsort()[::-1] membaliknya),
        # dan max(n, 0) mencegah [:-n] mengembalikan hampir seluruh kosakata.
        urut = np.argsort(-np.asarray(baris), kind="stable")[:max(n, 0)]
        hasil[i] = [(fitur[j], float(baris[j])) for j in urut if baris[j] > 0]
    return hasil


def beri_nama(kata_kunci: list[tuple[str, float]], n: int = 3) -> str:
    """Gabungkan kata kunci teratas yang tidak saling tumpang tindih: 'vaksin · covid · chip'."""
    terpilih: list[str] = []
    token_terpilih: set[str] = set()
    # n <= 0 berarti tidak ada kata yang diminta; tanpa cek ini "len == n" tidak pernah tercapai
    # dan seluruh kata kunci ikut tergabung.
    if n <= 0:
        return "(tanpa kata kunci)"
    for kata, _ in kata_kunci:
        # Bandingkan per kata utuh, bukan per huruf: "ri" tidak boleh dianggap bagian dari "polri".
        token = set(kata.split())
        if token & token_terpilih:
            continue
        terpilih.append(kata)
        token_terpilih |= token
        if len(terpilih) == n:
            break
    return " · ".join(terpilih) if terpilih else "(tanpa kata kunci)"


def rakit_model(vec: TfidfVectorizer, X, k: int, metode: str = "NMF", seed: int = 42) -> ModelTopik:
    """Latih NMF atau K-Means pada matriks TF-IDF yang sudah ada, lalu beri nama setiap topik."""
    if metode == "NMF":
        model = faktorkan(X, k, seed)
        label = model.transform(X).argmax(axis=1)
        komponen = model.components_
    elif metode == "K-Means":
        model = klasterkan(X, k, seed)
        label = model.labels_
        komponen = model.cluster_centers_
    else:
        raise ValueError(f"metode tidak dikenal: {metode}")
    kk = kata_kunci_klaster(vec, komponen)
    return ModelTopik(vec, X, model, metode, k, np.asarray(label), komponen, kk, {i: beri_nama(kk[i]) for i in kk})


def bangun_model(dokumen: list[str], k: int = 12, metode: str = "NMF", seed: int = 42) -> ModelTopik:
    vec, X = bangun_tfidf(dokumen)
    return rakit_model(vec, X, k, metode, seed)


def ringkasan_klaster(df: pd.DataFrame, model: ModelTopik) -> pd.DataFrame:
    """Satu baris per klaster: nama, ukuran, kata kunci, kategori dominan, tahun puncak, contoh judul."""
    d = df.assign(klaster=model.label)
    baris = []
    for i in range(model.k):
        sub = d[d["klaster"] == i]
        if sub.empty:
            continue
        kategori = sub["kategori"].value_counts()
        tahun = sub["tahun"].value_counts()
        baris.append({
            "klaster": i,
            "nama": model.nama[i],
            "jumlah": int(len(sub)),
            "persen": round(100 * len(sub) / len(d), 1),
            "kata_kunci": ", ".join(k for k, _ in model.kata_kunci[i][:8]),
            # value_counts membuang NaN: klaster yang kategori/tahunnya kosong semua jangan IndexError.
            "kategori_dominan": (f"{kategori.index[0]} ({100 * kategori.iloc[0] / len(sub):.0f}%)"
                                 if not kategori.empty else "-"),
            "tahun_puncak": int(tahun.index[0]) if not tahun.empty else None,
            "label_salah_persen": round(100 * (sub["label_kelompok"] == "Salah").mean(), 0),
            "contoh": sub["judul_bersih"].head(3).tolist(),
        })
    kolom = ["klaster", "nama", "jumlah", "persen", "kata_kunci", "kategori_dominan", "tahun_puncak",
             "label_salah_persen", "contoh"]
    # Tanpa satu pun artikel, DataFrame kosong tidak punya kolom "jumlah" dan sort_values melempar KeyError.
    # mergesort: topik berukuran sama tetap urut nomor klaster, tidak teracak tiap kali dihitung.
    return (pd.DataFrame(baris, columns=kolom).sort_values("jumlah", ascending=False, kind="mergesort")
            .reset_index(drop=True))


# ----------------------------------------------------------------------------
# 3. Tren waktu
# ----------------------------------------------------------------------------
def _batas_wib(batas) -> pd.Timestamp:
    """Batas tanggal sebagai Timestamp WIB tanpa zona, sama seperti kolom `tanggal` arsip.

    Batas berzona waktu (mis. datetime.now(timezone.utc)) dulu membuat perbandingan dengan kolom
    tanggal yang tanpa zona melempar TypeError.
    """
    t = pd.Timestamp(batas)
    if t.tzinfo is not None:
        t = t.tz_convert(muat_data.WIB).tz_localize(None)
    return t


def tren_bulanan(df: pd.DataFrame, kolom: str, mulai: pd.Timestamp | None = None) -> pd.DataFrame:
    """Tabel bulan x nilai `kolom` berisi jumlah artikel. Bulan tanpa artikel diisi 0."""
    d = df if mulai is None else df[df["tanggal"] >= _batas_wib(mulai)]
    if d.empty:
        return pd.DataFrame()
    # pivot_table membuang baris yang nilai `kolom`-nya kosong; hitung sebagai "Tidak diketahui".
    d = d.assign(**{kolom: d[kolom].astype(object).where(d[kolom].notna(), "Tidak diketahui")})
    pv = d.pivot_table(index="bulan", columns=kolom, values="id", aggfunc="count", fill_value=0)
    # Semua artikel tanpa tanggal: pivot kosong dan date_range(NaT, NaT) melempar ValueError.
    if pv.empty:
        return pd.DataFrame()
    semua_bulan = pd.date_range(pv.index.min(), pv.index.max(), freq="MS")
    return pv.reindex(semua_bulan, fill_value=0).rename_axis("bulan")


def tren_kata(df: pd.DataFrame, kata: list[str]) -> pd.DataFrame:
    """Jumlah judul per bulan yang mengandung setiap kata (pencocokan kata utuh pada teks bersih)."""
    hasil = {}
    # Tanpa judul tidak ada rentang bulan; date_range(NaT, NaT) akan error.
    if df.empty or df["bulan"].isna().all():
        return pd.DataFrame()
    for k in kata:
        k_bersih = " ".join(teks.tokenisasi(k))
        if not k_bersih:          # kosong = hanya stopword/tanda baca, lewati
            continue
        cocok = df["teks_tfidf"].str.contains(rf"\b{re.escape(k_bersih)}\b", regex=True, na=False)
        hasil[k] = df.loc[cocok].groupby("bulan").size()
    if not hasil:
        return pd.DataFrame()
    out = pd.DataFrame(hasil).fillna(0).astype(int)
    semua_bulan = pd.date_range(df["bulan"].min(), df["bulan"].max(), freq="MS")
    return out.reindex(semua_bulan, fill_value=0).rename_axis("bulan")


def frekuensi_kata(dokumen: pd.Series, n: int = 150) -> dict[str, int]:
    """Hitung kemunculan kata tunggal pada kumpulan judul bersih (bahan word cloud dan grafik batang)."""
    c: Counter = Counter()
    for d in dokumen.dropna():
        c.update(set(str(d).split()))  # set: satu judul menyumbang maksimal 1 per kata
    # most_common memutus seri menurut urutan sisip, yang di sini berasal dari iterasi set (acak per
    # proses karena hash string). Urutkan eksplisit: jumlah menurun, lalu abjad.
    urut = sorted(c.items(), key=lambda kv: (-kv[1], kv[0]))
    return dict(urut if n is None else urut[:max(n, 0)])


def kata_naik_turun(df: pd.DataFrame, batas: pd.Timestamp, min_total: int = 8, n: int = 15) -> pd.DataFrame:
    """
    Bandingkan seberapa sering sebuah kata muncul per 1.000 judul SEBELUM vs SESUDAH tanggal `batas`.
    rasio > 1 berarti kata itu makin ramai. Pemulusan +1 (Laplace) agar kata baru tidak memberi pembagian nol.
    """
    batas = _batas_wib(batas)
    sebelum = df[df["tanggal"] < batas]["teks_tfidf"].dropna()
    sesudah = df[df["tanggal"] >= batas]["teks_tfidf"].dropna()
    if sebelum.empty or sesudah.empty:
        return pd.DataFrame()
    f_lama, f_baru = Counter(), Counter()
    for d in sebelum:
        f_lama.update(set(d.split()))
    for d in sesudah:
        f_baru.update(set(d.split()))
    kata = {k for k in set(f_lama) | set(f_baru) if f_lama[k] + f_baru[k] >= min_total}
    baris = []
    for k in kata:
        laju_lama = 1000 * (f_lama[k] + 1) / (len(sebelum) + 1)
        laju_baru = 1000 * (f_baru[k] + 1) / (len(sesudah) + 1)
        baris.append({"kata": k, "sebelum": f_lama[k], "sesudah": f_baru[k],
                      "per_1000_sebelum": round(laju_lama, 1), "per_1000_sesudah": round(laju_baru, 1),
                      "rasio": round(laju_baru / laju_lama, 2)})
    if not baris:                 # tidak ada kata yang lolos min_total
        return pd.DataFrame()
    tab = pd.DataFrame(baris)
    # Pisahkan dulu menurut arah: tanpa ini, kalau kata yang lolos sedikit, kata yang sama
    # bisa muncul di daftar "Naik" sekaligus "Turun" (atau kata dengan rasio 1 ikut terpajang).
    n = max(n, 0)   # head(-n) mengembalikan hampir semua kata, bukan nol
    naik = tab[tab["rasio"] > 1].sort_values(["rasio", "kata"], ascending=[False, True]).head(n).assign(arah="Naik")
    turun = tab[tab["rasio"] < 1].sort_values(["rasio", "kata"]).head(n).assign(arah="Turun")
    return pd.concat([naik, turun], ignore_index=True)


# ----------------------------------------------------------------------------
# 4. Klaim baru: klaster terdekat dan hoaks serupa di arsip
# ----------------------------------------------------------------------------
def vektor_klaim(model: ModelTopik, klaim: list[str]):
    return model.vectorizer.transform([teks.bersihkan_judul(k) for k in klaim])


def prediksi_klaster(model: ModelTopik, klaim: list[str]) -> np.ndarray:
    """Topik terdekat untuk setiap klaim baru (judul bebas, boleh dengan awalan label)."""
    return model.prediksi(vektor_klaim(model, klaim))


def cari_mirip(model: ModelTopik, klaim: str, n: int = 10) -> tuple[np.ndarray, np.ndarray]:
    """
    Cosine similarity antara klaim dan semua judul arsip. Karena TF-IDF sudah L2-normal,
    cosine = perkalian titik. Mengembalikan (indeks baris, skor) terurut dari yang paling mirip.
    Judul dengan skor 0 (tidak berbagi satu kata pun dengan klaim) tidak ikut dikembalikan,
    jadi hasilnya bisa lebih sedikit dari n, atau kosong.
    """
    v = vektor_klaim(model, [klaim])
    skor = np.asarray((model.X @ v.T).todense()).ravel()
    # max(n, 0): n negatif lewat slicing [:n] justru mengembalikan hampir seluruh arsip.
    urut = np.argsort(-skor, kind="stable")[:max(n, 0)]   # stable: skor seri tetap urut sesuai arsip
    urut = urut[skor[urut] > 0]
    return urut, skor[urut]


def kata_dikenali(model: ModelTopik, klaim: str) -> list[str]:
    """Kata dari klaim (setelah dibersihkan dengan cara yang sama) yang ada di kosakata model."""
    kosakata = model.vectorizer.vocabulary_
    # Kata yang diulang di klaim ("vaksin ... vaksin") cukup ditampilkan sekali.
    return list(dict.fromkeys(t for t in teks.bersihkan_judul(klaim).split() if t in kosakata))


# ----------------------------------------------------------------------------
# 6. Pencarian teks dan sebutan
# ----------------------------------------------------------------------------
def cari_artikel(df: pd.DataFrame, kata: str, kolom: tuple[str, ...] = ("judul", "ringkasan")) -> pd.DataFrame:
    """Artikel yang memuat SEMUA kata (tidak peka huruf besar-kecil) di judul atau ringkasan.

    "vaksin chip" menemukan "Vaksin Covid Mengandung Chip Pelacak" walau kedua kata tidak berdampingan.
    Teks kosong mengembalikan semua artikel.
    """
    potongan = str(kata or "").lower().split()
    if not potongan:
        return df.copy()
    ada = [k for k in kolom if k in df.columns]
    if not ada:
        return df.iloc[0:0].copy()
    gabung = df[ada].fillna("").astype(str).agg(" ".join, axis=1).str.lower()
    topeng = pd.Series(True, index=df.index)
    for p in potongan:
        topeng &= gabung.str.contains(p, regex=False)
    return df[topeng].copy()


# Platform yang disebut di judul. Pola memakai batas kata supaya "wa" tidak cocok dengan "Jawa".
# "X" polos sengaja tidak dipakai (bentrok dengan "Hamengkubuwono X"); hanya "akun X"/"Twitter".
POLA_PLATFORM = {
    "WhatsApp": r"\b(?:whatsapp|wa)\b",
    "Facebook": r"\b(?:facebook|fb|messenger)\b",
    "TikTok": r"\btiktok\b",
    "Instagram": r"\b(?:instagram|ig)\b",
    "YouTube": r"\byoutube\b",
    "X / Twitter": r"\b(?:twitter|akun x)\b",
    "Telegram": r"\btelegram\b",
}


def platform_per_tahun(df: pd.DataFrame) -> pd.DataFrame:
    """Jumlah artikel per tahun yang menyebut tiap platform di judul (satu artikel bisa menyebut beberapa).

    Kolom: tahun, platform, artikel. Platform yang tidak pernah disebut tidak muncul.
    """
    kolom = ["tahun", "platform", "artikel"]
    if df.empty:
        return pd.DataFrame(columns=kolom)
    judul = df["judul"].fillna("").astype(str).str.lower()
    tahun = pd.to_datetime(df["tanggal"], errors="coerce").dt.year
    baris = []
    for nama, pola in POLA_PLATFORM.items():
        cocok = judul.str.contains(pola, regex=True)
        for th, n in tahun[cocok].dropna().astype(int).value_counts().items():
            baris.append({"tahun": int(th), "platform": nama, "artikel": int(n)})
    return pd.DataFrame(baris, columns=kolom).sort_values(["tahun", "platform"]).reset_index(drop=True)


# Tokoh publik yang namanya sering dicatut di judul hoaks. Pola memakai batas kata dan grup non-tangkap.
POLA_TOKOH = {
    "Joko Widodo": r"\b(?:jokowi|joko widodo)\b",
    "Prabowo Subianto": r"\bprabowo\b",
    "Anies Baswedan": r"\banies\b",
    "Gibran Rakabuming": r"\bgibran\b",
    "Ganjar Pranowo": r"\bganjar\b",
    "Megawati Soekarnoputri": r"\bmegawati\b",
    "Purbaya Yudhi Sadewa": r"\bpurbaya\b",
    "Mahfud MD": r"\bmahfud\b",
    "Basuki T. Purnama (Ahok)": r"\b(?:ahok|basuki tjahaja)\b",
    "Sri Mulyani": r"\bsri mulyani\b",
    "Puan Maharani": r"\bpuan\b",
    "Luhut B. Pandjaitan": r"\bluhut\b",
    "Susilo Bambang Yudhoyono": r"\b(?:sby|susilo bambang)\b",
    "Listyo Sigit (Kapolri)": r"\b(?:listyo sigit|kapolri)\b",
}


def tokoh_dicatut(df: pd.DataFrame, n: int | None = 10) -> pd.DataFrame:
    """Tokoh publik yang paling sering disebut di judul artikel cek fakta, dengan porsi terhadap semua artikel.

    Satu artikel dihitung sekali per tokoh. Tokoh yang tidak pernah disebut tidak ditampilkan.
    """
    kolom = ["tokoh", "artikel", "persen"]
    if df.empty:
        return pd.DataFrame(columns=kolom)
    judul = df["judul"].fillna("").astype(str).str.lower()
    baris = [{"tokoh": nama, "artikel": int(judul.str.contains(pola, regex=True).sum())} for nama, pola in POLA_TOKOH.items()]
    hasil = pd.DataFrame(baris, columns=["tokoh", "artikel"])
    hasil = hasil[hasil["artikel"] > 0]
    hasil["persen"] = (100 * hasil["artikel"] / len(df)).round(1)
    hasil = hasil.sort_values(["artikel", "tokoh"], ascending=[False, True], kind="mergesort").reset_index(drop=True)
    return hasil if n is None else hasil.head(max(n, 0))


def tren_tokoh(df: pd.DataFrame, tokoh: list[str]) -> pd.DataFrame:
    """Jumlah judul per bulan yang menyebut tiap tokoh (nama kunci dari ``POLA_TOKOH``), untuk dibandingkan.

    Bulan tanpa sebutan diisi 0 agar garisnya tidak putus. Nama yang tidak ada di ``POLA_TOKOH`` ditolak.
    """
    asing = [t for t in tokoh if t not in POLA_TOKOH]
    if asing:
        raise ValueError(f"Tokoh tidak dikenal: {', '.join(asing)}")
    if df.empty or df["bulan"].isna().all() or not tokoh:
        return pd.DataFrame()
    judul = df["judul"].fillna("").astype(str).str.lower()
    hasil = {t: df.loc[judul.str.contains(POLA_TOKOH[t], regex=True)].groupby("bulan").size() for t in tokoh}
    out = pd.DataFrame(hasil).reindex(columns=tokoh).fillna(0).astype(int)
    semua_bulan = pd.date_range(df["bulan"].min(), df["bulan"].max(), freq="MS")
    return out.reindex(semua_bulan, fill_value=0).rename_axis("bulan")


def kategori_naik_turun(df: pd.DataFrame, tahun_awal: int, tahun_akhir: int) -> pd.DataFrame:
    """Perubahan porsi tiap kategori (poin persen) antara dua tahun, diurutkan dari yang paling naik.

    Porsi dihitung terhadap jumlah artikel tahun itu, jadi tahun yang lebih ramai tidak membuat semua kategori
    tampak naik. Kategori yang hanya muncul di salah satu tahun tetap ikut dengan porsi 0 di tahun lainnya.
    """
    kolom = ["kategori", "porsi_awal", "porsi_akhir", "selisih"]
    if tahun_awal == tahun_akhir:
        raise ValueError("Pilih dua tahun yang berbeda.")
    a = df[df["tahun"] == tahun_awal]
    b = df[df["tahun"] == tahun_akhir]
    if a.empty or b.empty:
        return pd.DataFrame(columns=kolom)
    pa = a["kategori"].value_counts(normalize=True) * 100
    pb = b["kategori"].value_counts(normalize=True) * 100
    hasil = pd.DataFrame({"porsi_awal": pa, "porsi_akhir": pb}).fillna(0.0)
    hasil["selisih"] = hasil["porsi_akhir"] - hasil["porsi_awal"]
    hasil = hasil.round(1).rename_axis("kategori").reset_index()
    return hasil.sort_values(["selisih", "kategori"], ascending=[False, True], kind="mergesort").reset_index(drop=True)[kolom]


def temuan_cepat(df: pd.DataFrame) -> list[str]:
    """Beberapa kalimat ringkas tentang data yang sedang dipilih: kategori terbesar, porsi penipuan, dan tokoh teratas.

    Porsi penipuan dibandingkan antara tahun terakhir dan tahun sebelumnya bila keduanya ada.
    """
    if df.empty:
        return []
    temuan = []
    kat = df["kategori"].value_counts()
    kat = kat.reindex(sorted(kat.index, key=lambda k: (-kat[k], k)))
    if not kat.empty:
        temuan.append(f"Kategori terbanyak: **{kat.index[0]}** ({ribuan(kat.iloc[0])} artikel, {100 * kat.iloc[0] / len(df):.0f}%).")
    tahun = sorted(df["tahun"].dropna().astype(int).unique())
    if len(tahun) >= 2:
        porsi = {t: 100 * (df.loc[df["tahun"] == t, "label_kelompok"] == "Penipuan").mean() for t in tahun[-2:]}
        lama, baru = porsi[tahun[-2]], porsi[tahun[-1]]
        arah = "naik" if baru > lama else "turun" if baru < lama else "tetap"
        temuan.append(f"Porsi label Penipuan {arah}: {lama:.0f}% di {tahun[-2]} → {baru:.0f}% di {tahun[-1]}.")
    tokoh = tokoh_dicatut(df, n=1)
    if not tokoh.empty:
        temuan.append(f"Tokoh yang paling sering disebut di judul: **{tokoh.loc[0, 'tokoh']}** ({ribuan(tokoh.loc[0, 'artikel'])} artikel).")
    return temuan
