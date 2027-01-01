"""
app.py - Disinfo Radar
======================
Jalankan dengan:   streamlit run app.py

Alur besar file ini (baca dari atas ke bawah):
  1. Import library + konfigurasi halaman
  2. Muat arsip cek fakta Turnbackhoax (src/muat_data.py) dan siapkan kolom turunan
  3. Sidebar: rentang tahun, kategori, jumlah klaster, learning mode
  4. Bangun model TF-IDF + NMF (atau K-Means) pada data terpilih (src/analisis.py), di-cache
  5. Tampilkan: angka ringkasan -> tab Radar / Topic clusters / Keyword trends / Similarity check /
     Modus / Data & Sources / How it works

Setiap bagian diberi komentar "APA" dan "MENGAPA". Penjelasan istilah ada di docs/BELAJAR.md.
"""

from __future__ import annotations

from datetime import datetime, timedelta

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from wordcloud import WordCloud

from src import (
    aksesibel, analisis, cuplikan, dua_periode, ekspor_excel, glosarium, halaman_cetak, kamus_data, kesegaran,
    klasemen, konsentrasi, laporan, muat_data, mulai_cepat, paket_data, panduan, pencarian, penyaring, sitasi,
    tabel_silang, tautan, teks, tren_periode,
)
from src.angka_singkat import ribuan
from src.muat_data import URUTAN_LABEL, WARNA_LABEL, WARNA_UTAMA

# ----------------------------------------------------------------------------
# 0. KONFIGURASI HALAMAN
# ----------------------------------------------------------------------------
st.set_page_config(page_title="Disinfo Radar", page_icon="📡", layout="wide")

TEMPLATE = "plotly_dark"
PALET = ["#a78bfa", "#ff5c8a", "#ffb000", "#38bdf8", "#4ade80", "#f472b6", "#fb923c", "#2dd4bf",
         "#c084fc", "#facc15", "#60a5fa", "#f87171", "#a3e635", "#e879f9", "#22d3ee", "#fbbf24",
         "#818cf8", "#34d399", "#f9a8d4", "#94a3b8"]
DISCLAIMER = (
    "ℹ️ Seluruh data berasal dari **arsip publik** artikel cek fakta Turnbackhoax (Mafindo): judul, label, kategori, "
    "dan tanggal terbit yang memang ditampilkan di halaman daftar artikelnya. Aplikasi ini mengelompokkan dan "
    "menghitung, bukan memutuskan benar atau salah; penilaian tetap milik pemeriksa fakta. Proyek edukatif dan "
    "portofolio pribadi, tidak berafiliasi dengan Mafindo atau instansi mana pun."
)
WARNA_FORMAT = {"Video": "#ff5c8a", "Foto / gambar": "#ffb000", "Tautan / situs": "#38bdf8",
                "Pesan berantai": "#4ade80", "Teks / lainnya": "#8b93a7"}


def rapikan(fig: go.Figure, tinggi: int = 420) -> go.Figure:
    """Gaya seragam untuk semua grafik Plotly: latar gelap, grid tipis, legenda di atas."""
    fig.update_layout(
        template=TEMPLATE, height=tinggi,
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        margin=dict(l=10, r=20, t=95, b=10),
        title=dict(y=0.99, yanchor="top", x=0, xanchor="left", font=dict(size=15)),
        legend=dict(orientation="h", yanchor="bottom", y=1.0, xanchor="left", x=0, title=None),
        font=dict(family="system-ui, -apple-system, Segoe UI, sans-serif"),
    )
    fig.update_xaxes(showgrid=False, zeroline=False)
    fig.update_yaxes(gridcolor="#2a3242", zeroline=False)
    return fig


def tautan_judul(df: pd.DataFrame) -> pd.DataFrame:
    """Kolom tampilan standar untuk tabel artikel: tanggal, label, kategori, judul, URL."""
    return pd.DataFrame({
        "Tanggal": df["tanggal"].dt.strftime("%d/%m/%Y"),
        "Label": df["label_kelompok"],
        "Kategori": df["kategori"],
        "Judul": df["judul_bersih"],
        "URL": df["url"],
    })


KONFIG_TABEL = {"URL": st.column_config.LinkColumn("Artikel", display_text="buka ↗")}


# ----------------------------------------------------------------------------
# 1. MUAT DATA
# ----------------------------------------------------------------------------
@st.cache_data(show_spinner="Memuat semua berkas data…")
def muat_tabel_pencarian():
    """Semua berkas tabel di data/ sebagai teks, dimuat sekali untuk kotak 🔍 Cari di semua data."""
    return pencarian.muat_semua()


@st.cache_data(show_spinner="Memuat berkas data berwaktu…")
def muat_tabel_periode():
    """Berkas data yang punya kolom waktu, dimuat sekali untuk 📆 Bandingkan dua periode dan 📈 Tren per periode."""
    return dua_periode.muat_berkas_waktu()

@st.cache_data(show_spinner="Memuat berkas data berkategori…")
def muat_tabel_klasemen():
    """Berkas data yang punya kolom kategori, dimuat sekali untuk 🏆 Klasemen."""
    return klasemen.muat_berkas_kategori()


@st.cache_data(show_spinner="Memuat berkas data untuk disaring…")
def muat_tabel_penyaring():
    """Berkas data yang punya kolom yang bisa disaring, dimuat sekali untuk 🎛️ Saring tabel per kolom."""
    return penyaring.muat_berkas_tabel()

@st.cache_data(show_spinner="Memuat berkas data untuk tabel silang…")
def muat_tabel_silang():
    """Berkas data yang punya minimal dua sumbu kategori, dimuat sekali untuk 🧮 Tabel silang."""
    return tabel_silang.muat_berkas_silang()


@st.cache_data(show_spinner="Menyiapkan paket data…")
def muat_paket_data(tanda: tuple) -> tuple[list, bytes]:
    """Daftar isi + ZIP paket data; dihitung ulang hanya kalau ``paket_data.tanda_isi()`` berubah."""
    isi = paket_data.daftar_isi()
    return isi, paket_data.buat_zip(isi)


@st.cache_data(show_spinner="Memuat berkas data untuk dicetak…")
def muat_tabel_cetak(tanda: tuple) -> dict[str, pd.DataFrame]:
    """Semua berkas tabel di data/ untuk 🖨️ Halaman cetak; ``tanda`` berubah begitu isi foldernya berubah."""
    return ekspor_excel.muat_tabel_semua()


@st.cache_data(show_spinner="Menyusun halaman cetak…", max_entries=20)
def susun_halaman_cetak(tanda: tuple, berkas: str, kolom: tuple[str, ...], baris: int, tanggal) -> str:
    """HTML halaman cetak; disimpan supaya ringkasan kolomnya tidak dihitung ulang di setiap klik."""
    return halaman_cetak.buat_html(berkas, muat_tabel_cetak(tanda)[berkas], list(kolom), baris, tanggal)


@st.cache_data(show_spinner="Menyusun buku kerja Excel…")
def muat_ekspor_excel(tanda: tuple) -> tuple[list, bytes]:
    """Daftar isi + buku kerja Excel semua tabel; dihitung ulang hanya kalau ``paket_data.tanda_isi()`` berubah."""
    tabel = ekspor_excel.muat_tabel_semua()
    return ekspor_excel.daftar_isi(tabel), ekspor_excel.buat_excel(tabel)


@st.cache_data(show_spinner="Menyusun kamus data…")
def muat_kamus_data():
    """Ringkasan setiap kolom di semua berkas data, dibuat sekali untuk 📒 Kamus data."""
    return kamus_data.buat_kamus()


@st.cache_data(show_spinner="Membaca arsip cek fakta...")
def muat_arsip() -> pd.DataFrame:
    return muat_data.muat_arsip()


@st.cache_data(ttl=1800, show_spinner=False)
def ambil_rss(_waktu_kunci: str):
    """RSS Turnbackhoax (±10 artikel terakhir). Kunci waktu per 30 menit agar cache kedaluwarsa teratur."""
    return muat_data.ambil_rss()


@st.cache_resource(show_spinner="Melatih TF-IDF dan model topik...")
def bangun_model(ids: tuple[int, ...], dokumen: tuple[str, ...], k: int, metode: str) -> analisis.ModelTopik:
    """
    APA: TF-IDF + NMF (atau K-Means) pada judul yang sedang terpilih (filter tahun/kategori).
    MENGAPA di-cache dengan kunci (ids, k, metode): model hanya dilatih ulang bila filter, k, atau metode berubah.
    """
    return analisis.bangun_model(list(dokumen), k=k, metode=metode)


df_arsip = muat_arsip()
TANGGAL_SNAPSHOT = df_arsip["tanggal"].max()

# ----------------------------------------------------------------------------
# 2. SIDEBAR
# ----------------------------------------------------------------------------
with st.sidebar:
    # APA: nilai awal filter bisa datang dari URL, dibaca sekali per sesi. MENGAPA: tautan yang dibagikan
    # membuka tampilan yang sama, dan URL rusak cukup diabaikan.
    if "params_awal" not in st.session_state:
        st.session_state.params_awal = st.query_params.to_dict()
    params_url = st.session_state.params_awal

    st.title("📡 Disinfo Radar")
    st.caption("Pola hoaks Indonesia dari ribuan artikel cek fakta, dikelompokkan otomatis dengan NLP.")

    st.subheader("Filter")
    thn_min, thn_maks = int(df_arsip["tahun"].min()), int(df_arsip["tahun"].max())
    if thn_min < thn_maks:
        rentang = st.slider("Rentang tahun", thn_min, thn_maks, tautan.baca_rentang(
            params_url, "tahun", thn_min, thn_maks, (max(thn_min, thn_maks - 6), thn_maks)))
    else:
        rentang = (thn_min, thn_maks)
    semua_kategori = df_arsip["kategori"].value_counts().index.tolist()
    kategori_pilih = st.multiselect("Kategori", semua_kategori,
                                    default=tautan.baca_daftar(params_url, "kategori", semua_kategori, semua_kategori),
                                    help="Kategori yang diberikan Turnbackhoax pada setiap artikel.")

    st.subheader("Model")
    k_klaster = st.slider("Jumlah topik", 4, 24, tautan.baca_angka(params_url, "topik", 4, 24, 12),
                          help="Terlalu kecil: topik bercampur. Terlalu besar: topik terpecah-pecah. 10-14 biasanya pas.")
    metode = st.radio("Metode", analisis.METODE, horizontal=True,
                      index=analisis.METODE.index(tautan.baca_pilihan(params_url, "metode", analisis.METODE, analisis.METODE[0])),
                      help="NMF: setiap judul diberi bobot untuk semua topik, diambil yang terbesar; hasilnya seimbang. "
                           "K-Means: klasterisasi klasik; pada judul pendek cenderung membuat satu klaster 'sisa' yang besar.")

    # APA: filter aktif ditulis ke URL. MENGAPA: alamat halaman bisa disalin untuk membagikan tampilan ini;
    # nilai bawaan tidak ditulis supaya tautan tetap pendek.
    nilai_url = {"tahun": rentang, "kategori": kategori_pilih, "topik": k_klaster, "metode": metode}
    bawaan_url = {"tahun": (max(thn_min, thn_maks - 6), thn_maks), "kategori": semua_kategori, "topik": 12,
                  "metode": analisis.METODE[0]}
    tautan.terapkan(st.query_params, tautan.buat_params(nilai_url, bawaan_url), list(bawaan_url))
    st.caption("🔗 Filter tersimpan di alamat halaman. Salin URL untuk membagikan tampilan ini.")

    mode_belajar = st.toggle("🎓 Learning mode", value=False, help="Tampilkan rumus dan potongan kode di setiap bagian.")
    st.caption(f"Arsip: {ribuan(len(df_arsip))} artikel, {df_arsip['tanggal'].min():%d %b %Y} – {TANGGAL_SNAPSHOT:%d %b %Y}. "
               "Perbarui dengan `python scripts/kumpulkan_data.py`.")

df = df_arsip[(df_arsip["tahun"].between(*rentang)) & (df_arsip["kategori"].isin(kategori_pilih))].reset_index(drop=True)
if len(df) < 50:
    st.warning("Data terpilih terlalu sedikit untuk dikelompokkan (minimal 50 artikel). Longgarkan filter di sidebar.")
    st.stop()

model = bangun_model(tuple(df["id"]), tuple(df["teks_tfidf"]), k_klaster, metode)
df["klaster"] = model.label
df["topik"] = df["klaster"].map(model.nama)
ringkas = analisis.ringkasan_klaster(df, model)
URUTAN_TOPIK = ringkas["nama"].tolist()
WARNA_TOPIK = {nama: PALET[i % len(PALET)] for i, nama in enumerate(URUTAN_TOPIK)}

# ----------------------------------------------------------------------------
# 3. HEADER + ANGKA RINGKASAN
# ----------------------------------------------------------------------------
st.title("📡 Disinfo Radar")
st.markdown(
    "**Setiap hoaks meninggalkan pola.** Aplikasi ini membaca judul ribuan artikel cek fakta Turnbackhoax, "
    "mengelompokkannya menjadi topik dengan TF-IDF + NMF, lalu menunjukkan topik mana yang naik, kata apa yang "
    "sedang ramai, dan hoaks lama mana yang paling mirip dengan klaim baru."
)

akhir = df["tanggal"].max()
bln_ini = df[df["tanggal"] > akhir - timedelta(days=30)]
bln_lalu = df[(df["tanggal"] <= akhir - timedelta(days=30)) & (df["tanggal"] > akhir - timedelta(days=60))]
porsi_penipuan = 100 * (df["label_kelompok"] == "Penipuan").mean()
porsi_penipuan_12 = 100 * (df[df["tanggal"] > akhir - timedelta(days=365)]["label_kelompok"] == "Penipuan").mean()
kat_top = df[df["kategori"] != "Lainnya"]["kategori"].value_counts()
if kat_top.empty:
    kat_top = df["kategori"].value_counts()

m1, m2, m3, m4, m5 = st.columns(5)
m1.metric("Artikel cek fakta", ribuan(len(df)), help="Jumlah artikel dalam filter yang dipilih.")
m2.metric("30 hari terakhir", ribuan(len(bln_ini)), delta=f"{len(bln_ini) - len(bln_lalu):+d} vs 30 hari sebelumnya",
          help=f"Dihitung dari artikel terakhir di arsip ({akhir:%d %b %Y}).")
m3.metric("Topik terbesar", URUTAN_TOPIK[0].split(" · ")[0], f"{ringkas.iloc[0]['persen']}% artikel · {URUTAN_TOPIK[0]}",
          delta_color="off", help=f"Klaster terbesar: {URUTAN_TOPIK[0]} ({ribuan(ringkas.iloc[0]['jumlah'])} artikel).")
m4.metric("Kategori teratas", kat_top.index[0], f"{100 * kat_top.iloc[0] / len(df):.0f}% artikel", delta_color="off",
          help="Kategori resmi Turnbackhoax; artikel tanpa kategori ('Lainnya') tidak dihitung di sini.")
m5.metric("Porsi penipuan (scam)", f"{porsi_penipuan_12:.0f}%", f"{porsi_penipuan_12 - porsi_penipuan:+.0f} poin vs rata-rata",
          help="Artikel berlabel [PENIPUAN] dalam 12 bulan terakhir dibanding rata-rata seluruh rentang.")

# APA: tanggal terakhir tiap dataset + umurnya, ringkasannya tampil di sidebar.
# MENGAPA: pembaca langsung tahu seberapa baru data yang dilihat, dan pipeline pembaruan
# yang macet cepat terlihat.
KESEGARAN = [
    kesegaran.ringkas_dataset("Arsip cek fakta Turnbackhoax", df_arsip["tanggal"], "mingguan"),
]
st.sidebar.caption(kesegaran.teks_lencana(KESEGARAN[0]))
tampil_tips = st.sidebar.toggle("💡 Tips per tab", value=True,
                                 help="Satu tips singkat di atas setiap tab, berganti setiap hari.")


def tampilkan_tip(label: str) -> None:
    """Satu tips singkat di atas tab, berganti setiap hari (lihat src/panduan.py)."""
    tip = panduan.tip_hari_ini(label) if tampil_tips else None
    if tip:
        st.caption(panduan.teks_tip(tip))


LABEL_TAB = ["📡 Radar", "🧩 Topic clusters", "📈 Keyword trends", "🔍 Similarity check", "🎭 Modus",
             "📋 Data & Sources", "🧭 How it works"]
# APA: tiga langkah pertama untuk pengunjung baru (lihat src/mulai_cepat.py). MENGAPA: aplikasi ini punya
# banyak tab; pengunjung yang baru datang langsung tahu harus mulai dari mana.
with st.expander(mulai_cepat.JUDUL, expanded=False):
    st.markdown(mulai_cepat.teks_mulai(LABEL_TAB))
tab_radar, tab_topik, tab_kata, tab_cek, tab_modus, tab_data, tab_cara = st.tabs(LABEL_TAB)

# ---------------------------------------------------------------- 4a. RADAR
with tab_radar:
    tampilkan_tip(LABEL_TAB[0])
    temuan = analisis.temuan_cepat(df)
    if temuan:
        st.markdown("**Temuan cepat:**\n" + "\n".join(f"- {k}" for k in temuan))
    c1, c2 = st.columns([3, 2])
    with c1:
        tren_label = analisis.tren_bulanan(df, "label_kelompok")
        urut = [l for l in URUTAN_LABEL if l in tren_label.columns]
        fig = px.bar(tren_label.reset_index().melt("bulan", var_name="Label", value_name="Artikel"),
                     x="bulan", y="Artikel", color="Label", color_discrete_map=WARNA_LABEL, category_orders={"Label": urut},
                     title="Artikel cek fakta per bulan, menurut label")
        fig.update_layout(bargap=0.15, xaxis_title=None)
        aksesibel.tampilkan_grafik(st, "g1", rapikan(fig, 400), width="stretch")
    with c2:
        tren_topik = analisis.tren_bulanan(df, "topik")
        porsi = tren_topik.div(tren_topik.sum(axis=1).replace(0, 1), axis=0)
        # tiga topik dengan pertumbuhan porsi terbesar: rata-rata 6 bulan terakhir vs 6 bulan sebelumnya
        if len(porsi) >= 12:
            naik = (porsi.tail(6).mean() - porsi.iloc[-12:-6].mean()).sort_values(ascending=False)
        else:
            naik = porsi.mean().sort_values(ascending=False)
        naik = naik[naik > 0]
        tabel_naik = pd.DataFrame({"Topik": naik.index[:6], "Perubahan porsi": naik.values[:6] * 100})
        fig = px.bar(tabel_naik, x="Perubahan porsi", y="Topik", orientation="h", color="Topik", color_discrete_map=WARNA_TOPIK,
                     title="Topik yang porsinya paling naik (6 bulan terakhir vs 6 bulan sebelumnya)",
                     text=tabel_naik["Perubahan porsi"].map(lambda v: f"{v:+.1f}"))
        fig.update_layout(yaxis=dict(autorange="reversed", title=None, tickfont=dict(size=11)), xaxis_title="poin persen", showlegend=False,
                          xaxis=dict(range=[0, max(1.0, tabel_naik["Perubahan porsi"].max() * 1.25)]))
        fig.update_traces(textposition="outside", cliponaxis=False)
        aksesibel.tampilkan_grafik(st, "g2", rapikan(fig, 400), width="stretch")

    st.subheader("Kata yang paling sering muncul")
    jendela = st.radio("Periode word cloud", ["12 bulan terakhir", "Seluruh rentang terpilih"], horizontal=True)
    df_wc = df[df["tanggal"] > akhir - timedelta(days=365)] if jendela.startswith("12") else df
    frek = analisis.frekuensi_kata(df_wc["teks_tfidf"], n=150)
    c1, c2 = st.columns([3, 2])
    with c1:
        if frek:
            wc = WordCloud(width=1100, height=520, background_color="#0b0f17", colormap="cool", max_words=150,
                           prefer_horizontal=0.9, random_state=7).generate_from_frequencies(frek)
            st.image(wc.to_array(), width="stretch",
                     caption=f"Word cloud {ribuan(len(df_wc))} judul ({jendela.lower()}); ukuran = jumlah judul yang memuat kata itu.")
    with c2:
        top = pd.DataFrame(list(frek.items())[:20], columns=["Kata", "Judul"])
        fig = px.bar(top, x="Judul", y="Kata", orientation="h", color_discrete_sequence=[WARNA_UTAMA], title="20 kata teratas")
        fig.update_layout(yaxis=dict(autorange="reversed", title=None), showlegend=False)
        aksesibel.tampilkan_grafik(st, "g3", rapikan(fig, 520), width="stretch")

    st.subheader("Nama siapa yang paling sering dicatut?")
    tokoh = analisis.tokoh_dicatut(df_wc, n=10)
    if tokoh.empty:
        st.caption("Tidak ada tokoh dari daftar yang disebut di periode ini.")
    else:
        fig = px.bar(tokoh, x="artikel", y="tokoh", orientation="h", color_discrete_sequence=[WARNA_UTAMA],
                     text=tokoh["persen"].map(lambda v: f"{v:.1f}%"),
                     title=f"Tokoh publik yang disebut di judul ({jendela.lower()})")
        fig.update_layout(yaxis=dict(autorange="reversed", title=None), xaxis_title="artikel", showlegend=False)
        fig.update_traces(textposition="outside", cliponaxis=False)
        aksesibel.tampilkan_grafik(st, "g4", rapikan(fig, 380), width="stretch")
        st.caption("Disebut di judul cek fakta bukan berarti tokoh itu menyebar hoaks; sering justru namanya yang dicatut "
                   "(foto/video palsu, kutipan karangan, akun penipuan atas namanya).")
        pilih_tokoh = st.multiselect("Bandingkan tokoh dari waktu ke waktu", list(analisis.POLA_TOKOH),
                                     default=list(tokoh["tokoh"].head(2)), max_selections=4, key="banding_tokoh")
        if pilih_tokoh:
            tt = analisis.tren_tokoh(df, pilih_tokoh)
            if not tt.empty:
                fig = px.line(tt.reset_index().melt("bulan", var_name="Tokoh", value_name="Artikel"),
                              x="bulan", y="Artikel", color="Tokoh", title="Sebutan di judul cek fakta per bulan")
                fig.update_layout(xaxis_title=None)
                aksesibel.tampilkan_grafik(st, "g5", rapikan(fig, 340), width="stretch")

    st.subheader("🔴 Terbaru dari Turnbackhoax (RSS live)")
    kunci_waktu = datetime.utcnow().strftime("%Y-%m-%d %H:") + str(datetime.utcnow().minute // 30)
    rss = ambil_rss(kunci_waktu)
    if rss.sumber == "live" and not rss.data.empty:
        baru = rss.data.copy()
        baru["Topik terdekat"] = [model.nama_topik(k) for k in analisis.prediksi_klaster(model, baru["judul"].tolist())]
        baru["Sudah di arsip"] = baru["id"].isin(df_arsip["id"]).map({True: "ya", False: "belum"})
        tampil = pd.DataFrame({
            "Tanggal": baru["tanggal"].dt.strftime("%d/%m/%Y"),
            "Judul": baru["judul"],
            "Topik terdekat": baru["Topik terdekat"],
            "Sudah di arsip": baru["Sudah di arsip"],
            "URL": baru["url"],
        })
        st.dataframe(tampil, hide_index=True, width="stretch", column_config=KONFIG_TABEL)
        st.caption("Setiap judul baru langsung dipetakan ke klaster terdekat oleh model yang sama. Sumber: turnbackhoax.id/feed, diperbarui tiap 30 menit.")
    else:
        st.info(f"RSS Turnbackhoax tidak terjangkau saat ini ({rss.pesan or 'tanpa pesan'}). Arsip tetap tersedia.")

    if mode_belajar:
        with st.expander("🎓 Dari judul mentah ke angka"):
            st.markdown(
                """
Setiap judul melewati `src/teks.py` sebelum dihitung:

```python
"[SALAH] Video Prabowo Umumkan Pertalite Naik Jadi Rp13.000"
 -> buang_label()  -> "Video Prabowo Umumkan Pertalite Naik Jadi Rp13.000"
 -> normalisasi()  -> "video prabowo umumkan pertalite naik jadi rp"
 -> tokenisasi()   -> ["prabowo", "umumkan", "pertalite"]      # stopword umum + domain dibuang
```

- **Stopword umum**: kata fungsi (yang, dan, akan, ...). **Stopword domain**: kata yang ada di hampir semua judul
  cek fakta (hoaks, video, foto, akun, beredar, faktanya) sehingga tidak membedakan topik.
- **Tanpa stemming**: pemotong imbuhan tanpa kamus merusak nama dan istilah (pemilu, menteri). Lihat Latihan 6.
- Grafik batang per bulan hanya `groupby(bulan, label).size()`; word cloud memakai jumlah **judul** yang memuat kata,
  bukan jumlah kemunculan, agar satu judul yang mengulang kata tidak mendominasi.
"""
            )

# ---------------------------------------------------------------- 4b. TOPIC CLUSTERS
with tab_topik:
    tampilkan_tip(LABEL_TAB[1])
    st.caption(f"{metode} mengelompokkan {ribuan(len(df))} judul menjadi {k_klaster} topik berdasarkan vektor TF-IDF. "
               "Nama topik = tiga kata berbobot terbesar di komponennya. Ganti metode atau jumlah topik di sidebar.")
    c1, c2 = st.columns([3, 2])
    with c1:
        fig = px.bar(ringkas, x="jumlah", y="nama", orientation="h", color="nama", color_discrete_map=WARNA_TOPIK,
                     title="Ukuran setiap topik", text="persen", hover_data={"kata_kunci": True, "kategori_dominan": True, "tahun_puncak": True})
        fig.update_traces(texttemplate="%{text}%", textposition="outside", cliponaxis=False)
        fig.update_layout(yaxis=dict(autorange="reversed", title=None), xaxis_title="artikel", showlegend=False)
        aksesibel.tampilkan_grafik(st, "g6", rapikan(fig, 30 * k_klaster + 150), width="stretch")
    with c2:
        tahunan = df.pivot_table(index="tahun", columns="topik", values="id", aggfunc="count", fill_value=0)
        porsi_thn = tahunan.div(tahunan.sum(axis=1), axis=0) * 100
        fig = px.area(porsi_thn.reset_index().melt("tahun", var_name="Topik", value_name="Porsi"),
                      x="tahun", y="Porsi", color="Topik", color_discrete_map=WARNA_TOPIK, category_orders={"Topik": URUTAN_TOPIK},
                      title="Porsi topik per tahun (%)")
        fig.update_layout(xaxis=dict(dtick=1, title=None), yaxis_title="% artikel", showlegend=False)
        aksesibel.tampilkan_grafik(st, "g7", rapikan(fig, 30 * k_klaster + 150), width="stretch")
        st.caption("Warna mengikuti grafik di kiri. Arahkan kursor untuk nama topik.")

    st.dataframe(
        ringkas[["nama", "jumlah", "persen", "kategori_dominan", "tahun_puncak", "label_salah_persen", "kata_kunci"]].rename(columns={
            "nama": "Topik", "jumlah": "Artikel", "persen": "%", "kategori_dominan": "Kategori dominan",
            "tahun_puncak": "Tahun puncak", "label_salah_persen": "% label Salah", "kata_kunci": "Kata kunci (bobot tertinggi)"}),
        hide_index=True, width="stretch",
        column_config={"%": st.column_config.NumberColumn(format="%.1f"), "% label Salah": st.column_config.NumberColumn(format="%.0f")},
    )

    st.subheader("Telusuri satu topik")
    topik_pilih = st.selectbox("Topik", URUTAN_TOPIK)
    id_klaster = int(ringkas.loc[ringkas["nama"] == topik_pilih, "klaster"].iloc[0])
    sub = df[df["klaster"] == id_klaster]
    c1, c2 = st.columns([2, 3])
    with c1:
        kk = pd.DataFrame(model.kata_kunci[id_klaster], columns=["Kata", "Bobot"])
        fig = px.bar(kk, x="Bobot", y="Kata", orientation="h", color_discrete_sequence=[WARNA_TOPIK[topik_pilih]],
                     title="Kata kunci topik (bobot komponen)")
        fig.update_layout(yaxis=dict(autorange="reversed", title=None), showlegend=False)
        aksesibel.tampilkan_grafik(st, "g8", rapikan(fig, 380), width="stretch")
        per_bulan = sub.groupby("bulan").size().rename("Artikel").reset_index()
        fig = px.line(per_bulan, x="bulan", y="Artikel", title=f"Artikel per bulan: {topik_pilih}", color_discrete_sequence=[WARNA_TOPIK[topik_pilih]])
        fig.update_layout(xaxis_title=None)
        aksesibel.tampilkan_grafik(st, "g9", rapikan(fig, 300), width="stretch")
    with c2:
        st.markdown(f"**{ribuan(len(sub))} artikel**, {sub['tanggal'].min():%b %Y} – {sub['tanggal'].max():%b %Y}. Contoh terbaru:")
        st.dataframe(tautan_judul(sub.head(40)), hide_index=True, width="stretch", height=640, column_config=KONFIG_TABEL)

    if mode_belajar:
        with st.expander("🎓 TF-IDF, NMF, dan K-Means dalam lima menit"):
            st.markdown(
                r"""
**TF-IDF** memberi bobot setiap kata di setiap judul:

$$\text{tfidf}(k, d) = \underbrace{(1 + \log \text{tf}_{k,d})}_{\text{sering di judul ini}} \times \underbrace{\log\frac{1 + N}{1 + \text{df}_k} + 1}_{\text{jarang di judul lain}}$$

`tf` = berapa kali kata *k* muncul di judul *d*; `df` = berapa judul yang memuat kata *k*; *N* = jumlah judul.
Kata seperti "prabowo" mendapat bobot besar di judul yang memuatnya karena jarang di judul lain; kata yang muncul
di separuh judul dibuang (`max_df=0.5`). Setiap vektor judul dinormalisasi ke panjang 1.

```python
vec = TfidfVectorizer(tokenizer=str.split, ngram_range=(1, 2), min_df=3, max_df=0.5, sublinear_tf=True)
X = vec.fit_transform(judul_bersih)          # matriks jarang: judul x (kata + pasangan kata)
```

**NMF** (Non-negative Matrix Factorization, metode bawaan) memecah matriks TF-IDF menjadi dua matriks kecil
yang semuanya non-negatif:

$$X_{(\text{judul} \times \text{kata})} \approx W_{(\text{judul} \times \text{topik})} \cdot H_{(\text{topik} \times \text{kata})}$$

Baris *H* adalah topik: kata dengan bobot terbesar di baris itu menjadi nama topik. Baris *W* adalah "resep"
setiap judul: seberapa banyak ia mengandung tiap topik. Aplikasi mengambil topik dengan bobot terbesar
(`W.argmax(axis=1)`) sebagai label judul.

```python
nmf = NMF(n_components=k, init="nndsvda", random_state=42).fit(X)
W = nmf.transform(X)              # judul x topik
label = W.argmax(axis=1)          # topik dominan per judul
kata_kunci = nmf.components_      # H: topik x kata
```

**K-Means** (pilihan kedua di sidebar) mencari *k* titik pusat yang meminimalkan jarak kuadrat setiap judul ke
pusat terdekatnya: pilih *k* pusat awal (k-means++), tempelkan setiap judul ke pusat terdekat, geser pusat ke
rata-rata anggotanya, ulangi sampai tidak berubah. Karena vektor berpanjang 1, jarak Euclid setara dengan
*cosine similarity*; nama klaster diambil dari koordinat pusat terbesar.

Mengapa NMF menjadi bawaan? Coba ganti ke K-Means di sidebar dan lihat ukuran klasternya: pada judul pendek,
K-Means biasanya menumpuk 60-70% judul di satu klaster "keranjang sisa" karena memaksa setiap judul masuk tepat
satu klaster berdasarkan jarak. NMF memberi bobot campuran, sehingga judul yang menyinggung dua topik tetap
terwakili dan ukuran topik jauh lebih seimbang. Latihan 7 memperbaiki K-Means dengan LSA (TruncatedSVD).
"""
            )

# ---------------------------------------------------------------- 4c. KEYWORD TRENDS
with tab_kata:
    tampilkan_tip(LABEL_TAB[2])
    st.caption("Berapa judul per bulan yang memuat kata tertentu. Kata dicocokkan utuh pada teks yang sudah dibersihkan.")
    frek_semua = analisis.frekuensi_kata(df["teks_tfidf"], n=400)
    bawaan = [k for k in ["vaksin", "gempa", "prabowo", "jokowi", "bansos", "pemilu", "china", "israel"] if k in frek_semua][:6]
    c1, c2 = st.columns([3, 1])
    kata_pilih = c1.multiselect("Kata yang diikuti", list(frek_semua.keys()), default=bawaan)
    kata_bebas = c2.text_input("Tambah kata lain", placeholder="misal: megathrust")
    if kata_bebas.strip():
        kata_pilih = kata_pilih + [k.strip() for k in kata_bebas.split(",") if k.strip()]
    halus = st.toggle("Haluskan (rata-rata bergerak 3 bulan)", value=True)
    if kata_pilih:
        tk = analisis.tren_kata(df, kata_pilih)
        if halus and len(tk) >= 3:
            tk = tk.rolling(3, min_periods=1).mean()
        fig = px.line(tk.reset_index().melt("bulan", var_name="Kata", value_name="Judul per bulan"),
                      x="bulan", y="Judul per bulan", color="Kata", color_discrete_sequence=PALET, title="Tren kata per bulan")
        fig.update_layout(xaxis_title=None)
        aksesibel.tampilkan_grafik(st, "g10", rapikan(fig, 440), width="stretch")
    else:
        st.info("Pilih minimal satu kata.")

    st.subheader("Kata yang naik dan turun")
    bulan_batas = st.slider("Bandingkan N bulan terakhir dengan periode sebelumnya", 3, 36, 12)
    batas = (akhir - pd.DateOffset(months=bulan_batas)).normalize()
    nt = analisis.kata_naik_turun(df, batas, min_total=8, n=15)
    if nt.empty:
        st.info("Rentang terlalu pendek untuk dibandingkan.")
    else:
        c1, c2 = st.columns(2)
        for kolom, arah, warna, judul in [(c1, "Naik", "#4ade80", f"📈 Makin ramai sejak {batas:%b %Y}"),
                                          (c2, "Turun", "#ff5c8a", f"📉 Mereda sejak {batas:%b %Y}")]:
            sub_nt = nt[nt["arah"] == arah].copy()
            sub_nt["label"] = sub_nt.apply(lambda r: f"{r['per_1000_sebelum']:.0f} → {r['per_1000_sesudah']:.0f} per 1.000 judul", axis=1)
            fig = px.bar(sub_nt, x="rasio", y="kata", orientation="h", color_discrete_sequence=[warna], title=judul,
                         text="label", hover_data={"sebelum": True, "sesudah": True})
            fig.update_traces(textposition="outside", cliponaxis=False)
            fig.update_layout(yaxis=dict(autorange="reversed", title=None), xaxis_title="rasio laju sesudah / sebelum",
                              showlegend=False, xaxis_type="log")
            aksesibel.tampilkan_grafik(kolom, f"g11_{arah}", rapikan(fig, 520), width="stretch")

    if mode_belajar:
        with st.expander("🎓 Cara mengukur kata yang 'naik'"):
            st.markdown(
                r"""
Jumlah mentah menyesatkan karena jumlah artikel per bulan berubah (2020 jauh lebih ramai dari 2017). Yang
dibandingkan adalah **laju per 1.000 judul** sebelum dan sesudah tanggal batas, dengan pemulusan Laplace (+1)
supaya kata yang baru muncul tidak dibagi nol:

$$\text{rasio} = \frac{(f_{\text{sesudah}} + 1)/(N_{\text{sesudah}} + 1)}{(f_{\text{sebelum}} + 1)/(N_{\text{sebelum}} + 1)}$$

Hanya kata dengan total ≥ 8 kemunculan yang ikut, agar nama langka yang muncul tiga kali tidak tampil sebagai
"naik 300%". Sumbu x memakai skala log supaya kenaikan 10x dan penurunan 10x terlihat simetris.
`analisis.kata_naik_turun` berisi seluruh perhitungannya (sekitar 25 baris pandas + Counter).
"""
            )

# ---------------------------------------------------------------- 4d. SIMILARITY CHECK
with tab_cek:
    tampilkan_tip(LABEL_TAB[3])
    st.markdown(
        "Tempel sebuah klaim atau judul berita yang mencurigakan. Aplikasi mencari artikel cek fakta yang **paling mirip** "
        "di arsip dan menunjukkan topik terdekatnya. **Ini bukan vonis benar/salah**: hoaks sering lahir kembali dengan kata "
        "yang sama, dan daftar ini membantu menemukan pemeriksaan yang sudah pernah dilakukan."
    )
    contoh = ["Pemerintah akan menghapus BPJS Kesehatan dan menggantinya dengan klinik koperasi desa",
              "BMKG memprediksi gempa megathrust magnitudo 9 akan terjadi minggu depan",
              "Vaksin baru mengandung chip yang bisa melacak lokasi penerimanya",
              "Pendaftaran bantuan sosial Rp2 juta lewat tautan WhatsApp"]
    klaim = st.text_area("Klaim yang ingin dicek", value=contoh[0], height=90)
    c1, c2 = st.columns([1, 3])
    n_mirip = c1.slider("Jumlah hasil", 5, 30, 10)
    if c2.button("Gunakan contoh acak"):
        import random
        klaim = random.choice(contoh)
        st.rerun()
    if klaim.strip():
        idx, skor = analisis.cari_mirip(model, klaim, n=n_mirip)
        k_pred = int(analisis.prediksi_klaster(model, [klaim])[0])
        dikenal = analisis.kata_dikenali(model, klaim)
        st.markdown(f"**Topik terdekat:** `{model.nama_topik(k_pred)}` &nbsp;·&nbsp; kata yang dikenali model: "
                    + (", ".join(f"`{t}`" for t in dikenal) if dikenal else "*(tidak ada, jadi topiknya cuma tebakan)*"))
        hasil = df.loc[idx].copy()
        hasil["Kemiripan"] = skor
        if hasil.empty:
            st.warning("Tidak ada judul di arsip yang berbagi kata dengan klaim ini. Coba kata yang lebih umum.")
        else:
            tampil = tautan_judul(hasil)
            tampil.insert(0, "Kemiripan", hasil["Kemiripan"].values)
            tampil.insert(4, "Topik", hasil["topik"].values)
            st.dataframe(tampil, hide_index=True, width="stretch",
                         column_config={**KONFIG_TABEL, "Kemiripan": st.column_config.ProgressColumn(format="%.2f", min_value=0, max_value=1)})
            tertinggi = hasil.iloc[0]
            st.caption(f"Paling mirip: \"{tertinggi['judul_bersih']}\" ({tertinggi['tanggal']:%d %b %Y}, label {tertinggi['label_kelompok']}), "
                       f"cosine similarity {tertinggi['Kemiripan']:.2f}. Nilai 1 berarti kata-katanya identik.")

    if mode_belajar:
        with st.expander("🎓 Cosine similarity: kenapa cukup perkalian titik"):
            st.markdown(
                r"""
Klaim baru diubah ke vektor TF-IDF dengan kosakata model yang **sama** (`vectorizer.transform`), lalu dibandingkan
dengan semua judul arsip:

$$\cos(\theta) = \frac{\vec a \cdot \vec b}{\lVert \vec a \rVert \, \lVert \vec b \rVert}$$

Karena TfidfVectorizer menormalkan setiap vektor ke panjang 1, penyebutnya 1 dan cosine = perkalian titik.
Satu operasi matriks jarang `X @ v.T` menghasilkan skor untuk seluruh arsip sekaligus:

```python
v = model.vectorizer.transform([teks.bersihkan_judul(klaim)])
skor = (model.X @ v.T).toarray().ravel()      # satu angka per judul arsip
urut = np.argsort(skor)[::-1][:n]
```

Kata yang tidak ada di kosakata (nama baru, salah ketik) diabaikan; itulah sebabnya daftar "kata yang dikenali
model" ditampilkan. Pendekatan ini hanya mengukur kesamaan **kata**, bukan makna: "harga BBM naik" dan "BBM makin
mahal" dianggap berbeda. Latihan 8 mengganti TF-IDF dengan *sentence embedding* untuk menangkap sinonim.
"""
            )

# ---------------------------------------------------------------- 4e. MODUS
with tab_modus:
    tampilkan_tip(LABEL_TAB[4])
    st.caption("Bagaimana bentuk hoaks berubah: label pemeriksa fakta, format unggahan yang disebut di judul, dan kategori per tahun.")
    c1, c2 = st.columns(2)
    with c1:
        thn_label = df.pivot_table(index="tahun", columns="label_kelompok", values="id", aggfunc="count", fill_value=0)
        thn_label = thn_label.div(thn_label.sum(axis=1), axis=0) * 100
        urut = [l for l in URUTAN_LABEL if l in thn_label.columns]
        fig = px.bar(thn_label[urut].reset_index().melt("tahun", var_name="Label", value_name="Porsi"),
                     x="tahun", y="Porsi", color="Label", color_discrete_map=WARNA_LABEL, category_orders={"Label": urut},
                     title="Porsi label per tahun (%)")
        fig.update_layout(xaxis=dict(dtick=1, title=None), yaxis_title="% artikel", bargap=0.2)
        aksesibel.tampilkan_grafik(st, "g12", rapikan(fig, 400), width="stretch")
    with c2:
        thn_fmt = df.pivot_table(index="tahun", columns="format", values="id", aggfunc="count", fill_value=0)
        thn_fmt = thn_fmt.div(thn_fmt.sum(axis=1), axis=0) * 100
        urut_f = [f for f in WARNA_FORMAT if f in thn_fmt.columns]
        fig = px.bar(thn_fmt[urut_f].reset_index().melt("tahun", var_name="Format", value_name="Porsi"),
                     x="tahun", y="Porsi", color="Format", color_discrete_map=WARNA_FORMAT, category_orders={"Format": urut_f},
                     title="Format unggahan yang disebut di judul, per tahun (%)")
        fig.update_layout(xaxis=dict(dtick=1, title=None), yaxis_title="% artikel", bargap=0.2)
        aksesibel.tampilkan_grafik(st, "g13", rapikan(fig, 400), width="stretch")

    plat = analisis.platform_per_tahun(df)
    if not plat.empty:
        fig = px.line(plat, x="tahun", y="artikel", color="platform", markers=True,
                      title="Platform yang disebut di judul, per tahun")
        fig.update_layout(xaxis=dict(dtick=1, title=None), yaxis_title="artikel", legend_title=None)
        aksesibel.tampilkan_grafik(st, "g14", rapikan(fig, 360), width="stretch")
        st.caption("Dari kata di judul (WhatsApp/WA, Facebook/FB, TikTok, ...). Banyak hoaks tidak menyebut platformnya, "
                   "jadi angka ini batas bawah.")

    thn_kat = df.pivot_table(index="kategori", columns="tahun", values="id", aggfunc="count", fill_value=0)
    thn_kat = thn_kat.div(thn_kat.sum(axis=0), axis=1) * 100
    thn_kat = thn_kat.loc[thn_kat.sum(axis=1).sort_values(ascending=False).index]
    fig = px.imshow(thn_kat, color_continuous_scale="Purples", aspect="auto", text_auto=".0f",
                    title="Kategori per tahun (% dari artikel tahun itu)", labels=dict(color="%"))
    fig.update_layout(xaxis=dict(dtick=1, title=None, side="top"), yaxis_title=None, coloraxis_showscale=False)
    aksesibel.tampilkan_grafik(st, "g15", rapikan(fig, 40 * len(thn_kat) + 120), width="stretch")

    daftar_tahun = sorted(df["tahun"].dropna().astype(int).unique())
    if len(daftar_tahun) >= 2:
        c1, c2 = st.columns(2)
        th_a = c1.selectbox("Bandingkan tahun", daftar_tahun, index=len(daftar_tahun) - 2, key="kat_th_a")
        th_b = c2.selectbox("dengan tahun", daftar_tahun, index=len(daftar_tahun) - 1, key="kat_th_b")
        if th_a == th_b:
            st.caption("Pilih dua tahun yang berbeda untuk melihat kategori yang naik dan turun.")
        else:
            geser = analisis.kategori_naik_turun(df, th_a, th_b)
            if not geser.empty:
                fig = px.bar(geser, x="selisih", y="kategori", orientation="h",
                             color=geser["selisih"].map(lambda v: "Naik" if v >= 0 else "Turun"),
                             color_discrete_map={"Naik": "#e4572e", "Turun": "#4c9be8"},
                             text=geser["selisih"].map(lambda v: f"{v:+.1f}"),
                             title=f"Perubahan porsi kategori, {th_a} → {th_b} (poin persen)")
                fig.update_layout(yaxis=dict(autorange="reversed", title=None), xaxis_title="poin persen", legend_title=None)
                fig.update_traces(cliponaxis=False)
                aksesibel.tampilkan_grafik(st, "g16", rapikan(fig, 28 * len(geser) + 140), width="stretch")

    c1, c2 = st.columns(2)
    with c1:
        hari = df["tanggal"].dt.dayofweek.value_counts().sort_index()
        nama_hari = ["Senin", "Selasa", "Rabu", "Kamis", "Jumat", "Sabtu", "Minggu"]
        fig = px.bar(x=[nama_hari[i] for i in hari.index], y=hari.values, color_discrete_sequence=[WARNA_UTAMA],
                     title="Hari terbit artikel cek fakta", labels={"x": "", "y": "artikel"})
        aksesibel.tampilkan_grafik(st, "g17", rapikan(fig, 340), width="stretch")
    with c2:
        kat_label = df.pivot_table(index="kategori", columns="label_kelompok", values="id", aggfunc="count", fill_value=0)
        kat_label = kat_label.loc[kat_label.sum(axis=1).sort_values(ascending=False).index[:12]]
        urut = [l for l in URUTAN_LABEL if l in kat_label.columns]
        fig = px.bar(kat_label[urut].reset_index().melt("kategori", var_name="Label", value_name="Artikel"),
                     x="Artikel", y="kategori", color="Label", orientation="h", color_discrete_map=WARNA_LABEL,
                     category_orders={"Label": urut}, title="Label per kategori (12 kategori terbesar)")
        fig.update_layout(yaxis=dict(autorange="reversed", title=None))
        aksesibel.tampilkan_grafik(st, "g18", rapikan(fig, 340), width="stretch")

    if mode_belajar:
        with st.expander("🎓 Dari mana label dan format berasal"):
            st.markdown(
                """
- **Label** diambil dari awalan judul: `[SALAH]`, `[PENIPUAN]`, `[KLARIFIKASI]`, `[BENAR]`, dan gaya lama seperti
  `(HOAX)` atau `[DISINFORMASI]`. `muat_data.kelompokkan_label` menyatukan gaya-gaya itu ke enam kelompok.
  Mafindo mulai memakai label *Penipuan* untuk tautan phishing, lowongan palsu, dan undian bodong; kenaikan
  porsinya adalah salah satu temuan paling jelas di arsip ini.
- **Format** ditebak dari kata di judul (`teks.deteksi_format`): "video", "foto", "tautan", "pesan berantai".
  Ini tebakan kasar: judul yang tidak menyebut medium masuk "Teks / lainnya". Cukup untuk melihat arah,
  tidak cukup untuk angka pasti.
- **Kategori** adalah label resmi Turnbackhoax (Politik, Kesehatan, Bencana, ...). Artikel lama banyak yang
  tanpa kategori, sehingga "Lainnya" besar di tahun-tahun awal.
"""
            )

# ---------------------------------------------------------------- 4f. DATA & SOURCES
with tab_data:
    tampilkan_tip(LABEL_TAB[5])
    st.markdown(
        """
| Data | Sumber | Keterangan |
|---|---|---|
| Arsip artikel cek fakta | [turnbackhoax.id](https://turnbackhoax.id) (Mafindo), halaman daftar artikel publik | `data/hoaks_turnbackhoax.csv`: id, tanggal, judul, label, kategori, ringkasan singkat, URL. Dibangun dengan `scripts/kumpulkan_data.py` |
| Artikel terbaru | [turnbackhoax.id/feed](https://turnbackhoax.id/feed) (RSS resmi) | Diambil saat aplikasi dibuka, cache 30 menit |
| Stopword | `src/teks.py` | Daftar stopword Indonesia umum + stopword domain cek fakta, disusun sendiri |

Yang **tidak** ada di sini: isi lengkap artikel, gambar, dan penjelasan pemeriksa fakta. Untuk itu buka tautan artikelnya.
Rincian lisensi dan keterbatasan ada di [`data/SUMBER_DATA.md`](https://github.com/Avalon2222/disinfo-radar/blob/main/data/SUMBER_DATA.md).
"""
    )
    cari = st.text_input("Cari di judul atau ringkasan", placeholder="misal: pertalite, vaksin chip",
                         help="Semua kata harus muncul, urutannya bebas.")
    tampil = analisis.cari_artikel(df, cari)
    st.markdown(f"**{ribuan(len(tampil))} artikel** dalam filter saat ini" + (f" yang memuat \"{cari.strip()}\"" if cari.strip() else ""))
    tabel = tautan_judul(tampil)
    tabel.insert(4, "Topik", tampil["topik"].values)
    tabel.insert(5, "Format", tampil["format"].values)
    st.dataframe(tabel, hide_index=True, width="stretch", height=480, column_config=KONFIG_TABEL)
    unduh = tampil[["id", "tanggal", "judul", "label", "label_kelompok", "kategori", "topik", "format", "ringkasan", "url"]]
    st.download_button("⬇️ Download CSV (filter saat ini + topik)", unduh.to_csv(index=False).encode("utf-8"),
                       "disinfo_radar.csv", "text/csv", width="stretch")
    st.download_button("📝 Unduh laporan Markdown", laporan.laporan_markdown(tampil, rentang).encode("utf-8"),
                       "laporan_disinfo_radar.md", "text/markdown", width="stretch",
                       help="Angka utama, sebaran label, kategori teratas, dan tokoh yang paling sering dicatut dalam format Markdown.")
    with st.expander("📣 Teks ringkas untuk dibagikan"):
        st.caption("Satu paragraf (maks. 280 karakter) yang merangkum filter saat ini. Salin dari kotak di bawah.")
        st.code(laporan.teks_bagikan(tampil, rentang), language=None)
    with st.expander("🩺 Cek kualitas data (filter saat ini)"):
        st.caption("Pemeriksaan otomatis: ID atau URL ganda, judul dan tanggal kosong, tanggal di masa depan, label atau kategori "
                   "yang tidak dikenal. Baris berstatus *perhatian* perlu dicek sebelum angka dikutip.")
        st.dataframe(laporan.cek_kualitas(tampil), width="stretch", hide_index=True)
    st.caption(DISCLAIMER)

# ---------------------------------------------------------------- 4g. HOW IT WORKS
with tab_cara:
    tampilkan_tip(LABEL_TAB[6])
    # APA: cakupan dan umur setiap dataset. MENGAPA: rincian dari lencana 🕒 di sidebar.
    with st.expander("📅 Cakupan & kesegaran data"):
        st.caption("Tanggal terakhir tiap dataset dibanding hari ini. Status mengikuti jadwal pembaruan sumbernya: "
                   "🟢 sesuai jadwal, 🟡 mulai terlambat, 🔴 jauh lewat jadwal, ⚪ arsip yang memang tidak diperbarui.")
        st.dataframe(kesegaran.tabel_kesegaran(KESEGARAN), hide_index=True, width="stretch")
    # APA: kamus data per berkas dan kolom. MENGAPA: jenis, isi kosong, dan rentang tiap kolom kelihatan tanpa membuka
    # berkasnya; dokumen Markdown-nya bisa diunduh.
    with st.expander(kamus_data.JUDUL):
        st.caption(kamus_data.PENGANTAR)
        kamus = muat_kamus_data()
        if not kamus:
            st.info(kamus_data.TANPA_DATA)
        else:
            st.caption(kamus_data.teks_ringkasan(kamus))
            st.dataframe(pd.DataFrame(kamus_data.tabel_berkas(kamus)), hide_index=True, width="stretch")
            pilihan_kamus = st.selectbox("Berkas", [b.nama for b in kamus], key="kamus_berkas")
            berkas_kamus = next(b for b in kamus if b.nama == pilihan_kamus)
            st.dataframe(pd.DataFrame(kamus_data.tabel_kolom(berkas_kamus)), hide_index=True, width="stretch")
            st.download_button("⬇️ Unduh kamus data (.md)", kamus_data.teks_markdown(kamus),
                               kamus_data.NAMA_BERKAS, "text/markdown", key="unduh_kamus")
    # APA: tabel silang dua kolom kategori. MENGAPA: "berapa per X per Y?" butuh dua sumbu sekaligus, dan di spreadsheet
    # ini berarti pivot table manual yang mudah salah; di sini jumlah di tepi selalu utuh walau kategorinya dilipat.
    with st.expander(tabel_silang.JUDUL):
        st.caption(tabel_silang.PENGANTAR)
        ts_tabel = muat_tabel_silang()
        if not ts_tabel:
            st.info(tabel_silang.TANPA_DATA)
        else:
            ts_nama = list(ts_tabel)
            ts_berkas = st.selectbox(
                "Berkas data", ts_nama, key="silang_berkas",
                index=ts_nama.index(tabel_silang.BERKAS_CONTOH) if tabel_silang.BERKAS_CONTOH in ts_nama else 0,
            )
            ts_df = ts_tabel[ts_berkas]
            ts_baris_awal, ts_kolom_awal, ts_ukuran_awal, ts_angka_awal = tabel_silang.bawaan(ts_df)
            ts_sumbu = tabel_silang.kolom_silang(ts_df)
            ts_kiri, ts_kanan = st.columns(2)
            ts_baris = ts_kiri.selectbox("Baris", ts_sumbu, key="silang_baris", index=ts_sumbu.index(ts_baris_awal))
            ts_opsi_kolom = [s for s in ts_sumbu if s != ts_baris]
            ts_kolom = ts_kanan.selectbox("Kolom", ts_opsi_kolom, key="silang_kolom",
                                          index=ts_opsi_kolom.index(ts_kolom_awal) if ts_kolom_awal in ts_opsi_kolom else 0)
            ts_opsi_ukuran = tabel_silang.ukuran_tersedia(ts_df)
            ts_ukuran = ts_kiri.selectbox("Isi sel", ts_opsi_ukuran, key="silang_ukuran",
                                          index=ts_opsi_ukuran.index(ts_ukuran_awal))
            ts_angka = None
            if ts_ukuran != tabel_silang.BARIS:
                ts_opsi_angka = tabel_silang.kolom_angka(ts_df)
                ts_angka = ts_kanan.selectbox("Kolom angka", ts_opsi_angka, key="silang_angka",
                                              index=ts_opsi_angka.index(ts_angka_awal) if ts_angka_awal in ts_opsi_angka else 0)
            ts_maks = st.radio("Kategori per sumbu", tabel_silang.PILIHAN_MAKS, horizontal=True, key="silang_maks",
                               index=tabel_silang.PILIHAN_MAKS.index(tabel_silang.MAKS_KATEGORI))
            ts_hasil = tabel_silang.hitung(ts_df, ts_baris, ts_kolom, ts_ukuran, ts_angka, ts_maks)
            st.caption(tabel_silang.teks_ringkasan(ts_hasil))
            ts_mode = st.radio("Tampilan", tabel_silang.tampilan_tersedia(ts_hasil), horizontal=True, key="silang_tampilan")
            st.dataframe(tabel_silang.tabel_teks(ts_hasil, ts_mode), hide_index=True, width="stretch")
            if ts_hasil.jumlah_data:
                aksesibel.tampilkan_grafik(st, "silang", tabel_silang.grafik(ts_hasil, template=TEMPLATE),
                                           width="stretch", key="grafik_silang")
            st.download_button("⬇️ Unduh tabel silang (.csv)", tabel_silang.csv_silang(ts_hasil, ts_mode),
                               tabel_silang.nama_berkas_csv(ts_berkas, ts_hasil, ts_mode), "text/csv", key="unduh_silang")
    # APA: saring baris satu berkas data dengan syarat per kolom. MENGAPA: "tunjukkan hanya baris yang ..." adalah langkah
    # pertama sebelum menghitung apa pun, dan hasilnya harus bisa dibawa pulang sebagai CSV, bukan hanya dilihat di layar.
    with st.expander(penyaring.JUDUL):
        st.caption(penyaring.PENGANTAR)
        ps_tabel = muat_tabel_penyaring()
        if not ps_tabel:
            st.info(penyaring.TANPA_DATA)
        else:
            ps_nama = list(ps_tabel)
            ps_berkas = st.selectbox(
                "Berkas data", ps_nama, key="saring_berkas",
                index=ps_nama.index(penyaring.BERKAS_CONTOH) if penyaring.BERKAS_CONTOH in ps_nama else 0,
            )
            ps_df = ps_tabel[ps_berkas]
            ps_jenis = penyaring.jenis_kolom(ps_df)
            ps_kolom = st.multiselect("Kolom yang disaring", list(ps_jenis), key="saring_kolom",
                                      placeholder="pilih satu kolom atau lebih")
            ps_syarat = []
            for ps_k in ps_kolom:
                ps_seri = ps_df[ps_k]
                if ps_jenis[ps_k] == penyaring.ANGKA:
                    ps_bawah, ps_atas = penyaring.rentang(ps_seri)
                    if penyaring.bulat(ps_seri):
                        ps_bawah, ps_atas = int(ps_bawah), int(ps_atas)
                    if ps_bawah == ps_atas:
                        st.caption(f"{ps_k}: semua nilainya {penyaring.format_angka(ps_bawah)}, tidak perlu disaring.")
                        continue
                    ps_pilih = st.slider(f"{ps_k} (angka)", ps_bawah, ps_atas, (ps_bawah, ps_atas),
                                         key=f"saring_nilai_{ps_k}")
                    ps_syarat.append(penyaring.syarat_rentang(ps_k, *ps_pilih))
                elif ps_jenis[ps_k] == penyaring.KATEGORI:
                    ps_pilih = st.multiselect(f"{ps_k} (kategori)", penyaring.pilihan(ps_seri),
                                              key=f"saring_nilai_{ps_k}", placeholder="semua nilai")
                    if ps_pilih:
                        ps_syarat.append(penyaring.syarat_pilihan(ps_k, ps_pilih))
                else:
                    ps_kata = st.text_input(f"{ps_k} (teks)", key=f"saring_nilai_{ps_k}", placeholder="potongan kata")
                    if ps_kata.strip():
                        ps_syarat.append(penyaring.syarat_teks(ps_k, ps_kata))
            ps_hasil = penyaring.terapkan(ps_df, ps_syarat)
            st.caption(penyaring.teks_ringkasan(len(ps_df), len(ps_hasil), ps_syarat))
            if ps_syarat:
                st.dataframe(pd.DataFrame(penyaring.tabel_syarat(ps_syarat)), hide_index=True, width="stretch")
            st.dataframe(penyaring.tabel_tampil(ps_hasil), hide_index=True, width="stretch")
            if len(ps_hasil) > penyaring.MAKS_TAMPIL:
                st.caption(f"Hanya {penyaring.MAKS_TAMPIL} baris pertama yang tampil; berkas unduhannya memuat semua baris.")
            st.download_button("⬇️ Unduh hasil saringan (.csv)", penyaring.csv_hasil(ps_hasil),
                               penyaring.nama_berkas_csv(ps_berkas, ps_syarat), "text/csv", key="unduh_saringan")
    # APA: seberapa terpusat satu ukuran di segelintir kategori. MENGAPA: klasemen menunjukkan siapa yang terbesar, tetapi
    # belum menjawab apakah yang terbesar itu menguasai semuanya; diagram Pareto dan HHI menjawabnya dengan angka.
    with st.expander(konsentrasi.JUDUL):
        st.caption(konsentrasi.PENGANTAR)
        ks_tabel = muat_tabel_klasemen()
        if not ks_tabel:
            st.info(konsentrasi.TANPA_DATA)
        else:
            ks_nama = list(ks_tabel)
            ks_berkas = st.selectbox(
                "Berkas data", ks_nama, key="konsentrasi_berkas",
                index=ks_nama.index(konsentrasi.BERKAS_CONTOH) if konsentrasi.BERKAS_CONTOH in ks_nama else 0,
            )
            ks_df = ks_tabel[ks_berkas]
            ks_kategori_awal, ks_ukuran_awal, ks_angka_awal = konsentrasi.bawaan(ks_df)
            ks_opsi_kategori = klasemen.kolom_kategori(ks_df)
            ks_opsi_ukuran = [u for u in konsentrasi.UKURAN if u in klasemen.ukuran_tersedia(ks_df)]
            ks_kiri, ks_kanan = st.columns(2)
            ks_kategori = ks_kiri.selectbox("Kolom kategori", ks_opsi_kategori, key="konsentrasi_kategori",
                                            index=ks_opsi_kategori.index(ks_kategori_awal))
            ks_ukuran = ks_kanan.selectbox("Ukuran", ks_opsi_ukuran, key="konsentrasi_ukuran",
                                           index=ks_opsi_ukuran.index(ks_ukuran_awal))
            ks_angka = None
            if ks_ukuran == konsentrasi.TOTAL:
                ks_opsi_angka = klasemen.kolom_angka(ks_df)
                ks_angka = st.selectbox("Kolom angka", ks_opsi_angka, key="konsentrasi_angka",
                                        index=ks_opsi_angka.index(ks_angka_awal) if ks_angka_awal in ks_opsi_angka else 0)
            ks_target = st.radio("Target pangsa kumulatif (%)", konsentrasi.PILIHAN_TARGET, horizontal=True,
                                 key="konsentrasi_target", index=konsentrasi.PILIHAN_TARGET.index(konsentrasi.TARGET))
            try:
                ks_hasil = konsentrasi.hitung(ks_df, ks_kategori, ks_ukuran, ks_angka, ks_target)
            except ValueError as e:
                st.info(f"Konsentrasi tidak bisa dihitung: {e}.")
            else:
                st.caption(konsentrasi.teks_ringkasan(ks_hasil))
                aksesibel.tampilkan_grafik(st, "konsentrasi", konsentrasi.grafik(ks_hasil, template=TEMPLATE),
                                           deskripsi=konsentrasi.deskripsi(ks_hasil), width="stretch",
                                           key="grafik_konsentrasi")
                st.dataframe(pd.DataFrame(konsentrasi.tabel_kunci(ks_hasil)), hide_index=True, width="stretch")
                st.download_button("⬇️ Unduh semua kategori (.csv)", konsentrasi.csv_konsentrasi(ks_hasil),
                                   "konsentrasi.csv", "text/csv", key="unduh_konsentrasi")
    # APA: klasemen kategori menurut satu ukuran. MENGAPA: "siapa yang paling besar?" adalah pertanyaan pertama pada
    # tabel apa pun, dan jawabannya tidak boleh bergantung pada pengurutan manual di spreadsheet.
    with st.expander(klasemen.JUDUL):
        st.caption(klasemen.PENGANTAR)
        kl_tabel = muat_tabel_klasemen()
        if not kl_tabel:
            st.info(klasemen.TANPA_DATA)
        else:
            kl_nama = list(kl_tabel)
            kl_berkas = st.selectbox(
                "Berkas data", kl_nama, key="klasemen_berkas",
                index=kl_nama.index(klasemen.BERKAS_CONTOH) if klasemen.BERKAS_CONTOH in kl_nama else 0,
            )
            kl_df = kl_tabel[kl_berkas]
            kl_kategori_awal, kl_ukuran_awal, kl_angka_awal = klasemen.bawaan(kl_df)
            kl_opsi_kategori = klasemen.kolom_kategori(kl_df)
            kl_opsi_ukuran = klasemen.ukuran_tersedia(kl_df)
            kl_kiri, kl_kanan = st.columns(2)
            kl_kategori = kl_kiri.selectbox("Kolom kategori", kl_opsi_kategori, key="klasemen_kategori",
                                            index=kl_opsi_kategori.index(kl_kategori_awal))
            kl_ukuran = kl_kanan.selectbox("Ukuran", kl_opsi_ukuran, key="klasemen_ukuran",
                                           index=kl_opsi_ukuran.index(kl_ukuran_awal))
            kl_angka = None
            if kl_ukuran != klasemen.BARIS:
                kl_opsi_angka = klasemen.kolom_angka(kl_df)
                kl_angka = st.selectbox("Kolom angka", kl_opsi_angka, key="klasemen_angka",
                                        index=kl_opsi_angka.index(kl_angka_awal) if kl_angka_awal in kl_opsi_angka else 0)
            kl_kiri, kl_kanan = st.columns(2)
            kl_n = kl_kiri.radio("Tampilkan", klasemen.PILIHAN_N, horizontal=True, key="klasemen_n",
                                 index=klasemen.PILIHAN_N.index(klasemen.N_BAWAAN))
            kl_arah = kl_kanan.radio("Urutan", klasemen.ARAH, horizontal=True, key="klasemen_arah")
            kl_hasil = klasemen.susun(kl_df, kl_kategori, kl_ukuran, kl_angka, kl_n, kl_arah)
            st.caption(klasemen.teks_ringkasan(kl_hasil))
            if kl_hasil.baris:
                aksesibel.tampilkan_grafik(st, "klasemen", klasemen.grafik(kl_hasil, template=TEMPLATE),
                                           width="stretch", key="grafik_klasemen")
                st.dataframe(pd.DataFrame(klasemen.tabel_klasemen(kl_hasil)), hide_index=True, width="stretch")
    # APA: naik turunnya satu ukuran dari periode pertama sampai terakhir. MENGAPA: membandingkan dua periode bisa
    # menyesatkan kalau salah satunya kebetulan ekstrem; di sini kelihatan juga jeda data dan periode yang belum penuh.
    with st.expander(tren_periode.JUDUL):
        st.caption(tren_periode.PENGANTAR)
        tp_tabel = muat_tabel_periode()
        if not tp_tabel:
            st.info(tren_periode.TANPA_DATA)
        else:
            tp_nama = list(tp_tabel)
            tp_berkas = st.selectbox(
                "Berkas data", tp_nama, key="tren_berkas",
                index=tp_nama.index(tren_periode.BERKAS_CONTOH) if tren_periode.BERKAS_CONTOH in tp_nama else 0,
            )
            tp_df = tp_tabel[tp_berkas]
            tp_jenis = dua_periode.kolom_waktu(tp_df)
            tp_ukuran_awal, tp_angka_awal = tren_periode.bawaan(tp_df)
            tp_kiri, tp_kanan = st.columns(2)
            tp_waktu = tp_kiri.selectbox("Kolom waktu", list(tp_jenis), key="tren_waktu")
            tp_opsi_ukuran = tren_periode.ukuran_tersedia(tp_df)
            tp_ukuran = tp_kanan.selectbox("Ukuran", tp_opsi_ukuran, key="tren_ukuran",
                                           index=tp_opsi_ukuran.index(tp_ukuran_awal))
            tp_angka = None
            if tp_ukuran != tren_periode.BARIS:
                tp_opsi_angka = dua_periode.kolom_angka(tp_df)
                tp_angka = st.selectbox("Kolom angka", tp_opsi_angka, key="tren_angka",
                                        index=tp_opsi_angka.index(tp_angka_awal) if tp_angka_awal in tp_opsi_angka else 0)
            tp_kelompok, tp_isi = tren_periode.KELOMPOK_BAWAAN.get(tp_berkas, (tren_periode.SEMUA, None))
            tp_opsi_kelompok = [tren_periode.SEMUA, *klasemen.kolom_kategori(tp_df)]
            tp_kiri, tp_kanan = st.columns(2)
            tp_kelompok = tp_kiri.selectbox("Persempit menurut", tp_opsi_kelompok, key="tren_kelompok",
                                            index=tp_opsi_kelompok.index(tp_kelompok))
            if tp_kelompok != tren_periode.SEMUA:
                tp_opsi_isi = tren_periode.nilai_kelompok(tp_df, tp_kelompok)
                tp_isi = tp_kanan.selectbox("Hanya", tp_opsi_isi, key="tren_isi",
                                            index=tp_opsi_isi.index(tp_isi) if tp_isi in tp_opsi_isi else 0)
                tp_df = tren_periode.pilih_kelompok(tp_df, tp_kelompok, tp_isi)
            tp_satuan_awal = dua_periode.satuan_bawaan(dua_periode.ke_waktu(tp_df[tp_waktu], tp_jenis[tp_waktu]),
                                                       tp_jenis[tp_waktu])
            tp_opsi_satuan = tren_periode.satuan_tersedia(tp_jenis[tp_waktu])
            tp_kiri, tp_kanan = st.columns(2)
            tp_satuan = tp_kiri.radio("Satuan periode", tp_opsi_satuan, horizontal=True, key="tren_satuan",
                                      index=tp_opsi_satuan.index(tp_satuan_awal))
            tp_jendela = tp_kanan.radio("Rata-rata bergerak (periode)", tren_periode.PILIHAN_JENDELA, horizontal=True,
                                        key="tren_jendela", index=tren_periode.PILIHAN_JENDELA.index(tren_periode.JENDELA),
                                        help="1 berarti tanpa rata-rata bergerak")
            try:
                tp_hasil = tren_periode.susun(tp_df, tp_waktu, tp_satuan, tp_ukuran, tp_angka, tp_jendela)
            except ValueError as e:
                st.info(f"Tren tidak bisa dihitung: {e}.")
            else:
                st.caption(tren_periode.teks_ringkasan(tp_hasil))
                aksesibel.tampilkan_grafik(st, "tren_periode", tren_periode.grafik(tp_hasil, template=TEMPLATE),
                                           deskripsi=tren_periode.deskripsi(tp_hasil), width="stretch",
                                           key="grafik_tren_periode")
                st.dataframe(pd.DataFrame(tren_periode.tabel_tren(tp_hasil)), hide_index=True, width="stretch")
                st.download_button("⬇️ Unduh semua periode (.csv)", tren_periode.csv_tren(tp_hasil),
                                   "tren_per_periode.csv", "text/csv", key="unduh_tren")
    # APA: dua periode dari satu berkas data berdampingan. MENGAPA: pertanyaan "dibanding periode sebelumnya naik
    # atau turun?" bisa dijawab langsung dari data yang ada, tanpa mengunduh dan mengolahnya di spreadsheet.
    with st.expander(dua_periode.JUDUL):
        st.caption(dua_periode.PENGANTAR)
        bp_tabel = muat_tabel_periode()
        if not bp_tabel:
            st.info(dua_periode.TANPA_DATA)
        else:
            bp_nama = list(bp_tabel)
            bp_berkas = st.selectbox(
                "Berkas data", bp_nama, key="periode_berkas",
                index=bp_nama.index(dua_periode.BERKAS_CONTOH) if dua_periode.BERKAS_CONTOH in bp_nama else 0,
            )
            bp_df = bp_tabel[bp_berkas]
            bp_jenis = dua_periode.kolom_waktu(bp_df)
            bp_kolom = st.selectbox("Kolom waktu", list(bp_jenis), key="periode_kolom")
            bp_waktu = dua_periode.ke_waktu(bp_df[bp_kolom], bp_jenis[bp_kolom])
            bp_satuan = st.radio(
                "Satuan periode", dua_periode.SATUAN, horizontal=True, key="periode_satuan",
                index=dua_periode.SATUAN.index(dua_periode.satuan_bawaan(bp_waktu, bp_jenis[bp_kolom])),
            )
            bp_daftar = dua_periode.daftar_periode(bp_waktu, bp_satuan)
            bp_bawaan = dua_periode.periode_bawaan(bp_daftar)
            if bp_bawaan is None:
                st.info(dua_periode.TANPA_DATA)
            else:
                bp_label = [p.label for p in bp_daftar]
                bp_kiri, bp_kanan = st.columns(2)
                bp_a = dua_periode.cari_periode(bp_daftar, bp_kiri.selectbox(
                    "Periode A", bp_label, index=bp_label.index(bp_bawaan[0].label), key="periode_a"))
                bp_b = dua_periode.cari_periode(bp_daftar, bp_kanan.selectbox(
                    "Periode B", bp_label, index=bp_label.index(bp_bawaan[1].label), key="periode_b"))
                bp_baris = dua_periode.bandingkan(bp_df, bp_kolom, bp_a, bp_b)
                st.caption(dua_periode.teks_ringkasan(bp_baris, bp_a.label, bp_b.label))
                st.dataframe(pd.DataFrame(dua_periode.tabel_banding(bp_baris, bp_a.label, bp_b.label)),
                             hide_index=True, width="stretch")
    # APA: satu kotak pencarian untuk semua berkas data. MENGAPA: pertanyaan "kata ini ada di berkas mana?" tidak perlu
    # membuka berkas satu per satu.
    with st.expander(pencarian.JUDUL):
        st.caption(pencarian.PENGANTAR)
        kata_cari = st.text_input("Kata kunci", placeholder=f"contoh: {pencarian.CONTOH}", key="cari_data")
        if kata_cari.strip():
            tabel_cari = muat_tabel_pencarian()
            hasil_cari = pencarian.cari(tabel_cari, kata_cari)
            (st.success if hasil_cari else st.info)(pencarian.teks_ringkasan(hasil_cari, kata_cari, len(tabel_cari)))
            if hasil_cari:
                st.dataframe(pd.DataFrame(pencarian.tabel_hasil(hasil_cari)), hide_index=True, width="stretch")
                for cocokan in hasil_cari:
                    st.markdown(pencarian.contoh_markdown(cocokan, kata_cari))
    with st.expander(cuplikan.JUDUL):
        st.caption(cuplikan.PENGANTAR)
        cuplikan_lama = cuplikan.muat_cuplikan()
        if cuplikan_lama is None:
            st.info(cuplikan.TANPA_CUPLIKAN)
        else:
            daftar_perubahan = cuplikan.bandingkan(cuplikan_lama, cuplikan.buat_cuplikan())
            pesan = st.warning if cuplikan.ada_perubahan(daftar_perubahan) else st.success
            pesan(cuplikan.teks_ringkasan(daftar_perubahan, cuplikan_lama.get("dibuat")))
            st.dataframe(pd.DataFrame(cuplikan.tabel_perubahan(daftar_perubahan)), hide_index=True, width="stretch")

    # APA: satu berkas data sebagai halaman HTML A4 yang siap dicetak. MENGAPA: mencetak aplikasinya langsung ikut
    # membawa menu dan tombol, dan tabelnya terpotong di tepi layar.
    with st.expander(halaman_cetak.JUDUL):
        st.caption(halaman_cetak.PENGANTAR)
        tabel_cetak = muat_tabel_cetak(paket_data.tanda_isi())
        if not tabel_cetak:
            st.info(halaman_cetak.TANPA_DATA)
        else:
            hc_nama = list(tabel_cetak)
            hc_berkas = st.selectbox(
                "Berkas data", hc_nama, key="cetak_berkas",
                index=hc_nama.index(halaman_cetak.BERKAS_CONTOH) if halaman_cetak.BERKAS_CONTOH in hc_nama else 0,
            )
            hc_df = tabel_cetak[hc_berkas]
            hc_kolom = st.multiselect("Kolom yang dicetak", list(hc_df.columns), halaman_cetak.kolom_bawaan(hc_df),
                                      key="cetak_kolom")
            hc_baris = st.radio("Baris pertama yang dicetak", halaman_cetak.PILIHAN_BARIS, horizontal=True,
                                index=halaman_cetak.PILIHAN_BARIS.index(halaman_cetak.BARIS_BAWAAN), key="cetak_baris")
            try:
                hc_cetak = halaman_cetak.siapkan(hc_df, hc_kolom, hc_baris)
            except ValueError as e:
                st.info(f"Halaman belum bisa dibuat: {e}.")
            else:
                st.caption(halaman_cetak.teks_ringkasan(hc_df, hc_cetak))
                st.download_button("⬇️ Unduh halaman cetak (.html)",
                                   susun_halaman_cetak(paket_data.tanda_isi(), hc_berkas, tuple(hc_kolom), hc_baris,
                                                       sitasi.hari_ini()),
                                   halaman_cetak.nama_berkas_html(hc_berkas), "text/html", key="unduh_cetak")

    # APA: semua berkas tabel di data/ dalam satu buku kerja Excel, satu lembar per berkas plus lembar Daftar isi.
    # MENGAPA: banyak orang lebih nyaman mengolah angka di spreadsheet daripada membuka belasan CSV satu per satu.
    with st.expander(ekspor_excel.JUDUL):
        st.caption(ekspor_excel.PENGANTAR)
        daftar_excel, buku_excel = muat_ekspor_excel(paket_data.tanda_isi())
        st.caption(ekspor_excel.teks_ringkasan(daftar_excel))
        if daftar_excel:
            st.dataframe(ekspor_excel.tabel_daftar(daftar_excel), hide_index=True, width="stretch")
            st.download_button("⬇️ Unduh semua tabel (.xlsx)", buku_excel, ekspor_excel.nama_berkas_excel(),
                               "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet", key="unduh_excel")

    # APA: semua berkas data plus kamus, sumber, sitasi, dan lisensi dalam satu ZIP. MENGAPA: orang yang ingin
    # mengolah ulang angkanya cukup mengunduh sekali, lalu bisa mengecek keasliannya lewat MANIFEST.csv.
    with st.expander(paket_data.JUDUL):
        st.caption(paket_data.PENGANTAR)
        isi_paket, zip_paket = muat_paket_data(paket_data.tanda_isi())
        st.caption(paket_data.teks_ringkasan(isi_paket))
        st.dataframe(pd.DataFrame(paket_data.tabel_isi(isi_paket)), hide_index=True, width="stretch")
        if isi_paket:
            st.download_button("⬇️ Unduh paket data (.zip)", zip_paket, paket_data.nama_berkas_zip(), "application/zip",
                               key="unduh_paket_data")

    # APA: glosarium yang bisa dicari. MENGAPA: banyak singkatan teknis; pembaca baru bisa langsung mencari artinya.
    with st.expander(sitasi.JUDUL):
        st.markdown(sitasi.PENGANTAR)
        gaya_sitasi = st.radio("Gaya kutipan", sitasi.GAYA, horizontal=True, key="gaya_sitasi")
        tanggal_akses = sitasi.hari_ini()
        st.code(sitasi.sitasi_proyek(gaya_sitasi, tanggal_akses), language=sitasi.bahasa_kode(gaya_sitasi),
                wrap_lines=True)
        st.markdown("**Sumber data asli**")
        st.dataframe(pd.DataFrame(sitasi.tabel_sumber()), hide_index=True, width="stretch",
                     column_config={"Tautan": st.column_config.LinkColumn("Tautan")})
        st.code(sitasi.sitasi_sumber(gaya_sitasi, tanggal_akses), language=sitasi.bahasa_kode(gaya_sitasi),
                wrap_lines=True)
        st.download_button("⬇️ Unduh semua kutipan (.bib)", sitasi.berkas_bib(tanggal_akses),
                           sitasi.nama_berkas_bib(), "application/x-bibtex", key="unduh_bib")
    with st.expander("💡 Semua tips"):
        st.caption("Tips yang sama tampil bergiliran di atas setiap tab, satu per hari.")
        st.markdown(panduan.tips_markdown(LABEL_TAB))
    with st.expander("📖 Glosarium istilah"):
        kueri_istilah = st.text_input("Cari istilah", placeholder="contoh: TF-IDF", key="cari_istilah")
        hasil_istilah = glosarium.cari_istilah(kueri_istilah)
        if not hasil_istilah:
            st.caption("Istilah tidak ditemukan. Coba kata lain.")
        for istilah, arti in hasil_istilah:
            st.markdown(f"**{istilah}**: {arti}")

    st.subheader("Alur data → teks → topik → grafik")
    st.graphviz_chart(
        """
digraph G {
  rankdir=LR; bgcolor="transparent";
  node [shape=box, style="rounded,filled", fillcolor="#161c28", fontcolor="#e8e8e8", color="#55607a", fontname="sans-serif", fontsize=11];
  edge [color="#8899aa", fontcolor="#aab4c4"];
  tbh  [label="turnbackhoax.id\\nhalaman daftar artikel"];
  rss  [label="turnbackhoax.id/feed\\nRSS 10 artikel terakhir"];
  kump [label="scripts/kumpulkan_data.py\\nparse kartu -> CSV"];
  csv  [label="data/hoaks_turnbackhoax.csv\\nid · tanggal · judul · label · kategori"];
  muat [label="src/muat_data.py\\nlabel -> kelompok, kolom turunan"];
  tks  [label="src/teks.py\\nbuang label, stopword, tokenisasi"];
  ana  [label="src/analisis.py\\nTF-IDF -> NMF / K-Means -> nama topik\\ntren · kata naik · cosine similarity"];
  app  [label="app.py\\nsidebar, tab, grafik Plotly, word cloud"];
  user [label="Browser\\n(Streamlit)", fillcolor="#2a2140"];
  tbh -> kump -> csv -> muat -> tks -> ana -> app -> user; rss -> muat; user -> app [label="filter -> rerun", fontsize=9];
}
"""
    )
    st.markdown(
        """
| Langkah | File | Yang terjadi |
|---|---|---|
| 1 | `scripts/kumpulkan_data.py` | Membaca halaman daftar artikel Turnbackhoax (10 kartu per halaman), mengambil id, judul, ringkasan, kategori, tanggal. Mode perbarui hanya mengambil yang baru. |
| 2 | `src/muat_data.py` | Membaca CSV, menyatukan gaya label (`[SALAH]`, `(HOAX)`, ...) ke enam kelompok, menambah kolom bulan/tahun/format. Mengambil RSS untuk artikel terbaru. |
| 3 | `src/teks.py` | Membersihkan judul: buang awalan label, URL, angka, tanda baca; buang stopword umum dan stopword domain. |
| 4 | `src/analisis.py` | **TF-IDF** (kata + pasangan kata) → **NMF** (atau K-Means) k topik → nama topik dari komponen → tren bulanan, kata naik/turun, cosine similarity untuk klaim baru. |
| 5 | `app.py` | Filter sidebar → model di-cache per (filter, k, metode) → tujuh tab. |

**Konsep yang dipakai**

- **Bag of words & TF-IDF**: teks menjadi vektor; bobot besar untuk kata yang sering di satu dokumen tetapi jarang di dokumen lain.
- **N-gram**: pasangan kata ("kartu prakerja") sebagai fitur tambahan.
- **NMF**: faktorisasi matriks non-negatif, X ≈ W·H; baris H = topik, argmax W = topik dominan tiap judul.
- **K-Means**: klasterisasi tak terawasi sebagai pembanding; nama klaster dari koordinat pusat.
- **Cosine similarity**: kemiripan arah vektor, cocok untuk teks pendek.
- **Laju per 1.000 + pemulusan Laplace**: membandingkan frekuensi kata antar periode yang ukurannya berbeda.
- **Caching Streamlit**: `cache_data` untuk tabel, `cache_resource` untuk model sklearn.
"""
    )
    st.caption(DISCLAIMER)
