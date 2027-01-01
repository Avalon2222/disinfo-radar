# 📡 Disinfo Radar

[![tests](https://github.com/Avalon2222/disinfo-radar/actions/workflows/tests.yml/badge.svg)](https://github.com/Avalon2222/disinfo-radar/actions/workflows/tests.yml) [![Python 3.12](https://img.shields.io/badge/python-3.12-blue.svg)](https://www.python.org/) [![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE) [![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://hoax-radar.streamlit.app)

> Pola hoaks Indonesia dari **14.688 artikel cek fakta** Turnbackhoax (Mafindo), 2014–2026, dikelompokkan otomatis
> menjadi topik dengan TF-IDF + NMF: topik apa yang naik, kata apa yang sedang ramai, format hoaks yang berubah,
> dan hoaks lama mana yang paling mirip dengan klaim baru. Python, scikit-learn, Plotly, Streamlit.

## 🇬🇧 In English

**Every lie leaves a fingerprint.** A radar for Indonesian disinformation, built on 14,688 public fact-check articles (2014–2026). Classic NLP sorts the hoaxes into topics, tracks which topics and words are rising, shows how the format shifts from chain messages to scam links, and finds the closest debunked claim for any new one.

- **Cluster** hoaxes into topics with TF-IDF + NMF, with K-Means as a comparison.
- **Track** rising and fading keywords, normalized per 1,000 headlines.
- **Paste** any claim and get the most similar existing fact-checks (cosine similarity).
- **Map** the newest articles from the live RSS feed to their nearest topic.

**Built with:** Python, scikit-learn, SciPy, pandas, Plotly, Streamlit  
**Data:** Turnbackhoax.id fact-check archive by Mafindo (public listing pages)  
**Engineering:** pytest suite with CI on GitHub Actions and a scheduled workflow that collects new articles

*The rest of this README is in Indonesian.*

**🚀 Coba langsung di browser:** [hoax-radar.streamlit.app](https://hoax-radar.streamlit.app)

![Radar](docs/screenshots/01_radar.png)

> ℹ️ **Disclaimer.** Seluruh data berasal dari **arsip publik** artikel cek fakta Turnbackhoax: judul, label, kategori,
> dan tanggal yang memang ditampilkan di halaman daftar artikelnya. Aplikasi ini mengelompokkan dan menghitung, bukan
> memutuskan benar atau salah; penilaian tetap milik pemeriksa fakta. Proyek edukatif dan portofolio pribadi, tidak
> berafiliasi dengan Mafindo atau instansi mana pun.

## Latar belakang

Setiap hari pemeriksa fakta Indonesia membantah puluhan klaim: tautan bansos palsu, video bencana yang salah tempat,
kutipan pejabat yang tidak pernah diucapkan. Satu per satu artikelnya mudah dibaca; ribuan artikel sekaligus tidak.
Pertanyaannya sederhana: **kalau semua judul itu dibaca mesin, pola apa yang muncul?** Topik apa yang mendominasi
tiap tahun, kapan hoaks vaksin digantikan hoaks pemilu, apakah "penipuan" benar-benar makin banyak, dan apakah klaim
yang viral hari ini sebenarnya hoaks lama yang didaur ulang?

Arsip Turnbackhoax memberi bahan untuk menjawabnya: setiap artikel punya label (`[SALAH]`, `[PENIPUAN]`,
`[KLARIFIKASI]`), kategori, dan tanggal. Proyek ini sekaligus menjadi latihan NLP dasar yang jujur: pembersihan teks
bahasa Indonesia, TF-IDF, klasterisasi tak terawasi, dan pencarian kemiripan, tanpa model besar dan tanpa API berbayar.

## 🚀 Mulai dari sini

**Hoaks apa yang paling sering beredar, dan apakah sebuah klaim pernah dibantah?** Buka aplikasinya, lalu coba tiga langkah ini:

1. **📡 Radar**: Lihat kata dan tokoh yang paling sering muncul dalam hoaks yang sudah dibantah.
2. **🧩 Topic clusters**: Pilih satu topik untuk membaca judul-judul hoaks di kelompok itu.
3. **🔍 Similarity check**: Tempel satu klaim untuk mencari hoaks serupa yang pernah dibantah.

Langkah yang sama juga tampil di aplikasi, di expander **🚀 Mulai dari sini** di atas deretan tab.

## Fitur

| Tab | Isi |
|---|---|
| 📡 Radar | Artikel per bulan menurut label, topik yang porsinya paling naik, word cloud + 20 kata teratas, dan **RSS live**: artikel terbaru Turnbackhoax langsung dipetakan ke topik terdekat |
| 🧩 Topic clusters | NMF atau K-Means (metode dan jumlah topik 4-24 diatur di sidebar): ukuran tiap topik, porsi topik per tahun, tabel kata kunci / kategori dominan / tahun puncak, telusuri satu topik dengan contoh judul |
| 📈 Keyword trends | Tren bulanan kata pilihan (vaksin, gempa, prabowo, bansos, ...) dan tabel **kata yang naik / mereda** N bulan terakhir vs sebelumnya, dihitung per 1.000 judul |
| 🔍 Similarity check | Tempel klaim apa pun: topik terdekat + daftar artikel cek fakta paling mirip (cosine similarity) beserta tautannya. Bukan vonis, melainkan pencarian pemeriksaan yang sudah ada |
| 🎭 Modus | Porsi label per tahun (lihat naiknya *Penipuan*), format unggahan yang disebut di judul (video / foto / tautan / pesan berantai), heatmap kategori × tahun, hari terbit |
| 📋 Data & Sources | Tabel yang bisa dicari, download CSV lengkap dengan nomor topik, sumber, dan keterbatasan |
| 🧭 How it works | Diagram alur data → teks → TF-IDF → NMF → grafik, dan konsep yang dipakai |
| 🎓 Learning mode | Toggle di sidebar: setiap tab menampilkan expander berisi rumus, potongan kode, dan alasan di balik keputusan desain |

![Topic clusters](docs/screenshots/02_topik.png)
![Similarity check](docs/screenshots/04_kemiripan.png)

## Cara menjalankan

```bash
git clone https://github.com/Avalon2222/disinfo-radar.git
cd disinfo-radar
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

Buka `http://localhost:8501`. Jalankan pengujian dengan `python -m pytest tests/ -v` (27 tes, tanpa internet).
Model TF-IDF + NMF dilatih saat aplikasi dibuka (beberapa detik) dan di-cache; mengubah filter atau jumlah topik
melatih ulang.

Memperbarui arsip:

```bash
python scripts/kumpulkan_data.py           # ambil artikel baru saja (beberapa halaman)
python scripts/kumpulkan_data.py --semua   # unduh ulang seluruh arsip (±45 menit, server Turnbackhoax lambat)
```

Workflow GitHub Actions `perbarui-data.yml` menjalankan mode pertama setiap minggu dan melakukan commit bila ada
artikel baru.

## Cara kerja (ringkas)

```mermaid
flowchart LR
    T[turnbackhoax.id<br/>halaman daftar artikel] --> K[scripts/kumpulkan_data.py<br/>parse kartu → CSV]
    K --> C[data/hoaks_turnbackhoax.csv<br/>id · tanggal · judul · label · kategori]
    R[turnbackhoax.id/feed<br/>RSS live] --> M
    C --> M[src/muat_data.py<br/>label → kelompok, kolom turunan]
    M --> X[src/teks.py<br/>buang label, stopword, tokenisasi]
    X --> A[src/analisis.py<br/>TF-IDF → NMF / K-Means → nama topik<br/>tren · kata naik · cosine similarity]
    A --> P[app.py<br/>7 tab, Plotly, word cloud]
```

| Modul | Yang dilakukan |
|---|---|
| `scripts/kumpulkan_data.py` | Membaca halaman daftar artikel Turnbackhoax (10 kartu per halaman) dengan `requests` + regex: id, judul lengkap, ringkasan, kategori, tanggal. Mode perbarui hanya mengambil yang baru; mode `--semua` menyimpan hasil setiap blok agar bisa dilanjutkan |
| `src/muat_data.py` | Membaca CSV, menyatukan gaya label lintas tahun (`[SALAH]`, `(HOAX)`, `[DISINFORMASI]`, ...) ke enam kelompok, menambah kolom bulan / tahun / format, mengambil dan mengurai RSS |
| `src/teks.py` | Pembersihan judul: buang awalan label, URL, angka, tanda baca; stopword umum (±780 kata) + stopword domain cek fakta (±60 kata); tanpa stemming, dengan alasan yang dijelaskan di `docs/BELAJAR.md` |
| `src/analisis.py` | `TfidfVectorizer` (kata + pasangan kata, `min_df=3`, `max_df=0.5`) → `NMF` (bawaan) atau `KMeans` → nama topik dari komponen / pusat → tren bulanan, kata naik/turun (laju per 1.000 judul dengan pemulusan Laplace), cosine similarity untuk klaim baru |
| `app.py` | Sidebar (rentang tahun, kategori, k, learning mode) → model di-cache per filter → tujuh tab |

Definisi yang dipakai:

- **Topik** = komponen NMF (atau klaster K-Means); namanya tiga kata berbobot terbesar di komponennya. Mengubah k atau metode mengubah topik.
- **Label** = awalan judul yang diberikan Turnbackhoax, disatukan ke Salah / Penipuan / Klarifikasi / Benar / Satire / Lainnya.
- **Format** = tebakan dari kata di judul (video, foto, tautan, pesan berantai); heuristik, bukan data resmi.
- **Kata yang naik** = rasio laju per 1.000 judul sesudah vs sebelum tanggal batas, minimal 8 kemunculan total.

## Data

| Data | Sumber | Keterangan |
|---|---|---|
| Arsip artikel cek fakta | [Turnbackhoax](https://turnbackhoax.id) (Mafindo), halaman daftar artikel | `data/hoaks_turnbackhoax.csv`: 14.688 artikel, 2014–5 November 2026 (±975 kartu bertanggal mustahil dibuang). Hanya metadata (judul, label, kategori, tanggal, ringkasan singkat, URL) |
| Artikel terbaru | [turnbackhoax.id/feed](https://turnbackhoax.id/feed) | RSS resmi, diambil saat aplikasi dibuka, cache 30 menit |
| Stopword | `src/teks.py` | Disusun sendiri; lihat `data/SUMBER_DATA.md` |

Rincian, lisensi, dan keterbatasan setiap sumber ada di [`data/SUMBER_DATA.md`](data/SUMBER_DATA.md).

## Yang ditemukan (snapshot November 2026)

- **Penipuan menggantikan hoaks "biasa".** Label `[PENIPUAN]` baru dipakai Turnbackhoax sejak 2024, dan porsinya
  melonjak: 17% artikel pada 2024, 23% pada 2025, **35% pada 2026**. Kata yang menandainya: *tautan*, *pendaftaran*,
  *lowongan*, *bantuan*, *undian*. Format "tautan / situs" di judul naik dari 1-3% (2020-2024) menjadi 15% (2025) dan
  26% (2026), sementara "pesan berantai" nyaris hilang.
- **Topik mengikuti kalender politik dan krisis.** Dengan NMF 12 topik pada 2020-2026: konflik *Israel · Iran ·
  serangan* menjadi topik terbesar (29%), disusul *juta · bantuan · uang* (12%), *Prabowo · Gibran* (11%), *Covid ·
  vaksin* (10%, puncak 2021), *Jokowi · presiden · ijazah* (7%), *Anies · Baswedan* (6%, puncak 2023), serta
  *lowongan kerja* dan *pendaftaran CPNS* yang puncaknya justru 2026.
- **Kata yang naik 12 bulan terakhir** (dibanding periode sebelumnya, per 1.000 judul): *kopdes*, *karhutla*, *MBG*,
  *BGN*, *Purbaya*, *Hormuz*. Yang mereda: *Ganjar*, *Covid*, *corona*, *KPU*, *tangkapan layar*.
- **2024 adalah tahun tersibuk**: 3.459 artikel, hampir dua kali 2022. Artikel terbit terutama Senin-Jumat
  (±2.400 per hari kerja vs ±1.300 pada Sabtu/Minggu), petunjuk bahwa jumlah artikel mencerminkan ritme tim
  pemeriksa fakta, bukan hanya ritme hoaksnya.
- **K-Means vs NMF**: pada data yang sama, K-Means menumpuk ±70% judul di satu klaster; NMF menghasilkan topik
  terbesar ±30%. Perbandingannya bisa dicoba langsung lewat sidebar.

Angka berubah seiring arsip diperbarui; buka aplikasi untuk nilai terkini.

## Struktur repo

```
disinfo-radar/
├── app.py                        # UI Streamlit (sidebar, tab, grafik, word cloud)
├── src/
│   ├── teks.py                   # pembersihan teks, stopword, deteksi format
│   ├── analisis.py               # TF-IDF, K-Means, nama topik, tren, kata naik, kemiripan
│   └── muat_data.py              # arsip CSV, pengelompokan label, RSS
├── scripts/
│   ├── kumpulkan_data.py         # bangun / perbarui data/hoaks_turnbackhoax.csv
│   └── tangkap_layar.py          # screenshot untuk README (Playwright)
├── data/                         # hoaks_turnbackhoax.csv, SUMBER_DATA.md
├── docs/                         # BELAJAR.md, LATIHAN.md, screenshots/
├── tests/                        # pytest: teks, muat_data, analisis
├── .github/workflows/            # pembaruan arsip mingguan
└── requirements.txt
```

## Belajar dari proyek ini

- [`docs/BELAJAR.md`](docs/BELAJAR.md): penjelasan langkah demi langkah tentang pengambilan data, pembersihan teks
  bahasa Indonesia, TF-IDF, NMF dan K-Means, tren, cosine similarity, dan cara aplikasi ini disusun.
- [`docs/LATIHAN.md`](docs/LATIHAN.md): sembilan latihan bertingkat, dari mengganti warna sampai memperbaiki K-Means
  dengan LSA, mencoba stemming Sastrawi, sentence embedding, dan pendeteksi lonjakan otomatis.

## Rencana berikutnya

- Topik yang lebih bersih dengan BERTopic dan evaluasi *coherence*; pelabelan topik dengan LLM.
- Pencarian makna, bukan kata: sentence embedding multibahasa untuk tab Similarity check.
- Sumber kedua: artikel cek fakta Tempo, Kompas, dan Liputan6 dari feed ClaimReview (Google Fact Check Tools) agar
  tren tidak bergantung pada satu lembaga.
- Pendeteksi lonjakan otomatis per topik dan pengait ke peristiwa (pemilu, bencana, kebijakan).

## 📒 Kamus data

Setiap kolom di berkas CSV dan JSON folder `data/` dirangkum otomatis: jenis (angka bulat, angka desimal, tanggal,
boolean, kategori, atau teks), jumlah baris terisi, nilai unik, nilai terkecil dan terbesar, serta beberapa contoh.
Bagian **📒 Kamus data** di tab penjelasan menampilkannya per berkas dan bisa diunduh sebagai Markdown; salinan
yang sudah dibuat tersimpan di [`docs/KAMUS_DATA.md`](docs/KAMUS_DATA.md). Jenisnya ditebak dari isinya, jadi
kolom berisi `ya/tidak` tercatat sebagai boolean dan kolom tanggal berformat ISO 8601 tercatat sebagai tanggal.

Setelah data berubah, perbarui kamusnya:

```bash
python -m src.kamus_data          # tulis ulang docs/KAMUS_DATA.md
python -m src.kamus_data --cek    # pastikan berkas dan kolomnya masih sama (keluar 1 kalau beda)
```

## 🧮 Tabel silang

Di tab penjelasan ada ekspander **🧮 Tabel silang**. Pilih satu berkas data lalu dua kolom kategori, satu untuk baris
dan satu untuk kolom; tiap sel berisi jumlah baris, total, atau rata-rata satu kolom angka untuk pasangan kategori itu.
Kolom tanggal ikut ditawarkan sebagai sumbu tahun. Paling banyak 6, 12, atau 25 kategori per sumbu yang dipertahankan;
sisanya dilipat menjadi satu baris atau kolom "lainnya" supaya jumlah di tepi tabel tetap utuh. Angkanya bisa dibaca
sebagai persen dari total, per baris, atau per kolom, digambar sebagai peta panas, dan diunduh sebagai CSV.

Dari terminal:

```bash
python -m src.tabel_silang                      # berkas contoh dengan pasangan kolom contoh
python -m src.tabel_silang data/hoaks_turnbackhoax.csv kategori "tanggal (tahun)"  # jumlah baris per pasangan kategori
python -m src.tabel_silang data/hoaks_turnbackhoax.csv kategori "tanggal (tahun)" --persen baris
```

Semua logikanya murni di `src/tabel_silang.py` dan diuji di `tests/test_tabel_silang.py`. Sumbu kategori memakai
aturan yang sama dengan 🏆 Klasemen, ditambah kolom angka bulat dengan sedikit nilai berbeda (tahun, kuartal). Sumbu
angka diurutkan menaik dan yang dilipat adalah nilai-nilai paling awal; sumbu lain diurutkan dari jumlah terbesar.
Baris yang salah satu kategorinya kosong tidak dihitung, tetapi jumlahnya selalu disebut di ringkasan.

## 🎛️ Saring tabel per kolom

Di tab penjelasan ada ekspander **🎛️ Saring tabel per kolom**. Pilih satu berkas data lalu kolom yang ingin disaring:
kolom angka disaring dengan penggeser rentang, kolom kategori dengan daftar nilai, dan kolom teks dengan potongan kata.
Semua syarat berlaku sekaligus, jumlah baris yang lolos selalu dilaporkan (juga kalau nol), dan hasilnya bisa diunduh
sebagai CSV lengkap walau layar hanya menampilkan 200 baris pertama.

Dari terminal, syarat ditulis sebagai teks pendek: `kolom=a..b` (rentang angka), `kolom=a|b` (salah satu nilai), dan
`kolom~kata` (mengandung potongan teks):

```bash
python -m src.penyaring                              # berkas contoh dengan syarat contoh
python -m src.penyaring data/hoaks_turnbackhoax.csv  # tanpa syarat: jenis dan isi tiap kolom
python -m src.penyaring data/hoaks_turnbackhoax.csv "kategori=Kesehatan" "judul~vaksin"
```

Semua logikanya murni di `src/penyaring.py` dan diuji di `tests/test_penyaring.py`. Jenis kolom dikenali dari isinya
(angka kalau 80 % selnya terbaca sebagai angka, kategori kalau nilai berbedanya 30 atau kurang, selebihnya teks), sel
kosong tidak pernah lolos syarat, dan pencocokan teks tidak peka huruf besar maupun aksen, sama seperti pencarian
global.

## ⚖️ Konsentrasi

Di tab penjelasan ada ekspander **⚖️ Konsentrasi**. Klasemen menunjukkan siapa yang terbesar, bagian ini menjawab
seberapa besar kendalinya: berapa kategori yang cukup untuk mencapai 80 % dari total (targetnya bisa diganti 50 atau 90 %),
lengkap dengan diagram Pareto dan unduh CSV. Sebarannya dirangkum dengan indeks Herfindahl-Hirschman (HHI), yaitu jumlah
kuadrat pangsa, dari mendekati 0 (tersebar) sampai 10.000 (semuanya milik satu kategori).

Dari terminal:

```bash
python -m src.konsentrasi                                # berkas dan ukuran bawaan
python -m src.konsentrasi data/hoaks_turnbackhoax.csv kategori   # menurut jumlah baris
python -m src.konsentrasi data/hoaks_turnbackhoax.csv --target 50
```

Semua logikanya murni di `src/konsentrasi.py` dan diuji di `tests/test_konsentrasi.py`. Sebutan "tersebar" (di bawah
1.000), "cukup terpusat", dan "terpusat" (1.800 ke atas) mengikuti patokan pedoman merger Amerika Serikat edisi 2023,
jadi untuk data selain pasar anggap sebagai gambaran kasar. Angkanya hanya menggambarkan isi berkas data di repo ini:
kategori yang tidak tercatat tentu tidak ikut terhitung.

## 🏆 Klasemen

Di tab penjelasan ada ekspander **🏆 Klasemen**. Pilih satu berkas data, kolom kategorinya (misalnya negara atau
provinsi), dan ukurannya: total, rata-rata, atau maksimum satu kolom angka, atau sekadar jumlah baris. Kategori lalu
diurutkan dari yang terbesar (atau terkecil) dalam grafik batang dan tabel, lengkap dengan pangsanya terhadap total;
kategori di luar daftar dilipat menjadi satu baris supaya totalnya tetap utuh.
Bawaannya `label` menurut jumlah baris pada `hoaks_turnbackhoax.csv`, sepuluh teratas.

Dari terminal:

```bash
python -m src.klasemen                       # berkas contoh, kategori dan ukuran bawaan, 10 teratas
python -m src.klasemen data/hoaks_turnbackhoax.csv label "jumlah baris" - 5 terbawah
```

Semua logikanya murni di `src/klasemen.py` dan diuji di `tests/test_klasemen.py`. Kolom kategori dikenali dari isinya
(teks dengan 2–500 nilai berbeda; tautan, pengenal, dan keterangan panjang dilewati), peringkat memakai aturan
kompetisi (nilai sama berbagi posisi dan posisi berikutnya dilompati), dan baris tanpa kategori dihitung lalu
dilaporkan, bukan dibuang diam-diam.

## 📈 Tren per periode

Di tab penjelasan ada ekspander **📈 Tren per periode**. Membandingkan dua periode bisa menyesatkan kalau salah satunya
kebetulan ekstrem, jadi bagian ini menampilkan seluruh perjalanannya: total, rata-rata, atau jumlah baris untuk setiap
tahun, bulan, minggu, hari, atau jam, lengkap dengan rata-rata bergerak dan unduh CSV. Datanya bisa dipersempit ke satu
kelompok saja. Bawaannya jumlah baris per tahun pada `hoaks_turnbackhoax.csv`.

Dari terminal:

```bash
python -m src.tren_periode                     # berkas dan ukuran bawaan
python -m src.tren_periode data/hoaks_turnbackhoax.csv tanggal --ukuran "jumlah baris" --jendela 5
python -m src.tren_periode data/hoaks_turnbackhoax.csv --hanya "label=SALAH"
```

Semua logikanya murni di `src/tren_periode.py` dan diuji di `tests/test_tren_periode.py`. Periode tanpa baris tetap
ditampilkan: nilainya 0 untuk total dan jumlah baris, kosong untuk rata-rata. Kalau data periode terakhir belum sampai
ujung periodenya, periode itu digambar pucat dan tidak ikut dibandingkan, supaya tahun yang baru berjalan tidak terbaca
sebagai penurunan. Untuk kolom yang hanya berisi tahun, penuh tidaknya tahun terakhir tidak bisa diketahui dari datanya.

## 📆 Bandingkan dua periode

Di tab penjelasan ada ekspander **📆 Bandingkan dua periode**. Pilih satu berkas data, kolom waktunya, dan satuan
periode (tahun, bulan, minggu, hari, atau jam), lalu dua periode ditampilkan berdampingan: jumlah baris serta total
dan rata-rata tiap kolom angka, dengan selisih dan persentase perubahannya. Bawaannya dua periode terakhir yang ada
datanya, misalnya `2025` dan `2026` pada `hoaks_turnbackhoax.csv`.

Dari terminal:

```bash
python -m src.dua_periode                      # berkas contoh, dua periode terakhir
python -m src.dua_periode data/hoaks_turnbackhoax.csv tanggal tahun 2025 2026
```

Semua logikanya murni di `src/dua_periode.py` dan diuji di `tests/test_dua_periode.py`. Kolom waktu dikenali dari
isinya (tanggal ISO, tahun, atau stempel waktu Unix), kolom pengenal seperti id, kode, IMO, dan MMSI serta koordinat
sengaja tidak dijumlahkan, dan periode yang kosong tidak ditawarkan supaya perbandingannya selalu punya isi.

## 🔍 Cari di semua data

Pertanyaan yang paling sering muncul saat membuka folder `data/` adalah "kata ini ada di berkas mana?". Bagian
**🔍 Cari di semua data** di tab penjelasan menjawabnya dengan satu kotak: ketik kata atau angka (minimal 2
karakter), lalu semua berkas CSV dan JSON di `data/` diperiksa sekaligus tanpa peka huruf besar maupun aksen.
Hasilnya berupa tabel berkas yang cocok (jumlah baris cocok, total baris, kolom tempat kata itu muncul) dan
beberapa contoh baris dengan kata kuncinya ditebalkan.

Logikanya ada di `src/pencarian.py` dan bisa dipakai langsung dari Python:

```python
from src import pencarian

for cocokan in pencarian.cari_di_data("Jakarta"):
    print(cocokan.berkas, cocokan.baris_cocok, cocokan.nama_kolom)
```

## 🔄 Apa yang berubah sejak cuplikan terakhir

Berkas di `data/` bisa berubah tanpa terasa, apalagi yang diperbarui otomatis. `data/cuplikan_data.json`
menyimpan cuplikan setiap berkas data pada satu titik waktu: jumlah baris, daftar kolom, ukuran, dan sidik
SHA-256 isinya. Bagian **🔄 Apa yang berubah sejak cuplikan terakhir** di tab penjelasan membandingkan data
yang sedang dipakai aplikasi dengan cuplikan itu, lalu menandai berkas yang baru, hilang, bertambah atau
berkurang baris, dan kolom yang berubah.

Setelah data baru diperiksa, perbarui cuplikannya:

```bash
python -m src.cuplikan          # tulis cuplikan baru
python -m src.cuplikan --cek    # hanya tampilkan perbedaan (keluar 1 kalau ada yang berubah)
```

## 🖨️ Halaman cetak

Mencetak aplikasinya langsung dari peramban ikut membawa menu dan tombol. Bagian **🖨️ Halaman cetak** menyusun satu
berkas data menjadi halaman A4 yang bersih: ringkasan setiap kolom, tabel dengan judul kolom yang berulang di setiap
lembar, dan sumber datanya. Kolom dan jumlah barisnya bisa dipilih, dan kertasnya otomatis mendatar untuk tabel lebar.
Unduh berkas `.html`-nya, buka di peramban, lalu cetak atau simpan sebagai PDF.

Dari terminal:

```bash
python -m src.halaman_cetak data/hoaks_turnbackhoax.csv
python -m src.halaman_cetak data/hoaks_turnbackhoax.csv --kolom "tanggal,judul,label" --baris 50 --keluar cetak.html
```

Kalau hanya sebagian baris atau kolom yang dicetak, halamannya menyebutkan berapa dari keseluruhannya. Logikanya ada di
`src/halaman_cetak.py` dan diuji di `tests/test_halaman_cetak.py`.

## 📗 Ekspor ke Excel

Lebih nyaman mengolah angka di spreadsheet? Bagian **📗 Ekspor ke Excel** di aplikasi menyediakan satu buku kerja
`.xlsx` berisi semua berkas tabel di `data/`: lembar **Daftar isi** di depan (nama lembar, berkas asal, jumlah baris
dan kolom, lengkap dengan tautan ke tiap lembar), lalu satu lembar per berkas dengan baris judul yang dibekukan dan
lebar kolom yang disesuaikan. Isi JSON bersarang ditulis sebagai teks, dan tabel yang melebihi batas baris Excel
dipotong dengan catatan di daftar isi. Isi yang sama selalu menghasilkan berkas yang sama persis.

Buku kerja yang sama bisa dibuat dan diperiksa dari terminal:

```bash
python -m src.ekspor_excel                       # tulis disinfo-radar-semua-tabel.xlsx
python -m src.ekspor_excel --cek disinfo-radar-semua-tabel.xlsx   # cocokkan isi lembar dengan data/ saat ini
```

## 📦 Paket data lengkap

Ingin mengolah ulang angkanya sendiri? Bagian **📦 Paket data lengkap** di aplikasi menyediakan satu ZIP berisi
semua berkas di `data/`, ditambah `docs/KAMUS_DATA.md`, `data/SUMBER_DATA.md`, `CITATION.cff`, dan `LICENSE`.
Di dalamnya ada `BACA_DULU.txt` dan `MANIFEST.csv` yang mencatat jumlah baris, ukuran, dan sidik SHA-256 setiap
berkas. Isi yang sama selalu menghasilkan ZIP yang sama persis, jadi dua unduhan mudah dibandingkan.

Paket yang sama bisa dibuat dan diperiksa dari terminal:

```bash
python -m src.paket_data                     # tulis disinfo-radar-paket-data.zip
python -m src.paket_data --cek disinfo-radar-paket-data.zip   # cocokkan isi ZIP dengan MANIFEST.csv
```

## 📚 Cara mengutip

Kalau angka, grafik, atau kode dari proyek ini kamu pakai di tulisan, presentasi, atau laporan, kutip seperti ini (gaya APA):

> Avalon2222. (2026). Disinfo Radar [Perangkat lunak]. GitHub. https://github.com/Avalon2222/disinfo-radar. Aplikasi web: https://hoax-radar.streamlit.app.

Versi BibTeX, kutipan untuk setiap sumber data, dan tombol unduh `.bib` ada di aplikasi, bagian **📚 Cara mengutip** (satu tempat dengan glosarium). GitHub juga membaca [`CITATION.cff`](CITATION.cff), jadi tombol **Cite this repository** di sidebar repo langsung memberi format APA dan BibTeX.

Yang paling penting tetap sumber aslinya. Sebutkan juga:

- [Turnbackhoax.id: arsip artikel cek fakta](https://turnbackhoax.id/), Mafindo (Masyarakat Antifitnah Indonesia). Lisensi: Hak cipta Mafindo, hanya metadata yang disimpan

## 🔢 Format angka ringkas

Angka besar lebih enak dibaca dalam bentuk ringkas. Modul `src/angka_singkat.py` menyediakan helper kecil
yang bisa dipakai di mana saja:

| Fungsi | Contoh | Hasil |
|---|---|---|
| `singkat(nilai)` | `singkat(2_500_000)` | `2,5 jt` |
| `ribuan(nilai, desimal)` | `ribuan(1234.5, 2)` | `1.234,50` |
| `persen_dari(bagian, total)` | `persen_dari(25, 200)` | `12,5%` |
| `format_tabel(df)` | semua kolom angka | teks siap tampil |

Satuan yang dipakai: `rb` (ribu), `jt` (juta), `M` (miliar), `T` (triliun). Nilai kosong ditampilkan sebagai `–`.
Coba langsung dari terminal:

```bash
python -m src.angka_singkat 1234567
# 1,2 jt	1.234.567
```

## Lisensi

Kode: MIT. Data mengikuti ketentuan sumbernya (lihat `data/SUMBER_DATA.md`).
