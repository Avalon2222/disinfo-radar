"""Uji pemuatan data dan RSS (src/muat_data.py) dengan data buatan; satu tes membaca CSV arsip di repo."""

import pandas as pd
import pytest

from src import muat_data

RSS_CONTOH = """<?xml version="1.0"?>
<rss version="2.0"><channel><title>TurnBackHoax.id</title>
<item><title>[SALAH] Judul Satu</title><link>https://turnbackhoax.id/articles/37370-salah-judul-satu</link>
<pubDate>Wed, 05 Nov 2026 03:00:00 +0000</pubDate><category>Politik</category></item>
<item><title>[PENIPUAN] Judul Dua</title><link>https://turnbackhoax.id/articles/37369-penipuan-judul-dua</link>
<pubDate>Tue, 04 Nov 2026 03:00:00 +0000</pubDate></item>
</channel></rss>"""


def contoh_df():
    return pd.DataFrame({
        "id": [3, 2, 1, 4, 5],
        "tanggal": ["2026-11-01", "2025-06-15", "2020-01-20", "bukan tanggal", "6325-10-25"],
        "judul": ["[SALAH] Video Vaksin Mengandung Chip", "[PENIPUAN] Tautan Bansos", "(HOAX) Gempa Susulan Besar", "[SALAH] x", "[SALAH] y"],
        "label": ["SALAH", "PENIPUAN", "HOAX", "SALAH", "SALAH"],
        "kategori": ["Kesehatan", "", "other", "Bencana", ""],
        "ringkasan": ["Faktanya tidak", "", "", "", ""],
        "url": ["u3", "u2", "u1", "u4", "u5"],
    })


def test_kelompokkan_label():
    assert muat_data.kelompokkan_label("SALAH") == "Salah"
    assert muat_data.kelompokkan_label("HOAX") == "Salah"
    assert muat_data.kelompokkan_label("PENIPUAN") == "Penipuan"
    assert muat_data.kelompokkan_label("KLARIFIKASI") == "Klarifikasi"
    assert muat_data.kelompokkan_label("BENAR") == "Benar"
    assert muat_data.kelompokkan_label("BELUM TERBUKTI") == "Klarifikasi"
    assert muat_data.kelompokkan_label("PARODI") == "Satire"
    assert muat_data.kelompokkan_label("Top 5") == "Lainnya"
    assert muat_data.kelompokkan_label(None) == "Lainnya"


def test_rapikan_kategori():
    assert muat_data.rapikan_kategori("") == "Lainnya"
    assert muat_data.rapikan_kategori("other") == "Lainnya"
    assert muat_data.rapikan_kategori("politik") == "Politik"


def test_siapkan_menambah_kolom_turunan_dan_membuang_tanggal_rusak():
    df = muat_data.siapkan(contoh_df())
    assert len(df) == 3                                   # 'bukan tanggal' dan tahun 6325 dibuang
    assert list(df["id"]) == [3, 2, 1]                    # urut dari terbaru
    assert df.loc[0, "judul_bersih"] == "Video Vaksin Mengandung Chip"
    assert df.loc[0, "teks_tfidf"] == "vaksin mengandung chip"
    assert df.loc[0, "format"] == "Video"
    assert df.loc[1, "kategori"] == "Lainnya" and df.loc[2, "label_kelompok"] == "Salah"
    assert df.loc[2, "bulan"] == pd.Timestamp("2020-01-01") and df.loc[2, "tahun"] == 2020


def test_urai_rss():
    df = muat_data.urai_rss(RSS_CONTOH)
    assert len(df) == 2
    assert df.loc[0, "id"] == 37370 and df.loc[0, "kategori"] == "Politik"
    assert df.loc[0, "tanggal"] == pd.Timestamp("2026-11-05 10:00:00")  # 03.00 GMT = 10.00 WIB
    assert df.loc[1, "kategori"] == ""


def test_ambil_rss_gagal_tidak_melempar_error():
    hasil = muat_data.ambil_rss("http://127.0.0.1:9/tidak-ada", timeout=1)
    assert hasil.sumber == "gagal" and hasil.data.empty


def test_arsip_di_repo_terbaca():
    df = muat_data.muat_arsip()
    assert len(df) > 5000
    assert df["id"].is_unique
    assert df["tanggal"].min().year >= 2014 and df["tanggal"].max().year >= 2026
    assert {"Salah", "Penipuan"} <= set(df["label_kelompok"])
    assert df["teks_tfidf"].str.len().gt(0).mean() > 0.95


class _Respons:
    def __init__(self, teks="", status=200):
        self.text = teks
        self.status_code = status

    def raise_for_status(self):
        if self.status_code >= 400:
            import requests
            raise requests.HTTPError(f"{self.status_code} Server Error")


def test_urai_rss_tanggal_lewat_tengah_malam_wib():
    xml = RSS_CONTOH.replace("Wed, 05 Nov 2026 03:00:00 +0000", "Wed, 05 Nov 2026 20:30:00 +0000")
    df = muat_data.urai_rss(xml)
    assert df.loc[0, "tanggal"] == pd.Timestamp("2026-11-06 03:30:00")


def test_urai_rss_tanggal_rusak_dan_link_tanpa_id():
    xml = RSS_CONTOH.replace("Wed, 05 Nov 2026 03:00:00 +0000", "bukan tanggal").replace(
        "articles/37369-penipuan-judul-dua", "halaman-lain")
    df = muat_data.urai_rss(xml)
    assert pd.isna(df.loc[0, "tanggal"])
    assert df.loc[1, "id"] == -1


def test_ambil_rss_live(monkeypatch):
    monkeypatch.setattr(muat_data.requests, "get", lambda *a, **k: _Respons(RSS_CONTOH))
    hasil = muat_data.ambil_rss()
    assert hasil.sumber == "live" and len(hasil.data) == 2 and hasil.pesan == ""


def test_ambil_rss_kosong(monkeypatch):
    kosong = "<rss><channel><title>x</title></channel></rss>"
    monkeypatch.setattr(muat_data.requests, "get", lambda *a, **k: _Respons(kosong))
    hasil = muat_data.ambil_rss()
    assert hasil.sumber == "gagal" and hasil.pesan == "RSS kosong"


def test_ambil_rss_xml_rusak(monkeypatch):
    monkeypatch.setattr(muat_data.requests, "get", lambda *a, **k: _Respons("<rss><item>"))
    hasil = muat_data.ambil_rss()
    assert hasil.sumber == "gagal" and hasil.data.empty
    assert list(hasil.data.columns) == ["id", "tanggal", "judul", "url", "kategori"]


def test_ambil_rss_http_error(monkeypatch):
    monkeypatch.setattr(muat_data.requests, "get", lambda *a, **k: _Respons(status=503))
    hasil = muat_data.ambil_rss()
    assert hasil.sumber == "gagal" and "503" in hasil.pesan


def test_ke_wib_waktu_tanpa_zona_tidak_diubah():
    from datetime import datetime

    waktu = datetime(2026, 11, 5, 23, 30)
    assert muat_data._ke_wib(waktu) == waktu


def test_ke_wib_geser_tujuh_jam_dan_buang_zona():
    from datetime import datetime, timedelta, timezone

    gmt = datetime(2026, 11, 5, 20, 15, tzinfo=timezone.utc)
    hasil = muat_data._ke_wib(gmt)
    assert hasil.tzinfo is None
    assert hasil == datetime(2026, 11, 6, 3, 15)
    # Zona lain (misalnya +09:00) juga harus diseragamkan ke WIB.
    wit = datetime(2026, 11, 6, 8, 0, tzinfo=timezone(timedelta(hours=9)))
    assert muat_data._ke_wib(wit) == datetime(2026, 11, 6, 6, 0)


def test_siapkan_buang_baris_dengan_id_rusak():
    df = contoh_df()
    df["id"] = df["id"].astype(object)
    df.loc[0, "id"] = "abc"
    df.loc[1, "id"] = None
    hasil = muat_data.siapkan(df)
    assert hasil["id"].tolist() == [1]
    assert hasil["id"].dtype.kind == "i"


def test_label_dan_kategori_pd_na_tidak_error():
    import pandas as pd

    assert muat_data.kelompokkan_label(pd.NA) == "Lainnya"
    assert muat_data.rapikan_kategori(pd.NA) == "Lainnya"
    kolom = pd.Series(["politik", None], dtype="string")
    assert kolom.map(muat_data.rapikan_kategori).tolist() == ["Politik", "Lainnya"]


def test_siapkan_ambil_label_dari_judul_yang_kurungnya_tidak_lengkap():
    df = pd.DataFrame({
        "id": [1, 2, 3],
        "tanggal": ["2024-03-16", "2024-03-17", "2024-03-18"],
        "judul": ["SALAH] Informasi Pasien RS", "[PENIPUAN Lowongan BUMN", "Salah Satu Gerai Dikirimi Truk"],
        "label": ["TANPA LABEL", "TANPA LABEL", "TANPA LABEL"],
        "kategori": ["", "", ""], "ringkasan": ["", "", ""], "url": ["", "", ""],
    })
    hasil = muat_data.siapkan(df).set_index("id")
    assert hasil.loc[1, "label_kelompok"] == "Salah"
    assert hasil.loc[2, "label_kelompok"] == "Penipuan"
    assert hasil.loc[3, "label_kelompok"] == "Lainnya"


def test_rapikan_kategori_huruf_besar_disamakan():
    hasil = {muat_data.rapikan_kategori(k) for k in ["KESEHATAN", "kesehatan", "Kesehatan", " kesehatan "]}
    assert hasil == {"Kesehatan"}


def test_siapkan_artikel_ganda_dihitung_sekali():
    df = pd.DataFrame({
        "id": [7, 7, 8], "tanggal": ["2024-01-01", "2024-01-03", "2024-01-02"],
        "judul": ["[SALAH] Vaksin Chip", "[SALAH] Vaksin Chip Lagi", "[HOAKS] Banjir"],
        "label": ["SALAH", "SALAH", "HOAKS"], "kategori": ["Kesehatan", "Kesehatan", "Bencana"], "ringkasan": ["", "", ""],
    })
    hasil = muat_data.siapkan(df)
    assert sorted(hasil["id"]) == [7, 8]
    assert hasil.loc[hasil["id"] == 7, "judul_bersih"].item() == "Vaksin Chip Lagi"


def test_siapkan_artikel_ganda_tanggal_sama_pakai_salinan_terakhir():
    n = 150
    df = pd.DataFrame({
        "id": list(range(n)) * 2,
        "tanggal": ["2024-05-01"] * (2 * n),
        "judul": [f"[SALAH] lama {i}" for i in range(n)] + [f"[SALAH] baru {i}" for i in range(n)],
        "label": ["SALAH"] * (2 * n), "kategori": [""] * (2 * n), "ringkasan": [""] * (2 * n), "url": [""] * (2 * n),
    })
    hasil = muat_data.siapkan(df)
    assert len(hasil) == n
    assert hasil["judul"].str.contains("baru").all()


def test_siapkan_tanggal_sama_urut_id_terbesar_dulu():
    n = 120
    df = pd.DataFrame({
        "id": [(i * 37) % n for i in range(n)],
        "tanggal": [f"2024-05-0{1 + i % 3}" for i in range(n)],
        "judul": [f"[SALAH] judul {i}" for i in range(n)],
        "label": ["SALAH"] * n, "kategori": [""] * n, "ringkasan": [""] * n, "url": [""] * n,
    })
    hasil = muat_data.siapkan(df)
    kunci = list(zip(hasil["tanggal"], hasil["id"]))
    assert kunci == sorted(kunci, reverse=True)


def test_siapkan_buang_id_tak_hingga():
    df = pd.DataFrame({
        "id": ["1", "inf", "-inf"], "tanggal": ["2024-01-01"] * 3, "judul": ["[SALAH] a", "b", "c"],
        "label": ["SALAH"] * 3, "kategori": ["x"] * 3, "ringkasan": [""] * 3,
    })
    hasil = muat_data.siapkan(df)
    assert hasil["id"].tolist() == [1]


def test_siapkan_id_pecahan_tidak_menimpa_artikel_lain():
    df = pd.DataFrame({
        "id": ["12", "12.5"], "tanggal": ["2024-01-01", "2024-02-01"], "judul": ["[SALAH] asli", "[SALAH] rusak"],
        "label": ["SALAH"] * 2, "kategori": ["x"] * 2, "ringkasan": [""] * 2,
    })
    hasil = muat_data.siapkan(df)
    assert hasil["id"].tolist() == [12]
    assert hasil["judul"].tolist() == ["[SALAH] asli"]


def test_urai_rss_tanggal_meluap_jadi_nat():
    xml = (
        "<rss><channel>"
        "<item><title>a</title><link>https://x/articles/5</link><pubDate>Fri, 31 Dec 9999 23:00:00 -0500</pubDate></item>"
        "<item><title>b</title><link>https://x/articles/6</link><pubDate>Mon, 01 Jan 2024 00:00:00 +0000</pubDate></item>"
        "</channel></rss>"
    )
    df = muat_data.urai_rss(xml)
    assert df["id"].tolist() == [5, 6]
    assert pd.isna(df.loc[0, "tanggal"])
    assert df.loc[1, "tanggal"] == pd.Timestamp("2024-01-01 07:00")


def test_siapkan_tanggal_berzona_waktu_disamakan_ke_wib():
    df = pd.DataFrame({
        "id": ["1", "2", "3"],
        "tanggal": ["2024-01-01", "2024-01-02T20:00:00+00:00", "2024-01-03T05:00:00+07:00"],
        "judul": ["[SALAH] a", "[SALAH] b", "[SALAH] c"],
        "label": ["SALAH"] * 3, "kategori": ["x"] * 3, "ringkasan": [""] * 3,
    })
    hasil = muat_data.siapkan(df).sort_values("id")
    # 20:00 UTC tanggal 2 = 03:00 WIB tanggal 3; tidak ada baris yang hilang jadi NaT.
    assert hasil["tanggal"].dt.strftime("%Y-%m-%d %H:%M").tolist() == [
        "2024-01-01 00:00", "2024-01-03 03:00", "2024-01-03 05:00",
    ]
    assert hasil["tanggal"].dt.tz is None


def test_rapikan_kategori_spasi_ganda_jadi_satu_kategori():
    assert muat_data.rapikan_kategori("Sosial  Budaya") == muat_data.rapikan_kategori("sosial budaya") == "Sosial budaya"
    assert muat_data.rapikan_kategori(" \t ") == "Lainnya"


def test_siapkan_buang_judul_kosong():
    df = pd.DataFrame({
        "id": ["1", "2"], "tanggal": ["2024-01-01"] * 2, "judul": ["[SALAH] a", "   "],
        "label": ["SALAH"] * 2, "kategori": ["x"] * 2, "ringkasan": [""] * 2,
    })
    assert muat_data.siapkan(df)["id"].tolist() == [1]


def test_urai_rss_item_tanpa_judul_dan_tautan_ganda_dibuang():
    xml = (
        "<rss><channel>"
        "<item><title>a</title><link>https://x/articles/5</link><pubDate>Mon, 01 Jan 2024 00:00:00 +0000</pubDate></item>"
        "<item><title>a (ulang)</title><link>https://x/articles/5</link><pubDate>Mon, 01 Jan 2024 01:00:00 +0000</pubDate></item>"
        "<item><title>  </title><link>https://x/articles/6</link><pubDate>Mon, 01 Jan 2024 00:00:00 +0000</pubDate></item>"
        "<item><title>b</title><link>https://x/articles/7</link><pubDate>Mon, 01 Jan 2024 00:00:00 +0000</pubDate></item>"
        "</channel></rss>"
    )
    df = muat_data.urai_rss(xml)
    assert df["id"].tolist() == [5, 7]
    assert df["judul"].tolist() == ["a", "b"]


def test_siapkan_judul_dan_url_berspasi_dirapikan():
    d = contoh_df()
    d.loc[0, "judul"] = "  [SALAH] Video Vaksin Mengandung Chip  "
    d.loc[0, "url"] = " https://turnbackhoax.id/articles/3 "
    hasil = muat_data.siapkan(d).set_index("id")
    assert hasil.loc[3, "judul"] == "[SALAH] Video Vaksin Mengandung Chip"
    assert hasil.loc[3, "url"] == "https://turnbackhoax.id/articles/3"


def test_urai_rss_artikel_sama_dengan_parameter_pelacak_cukup_sekali():
    xml = (
        "<rss><channel>"
        "<item><title>a</title><link>https://x/articles/5-a</link></item>"
        "<item><title>a</title><link>https://x/articles/5-a?utm_source=rss</link></item>"
        "<item><title>Tentang</title><link>https://x/tentang</link></item>"
        "<item><title>Kontak</title><link>https://x/kontak</link></item>"
        "<item><title>b</title><link>https://x/articles/7-b</link></item>"
        "</channel></rss>"
    )
    df = muat_data.urai_rss(xml)
    assert df["id"].tolist() == [5, -1, -1, 7]
    assert df["url"].iloc[0] == "https://x/articles/5-a"


@pytest.mark.parametrize("kategori", ["-", "—", "n/a", "N/A", "null", "None", " NA "])
def test_rapikan_kategori_tanda_kosong_jadi_lainnya(kategori):
    assert muat_data.rapikan_kategori(kategori) == "Lainnya"


def test_tanggal_gaya_indonesia_dibaca_hari_dulu_baru_bulan():
    hasil = muat_data._ke_tanggal_wib(pd.Series(["05/11/2026", "31/12/2025", "2026-11-05", "5/1/2026"]))
    assert hasil.dt.strftime("%Y-%m-%d").tolist() == ["2026-11-05", "2025-12-31", "2026-11-05", "2026-01-05"]
