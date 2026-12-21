# AI_DECLARATION — Tugas CPMK 4 (Track M), NRP 5054241025

Dokumen ini memenuhi kewajiban deklarasi penggunaan AI. Aturan tugas:

- AI **boleh** dipakai untuk menulis/men-debug kode dan memahami materi.
- AI **dilarang** membuat foto data wajib, menulis analisis kasus gagal, dan
  menulis perbandingan hipotesis vs hasil.
- Setiap penggunaan AI wajib dicatat beserta **cara kamu memverifikasi** hasilnya.

---

## 1. Ringkasan

| Pertanyaan | Jawaban |
|---|---|
| Apakah saya memakai AI dalam tugas ini? | Ya |
| Bagian yang dibantu AI | Scaffolding kode pipeline, debugging error, penjelasan API library, penyusunan struktur dokumentasi |
| Bagian yang **tidak** dibantu AI | Pengambilan foto, pembuatan mask/trimap/anotasi alpha, penulisan hipotesis, analisis kasus gagal, interpretasi hipotesis vs hasil, isi slide analisis |
| Model / alat yang dipakai | (isi) mis. OpenCode + model bahasa, tanggal akses |
| Data tugas yang dibuat AI? | Tidak ada. Seluruh foto di `data/raw/` dipotret sendiri. |

---

## 2. Log penggunaan (satu baris per interaksi yang relevan)

Kolom "verifikasi" **wajib** diisi. Contoh verifikasi yang sah:
"dijalankan `pytest` dan dibandingkan dengan `pymatting`",
"dibaca ulang di dokumentasi OpenCV", "dihitung manual pada contoh kecil 3×3",
"hasilnya saya ubah karena tidak sesuai".

| # | Tanggal | Alat/Model | Yang saya minta | Keluaran AI | Bagian yang saya pakai | Cara saya verifikasi | Yang saya ubah/tolak |
|---|---|---|---|---|---|---|---|
| 1 | 2026-12-16 | [isi] | Riset pipeline matting & compositing 2024–2026, lalu scaffold repo Python (trimap, closed-form matting, feather blend, harmonization Lab, Poisson MIXED_CLONE, metrik, ablation, CLI) | Struktur `src/`, `run.py`, `run_all.py`, `scripts/survey.py`, `tests/test_smoke.py`, draf `README.md` | Dipakai sebagai kerangka kode | `pytest -q` (12 tes lulus); `cf_own` dibandingkan dengan `pymatting.estimate_alpha_cf` (MAE < 0.05); `cv2.seamlessClone` diuji pada citra uji di memori; tabel metrik dicek masuk akal dan dijalankan ulang | [isi: mis. menurunkan `harmonize` default 1.0 → 0.5 karena objek melebur; menambah erosi mask sebelum Poisson; membuang kode yang tidak saya pahami] |
| 2 | 2026-12-16 | [isi] | Menghapus seluruh data demo sintetis beserta outputnya dan menghilangkan fallback-nya | Penghapusan `data/demo/`, `outputs/`, `scripts/make_demo_data.py`; `load_pairs` melempar error tanpa `data/pairs.csv`; tes diganti fixture di memori; output `run.py` → `outputs/single` | Dipakai semua | `pytest -q` 12 lulus tanpa file data; `python run_all.py` berhenti dengan pesan jelas saat manifest tidak ada | [isi] |
| 3 | 2026-12-16 | [isi] | Menambah pembanding alpha deep (ViTMatte) sebagai opsi `--deep`, bukan pipeline utama | `src/deep.py`, perubahan `pipeline.py`/`experiment.py`/`run.py`/`run_all.py`, tabel `deep_comparison.csv` (ext_), tes plumbing | [isi] | `pytest -q` 15 lulus; smoke ViTMatte-B pada citra sintetis 1200×900 di RTX 4060 Laptop (forward ~1,3 s, puncak VRAM ~3,5 GB, cache HF) — bukan data tugas | [isi: mis. menolak menjadikan deep sebagai metode utama; memastikan default mati; memastikan ablation tidak ikut deep] |
| 4 | 2026-12-21 | [isi] | Cek integritas + EXIF 10 foto dan 10 frame NRP; membuat audit memindai dua folder (`data/raw/` + `data/frame pendamping/`); merapikan padding NUL EXIF; mengisi NRP `5054241025` di dokumen | `src/config.py`, `src/experiment.py`, `src/utils.py`, `README.md`, `data/README.md`, `LOGBOOK.md`, `docs/PIPELINE_NOTEBOOK_DRAFT.md` | Dipakai untuk audit data | Audit diuji dengan output di folder temp: 20 file (10 raw + 10 frame), EXIF 20/20, kolom `folder`/`is_frame` benar; pipeline matting belum dijalankan | [isi: mis. memilih mempertahankan folder `data/frame pendamping/` daripada memindahkan file; mengecek sendiri hasil audit EXIF] |
| 2 | | | | | | | |
| 3 | | | | | | | |

> Tambahkan baris setiap kali kamu memakai AI lagi (termasuk saat debug ringan).
> Kalau ada 20 interaksi, cukup yang benar-benar memengaruhi kode/laporan.

---

## 3. Contoh saran AI yang **salah** (wajib)

Bagian ini dinilai. Tulis satu saran AI yang keliru, **mengapa keliru**, dan
bagaimana kamu menemukannya. Jangan mengarang yang terlalu mudah — ambil dari
kejadian nyata selama mengerjakan tugas ini.

**Konteks:** [tanggal, bagian tugas yang sedang dikerjakan]

**Saran AI:**
> [kutip saran tersebut, termasuk kode/argumen jika ada]

**Mengapa saya awalnya menganggap itu benar:**
[...]

**Cara saya menemukan kesalahannya:**
[...] (mis. hasil aneh di gambar, error saat dijalankan, tidak cocok dengan rumus
di paper, bertentangan dengan dokumentasi resmi)

**Mengapa secara teori itu salah:**
[...]

**Yang saya lakukan sebagai gantinya:**
[...]

**Pelajaran:** [satu kalimat]

---

## 4. Contoh saran AI yang **saya tolak** (opsional, nilai tambah)

| Saran | Alasan ditolak |
|---|---|
| [mis. menambahkan model diffusion SOTA sebagai metode utama] | [mis. tidak reproducible 1 perintah, bobot tidak boleh di-commit, dan tidak bisa saya jelaskan baris per baris] |
| | |

---

## 5. Pernyataan

Saya menyatakan deklarasi ini benar. Seluruh kode yang saya kumpulkan sudah saya
baca, jalankan, dan saya mampu menjelaskan fungsinya. Bagian analisis, hipotesis,
kasus gagal, dan interpretasi hasil saya tulis sendiri tanpa bantuan AI.

Nama: …………………………………
NRP: 5054241025
Tanggal: ____-__-__
Tanda tangan / bukti commit: ____
