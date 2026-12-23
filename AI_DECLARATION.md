# AI_DECLARATION — Tugas CPMK 4 (Track M), NRP 5054241025

Dokumen ini memenuhi kewajiban deklarasi penggunaan AI.
---

## 1. Ringkasan

| Pertanyaan | Jawaban |
|---|---|
| Apakah saya memakai AI dalam tugas ini? | Ya |
| Bagian yang dibantu AI | Scaffolding kode pipeline, debugging error, penjelasan API library, penyusunan struktur dokumentasi |
| Bagian yang **tidak** dibantu AI | Pengambilan foto, pembuatan mask/trimap/anotasi alpha, penulisan hipotesis, analisis kasus gagal, interpretasi hipotesis vs hasil, isi slide analisis |
| Model / alat yang dipakai | Deepseek V4.1 Flash 1214 |
| Data tugas yang dibuat AI? | Tidak ada. Seluruh foto di `data/raw/` dipotret sendiri. |

---

## 2. Log penggunaan (satu baris per interaksi yang relevan)

| # | Tanggal | Alat/Model | Yang saya minta | Keluaran AI | Bagian yang saya pakai | Cara saya verifikasi | Yang saya ubah/tolak |
|---|---|---|---|---|---|---|---|
| 1 | 2026-12-16 | Deepseek V4.1 Flash 1214 | Riset pipeline matting & compositing 2024–2026, lalu scaffold repo Python (trimap, closed-form matting, feather blend, harmonization Lab, Poisson MIXED_CLONE, metrik, ablation, CLI) | Scaffold pipeline Python, `scripts/survey.py`, `tests/test_smoke.py`, draf `README.md` | Dipakai sebagai kerangka kode | `pytest -q` (12 tes lulus); `cf_own` dibandingkan dengan `pymatting.estimate_alpha_cf` (MAE < 0.05); `cv2.seamlessClone` diuji pada citra uji di memori; tabel metrik dicek masuk akal dan dijalankan ulang |  membuang kode yang tidak saya pahami |
| 2 | 2026-12-16 | Deepseek V4.1 Flash 1214 | Generasi pipeline berdasarkan hasil riset, dan pastikan kode berjalan tanpa error | Folder `src/` berisi file-file Python, dan data demo sintetis | Pipeline di `src/` | `pytest -q` 12 lulus tanpa file data; `python run_all.py` berhenti dengan pesan jelas saat manifest tidak ada | Menghapus data demo sintetis |
| 3 | 2026-12-16 | Deepseek V4.1 Flash 1214 | Menambah pembanding alpha deep (ViTMatte) sebagai opsi `--deep`, bukan pipeline utama | pembanding ViTMatte pada scaffold pipeline Python, tabel `deep_comparison.csv` (ext_), tes plumbing | tidak dipakai dalam notebook | `pytest -q` 15 lulus; smoke ViTMatte-B pada citra sintetis 1200×900 di RTX 4060 Laptop (forward ~1,3 s, puncak VRAM ~3,5 GB, cache HF) — bukan data tugas | tidak menjadikan deep sebagai metode utama |
| 4 | 2026-12-21 | Deepseek V4.1 Flash 1214 | Cek integritas + EXIF 10 foto dan 10 frame NRP; membuat audit memindai dua folder (`data/raw/` + `data/frame pendamping/`); merapikan padding NUL EXIF; mengisi NRP `5054241025` di dokumen | konfigurasi, eksperimen, dan utilitas pada scaffold pipeline Python, `README.md`, `data/README.md`, `LOGBOOK.md`, `docs/PIPELINE_NOTEBOOK_DRAFT.md` | Dipakai untuk audit data | Audit diuji dengan output di folder temp: 20 file (10 raw + 10 frame), EXIF 20/20, kolom `folder`/`is_frame` benar; pipeline matting belum dijalankan | mengecek sendiri hasil audit EXIF |
| 5 | 2026-12-22 | Deepseek V4.1 Flash 1214 | Membuat notebook berdasarkan draf (`docs/PIPELINE_NOTEBOOK_DRAFT.md`) | Notebook `docs/Notebook.ipynb` | Notebook `docs/Notebook.ipynb` dipakai sebagai notebook utama | Notebook dijalankan dari awal (Restart & Run All) tanpa error | Mengedit teks-teks header agar sesuai, dan memperbaiki struktur notebook |
| 6 | 2026-12-23 | Deepseek V4.1 Flash 1214 | Membuat skrip demo, draf PPT, dan mengaudit repo agar sesuai ketentuan tugas serta tidak ada ketidakkonsistenan atau masalah lain | `docs/DEMO_SCRIPT.md`, `docs/DRAFT_PPT.md` (draf awal 14 slide), dan daftar temuan audit repo | Skrip dan draf PPT dipakai sebagai acuan; temuan audit dipakai untuk perbaikan | Isi skrip dan draf PPT dicocokkan dengan angka di `docs/Notebook.ipynb`; temuan audit dicek ulang terhadap ketentuan tugas dan isi repo | Analisis kasus gagal di slide 11–13 dibiarkan sebagai placeholder untuk saya tulis sendiri; temuan yang belum selesai tetap dicatat |
| 7 | 2026-12-23 | ChatGPT/Codex (GPT-6) | Membuat grafik tiga ablation dari output notebook tersimpan dan menyesuaikan struktur draf PPT dengan tambahan slide AI/etika dan referensi | `outputs/ablation_summary.png`, `docs/DRAFT_PPT.md` (grafik dan slide 14–16) | Grafik dan struktur slide dipakai sebagai draf | Nilai pada grafik dicocokkan dengan tabel output ablation di `docs/Notebook.ipynb`; isi deklarasi AI dicocokkan dengan catatan penggunaan alat | Isi ini tetap perlu diperiksa dan disetujui saya sebelum presentasi |
| 8 | 2026-12-23 | ChatGPT/Codex (GPT-6) | Menyelaraskan draf dengan format 14 slide dan membuat naskah presentasi maksimal 5 menit | `docs/DRAFT_PPT.md`, `docs/PRESENTATION_SCRIPT.md` | Struktur dan naskah dipakai sebagai draf | Durasi dibagi per bagian; naskah dicocokkan dengan urutan slide dan angka notebook | Bagian perbandingan hipotesis dan analisis kasus gagal sengaja dibiarkan sebagai placeholder untuk saya tulis sendiri |

---

## 3. Contoh saran AI yang **salah** (wajib)

**Konteks:** 23-11-2026, saat sedang menganalisis hasil eksperimen compositing dan bertanya mengapa pada dataset saya sendiri `feathering + alpha blending` justru lebih baik daripada metode lain.

**Saran AI:**
> "Kemungkinan utamanya, feathering + alpha blending mempertahankan isi objek lebih baik daripada Poisson pada pasangan yang diuji.
>
> Alpha blending mencampur objek dengan background terutama di sekitar tepi, sesuai nilai alpha. Bagian dalam objek tetap relatif utuh. Poisson, sebaliknya, mengubah piksel berdasarkan gradien di area tempelan; pada objek seperti kotak, proses itu bisa menggeser warna, kontras, atau detail—misalnya teks—sehingga hasilnya makin berbeda dari gambar referensi."

**Mengapa saya awalnya menganggap itu benar:** Jawaban AI itu sesuai dengan teori metode masing-masing: alpha blending memang mencampur terutama di tepi sesuai nilai alpha, sedangkan Poisson memang bekerja berdasarkan gradien di area tempelan. Karena penjelasannya cocok dengan teori yang saya pelajari, saya awalnya mengira itu sudah menjelaskan hasil eksperimen saya.

**Cara saya menemukan kesalahannya:** Saya merasa jawaban itu terlalu umum dan belum benar-benar menjawab mengapa `feathering + alpha blending` hasilnya bagus di dataset saya, sedangkan metode lain hasilnya jelek. Saya lalu melihat langsung gambar objek yang ditempel ke background tanpa processing tambahan apa pun, dan ternyata hasilnya sudah bagus. Dari situ saya menyimpulkan bahwa objek yang saya foto memang memiliki kontras dan pencahayaan yang mirip dengan backgroundnya, dan karena perubahan `feathering + alpha blending` sangat halus, hasil metode itu jadi mirip dengan hasil clipping tanpa metode.

**Mengapa secara teori itu salah:** Penjelasan AI itu hanya menjelaskan mekanisme umum kedua metode, bukan penyebab yang benar-benar terjadi pada data saya. AI mengatribusikan keunggulan `feathering + alpha blending` pada "isi objek yang lebih terjaga" dan pada Poisson yang "menggeser warna/kontras/detail", padahal pada pasangan yang saya uji objek dan background sudah mirip kontras serta pencahayaannya, dan `feathering + alpha blending` hanya mengubah piksel secara sangat halus sehingga hasilnya mendekati clipping biasa. Faktor dominannya adalah kecocokan alami antara objek dan background, bukan karena alpha blending mempertahankan interior lebih baik atau karena Poisson merusak gradien.

**Yang saya lakukan sebagai gantinya:** Saya membandingkan hasil tiap metode dengan objek yang ditempel tanpa metode tambahan (clipping), lalu memeriksa kemiripan kontras dan pencahayaan antara objek dan background. Kesimpulan saya tulis sendiri berdasarkan pengamatan gambar tersebut, bukan berdasarkan penjelasan umum dari AI.

**Pelajaran:** Jawaban AI yang terdengar masuk akal secara teori belum tentu merupakan penyebab yang benar untuk data yang sedang saya hadapi; saya harus memverifikasinya langsung pada gambar dan data eksperimen.

---

## 4. Contoh saran AI yang **saya tolak** (opsional, nilai tambah)

| Saran | Alasan ditolak |
|---|---|
| Mempertahankan data demo sintetis agar `run_all.py` terbukti bisa berjalan, karena saat itu dataset foto asli belum diambil | Data sintetis bukan data tugas yang sesungguhnya. Saya memilih menghapus seluruh data sintetis supaya tidak ada hasil yang terbukti hanya pada data buatan; `run_all.py` harus berjalan dan terbukti pada dataset foto saya sendiri. |

---

## 5. Pernyataan

Saya menyatakan deklarasi ini benar. Seluruh kode yang saya kumpulkan sudah saya
baca, jalankan, dan saya mampu menjelaskan fungsinya. Bagian analisis, hipotesis,
kasus gagal, dan interpretasi hasil saya tulis sendiri tanpa bantuan AI.

Nama: Rafli Djanuar Anangsyah
NRP: 5054241025
Tanggal: 23-12-2026
Tanda tangan / bukti commit: Rafli Djanuar Anangsyah — commit pada 2026-12-23 (lihat `git log -- AI_DECLARATION.md`)

