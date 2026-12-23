# Draf Rancangan PPT — Tugas CPMK 4 (Track M)

**NRP:** `5054241025`  
**Total:** 14 slide, template `IF_PPT_Template_1`  
**Aturan:** slide 13 memuat deklarasi AI dan etika; slide 14 memuat kesimpulan dan referensi.  
**Sumber angka:** output `docs/Notebook.ipynb` (jangan campur dengan angka `outputs/tables/` yang berbeda run).  
**Tanda `[TULIS SENDIRI]`:** evaluasi hipotesis vs hasil dan analisis tiga kasus gagal harus kamu tulis sendiri sesuai ketentuan tugas.

---

## Slide 1 — Judul

**Judul:** Matting & Compositing dengan Closed-Form Matting dan Poisson `MIXED_CLONE`

**Teks:**
- Tugas CPMK 4 — Track M
- Visi Komputer
- [Nama Lengkap]
- NRP 5054241025

**Gambar/visual:**
- Layout judul dari template `IF_PPT_Template_1`.
- Opsional: 1 crop komposit `kotak_besi` / `anggrek_bata` hasil `feather_harm` dari output notebook sel 21.

---

## Slide 2 — Penugasan NRP

**Judul:** Penugasan NRP

**Teks:**
- **D1 = 5** → Track M: Matting & Compositing
- **D2 = 2** → Poisson `cv2.MIXED_CLONE`
- **D3 = 0** → Closed-form matting + trimap sendiri
- Metode wajib: closed-form matting, alpha blending + feathering, harmonisasi Lab mean/std, Poisson `MIXED_CLONE`

**Gambar/visual:**
- Diagram tiga kotak: `5 → Track M`, `2 → MIXED_CLONE`, `0 → Closed-form + trimap`
- Small code label: `estimate_alpha_cf(...)` dan `cv2.seamlessClone(..., cv2.MIXED_CLONE)`

---

## Slide 3 — Data Personal

**Judul:** Data Personal: 10 Foto + Frame NRP

**Teks:**
- 10 foto asli, EXIF utuh, dipotret 21 Desember 2026
- 4 pasangan inti + 1 pasangan tambahan khusus notebook (`earbuds_paving_notebook`)
- 2 pasangan lintas sesi, 2 latar bertekstur, 2 foto acuan
- Survei: 5 responden, urutan kartu diacak, 4 pasangan inti

**Gambar/visual:**
- Kolase 10 foto dari `data/raw/` + 10 frame NRP dari `data/frame pendamping/`
- Susun 2 baris × 5 kolom atau 5 baris × 2 kolom; tiap sel foto + frame NRP-nya.

---

## Slide 4 — Hipotesis Awal

**Judul:** Hipotesis Awal (sebelum eksperimen)

**Teks:**
- **H1:** Harmonisasi Lab membantu pasangan lintas sesi dan memperbaiki persepsi.
- **H2:** Band trimap lebih lebar menurunkan error alpha, tetapi menambah waktu.
- **H3:** Sigma feather sekitar 1–2 px memberi kompromi terbaik.
- **H4:** Harmonisasi menurunkan jarak mean Lab, tetapi strength tinggi dapat menurunkan kemiripan.
- **H5:** Poisson harmonized unggul di kotak keras; koreksi DC membantu sebagian.
- **H6:** Tepi halus/latar sulit lebih rentan artefak daripada kotak di latar halus.

**Gambar/visual:**
- Badge kecil: `HIPOTESIS.md` — commit `96fa307`, 22 Des 2026 05:59 WIB.
- Tidak perlu gambar; gunakan dua kolom kartu H1–H3 dan H4–H6.

---

## Slide 5 — Metode: Teori dan Persamaan

**Judul:** Dasar Teori dan Persamaan

**Teks (3 kolom):**
- **Matting:** `I = αF + (1−α)B`; trimap: FG=1, BG=0, unknown=0.5.
  Closed-form: `L_U α_U = −R α_K` dari matting Laplacian `L`.
- **Harmonisasi Lab:** `F_target = (F_Lab − μ_F) ⊙ (σ_B/σ_F) + μ_B`, rasio std dibatasi 0.6–1.6.
  `F_h = (1−s)F + sF_target`, default `s = 0.5`.
- **Poisson:** `min_f ∬_Ω |∇f − v|²`, dengan `Δf = div v` di Ω dan `f|∂Ω = B|∂Ω`.
  `MIXED_CLONE` memilih gradien terkuat per piksel.
- **Alpha blending:** `C = α_f F_h + (1−α_f)B`, `α_f = G_σ * α`.

**Gambar/visual:**
- Tidak perlu gambar raster; gunakan 3 kartu persamaan.
- Opsional ikon kecil: trimap → alpha, kurva Gaussian, medan gradien.

---

## Slide 6 — Pipeline dan Implementasi

**Judul:** Pipeline dan Implementasi

**Teks:**
- Alur: `foto + mask → trimap → closed-form α → estimasi F → penempatan → feathering → harmonisasi Lab → Poisson MIXED_CLONE → evaluasi`
- Default: `band = 7` (pasangan kotak) / `15` (pasangan ber-GT), `feather σ = 2`, `harmonize = 0.5`, `poisson erode = 2`
- Varian: `feather`, `feather_harm`, `poisson`, `poisson_harm` (wajib), `poisson_normal_harm`, `poisson_dc_harm`
- Reproduksi: `python run_all.py`

**Gambar/visual:**
- Diagram alur horizontal 6 kotak: `Input + Mask → Trimap → Alpha CF → Foreground → Feathering/Harmonisasi → Poisson & Evaluasi`.
- Tulis nama fungsi pada kotak: `estimate_alpha_cf`, `estimate_foreground_ml`, `cv2.seamlessClone`.

---

## Slide 7 — Hasil Kuantitatif

**Judul:** Hasil Kuantitatif

**Teks:**
- **Alpha GT (hanya 2 pasangan):**

| Pasangan | SAD (0..255) | MSE (0..255) | MAE (0..1) |
|---|---:|---:|---:|
| anggrek_bata | 588063.56 | 2756.56 | 0.1054 |
| kemoceng_tembok | 554296.06 | 3451.39 | 0.1633 |

- **PSNR (dB) / SSIM:**

| Metode | kotak_kayu | kotak_besi |
|---|---:|---:|
| `feather_harm` | 21.336 / 0.9298 | 27.621 / 0.9058 |
| Poisson `mixed` | 19.406 / 0.9013 | 26.908 / 0.8959 |
| Poisson `normal` | 19.865 / 0.9132 | 26.918 / 0.8960 |
| Poisson `DC` | 21.318 / 0.9301 | 27.616 / 0.9057 |

**Gambar/visual:**
- Dua tabel di atas; opsional grafik batang kecil PSNR untuk `kotak_kayu` dan `kotak_besi`.
- Footer kecil: `GT alpha hanya untuk anggrek & kemoceng; reference hanya untuk kayu & besi.`

---

## Slide 8 — Hasil Kualitatif dan Survei

**Judul:** Hasil Kualitatif dan Survei (5 Responden)

**Teks:**
- Grid perbandingan: `feather_harm` vs Poisson `MIXED_CLONE` vs Poisson `NORMAL_CLONE`.
- Survei: 5 responden × 4 kartu = 20 suara; urutan kartu diacak.
- **Total suara:** `feather` 11 • `feather_harm` 6 • `poisson_harm` 3.
- **Per pasangan (feather / feather_harm / poisson_harm):** anggrek 3/1/1 • kemoceng 4/0/1 • kayu 3/1/1 • besi 1/4/0.

**Gambar/visual:**
- Grid komposit 4 pasangan inti: screenshot output notebook sel 23 (crop 4 kolom pasangan inti; baris: harmonized, mixed, normal).
- Zoom tepi kritis: `outputs/pairs/kemoceng_tembok/zoom.png` atau `outputs/pairs/kotak_kayu/zoom.png`.
- Grafik batang kecil total suara: `feather` 11, `feather_harm` 6, `poisson_harm` 3.

---

## Slide 9 — Ablation

**Judul:** Ablation: Band, Feather, dan Harmonization

**Teks:**
- **Band trimap `[3, 7, 15, 31]`:** MAE anggrek turun `0.1625 → 0.1060` di band 15 lalu sedikit naik; kemoceng turun `0.2596 → 0.1557` sampai band 31. **Interpretasi:** band lebar membantu MAE, tetapi menambah waktu (`0.135 → 15.801` dtk; `0.049 → 5.382` dtk) dan piksel unknown.
- **Feather σ `[0, 1, 2, 4, 8]`:** edge sharpness turun (anggrek `0.2148 → 0.0948`; kemoceng `0.1128 → 0.0699`). Skor reference tertinggi ada di `σ=0`: kayu `21.364 / 0.9320`; besi `27.637 / 0.9060`. **Interpretasi:** feather lebih besar menghaluskan tepi, tetapi tidak meningkatkan skor reference.
- **Harmonization `[0, 0.25, 0.5, 0.75, 1]`:** ΔLab mean L1 turun (anggrek `19.082 → 9.540`; kemoceng `53.102 → 26.551` pada `s=0.5`), sedangkan skor reference tertinggi ada di `s=0`. **Interpretasi:** mean Lab makin dekat, tetapi kemiripan terhadap reference tidak otomatis membaik.

**Gambar/visual:**
- Pakai grafik tiga panel [`outputs/ablation_summary.png`](../outputs/ablation_summary.png), dibuat dari output tersimpan di `docs/Notebook.ipynb` tanpa menjalankan ulang notebook.
- Panel H2 menampilkan MAE alpha untuk anggrek dan kemoceng. Panel H3 menampilkan edge sharpness untuk kedua pasangan. Panel H4 menampilkan jarak mean Lab untuk kedua pasangan.
- Runtime closed-form tetap disebutkan dalam teks; grafik menampilkan MAE agar tren error alpha mudah dibaca.

---

## Slide 10 — Hipotesis vs Hasil

**Judul:** Hipotesis vs Hasil

**Teks (tabel ringkas; isi sendiri):**

| Hipotesis | Penilaian berdasarkan hasil | Bukti dari eksperimen |
|---|---|---|
| H1 | [TULIS SENDIRI] | [TULIS SENDIRI] |
| H2 | [TULIS SENDIRI] | [TULIS SENDIRI] |
| H3 | [TULIS SENDIRI] | [TULIS SENDIRI] |
| H4 | [TULIS SENDIRI] | [TULIS SENDIRI] |
| H5 | [TULIS SENDIRI] | [TULIS SENDIRI] |
| H6 | [TULIS SENDIRI] | [TULIS SENDIRI] |

**Gambar/visual:**
- Tidak perlu gambar; gunakan badge warna: kuning = campuran/sebagian, merah = tidak didukung, abu-abu = belum dinilai.

---

## Slide 11 — Kasus Gagal 1

**Judul:** Kasus Gagal 1 — `earbuds_paving_notebook`

**Teks:**
- **Gejala:** [TULIS SENDIRI dari gambar zoom; pasangan ini tidak memiliki GT/reference.]
- **Penyebab teori:** [TULIS SENDIRI; kaitkan artefak yang terlihat dengan teori metode.]
- **Perubahan yang dicoba dan hasil:** [TULIS SENDIRI dari eksperimen yang benar-benar dijalankan.]

**Gambar/visual:**
- Screenshot output notebook sel 41 (3 panel: `feather_harm`, Poisson `mixed`, Poisson `normal`).
- Tambahkan crop/zoom area case putih dari panel yang sama.

---

## Slide 12 — Kasus Gagal 2 dan 3

**Judul:** Kasus Gagal 2–3 — `anggrek_bata` dan `kotak_kayu`

**Teks:**
- **Anggrek:** [TULIS SENDIRI gejala pada zoom, penyebab teori, perubahan yang dicoba, dan hasilnya.]
- **Kotak kayu:** skor PSNR/SSIM `feather_harm` 21.335/0.9297, `mixed` 19.406/0.9013, dan `normal` 19.865/0.9132. [TULIS SENDIRI analisis visual/teori dan perubahan yang dicoba.]

**Gambar/visual:**
- Screenshot dan zoom `anggrek_bata` di bagian atas; screenshot dan zoom `kotak_kayu` di bagian bawah atau dua kolom.
- Jelaskan tiap kasus secara singkat; isi semua bagian analisis sendiri sesuai ketentuan tugas.

---

## Slide 13 — Deklarasi AI dan Etika

**Judul:** Deklarasi AI dan Etika

**Teks:**
- Alat yang dipakai: Deepseek V4.1 Flash 1214 untuk scaffolding/debugging; ChatGPT/Codex (GPT-6) untuk grafik ablation dan penataan slide.
- AI membantu debugging kode, penyusunan struktur presentasi, dan pembuatan grafik ablation dari angka output notebook yang tersimpan.
- Hasil grafik dicocokkan dengan tabel output notebook. Foto wajib dibuat sendiri, bukan dihasilkan AI.
- Rincian alat, bagian yang dibantu, verifikasi, dan contoh saran AI yang keliru ada di `AI_DECLARATION.md`.
- Foto menggunakan data personal; orang yang terlihat hanya ditampilkan dengan izin. Hasil dan keterbatasan dilaporkan sesuai data eksperimen.

**Gambar/visual:**
- Ringkasan singkat; jangan tampilkan tabel log AI yang padat.

---

## Slide 14 — Kesimpulan dan Referensi

**Judul:** Kesimpulan

**Teks:**
- Pipeline wajib sesuai NRP berjalan: closed-form matting + trimap sendiri, alpha blending/feathering, harmonisasi Lab mean/std, Poisson `MIXED_CLONE`.
- Pada dua pasangan ber-reference, `feather_harm` unggul PSNR/SSIM; semua varian Poisson berada di bawahnya.
- Survei 5 responden (20 suara): `feather` 11, `feather_harm` 6, `poisson_harm` 3.
- Harmonisasi menurunkan ΔLab; band lebih lebar menambah waktu; feather besar mengaburkan tepi.
- **Referensi:**
  - Levin, Lischinski, & Weiss (2008), “A Closed-Form Solution to Natural Image Matting,” *IEEE TPAMI*.
  - Pérez, Gangnet, & Blake (2003), “Poisson Image Editing,” *ACM Transactions on Graphics*.
  - Germer et al. (2020), “PyMatting: A Python Library for Alpha Matting,” *Journal of Open Source Software*.
  - Reinhard et al. (2001), “Color Transfer between Images,” *IEEE Computer Graphics and Applications*.
  - *Tugas CPMK 4 Visi Komputer*, EA234503, Institut Teknologi Sepuluh Nopember (2026).

**Gambar/visual:**
- Tidak perlu gambar; teks besar dan ringkas.

---

