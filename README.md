# Tugas CPMK 4 — Visi Komputer
## Track M: Image Matting & Compositing

**NRP: 5054241025** → tiga digit terakhir `D3 D2 D1 = 0 2 5`

| Digit | Aturan | Hasil |
|---|---|---|
| **D1 = 5** | ganjil → Track **M** | Matting & Compositing (bukan inpainting) |
| **D2 = 2** | 2 mod 3 = 2 | Blending kedua: **Poisson `cv2.MIXED_CLONE`** |
| **D3 = 0** | 0 mod 2 = 0 | **Closed-form matting** (pymatting) + **trimap buatan sendiri** |

Metode yang **wajib** ada dan sudah diimplementasikan di repo ini:

1. Ekstraksi alpha matte dengan **closed-form matting** (`src/matting.py`).
2. **Alpha blending + feathering** sebagai baseline (`src/blending.py`).
3. **Harmonization** dengan mencocokkan **mean dan std per kanal Lab** (`src/harmonize.py`).
4. **Poisson blending `cv2.MIXED_CLONE`** sebagai metode pembanding kedua (`src/blending.py`).

Opsional (tidak dinilai sebagai metode wajib): **ViTMatte-B sebagai pembanding
alpha** lewat `--deep vitmatte` (`src/deep.py`). Hasilnya masuk tabel `ext_`
terpisah dan tidak pernah menggantikan pipeline klasik.

Ringkasan spesifikasi tugas ada di `Ringkasan_Matting_Compositing_Inpainting_Tugas_CPMK4.md`,
perbandingan pipeline modern (2024–2026) dan alasan pemilihan ada di
[`docs/PIPELINE_COMPARISON.md`](docs/PIPELINE_COMPARISON.md).

---

## 1. Struktur repositori

```
.
├── run.py                     # demo satu citra (untuk live demo unseen input)
├── run_all.py                 # reproduksi semua tabel + gambar dari manifest
├── requirements.txt
├── data/
│   ├── raw/                   # 10 foto asli (EXIF utuh)
│   ├── frame pendamping/      # 10 foto frame NRP + tanggal (ikut diaudit)
│   ├── masks/                 # mask biner foreground
│   ├── trimaps/               # trimap buatan sendiri (opsional, 0/128/255)
│   ├── gt_alpha/              # anotasi alpha manual (crop 200x200)
│   ├── backgrounds/           # background target
│   ├── survey/                # lembar & hasil penilaian responden
│   ├── pairs.example.csv      # contoh manifest -> copy ke pairs.csv
│   └── pairs.csv              # manifest eksperimen (kamu isi)
├── src/
│   ├── config.py              # path, seed, default parameter
│   ├── utils.py               # I/O aman (Unicode), seed, audit EXIF
│   ├── trimap.py              # trimap dari mask, GrabCut, validasi
│   ├── matting.py             # closed-form (pymatting) + implementasi sendiri
│   ├── harmonize.py           # mean/std Lab, laporan selisih statistik
│   ├── blending.py            # placement, feather blend, Poisson (MIXED/NORMAL/perbaikan seam)
│   ├── metrics.py             # SAD/MSE alpha, PSNR/SSIM/LPIPS, timer
│   ├── pipeline.py            # orkestrasi 1 pasangan FG/BG
│   ├── experiment.py          # tabel, ablation, audit data
│   ├── deep.py                # pembanding ViTMatte opsional (ext_, default mati)
│   └── figures.py             # grid, crop zoom, grafik ablation
├── scripts/
│   ├── convert_roboflow.py    # ekspor COCO-seg manual -> mask/GT alpha
│   ├── refine_grey_alpha.py   # refine alpha area grey per piksel (kandidat)
│   └── survey.py              # lembar penilaian acak + tally
├── tests/test_smoke.py
├── docs/
│   ├── PIPELINE_COMPARISON.md # riset pipeline 2024–2026 + rekomendasi
│   └── DEMO_SCRIPT.md         # skenario live demo + antisipasi Q&A
├── LOGBOOK.md                 # WAJIB diisi progresnya
├── HIPOTESIS.md               # WAJIB ditulis SEBELUM eksperimen
├── AI_DECLARATION.md          # WAJIB, termasuk 1 contoh saran AI yang salah
└── outputs/                   # hasil (tidak di-commit)
```

---

## 2. Instalasi

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows
pip install -r requirements.txt
```

Butuh Python 3.10+ (diuji di 3.12). API yang dipakai:

- `pymatting.estimate_alpha_cf` → closed-form matting (Levin et al., PAMI 2008)
- `pymatting.estimate_foreground_ml` → estimasi warna foreground (menghindari halo)
- `cv2.seamlessClone(..., cv2.MIXED_CLONE)` → Poisson blending (Pérez et al., SIGGRAPH 2003)

> Catatan: `run_all.py` pertama kali dijalankan akan lebih lambat beberapa detik
> karena numba/pymatting melakukan kompilasi JIT dan LPIPS mengunduh bobot
> AlexNet (~233 MB, disimpan di cache torch — **jangan** di-commit).
>
> `transformers` hanya dibutuhkan untuk flag opsional `--deep`. Bobot ViTMatte
> (~0,4 GB) baru diunduh saat flag itu dipakai dan disimpan di cache Hugging
> Face, **bukan** di repo.

---

## 3. Menyiapkan data (bagian yang paling menentukan nilai)

### 3.1 Foto wajib

- **Minimal 10 foto asli**, dipotret sendiri, di kampus ITS dan/atau lingkungan pribadi.
- **Setiap foto punya 1 frame pendamping**: kertas berisi **NRP + tanggal**, diambil di lokasi yang sama.
- Simpan file **asli** (bukan hasil kiriman WhatsApp/Telegram) di `data/raw/`; frame NRP boleh di `data/raw/` atau `data/frame pendamping/`; EXIF harus utuh.
- Jika ada orang lain di foto: minta izin dan tulis pernyataan izin di bagian bawah README ini.
- Data dari internet/dataset/AI hanya pembanding, nama file **diawali `ext_`**.

Cek otomatis: `python run_all.py` menjalankan audit (memindai `data/raw/` dan
`data/frame pendamping/`) dan menulis `outputs/tables/data_audit.csv` + `.md`
(jumlah file, EXIF terbaca, tanggal, kamera).

### 3.2 Kondisi sulit yang wajib ada (Track M)

- **≥2 foto objek bertepi halus**: rambut, bulu, kain tipis, daun.
- **≥2 pasangan foreground–background dengan perbedaan pencahayaan nyata**
  (dalam vs luar ruangan, siang vs malam).
- **≥1 foto acuan**: objek yang sama benar-benar dipotret di lokasi target
  (ini ground truth untuk PSNR/SSIM/LPIPS komposit).

### 3.3 Anotasi per pasangan

| File | Cara membuat |
|---|---|
| `data/masks/<nama>.png` | mask biner objek (putih = objek). Bisa dari seleksi manual (GIMP/Photoshop) atau `trimap.grabcut_mask` untuk kasus cepat |
| `data/trimaps/<nama>.png` (opsional) | trimap 3 level: hitam = background pasti, putih = foreground pasti, abu-abu = unknown |
| `data/gt_alpha/<nama>_crop.png` | alpha manual **hanya di dalam crop 200×200** (PNG grayscale, ukuran sama dengan foto FG). Titik-titik ini acuan SAD/MSE |
| `data/raw/ref_<nama>.jpg` | foto acuan objek di lokasi target |
| `data/backgrounds/<nama>.jpg` | background target |

**Dua cara membuat trimap** (pilih salah satu per baris manifest):

1. **Dari mask + band** (paling cepat): isi kolom `mask` saja, atur `band`.
   Program melakukan erode/dilate: `band` piksel di sekitar tepi menjadi unknown.
2. **File trimap sendiri**: isi kolom `trimap`. Ini yang paling "manual" dan
   nilainya untuk tugas: kamu bisa membuat unknown band selebar/sebentuk yang kamu mau,
   termasuk mengikuti helai rambut.

### 3.4 Manifest `data/pairs.csv`

Copy `data/pairs.example.csv` → `data/pairs.csv`, lalu isi satu baris per pasangan:

| Kolom | Isi |
|---|---|
| `name` | nama pendek (jadi nama folder output) |
| `fg`, `bg` | path relatif dari root repo |
| `mask`, `trimap` | isi salah satu; kalau `trimap` diisi, `band` diabaikan |
| `gt_alpha` | alpha manual untuk metrik SAD/MSE |
| `reference` | foto acuan (untuk PSNR/SSIM/LPIPS) |
| `gt_crop_x0..y1` | kotak 200×200 tempat anotasi alpha dibuat |
| `band` | lebar unknown band trimap (default 7) |
| `feather` | sigma feathering (default 2.0) |
| `harmonize` | kekuatan harmonization 0..1 (default 0.5) |
| `scale` | skala penempatan; kosong = otomatis (≈55% tinggi kanvas) |
| `offset_x`, `offset_y` | posisi kiri-atas; kosong = tengah |
| `matting` | `cf` (pymatting) atau `cf_own` (implementasi sendiri) |

---

## 4. Menjalankan

```bash
# 0) prasyarat: foto + mask sudah ada, dan data/pairs.csv sudah diisi
#    (template: data/pairs.example.csv ; panduan: data/README.md)

# 1) reproduksi penuh (semua baris manifest + ablation + audit)
python run_all.py

# 2) demo satu citra (ini yang dipakai saat live demo unseen input)
python run.py --fg data/raw/fg_rambut_001.jpg --bg data/backgrounds/its_siang.jpg \
              --mask data/masks/rambut_001.png --band 7 --feather 2

# 2b) opsional: tambah pembanding alpha ViTMatte (ext_, di luar metode wajib)
python run_all.py --deep vitmatte
python run.py --fg ... --bg ... --mask ... --deep vitmatte

# 2c) opsional: lihat kandidat alpha kontinu untuk area `grey` manual
#     (default hanya menulis preview/kandidat ke outputs/grey_alpha/)
python scripts/refine_grey_alpha.py
# ...setelah kandidat disetujui, timpa GT manual:
python scripts/refine_grey_alpha.py --apply

# 3) uji otomatis (memakai citra uji yang dibangkitkan di memori, tidak butuh foto)
pytest -q

# 4) penilaian responden (urutan panel diacak)
python scripts/survey.py make --n 5
# ...isi kolom choice (A/B/C) di data/survey/votes.csv...
python scripts/survey.py tally
```

`run_all.py` **tidak punya data cadangan**. Kalau `data/pairs.csv` belum ada,
perintah berhenti dengan pesan yang menyuruhmu membuat manifest dulu.

Semua parameter yang mungkin diminta dosen saat demo ada di CLI:

| Flag | Efek yang harus kamu bisa prediksi |
|---|---|
| `--band` | unknown band makin lebar → matting makin lama, SAD biasanya turun lalu mendatar |
| `--feather` | tepi makin halus; terlalu besar → objek "berkabut", detail hilang |
| `--harmonize` | 0 = tanpa koreksi; 1.0 = pencocokan mean+std penuh (bisa memudarkan warna objek) |
| `--scale`, `--offset` | object placement (ukuran & posisi) |
| `--matting cf_own` | implementasi closed-form sendiri (lebih lambat, untuk verifikasi) |
| `--poisson-erode` | 0 = tanpa erosi mask (rawan color bleeding); 2 = default; besar = tepi menjauh dari batas |
| `--max-side` | batas resolusi proses; turun = cepat, detail tepi hilang |
| `--deep vitmatte` | pembanding alpha deep (ext_) di region unknown yang sama; **tidak** mengubah composite wajib dan tidak masuk ablation |

---

## 5. Output yang dihasilkan `run_all.py`

```
outputs/
├── pairs/<nama>/
│   ├── grid.png              # FG, trimap, alpha, tiap metode, referensi
│   ├── zoom.png              # crop 3x di tepi paling kritis
│   ├── alpha.png, trimap.png, fg_estimated.png
│   ├── alpha_deep.png, alpha_compare.png   # hanya dengan --deep
│   └── composite_<metode>.png
├── tables/
│   ├── metrics_per_pair.csv  # semua metrik per pasangan
│   ├── metrics_summary.md    # tabel rata-rata per metode (bahan slide 7)
│   ├── alpha_accuracy.csv    # SAD/MSE alpha di wilayah unknown
│   ├── lab_stats.csv         # selisih statistik Lab FG vs BG sebelum/sesudah
│   ├── timing.csv            # waktu per tahap + perangkat
│   ├── ablation_band_*.csv   # ablation lebar trimap (≥4 nilai)
│   ├── ablation_feather_*.csv
│   ├── ablation_harmonize_*.csv
│   ├── deep_comparison.csv   # hanya dengan --deep (tabel ext_ terpisah)
│   ├── data_audit.csv/.md    # bukti 10 foto + EXIF
│   └── metrics_summary.csv
└── figures/
    └── ablation_*.png        # grafik metrik vs parameter
```

### 5.1 Enam varian compositing (supaya bisa memisahkan efek)

Setiap pasangan menghasilkan 6 komposit. Tujuannya agar satu komponen bisa
disalahkan/dipuji secara terpisah, bukan mencampur semuanya lalu menebak.

| Kunci | Isi | Yang diuji |
|---|---|---|
| `feather` | alpha + feathering, **tanpa** harmonization | baseline wajib |
| `feather_harm` | baseline + harmonization Lab | efek harmonization |
| `poisson` | `MIXED_CLONE`, tanpa harmonization | efek blending murni |
| `poisson_harm` | `MIXED_CLONE` + harmonization | **metode wajib lengkap (D2=2)** |
| `poisson_normal_harm` | `NORMAL_CLONE` + harmonization | pembanding mode clone |
| `poisson_dc_harm` | `MIXED_CLONE` + harmonization + perbaikan seam/DC | **usulan perbaikan** |

Yang perlu kamu pahami dan siap dijelaskan:

1. **`MIXED_CLONE` memilih gradien terkuat per piksel.** Pada objek yang
   permukaannya hampir seragam, gradien background menang hampir di semua piksel,
   sehingga badan objek berubah menjadi warna/gradien background. Ini yang harus
   kamu cari dan tunjukkan pada fotomu sendiri sebagai kasus gagal — bukan bug.
2. **Semua varian Poisson kehilangan komponen DC.** Solver hanya dibatasi gradien;
   nilai absolut ditentukan dari batas mask (warna background). Karena itu
   `poisson_normal_harm` juga pudar, hanya berbeda pada gradien yang dipakai.
3. **`poisson_dc_harm` menambal kelemahan itu** sebagai usulan perbaikan:
   background di sekitar objek dihaluskan lebih dulu (sigma 5 px) supaya gradien
   objek menang di `MIXED_CLONE` dan DC tidak tertarik ke warna background; lalu
   hasil Poisson di-crossfade ke composite alpha+feather+harmonization pada pita
   sempit di tepi mask (`seam band` 1 px, `DEFAULT_SEAM_BAND`). Bagian dalam objek
   memakai warna/detail aslinya, sambungan luar tetap memakai hasil Poisson.
   Nilai default ini dipilih dari uji grid kecil pada dua pasangan kotak
   (sigma 3–20, band 0.5–3 px) dan dipakai global untuk semua pasangan.
   Hasilnya menaikkan PSNR_mask dibanding `poisson_harm` (lihat
   `outputs/tables/metrics_summary.md`), tetapi karena pita crossfade sangat
   sempit hasil akhirnya dekat dengan `feather_harm`; ini bukan Poisson murni di
   seluruh interior dan bukan pengganti metode wajib `poisson_harm`. Versi awal
   yang mencoba offset DC per kanal pada interior sudah dicoba dan ditinggalkan
   karena tidak mengembalikan detail yang hilang serta rawan halo.
4. **Tepi halus (rambut/bulu) hilang di semua varian Poisson**, karena
   `seamlessClone` mengembalikan background untuk piksel di luar mask biner
   (alpha < 0.5). Untuk objek bertepi halus, alpha compositing memang lebih tepat;
   ini salah satu temuan yang harus kamu bahas di laporan.

### 5.2 Pembanding deep (opsional, `ext_`)

`--deep vitmatte` menjalankan **ViTMatte-B** (trimap-guided) satu kali per
pasangan, memakai **trimap buatanmu sendiri**. Yang dibandingkan hanya alpha
pada region unknown yang sama:

| Keluaran | Isi |
|---|---|
| `alpha_deep.png` | alpha hasil ViTMatte |
| `alpha_compare.png` | closed-form vs deep vs selisih vs GT vs trimap |
| `tables/deep_comparison.csv` | `sad_cf`, `sad_deep`, `mse_*`, `mae01_*`, `delta_sad`, `winner`, `t_deep_s` |

Aturan yang dijaga:

- **Bukan metode wajib.** Composite, tabel utama, dan ablation tetap 100% dari
  closed-form + Poisson `MIXED_CLONE`. Deep tidak pernah masuk `METHODS`.
- **Tidak dijalankan diam-diam.** Tanpa `--deep`, tidak ada impor torch berat,
  tidak ada unduhan bobot, dan tidak ada kolom tambahan.
- **Bobot tidak di-commit.** Unduhan pertama ~0,4 GB ke cache Hugging Face.
  Di RTX 4060 Laptop 8,6 GB, terukur ~3,5 GB VRAM dan ~1,3 s forward pertama
  untuk 1200×900 (pemanasan; panggilan berikutnya ~0,5 s).
- **Gagal pun tidak mematikan pipeline.** Kalau bobot/GPU bermasalah,
  `deep_row["error"]` diisi dan composite wajib tetap selesai.
- Alternatif lebih ringan: `--deep vitmatte-small`.

---

## 6. Definisi metrik (supaya bisa dijelaskan saat demo)

| Metrik | Rumus / cara | Catatan |
|---|---|---|
| **SAD alpha** | `Σ|α − α_gt|` dengan α diskalakan 0..255, dihitung **hanya di piksel unknown** trimap (∩ crop anotasi) | SAD adalah jumlah, jadi **tidak** sebanding antar-luas region; lihat juga `mae01` (mean absolute error 0..1) |
| **MSE alpha** | `mean((α − α_gt)²) × 255²` di region yang sama | sama seperti paper matting (skala 255) |
| **PSNR** | `10·log10(1 / MSE)` pada citra 0..1 | dihitung untuk seluruh citra dan untuk bbox objek (`PSNR_mask`) |
| **SSIM** | `skimage.metrics.structural_similarity`, `data_range=1` | `SSIM_mask` = pada crop bbox objek |
| **LPIPS** | AlexNet, input [-1,1] | butuh `torch` + `lpips`; kalau tidak tersedia kolomnya `n/a` |
| **ΔLab** | `|mean_FG − mean_BG|` dan `|std_FG − std_BG|` per kanal L,a,b | dibuktikan menurun setelah harmonization |
| **Waktu** | `time.perf_counter()` per tahap, dilaporkan rata-rata + maksimum | sertakan perangkat (`metrics.device_info()`) |

Kenapa harmonization default `0.5`, bukan `1.0`? Karena pencocokan **mean dan std penuh**
pada objek bertekstur di atas background halus akan menekan kontras dan menggeser
warna objek ke warna background (objek "melebur"). Nilai 1.0 tetap tersedia lewat
`--harmonize 1.0` dan justru dipakai sebagai bahan analisis/ablation. Ini keputusan
desain yang harus kamu jelaskan, bukan disembunyikan.

---

## 7. Ablation (wajib ≥1 parameter, ≥4 nilai)

`run_all.py` otomatis menjalankan tiga ablation:

1. **Lebar unknown band trimap** `[3, 7, 15, 31]` → SAD/MSE alpha, fraksi unknown, waktu matting.
2. **Sigma feathering** `[0, 1, 2, 4, 8]` → PSNR/SSIM dan ketajaman tepi.
3. **Kekuatan harmonization** `[0, 0.25, 0.5, 0.75, 1.0]` → ΔLab dan PSNR/SSIM.

Ablation dijalankan pada pasangan pertama manifest **dan** pasangan ber-referensi
pertama (file diberi akhiran nama pasangan), supaya ablation feather/harmonization
memiliki PSNR/SSIM terhadap foto acuan selain metrik ΔLab.

Interpretasi ada di grafik `outputs/figures/ablation_*.png` — **tulis interpretasinya
sendiri** di laporan (jangan pakai AI untuk bagian analisis).

---

## 8. Reproducibility

- Seluruh tabel/gambar dibuat oleh satu perintah: `python run_all.py`.
- **Seed tetap** `2026` (`src/config.py`, dipasang oleh `utils.set_seed`).
- Tidak ada bobot model yang disimpan di repo; LPIPS mengunduh bobot AlexNet
  otomatis ke cache torch. Kalau butuh model lain, tulis skrip unduhnya, jangan commit bobotnya.
- Citra diproses dengan batas `--max-side 1200` agar waktu dan memori dapat diprediksi.

---

## 9. Peringatan yang aman diabaikan

- `PERFORMANCE WARNING: Thresholded incomplete Cholesky decomposition failed ...`
  dari pymatting. Artinya preconditioner Cholesky gagal dan pymatting memakai
  fallback yang lebih lambat. Hasil tetap valid; ini muncul saat trimap punya
  sangat sedikit piksel background pasti (mis. objek memenuhi frame).
- `UserWarning: The parameter 'pretrained' is deprecated` dari torchvision
  (dipicu lpips). Tidak memengaruhi hasil.

---

## 10. Checklist sebelum submit (tenggat 23 Desember 2026, 23.59 WIB)

- [ ] 10 foto asli + 10 frame NRP di `data/raw/` dan `data/frame pendamping/`, EXIF utuh, hasil audit dicek
- [ ] ≥2 objek bertepi halus, ≥2 pasangan beda pencahayaan, ≥1 foto acuan
- [ ] `data/pairs.csv` lengkap, `python run_all.py` sukses dari kondisi bersih
- [ ] `HIPOTESIS.md` sudah di-commit **sebelum** eksperimen (cek `git log`)
- [ ] `LOGBOOK.md` terisi progres (minimal sampai minggu berikutnya)
- [ ] `AI_DECLARATION.md` lengkap + 1 contoh saran AI yang salah & cara memperbaikinya
- [ ] ≥3 kasus gagal (gambar + zoom + penyebab teori + usulan perbaikan) — **tulis sendiri**
- [ ] Ablation ≥4 nilai + grafik + interpretasi
- [ ] ≥5 responden, urutan diacak, jumlah suara dilaporkan
- [ ] Video ≤8 menit (wajah+suara, screen recording, 1 fungsi dijelaskan baris demi baris)
- [ ] `.pptx` + `.pdf` sesuai template `IF_PPT_Template_1` (14 slide)
- [ ] Bisa menjalankan `python run.py --fg ... --bg ... --mask ...` pada input baru
      tanpa melihat catatan, dan bisa mengubah 1 parameter sambil memprediksi dampaknya

---

## 11. Etika dan penggunaan AI

- AI **boleh** untuk menulis/men-debug kode dan memahami materi, **wajib** dideklarasikan
  di `AI_DECLARATION.md`.
- AI **dilarang** membuat foto data wajib, menulis analisis kasus gagal, dan menulis
  perbandingan hipotesis vs hasil.
- Kamu harus mampu menjelaskan seluruh kode saat demo. Jika tidak, komponen
  implementasi (K4) dibatasi maksimal "Cukup" — jadi jangan pakai bagian kode yang
  tidak kamu pahami.

### Pernyataan izin foto

> _(isi setelah mengambil foto)_ Saya, …………… (NRP 5054241025), menyatakan bahwa seluruh
> foto di `data/raw/` dipotret sendiri. Orang lain yang muncul di foto telah memberi
> izin lisan/tertulis untuk digunakan dalam tugas ini: …………………………………………

---

## 12. Referensi utama

- Levin, Lischinski, Weiss. *A Closed-Form Solution to Natural Image Matting*. PAMI 2008.
- Pérez, Gangnet, Blake. *Poisson Image Editing*. SIGGRAPH 2003.
- Germer et al. *PyMatting: A Python Library for Alpha Matting*. JOSS 2020.
- Reinhard et al. *Color Transfer between Images*. IEEE CG&A 2001 (dasar pencocokan mean/std Lab).
- Perbandingan pipeline terbaru (SAM-based, diffusion matting, end-to-end compositing):
  lihat [`docs/PIPELINE_COMPARISON.md`](docs/PIPELINE_COMPARISON.md).
