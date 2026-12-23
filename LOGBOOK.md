# LOGBOOK — Tugas CPMK 4 (Track M: Matting & Compositing)

**NRP:** 5054241025
**Tenggat:** 23 Desember 2026, 23.59 WIB
**Lingkungan:** Windows 11, Python 3.12.6, OpenCV 4.13.0, PyMatting 1.1.16, PyTorch 2.7.1 (CUDA 12.6), GPU RTX 4060 Laptop

Aturan pengisian:
- Satu entri per hari kerja. Tulis **apa yang dikerjakan, apa yang gagal, keputusan apa yang diambil**.
- Jangan menghapus entri lama. Kalau berubah pikiran, tambah entri baru yang merujuk entri lama.
- Bagian yang ditandai `[ISI]` adalah hal yang hanya bisa kamu isi (foto, analisis, interpretasi).
- Analisis kasus gagal dan perbandingan hipotesis vs hasil **tidak boleh** ditulis AI.

---

## Ringkasan status

| Komponen | Status | Bukti |
|---|---|---|
| Pemetaan digit NRP (D1=5, D2=2, D3=0) | ✅ selesai | bagian atas `README.md` |
| Scaffold kode pipeline | ✅ selesai | notebook mandiri `docs/Notebook.ipynb` |
| Uji otomatis (tanpa data tugas) | ✅ 15 tes lulus | `tests/test_smoke.py` (citra uji dibangkitkan di memori) |
| Pembanding deep opsional (ViTMatte) | ✅ kode siap, default mati | pembanding ViTMatte opsional pada pipeline lama (tidak dipakai di notebook) |
| Ablation ≥4 nilai | ✅ 3 jenis ablation | `outputs/tables/ablation_*.csv` |
| **10 foto asli + frame NRP** | ✅ selesai (21-12-2026) | 10 foto di `data/raw/` + 10 frame di `data/frame pendamping/`; EXIF utuh; audit memindai keduanya |
| Dataset dicek (integritas + EXIF) | ✅ selesai (21-12-2026) | lihat entri LOGBOOK 2026-12-21 |
| Ekspor anotasi Roboflow | ✅ selesai (22-12-2026) | `data/roboflow_export/` (COCO-seg, 5 gambar beranotasi); zip sumber sudah dihapus |
| Mask / trimap / alpha GT manual | selesai untuk 4 pasangan inti (22-12-2026) | 5 mask di `data/masks/`; GT alpha 3-level untuk 2 crop 200×200 di `data/gt_alpha/`; trimap dibuat dari `mask` + `band` (file trimap manual tidak dipakai); kandidat refine grey belum diterapkan |
| Foto acuan objek di lokasi target | selesai (22-12-2026) | `kotak_kayu` (acuan #7) dan `kotak_besi` (acuan #10 di meja besi) |
| `data/pairs.csv` | selesai (22-12-2026) | 4 pasangan inti: `anggrek_bata`, `kemoceng_tembok`, `kotak_kayu`, `kotak_besi` |
| Pembanding ViTMatte (ext_) | selesai dijalankan (22-12-2026) | `outputs/tables/deep_comparison.csv`; tidak masuk `METHODS`/ablation |
| ≥3 kasus gagal + analisis | ✅ selesai | 3 kasus ditulis pemilik tugas di `docs/Notebook.ipynb` bagian 7 (`earbuds_paving_notebook`, `anggrek_bata`, `kotak_kayu`); lihat entri Hari 4 |
| ≥5 responden | ✅ selesai (22-12-2026) | 5 responden × 4 pasangan (20 pilihan); total `feather` 11, `feather_harm` 6, `poisson_harm` 3; lihat entri Hari 4 |
| Video demo | berkas diunggah | Tautan YouTube ada di bagian atas `README.md`; durasi sumber sekitar 5 menit 38 detik |
| `.pptx` + `.pdf` | berkas tersedia; isi PPTX sudah diperiksa pemilik tugas | Isi PDF tidak diperiksa dalam audit ini |

---

## 2026-12-16 — Hari 1: riset, scaffold, dan verifikasi pipeline

### Apa yang dikerjakan

1. **Membaca ulang spesifikasi tugas** dan menurunkan parameter dari NRP:
   - D1 = 5 (ganjil) → Track **M** (Matting & Compositing)
   - D2 = 2 (2 mod 3 = 2) → blending kedua **Poisson `cv2.MIXED_CLONE`**
   - D3 = 0 (0 mod 2 = 0) → **closed-form matting** + **trimap buatan sendiri**
2. **Riset literatur 2024–2026** lewat arXiv API (kata kunci: image matting,
   image harmonization, image compositing). Hasil dan alasan pemilihan ditulis di
   `docs/PIPELINE_COMPARISON.md`.
   - Matting: ViTMatte/MEMatte (trimap-guided), SAMA (AAAI 2026), SAM2Matting,
     RenderMatte, PixelMatte, X-Matte, MatAnyone 2.
   - Harmonization: R2R, iPAD.
   - End-to-end composition: Paste2Place, ASAP.
   - Catatan metodologis: ada paper yang menemukan kebocoran train/test di
     iHarmony4 (arXiv 2610.25387), jadi skor benchmark tidak dijadikan dasar tunggal.
3. **Keputusan desain:** pipeline klasik (closed-form + Poisson + Lab mean/std),
   bukan model diffusion/SAM. Alasan: metode wajib tugas memaksa closed-form;
   demo 50% butuh jalan di laptop dosen tanpa unduh bobot; gate K4 butuh kode yang
   bisa dijelaskan baris demi baris. Model 2026 tetap dibahas di slide sebagai pembanding.
4. **Menulis scaffold repo**: modul trimap dan matting (pymatting +
   implementasi sendiri `cf_own`), harmonization, blending,
   metrik, pipeline, eksperimen, visualisasi,
   `run.py` (CLI demo satu citra), `run_all.py` (reproduksi semua tabel).
5. **Uji otomatis** `tests/test_smoke.py` (12 tes). Citra uji dibangkitkan di
   memori oleh fixture (objek bertepi halus di atas layar hijau), jadi tes tidak
   membaca file dari `data/` dan tidak memakai data tugas: trimap 3 level, alpha
   dalam rentang, kecocokan `cf_own` vs pymatting, identitas alpha compositing,
   feathering melebarkan tepi, harmonization menurunkan jarak Lab, Poisson
   MIXED/NORMAL berjalan, koreksi DC, metrik finite, pipeline end-to-end.
6. **Survei responden** (`scripts/survey.py`): panel A/B/C diacak, kunci jawaban
   dipisah dari lembar penilaian, tally otomatis ke CSV + Markdown.

### Masalah yang muncul dan cara mengatasinya

| Masalah | Gejala | Penyebab | Solusi |
|---|---|---|---|
| `np.einsum` di `cf_own` error | `operands could not be broadcast` | urutan indeks salah saat menyusun matriks 3×3 per piksel | ubah ke `"hwik,hwkl,hwjl->hwij"` |
| SSIM gagal di citra grayscale kecil | `IndexError: tuple index out of range` | `channel_axis=2` dipaksa padahal input 2D | pilih `channel_axis` berdasarkan `ndim` |
| Trimap hasil resize bernilai 1.0000001 | pymatting memberi warning "trimap.max() > 1" | interpolasi float | kuantisasi ulang ke 0 / 0.5 / 1 setelah resize |
| Pivot tabel Lab rusak | `piv.columns` jadi MultiIndex salah susun | urutan `reset_index` sebelum rename kolom | rename MultiIndex dulu, baru `reset_index` |
| Harmonization 1.0 membuat objek "melebur" | PSNR turun, kontras tekstur hilang | mean+std penuh menggeser albedo objek ke iluminasi background | default diturunkan ke 0.5; 1.0 tetap tersedia sebagai bahan ablation |
| Poisson menggeser warna dasar objek | badan objek berubah warna, bukan hanya tepi | persamaan Poisson hanya membatasi gradien, nilai absolut diambil dari batas mask | tambah varian `poisson_dc_harm` (offset bertahap, 0 di batas mask) sebagai usulan perbaikan; `poisson_normal_harm` diukur untuk membuktikan DC hilang di kedua mode |

Catatan: `PERFORMANCE WARNING` dari pymatting (incomplete Cholesky gagal) muncul
saat trimap punya sedikit piksel background pasti. Bukan error; pymatting memakai
fallback yang lebih lambat. Hasil tetap valid.

### Keputusan yang diambil hari ini

- Memakai **6 varian compositing** untuk memisahkan efek: `feather`, `feather_harm`,
  `poisson`, `poisson_harm`, `poisson_normal_harm` (pembanding mode), dan
  `poisson_dc_harm` (usulan perbaikan koreksi DC).
- Poisson membuang piksel dengan alpha < 0.5 (di luar mask biner), jadi helai
  rambut/bulu halus hilang. Keputusan: untuk objek bertepi halus, alpha compositing
  tetap dipakai; Poisson dilaporkan sebagai metode wajib + bahan analisis.
- Menghitung **SAD/MSE alpha di koordinat foreground** (sebelum penempatan) agar
  tidak tercemar interpolasi resize.
- **Erosi mask 2 px** sebelum `seamlessClone` untuk mengurangi color bleeding;
  margin 3 px dijaga agar mask tidak menyentuh tepi gambar.
- Harmonization default **0.5**, bukan 1.0 (alasan di tabel masalah di atas).

---

## 2026-12-16 (revisi) — Data demo sintetis dihapus

### Apa yang dikerjakan

- **Menghapus** `data/demo/` (2 scene sintetis), `scripts/make_demo_data.py`, dan
  seluruh isi `outputs/` yang dihasilkan dari data itu.
- **Menghapus fallback**: fungsi pemuatan pasangan pada scaffold Python melempar
  `FileNotFoundError` bila `data/pairs.csv` belum ada. `run_all.py` menangkapnya
  dan berhenti dengan pesan yang menyuruh membuat manifest — tidak ada data
  cadangan yang dipakai diam-diam.
- **Tes tetap 12 dan tetap lulus**, tetapi citra ujinya sekarang dibangkitkan di
  memori di dalam `tests/test_smoke.py` (fixture), bukan file di `data/`.
- Folder output `run.py` diganti dari `outputs/demo/<nama>` menjadi
  `outputs/single/<nama>`; `scripts/survey.py` membaca `outputs/pairs` dan
  `outputs/single`.

### Alasan

- Anda menilai data sintetis itu **tidak mirip data asli** sehingga angkanya
  menyesatkan kalau sampai terbawa ke laporan.
- Selama fallback ada, `run_all.py` bisa "sukses" tanpa satu pun foto sendiri.
  Itu berbahaya untuk kejujuran data dan untuk audit EXIF.

### Verifikasi

- `python -m pytest -q` → 12 tes lulus tanpa file data.
- `python run_all.py` tanpa `data/pairs.csv` → berhenti dengan pesan jelas.

---

## 2026-12-16 (opsional) — Pembanding deep ViTMatte (ext_, bukan pipeline utama)

### Apa yang dikerjakan

- Menambah pembanding ViTMatte pada scaffold Python: wrapper ViTMatte-B/S (trimap-guided) sebagai
  **pembanding alpha** saja. Bobot diunduh ke cache Hugging Face hanya saat
  `--deep` dipakai; repo tidak menyimpan bobot.
- `run.py`/`run_all.py` mendapat flag `--deep {none,vitmatte,vitmatte-small}`
  (default `none`). Tanpa flag: tidak ada impor torch/transformers berat, tidak
  ada unduhan.
- `pipeline.py` menghitung alpha deep pada region unknown yang sama dan menulis
  `alpha_deep.png`, `alpha_compare.png`, `tables/deep_comparison.csv`.
  Composite utama tetap 6 varian klasik (closed-form + Poisson MIXED_CLONE).
- Tes ditambah 3 (total 15), termasuk uji plumbing dengan callable palsu (tanpa
  unduhan) dan uji kegagalan deep yang tidak mematikan pipeline utama.

### Verifikasi

- `python -m pytest -q` → 15 lulus.
- Smoke uji ViTMatte-B di RTX 4060 Laptop 8,6 GB (citra sintetis 1200×900,
  bukan data tugas): load cache ~18 s, forward 1,31 s, puncak VRAM ~3,47 GB,
  forward ke-2 0,47 s. Ini hanya cek teknis; bukan angka laporan.

### Batasan (penting)

- Deep **tidak** menggantikan closed-form/Poisson/harmonization wajib.
- Deep **tidak** masuk ablation.
- Hasil deep baru bermakna setelah dipakai pada foto asli + GT alpha sendiri.

---

## 2026-12-21 — Pengecekan data asli + penyesuaian audit

### Apa yang dikerjakan

- Cek read-only 20 file: 10 foto di `data/raw/` dan 10 frame NRP di
  `data/frame pendamping/`. Semua JPEG valid (PIL verify + load, cv2 decode),
  4608×3456, tidak ada duplikat SHA-256.
- Audit EXIF: 20/20 file ber-EXIF utuh (INFINIX / Infinix X6876, Software
  MediaTek Camera Application, `DateTimeOriginal = DateTimeDigitized = DateTime`
  sesuai nama file, Orientation 1); tidak ada GPS; tidak ada tag edit.
- Semua frame menunjukkan kertas bertuliskan NRP `5054241025` dan tanggal
  `21/12/26` (terbaca). Placeholder NRP di `README.md`, `LOGBOOK.md`,
  `HIPOTESIS.md`, `AI_DECLARATION.md`, dan `docs/PIPELINE_NOTEBOOK_DRAFT.md`
  diisi `5054241025`.
- Konfigurasi audit ditambah agar memindai `data/frame pendamping/`.
  `experiment.audit_data()` sekarang memindai `data/raw/` + `data/frame pendamping/`,
  menambah kolom `folder` dan `is_frame` di `data_audit.csv`, dan melaporkan
  jumlah file per folder di `data_audit.md`.
- `utils.exif_summary()`: buang padding `\x00` pada `Make`/`Model` agar tabel
  audit bersih.
- `README.md`, `data/README.md`, dan `docs/PIPELINE_NOTEBOOK_DRAFT.md`
  diselaraskan dengan lokasi frame dan status data.

### Temuan teknis (bukan analisis hasil)

| Hal | Temuan |
|---|---|
| Jumlah | 10 raw + 10 frame; semua EXIF utuh |
| Sesi | Pagi outdoor 11:23–11:40 WIB (4 foto); malam indoor 19:16–20:03 WIB (6 foto) |
| Pasangan frame | 8 frame diambil setelah foto (9–191 detik); 2 frame diambil lebih dulu (~5 menit): `IMG_20261221_195422_936.jpg` (meja kayu kosong, −339 dtk) untuk `IMG_20261221_200001_894.jpg` dan `IMG_20261221_195451_651.jpg` (kotak di meja kayu, −299 dtk) untuk `IMG_20261221_195950_458.jpg`; isi scene cocok |
| Kandidat objek bertepi halus | `IMG_20261221_191610_481.jpg` (anggrek; pot menyentuh tepi bawah frame) dan `IMG_20261221_192453_615.jpg` (kemoceng; ujung kiri terpotong tepi frame) |
| Kandidat pasangan alami | `IMG_20261221_195950_458.jpg` (kotak di meja kayu) ↔ `IMG_20261221_200001_894.jpg` (meja kayu kosong); `IMG_20261221_200310_211.jpg` (kotak di meja besi) ↔ `IMG_20261221_200224_414.jpg` (meja besi kosong) |
| Kandidat foto acuan | `IMG_20261221_200310_211.jpg` (kotak di lokasi target = meja besi), BG `IMG_20261221_200224_414.jpg` |
| Catatan kualitas | `IMG_20261221_200001_894.jpg` dan `IMG_20261221_112920_256.jpg` berdetail rendah/lembut (cocok sebagai BG, bukan objek utama) |
| Beda pencahayaan | Tersedia lintas sesi (pagi outdoor vs malam indoor); pasangan alami di atas diambil di sesi yang sama sehingga pencahayaannya mirip — pilih pasangan lintas sesi untuk syarat "perbedaan pencahayaan nyata" |
| Belum ada | mask, trimap, GT alpha crop 200×200, `pairs.csv`, survei |

### Keputusan

- File frame tetap di `data/frame pendamping/` (tidak dipindah); audit dan
  dokumentasi yang menyesuaikan.
- Pipeline matting/compositing belum dijalankan pada data ini.

### Verifikasi

- `audit_data()` diuji dengan folder output diarahkan ke temp (tidak menulis ke
  `outputs/` repo): 20 file (10 raw, 10 frame), EXIF 20/20, tidak ada `ext_`.
- Belum ada run `run.py`/`run_all.py` untuk matting/compositing.

---

## 2026-12-21 — Hari 2: pengambilan data

### Foto yang diambil

| # | Nama file | Objek | Lokasi | Kondisi cahaya | Frame NRP? | EXIF terbaca? | Catatan |
|---|---|---|---|---|---|---|---|
| 1 | `IMG_20261221_112350_266.jpg` | Dinding bata putih berlumut + tanah di bawahnya | Outdoor, pagi | Pagi, cahaya alami | Ya — `IMG_20261221_112701_701.jpg` (+191 dtk) | Ya | Permukaan bertekstur; frame diambil 3 mnt 11 dtk setelah foto |
| 2 | `IMG_20261221_112920_256.jpg` | Tembok/dinding putih polos | Outdoor, pagi | Pagi, cahaya alami | Ya — `IMG_20261221_112931_161.jpg` (+11 dtk) | Ya | Detail rendah/lembut; kandidat background |
| 3 | `IMG_20261221_113539_106.jpg` | Case/kotak putih bulat (seperti case TWS) di lantai | Outdoor, trotoar dekat tembok, pagi | Pagi, cahaya alami | Ya — `IMG_20261221_113604_961.jpg` (+25 dtk) | Ya | Ada daun kering di sekitar objek |
| 4 | `IMG_20261221_114011_610.jpg` | Jalan perumahan + mobil putih di kejauhan | Outdoor, jalan, pagi | Pagi, cahaya alami | Ya — `IMG_20261221_114033_426.jpg` (+22 dtk) | Ya | Pemandangan jalan; tanpa objek utama dekat |
| 5 | `IMG_20261221_191610_481.jpg` | Bunga anggrek dalam pot | Indoor, latar dinding krem | Malam, lampu ruangan | Ya — `IMG_20261221_191638_231.jpg` (+28 dtk) | Ya | Kandidat objek bertepi halus (kelopak); pot menyentuh tepi bawah frame |
| 6 | `IMG_20261221_192453_615.jpg` | Kemoceng (dipegang tangan) | Indoor, latar dinding krem | Malam, lampu ruangan | Ya — `IMG_20261221_192530_606.jpg` (+37 dtk) | Ya | Kandidat objek bertepi halus; ujung kiri terpotong tepi frame |
| 7 | `IMG_20261221_195950_458.jpg` | Kotak produk herbal bertulisan 祖大夫 | Indoor, meja kayu + dinding krem | Malam, lampu ruangan | Ya — `IMG_20261221_195451_651.jpg` (−299 dtk, frame diambil lebih dulu) | Ya | Objek kotak; pasangan alami dengan foto #8 |
| 8 | `IMG_20261221_200001_894.jpg` | Meja kayu kosong (tanpa objek) | Indoor, meja kayu + dinding krem | Malam, lampu ruangan | Ya — `IMG_20261221_195422_936.jpg` (−339 dtk, frame diambil lebih dulu) | Ya | Kandidat background / pasangan alami foto #7; detail rendah/lembut |
| 9 | `IMG_20261221_200224_414.jpg` | Meja besi bulat kosong | Indoor, meja besi + dinding abu-abu | Malam, lampu ruangan | Ya — `IMG_20261221_200236_067.jpg` (+12 dtk) | Ya | Kandidat background untuk foto acuan (#10) |
| 10 | `IMG_20261221_200310_211.jpg` | Kotak produk herbal bertulisan 祖大夫 di atas meja besi | Indoor, meja besi + dinding abu-abu | Malam, lampu ruangan | Ya — `IMG_20261221_200319_738.jpg` (+9 dtk) | Ya | Kandidat foto acuan (objek di lokasi target); pasangan alami dengan foto #9 |

Semua foto: JPEG valid 4608×3456, EXIF utuh (INFINIX / Infinix X6876,
MediaTek Camera Application, `DateTimeOriginal = DateTimeDigitized = DateTime`
sesuai nama file, Orientation 1, tanpa GPS/tag edit), tidak ada duplikat SHA-256.
Semua frame menampilkan kertas bertulis NRP `5054241025` dan tanggal `21/12/26`.

Ringkasan komposisi data:

- Objek bertepi halus (≥2): #5 anggrek, #6 kemoceng.
- Pasangan background alami: #7 ↔ #8 (kotak di meja kayu ↔ meja kayu kosong);
  #10 ↔ #9 (kotak di meja besi ↔ meja besi kosong).
- Calon foto acuan: #10 (kotak di meja besi), dengan BG #9.
- Dua sesi pencahayaan berbeda: #1–#4 pagi outdoor, #5–#10 malam indoor.

Cek EXIF setelah copy (tidak menjalankan matting/compositing):

```powershell
python -c "from src import experiment; experiment.audit_data()"   # menulis outputs/tables/data_audit.csv + .md
```

Catatan: `python run_all.py` juga menjalankan audit di akhir, tetapi baru bisa
jalan setelah `data/pairs.csv` ada. Audit 20 file di atas sudah dicek sebelum
manifest dibuat dengan mengarahkan output ke folder temp (lihat entri
2026-12-21 di atas).

### Masalah saat pengambilan

dua frame diambil lebih dulu (~5 menit sebelum foto), yaitu frame untuk foto #7
dan #8. Hal itu terjadi karena perbedaan automatic contrast saat ada objek dan
saat tidak ada objek, yang mengakibatkan perlu mengambil beberapa gambar lagi
sebagai usaha mempertahankan kontras kedua foto tetap sama. Objek pada foto #5
menyentuh tepi bawah dan objek pada foto #6 terpotong tepi kiri. Foto #2 dan #8
berdetail rendah/lembut.

### Keputusan

tetap mempertahankan foto apa adanya, karena nanti bisa melakukan tahap preprocessing.

---

## 2026-12-22 — Anotasi manual Roboflow → mask & GT alpha

### Apa yang dikerjakan

- Mengekstrak `data/Minggu17.v1i.coco-segmentation.zip` ke
  `data/roboflow_export/` lalu menghapus zip sumber. Isi ekspor: 5 gambar
  beranotasi + `train/_annotations.coco.json` + README Roboflow.
- Anotasi manual yang tersedia:
  - `#3` (`case_meja`), `#7` (`kotak_kayu`), `#10` (`kotak_besi`): hanya kelas
    `Foreground` berupa polygon.
  - `#6` (`kemoceng_tembok`): `Foreground` polygon + `grey` brush.
  - `#5` (`anggrek_bata`): `Foreground` polygon + 33 polygon `Background`
    (lubang di dalam objek) + `grey` brush.
  - Kelas `Minggu17` (nama project) diabaikan.
- Menambah `scripts/convert_roboflow.py` untuk mengubah COCO-seg menjadi:
  - `data/masks/<nama>.png` (mask biner objek, 1200×900),
  - `data/gt_alpha/<nama>_full.png` (alpha manual penuh 0/128/255, 1200×900),
  - `data/gt_alpha/<nama>_crop.png` (hanya kotak crop 200×200 yang berisi alpha).
- Aturan konversi kelas:
  - `foreground_bersih = foreground − background` (lubang tetap ada di objek).
  - `grey_bersih = grey − foreground_bersih` (grey tidak boleh menimpa
    foreground yang sudah bolong, tetapi grey di dalam lubang background tetap
    dipertahankan).
  - Mask objek = `foreground_bersih ∪ grey_bersih`; grey di dalam lubang tetap
    masuk mask, lubang yang tidak tertutup grey tetap hitam.
  - GT alpha: foreground = 255, grey-only = 128, background/lainnya = 0;
    foreground menimpa grey. Pengurangan dilakukan sebagai operasi himpunan
    (mask boolean), bukan pengurangan nilai piksel.
  - Anotasi `grey` berupa COCO compressed RLE di-decode dengan `pycocotools`;
    polygon di-rasterkan dengan `cv2.fillPoly`.
  - Resize 4608×3456 → 1200×900 memakai `INTER_AREA` + ambang `>127`, sama
    dengan `read_mask` di pipeline.
- Menambah `pycocotools>=2.0` ke `requirements.txt`.

### Hasil konversi

| Pasangan | Mask: fg / grey / hole (px) | Alpha penuh 0 / 128 / 255 (px) | Crop 200×200 `(x0,y0,x1,y1)` | Unknown ∩ crop | GT crop di unknown 0 / 128 / 255 |
|---|---:|---:|---|---:|---:|
| `anggrek_bata` (#5) | 322.170 / 7.940 / 5.685 | 749.893 / 7.937 / 322.170 | (850, 300, 1050, 500) | 21.890 px | 8.916 / 2.329 / 10.645 |
| `kemoceng_tembok` (#6) | 186.796 / 31.902 / 0 | 861.302 / 31.902 / 186.796 | (700, 340, 900, 540) | 13.315 px | 4.179 / 4.395 / 4.741 |

Mask lain: `kotak_kayu` 108.919 px, `case_meja` 67.420 px, `kotak_besi`
25.108 px (foreground saja, tanpa grey).

### Kandidat refine alpha area `grey`

- GT alpha dari Roboflow saat ini hanya 3 level (0/128/255), sehingga seluruh
  area brush `grey` bernilai 128.
- Menambah `scripts/refine_grey_alpha.py`: mempertahankan wilayah `grey` manual,
  lalu menghitung alpha per piksel dari kemiripan warna dengan foreground pasti
  dan background pasti terdekat di ruang Lab:
  `alpha = d(BG) / (d(FG) + d(BG))` (piksel mirip background → 0, mirip
  foreground → 1, campuran/buram → di antaranya).
- Skrip default hanya menulis kandidat + preview ke `outputs/grey_alpha/`
  (di-ignore) dan **tidak** menimpa GT manual; `--apply` belum dijalankan.
  Statistik kandidat pada piksel grey: `anggrek_bata` mean 85,5 (7.937 px;
  0 = 163, 255 = 8), `kemoceng_tembok` mean 76,8 (31.902 px; 0 = 2.816,
  255 = 48).
- Catatan kejujuran: jika kandidat ini diterapkan, nilai opacity di dalam
  wilayah `grey` menjadi **semi-otomatis** (wilayah tetap anotasi manual,
  nilainya dihitung program) dan harus dicatat sebagai keterbatasan di laporan.

### Masalah yang muncul dan cara mengatasinya

| Masalah | Gejala | Penyebab | Solusi |
|---|---|---|---|
| Grey di lubang background ikut terbuang | Area grey di sekitar lubang #5 hilang | Konversi awal mengurangkan grey terhadap `foreground_bersih` **dan** `background` | Grey hanya dikurangkan terhadap `foreground_bersih`; grey di dalam lubang dipertahankan; skrip dijalankan ulang |
| `ModuleNotFoundError: No module named 'src'` | `scripts/convert_roboflow.py` gagal saat dipanggil langsung | Root repo belum masuk `sys.path` | Tambah `sys.path.insert(0, ...)` di awal skrip |
| Anotasi brush `grey` bukan polygon | `segmentation` berupa dict RLE | Brush Roboflow diekspor sebagai compressed RLE | Decode dengan `pycocotools.mask.decode` |

### Keputusan

- Simpan ekspor Roboflow di `data/roboflow_export/` sebagai sumber anotasi
  manual; zip sumber tidak disimpan.
- GT alpha yang dipakai pipeline saat ini tetap versi manual 3-level
  (0/128/255); kandidat refine grey menunggu persetujuan sebelum `--apply`.
- Istilah objek #6 diseragamkan menjadi **kemoceng** (menggantikan sebutan
  "bulu hias" di entri lama).
- Perubahan anotasi (ekspor Roboflow, mask, GT alpha, skrip konversi/refine,
  `requirements.txt`, `README.md`) di-stage ke git; commit dilakukan terpisah
  setelah manifest/smoke test siap.

### Verifikasi

- `python scripts/convert_roboflow.py` sukses untuk 5 gambar; file zip
  `data/Minggu17.v1i.coco-segmentation.zip` sudah tidak ada.
- `python scripts/refine_grey_alpha.py` (mode preview) sukses untuk
  `anggrek_bata` dan `kemoceng_tembok`; GT manual belum berubah.
- Belum ada run `run_all.py` pada data asli (`data/pairs.csv` belum dibuat).

---

## 2026-12-22 — Hari 3: anotasi & eksperimen final

### Anotasi

| Nama | Mask | Trimap (file/band) | Alpha GT crop | Ukuran crop |
|---|---|---|---|---|
| `anggrek_bata` (#5 → #1) | `data/masks/anggrek_bata.png` | tanpa file; dibentuk dari mask + band 15 px | `data/gt_alpha/anggrek_bata_crop.png` | 200×200 `(850,300)–(1050,500)` |
| `kemoceng_tembok` (#6 → #2) | `data/masks/kemoceng_tembok.png` | tanpa file; dibentuk dari mask + band 15 px | `data/gt_alpha/kemoceng_tembok_crop.png` | 200×200 `(700,340)–(900,540)` |
| `kotak_kayu` (#7 → #8) | `data/masks/kotak_kayu.png` | tanpa file; dibentuk dari mask + band 7 px | — (tanpa GT alpha) | — |
| `kotak_besi` (#10 → #9) | `data/masks/kotak_besi.png` | tanpa file; dibentuk dari mask + band 7 px | — (tanpa GT alpha) | — |
| `earbuds_paving_notebook` (#3 → #4; hanya notebook) | polygon COCO untuk `IMG_20261221_113539_106.jpg` dibaca di notebook; tanpa file mask | tanpa file; dibentuk dari mask + band 7 px | — (tanpa GT alpha) | — |

### Eksperimen

- [x] `HIPOTESIS.md` sudah di-commit sebelum run ini (bukti: `git log -1 -- HIPOTESIS.md` → `96fa307`, 2026-12-22 05:59:48 +0700)
- [x] `python run_all.py --deep vitmatte` sukses tanpa error (4 pasangan inti + ablation + audit)
- [x] `outputs/tables/metrics_summary.md` diperiksa
- [x] Ablation dijalankan (band, feather, harmonize)
- [ ] Angka di `HIPOTESIS.md` bagian 3 dibandingkan dengan hasil → **tulis sendiri**

### Catatan teknis

- Parameter notebook: `TRIMAP_BAND=7`, `FEATHER_SIGMA=2.0`, `HARMONIZE_STRENGTH=0.5`, `POISSON_ERODE=2`, `MAX_SIDE_ALPHA=600`; band per pasangan di `data/pairs.csv` (15 px untuk `anggrek_bata`/`kemoceng_tembok`, 7 px untuk `kotak_kayu`/`kotak_besi`).
- Varian compositing yang dijalankan di notebook: `feather`, `feather_harm`, `poisson`, `poisson_harm`, `poisson_normal_harm`, `poisson_dc_harm`; Poisson memakai mask `alpha>0.5` yang di-erode 2 px.
- Pasangan khusus notebook: `earbuds_paving_notebook` ditambahkan di notebook (tidak ada di `data/pairs.csv`), tanpa GT alpha dan tanpa reference, serta tidak disurvei; mask dari polygon COCO; penempatan mempertahankan ukuran relatif objek pada koordinat asli.
- Waktu proses `run_all.py`: total rata-rata 9.93 detik, maksimum 21.28 detik (`outputs/tables/timing.csv`). Waktu matting ablation band di notebook: 0.12→14.57 detik (`anggrek_bata`) dan 0.05→4.81 detik (`kemoceng_tembok`) untuk band 3→31 (angka dari output notebook; waktu bergantung mesin).

---

## 2026-12-23 — Hari 4: kasus gagal & survei

### Kasus gagal yang dianalisis (tulisan pemilik tugas, disalin dari `docs/Notebook.ipynb` bagian 7)

| # | Pasangan | Gejala | Penyebab (teori) | Perbaikan yang dicoba | Hasil |
|---|---|---|---|---|---|
| 1 | `earbuds_paving_notebook` | Case putih hampir hilang pada hasil `poisson_mixed`; `NORMAL_CLONE` juga menghasilkan case yang pudar/berbayang. Feather-harmonized masih menampilkan objek. | Kemungkinan gradien objek yang halus serta mask biner Poisson tidak mempertahankan warna/isi objek dengan baik. | — (tidak dicatat per kasus) | `NORMAL_CLONE` juga pudar/berbayang; feather-harmonized masih menampilkan objek. |
| 2 | `anggrek_bata` | `poisson_mixed` tampak menggelapkan dan memecah detail bunga dibanding feather-harmonized. | — (tidak dicatat per kasus); catatan pemilik tugas: tidak ada reference komposit untuk mengukur besar error, jadi ini kegagalan visual pada output yang tersimpan. | — (tidak dicatat per kasus) | Kegagalan visual pada output yang tersimpan; tidak ada reference komposit untuk mengukur besar error. |
| 3 | `kotak_kayu` | Teks/tepi kotak tampak berbayang atau berubah setelah clone; skor turun dari feather-harmonized 21.336 dB / 0.9298 SSIM menjadi 19.159 dB / 0.8868 untuk mixed dan 19.600 dB / 0.8964 untuk normal. | — (tidak dicatat per kasus) | Varian `poisson_dc_harm` (lihat "Perubahan yang dicoba dan hasilnya" di notebook bagian 7) | DC menaikkan skor sedikit dibanding mixed pada kayu (19.159→19.250 dB), tetapi tetap di bawah feather-harmonized. |

Daftar perubahan yang dicoba dan hasilnya (tulisan pemilik tugas) disalin juga ke `HIPOTESIS.md` bagian 6.

### Survei

| Responden | Tanggal | Jumlah pasangan dinilai | Catatan |
|---|---|---|---|
| r01 | 2026-12-22 | 4 | 4 pilihan tercatat pada formulir |
| r02 | 2026-12-22 | 4 | 4 pilihan tercatat pada formulir |
| r03 | 2026-12-22 | 4 | 4 pilihan tercatat pada formulir |
| r04 | 2026-12-22 | 4 | 4 pilihan tercatat pada formulir |
| r05 | 2026-12-22 | 4 | 4 pilihan tercatat pada formulir |

Jawaban mentah: `data/survey/Survei Evaluasi Kualitas Image Compositing (Responses) - Form Responses 1.csv`.
ID r01-r05 mengikuti urutan baris responden di CSV; nama/inisial tidak disalin ke logbook.
Pilihan dipetakan ke metode memakai `data/survey_cards/labels.json`:

| Pasangan | Alpha + feather | Alpha + feather + harmonization | Poisson MIXED + harmonization |
|---|---:|---:|---:|
| anggrek_bata | 3 | 1 | 1 |
| kemoceng_tembok | 4 | 0 | 1 |
| kotak_kayu | 3 | 1 | 1 |
| kotak_besi | 1 | 4 | 0 |
| **Total** | **11** | **6** | **3** |

Hasil ini hanya menggambarkan lima responden dan empat kartu komposit yang disurvei. Secara keseluruhan feather paling banyak dipilih; pengecualian yang menonjol adalah kotak besi, ketika feather-harmonized memperoleh 4 dari 5 suara. (Disalin dari `docs/Notebook.ipynb` bagian 7.)

---

## 2026-12-24 — Hari 5: unggah video dan audit berkas akhir

### Yang dikerjakan

- Video demo diunggah ke YouTube dan tautannya ditambahkan ke bagian atas `README.md`.
- Berkas video tetap tersedia di repo melalui Git LFS; integritas objek LFS diperiksa.
- Audit berkas akhir menemukan PPTX dan PDF tersedia. Pemilik tugas mengonfirmasi isi PPTX sudah benar; isi PDF tidak diperiksa dalam audit ini.
- README dan logbook diselaraskan dengan konfirmasi pemilik tugas tentang presentasi.

### Yang belum selesai

- Verifikasi wajah, suara, screen recording, dan penjelasan fungsi inti pada video.
- Latihan demonstrasi input baru serta perubahan satu parameter.

---

## Jurnal keputusan (ringkas, untuk slide "lesson learned")

| Tanggal | Keputusan | Alternatif yang ditolak | Alasan |
|---|---|---|---|
| 2026-12-16 | Pipeline klasik (closed-form + Poisson + Lab) | diffusion matting (PixelMatte/X-Matte), SAM-based (SAMA) | metode wajib + reproducible + explainability |
| 2026-12-16 | Harmonization default 0.5 | 1.0 | 1.0 menekan kontras objek (melebur) |
| 2026-12-16 | Erosi mask 2 px sebelum Poisson | tanpa erosi | mengurangi color bleeding dari gradien background |
| 2026-12-16 | Tidak ada data cadangan/demo; `run_all.py` wajib `data/pairs.csv` | mempertahankan data sintetis sebagai fallback | data sintetis tidak merepresentasikan foto asli dan bisa menyesatkan angka |
| 2026-12-16 | ViTMatte sebagai pembanding alpha opsional (`--deep`, ext_) | menjadikan model deep sebagai pipeline utama / mengganti closed-form | metode wajib + explainability + demo 50% menuntut pipeline klasik; deep hanya pembanding pada region unknown yang sama |
| 2026-12-22 | `poisson_dc_harm` diganti menjadi perbaikan seam: background sekitar objek dihaluskan (sigma 5 px) + crossfade hasil Poisson ke composite alpha+feather+harmonization pada pita 1 px | offset DC per kanal di interior (prototipe awal) | uji pada dua pasangan kotak menunjukkan crossfade seam menaikkan PSNR_mask lebih konsisten; tetap memakai `cv2.MIXED_CLONE` dan merupakan usulan perbaikan, bukan metode wajib |
| 2026-12-22 | Ablation dijalankan pada pasangan pertama + pasangan ber-referensi pertama | hanya pasangan pertama (tanpa referensi) | feather/harmonization perlu PSNR/SSIM terhadap foto acuan selain ΔLab |
| 2026-12-22 | Model ViTMatte dilepas (unload) setelah tiap pasangan saat `--deep` | memuat model sekali di awal | RAM 12 GB dipakai bersama solver closed-form; tanpa unload pasangan berikutnya gagal alokasi memori |

---

## 2026-12-22 — Catatan teknis eksperimen final (bukan interpretasi)

> Bagian ini hanya mencatat fakta teknis yang dijalankan; analisis kasus gagal,
> perbandingan hipotesis vs hasil, interpretasi ablation, dan penilaian responden
> tetap ditulis sendiri oleh pemilik tugas.

### Yang dijalankan

- `data/pairs.csv`: 4 pasangan (`anggrek_bata`, `kemoceng_tembok`, `kotak_kayu`,
  `kotak_besi`); 2 pasangan ber-referensi (`kotak_kayu` acuan #7, `kotak_besi`
  acuan #10); 2 pasangan ber-GT alpha crop 200×200 (`anggrek_bata`,
  `kemoceng_tembok`).
- `python run_all.py --deep vitmatte` sukses untuk 4 pasangan + ablation + audit.
- Output: `outputs/tables/metrics_summary.md`, `metrics_per_pair.csv`,
  `alpha_accuracy.csv`, `lab_stats.csv`, `timing.csv`,
  `ablation_{band,feather,harmonize}_*.csv`,
  `deep_comparison.csv`, `data_audit.csv/.md`; gambar
  `outputs/pairs/<nama>/grid.png`, `zoom.png`, `alpha_compare.png` (deep);
  grafik `outputs/figures/ablation_*.png`.
- `python -m pytest -q`: 15 lulus.

### Perubahan kode teknis

- Fungsi placement pada scaffold Python: `scale=None` dihitung otomatis dari
  bounding box alpha objek (fill 55%), offset dijaga agar bbox objek berjarak
  3 px dari tepi kanvas; referensi penuh memakai `scale=1.0`, `offset=(0,0)`.
- Pipeline pada scaffold Python: kotak zoom `critical_region` dihitung pada koordinat kanvas
  (`alpha_canvas`), bukan koordinat FG; varian `poisson_dc_harm` memakai
  `dc_fix=True` dengan `DEFAULT_SEAM_BAND=1.0`, `DEFAULT_SEAM_SIGMA=5.0`,
  `feather_sigma=pair.feather`.
- Fungsi Poisson pada scaffold Python: pusat ROI `seamlessClone` memakai pusat
  bounding box mask; mode perbaikan `dc_fix` menghaluskan background lokal,
  lalu crossfade hasil Poisson dengan composite alpha di pita tepi.
- Eksperimen pada scaffold Python: ablation dijalankan pada pasangan pertama dan pasangan
  ber-referensi pertama; array besar hasil non-target dipangkas untuk menghemat
  RAM; fungsi unload ViTMatte pada scaffold Python melepas bobot ViTMatte + cache CUDA setelah tiap
  pasangan saat `--deep`.
- Label metode pada scaffold Python:["poisson_dc_harm"] = "Poisson MIXED+harm+seam"`;
  `DEFAULT_DC_BAND` diganti `DEFAULT_SEAM_BAND=1.0` & `DEFAULT_SEAM_SIGMA=5.0`.
- `README.md`: deskripsi varian perbaikan dan cakupan ablation diselaraskan.

### Catatan data/eksperimen yang perlu diketahui saat menulis analisis

- GT alpha tetap versi manual 3-level (0/128/255); `refine_grey_alpha.py --apply`
  tidak dijalankan.
- Uji coba trimap dengan area `grey` dimasukkan sebagai unknown (rfg=2, rbg=2/10/15)
  sudah dicoba dan tidak dipakai; `pairs.csv` tetap memakai `mask + band`.
- Eksposur pasangan alami #7/#8 dan #10/#9 berbeda (kamera auto-exposure);
  data mentah tidak diubah.
- Semua angka aktual ada di `outputs/tables/`; halaman ini sengaja tidak menyalin
  interpretasi atau kesimpulan hipotesis.

---

## 2026-12-23 — Catatan teknis eksekusi bersih notebook

- `docs/Notebook.ipynb` dijalankan ulang dari awal (Restart & Run All) pada seluruh data final: 25 sel kode telah dijalankan, tanpa output error; 3 sel kasus gagal menampilkan gambar.
- Ditemukan `cv2.seamlessClone` mengubah buffer `mask` di tempat. Sel 6.1 diperbaiki mengirim `mask.copy()` ke panggilan `MIXED_CLONE` dan `NORMAL_CLONE`, lalu notebook dijalankan ulang bersih; metrik sel 6.3 dan 6.6 sekarang selaras.
- Markdown notebook diselaraskan dengan output eksekusi bersih (angka H1–H6, waktu H2, pembulatan H5, status, keterbatasan); `docs/PIPELINE_NOTEBOOK_DRAFT.md` disinkronkan dengan notebook.
- `HIPOTESIS.md` bagian 6 diisi dengan menyalin tulisan pemilik tugas di `docs/Notebook.ipynb` bagian 7; `LOGBOOK.md` status, Hari 3, Hari 4, dan tally survei (11/6/3) diisi/dikoreksi.




