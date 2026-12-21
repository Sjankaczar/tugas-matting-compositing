# Tugas CPMK 4 — Track M (Matting & Compositing)

**NRP:** `5054241025`  
**Track:** M (Matting & Compositing)  
**Sumber kode:** repo ini (`src/`, `run.py`, `run_all.py`)  
**Status draft:** markdown notebook-draft (untuk dikonversi ke `.ipynb`)

> Draft ini sengaja ditulis “mirip notebook”: ada heading, penjelasan markdown, sel kode `In [ ]`, dan sel output `Out [ ]` (teks/gambar). Sel yang butuh data asli ditandai; jalankan setelah `data/pairs.csv` dan foto asli siap.

---

## 1. Identitas Tugas (NRP -> Metode)

Aturan NRP `D3 D2 D1 = 0 2 5`:

| Digit | Aturan | Hasil |
|---|---|---|
| D1 = 5 | ganjil -> Track M | Matting & Compositing |
| D2 = 2 | 2 mod 3 = 2 | Poisson `cv2.MIXED_CLONE` |
| D3 = 0 | 0 mod 2 = 0 | Closed-form matting + trimap buatan sendiri |

Metode wajib yang harus ada di pipeline utama:
1. **Closed-form matting** (Levin et al., 2008) -> alpha matte.
2. **Alpha blending + feathering** (baseline).
3. **Harmonization** mean+std per kanal **Lab**.
4. **Poisson blending `cv2.MIXED_CLONE`** (wajib D2=2).

Pembanding opsional (`ext_`, bukan metode wajib): **ViTMatte** lewat flag `--deep`.
Deep tidak menggantikan composite utama dan tidak masuk ablation.

---

## 2. Setup Lingkungan

Jalankan dari root repo.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Catatan:
- `run_all.py` pertama kali bisa lebih lambat (JIT numba/pymatting, unduhan bobot LPIPS).
- `transformers` hanya untuk `--deep` (opsional). Bobot ViTMatte diunduh ke cache Hugging Face saat dipakai, bukan ke repo.

### 2.1 Import Modul Repo

**In [1]:**
```python
# Setup path (jalankan dari root repo; jika dari docs/, naik satu level)
from pathlib import Path
import sys

ROOT = Path.cwd().resolve()
if ROOT.name.lower() == "docs":
    ROOT = ROOT.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

print("ROOT:", ROOT)
print("Ada src/:", (ROOT / "src").is_dir())
```

**Out [1] (contoh):**
```text
ROOT: C:\Users\Rafli\Documents\kodin\python\kompis\Minggu 17
Ada src/: True
```

### 2.2 Import Pipeline & Konfigurasi

**In [2]:**
```python
import numpy as np
import pandas as pd
import cv2

from src import (
    config, utils, trimap as trimap_mod, matting, harmonize,
    blending, metrics, figures, pipeline, experiment,
)

print("SEED             :", config.SEED)
print("MAX_SIDE         :", config.MAX_SIDE)
print("DEFAULT_BAND     :", config.DEFAULT_BAND)
print("DEFAULT_FEATHER  :", config.DEFAULT_FEATHER)
print("DEFAULT_HARMONIZE:", config.DEFAULT_HARMONIZE)
print("DEFAULT_POISSON_ERODE:", config.DEFAULT_POISSON_ERODE)
print("DEFAULT_DC_BAND  :", config.DEFAULT_DC_BAND)
print("METHODS          :", config.METHODS)
```

**Out [2] (dari kode aktual):**
```text
SEED             : 2026
MAX_SIDE         : 1200
DEFAULT_BAND     : 7
DEFAULT_FEATHER  : 2.0
DEFAULT_HARMONIZE: 0.5
DEFAULT_POISSON_ERODE: 2
DEFAULT_DC_BAND  : 15
METHODS          : ('feather', 'feather_harm', 'poisson', 'poisson_harm', 'poisson_normal_harm', 'poisson_dc_harm')
```

### 2.3 Seed & Info Perangkat

**In [3]:**
```python
utils.set_seed(config.SEED)  # set random/numpy/cv2/torch seed
device = metrics.device_info()
device
```

**Out [3] (contoh, akan berbeda per mesin):**
```python
{
    'platform': 'Windows-11-...',
    'processor': '...',
    'python': '3.12.x',
    'torch': '...',
    'gpu': 'NVIDIA ... / cpu-only',
    'opencv': '4.x.x'
}
```

---

## 3. Data & Manifest

### 3.1 Struktur Folder Data

```text
data/
  raw/                # >=10 foto asli (EXIF utuh)
  frame pendamping/   # frame NRP+tanggal per foto (EXIF utuh; ikut diaudit)
  masks/              # mask biner foreground (putih=objek)
  trimaps/            # trimap buatan sendiri 0/128/255 (opsional)
  gt_alpha/           # GT alpha manual crop 200x200 (untuk SAD/MSE)
  backgrounds/        # background target
  survey/             # lembar & hasil responden
  pairs.csv           # manifest eksperimen (WAJIB, copy dari pairs.example.csv)
```

Aturan minimum:
- >=10 foto objek asli + **frame bukti NRP+tanggal** per foto (EXIF jangan di-strip).
  Frame boleh disimpan di `data/raw/` atau `data/frame pendamping/`; audit memindai keduanya.
- >=2 kasus tepi halus (rambut/bulu/daun/blur).
- >=2 pasangan FG/BG beda pencahayaan nyata.
- >=1 foto acuan objek yang sama di lokasi target (PSNR/SSIM/LPIPS).
- Data internet/AI berawalan `ext_` dan tidak dihitung sebagai data utama.

> **Status data (21-12-2026):** 10 foto di `data/raw/` + 10 frame di `data/frame pendamping/`; semua EXIF utuh (Infinix X6876, 4608×3456). Mask, trimap, GT alpha, dan `pairs.csv` belum dibuat.

### 3.2 Cek Manifest

**In [4]:**
```python
manifest = config.PAIRS_CSV
print("Manifest:", manifest)
print("Ada manifest?:", manifest.exists())

# Contoh template kolom
example = pd.read_csv(config.DATA / "pairs.example.csv", dtype=str, keep_default_na=False)
example.columns.tolist()
```

**Out [4] (contoh):**
```text
Manifest: C:\...\Minggu 17\data\pairs.csv
Ada manifest?: False/True
['name','fg','bg','mask','trimap','gt_alpha','reference','gt_crop_x0','gt_crop_y0','gt_crop_x1','gt_crop_y1','band','feather','harmonize','scale','offset_x','offset_y','matting','notes']
```

### 3.3 Muat Pasangan Eksperimen

`experiment.load_pairs()` akan **error** jika `data/pairs.csv` belum ada (ini memang perilaku repo, tidak ada data fallback).

**In [5]:**
```python
if manifest.exists():
    pairs = experiment.load_pairs(manifest)
    print("Jumlah pasangan:", len(pairs))
    display(pairs[0])
else:
    pairs = []
    print("Belum ada data/pairs.csv. Salin dari data/pairs.example.csv lalu isi path foto asli.")
```

**Out [5] (contoh saat manifest ada):**
```text
Jumlah pasangan: N
Pair(name='...', fg='...', bg='...', mask='...', trimap=None, gt_alpha='...', reference='...', gt_crop=(...), band=7, feather=2.0, harmonize=0.5, scale=None, offset=None, matting='cf', poisson_erode=2, notes='...')
```

Kolom manifest yang dipakai `pipeline.pair_from_row`:

| Kolom | Wajib? | Makna |
|---|---|---|
| `name` | ya | id pasangan/output |
| `fg`, `bg` | ya | path foreground/background |
| `mask` / `trimap` | salah satu | sumber trimap; `trimap` meng-override `band` |
| `gt_alpha` | opsional | GT alpha untuk SAD/MSE |
| `reference` | opsional | foto acuan untuk PSNR/SSIM/LPIPS |
| `gt_crop_x0..y1` | opsional | crop evaluasi alpha |
| `band, feather, harmonize, scale, offset_x, offset_y` | opsional | parameter pipeline |
| `matting` | opsional | `cf` (default) / `cf_own` |
| `poisson_erode` | opsional | erosi mask sebelum seamlessClone |
| `notes` | opsional | catatan kondisi/kasus gagal |

---

## 4. Pipeline Satu Pasangan (End-to-End)

Fungsi utama: `pipeline.run_pair(pair, ...)`.

Urutan aktual:
1. Baca FG/BG, resize `max_side`.
2. Ambil trimap (file / mask+band / alpha FG / GrabCut fallback).
3. Estimasi alpha closed-form.
4. (Opsional) alpha deep pembanding (tidak mengubah composite).
5. Estimasi foreground (decontamination).
6. Placement ke kanvas BG.
7. Harmonization Lab (mean/std).
8. Buat 6 composite.
9. Hitung metrik alpha + komposit.
10. Simpan gambar + kembalikan row/timers.

### 4.1 Pilih/Buat Pair

**In [6]:**
```python
# Opsi A: ambil dari manifest
# pair = pairs[0]

# Opsi B: buat manual (untuk demo 1 citra)
pair = pipeline.Pair(
    name="contoh_rambut",
    fg="data/raw/fg_rambut_001.jpg",
    bg="data/backgrounds/its_siang.jpg",
    mask="data/masks/rambut_001.png",      # atau trimap="data/trimaps/....png"
    gt_alpha="data/gt_alpha/rambut_001_crop.png",   # opsional
    reference="data/raw/ref_rambut_001.jpg",        # opsional
    band=config.DEFAULT_BAND,
    feather=config.DEFAULT_FEATHER,
    harmonize=config.DEFAULT_HARMONIZE,
    scale=None,       # None -> auto
    offset=None,      # None -> tengah
    matting="cf",     # "cf" atau "cf_own"
    poisson_erode=config.DEFAULT_POISSON_ERODE,
)
pair
```

**Out [6] (contoh):**
```text
Pair(name='contoh_rambut', fg='data/raw/fg_rambut_001.jpg', ..., matting='cf', poisson_erode=2, notes='')
```

---

## 5. Langkah 1 — Baca Citra & Resize

Kode aktual (`src/utils.py`):
- `read_rgb`: decode Unicode-safe (`np.fromfile`+`imdecode`), BGR->RGB, float32 0..1, resize.
- `read_rgba`: ambil alpha bila PNG RGBA.
- `read_mask`: grayscale -> bool (>127).
- `read_alpha`: grayscale -> float 0..1.
- `resize_max_side`: hanya mengecilkan (INTER_AREA), aspek rasio dipertahankan.

**In [7]:**
```python
# Sesuaikan path ke file nyata sebelum menjalankan.
fg_rgb, fg_alpha_in = utils.read_rgba(pair.fg_path)
fg_rgb = utils.resize_max_side(fg_rgb, config.MAX_SIDE)
bg = utils.read_rgb(pair.bg_path, max_side=config.MAX_SIDE)

print("fg_rgb:", fg_rgb.shape, fg_rgb.dtype, fg_rgb.min(), fg_rgb.max())
print("bg    :", bg.shape, bg.dtype)
print("alpha dari FG RGBA?:", fg_alpha_in is not None)
```

**Out [7] (contoh setelah data ada):**
```text
fg_rgb: (H, W, 3) float32 0.0 1.0
bg    : (H2, W2, 3) float32
alpha dari FG RGBA?: False
```

### 5.1 Visualisasi Input

**In [8]:**
```python
# Simpan preview input (opsional)
preview_items = [("Foreground (RGB)", fg_rgb), ("Background", bg)]
figures.save_grid(preview_items, ROOT / "outputs" / "debug" / "input_preview.png", ncols=2,
                  suptitle=f"{pair.name} - input")
print("Saved:", ROOT / "outputs" / "debug" / "input_preview.png")
```

**Out [8] (gambar, muncul setelah sel dijalankan):**

![Input preview](../outputs/debug/input_preview.png)

---

## 6. Langkah 2 — Trimap (D3=0: buatan sendiri)

Kode aktual (`src/trimap.py`):
- Konvensi: `0.0` BG pasti, `0.5` unknown, `1.0` FG pasti.
- `trimap_from_mask(mask, band)`: erode = FG core, dilate = FG+unknown.
- `normalize_trimap(raw)`: normalisasi 0/128/255 atau float ke {0,0.5,1}.
- `grabcut_mask(image_rgb)`: fallback otomatis jika tidak ada mask/trimap.
- `trimap_stats(trimap)`: fraksi FG/BG/unknown.

Prioritas sumber trimap di `run_pair`:
1. `pair.trimap` (file) -> load + resize + rapikan ke {0,0.5,1}.
2. `pair.mask` -> `trimap_from_mask(mask, band)`.
3. Alpha dari FG RGBA > 0.5 -> `trimap_from_mask`.
4. Fallback `grabcut_mask(fg_rgb)` -> `trimap_from_mask`.

**In [9]:**
```python
mask_path = pair._p(pair.mask)
tri_path = pair._p(pair.trimap)

if tri_path is not None:
    tri = trimap_mod.load_trimap(tri_path)
    tri = utils.resize_max_side(tri, config.MAX_SIDE)
    tri = np.where(tri <= 0.25, 0.0, np.where(tri >= 0.75, 1.0, 0.5))
    mask = trimap_mod.mask_from_trimap(tri)
    trimap_source = "file"
else:
    if mask_path is not None:
        mask = utils.read_mask(mask_path, max_side=config.MAX_SIDE)
        trimap_source = "mask+band"
    elif fg_alpha_in is not None:
        mask = fg_alpha_in > 0.5
        trimap_source = "alpha>0.5+band"
    else:
        mask = trimap_mod.grabcut_mask(fg_rgb)
        trimap_source = "grabcut+band"
    tri = trimap_mod.trimap_from_mask(mask, band=pair.band)

stats = trimap_mod.trimap_stats(tri)
print("trimap_source:", trimap_source)
print("trimap shape :", tri.shape, tri.dtype, np.unique(tri))
print("stats        :", stats)
```

**Out [9] (contoh):**
```text
trimap_source: mask+band
trimap shape : (H, W) float64 [0.  0.5 1. ]
stats        : {'pixels': ..., 'fg_frac': ..., 'bg_frac': ..., 'unknown_frac': ..., 'unknown_px': ..., 'has_unknown': True}
```

### 6.1 Visualisasi Trimap

**In [10]:**
```python
figures.save_grid(
    [("FG", fg_rgb), ("Mask (bool)", mask.astype(np.float32)), ("Trimap (0/0.5/1)", tri)],
    ROOT / "outputs" / "debug" / "trimap_preview.png",
    ncols=3,
    suptitle=f"{pair.name} - source={trimap_source}, band={pair.band}, unknown={stats['unknown_frac']:.2%}",
)
print("Saved trimap preview")
```

**Out [10] (gambar):**

![Trimap preview](../outputs/debug/trimap_preview.png)

---

## 7. Langkah 3 — Closed-Form Matting (Alpha)

Kode aktual (`src/matting.py`):
- Persamaan: `(L + lambda * D) * alpha = lambda * b`, `lambda=100`.
- `cf` (default): `pymatting.estimate_alpha_cf` (cepat).
- `cf_own`: matting Laplacian sendiri + CG (`scipy.sparse.linalg.cg`), `max_iter=4000`, `tol=1e-6`.
- `cf_own` dibatasi ukuran sisi <= 640 px (tanpa preconditioner multigrid).

**In [11]:**
```python
alpha = matting.estimate_alpha(fg_rgb, tri, method=pair.matting)  # "cf" atau "cf_own"
print("alpha:", alpha.shape, alpha.dtype, float(alpha.min()), float(alpha.max()))
```

**Out [11] (contoh):**
```text
alpha: (H, W) float32 0.0 1.0
```

### 7.1 Visualisasi Alpha

**In [12]:**
```python
figures.save_grid(
    [("Trimap", tri), ("Alpha (closed-form)", alpha)],
    ROOT / "outputs" / "debug" / "alpha_preview.png",
    ncols=2,
    suptitle=f"{pair.name} - alpha matte ({pair.matting})",
)
```

**Out [12] (gambar):**

![Alpha preview](../outputs/debug/alpha_preview.png)

---

## 8. Langkah 4 — Estimasi Foreground (Decontamination)

Kode aktual (`matting.estimate_foreground`):
- default `method="ml"` -> `pymatting.estimate_foreground_ml(..., regularization=1e-5)`.
- `method="none"` -> pakai RGB asli (bisa meninggalkan halo warna background).

**In [13]:**
```python
fg_est = matting.estimate_foreground(fg_rgb, alpha, method="ml")
print("fg_est:", fg_est.shape, fg_est.dtype, float(fg_est.min()), float(fg_est.max()))
```

**Out [13] (contoh):**
```text
fg_est: (H, W, 3) float32 0.0 1.0
```

---

## 9. Langkah 5 — Evaluasi Alpha (SAD/MSE/MAE)

Kode aktual (`src/metrics.py` + `pipeline.run_pair`):
- SAD/MSE dihitung pada skala 0..255.
- Region default: unknown trimap (`trimap_mod.unknown_region(tri)`).
- Jika `gt_crop` ada: region dipotong ke crop.
- `MAE01` = mean absolute error pada skala 0..1.

**In [14]:**
```python
alpha_metrics = {}
gt_img = None
gt_path = pair._p(pair.gt_alpha)

if gt_path is not None and gt_path.exists():
    gt = utils.read_alpha(gt_path, max_side=config.MAX_SIDE)
    if gt.shape != alpha.shape:
        gt = cv2.resize(gt, (alpha.shape[1], alpha.shape[0]), interpolation=cv2.INTER_AREA)
    gt_img = gt

    region = trimap_mod.unknown_region(tri)
    if pair.gt_crop is not None:
        x0, y0, x1, y1 = pair.gt_crop
        bbox = np.zeros_like(region)
        bbox[y0:y1, x0:x1] = True
        region = region & bbox

    alpha_metrics = {
        "sad": metrics.sad(alpha, gt, region=region),
        "mse": metrics.mse(alpha, gt, region=region),
        "mae01": float(np.mean(np.abs(alpha - gt)[region])) if region.any() else float("nan"),
        "pixels": float(region.sum()),
    }

alpha_metrics
```

**Out [14] (contoh saat GT ada):**
```python
{'sad': ..., 'mse': ..., 'mae01': ..., 'pixels': ...}
```

> Jika `gt_alpha` belum ada, `alpha_metrics` akan kosong. Ini normal saat data belum lengkap.

---

## 10. Langkah 6 — Placement ke Kanvas Background

Kode aktual (`src/blending.py`):
- `auto_scale` default: FG menempati ~55% tinggi/lebar kanvas.
- `place_on_canvas`: resize + margin aman + center default.
- `bg_region` untuk harmonization: bbox area objek diperluas 25%, lalu ambil piksel BG (alpha<=0.01).

**In [15]:**
```python
scale = pair.scale if pair.scale is not None else blending.auto_scale(alpha.shape, bg.shape, 0.55)
fg_canvas, alpha_canvas, place = blending.place_on_canvas(
    fg_est, alpha, bg.shape[:2], scale=scale, offset=pair.offset
)

# Wilayah background acuan untuk harmonization (persis pipeline.py)
x0, y0, x1, y1 = place["bbox"]
pad = int(0.25 * max(x1 - x0, y1 - y0))
bx0, by0, bx1, by1 = blending.bbox_of_mask(alpha_canvas > 0.01, pad=pad, shape=bg.shape[:2])
bg_region = np.zeros(alpha_canvas.shape, bool)
bg_region[by0:by1, bx0:bx1] = True
bg_region &= alpha_canvas <= 0.01
if bg_region.sum() < 50:
    bg_region = np.ones(alpha_canvas.shape, bool)

print(place)
print("bg_region pixels:", int(bg_region.sum()))
```

**Out [15] (contoh):**
```text
{'scale_requested': ..., 'scale_used': ..., 'offset_xy': (x, y), 'fg_size': (w, h), 'canvas_size': (W, H), 'bbox': (...), 'area_frac': ...}
bg_region pixels: ...
```

---

## 11. Langkah 7 — Harmonization Lab

Kode aktual (`src/harmonize.py`):
- Statistik dihitung di ruang Lab.
- FG mask: `alpha >= 0.9` (fallback 0.5 lalu 0.05).
- BG mask: `bg_region`.
- `scale = clip(sigma_B/sigma_F, 0.6, 1.6)` untuk mencegah kontras FG hancur.
- Hasil diblend hanya pada piksel `alpha > 0.001`.

**In [16]:**
```python
fg_harm, harm_report = harmonize.match_lab_stats(
    fg_canvas, alpha_canvas, bg, bg_region, strength=pair.harmonize
)

print("strength:", harm_report.strength)
pd.DataFrame(harm_report.as_rows())
```

**Out [16] (contoh tabel):**

| stage | dL_mean | da_mean | db_mean | dL_std | da_std | db_std | dmean_total | dstd_total |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| before | ... | ... | ... | ... | ... | ... | ... | ... |
| after  | ... | ... | ... | ... | ... | ... | ... | ... |

---

## 12. Langkah 8 — Compositing (6 Varian)

Kode aktual (`src/blending.py` + `pipeline.py`):

- `feather`: alpha blending + feathering, tanpa harmonization.
- `feather_harm`: alpha blending + feathering + harmonization.
- `poisson`: `MIXED_CLONE`, tanpa harmonization.
- `poisson_harm`: `MIXED_CLONE` + harmonization (metode wajib lengkap).
- `poisson_normal_harm`: `NORMAL_CLONE` + harmonization (pembanding).
- `poisson_dc_harm`: `MIXED_CLONE` + harmonization + koreksi DC (**usulan perbaikan**, bukan metode wajib).

Detail Poisson:
- mask biner dari `alpha > 0.5`, lalu erosi `erode_px`.
- `dc_fix=True` memulihkan warna interior objek dengan offset bertahap (distance transform), sambungan batas tetap mulus.

**In [17]:**
```python
feather_a = blending.feather_alpha(alpha_canvas, pair.feather)

comp_feather = blending.alpha_composite(fg_canvas, feather_a, bg)
comp_feather_harm = blending.alpha_composite(fg_harm, feather_a, bg)
comp_poisson = blending.poisson_blend(fg_canvas, alpha_canvas, bg, mode="mixed", erode_px=pair.poisson_erode)
comp_poisson_harm = blending.poisson_blend(fg_harm, alpha_canvas, bg, mode="mixed", erode_px=pair.poisson_erode)
comp_poisson_normal = blending.poisson_blend(fg_harm, alpha_canvas, bg, mode="normal", erode_px=pair.poisson_erode)
comp_poisson_dc = blending.poisson_blend(
    fg_harm, alpha_canvas, bg,
    mode="mixed", erode_px=pair.poisson_erode,
    dc_fix=True, dc_band=config.DEFAULT_DC_BAND,
)

composites = {
    "feather": comp_feather,
    "feather_harm": comp_feather_harm,
    "poisson": comp_poisson,
    "poisson_harm": comp_poisson_harm,
    "poisson_normal_harm": comp_poisson_normal,
    "poisson_dc_harm": comp_poisson_dc,
}

list(composites.keys())
```

**Out [17]:**
```text
['feather', 'feather_harm', 'poisson', 'poisson_harm', 'poisson_normal_harm', 'poisson_dc_harm']
```

### 12.1 Visualisasi Grid Perbandingan

**In [18]:**
```python
grid_items = [
    ("1. FG input", fg_rgb),
    ("2. Trimap", tri),
    ("3. Alpha (closed-form)", alpha),
    ("4. Alpha+feather", composites["feather"]),
    ("5. Alpha+harmonize", composites["feather_harm"]),
    ("6. Poisson MIXED+harm", composites["poisson_harm"]),
    ("7. Poisson NORMAL+harm", composites["poisson_normal_harm"]),
    ("8. Poisson MIXED+DC", composites["poisson_dc_harm"]),
]
figures.save_grid(
    grid_items, ROOT / "outputs" / "debug" / "grid_preview.png", ncols=4,
    suptitle=f"{pair.name} - preview grid"
)
```

**Out [18] (gambar):**

![Grid preview](../outputs/debug/grid_preview.png)

---

## 13. Langkah 9 — Metrik Komposit (PSNR/SSIM/LPIPS)

Kode aktual (`src/metrics.py`):
- PSNR/SSIM dihitung pada float RGB 0..1.
- `region=alpha_canvas>0.5` -> evaluasi fokus pada area objek (bbox region).
- LPIPS (AlexNet) opsional; bila tidak tersedia hasil NaN.

**In [19]:**
```python
ref_path = pair._p(pair.reference)
metric_rows = []
lp = metrics.LPIPSMetric()
mask_region = alpha_canvas > 0.5

if ref_path is not None and ref_path.exists():
    ref = utils.read_rgb(ref_path)
    if ref.shape[:2] != bg.shape[:2]:
        ref = cv2.resize(ref, (bg.shape[1], bg.shape[0]), interpolation=cv2.INTER_AREA)

    for key, img in composites.items():
        row = {
            "method": key,
            "psnr": metrics.psnr(img, ref),
            "ssim": metrics.ssim(img, ref),
            "psnr_mask": metrics.psnr(img, ref, region=mask_region),
            "ssim_mask": metrics.ssim(img, ref, region=mask_region),
            "lpips": lp(img, ref) if lp.available else np.nan,
            "lpips_mask": lp(img, ref, region=mask_region) if lp.available else np.nan,
        }
        metric_rows.append(row)
    display(pd.DataFrame(metric_rows))
else:
    print("Tidak ada reference. Ini normal untuk demo unseen input; metrik komposit dilewati.")
```

**Out [19] (contoh tabel saat reference ada):**

| method | psnr | ssim | psnr_mask | ssim_mask | lpips | lpips_mask |
|---|---:|---:|---:|---:|---:|---:|
| feather | ... | ... | ... | ... | ... | ... |
| feather_harm | ... | ... | ... | ... | ... | ... |
| ... | ... | ... | ... | ... | ... | ... |

---

## 14. Langkah 10 — Pembanding Deep (Opsional, ext_)

Kode aktual (`src/deep.py`): **bukan metode wajib**.
- Model: `vitmatte` / `vitmatte-small`.
- Input: RGB + trimap {0,0.5,1} (dikonversi ke 0/128/255).
- Dipakai hanya untuk membandingkan alpha pada region unknown yang sama.
- Jika gagal: error dicatat, pipeline utama tetap jalan.

**In [20]:**
```python
# OPSIONAL. Jangan jalankan kalau tidak perlu / bobot belum siap.
# from src import deep
# deep_matting = deep.ViTMatteMatting("vitmatte").load()
# alpha_deep = deep_matting(fg_rgb, tri)
# print(alpha_deep.shape, alpha_deep.min(), alpha_deep.max())
```

**Out [20] (contoh saat dijalankan):**
```text
ViTMatte-B (ext) (hustvl/vitmatte-base-composition-1k) di cuda
(H, W) 0.0 1.0
```

### 14.1 Output Perbandingan Alpha (saat --deep aktif)

**Out [20b] (gambar, dari pipeline saat deep aktif):**

![Alpha compare](../outputs/pairs/contoh_rambut/alpha_compare.png)

---

## 15. Cara Praktis: Jalankan Satu Pair dengan `run_pair()`

Bagian 5–14 menjelaskan langkah manual. Untuk eksekusi normal, gunakan `pipeline.run_pair()` (sama seperti `run.py`).

**In [21]:**
```python
# Pastikan pair menunjuk ke file nyata.
# lp = metrics.LPIPSMetric()  # opsional
# res = pipeline.run_pair(
#     pair,
#     max_side=config.MAX_SIDE,
#     lpips_metric=lp,
#     save=True,
#     out_dir=ROOT / "outputs" / "pairs" / pair.name,
#     deep_matting=None,      # atau objek ViTMatteMatting
#     deep_label="deep",
#     deep_model_id="",
# )
# res.keys()
```

**Out [21] (struktur hasil):**
```text
dict_keys(['pair','fg','trimap','alpha','fg_estimated','fg_canvas','fg_harm','alpha_canvas','bg','bg_region','composites','reference','placement','harmonize_report','row','alpha_row','deep_alpha','deep_row','lab_rows','timers','zoom_box','out_dir'])
```

### 15.1 Output yang Disimpan `run_pair()`

Untuk tiap pasangan (`outputs/pairs/<name>/`):
- `trimap.png`
- `alpha.png`
- `fg_estimated.png`
- `composite_feather.png`, `composite_feather_harm.png`, `composite_poisson.png`, `composite_poisson_harm.png`, `composite_poisson_normal_harm.png`, `composite_poisson_dc_harm.png`
- `grid.png`
- `zoom.png`
- jika deep aktif: `alpha_deep.png`, `alpha_compare.png`

**Out [21b] (gambar hasil pipeline):**

![Grid hasil](../outputs/pairs/contoh_rambut/grid.png)

![Zoom hasil](../outputs/pairs/contoh_rambut/zoom.png)

---

## 16. Jalankan Semua Eksperimen (`run_all.py`)

CLI:
```powershell
python run_all.py
python run_all.py --quick
python run_all.py --no-ablation
python run_all.py --deep vitmatte
```

Alur kode `run_all.py`:
1. `utils.set_seed()`
2. `experiment.load_pairs()` (wajib ada manifest)
3. load deep comparator jika `--deep` dipilih
4. `experiment.run_experiments(...)`
5. `experiment.write_tables(results)`
6. `experiment.run_ablations(results, pairs, max_side)` (kecuali `--no-ablation`)
7. `experiment.audit_data()`

**In [22]:**
```python
# Ekuivalen notebook (setelah data/pairs.csv siap)
# utils.set_seed(config.SEED)
# pairs = experiment.load_pairs(config.PAIRS_CSV)
# results = experiment.run_experiments(pairs, max_side=config.MAX_SIDE, quick=False, use_lpips=True)
# tables = experiment.write_tables(results)
# experiment.run_ablations(results, pairs, max_side=config.MAX_SIDE)
# audit = experiment.audit_data()
# print("Selesai. Lihat outputs/tables/metrics_summary.md")
```

**Out [22] (contoh log):**
```text
[1/N] rambut_001 ... ok (..s) SAD=...
[tabel] outputs/tables/metrics_summary.md
[ablation] selesai (lihat outputs/tables dan outputs/figures)
[audit] ... file, EXIF ... -> outputs/tables/data_audit.csv
Selesai. Lihat outputs/tables/metrics_summary.md
```

---

## 17. Tabel & Gambar yang Dihasilkan

### 17.1 Tabel

`experiment.write_tables()` menulis:
- `outputs/tables/metrics_per_pair.csv`
- `outputs/tables/alpha_accuracy.csv` (jika ada GT alpha)
- `outputs/tables/deep_comparison.csv` (jika deep aktif)
- `outputs/tables/lab_stats.csv`
- `outputs/tables/metrics_summary.csv` / `.md`
- `outputs/tables/timing.csv`

**In [23]:**
```python
# Setelah run_all / run_experiments:
# pd.read_csv(config.OUT_TAB / "metrics_summary.csv")
```

**Out [23] (contoh struktur):**

| metode | PSNR | PSNR_mask | SSIM | SSIM_mask | LPIPS | Wins_PSNR |
|---|---:|---:|---:|---:|---:|---:|
| Alpha+feather | ... | ... | ... | ... | ... | ... |
| Alpha+feather+harmonize | ... | ... | ... | ... | ... | ... |
| Poisson MIXED | ... | ... | ... | ... | ... | ... |
| Poisson MIXED+harmonize | ... | ... | ... | ... | ... | ... |
| Poisson NORMAL+harm | ... | ... | ... | ... | ... | ... |
| Poisson MIXED+harm+DC | ... | ... | ... | ... | ... | ... |

### 17.2 Ablation

Ablation default (`experiment.run_ablations`):
- band trimap: `(3, 7, 15, 31)` (re-matting)
- feather sigma: `(0, 1, 2, 4, 8)`
- harmonize strength: `(0, 0.25, 0.5, 0.75, 1.0)`

**Out [23b] (gambar ablation, muncul setelah run):**

![Ablation band](../outputs/figures/ablation_band_contoh_rambut.png)

![Ablation feather](../outputs/figures/ablation_feather_contoh_rambut.png)

![Ablation harmonize](../outputs/figures/ablation_harmonize_contoh_rambut.png)

---

## 18. Audit Data (Bukti Data Asli)

`experiment.audit_data()` memindai `data/raw/` dan `data/frame pendamping/`, lalu menulis:
- `outputs/tables/data_audit.csv`
- `outputs/tables/data_audit.md`

**In [24]:**
```python
# audit_df = experiment.audit_data()
# audit_df
```

**Out [24] (contoh kolom):**

| file | folder | is_frame | size_bytes | width | height | has_exif | datetime_original | make | model | is_external |
|---|---|---:|---:|---:|---:|---:|---|---|---|---:|

---

## 19. Demo Satu Citra (Mode Dosen/Unseen Input)

Gunakan `run.py` (bukan `run_all.py`) saat demo live:

```powershell
python run.py --fg data/raw/fg_rambut_001.jpg --bg data/backgrounds/its_siang.jpg --mask data/masks/rambut_001.png --band 7 --feather 2 --harmonize 0.5
```

Parameter yang bisa diubah saat demo:
- `--band` (lebar unknown trimap)
- `--feather` (sigma)
- `--harmonize` (0..1)
- `--matting cf_own` (butuh `--max-side 640`)
- `--poisson-erode` (0 rawan color bleeding)
- `--scale`, `--offset`
- `--max-side`
- `--deep vitmatte` (opsional, pembanding alpha ext_)

**In [25]:**
```python
# Contoh ekuivalen CLI run.py via Python
# !python run.py --fg data/raw/fg_rambut_001.jpg --bg data/backgrounds/its_siang.jpg --mask data/masks/rambut_001.png --band 7 --feather 2 --harmonize 0.5
```

**Out [25] (contoh output terminal):**
```text
=== Hasil ===
output      : .../outputs/single/<name>
trimap      : mask+band | unknown ...%
penempatan  : skala ..., area ...% kanvas
...
Waktu per tahap (detik):
  read           ...
  matting        ...
  foreground     ...
  placement      ...
  harmonize      ...
  blend_feather  ...
  blend_poisson  ...
  total          ...

Buka: .../grid.png dan .../zoom.png
```

---

## 20. Interpretasi & Batasan (untuk Laporan/Demo)

Poin yang harus bisa dijelaskan:
- Closed-form matting menyelesaikan sistem linear pada unknown region trimap; band terlalu kecil/besar mempengaruhi kualitas/waktu.
- Feathering menghaluskan tepi tapi sigma besar membuat halo/kabut.
- Harmonization mean/std Lab bersifat global; gagal pada pencahayaan tidak seragam.
- Poisson MIXED_CLONE menyamakan gradien tapi bisa menggeser warna DC interior (warna objek “terserap” background).
- `poisson_dc_harm` adalah usulan perbaikan (DC correction bertahap), **bukan metode wajib**.
- Tepi halus (rambut) bisa hilang pada Poisson karena seamlessClone memakai mask biner.
- ViTMatte (`--deep`) hanya pembanding alpha ext_, bukan pengganti pipeline wajib.

---

## 21. Alur Kerja: Iterasi `.py` lalu Notebook

Notebook ini adalah catatan eksperimen dan demonstrasi pipeline yang sudah cukup stabil. Pengembangan dan iterasi utama dilakukan lebih dulu di modul `src/` dan CLI (`run.py`, `run_all.py`); jangan menyalin perubahan ke notebook setiap kali kode berubah.

Urutan kerja yang disarankan:
1. Sebelum eksperimen pada data tugas, isi sendiri `HIPOTESIS.md` dan commit versi awalnya. Instruksi tugas melarang AI menulis hipotesis maupun analisis perbandingan hipotesis dengan hasil; sel notebook ini hanya menjadi pengingat dan tempat merujuk berkas tersebut.
2. Kembangkan/debug pipeline di `src/` menggunakan data uji atau satu pasangan data, sambil mencatat keputusan teknis di `LOGBOOK.md`.
3. Setelah data tugas siap, jalankan eksperimen melalui `run.py`/`run_all.py`, periksa hasil dan perbaiki kode di `src/` bila diperlukan. Catat perubahan penting, masalah, dan keputusan baru di logbook.
4. Setelah pipeline dan hasil yang akan dilaporkan stabil, salin hanya pemanggilan serta visualisasi yang relevan ke notebook. Notebook harus menunjukkan input, parameter, hasil aktual, tabel/gambar, dan versi kode yang dipakai; jangan menyajikan contoh `Out [ ]` draft sebagai hasil eksperimen.
5. Tulis sendiri interpretasi hasil, minimal tiga kasus gagal, dan perbandingan hasil dengan hipotesis. Lengkapi `AI_DECLARATION.md` sesuai penggunaan AI yang sebenarnya.

**In [25a] — Catatan eksperimen (diisi manual setelah pekerjaan dilakukan):**
```text
Tanggal:
Commit / versi kode src:
Data atau pasangan yang dipakai:
Perubahan yang diuji:
Hasil yang diamati (tautkan output/tabel):
Masalah dan keputusan berikutnya:
```

Sel ini merangkum progres untuk pembaca notebook; `LOGBOOK.md` tetap menjadi catatan progres lengkap dan kronologis.

## 22. Checklist Sebelum Konversi ke `.ipynb` Final

- [x] Ganti NRP placeholder `...025` dengan NRP penuh (`5054241025`).
- [ ] Isi `data/pairs.csv` dengan data asli.
- [ ] Jalankan sel setup + manifest.
- [ ] Jalankan `run_pair` / `run_all` pada data nyata.
- [ ] Pastikan gambar output (`grid.png`, `zoom.png`, ablation) muncul.
- [ ] Isi analisis kasus gagal (manual, bukan AI).
- [ ] Isi `HIPOTESIS.md` sebelum eksperimen final; commit.
- [ ] Isi `AI_DECLARATION.md` manual.

### 22.1 Verifikasi Draft terhadap Kode Asli

Sudah dicocokkan dengan kode:
- [x] `config.METHODS` = 6 varian (`feather`, `feather_harm`, `poisson`, `poisson_harm`, `poisson_normal_harm`, `poisson_dc_harm`).
- [x] Default config: `SEED=2026`, `MAX_SIDE=1200`, `BAND=7`, `FEATHER=2.0`, `HARMONIZE=0.5`, `POISSON_ERODE=2`, `DC_BAND=15`.
- [x] Prioritas trimap `run_pair`: trimap file -> mask+band -> alpha FG>0.5 -> grabcut+band.
- [x] Trimap file dirapikan ke {0,0.5,1} setelah resize.
- [x] Matting `cf` (pymatting) default; `cf_own` CG + matting Laplacian, batas sisi 640px.
- [x] Foreground ML default (`estimate_foreground_ml`, regularization 1e-5).
- [x] Harmonization: Lab mean/std, mask FG alpha>=0.9 (fallback 0.5/0.05), `clamp_scale=(0.6,1.6)`, blend alpha>0.001.
- [x] Poisson: mask alpha>0.5, erosi `erode_px`, mode mixed/normal, `dc_fix` offset berbobot distance transform.
- [x] Alpha metric: SAD/MSE skala 0..255 di unknown region/crop.
- [x] Composite metric: PSNR/SSIM/LPIPS full + mask bbox.
- [x] Deep opsional: `--deep {none,vitmatte,vitmatte-small}`, lazy load, error tidak menggagalkan pipeline, output dipisah.
- [x] `run_all.py` butuh manifest (tanpa manifest exit code 1).
- [x] `experiment.audit_data()` memindai `data/raw/` + `data/frame pendamping/` (kolom `folder`, `is_frame`).
- [x] Ablation: band 3,7,15,31; feather 0,1,2,4,8; harmonize 0,0.25,0.5,0.75,1.0.
