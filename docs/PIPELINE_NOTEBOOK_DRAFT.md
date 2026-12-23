# Tugas CPMK 4 — Track M (Matting & Compositing)

**NRP:** `5054241025`  
**Status:** draf notebook mandiri; kode dan output eksperimen yang dirujuk di sini tersimpan di `docs/Notebook.ipynb`.

Notebook ini dijalankan berurutan dari sel pertama sampai terakhir. Setiap sel mengerjakan satu tahap pipeline untuk lima pasangan sekaligus dan menampilkan hasil tiap pasangan. Empat pasangan inti berasal dari `data/pairs.csv`: `anggrek_bata`, `kemoceng_tembok`, `kotak_kayu`, dan `kotak_besi`. Pasangan kelima, `earbuds_paving_notebook`, adalah pasangan tambahan khusus notebook agar kesepuluh foto di `data/raw/` terpakai; pasangan ini tidak dimasukkan ke manifest. Tidak ada pemanggilan `run_all.py`, `run.py`, atau modul dari `src`; implementasi eksperimen berada di sel notebook.

**Pasangan tambahan `earbuds_paving_notebook`.** Pasangan ini bukan pasangan inti dan tidak ada di `data/pairs.csv`. Label `earbuds_paving_notebook` hanya nama internal di notebook; tidak ada notebook/laptop di kedua foto (`paving` merujuk trotoar paving di foto foreground, sedangkan background-nya jalan beraspal).

- **Foreground:** `data/raw/IMG_20261221_113539_106.jpg` (foto #3) — case earbuds putih di atas trotoar paving, dengan dinding putih di belakang.
- **Background:** `data/raw/IMG_20261221_114011_610.jpg` (foto #4) — jalan perumahan beraspal dengan mobil putih terparkir dan pepohonan.
- **Mask:** tidak memakai berkas di `data/masks/`; sel 3.2 membentuk mask dari anotasi poligon COCO di `data/roboflow_export/train/_annotations.coco.json` untuk foto foreground tersebut.
- **Evaluasi:** tidak punya GT alpha, reference, atau kartu survei. Karena itu pasangan ini hanya dinilai secara visual dan lewat ablation deskriptif (fraksi unknown, edge sharpness, jarak warna Lab); SAD/MSE alpha, PSNR, dan SSIM-nya `NaN`.
- **Penempatan:** khusus pasangan ini, foreground dan alpha diskalakan ke ukuran background lalu ditempel pada koordinat aslinya, bukan penempatan bounding-box yang diskalakan dan dipusatkan seperti empat pasangan inti.

## 1. Metode berdasarkan NRP

- D1 = 5: Track M, Matting & Compositing.
- D2 = 2: Poisson `cv2.MIXED_CLONE`.
- D3 = 0: closed-form matting dengan trimap.
- Pipeline: trimap → closed-form alpha → estimasi foreground → penempatan ke background → alpha blending/feathering → harmonisasi Lab → Poisson.
- Pembanding: Poisson `NORMAL_CLONE` dan koreksi seam.

## 2. Setup

Pasang dependensi satu kali dari terminal: `numpy`, `pandas`, `opencv-python`, `scipy`, `matplotlib`, `pymatting`, `scikit-image`. LPIPS opsional dan memerlukan `torch` serta `lpips` (tidak dipakai di notebook saat ini).

**2.1 — import dan parameter eksperimen**
```python
from pathlib import Path
import cv2
import json
import time
import numpy as np
import pandas as pd
from scipy.sparse import diags
import matplotlib.pyplot as plt
from pymatting import estimate_alpha_cf, estimate_foreground_ml
from skimage.metrics import structural_similarity
from pymatting.preconditioner import ichol

ROOT = Path.cwd().resolve()
if ROOT.name.lower() == "docs":
    ROOT = ROOT.parent
DATA = ROOT / "data"
N_PAIRS = 5
TRIMAP_BAND = 7
FEATHER_SIGMA = 2.0
HARMONIZE_STRENGTH = 0.5
POISSON_ERODE = 2
```

## 3. Data

**3.1 — baca dan validasi manifest**
```python
manifest = DATA / "pairs.csv"
if not manifest.exists():
    raise FileNotFoundError(f"Manifest tidak ditemukan: {manifest}")
pairs = pd.read_csv(manifest, dtype=str, keep_default_na=False)
required = {"name", "fg", "bg", "mask"}
missing = required - set(pairs.columns)
if missing:
    raise ValueError(f"Kolom wajib tidak ada: {sorted(missing)}")
if len(pairs) < 4:
    raise ValueError(f"Dibutuhkan minimal 4 pasangan di manifest, ditemukan {len(pairs)}.")
pairs = pairs.iloc[:4].copy().reset_index(drop=True)

# Pasangan tambahan hanya untuk notebook; data/pairs.csv tetap tidak diubah.
pairs.loc[len(pairs)] = {
    "name": "earbuds_paving_notebook",
    "fg": "data/raw/IMG_20261221_113539_106.jpg",
    "bg": "data/raw/IMG_20261221_114011_610.jpg",
    "mask": "", "trimap": "", "gt_alpha": "", "reference": "",
    "band": str(TRIMAP_BAND), "feather": str(FEATHER_SIGMA),
    "harmonize": str(HARMONIZE_STRENGTH), "scale": "", "offset_x": "", "offset_y": "",
}
for column, default in {
    "gt_alpha": "", "reference": "", "band": str(TRIMAP_BAND),
    "feather": str(FEATHER_SIGMA), "harmonize": str(HARMONIZE_STRENGTH),
    "scale": "", "offset_x": "", "offset_y": "",
}.items():
    if column not in pairs.columns:
        pairs[column] = default
display(pairs)
```

**3.2 — baca lima pasangan foreground/background dan siapkan mask**
```python
def read_rgb(path, max_side=1200):
    image = cv2.imdecode(
        np.fromfile(str(path), dtype=np.uint8),
        cv2.IMREAD_COLOR,
    )
    if image is None:
        raise ValueError(f"Gagal membaca citra: {path}")

    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB).astype(np.float32) / 255
    h, w = image.shape[:2]
    scale = min(1.0, max_side / max(h, w))

    if scale < 1:
        image = cv2.resize(
            image,
            (round(w * scale), round(h * scale)),
            interpolation=cv2.INTER_AREA,
        )
    return image


def read_coco_polygon_mask(fg_path, coco_path):
    with open(coco_path, "r", encoding="utf-8") as f:
        coco = json.load(f)

    # Cari gambar COCO yang berasal dari file foreground ini.
    source_name = Path(fg_path).name
    image_info = next(
        (
            image for image in coco["images"]
            if image.get("extra", {}).get("name") == source_name
        ),
        None,
    )
    if image_info is None:
        raise ValueError(
            f"Foto {source_name} tidak ditemukan di anotasi COCO. "
            "Mask hanya bisa dipakai untuk foto yang sama."
        )

    annotations = [
        ann for ann in coco["annotations"]
        if ann["image_id"] == image_info["id"]
    ]
    if not annotations:
        raise ValueError(f"Tidak ada anotasi untuk {source_name}.")

    # Rasterisasi poligon COCO menjadi mask biner.
    mask = np.zeros(
        (image_info["height"], image_info["width"]),
        dtype=np.uint8,
    )
    for ann in annotations:
        segmentation = ann.get("segmentation", [])
        if isinstance(segmentation, dict):
            raise ValueError(
                f"Anotasi {source_name} berbentuk RLE; "
                "kode ini mengharapkan poligon COCO."
            )

        for polygon in segmentation:
            points = np.asarray(polygon, dtype=np.float32).reshape(-1, 2)
            points = np.round(points).astype(np.int32)
            cv2.fillPoly(mask, [points], 1)

    return mask.astype(np.float32)


coco_path = DATA / "roboflow_export" / "train" / "_annotations.coco.json"

samples = []
for _, row in pairs.iterrows():
    fg_path = ROOT / row["fg"]
    fg = read_rgb(fg_path)
    bg = read_rgb(ROOT / row["bg"])

    if row["mask"]:
        mask_path = ROOT / row["mask"]
        mask = cv2.imdecode(
            np.fromfile(str(mask_path), dtype=np.uint8),
            cv2.IMREAD_GRAYSCALE,
        )
        if mask is None:
            raise ValueError(f"Gagal membaca mask: {mask_path}")
        mask = (mask > 0).astype(np.float32)
    else:
        # Pakai anotasi COCO untuk foreground yang cocok.
        mask = read_coco_polygon_mask(fg_path, coco_path)

    if mask.shape != fg.shape[:2]:
        mask = cv2.resize(
            mask,
            (fg.shape[1], fg.shape[0]),
            interpolation=cv2.INTER_NEAREST,
        )

    samples.append({"row": row, "fg": fg, "bg": bg, "mask": mask})


fig, axes = plt.subplots(N_PAIRS, 3, figsize=(12, 4 * N_PAIRS), squeeze=False)
for i, sample in enumerate(samples):
    axes[i, 0].imshow(sample["fg"])
    axes[i, 0].set_title(f"{sample['row']['name']} — Foreground")

    axes[i, 1].imshow(sample["bg"])
    axes[i, 1].set_title(f"{sample['row']['name']} — Background")

    axes[i, 2].imshow(sample["mask"], cmap="gray", vmin=0, vmax=1)
    axes[i, 2].set_title(f"{sample['row']['name']} — COCO mask")

    for ax in axes[i]:
        ax.axis("off")

plt.tight_layout()
plt.show()
```

## 4. Matting

**4.1 — buat trimap untuk kelima pasangan**
```python
for sample in samples:
    band = int(sample["row"]["band"] or TRIMAP_BAND)
    binary = (sample["mask"] > 0.5).astype(np.uint8)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2*band+1,2*band+1))
    sure_fg = cv2.erode(binary, kernel, iterations=1)
    sure_bg = 1 - cv2.dilate(binary, kernel, iterations=1)
    trimap = np.full(binary.shape, 0.5, np.float32)
    trimap[sure_bg > 0] = 0
    trimap[sure_fg > 0] = 1
    if not np.any((trimap > 0) & (trimap < 1)):
        raise ValueError(f"Trimap {sample['row']['name']} tidak punya unknown region.")
    sample["trimap"] = trimap

fig, axes = plt.subplots(1, N_PAIRS, figsize=(4*N_PAIRS,4))
for ax, sample in zip(axes, samples):
    ax.imshow(sample["trimap"], cmap="gray", vmin=0, vmax=1)
    ax.set_title(sample["row"]["name"]); ax.axis("off")
plt.tight_layout(); plt.show()
```

**4.2 — hitung alpha closed-form untuk kelima pasangan**
```python
MAX_SIDE_ALPHA = 600

for sample in samples:
    fg = sample["fg"]
    trimap = sample["trimap"]

    h, w = fg.shape[:2]
    scale = min(1.0, MAX_SIDE_ALPHA / max(h, w))
    size = (round(w * scale), round(h * scale))

    if scale < 1.0:
        fg_small = cv2.resize(fg, size, interpolation=cv2.INTER_AREA)
        trimap_small = cv2.resize(
            trimap, size, interpolation=cv2.INTER_NEAREST
        )
    else:
        fg_small = fg
        trimap_small = trimap

    alpha_small = estimate_alpha_cf(
        fg_small.astype(np.float64),
        trimap_small.astype(np.float64),
        preconditioner=lambda A: ichol(A, max_nnz=20_000_000),
    )

    if scale < 1.0:
        alpha = cv2.resize(
            alpha_small, (w, h), interpolation=cv2.INTER_LINEAR
        )
    else:
        alpha = alpha_small

    sample["alpha"] = np.clip(alpha, 0, 1).astype(np.float32)

fig, axes = plt.subplots(2, N_PAIRS, figsize=(4 * N_PAIRS, 7))
for i, sample in enumerate(samples):
    axes[0, i].imshow(sample["trimap"], cmap="gray", vmin=0, vmax=1)
    axes[0, i].set_title(f"{sample['row']['name']} — trimap")
    axes[1, i].imshow(sample["alpha"], cmap="gray", vmin=0, vmax=1)
    axes[1, i].set_title("alpha closed-form")
    axes[0, i].axis("off")
    axes[1, i].axis("off")

plt.tight_layout()
plt.show()
```

**4.3 — validasi alpha dengan GT jika tersedia**
```python
alpha_scores = []

for sample in samples:
    row = sample["row"]
    gt_path = ROOT / row["gt_alpha"] if row["gt_alpha"] else None

    if gt_path is None or not gt_path.exists():
        alpha_scores.append({
            "pasangan": row["name"],
            "SAD": np.nan,
            "MSE": np.nan,
            "MAE_01": np.nan,
            "unknown_pixels": 0,
            "status": "GT tidak tersedia",
        })
        continue

    gt_full = cv2.imdecode(
        np.fromfile(str(gt_path), dtype=np.uint8),
        cv2.IMREAD_GRAYSCALE,
    ).astype(np.float32) / 255.0

    x0, y0, x1, y1 = (
        int(row[k])
        for k in ("gt_crop_x0", "gt_crop_y0", "gt_crop_x1", "gt_crop_y1")
    )

    alpha_crop = sample["alpha"][y0:y1, x0:x1]
    trimap_crop = sample["trimap"][y0:y1, x0:x1]
    gt_crop = gt_full[y0:y1, x0:x1]

    if alpha_crop.shape != gt_crop.shape or trimap_crop.shape != gt_crop.shape:
        raise ValueError(
            f"Ukuran crop tidak cocok untuk {row['name']}: "
            f"alpha={alpha_crop.shape}, trimap={trimap_crop.shape}, "
            f"GT={gt_crop.shape}"
        )

    unknown = trimap_crop == 0.5
    n_unknown = int(unknown.sum())

    if n_unknown == 0:
        alpha_scores.append({
            "pasangan": row["name"],
            "SAD": np.nan,
            "MSE": np.nan,
            "MAE_01": np.nan,
            "unknown_pixels": 0,
            "status": "Tidak ada piksel unknown di crop",
        })
        continue

    error = alpha_crop[unknown] - gt_crop[unknown]

    alpha_scores.append({
        "pasangan": row["name"],
        "SAD": float(np.abs(error).sum()),
        "MSE": float(np.mean(error ** 2)),
        "MAE_01": float(np.mean(np.abs(error))),
        "unknown_pixels": n_unknown,
        "status": "OK",
    })

display(pd.DataFrame(alpha_scores))
```

**4.3a — ablation lebar unknown band (H2; pasangan yang memiliki GT alpha)**
```python
band_values = [3, 7, 15, 31]
band_rows = []
band_images = []

for sample in samples:
    row = sample["row"]
    gt_relpath = row["gt_alpha"]

    if not gt_relpath or not (ROOT / gt_relpath).exists():
        continue

    gt_full = cv2.imdecode(
        np.fromfile(str(ROOT / gt_relpath), dtype=np.uint8),
        cv2.IMREAD_GRAYSCALE,
    ).astype(np.float32) / 255.0

    x0, y0, x1, y1 = (
        int(row[k])
        for k in ("gt_crop_x0", "gt_crop_y0", "gt_crop_x1", "gt_crop_y1")
    )

    binary = (sample["mask"] > 0.5).astype(np.uint8)
    image_h, image_w = binary.shape

    if not (
        0 <= x0 < x1 <= image_w
        and 0 <= y0 < y1 <= image_h
    ):
        raise ValueError(
            f"Koordinat crop GT di luar gambar untuk {row['name']}: "
            f"{(x0, y0, x1, y1)} vs ukuran {(image_w, image_h)}"
        )

    gt_crop = gt_full[y0:y1, x0:x1]

    for band in band_values:
        kernel = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE,
            (2 * band + 1, 2 * band + 1),
        )

        sure_fg = cv2.erode(binary, kernel, iterations=1)
        sure_bg = 1 - cv2.dilate(binary, kernel, iterations=1)

        trimap_band = np.full(binary.shape, 0.5, dtype=np.float32)
        trimap_band[sure_bg > 0] = 0.0
        trimap_band[sure_fg > 0] = 1.0

        margin = 2 * band + 20
        rx0 = max(0, x0 - margin)
        ry0 = max(0, y0 - margin)
        rx1 = min(image_w, x1 + margin)
        ry1 = min(image_h, y1 + margin)

        fg_roi = sample["fg"][ry0:ry1, rx0:rx1].astype(np.float64)
        trimap_roi = trimap_band[ry0:ry1, rx0:rx1].astype(np.float64)

        start = time.perf_counter()
        alpha_roi = np.clip(
            estimate_alpha_cf(
                fg_roi,
                trimap_roi,
                preconditioner=lambda A: diags(
                    1.0 / np.maximum(A.diagonal(), 1e-12)
                ),
            ),
            0.0,
            1.0,
        ).astype(np.float32)
        elapsed_sec = time.perf_counter() - start

        alpha_crop = alpha_roi[
            y0 - ry0:y1 - ry0,
            x0 - rx0:x1 - rx0,
        ]
        trimap_crop = trimap_band[y0:y1, x0:x1]

        if (
            alpha_crop.shape != gt_crop.shape
            or trimap_crop.shape != gt_crop.shape
        ):
            raise ValueError(
                f"Crop tidak cocok untuk {row['name']}, band {band}: "
                f"alpha={alpha_crop.shape}, trimap={trimap_crop.shape}, "
                f"GT={gt_crop.shape}"
            )

        unknown = trimap_crop == 0.5
        unknown_pixels = int(unknown.sum())

        if unknown_pixels == 0:
            band_rows.append({
                "pasangan": row["name"],
                "band_px": band,
                "unknown_fraction_crop": 0.0,
                "SAD_255": np.nan,
                "MSE_255": np.nan,
                "MAE_01": np.nan,
                "unknown_pixels": 0,
                "matting_seconds": elapsed_sec,
                "status": "Tidak ada piksel unknown pada crop",
            })
        else:
            error = alpha_crop[unknown] - gt_crop[unknown]

            band_rows.append({
                "pasangan": row["name"],
                "band_px": band,
                "unknown_fraction_crop": float(unknown.mean()),
                "SAD_255": float(np.abs(error).sum() * 255),
                "MSE_255": float(np.mean(error ** 2) * 255 ** 2),
                "MAE_01": float(np.mean(np.abs(error))),
                "unknown_pixels": unknown_pixels,
                "matting_seconds": elapsed_sec,
                "status": "OK",
            })

        band_images.append(
            (row["name"], band, alpha_crop.copy(), gt_crop.copy())
        )

band_table = pd.DataFrame(band_rows)
display(band_table)

if band_images:
    fig, axes = plt.subplots(
        len(band_images),
        2,
        figsize=(8, 2.6 * len(band_images)),
        squeeze=False,
    )

    for i, (name, band, alpha_crop, gt_crop) in enumerate(band_images):
        axes[i, 0].imshow(alpha_crop, cmap="gray", vmin=0, vmax=1)
        axes[i, 0].set_title(f"{name} — alpha, band {band}px")

        axes[i, 1].imshow(gt_crop, cmap="gray", vmin=0, vmax=1)
        axes[i, 1].set_title("GT alpha, crop")

        axes[i, 0].axis("off")
        axes[i, 1].axis("off")

    plt.tight_layout()
    plt.show()
else:
    print("Tidak ada pasangan dengan GT alpha yang tersedia.")
```

**4.4 — estimasi warna foreground untuk kelima pasangan**
```python
for sample in samples:
    sample["foreground"] = np.clip(
        estimate_foreground_ml(sample["fg"].astype(np.float64), sample["alpha"].astype(np.float64), regularization=1e-5), 0, 1
    ).astype(np.float32)
fig, axes = plt.subplots(1, N_PAIRS, figsize=(4*N_PAIRS,4))
for ax, sample in zip(axes, samples):
    ax.imshow(sample["foreground"]); ax.set_title(sample["row"]["name"]); ax.axis("off")
plt.tight_layout(); plt.show()
```

## 5. Penempatan dan compositing

**5.1 — penempatan foreground ke background untuk lima pasangan**
```python
for sample in samples:
    row = sample["row"]
    fg = sample["foreground"]
    alpha = sample["alpha"]
    bg = sample["bg"]

    if row["name"] == "earbuds_paving_notebook":
        # Pertahankan ukuran relatif objek pada foto sumber.
        # Samakan ukuran bidang foto dengan background, lalu tempel di posisi sama.
        target_size = (bg.shape[1], bg.shape[0])

        if fg.shape[:2] != bg.shape[:2]:
            fg = cv2.resize(fg, target_size, interpolation=cv2.INTER_AREA)
            alpha = cv2.resize(
                alpha, target_size, interpolation=cv2.INTER_LINEAR
            )

        sample["fg_canvas"] = fg.astype(np.float32)
        sample["alpha_canvas"] = np.clip(alpha, 0, 1).astype(np.float32)
        continue

    # Penempatan bounding box untuk pasangan lain
    ys, xs = np.nonzero(alpha > 0.01)
    if len(xs) == 0:
        raise ValueError(f"Alpha kosong pada {row['name']}")

    ax0, ax1 = xs.min(), xs.max() + 1
    ay0, ay1 = ys.min(), ys.max() + 1
    bw, bh = ax1 - ax0, ay1 - ay0

    scale = (
        float(row["scale"])
        if row["scale"]
        else min(0.55 * bg.shape[1] / bw, 0.55 * bg.shape[0] / bh)
    )

    h, w = alpha.shape
    nw, nh = max(1, round(w * scale)), max(1, round(h * scale))
    interp = cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR

    fg_resized = cv2.resize(fg, (nw, nh), interpolation=interp)
    alpha_resized = cv2.resize(alpha, (nw, nh), interpolation=interp)

    ys2, xs2 = np.nonzero(alpha_resized > 0.01)
    bx0, bx1 = xs2.min(), xs2.max() + 1
    by0, by1 = ys2.min(), ys2.max() + 1

    x = (bg.shape[1] - (bx0 + bx1)) // 2
    y = (bg.shape[0] - (by0 + by1)) // 2

    if row["offset_x"] and row["offset_y"]:
        x, y = int(row["offset_x"]), int(row["offset_y"])

    margin = 3
    x = min(max(x, margin - bx0), bg.shape[1] - margin - bx1)
    y = min(max(y, margin - by0), bg.shape[0] - margin - by1)

    fg_canvas = np.zeros_like(bg)
    alpha_canvas = np.zeros(bg.shape[:2], dtype=np.float32)

    sx0, sy0 = max(0, -x), max(0, -y)
    dx0, dy0 = max(0, x), max(0, y)
    copy_w = min(nw - sx0, bg.shape[1] - dx0)
    copy_h = min(nh - sy0, bg.shape[0] - dy0)

    if copy_w > 0 and copy_h > 0:
        fg_canvas[dy0:dy0 + copy_h, dx0:dx0 + copy_w] = \
            fg_resized[sy0:sy0 + copy_h, sx0:sx0 + copy_w]
        alpha_canvas[dy0:dy0 + copy_h, dx0:dx0 + copy_w] = \
            alpha_resized[sy0:sy0 + copy_h, sx0:sx0 + copy_w]

    sample["fg_canvas"] = fg_canvas
    sample["alpha_canvas"] = alpha_canvas

fig, axes = plt.subplots(1, N_PAIRS, figsize=(4 * N_PAIRS, 4))
for ax, sample in zip(axes, samples):
    a = sample["alpha_canvas"][..., None]
    composite = a * sample["fg_canvas"] + (1 - a) * sample["bg"]
    ax.imshow(np.clip(composite, 0, 1))
    ax.set_title(sample["row"]["name"])
    ax.axis("off")

plt.tight_layout()
plt.show()
```

**5.2 — alpha blending dan feathering**
```python
for sample in samples:
    sigma = float(sample["row"]["feather"] or FEATHER_SIGMA)
    sample["alpha_feather"] = np.clip(cv2.GaussianBlur(sample["alpha_canvas"],(0,0),sigma),0,1) if sigma>0 else sample["alpha_canvas"].copy()
    a = sample["alpha_feather"][...,None]
    sample["composite_feather"] = np.clip(a*sample["fg_canvas"]+(1-a)*sample["bg"],0,1)
fig, axes = plt.subplots(1,N_PAIRS,figsize=(4*N_PAIRS,4))
for ax,sample in zip(axes,samples):
    ax.imshow(sample["composite_feather"]); ax.set_title(sample["row"]["name"]); ax.axis("off")
plt.tight_layout(); plt.show()
```

**5.3 — harmonisasi Lab untuk kelima pasangan**
```python
for sample in samples:
    alpha,bg,fg = sample["alpha_canvas"],sample["bg"],sample["fg_canvas"]
    strength = float(sample["row"]["harmonize"] or HARMONIZE_STRENGTH)
    obj = alpha >= 0.9
    if obj.sum()<20: obj = alpha>=0.5
    ys,xs = np.nonzero(alpha>0.01); context=np.zeros(alpha.shape,bool)
    if len(xs):
        pad=int(0.25*max(xs.max()-xs.min()+1,ys.max()-ys.min()+1))
        context[max(0,ys.min()-pad):min(alpha.shape[0],ys.max()+1+pad),max(0,xs.min()-pad):min(alpha.shape[1],xs.max()+1+pad)] = True
    bg_pixels=context & (alpha<=0.01)
    out=fg.copy()
    if obj.sum()>=20 and bg_pixels.sum()>=20:
        fl=cv2.cvtColor((fg*255).astype(np.uint8),cv2.COLOR_RGB2LAB).astype(np.float32)
        bl=cv2.cvtColor((bg*255).astype(np.uint8),cv2.COLOR_RGB2LAB).astype(np.float32)
        matched=(fl-fl[obj].mean(0)) * np.clip((bl[bg_pixels].std(0)+1e-5)/(fl[obj].std(0)+1e-5),0.6,1.6) + bl[bg_pixels].mean(0)
        matched=cv2.cvtColor(np.clip(matched,0,255).astype(np.uint8),cv2.COLOR_LAB2RGB).astype(np.float32)/255
        active=alpha>0.001; out[active]=(1-strength)*fg[active]+strength*matched[active]
    sample["foreground_harmonized"] = out
    a=sample["alpha_feather"][...,None]
    sample["composite_harmonized"] = np.clip(a*out+(1-a)*bg,0,1)
fig, axes = plt.subplots(1,N_PAIRS,figsize=(4*N_PAIRS,4))
for ax,sample in zip(axes,samples):
    ax.imshow(sample["composite_harmonized"]); ax.set_title(sample["row"]["name"]); ax.axis("off")
plt.tight_layout(); plt.show()
```

## 6. Poisson dan evaluasi

**6.1 — Poisson MIXED_CLONE dan NORMAL_CLONE untuk lima pasangan**
```python
for sample in samples:
    mask=(sample["alpha_canvas"]>0.5).astype(np.uint8)*255
    if POISSON_ERODE>0:
        k=cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(2*POISSON_ERODE+1,2*POISSON_ERODE+1))
        mask=cv2.erode(mask,k)
    ys,xs=np.nonzero(mask)
    if len(xs)==0: raise ValueError(f"Mask Poisson kosong pada {sample['row']['name']}; kurangi erosi.")
    center=(int((xs.min()+xs.max())//2),int((ys.min()+ys.max())//2))
    src=cv2.cvtColor((sample["foreground_harmonized"]*255).astype(np.uint8),cv2.COLOR_RGB2BGR)
    dst=cv2.cvtColor((sample["bg"]*255).astype(np.uint8),cv2.COLOR_RGB2BGR)
    # Kirim salinan mask: cv2.seamlessClone dapat mengubah buffer mask di tempat.
    mixed=cv2.seamlessClone(src,dst,mask.copy(),center,cv2.MIXED_CLONE)
    normal=cv2.seamlessClone(src,dst,mask.copy(),center,cv2.NORMAL_CLONE)
    sample["composite_mixed"]=cv2.cvtColor(mixed,cv2.COLOR_BGR2RGB).astype(np.float32)/255
    sample["composite_normal"]=cv2.cvtColor(normal,cv2.COLOR_BGR2RGB).astype(np.float32)/255
fig, axes=plt.subplots(3,N_PAIRS,figsize=(4*N_PAIRS,11))
for i,sample in enumerate(samples):
    for j,key in enumerate(["composite_harmonized","composite_mixed","composite_normal"]):
        axes[j,i].imshow(sample[key]); axes[j,i].set_title(f"{sample['row']['name']} — {key}"); axes[j,i].axis("off")
plt.tight_layout(); plt.show()
```

**6.2 — banding seam sederhana dan tampilkan keluaran tiap metode**
```python
for sample in samples:
    obj=sample["alpha_canvas"]>0.5
    distance=cv2.distanceTransform(obj.astype(np.uint8),cv2.DIST_L2,5)
    weight=np.clip(distance,0,1)*obj
    sample["composite_seam"] = sample["composite_mixed"]*weight[...,None] + sample["composite_harmonized"]*(1-weight[...,None])

fig, axes=plt.subplots(1,N_PAIRS,figsize=(4*N_PAIRS,4))
for ax,sample in zip(axes,samples):
    ax.imshow(sample["composite_seam"]); ax.set_title(sample["row"]["name"]); ax.axis("off")
plt.tight_layout(); plt.show()

# output_dir=DATA/"outputs_notebook"; output_dir.mkdir(parents=True,exist_ok=True)
# for sample in samples:
#     for key in ["composite_harmonized","composite_mixed","composite_normal","composite_seam"]:
#         bgr=cv2.cvtColor((np.clip(sample[key],0,1)*255).astype(np.uint8),cv2.COLOR_RGB2BGR)
#         cv2.imencode(".png",bgr)[1].tofile(str(output_dir/f"{sample['row']['name']}_{key}.png"))
# print(f"Lima pasangan disimpan di {output_dir}")
```

**6.3 — hitung metrik untuk pasangan yang memiliki reference**
```python
scores=[]
for sample in samples:
    row=sample["row"]
    if not row["reference"] or not (ROOT/row["reference"]).exists():
        print(f"{row['name']}: reference tidak ada, metrik dilewati.")
        continue
    ref=read_rgb(ROOT/row["reference"])
    if ref.shape!=sample["bg"].shape:
        ref=cv2.resize(ref,(sample["bg"].shape[1],sample["bg"].shape[0]),interpolation=cv2.INTER_AREA)
    for key in ["composite_harmonized","composite_mixed","composite_normal","composite_seam"]:
        image=sample[key]; mse=float(np.mean((image-ref)**2))
        scores.append({"pasangan":row["name"],"metode":key,"PSNR":float("inf") if mse==0 else -10*np.log10(mse),
                       "SSIM":structural_similarity(image,ref,channel_axis=2,data_range=1.0)})
display(pd.DataFrame(scores))
```

**6.4 — ablation feathering untuk H3**
```python
sigma_values = [0, 1, 2, 4, 8]
feather_rows = []
feather_images = []
for sample in samples:
    alpha = sample["alpha_canvas"]
    obj = alpha > 0.5
    ring = cv2.dilate(obj.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    for sigma in sigma_values:
        alpha_test = np.clip(cv2.GaussianBlur(alpha, (0, 0), sigma), 0, 1) if sigma > 0 else alpha.copy()
        image = np.clip(alpha_test[..., None]*sample["fg_canvas"] + (1-alpha_test[..., None])*sample["bg"], 0, 1)
        gx = cv2.Sobel(alpha_test, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(alpha_test, cv2.CV_32F, 0, 1, ksize=3)
        edge_sharpness = float(np.mean(np.sqrt(gx[ring]**2 + gy[ring]**2))) if ring.any() else np.nan
        result = {"pasangan": sample["row"]["name"], "sigma": sigma, "edge_sharpness": edge_sharpness}
        ref_path = sample["row"]["reference"]
        if ref_path and (ROOT / ref_path).exists():
            ref = read_rgb(ROOT / ref_path)
            if ref.shape != image.shape:
                ref = cv2.resize(ref, (image.shape[1], image.shape[0]), interpolation=cv2.INTER_AREA)
            mse = float(np.mean((image-ref)**2))
            result["PSNR"] = float("inf") if mse == 0 else float(-10*np.log10(mse))
            result["SSIM"] = float(structural_similarity(image, ref, channel_axis=2, data_range=1.0))
        else:
            result["PSNR"], result["SSIM"] = np.nan, np.nan
        feather_rows.append(result)
        if sigma in (0, 2, 8):
            feather_images.append((sample["row"]["name"], sigma, image))
feather_table = pd.DataFrame(feather_rows)
display(feather_table)
fig, axes = plt.subplots(len(samples), 3, figsize=(12, 3*len(samples)), squeeze=False)
for i, sample in enumerate(samples):
    for j, sigma in enumerate((0, 2, 8)):
        image = next(img for name, s, img in feather_images if name == sample["row"]["name"] and s == sigma)
        axes[i, j].imshow(image); axes[i, j].set_title(f"{sample['row']['name']} — sigma {sigma}"); axes[i, j].axis("off")
plt.tight_layout(); plt.show()
```

**6.5 — ablation kekuatan harmonisasi untuk H1 dan H4**
```python
strength_values = [0, 0.25, 0.5, 0.75, 1.0]
harm_rows = []
harm_images = []
for sample in samples:
    alpha, bg, fg = sample["alpha_canvas"], sample["bg"], sample["fg_canvas"]
    obj = alpha >= 0.9
    if obj.sum() < 20: obj = alpha >= 0.5
    ys, xs = np.nonzero(alpha > 0.01)
    context = np.zeros(alpha.shape, bool)
    if len(xs):
        pad = int(0.25*max(xs.max()-xs.min()+1, ys.max()-ys.min()+1))
        context[max(0,ys.min()-pad):min(alpha.shape[0],ys.max()+1+pad), max(0,xs.min()-pad):min(alpha.shape[1],xs.max()+1+pad)] = True
    bg_pixels = context & (alpha <= 0.01)
    fl = cv2.cvtColor((fg*255).astype(np.uint8), cv2.COLOR_RGB2LAB).astype(np.float32)
    bl = cv2.cvtColor((bg*255).astype(np.uint8), cv2.COLOR_RGB2LAB).astype(np.float32)
    if obj.sum() < 20 or bg_pixels.sum() < 20:
        continue
    ratio = np.clip((bl[bg_pixels].std(0)+1e-5)/(fl[obj].std(0)+1e-5), 0.6, 1.6)
    matched_lab = (fl-fl[obj].mean(0))*ratio + bl[bg_pixels].mean(0)
    matched = cv2.cvtColor(np.clip(matched_lab,0,255).astype(np.uint8), cv2.COLOR_LAB2RGB).astype(np.float32)/255
    for strength in strength_values:
        out = fg.copy(); active = alpha > 0.001
        out[active] = (1-strength)*fg[active] + strength*matched[active]
        dmean = float(np.linalg.norm(fl[obj].mean(0)-bl[bg_pixels].mean(0)))
        dmean_after = float(np.linalg.norm(((1-strength)*fl[obj] + strength*matched_lab[obj]).mean(0)-bl[bg_pixels].mean(0)))
        dstd_after = float(np.linalg.norm(((1-strength)*fl[obj] + strength*matched_lab[obj]).std(0)-bl[bg_pixels].std(0)))
        a = sample["alpha_feather"][..., None]
        image = np.clip(a*out+(1-a)*bg, 0, 1)
        result = {"pasangan": sample["row"]["name"], "strength": strength, "dmean_before": dmean,
                  "dmean_after": dmean_after, "dstd_after": dstd_after}
        ref_path = sample["row"]["reference"]
        if ref_path and (ROOT/ref_path).exists():
            ref = read_rgb(ROOT/ref_path)
            if ref.shape != image.shape: ref = cv2.resize(ref, (image.shape[1],image.shape[0]), interpolation=cv2.INTER_AREA)
            mse = float(np.mean((image-ref)**2))
            result["PSNR"] = float("inf") if mse == 0 else float(-10*np.log10(mse))
            result["SSIM"] = float(structural_similarity(image,ref,channel_axis=2,data_range=1.0))
        else:
            result["PSNR"], result["SSIM"] = np.nan, np.nan
        harm_rows.append(result)
        if strength in (0, 0.5, 1.0): harm_images.append((sample["row"]["name"],strength,image))
harm_table = pd.DataFrame(harm_rows)
display(harm_table)
fig, axes = plt.subplots(len(samples), 3, figsize=(12,3*len(samples)), squeeze=False)
for i, sample in enumerate(samples):
    for j, strength in enumerate((0,0.5,1.0)):
        image = next(img for name,s,img in harm_images if name == sample["row"]["name"] and s == strength)
        axes[i,j].imshow(image); axes[i,j].set_title(f"{sample['row']['name']} — strength {strength}"); axes[i,j].axis("off")
plt.tight_layout(); plt.show()
```

**6.6 — uji Poisson dengan koreksi DC untuk H5**
```python
poisson_rows = []
poisson_images = []
for sample in samples:
    mask = (sample["alpha_canvas"] > 0.5).astype(np.uint8)
    if POISSON_ERODE > 0:
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2*POISSON_ERODE+1,2*POISSON_ERODE+1))
        mask = cv2.erode(mask,k)
    ys,xs = np.nonzero(mask)
    if len(xs) == 0: raise ValueError(f"Mask kosong untuk {sample['row']['name']}")
    center = (int((xs.min()+xs.max())//2), int((ys.min()+ys.max())//2))
    src = cv2.cvtColor((sample["foreground_harmonized"]*255).astype(np.uint8),cv2.COLOR_RGB2BGR)
    dst = cv2.cvtColor((sample["bg"]*255).astype(np.uint8),cv2.COLOR_RGB2BGR)
    mixed = cv2.cvtColor(cv2.seamlessClone(src,dst,mask*255,center,cv2.MIXED_CLONE),cv2.COLOR_BGR2RGB).astype(np.float32)/255
    normal = cv2.cvtColor(cv2.seamlessClone(src,dst,mask*255,center,cv2.NORMAL_CLONE),cv2.COLOR_BGR2RGB).astype(np.float32)/255
    binary = mask > 0
    distance = cv2.distanceTransform(mask,cv2.DIST_L2,5)
    weight = distance/(distance.max()+1e-6)
    interior = distance >= max(1.0, 0.25*float(distance.max()))
    delta = (sample["foreground_harmonized"] - mixed)[interior].mean(axis=0) if interior.any() else np.zeros(3)
    dc = np.clip(mixed + weight[...,None]*delta,0,1)
    variants = {"feather_harm":sample["composite_harmonized"],"poisson_mixed":mixed,"poisson_normal":normal,"poisson_dc":dc}
    ref_path = sample["row"]["reference"]
    ref = read_rgb(ROOT/ref_path) if ref_path and (ROOT/ref_path).exists() else None
    for method,image in variants.items():
        result = {"pasangan":sample["row"]["name"],"metode":method,"foreground_pixels":int(binary.sum())}
        if ref is not None:
            if ref.shape != image.shape: ref=cv2.resize(ref,(image.shape[1],image.shape[0]),interpolation=cv2.INTER_AREA)
            mse=float(np.mean((image-ref)**2))
            result["PSNR"] = float("inf") if mse==0 else float(-10*np.log10(mse))
            result["SSIM"] = float(structural_similarity(image,ref,channel_axis=2,data_range=1.0))
        else:
            result["PSNR"],result["SSIM"] = np.nan,np.nan
        poisson_rows.append(result)
        if method in ("feather_harm","poisson_mixed","poisson_normal","poisson_dc"):
            poisson_images.append((sample["row"]["name"],method,image))
poisson_table=pd.DataFrame(poisson_rows)
display(poisson_table)
fig,axes=plt.subplots(len(samples),4,figsize=(16,3.2*len(samples)),squeeze=False)
for i,sample in enumerate(samples):
    for j,method in enumerate(("feather_harm","poisson_mixed","poisson_normal","poisson_dc")):
        image=next(img for name,m,img in poisson_images if name==sample["row"]["name"] and m==method)
        axes[i,j].imshow(image); axes[i,j].set_title(f"{sample['row']['name']} — {method}"); axes[i,j].axis("off")
plt.tight_layout(); plt.show()
```

**6.7 — rangkum kategori kondisi sulit untuk H6**
```python
case_tags = {
    "anggrek_bata": ("tepi halus", "latar bertekstur", "lintas sesi"),
    "kemoceng_tembok": ("tepi halus", "latar halus", "lintas sesi"),
    "kotak_kayu": ("tepi keras", "latar halus", "satu sesi"),
    "kotak_besi": ("tepi keras", "latar halus", "satu sesi"),
    "earbuds_paving_notebook": ("tepi keras", "latar bertekstur", "satu sesi"),
}
case_rows=[]
for sample in samples:
    name=sample["row"]["name"]
    case_rows.append({"pasangan":name,"tepi":case_tags[name][0],"latar":case_tags[name][1],"sesi":case_tags[name][2],
                      "alpha_unknown_fraction":float(np.mean(sample["trimap"]==0.5)),
                      "mask_area_fraction":float(np.mean(sample["alpha_canvas"]>0.5))})
display(pd.DataFrame(case_rows))
```

**6.8 — hitung pilihan survei untuk H1 dan H5**
```python
survey_path = (
    DATA
    / "survey"
    / "Survei Evaluasi Kualitas Image Compositing (Responses) - Form Responses 1.csv"
)
labels_path = DATA / "survey_cards" / "labels.json"

responses = pd.read_csv(survey_path, dtype=str, keep_default_na=False)
survey_labels = json.loads(labels_path.read_text(encoding="utf-8"))

records = []

for _, respondent in responses.iterrows():
    for question_no, pair_name in enumerate(
        ("anggrek_bata", "kemoceng_tembok", "kotak_kayu", "kotak_besi"),
        start=1,
    ):
        question_col = next(
            c for c in responses.columns
            if c.startswith(f"Soal {question_no}.")
        )

        # CSV berisi "Option A/B/C"; ambil huruf pilihannya.
        choice_text = respondent[question_col].strip().upper()
        choice = choice_text.removeprefix("OPTION ").strip()

        if choice in ("A", "B", "C"):
            records.append({
                "responden": respondent["Nama / Inisial Responden"],
                "pasangan": pair_name,
                "pilihan": choice,
                "metode": survey_labels[pair_name][choice],
            })

survey_votes = pd.DataFrame(
    records,
    columns=["responden", "pasangan", "pilihan", "metode"],
)

if survey_votes.empty:
    raise ValueError("Tidak ada jawaban survei A/B/C yang berhasil dibaca.")

survey_summary = (
    survey_votes.groupby(["pasangan", "metode"])
    .size()
    .rename("suara")
    .reset_index()
)

display(survey_summary)
display(
    survey_votes.groupby("metode")
    .size()
    .rename("suara_total")
    .reset_index()
)
```

## 7. Hipotesis dan progres

Hipotesis awal mengacu pada [HIPOTESIS.md](../HIPOTESIS.md). Notebook memuat empat pasangan inti (`anggrek_bata`, `kemoceng_tembok`, `kotak_kayu`, `kotak_besi`) ditambah satu pasangan tambahan khusus notebook (`earbuds_paving_notebook`). Pasangan tambahan tidak masuk `pairs.csv`, tidak punya GT alpha/reference, dan tidak disurvei; karena itu ia tidak dipakai untuk klaim kuantitatif berbasis reference. Angka di bawah dibaca dari output yang tersimpan di `docs/Notebook.ipynb`.

**Catatan reproduksibilitas.** Kode sel dan output yang tersimpan di notebook sudah selaras: validasi alpha sudah memakai crop GT dan piksel unknown, ablation band mencetak `status`, dan parser survei sudah menangani format `Option A/B/C`. Angka di bawah adalah ringkasan output tersebut; bila notebook dijalankan ulang dengan versi pustaka yang berbeda, nilai dapat sedikit bergeser.

### Hipotesis awal dan kecocokan dengan output

| Hipotesis | Hasil yang tercatat | Penilaian sementara |
|---|---|---|
| **H1 — harmonisasi Lab membantu pasangan lintas sesi dan memperbaiki persepsi.** | Pada strength 0→0.5, jarak mean Lab (L1, skala Lab OpenCV float) turun 19.082→9.540 untuk `anggrek_bata` dan 53.102→26.551 untuk `kemoceng_tembok`. Namun survei memilih `feather` dibanding `feather_harm` pada dua pasangan ini: 3–1 dan 4–0. | **Campuran.** Statistik mean warna mendukung efek harmonisasi, tetapi pilihan responden tidak mendukung klaim bahwa hasilnya lebih realistis pada dua pasangan lintas sesi yang disurvei. Tidak ada reference komposit yang sesuai untuk menguji kualitas objektif pasangan lintas sesi. |
| **H2 — band unknown yang lebih lebar menurunkan error alpha pada tepi halus, dengan biaya waktu.** | Untuk anggrek, MAE turun 0.1625 (band 3) ke minimum 0.1060 (band 15), lalu 0.1097 (band 31). Untuk kemoceng, MAE turun 0.2596→0.1557 dari band 3 ke 31. SAD_255 justru naik 245,708→925,006 dan 230,677→843,284 karena piksel unknown bertambah. Waktu naik 0.135→15.801 detik (anggrek) dan 0.049→5.382 detik (kemoceng). | **Sebagian didukung.** MAE mendukung perbaikan saat band melebar, terutama untuk kemoceng; prediksi SAD turun tidak didukung. SAD harus dibaca bersama jumlah piksel unknown. |
| **H3 — sigma feather sekitar 1–2 px memberi kompromi terbaik; sigma besar mengaburkan tepi.** | Edge sharpness turun dari sigma 0 ke 8 pada semua pasangan; misalnya anggrek 0.2148→0.0948 dan kemoceng 0.1128→0.0699. Pada dua pasangan dengan reference, sigma 0 memberi PSNR/SSIM tertinggi: kayu 21.364/0.9320; besi 27.637/0.9060. | **Sebagian didukung.** Penurunan ketajaman tepi saat sigma naik terlihat, tetapi optimum sigma 1–2 tidak didukung metrik reference; sigma 0 sedikit lebih baik untuk dua acuan yang tersedia. |
| **H4 — kekuatan harmonisasi menurunkan jarak mean Lab, tetapi kekuatan tinggi dapat menurunkan kemiripan.** | Jarak mean Lab turun hampir monoton sampai strength 1. Pada `kotak_kayu`, PSNR/SSIM strength 0 adalah 21.439/0.9330 dan strength 0.5 adalah 21.332/0.9297. Pada `kotak_besi`, 27.699/0.9065 turun menjadi 27.639/0.9059. | **Sebagian didukung.** Penurunan jarak warna terjadi, sementara reference satu sesi menunjukkan skor terbaik di strength 0, bukan 0.5–0.75. Klaim tentang pasangan lintas sesi belum bisa diuji secara objektif. |
| **H5 — Poisson harmonized disukai untuk kotak keras, tetapi menurunkan skor; koreksi DC membantu sebagian.** | Pada kayu, feather-harmonized 21.335/0.9297; mixed 19.406/0.9013; normal 19.865/0.9132; DC 21.318/0.9301. Pada besi, feather-harmonized 27.633/0.9058; mixed 26.908/0.8959; normal 26.918/0.8960; DC 27.616/0.9057. Dari survei dua kotak, pilihan `poisson_harm` hanya 1/10; `feather` mendapat 4/10 dan `feather_harm` 5/10. | **Tidak didukung pada dua acuan dan survei ini.** Semua varian Poisson mendapat PSNR/SSIM lebih rendah daripada feather-harmonized; DC memperbaiki mixed sedikit tetapi tidak menyamai baseline. |
| **H6 — kondisi tepi halus/latar sulit lebih rentan terhadap artefak daripada kotak di latar halus.** | Fraksi unknown pada trimap: anggrek 17.74%, kemoceng 8.69%, kayu 2.03%, besi 0.96%, `earbuds_paving_notebook` 1.23%. Grid visual menunjukkan artefak Poisson pada sejumlah kasus, tetapi tidak ada metrik reference yang sebanding untuk pasangan lintas sesi/tepi halus. | **Belum dapat dinilai secara menyeluruh.** Fraksi unknown menandakan area yang diminta untuk diestimasi, bukan ukuran error. Jumlah kasus dan acuan tidak cukup untuk menyimpulkan efek kategori secara kuat. |

### Tiga kasus gagal yang tampak pada output

**1. `earbuds_paving_notebook` — Poisson `MIXED_CLONE`:** case earbuds putih hampir hilang pada hasil `poisson_mixed`; `NORMAL_CLONE` juga menghasilkan case yang pudar/berbayang. Hasil `feather_harm` masih menampilkan objek. Kemungkinan penyebabnya gradien objek yang halus dan mask biner Poisson yang tidak mempertahankan warna/isi objek dengan baik.

**Sel kode — kasus 1 (`earbuds_paving_notebook`)** (jalankan setelah sel 6.1):

```python
# Kasus 1: earbuds_paving_notebook
name = "earbuds_paving_notebook"
sample = next(s for s in samples if s["row"]["name"] == name)
methods = [
    ("composite_harmonized", "feather_harm (baseline)"),
    ("composite_mixed", "Poisson MIXED_CLONE"),
    ("composite_normal", "Poisson NORMAL_CLONE"),
]

ys, xs = np.nonzero(sample["alpha_canvas"] > 0.01)
pad = max(
    40,
    int(0.35 * max(ys.max() - ys.min() + 1, xs.max() - xs.min() + 1)),
)
y0, y1 = max(0, ys.min() - pad), min(sample["bg"].shape[0], ys.max() + 1 + pad)
x0, x1 = max(0, xs.min() - pad), min(sample["bg"].shape[1], xs.max() + 1 + pad)

fig, axes = plt.subplots(1, len(methods), figsize=(15, 5))
for ax, (key, label) in zip(axes, methods):
    ax.imshow(np.clip(sample[key][y0:y1, x0:x1], 0, 1))
    ax.set_title(f"{name} — {label}", fontsize=10)
    ax.axis("off")
plt.tight_layout()
plt.show()
```

**2. `anggrek_bata` — Poisson:** hasil `poisson_mixed` tampak menggelapkan dan memecah detail bunga dibanding `feather_harm`. Tidak ada reference komposit untuk mengukur besar error, jadi ini kegagalan visual pada output yang tersimpan.

**Sel kode — kasus 2 (`anggrek_bata`)** (jalankan setelah sel 6.1):

```python
# Kasus 2: anggrek_bata
name = "anggrek_bata"
sample = next(s for s in samples if s["row"]["name"] == name)
methods = [
    ("composite_harmonized", "feather_harm (baseline)"),
    ("composite_mixed", "Poisson MIXED_CLONE"),
    ("composite_normal", "Poisson NORMAL_CLONE"),
]

ys, xs = np.nonzero(sample["alpha_canvas"] > 0.01)
pad = max(
    40,
    int(0.35 * max(ys.max() - ys.min() + 1, xs.max() - xs.min() + 1)),
)
y0, y1 = max(0, ys.min() - pad), min(sample["bg"].shape[0], ys.max() + 1 + pad)
x0, x1 = max(0, xs.min() - pad), min(sample["bg"].shape[1], xs.max() + 1 + pad)

fig, axes = plt.subplots(1, len(methods), figsize=(15, 5))
for ax, (key, label) in zip(axes, methods):
    ax.imshow(np.clip(sample[key][y0:y1, x0:x1], 0, 1))
    ax.set_title(f"{name} — {label}", fontsize=10)
    ax.axis("off")
plt.tight_layout()
plt.show()
```

**3. `kotak_kayu` — Poisson:** teks/tepi kotak tampak berbayang atau berubah setelah `seamlessClone`; skor juga turun dari `feather_harm` 21.336 dB / 0.9298 SSIM menjadi 19.159 dB / 0.8868 untuk `poisson_mixed` dan 19.600 dB / 0.8964 untuk `poisson_normal`.

**Sel kode — kasus 3 (`kotak_kayu`)** (jalankan setelah sel 6.1):

```python
# Kasus 3: kotak_kayu
name = "kotak_kayu"
sample = next(s for s in samples if s["row"]["name"] == name)
methods = [
    ("composite_harmonized", "feather_harm (baseline)"),
    ("composite_mixed", "Poisson MIXED_CLONE"),
    ("composite_normal", "Poisson NORMAL_CLONE"),
]

ys, xs = np.nonzero(sample["alpha_canvas"] > 0.01)
pad = max(
    40,
    int(0.35 * max(ys.max() - ys.min() + 1, xs.max() - xs.min() + 1)),
)
y0, y1 = max(0, ys.min() - pad), min(sample["bg"].shape[0], ys.max() + 1 + pad)
x0, x1 = max(0, xs.min() - pad), min(sample["bg"].shape[1], xs.max() + 1 + pad)

fig, axes = plt.subplots(1, len(methods), figsize=(15, 5))
for ax, (key, label) in zip(axes, methods):
    ax.imshow(np.clip(sample[key][y0:y1, x0:x1], 0, 1))
    ax.set_title(f"{name} — {label}", fontsize=10)
    ax.axis("off")
plt.tight_layout()
plt.show()
```

### Perubahan yang dicoba dan hasilnya

- **Lebar band trimap 3, 7, 15, 31 px:** area unknown dan waktu komputasi bertambah saat band melebar. MAE alpha membaik pada dua pasangan tepi halus (anggrek 0.1625→0.1060 pada band 15, kemoceng 0.2596→0.1557 pada band 31), tetapi SAD total bertambah karena jumlah piksel yang ikut dihitung juga meningkat.
- **Sigma feather 0, 1, 2, 4, 8:** ketajaman tepi turun konsisten. Untuk dua pasangan yang punya reference (kayu dan besi), hasil terbaik menurut PSNR/SSIM berada di sigma 0; feather yang lebih besar tidak memperbaiki skor.
- **Strength harmonisasi 0, 0.25, 0.5, 0.75, 1:** jarak mean Lab menuju background turun saat strength meningkat. Namun pada kayu dan besi, skor reference memburuk dari strength 0; survei juga lebih sering memilih `feather` tanpa harmonisasi daripada `feather_harm` untuk anggrek dan kemoceng.
- **Poisson mixed, normal, dan koreksi DC:** DC menaikkan skor sedikit dibanding mixed pada kayu (19.406→21.318 dB) dan besi (26.908→27.616 dB), tetapi keduanya tetap di bawah `feather_harm`. Kasus visual case earbuds dan anggrek juga menunjukkan Poisson dapat merusak objek/tepi.

### Survei lima responden

Terdapat 20 pilihan (lima responden × empat pasangan). Dengan pemetaan A/B/C di `data/survey_cards/labels.json`, total suara adalah `feather` **11**, `feather_harm` **6**, dan `poisson_harm` **3**.

| Pasangan | feather | feather_harm | poisson_harm |
|---|---:|---:|---:|
| anggrek_bata | 3 | 1 | 1 |
| kemoceng_tembok | 4 | 0 | 1 |
| kotak_kayu | 3 | 1 | 1 |
| kotak_besi | 1 | 4 | 0 |

Hasil ini hanya menggambarkan lima responden dan empat kartu komposit yang disurvei. Secara keseluruhan `feather` paling banyak dipilih; pengecualian yang menonjol adalah kotak besi, ketika `feather_harm` memperoleh 4 dari 5 suara.

### Keterbatasan eksperimen

- Hanya lima pasangan (empat inti + satu tambahan); perbandingan kategori kondisi bersifat deskriptif.
- GT alpha hanya tersedia untuk anggrek dan kemoceng, dan metrik dihitung pada crop serta piksel unknown saja. Tiga pasangan lain (termasuk pasangan tambahan) tidak dapat dinilai dengan SAD/MSE alpha.
- Reference komposit hanya tersedia untuk kotak kayu dan besi. Karena itu PSNR/SSIM tidak menilai pasangan lintas sesi, anggrek/kemoceng, atau pasangan tambahan.
- Reference yang dipakai adalah foto foreground asli, bukan ground-truth komposit hasil pemotretan dengan background baru. Perbedaan posisi, pencahayaan, dan background ikut memengaruhi PSNR/SSIM; metrik tersebut bukan penilaian murni kualitas blending.
- Survei hanya melibatkan lima responden dan empat pasangan inti; pasangan tambahan tidak disurvei, dan hasilnya tidak cukup untuk generalisasi luas.
- Pasangan tambahan `earbuds_paving_notebook` hanya dinilai secara visual dan deskriptif; angka `NaN` pada metriknya bukan berarti skor nol.

## 8. Checklist

- [ ] Jalankan sel berurutan; tiap tahap memproses lima pasangan dan menampilkan hasil untuk lima pasangan.
- [ ] Periksa mask, trimap, alpha, foreground, dan keluaran tiap metode.
- [ ] Validasi GT alpha/reference jika tersedia; jangan klaim metrik tanpa ground truth.
- [ ] Catat minimal tiga kegagalan yang benar-benar diamati beserta perubahan yang dicoba.
- [ ] Pindahkan Bagian 7 ini ke sel notebook dan lengkapi deklarasi penggunaan AI sesuai instruksi tugas.

