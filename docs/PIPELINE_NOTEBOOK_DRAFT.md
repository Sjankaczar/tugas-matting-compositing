# Tugas CPMK 4 — Track M (Matting & Compositing)

**NRP:** `5054241025`  
**Status:** draf notebook mandiri; belum dijalankan pada seluruh data final.

Notebook ini dijalankan berurutan dari sel pertama sampai terakhir. Setiap sel mengerjakan satu tahap pipeline untuk lima pasangan sekaligus dan menampilkan hasil tiap pasangan. Empat pasangan pertama berasal dari `pairs.csv`; pasangan kelima memakai dua foto raw yang sebelumnya belum dipakai: foto objek earbuds sebagai foreground dan foto dinding/paving kosong sebagai background. Manifest tidak diubah. Tidak ada pemanggilan `run_all.py`, `run.py`, atau modul dari `src`; implementasi eksperimen berada di sel notebook.

## 1. Metode berdasarkan NRP

- D1 = 5: Track M, Matting & Compositing.
- D2 = 2: Poisson `cv2.MIXED_CLONE`.
- D3 = 0: closed-form matting dengan trimap.
- Pipeline: trimap → closed-form alpha → estimasi foreground → penempatan ke background → alpha blending/feathering → harmonisasi Lab → Poisson.
- Pembanding: Poisson `NORMAL_CLONE` dan koreksi seam.

## 2. Setup

Pasang dependensi satu kali dari terminal: `numpy`, `pandas`, `opencv-python`, `matplotlib`, `pymatting`, `scikit-image`. LPIPS opsional dan memerlukan `torch` serta `lpips`.

**In [1] — import dan parameter eksperimen**
```python
from pathlib import Path
import cv2
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pymatting import estimate_alpha_cf, estimate_foreground_ml
from skimage.metrics import structural_similarity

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

**In [2] — baca dan validasi manifest**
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
    "fg": "data/raw/IMG_20261221_114011_610.jpg",
    "bg": "data/raw/IMG_20261221_113539_106.jpg",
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

**In [3] — baca lima pasangan foreground/background dan siapkan mask**
```python
def read_rgb(path, max_side=1200):
    image = cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"Gagal membaca citra: {path}")
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB).astype(np.float32) / 255
    h, w = image.shape[:2]
    scale = min(1.0, max_side / max(h, w))
    if scale < 1:
        image = cv2.resize(image, (round(w*scale), round(h*scale)), interpolation=cv2.INTER_AREA)
    return image

samples = []
for _, row in pairs.iterrows():
    fg = read_rgb(ROOT / row["fg"])
    bg = read_rgb(ROOT / row["bg"])
    if row["mask"]:
        mask = cv2.imdecode(np.fromfile(str(ROOT / row["mask"]), dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
        if mask is None:
            raise ValueError(f"Gagal membaca mask: {row['mask']}")
        mask = mask.astype(np.float32) / 255
    else:
        # Mask awal GrabCut untuk earbuds; periksa hasilnya dan revisi manual bila perlu.
        h, w = fg.shape[:2]
        labels = np.zeros((h, w), np.uint8)
        rect = (int(0.36*w), int(0.32*h), int(0.32*w), int(0.48*h))
        bg_model = np.zeros((1, 65), np.float64)
        fg_model = np.zeros((1, 65), np.float64)
        cv2.grabCut((fg*255).astype(np.uint8), labels, rect, bg_model, fg_model, 5, cv2.GC_INIT_WITH_RECT)
        mask = np.isin(labels, [cv2.GC_FGD, cv2.GC_PR_FGD]).astype(np.float32)
    if mask.shape != fg.shape[:2]:
        mask = cv2.resize(mask, (fg.shape[1], fg.shape[0]), interpolation=cv2.INTER_NEAREST)
    samples.append({"row": row, "fg": fg, "bg": bg, "mask": mask})

fig, axes = plt.subplots(N_PAIRS, 3, figsize=(12, 4*N_PAIRS), squeeze=False)
for i, sample in enumerate(samples):
    for j, (image, title) in enumerate([(sample["fg"],"Foreground"),(sample["bg"],"Background"),(sample["mask"],"Mask")]):
        axes[i,j].imshow(image, cmap="gray" if image.ndim == 2 else None)
        axes[i,j].set_title(f"{sample['row']['name']} — {title}"); axes[i,j].axis("off")
plt.tight_layout(); plt.show()
```

## 4. Matting

**In [4] — buat trimap untuk kelima pasangan**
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

**In [5] — hitung alpha closed-form untuk kelima pasangan**
```python
for sample in samples:
    sample["alpha"] = np.clip(
        estimate_alpha_cf(sample["fg"].astype(np.float64), sample["trimap"].astype(np.float64)), 0, 1
    ).astype(np.float32)

fig, axes = plt.subplots(2, N_PAIRS, figsize=(4*N_PAIRS,7))
for i, sample in enumerate(samples):
    axes[0,i].imshow(sample["trimap"], cmap="gray", vmin=0, vmax=1); axes[0,i].set_title(f"{sample['row']['name']} — trimap")
    axes[1,i].imshow(sample["alpha"], cmap="gray", vmin=0, vmax=1); axes[1,i].set_title("alpha closed-form")
    axes[0,i].axis("off"); axes[1,i].axis("off")
plt.tight_layout(); plt.show()
```

**In [6] — validasi alpha dengan GT jika tersedia**
```python
alpha_scores = []
for sample in samples:
    row = sample["row"]
    if row["gt_alpha"] and (ROOT / row["gt_alpha"]).exists():
        gt = cv2.imdecode(np.fromfile(str(ROOT / row["gt_alpha"]), dtype=np.uint8), cv2.IMREAD_GRAYSCALE).astype(np.float32)/255
        if gt.shape != sample["alpha"].shape:
            gt = cv2.resize(gt, (sample["alpha"].shape[1],sample["alpha"].shape[0]), interpolation=cv2.INTER_AREA)
        unknown = sample["trimap"] == 0.5
        error = np.abs(sample["alpha"][unknown]-gt[unknown])
        alpha_scores.append({"pasangan":row["name"],"SAD":error.sum()*255,"MSE":np.mean(error**2)*255**2,"MAE_01":error.mean()})
        sample["gt_alpha_image"] = gt
    else:
        alpha_scores.append({"pasangan":row["name"],"SAD":np.nan,"MSE":np.nan,"MAE_01":np.nan})
display(pd.DataFrame(alpha_scores))
```

**In [7] — estimasi warna foreground untuk kelima pasangan**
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

**In [8] — tempatkan foreground ke background untuk lima pasangan**
```python
for sample in samples:
    row, fg, alpha, bg = sample["row"], sample["foreground"], sample["alpha"], sample["bg"]
    ys, xs = np.nonzero(alpha > 0.01)
    if len(xs) == 0:
        raise ValueError(f"Alpha kosong pada {row['name']}")
    bw, bh = xs.max()-xs.min()+1, ys.max()-ys.min()+1
    scale = float(row["scale"]) if row["scale"] else min(0.55*bg.shape[1]/bw, 0.55*bg.shape[0]/bh)
    nw, nh = max(1,round(fg.shape[1]*scale)), max(1,round(fg.shape[0]*scale))
    interp = cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR
    f = cv2.resize(fg,(nw,nh),interpolation=interp); a = cv2.resize(alpha,(nw,nh),interpolation=interp)
    x,y = (int(row["offset_x"]),int(row["offset_y"])) if row["offset_x"] and row["offset_y"] else ((bg.shape[1]-nw)//2,(bg.shape[0]-nh)//2)
    x,y = int(np.clip(x,0,max(0,bg.shape[1]-nw))),int(np.clip(y,0,max(0,bg.shape[0]-nh)))
    fc, ac = np.zeros_like(bg), np.zeros(bg.shape[:2],np.float32)
    cw,ch = min(nw,bg.shape[1]-x),min(nh,bg.shape[0]-y)
    fc[y:y+ch,x:x+cw] = f[:ch,:cw]; ac[y:y+ch,x:x+cw] = a[:ch,:cw]
    sample["fg_canvas"],sample["alpha_canvas"] = fc,ac

fig, axes = plt.subplots(1,N_PAIRS,figsize=(4*N_PAIRS,4))
for ax,sample in zip(axes,samples):
    a=sample["alpha_canvas"][...,None]
    ax.imshow(a*sample["fg_canvas"]+(1-a)*sample["bg"]); ax.set_title(sample["row"]["name"]); ax.axis("off")
plt.tight_layout(); plt.show()
```

**In [9] — alpha blending dan feathering**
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

**In [10] — harmonisasi Lab untuk kelima pasangan**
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

**In [11] — Poisson MIXED_CLONE dan NORMAL_CLONE untuk lima pasangan**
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
    mixed=cv2.seamlessClone(src,dst,mask,center,cv2.MIXED_CLONE)
    normal=cv2.seamlessClone(src,dst,mask,center,cv2.NORMAL_CLONE)
    sample["composite_mixed"]=cv2.cvtColor(mixed,cv2.COLOR_BGR2RGB).astype(np.float32)/255
    sample["composite_normal"]=cv2.cvtColor(normal,cv2.COLOR_BGR2RGB).astype(np.float32)/255
fig, axes=plt.subplots(3,N_PAIRS,figsize=(4*N_PAIRS,11))
for i,sample in enumerate(samples):
    for j,key in enumerate(["composite_harmonized","composite_mixed","composite_normal"]):
        axes[j,i].imshow(sample[key]); axes[j,i].set_title(f"{sample['row']['name']} — {key}"); axes[j,i].axis("off")
plt.tight_layout(); plt.show()
```

**In [12] — banding seam sederhana dan tampilkan keluaran tiap metode**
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

**In [13] — hitung metrik untuk pasangan yang memiliki reference**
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

## 7. Hipotesis dan progres

Isi sebelum eksperimen final dan perbarui berdasarkan hasil yang benar-benar diamati.

```text
Hipotesis awal:
Tanggal/versi notebook:
Lima pasangan yang diuji:
Hasil aktual:
Kasus gagal yang diamati:
Perubahan parameter dan alasannya:
```

## 8. Checklist

- [ ] Jalankan sel berurutan; tiap tahap memproses lima pasangan dan menampilkan hasil untuk lima pasangan.
- [ ] Periksa mask, trimap, alpha, foreground, dan keluaran tiap metode.
- [ ] Validasi GT alpha/reference jika tersedia; jangan klaim metrik tanpa ground truth.
- [ ] Catat minimal tiga kegagalan yang benar-benar diamati beserta perubahan yang dicoba.
- [ ] Isi hipotesis, progres, serta deklarasi penggunaan AI sesuai instruksi tugas.

