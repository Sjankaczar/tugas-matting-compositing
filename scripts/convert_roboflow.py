"""Konversi ekspor COCO Segmentation Roboflow ke anotasi pipeline.

Sumber: data/roboflow_export/train/_annotations.coco.json (anotasi manual user).
Aturan per objek:
  - Foreground = 255 pada GT alpha
  - grey       = 128 pada GT alpha, hanya di luar Foreground dan Background
  - Background = lubang di dalam objek (#5); dikurangkan dari Foreground.
                 Grey boleh berada di lubang (di sekitar keliling lubang),
                 tetapi tidak boleh menimpa Foreground yang sudah bolong.
Kelas `Minggu17` (nama project) diabaikan.

Hasil:
  data/masks/<nama>.png             mask biner 1200x900 (FG core + tepi grey)
  data/gt_alpha/<nama>_full.png     alpha manual penuh 1200x900 (0/128/255)
  data/gt_alpha/<nama>_crop.png     file GT untuk manifest: hanya kotak
                                    200x200 berisi alpha, sisanya 0

Catatan: crop 200x200 hanya dipilih dari area bertepi halus yang sudah
dianotasi manual; pemilihan kotak memakai skor piksel grey di region unknown.
"""

from __future__ import annotations

from pathlib import Path
import argparse
import json
import sys

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

DEFAULT_EXPORT = Path("data/roboflow_export/train")
DEFAULT_MAX_SIDE = 1200
DEFAULT_BAND = 15

# nama file asli (tanpa hash Roboflow) -> nama pasangan di manifest
IMAGE_TO_PAIR = {
    "IMG_20261221_113539_106.jpg": "case_meja",       # #3
    "IMG_20261221_191610_481.jpg": "anggrek_bata",    # #5
    "IMG_20261221_192453_615.jpg": "kemoceng_tembok", # #6
    "IMG_20261221_195950_458.jpg": "kotak_kayu",      # #7
    "IMG_20261221_200310_211.jpg": "kotak_besi",      # #10
}

# kotak crop GT alpha 200x200 dalam koordinat 1200x900
CROP_BOXES = {
    "anggrek_bata": (850, 300, 1050, 500),
    "kemoceng_tembok": (700, 340, 900, 540),
}

# kelas Roboflow -> nama internal (lowercase)
CLASS_ALIASES = {
    "foreground": "foreground",
    "background": "background",
    "grey": "grey",
    "gray": "grey",
}
IGNORED_CLASSES = {"minggu17"}


def _decode_segmentation(seg, h: int, w: int) -> np.ndarray:
    """Rasterkan polygon COCO atau compressed RLE menjadi mask bool."""
    if isinstance(seg, dict):
        from pycocotools import mask as mask_utils

        return mask_utils.decode(seg).astype(bool)
    mask = np.zeros((h, w), np.uint8)
    if seg and isinstance(seg[0], list) and seg[0] and isinstance(seg[0][0], list):
        polys = seg  # list of polygons
    else:
        polys = [seg]  # satu polygon: flat [x1, y1, x2, y2, ...]
    for poly in polys:
        pts = np.asarray(poly, dtype=np.float64).reshape(-1, 2)
        cv2.fillPoly(mask, [np.rint(pts).astype(np.int32)], 1)
    return mask.astype(bool)


def _resize_mask(mask: np.ndarray, max_side: int) -> np.ndarray:
    """Samakan dengan utils.resize_max_side + read_mask (INTER_AREA, >127)."""
    h, w = mask.shape[:2]
    scale = max_side / float(max(h, w))
    if scale >= 1.0:
        return mask
    size = (max(1, int(round(w * scale))), max(1, int(round(h * scale))))
    resized = cv2.resize(mask.astype(np.uint8) * 255, size, interpolation=cv2.INTER_AREA)
    return resized > 127


def _select_crop(alpha: np.ndarray, unknown: np.ndarray, size: int = 200) -> tuple[int, int, int, int]:
    """Pilih 200x200 dengan piksel grey-ununknown terbanyak (deterministik)."""
    h, w = alpha.shape
    grey = alpha == 128
    fg = alpha == 255
    bg = alpha == 0

    def integral(x: np.ndarray) -> np.ndarray:
        return np.pad(x.astype(np.int32).cumsum(0).cumsum(1), ((1, 0), (1, 0)))

    def window_sum(ii: np.ndarray, y: int, x: int) -> int:
        return int(ii[y + size, x + size] - ii[y, x + size] - ii[y + size, x] + ii[y, x])

    ii = {
        "unk_grey": integral(grey & unknown),
        "unk_fg": integral(fg & unknown),
        "unk_bg": integral(bg & unknown),
    }
    best: tuple[float, tuple[int, int, int, int]] | None = None
    for y in range(0, h - size + 1, 10):
        for x in range(0, w - size + 1, 10):
            ug = window_sum(ii["unk_grey"], y, x)
            uf = window_sum(ii["unk_fg"], y, x)
            ub = window_sum(ii["unk_bg"], y, x)
            if ug < 500 or uf < 300 or ub < 300:
                continue
            score = ug + 0.15 * min(uf, ub)
            if best is None or score > best[0]:
                best = (score, (x, y, x + size, y + size))
    if best is None:
        raise ValueError("Tidak ada crop 200x200 yang memenuhi syarat unknown/grey/fg/bg.")
    return best[1]


def main(argv: list[str] | None = None) -> int:
    from src import trimap as trimap_mod

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--export", type=Path, default=DEFAULT_EXPORT)
    ap.add_argument("--max-side", type=int, default=DEFAULT_MAX_SIDE)
    ap.add_argument("--band", type=int, default=DEFAULT_BAND)
    ap.add_argument("--no-crop", action="store_true", help="jangan tulis file GT crop")
    args = ap.parse_args(argv)

    coco_path = args.export / "_annotations.coco.json"
    coco = json.loads(coco_path.read_text())
    categories = {c["id"]: c["name"] for c in coco["categories"]}
    images = {im["id"]: im for im in coco["images"]}

    masks_dir = Path("data/masks")
    alpha_dir = Path("data/gt_alpha")
    masks_dir.mkdir(parents=True, exist_ok=True)
    alpha_dir.mkdir(parents=True, exist_ok=True)

    for iid, im in sorted(images.items()):
        src_name = im.get("extra", {}).get("name", im["file_name"])
        pair_name = IMAGE_TO_PAIR.get(src_name)
        if pair_name is None:
            print(f"[skip] {src_name}: tidak ada di mapping")
            continue
        h, w = int(im["height"]), int(im["width"])

        class_masks: dict[str, np.ndarray] = {}
        for cid, cname in categories.items():
            norm = cname.strip().lower()
            if norm in IGNORED_CLASSES:
                continue
            key = CLASS_ALIASES.get(norm)
            if key is None:
                print(f"[skip class] {cname}")
                continue
            anns = [
                a for a in coco["annotations"]
                if a["image_id"] == iid and a["category_id"] == cid
            ]
            if not anns:
                continue
            m = np.zeros((h, w), bool)
            for a in anns:
                m |= _decode_segmentation(a["segmentation"], h, w)
            class_masks[key] = m

        fg_raw = class_masks.get("foreground", np.zeros((h, w), bool))
        bg = class_masks.get("background", np.zeros((h, w), bool))
        grey_raw = class_masks.get("grey", np.zeros((h, w), bool))

        fg_clean = fg_raw & ~bg
        # grey hanya tidak boleh menimpa foreground yang sudah bolong;
        # grey di dalam lubang background tetap dipertahankan (tepi halus lubang)
        grey_clean = grey_raw & ~fg_clean

        fg_p = _resize_mask(fg_clean, args.max_side)
        grey_p = _resize_mask(grey_clean, args.max_side)
        bg_p = _resize_mask(bg, args.max_side)

        # mask biner objek: inti foreground + tepi grey (termasuk grey di lubang)
        object_mask = fg_p | grey_p
        mask_path = masks_dir / f"{pair_name}.png"
        cv2.imwrite(str(mask_path), object_mask.astype(np.uint8) * 255)

        has_grey = bool(grey_clean.any())
        print(
            f"{pair_name}: {src_name} -> mask {mask_path} "
            f"(fg {int(fg_p.sum())}, grey {int(grey_p.sum())}, hole {int(bg_p.sum())})"
        )

        if has_grey:
            alpha = np.zeros_like(fg_p, dtype=np.uint8)
            alpha[grey_p] = 128
            alpha[fg_p] = 255  # prioritas foreground
            full_path = alpha_dir / f"{pair_name}_full.png"
            cv2.imwrite(str(full_path), alpha)
            print(f"  alpha penuh -> {full_path} "
                  f"(0:{int((alpha == 0).sum())}, 128:{int((alpha == 128).sum())}, "
                  f"255:{int((alpha == 255).sum())})")

            if not args.no_crop:
                tri = trimap_mod.trimap_from_mask(object_mask, band=args.band)
                unknown = trimap_mod.unknown_region(tri)
                box = CROP_BOXES.get(pair_name) or _select_crop(alpha, unknown)
                x0, y0, x1, y1 = box
                if x1 - x0 != 200 or y1 - y0 != 200:
                    raise ValueError(f"crop {pair_name} harus 200x200: {box}")
                crop_gt = np.zeros_like(alpha)
                crop_gt[y0:y1, x0:x1] = alpha[y0:y1, x0:x1]
                crop_path = alpha_dir / f"{pair_name}_crop.png"
                cv2.imwrite(str(crop_path), crop_gt)
                region = unknown.copy()
                region[:y0, :] = False
                region[y1:, :] = False
                region[:, :x0] = False
                region[:, x1:] = False
                vals = crop_gt[region]
                print(
                    f"  crop 200x200 {box} -> {crop_path}; "
                    f"region unknown={int(region.sum())} px; "
                    f"GT di region 0/128/255 = "
                    f"{int((vals == 0).sum())}/{int((vals == 128).sum())}/{int((vals == 255).sum())}"
                )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
