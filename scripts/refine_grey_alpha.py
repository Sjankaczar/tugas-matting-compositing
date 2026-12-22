"""Refine alpha di area `grey` hasil anotasi manual Roboflow.

Anotasi manual dua kelas (Foreground polygon + grey brush) hanya memberi tiga
level alpha: 0 / 128 / 255. Skrip ini mempertahankan wilayah `grey` manual
sebagai area yang boleh dihaluskan, lalu menghitung alpha per piksel dari
kemiripan warna piksel dengan foreground pasti dan background pasti:

    alpha(p) = d(p, BG) / (d(p, FG) + d(p, BG))

dengan d = jarak warna di ruang Lab (default) atau RGB. Sifatnya:
  - piksel grey yang mirip background  -> alpha mendekati 0 (0/255)
  - piksel grey yang mirip foreground  -> alpha mendekati 1 (255/255)
  - piksel campuran / buram            -> alpha di antaranya, makin pudar
                                          makin rendah

Acuan warna FG/BG untuk tiap piksel grey diambil dari piksel foreground pasti
(alpha manual 255) dan background pasti (alpha manual 0) terdekat secara
spasial (distance transform). Lubang background di dalam objek ikut menjadi
acuan background.

Skrip ini TIDAK menimpa GT manual secara default. Hasil kandidat ditulis ke
`outputs/grey_alpha/` beserta preview; pakai `--apply` hanya setelah kandidat
diperiksa dan disetujui.
"""

from __future__ import annotations

from pathlib import Path
import argparse
import sys

import cv2
import numpy as np
from scipy.ndimage import distance_transform_edt

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

DEFAULT_MAX_SIDE = 1200

# pasangan -> foto sumber asli (tanpa hash Roboflow)
PAIR_TO_SOURCE = {
    "anggrek_bata": "IMG_20261221_191610_481.jpg",     # #5
    "kemoceng_tembok": "IMG_20261221_192453_615.jpg",  # #6
}

# kotak crop 200x200 dalam koordinat 1200x900 (sama dengan convert_roboflow.py)
CROP_BOXES = {
    "anggrek_bata": (850, 300, 1050, 500),
    "kemoceng_tembok": (700, 340, 900, 540),
}


def _resize_max_side(img: np.ndarray, max_side: int = DEFAULT_MAX_SIDE) -> np.ndarray:
    h, w = img.shape[:2]
    scale = max_side / float(max(h, w))
    if scale >= 1.0:
        return img
    size = (max(1, int(round(w * scale))), max(1, int(round(h * scale))))
    return cv2.resize(img, size, interpolation=cv2.INTER_AREA)


def _color_distances(
    rgb_u8: np.ndarray,
    fg: np.ndarray,
    bg: np.ndarray,
    space: str,
) -> tuple[np.ndarray, np.ndarray]:
    """Jarak tiap piksel ke warna FG pasti dan BG pasti terdekat (spasial)."""
    _, idx_fg = distance_transform_edt(~fg, return_indices=True)
    _, idx_bg = distance_transform_edt(~bg, return_indices=True)

    if space == "lab":
        img = cv2.cvtColor(rgb_u8, cv2.COLOR_RGB2LAB).astype(np.float32)
    elif space == "rgb":
        img = rgb_u8.astype(np.float32)
    else:
        raise ValueError(f"space tidak dikenal: {space}")

    fg_color = img[idx_fg[0], idx_fg[1]]
    bg_color = img[idx_bg[0], idx_bg[1]]
    d_fg = np.sqrt(((img - fg_color) ** 2).sum(axis=-1))
    d_bg = np.sqrt(((img - bg_color) ** 2).sum(axis=-1))
    return d_fg, d_bg


def refine_alpha(
    rgb_u8: np.ndarray,
    manual_alpha: np.ndarray,
    space: str = "lab",
    method: str = "similarity",
) -> tuple[np.ndarray, np.ndarray]:
    """Kembalikan (alpha_refined uint8, alpha_grey float 0..1).

    Nilai foreground pasti (255) dan background pasti (0) tidak diubah;
    hanya piksel grey manual (128) yang dihitung ulang.
    """
    fg = manual_alpha == 255
    bg = manual_alpha == 0
    grey = manual_alpha == 128
    if not grey.any():
        raise ValueError("Tidak ada piksel grey (alpha 128) pada anotasi manual.")
    if not fg.any() or not bg.any():
        raise ValueError("Butuh minimal satu piksel foreground pasti dan background pasti.")

    d_fg, d_bg = _color_distances(rgb_u8, fg, bg, space)

    if method == "similarity":
        alpha_grey = d_bg / np.maximum(d_fg + d_bg, 1e-6)
    elif method == "projection":
        # Model campuran linear I = a*F + (1-a)*B pada ruang warna terpilih.
        img = cv2.cvtColor(rgb_u8, cv2.COLOR_RGB2LAB).astype(np.float32) if space == "lab" else rgb_u8.astype(np.float32)
        _, idx_fg = distance_transform_edt(~fg, return_indices=True)
        _, idx_bg = distance_transform_edt(~bg, return_indices=True)
        f_col = img[idx_fg[0], idx_fg[1]]
        b_col = img[idx_bg[0], idx_bg[1]]
        diff = f_col - b_col
        denom = (diff * diff).sum(axis=-1)
        alpha_grey = ((img - b_col) * diff).sum(axis=-1) / np.maximum(denom, 1e-6)
    else:
        raise ValueError(f"method tidak dikenal: {method}")

    alpha_grey = np.clip(alpha_grey, 0.0, 1.0)

    refined = np.zeros_like(manual_alpha, dtype=np.uint8)
    refined[fg] = 255
    refined[bg] = 0
    refined[grey] = np.clip(np.rint(alpha_grey[grey] * 255.0), 0, 255).astype(np.uint8)
    return refined, alpha_grey


def _alpha_stats(name: str, values: np.ndarray) -> None:
    print(
        f"  {name:10s}: n={values.size} mean={values.mean():.1f} "
        f"min={values.min()} max={values.max()} "
        f"p10={np.percentile(values, 10):.0f} p50={np.percentile(values, 50):.0f} "
        f"p90={np.percentile(values, 90):.0f}"
    )
    bins = [0, 0, 0, 0, 0, 0]
    bins[0] = int((values == 0).sum())
    bins[1] = int(((values > 0) & (values < 64)).sum())
    bins[2] = int(((values >= 64) & (values < 128)).sum())
    bins[3] = int(((values >= 128) & (values < 192)).sum())
    bins[4] = int(((values >= 192) & (values < 255)).sum())
    bins[5] = int((values == 255).sum())
    print(
        "    histogram  : 0={} 1-63={} 64-127={} 128-191={} 192-254={} 255={}".format(*bins)
    )


def _make_preview(
    rgb_crop: np.ndarray,
    manual_crop: np.ndarray,
    refined_crop: np.ndarray,
    box: tuple[int, int, int, int],
    scale: int = 3,
) -> np.ndarray:
    x0, y0, x1, y1 = box

    def to_bgr(img: np.ndarray) -> np.ndarray:
        if img.ndim == 2:
            img = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
        return cv2.cvtColor(img, cv2.COLOR_RGB2BGR)

    panels = [
        ("1. Foto asli", to_bgr(rgb_crop)),
        ("2. Manual 0/128/255", to_bgr(manual_crop)),
        ("3. Grey di-refine", to_bgr(refined_crop)),
    ]
    # Overlay: foto asli + alpha refined sebagai merah transparan
    overlay = rgb_crop.astype(np.float32).copy()
    a = (refined_crop.astype(np.float32) / 255.0)[..., None]
    red = np.array([255.0, 40.0, 40.0], dtype=np.float32)
    overlay = overlay * (1.0 - 0.45 * a) + red * (0.45 * a)
    panels.append(("4. Overlay refined", to_bgr(np.clip(overlay, 0, 255).astype(np.uint8))))

    rendered = []
    for label, panel in panels:
        panel = cv2.resize(panel, (panel.shape[1] * scale, panel.shape[0] * scale), interpolation=cv2.INTER_NEAREST)
        bar = np.full((30, panel.shape[1], 3), 30, np.uint8)
        cv2.putText(bar, label, (8, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (240, 240, 240), 1, cv2.LINE_AA)
        rendered.append(np.vstack([bar, panel]))
    return np.hstack(rendered)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pairs", nargs="*", default=sorted(PAIR_TO_SOURCE), help="nama pasangan")
    ap.add_argument("--raw-dir", type=Path, default=Path("data/raw"))
    ap.add_argument("--alpha-dir", type=Path, default=Path("data/gt_alpha"))
    ap.add_argument("--out-dir", type=Path, default=Path("outputs/grey_alpha"))
    ap.add_argument("--space", choices=["lab", "rgb"], default="lab")
    ap.add_argument("--method", choices=["similarity", "projection"], default="similarity")
    ap.add_argument("--apply", action="store_true", help="timpa data/gt_alpha/<pair>_full.png dan _crop.png")
    args = ap.parse_args(argv)

    from src import trimap as trimap_mod
    from src.utils import read_mask

    args.out_dir.mkdir(parents=True, exist_ok=True)
    applied = 0
    for pair in args.pairs:
        if pair not in PAIR_TO_SOURCE:
            raise SystemExit(f"pasangan tidak dikenal: {pair}")
        src = args.raw_dir / PAIR_TO_SOURCE[pair]
        full_path = args.alpha_dir / f"{pair}_full.png"
        if not src.exists() or not full_path.exists():
            raise SystemExit(f"file tidak ditemukan: {src} atau {full_path}")

        bgr = cv2.imread(str(src))
        rgb = _resize_max_side(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
        manual = cv2.imread(str(full_path), cv2.IMREAD_GRAYSCALE)
        if manual.shape[:2] != rgb.shape[:2]:
            raise SystemExit(f"ukuran tidak sama: {manual.shape} vs {rgb.shape[:2]}")

        refined, alpha_grey = refine_alpha(rgb, manual, space=args.space, method=args.method)
        grey = manual == 128
        box = CROP_BOXES[pair]
        x0, y0, x1, y1 = box
        box_mask = np.zeros_like(grey)
        box_mask[y0:y1, x0:x1] = True

        print(f"\n[{pair}] sumber={src.name} space={args.space} method={args.method}")
        _alpha_stats("manual", manual[grey])
        _alpha_stats("refined", refined[grey])
        _alpha_stats("crop grey", refined[grey & box_mask])

        # cek irisan dengan unknown trimap seperti di pipeline
        mask = read_mask(Path("data/masks") / f"{pair}.png", max_side=DEFAULT_MAX_SIDE)
        tri = trimap_mod.trimap_from_mask(mask, band=15)
        unknown = trimap_mod.unknown_region(tri) & box_mask
        vals = refined[unknown]
        print(
            f"  crop {box} | unknown={int(unknown.sum())} px | "
            f"GT refined di unknown: 0={int((vals == 0).sum())} "
            f"mid={int(((vals > 0) & (vals < 255)).sum())} "
            f"255={int((vals == 255).sum())}"
        )

        # file kandidat: full 1200x900 dan crop 200x200 di kanvas penuh
        out_full = args.out_dir / f"{pair}_full_refined.png"
        out_crop = args.out_dir / f"{pair}_crop_refined.png"
        cv2.imwrite(str(out_full), refined)
        crop_canvas = np.zeros_like(refined)
        crop_canvas[y0:y1, x0:x1] = refined[y0:y1, x0:x1]
        cv2.imwrite(str(out_crop), crop_canvas)

        preview = _make_preview(
            rgb[y0:y1, x0:x1],
            manual[y0:y1, x0:x1],
            refined[y0:y1, x0:x1],
            box,
        )
        out_preview = args.out_dir / f"{pair}_preview.png"
        cv2.imwrite(str(out_preview), preview)
        print(f"  kandidat -> {out_full}, {out_crop}, preview -> {out_preview}")

        if args.apply:
            cv2.imwrite(str(full_path), refined)
            cv2.imwrite(str(args.alpha_dir / f"{pair}_crop.png"), crop_canvas)
            applied += 1
            print(f"  [apply] GT lama ditimpa: {full_path}, {args.alpha_dir / f'{pair}_crop.png'}")

    if args.apply:
        print(f"\n{applied} pasangan diterapkan. Jalankan ulang run_all.py agar metrik memakai GT baru.")
    else:
        print("\nMode preview: GT manual belum diubah. Gunakan --apply setelah kandidat disetujui.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
