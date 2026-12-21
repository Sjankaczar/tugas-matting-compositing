"""Pembuatan dan validasi trimap.

Trimap memakai konvensi pymatting: array float dengan nilai 0 (background
pasti), 1 (foreground pasti), dan nilai di antaranya (unknown) - di repo ini
unknown selalu 0.5.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import cv2
import numpy as np

BG, UNKNOWN, FG = 0.0, 0.5, 1.0


def _ellipse(radius: int) -> np.ndarray:
    r = max(1, int(radius))
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))


def trimap_from_mask(mask: np.ndarray, band: int = 7) -> np.ndarray:
    """Bangun trimap dari mask biner: erode = FG core, dilate = BG core.

    `band` adalah lebar (piksel) pita unknown di sekitar tepi objek. Semakin
    lebar pita, semakin banyak piksel yang harus ditebak closed-form matting
    (SAD biasanya membaik sampai titik tertentu, lalu waktu proses naik).
    """
    mask_u8 = (np.asarray(mask).astype(bool)).astype(np.uint8)
    if mask_u8.sum() == 0:
        raise ValueError("Mask kosong: tidak ada piksel foreground.")

    k = _ellipse(max(1, int(band)))
    core_fg = cv2.erode(mask_u8, k, iterations=1)
    core_bg = 1 - cv2.dilate(mask_u8, k, iterations=1)

    trimap = np.full(mask_u8.shape, UNKNOWN, dtype=np.float64)
    trimap[core_bg == 1] = BG
    trimap[core_fg == 1] = FG

    # Jaga-jaga: kalau objek lebih tipis dari 2*band, erode bisa menghabiskan
    # seluruh FG core. Dalam kasus itu pakai ambang kecil agar tetap ada core.
    if trimap.max() < 1.0:
        trimap[mask_u8 == 1] = FG
    if (trimap == BG).all():
        trimap[core_bg == 1] = BG
        trimap[mask_u8 == 0] = BG
    return trimap


def normalize_trimap(raw: np.ndarray) -> np.ndarray:
    """Normalisasi trimap dari berbagai format (0/128/255, 0/1, float)."""
    arr = np.asarray(raw, dtype=np.float32)
    if arr.max() > 1.0:
        arr = arr / (255.0 if arr.max() <= 255 else 65535.0)
    values = np.unique(arr)
    if values.size == 2:
        # Trimap "rusak": tidak ada unknown. Tetap dipakai, tapi diberi peringatan
        # oleh pemanggil lewat trimap_stats.
        return np.where(arr > 0.5, FG, BG).astype(np.float64)
    if values.size == 3:
        lo, mid, hi = float(values[0]), float(values[1]), float(values[2])
        out = np.full(arr.shape, UNKNOWN, dtype=np.float64)
        out[np.isclose(arr, lo, atol=1e-3)] = BG
        out[np.isclose(arr, hi, atol=1e-3)] = FG
        return out
    # Umum: snap nilai dekat 0 / 1, sisanya unknown.
    out = np.full(arr.shape, UNKNOWN, dtype=np.float64)
    out[arr <= 0.02] = BG
    out[arr >= 0.98] = FG
    return out


def load_trimap(path: Path) -> np.ndarray:
    from .utils import read_trimap_raw

    return normalize_trimap(read_trimap_raw(path))


def mask_from_trimap(trimap: np.ndarray) -> np.ndarray:
    return np.asarray(trimap) > 0.5


def unknown_region(trimap: np.ndarray) -> np.ndarray:
    tri = np.asarray(trimap)
    return (tri > 0.02) & (tri < 0.98)


def grabcut_mask(image_rgb: np.ndarray, iters: int = 5, margin: float = 0.04) -> np.ndarray:
    """Mask kasar otomatis via GrabCut (untuk demo unseen input tanpa mask).

    Ini hanya jaring pengaman: hasil GrabCut dipakai untuk membuat trimap,
    lalu closed-form matting tetap yang menghaluskan tepinya.
    """
    h, w = image_rgb.shape[:2]
    bgr = cv2.cvtColor((np.clip(image_rgb, 0, 1) * 255).astype(np.uint8), cv2.COLOR_RGB2BGR)
    mx, my = int(w * margin), int(h * margin)
    rect = (mx, my, max(1, w - 2 * mx), max(1, h - 2 * my))
    mask = np.zeros((h, w), np.uint8)
    bgd, fgd = np.zeros((1, 65), np.float64), np.zeros((1, 65), np.float64)
    cv2.grabCut(bgr, mask, rect, bgd, fgd, iters, cv2.GC_INIT_WITH_RECT)
    fg = np.isin(mask, [cv2.GC_FGD, cv2.GC_PR_FGD])
    if fg.sum() < 0.01 * h * w:  # GrabCut gagal -> pakai seluruh rect
        fg = np.zeros((h, w), bool)
        fg[my : h - my, mx : w - mx] = True
    return fg


def trimap_stats(trimap: np.ndarray) -> dict:
    tri = np.asarray(trimap)
    total = tri.size
    n_bg = int((tri <= 0.02).sum())
    n_unk = int(((tri > 0.02) & (tri < 0.98)).sum())
    n_fg = int((tri >= 0.98).sum())
    return {
        "pixels": total,
        "fg_frac": n_fg / total,
        "bg_frac": n_bg / total,
        "unknown_frac": n_unk / total,
        "unknown_px": n_unk,
        "has_unknown": n_unk > 0,
    }
