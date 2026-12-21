"""Penempatan foreground, alpha blending (feathering), dan Poisson blending.

Persamaan compositing yang dipakai di mana pun:
    I = alpha * F + (1 - alpha) * B

Baseline tugas: alpha dihaluskan (feathering) sebelum dipakai.
Metode wajib D2=2: cv2.seamlessClone dengan cv2.MIXED_CLONE.
"""

from __future__ import annotations

from typing import Optional

import cv2
import numpy as np


# ------------------------------------------------------------------ utilitas
def bbox_of_mask(mask: np.ndarray, pad: int = 0, shape: Optional[tuple[int, int]] = None) -> tuple[int, int, int, int]:
    """Bounding box (x0, y0, x1, y1) dari piksel True, opsional diperluas."""
    ys, xs = np.nonzero(np.asarray(mask, dtype=bool))
    if xs.size == 0:
        raise ValueError("Mask kosong.")
    h, w = shape if shape is not None else mask.shape[:2]
    x0 = max(0, int(xs.min()) - pad)
    y0 = max(0, int(ys.min()) - pad)
    x1 = min(w, int(xs.max()) + 1 + pad)
    y1 = min(h, int(ys.max()) + 1 + pad)
    return x0, y0, x1, y1


def feather_alpha(alpha: np.ndarray, sigma: float) -> np.ndarray:
    """Haluskan alpha (feathering). sigma <= 0 -> alpha tidak diubah."""
    a = np.asarray(alpha, dtype=np.float32)
    if sigma is None or sigma <= 0:
        return a
    return np.clip(cv2.GaussianBlur(a, (0, 0), float(sigma)), 0.0, 1.0)


def alpha_composite(fg_rgb: np.ndarray, alpha: np.ndarray, bg_rgb: np.ndarray) -> np.ndarray:
    """I = a*F + (1-a)*B. Ukuran fg/bg/alpha harus sama."""
    fg = np.asarray(fg_rgb, dtype=np.float32)
    bg = np.asarray(bg_rgb, dtype=np.float32)
    a = np.asarray(alpha, dtype=np.float32)[..., None]
    if fg.shape != bg.shape:
        raise ValueError(f"Ukuran FG {fg.shape} != BG {bg.shape}")
    return np.clip(a * fg + (1.0 - a) * bg, 0.0, 1.0)


def auto_scale(fg_shape: tuple[int, int], canvas_shape: tuple[int, int], frac: float = 0.55) -> float:
    """Skala agar foreground menempati sekitar `frac` tinggi/lebar kanvas."""
    fh, fw = fg_shape[:2]
    ch, cw = canvas_shape[:2]
    if fh == 0 or fw == 0:
        return 1.0
    return float(min(frac * ch / fh, frac * cw / fw))


def place_on_canvas(
    fg_rgb: np.ndarray,
    alpha: np.ndarray,
    canvas_shape: tuple[int, int],
    scale: float = 1.0,
    offset: Optional[tuple[int, int]] = None,
    margin: int = 3,
) -> tuple[np.ndarray, np.ndarray, dict]:
    """Tempel foreground ke kanvas background (object placement sederhana).

    offset = (x, y) pojok kiri-atas; None -> tengah. Jika foreground lebih
    besar dari kanvas (dikurangi margin), skala diturunkan otomatis agar
    cv2.seamlessClone tidak error karena mask menyentuh tepi citra.
    """
    ch, cw = int(canvas_shape[0]), int(canvas_shape[1])
    fg = np.asarray(fg_rgb, dtype=np.float32)
    a = np.asarray(alpha, dtype=np.float32)
    if a.ndim == 2 and fg.shape[:2] != a.shape:
        fg = cv2.resize(fg, (a.shape[1], a.shape[0]), interpolation=cv2.INTER_AREA)

    if scale and abs(scale - 1.0) > 1e-6:
        nh = max(1, int(round(fg.shape[0] * scale)))
        nw = max(1, int(round(fg.shape[1] * scale)))
        fg = cv2.resize(fg, (nw, nh), interpolation=cv2.INTER_AREA)
        a = cv2.resize(a, (nw, nh), interpolation=cv2.INTER_AREA)

    # Pastikan muat dengan margin supaya seamlessClone aman.
    max_h, max_w = ch - 2 * margin, cw - 2 * margin
    if fg.shape[0] > max_h or fg.shape[1] > max_w:
        s = min(max_h / fg.shape[0], max_w / fg.shape[1])
        nh = max(1, int(round(fg.shape[0] * s)))
        nw = max(1, int(round(fg.shape[1] * s)))
        fg = cv2.resize(fg, (nw, nh), interpolation=cv2.INTER_AREA)
        a = cv2.resize(a, (nw, nh), interpolation=cv2.INTER_AREA)

    fh, fw = a.shape[:2]
    if offset is None:
        x, y = (cw - fw) // 2, (ch - fh) // 2
    else:
        x, y = int(offset[0]), int(offset[1])
    x = int(np.clip(x, margin, max(margin, cw - fw - margin)))
    y = int(np.clip(y, margin, max(margin, ch - fh - margin)))

    fg_canvas = np.zeros((ch, cw, 3), dtype=np.float32)
    a_canvas = np.zeros((ch, cw), dtype=np.float32)
    fg_canvas[y : y + fh, x : x + fw] = fg
    a_canvas[y : y + fh, x : x + fw] = a

    info = {
        "scale_requested": float(scale),
        "scale_used": float(fw / max(1, fg.shape[1])) if fg.shape[1] else 1.0,
        "offset_xy": (x, y),
        "fg_size": (fw, fh),
        "canvas_size": (cw, ch),
        "bbox": (x, y, x + fw, y + fh),
        "area_frac": float((fw * fh) / (cw * ch)),
    }
    return fg_canvas, a_canvas, info


def poisson_blend(
    fg_canvas: np.ndarray,
    alpha_canvas: np.ndarray,
    bg_canvas: np.ndarray,
    mode: str = "mixed",
    erode_px: int = 2,
    thresh: float = 0.5,
    dc_fix: bool = False,
    dc_band: float = 15.0,
) -> np.ndarray:
    """Poisson blending via cv2.seamlessClone.

    mode: "mixed"  -> cv2.MIXED_CLONE  (wajib untuk NRP ...025)
          "normal" -> cv2.NORMAL_CLONE (pembanding: gradien sumber selalu dipakai)

    Mask biner di-erode dulu: tanpa erosi, gradien background di tepi ikut
    tertarik ke dalam objek dan muncul color bleeding (kasus gagal klasik).

    dc_fix: koreksi komponen DC (rata-rata warna) secara bertahap. Solver
    Poisson hanya menetapkan gradien, sedangkan nilai absolut diambil dari
    batas mask (= warna background). Akibatnya objek yang permukaannya hampir
    seragam berubah warna menjadi warna background ("melebur"). Koreksi ini
    menambahkan offset per kanal yang bernilai 0 tepat di batas mask (supaya
    sambungan tetap mulus) dan penuh di interior (supaya warna objek pulih).
    Ini usulan perbaikan, bukan bagian dari metode wajib.
    """
    fg = np.clip(np.asarray(fg_canvas, dtype=np.float32), 0, 1)
    bg = np.clip(np.asarray(bg_canvas, dtype=np.float32), 0, 1)
    a = np.asarray(alpha_canvas, dtype=np.float32)
    if fg.shape != bg.shape:
        raise ValueError(f"FG {fg.shape} dan BG {bg.shape} harus sama ukuran.")

    mask = (a > float(thresh)).astype(np.uint8) * 255
    if erode_px > 0:
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * int(erode_px) + 1,) * 2)
        mask = cv2.erode(mask, k, iterations=1)
    if mask.max() == 0:
        return bg.copy()

    ys, xs = np.nonzero(mask)
    # OpenCV butuh ROI di dalam citra; mask sudah dijaga margin saat placement.
    if xs.min() == 0 or ys.min() == 0 or xs.max() == bg.shape[1] - 1 or ys.max() == bg.shape[0] - 1:
        mask[:2, :] = 0
        mask[-2:, :] = 0
        mask[:, :2] = 0
        mask[:, -2:] = 0
        ys, xs = np.nonzero(mask)

    center = (int(round(xs.mean())), int(round(ys.mean())))
    flag = cv2.MIXED_CLONE if mode == "mixed" else cv2.NORMAL_CLONE

    src_u8 = cv2.cvtColor((fg * 255).astype(np.uint8), cv2.COLOR_RGB2BGR)
    dst_u8 = cv2.cvtColor((bg * 255).astype(np.uint8), cv2.COLOR_RGB2BGR)
    try:
        out = cv2.seamlessClone(src_u8, dst_u8, mask, center, flag)
    except cv2.error as exc:  # pragma: no cover - jaring pengaman
        raise RuntimeError(
            "cv2.seamlessClone gagal (mask menyentuh tepi?). "
            "Perbesar margin placement atau turunkan --scale."
        ) from exc
    out_rgb = cv2.cvtColor(out, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0

    if dc_fix:
        m2 = (a > float(thresh)).astype(np.uint8)
        if m2.sum() > 0:
            dist = cv2.distanceTransform(m2, cv2.DIST_L2, 5)
            inner = dist > float(dc_band)
            if inner.sum() < 20:  # objek kecil: ambil seluruh area yang tersisa
                inner = dist > max(2.0, float(dc_band) / 3.0)
            base = alpha_composite(fg, feather_alpha(a, 2.0), bg)
            band = max(4.0, float(dc_band))
            w = np.clip((dist - 3.0) / band, 0.0, 1.0) * m2
            for c in range(3):
                offset = float(base[..., c][inner].mean() - out_rgb[..., c][inner].mean())
                out_rgb[..., c] = out_rgb[..., c] + offset * w
    return np.clip(out_rgb, 0.0, 1.0)
