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


def _alpha_bbox(a: np.ndarray, thr: float = 0.01) -> tuple[int, int, int, int]:
    ys, xs = np.nonzero(a > thr)
    if xs.size == 0:
        return 0, 0, a.shape[1], a.shape[0]
    return int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1


def _resize_pair(fg: np.ndarray, a: np.ndarray, s: float) -> tuple[np.ndarray, np.ndarray]:
    if abs(s - 1.0) <= 1e-6:
        return fg, a
    nh = max(1, int(round(fg.shape[0] * s)))
    nw = max(1, int(round(fg.shape[1] * s)))
    interp = cv2.INTER_AREA if s < 1.0 else cv2.INTER_LINEAR
    return cv2.resize(fg, (nw, nh), interpolation=interp), cv2.resize(a, (nw, nh), interpolation=interp)


def place_on_canvas(
    fg_rgb: np.ndarray,
    alpha: np.ndarray,
    canvas_shape: tuple[int, int],
    scale: Optional[float] = None,
    offset: Optional[tuple[int, int]] = None,
    margin: int = 3,
    fill_frac: float = 0.55,
) -> tuple[np.ndarray, np.ndarray, dict]:
    """Tempel foreground ke kanvas background (object placement sederhana).

    scale = None -> dihitung otomatis dari bounding box objek (alpha) supaya
            sisi terpanjang objek menempati `fill_frac` kanvas.
    offset = (x, y) pojok kiri-atas frame FG; None -> tengah. Posisi digeser
            seperlunya agar bounding box objek tetap berjarak `margin` dari
            tepi kanvas (aman untuk cv2.seamlessClone).
    """
    ch, cw = int(canvas_shape[0]), int(canvas_shape[1])
    fg = np.asarray(fg_rgb, dtype=np.float32)
    a = np.asarray(alpha, dtype=np.float32)
    if a.ndim == 2 and fg.shape[:2] != a.shape:
        fg = cv2.resize(fg, (a.shape[1], a.shape[0]), interpolation=cv2.INTER_AREA)

    ax0, ay0, ax1, ay1 = _alpha_bbox(a)
    bw, bh = ax1 - ax0, ay1 - ay0

    if scale is None or float(scale) <= 0:
        # Skala otomatis dari ukuran objek (bukan ukuran frame foto).
        auto = fill_frac / max(bw / cw, bh / ch, 1e-9)
        scale_req = float(auto)
    else:
        scale_req = float(scale)

    s = scale_req
    fg, a = _resize_pair(fg, a, s)
    ax0, ay0, ax1, ay1 = _alpha_bbox(a)
    bw, bh = ax1 - ax0, ay1 - ay0

    # Kalau objek tetap tidak muat (dengan margin), kecilkan seperlunya.
    avail_w, avail_h = max(1, cw - 2 * margin), max(1, ch - 2 * margin)
    fit = min(1.0, avail_w / max(1, bw), avail_h / max(1, bh))
    if fit < 1.0:
        s *= fit
        fg, a = _resize_pair(fg, a, fit)
        ax0, ay0, ax1, ay1 = _alpha_bbox(a)
        bw, bh = ax1 - ax0, ay1 - ay0

    fh, fw = a.shape[:2]
    if offset is None:
        x, y = (cw - fw) // 2, (ch - fh) // 2
    else:
        x, y = int(offset[0]), int(offset[1])

    # Geser minimal supaya bbox objek berada di dalam margin kanvas.
    if x + ax0 < margin:
        x = margin - ax0
    if y + ay0 < margin:
        y = margin - ay0
    if x + ax1 > cw - margin:
        x = cw - margin - ax1
    if y + ay1 > ch - margin:
        y = ch - margin - ay1

    fg_canvas = np.zeros((ch, cw, 3), dtype=np.float32)
    a_canvas = np.zeros((ch, cw), dtype=np.float32)
    sx0, sy0 = max(0, -x), max(0, -y)
    dx0, dy0 = max(0, x), max(0, y)
    w_copy = min(fw - sx0, cw - dx0)
    h_copy = min(fh - sy0, ch - dy0)
    if w_copy > 0 and h_copy > 0:
        fg_canvas[dy0 : dy0 + h_copy, dx0 : dx0 + w_copy] = fg[sy0 : sy0 + h_copy, sx0 : sx0 + w_copy]
        a_canvas[dy0 : dy0 + h_copy, dx0 : dx0 + w_copy] = a[sy0 : sy0 + h_copy, sx0 : sx0 + w_copy]

    info = {
        "scale_requested": float(scale_req),
        "scale_used": float(s),
        "offset_xy": (x, y),
        "fg_size": (fw, fh),
        "canvas_size": (cw, ch),
        # bbox objek (bukan frame) di koordinat kanvas
        "bbox": (x + ax0, y + ay0, x + ax1, y + ay1),
        "area_frac": float(((ax1 - ax0) * (ay1 - ay0)) / (cw * ch)),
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
    dc_band: float = 1.0,
    smooth_sigma: float = 5.0,
    feather_sigma: float = 2.0,
) -> np.ndarray:
    """Poisson blending via cv2.seamlessClone.

    mode: "mixed"  -> cv2.MIXED_CLONE  (wajib untuk NRP ...025)
          "normal" -> cv2.NORMAL_CLONE (pembanding: gradien sumber selalu dipakai)

    Mask biner di-erode dulu: tanpa erosi, gradien background di tepi ikut
    tertarik ke dalam objek dan muncul color bleeding (kasus gagal klasik).

    dc_fix: usulan perbaikan untuk cacat MIXED_CLONE. Ada dua sumber cacat klasik:
      1) MIXED_CLONE memilih gradien background bila gradien itu lebih kuat
         (mis. tekstur meja di bawah kotak), sehingga detail objek hilang.
      2) Solver Poisson mengambil nilai absolut dari batas mask (= warna
         background), sehingga warna objek bergeser ke arah background / DC hilang.
    Perbaikan: (a) background di sekitar objek dihaluskan dulu supaya gradien
    objek menang di MIXED_CLONE; (b) hasil Poisson di-crossfade ke alpha
    composite asli di dekat tepi (lebar `dc_band` px) sehingga bagian dalam
    objek memakai warna/detail aslinya dan bagian luar kembali ke background
    asli. Ini usulan perbaikan, bukan bagian dari metode wajib.
    """
    fg = np.clip(np.asarray(fg_canvas, dtype=np.float32), 0, 1)
    bg = np.clip(np.asarray(bg_canvas, dtype=np.float32), 0, 1)
    a = np.asarray(alpha_canvas, dtype=np.float32)
    if fg.shape != bg.shape:
        raise ValueError(f"FG {fg.shape} dan BG {bg.shape} harus sama ukuran.")

    obj = a > float(thresh)
    if not obj.any():
        return bg.copy()
    # Mode perbaikan tidak perlu erosi: background sudah dihaluskan lebih dulu.
    e = 0 if dc_fix else int(erode_px)
    mask = obj.astype(np.uint8) * 255
    if e > 0:
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * e + 1,) * 2)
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
        if ys.size == 0:
            return bg.copy()

    # Pusat ROI = pusat bounding box mask (bukan centroid; bentuk asimetris
    # seperti kemoceng/anggrek bisa bergeser jauh kalau memakai centroid).
    center = (int((xs.min() + xs.max()) // 2), int((ys.min() + ys.max()) // 2))
    flag = cv2.MIXED_CLONE if mode == "mixed" else cv2.NORMAL_CLONE

    dst = bg
    if dc_fix:
        # Haluskan background di sekitar objek supaya gradien objek menang di
        # MIXED_CLONE, lalu kembalikan background asli di luar objek.
        smooth = cv2.GaussianBlur(bg, (0, 0), float(smooth_sigma))
        md = cv2.dilate(mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))) > 0
        dst = bg.copy()
        dst[md] = smooth[md]

    src_u8 = cv2.cvtColor((fg * 255).astype(np.uint8), cv2.COLOR_RGB2BGR)
    dst_u8 = cv2.cvtColor((dst * 255).astype(np.uint8), cv2.COLOR_RGB2BGR)
    try:
        out = cv2.seamlessClone(src_u8, dst_u8, mask, center, flag)
    except cv2.error as exc:  # pragma: no cover - jaring pengaman
        raise RuntimeError(
            "cv2.seamlessClone gagal (mask menyentuh tepi?). "
            "Perbesar margin placement atau turunkan --scale."
        ) from exc
    out_rgb = cv2.cvtColor(out, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0

    if dc_fix:
        out_rgb[~obj] = bg[~obj]
        dist = cv2.distanceTransform(obj.astype(np.uint8), cv2.DIST_L2, 5)
        band = max(float(dc_band), 0.5)
        w = np.clip(dist / band, 0.0, 1.0) * obj
        base = alpha_composite(fg, feather_alpha(a, feather_sigma), bg)
        out_rgb = out_rgb * (1.0 - w[..., None]) + base * w[..., None]
    return np.clip(out_rgb, 0.0, 1.0)
