"""Harmonization: mencocokkan statistik warna foreground ke background di Lab.

Rumus (per kanal c, dihitung pada piksel foreground yang opak):
    target_c = (F_c - mu_F,c) * (sigma_B,c / sigma_F,c) + mu_B,c
    hasil   = (1 - s) * F_c + s * target_c
dengan s = strength (0..1). s=0 berarti tanpa harmonization.

Ini adalah metode non-rendering klasik (color-statistics transfer, gaya
Reinhard et al. 2001) yang diwajibkan tugas. Kelemahannya: transformasi
bersifat global, jadi pencahayaan yang tidak seragam (mis. satu sisi objek
kena matahari) tidak bisa dikoreksi - ini salah satu kandidat kasus gagal.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


def to_lab(rgb: np.ndarray) -> np.ndarray:
    """RGB float 0..1 -> CIE Lab (L 0..100, a/b -127..127)."""
    return cv2.cvtColor(np.asarray(rgb, dtype=np.float32), cv2.COLOR_RGB2LAB)


def from_lab(lab: np.ndarray) -> np.ndarray:
    out = cv2.cvtColor(np.asarray(lab, dtype=np.float32), cv2.COLOR_LAB2RGB)
    return np.clip(out, 0.0, 1.0)


def lab_stats(rgb: np.ndarray, mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Mean dan std per kanal Lab di dalam mask."""
    lab = to_lab(rgb)
    px = lab[np.asarray(mask, dtype=bool)]
    if px.size == 0:
        raise ValueError("Mask statistik kosong.")
    return px.mean(axis=0), px.std(axis=0)


@dataclass
class HarmonizeReport:
    strength: float
    mu_fg_before: np.ndarray
    mu_fg_after: np.ndarray
    sd_fg_before: np.ndarray
    sd_fg_after: np.ndarray
    mu_bg: np.ndarray
    sd_bg: np.ndarray

    def as_rows(self) -> list[dict]:
        """Baris tabel untuk laporan: selisih statistik FG vs BG (per kanal)."""
        rows = []
        for name, mu, sd in (
            ("before", self.mu_fg_before, self.sd_fg_before),
            ("after", self.mu_fg_after, self.sd_fg_after),
        ):
            rows.append(
                {
                    "stage": name,
                    "dL_mean": float(abs(mu[0] - self.mu_bg[0])),
                    "da_mean": float(abs(mu[1] - self.mu_bg[1])),
                    "db_mean": float(abs(mu[2] - self.mu_bg[2])),
                    "dL_std": float(abs(sd[0] - self.sd_bg[0])),
                    "da_std": float(abs(sd[1] - self.sd_bg[1])),
                    "db_std": float(abs(sd[2] - self.sd_bg[2])),
                    "dmean_total": float(np.abs(mu - self.mu_bg).sum()),
                    "dstd_total": float(np.abs(sd - self.sd_bg).sum()),
                }
            )
        return rows


def match_lab_stats(
    fg_rgb: np.ndarray,
    alpha: np.ndarray,
    bg_rgb: np.ndarray,
    bg_region: np.ndarray,
    strength: float = 1.0,
    opaque_thresh: float = 0.9,
    min_px: int = 50,
    clamp_scale: tuple[float, float] = (0.6, 1.6),
    channels: tuple[bool, bool, bool] = (True, True, True),
) -> tuple[np.ndarray, HarmonizeReport]:
    """Sesuaikan warna foreground agar statistik Lab-nya mendekati background.

    fg_rgb   : foreground (sudah ditempel di kanvas, ukuran = background)
    alpha    : alpha foreground di kanvas
    bg_region: mask bool wilayah background acuan (mis. sekitar lokasi tempel)
    clamp_scale: batas rasio sigma_B/sigma_F. Tanpa clamp, foreground bertekstur
             di atas background halus akan kehilangan seluruh kontras (objek
             "melebur" jadi warna background) - lihat ablation kekuatan.
    channels : kanal Lab mana yang discocokkan (L, a, b).
    """
    fg = np.asarray(fg_rgb, dtype=np.float32)
    bg = np.asarray(bg_rgb, dtype=np.float32)
    a = np.asarray(alpha, dtype=np.float32)

    fg_mask = a >= opaque_thresh
    if fg_mask.sum() < min_px:  # objek kecil / sangat transparan
        fg_mask = a > 0.5
    if fg_mask.sum() < min_px:
        fg_mask = a > 0.05

    mu_bg, sd_bg = lab_stats(bg, bg_region)
    mu_fg, sd_fg = lab_stats(fg, fg_mask)

    lab = to_lab(fg)
    lab_out = lab.copy()
    target = lab.copy()
    for c in range(3):
        if not channels[c]:
            continue
        sd_src = float(sd_fg[c])
        scale = float(sd_bg[c]) / sd_src if sd_src > 1e-6 else 1.0
        # batasi rasio supaya tidak meledak ketika FG hampir seragam
        scale = float(np.clip(scale, clamp_scale[0], clamp_scale[1]))
        target[..., c] = (lab[..., c] - mu_fg[c]) * scale + mu_bg[c]

    s = float(np.clip(strength, 0.0, 1.0))
    if s > 0:
        lab_out = (1.0 - s) * lab + s * target
        mask3 = (a > 1e-3)[..., None]
        lab_out = np.where(mask3, lab_out, lab)

    out = from_lab(lab_out)
    mu_after, sd_after = lab_stats(out, fg_mask)
    report = HarmonizeReport(
        strength=s,
        mu_fg_before=mu_fg,
        mu_fg_after=mu_after,
        sd_fg_before=sd_fg,
        sd_fg_after=sd_after,
        mu_bg=mu_bg,
        sd_bg=sd_bg,
    )
    return out, report
