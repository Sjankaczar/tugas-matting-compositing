"""Metrik kuantitatif untuk matting dan compositing.

Konvensi:
- SAD/MSE alpha dihitung pada skala 0..255 (seperti paper matting) dan hanya
  di wilayah unknown trimap (atau di crop anotasi bila diberikan).
- PSNR/SSIM dihitung pada citra float 0..1. Bila `region` diberikan, citra
  dipotong ke bounding box region tersebut (metrik "di wilayah mask").
- LPIPS butuh torch + paket lpips; jika tidak tersedia, nilainya NaN dan
  dilaporkan "n/a" di tabel.
"""

from __future__ import annotations

import platform
import time
from dataclasses import dataclass, field

import numpy as np

from .blending import bbox_of_mask


# ------------------------------------------------------------------ alpha ---
def _select(alpha: np.ndarray, gt: np.ndarray, region):
    a = np.asarray(alpha, dtype=np.float64)
    g = np.asarray(gt, dtype=np.float64)
    if region is not None:
        m = np.asarray(region, dtype=bool)
        a, g = a[m], g[m]
    else:
        a, g = a.ravel(), g.ravel()
    return a, g


def sad(alpha: np.ndarray, gt: np.ndarray, region=None) -> float:
    """Sum of Absolute Differences pada skala 0..255."""
    a, g = _select(alpha, gt, region)
    if a.size == 0:
        return float("nan")
    return float(np.abs(a - g).sum() * 255.0)


def mse(alpha: np.ndarray, gt: np.ndarray, region=None) -> float:
    """Mean Squared Error pada skala 0..255 (bandingkan dengan MSE paper)."""
    a, g = _select(alpha, gt, region)
    if a.size == 0:
        return float("nan")
    return float(np.mean((a - g) ** 2) * (255.0**2))


def alpha_error_map(alpha: np.ndarray, gt: np.ndarray) -> np.ndarray:
    return np.abs(np.asarray(alpha, np.float32) - np.asarray(gt, np.float32))


# --------------------------------------------------------------- kualitas ---
def _crop(img: np.ndarray, region):
    if region is None:
        return img
    x0, y0, x1, y1 = bbox_of_mask(np.asarray(region, bool), pad=0, shape=img.shape[:2])
    return img[y0:y1, x0:x1]


def psnr(a: np.ndarray, b: np.ndarray, region=None) -> float:
    x = np.clip(_crop(np.asarray(a, np.float32), region), 0, 1)
    y = np.clip(_crop(np.asarray(b, np.float32), region), 0, 1)
    if x.shape != y.shape:
        raise ValueError(f"Ukuran tidak sama: {x.shape} vs {y.shape}")
    diff = (x - y) ** 2
    m = float(diff.mean())
    if m <= 1e-12:
        return float("inf")
    return float(-10.0 * np.log10(m))


def ssim(a: np.ndarray, b: np.ndarray, region=None) -> float:
    from skimage.metrics import structural_similarity

    x = np.clip(_crop(np.asarray(a, np.float32), region), 0, 1)
    y = np.clip(_crop(np.asarray(b, np.float32), region), 0, 1)
    if x.shape != y.shape:
        raise ValueError(f"Ukuran tidak sama: {x.shape} vs {y.shape}")
    if min(x.shape[:2]) < 7:  # window SSIM 7x7
        return float("nan")
    channel_axis = 2 if x.ndim == 3 else None
    return float(structural_similarity(x, y, channel_axis=channel_axis, data_range=1.0))


@dataclass
class LPIPSMetric:
    """Wrapper LPIPS (AlexNet) yang aman dipakai di CPU."""

    net: str = "alex"
    device: str | None = None
    available: bool = field(init=False, default=False)
    _fn: object = field(init=False, default=None)
    _torch: object = field(init=False, default=None)
    _device: str = field(init=False, default="cpu")

    def __post_init__(self) -> None:
        try:
            import warnings

            import torch
            import lpips as lpips_pkg

            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                self._torch = torch
                if self.device is None:
                    self._device = "cuda" if torch.cuda.is_available() else "cpu"
                else:
                    self._device = self.device
                self._fn = lpips_pkg.LPIPS(net=self.net, verbose=False).to(self._device).eval()
            self.available = True
        except Exception:  # torch/lpips tidak ada atau bobot gagal diunduh
            self.available = False

    def __call__(self, a: np.ndarray, b: np.ndarray, region=None) -> float:
        if not self.available:
            return float("nan")
        torch = self._torch
        x = np.clip(_crop(np.asarray(a, np.float32), region), 0, 1)
        y = np.clip(_crop(np.asarray(b, np.float32), region), 0, 1)
        if x.shape != y.shape:
            raise ValueError(f"Ukuran tidak sama: {x.shape} vs {y.shape}")

        tx = torch.from_numpy(x).permute(2, 0, 1).unsqueeze(0).to(self._device)
        ty = torch.from_numpy(y).permute(2, 0, 1).unsqueeze(0).to(self._device)
        if min(tx.shape[-2:]) < 64:
            tx = torch.nn.functional.interpolate(tx, size=(64, 64), mode="bilinear", align_corners=False)
            ty = torch.nn.functional.interpolate(ty, size=(64, 64), mode="bilinear", align_corners=False)
        tx = tx * 2.0 - 1.0
        ty = ty * 2.0 - 1.0
        with torch.no_grad():
            val = self._fn(tx, ty)
        return float(val.mean().item())


# ----------------------------------------------------------------- waktu ---
class Timer:
    """Context manager pengukur waktu per tahap (detik)."""

    def __init__(self) -> None:
        self.elapsed: float = 0.0

    def __enter__(self) -> "Timer":
        self._t0 = time.perf_counter()
        return self

    def __exit__(self, *exc) -> None:
        self.elapsed = time.perf_counter() - self._t0


def device_info() -> dict:
    info = {
        "platform": platform.platform(),
        "processor": platform.processor() or platform.machine(),
        "python": platform.python_version(),
    }
    try:
        import torch

        info["torch"] = torch.__version__
        info["gpu"] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu-only"
    except Exception:
        info["gpu"] = "n/a"
    try:
        import cv2

        info["opencv"] = cv2.__version__
    except Exception:
        pass
    return info
