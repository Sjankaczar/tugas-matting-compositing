"""Pembuatan gambar laporan: grid perbandingan, crop zoom, dan grafik ablation."""

from __future__ import annotations

from pathlib import Path
from typing import Iterable, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402



def _show(ax, img, title: str) -> None:
    arr = np.asarray(img)
    if arr.ndim == 2:
        ax.imshow(np.clip(arr, 0, 1), cmap="gray", vmin=0, vmax=1)
    else:
        ax.imshow(np.clip(arr, 0, 1))
    ax.set_title(title, fontsize=9)
    ax.set_xticks([])
    ax.set_yticks([])


def save_grid(
    items: Sequence[tuple[str, np.ndarray]],
    path: Path,
    ncols: int = 4,
    suptitle: str | None = None,
    dpi: int = 130,
    cell: float = 3.0,
) -> None:
    """Simpan grid gambar dengan judul per sel."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    n = len(items)
    ncols = max(1, min(ncols, n))
    nrows = int(np.ceil(n / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(cell * ncols, cell * nrows), dpi=dpi)
    axes = np.atleast_1d(axes).ravel()
    for ax, (title, img) in zip(axes, items):
        _show(ax, img, title)
    for ax in axes[n:]:
        ax.axis("off")
    if suptitle:
        fig.suptitle(suptitle, fontsize=11)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def crop_box(img: np.ndarray, box: tuple[int, int, int, int]) -> np.ndarray:
    x0, y0, x1, y1 = [int(v) for v in box]
    return np.asarray(img)[y0:y1, x0:x1]


def zoom(img: np.ndarray, box: tuple[int, int, int, int], scale: int = 3) -> np.ndarray:
    """Crop lalu perbesar dengan nearest-neighbour supaya piksel terlihat."""
    sub = crop_box(img, box)
    if sub.size == 0:
        return sub
    return np.repeat(np.repeat(sub, scale, axis=0), scale, axis=1)


def critical_region(alpha: np.ndarray, trimap: np.ndarray | None = None, size: int = 160) -> tuple[int, int, int, int]:
    """Pilih kotak crop di sekitar tepi objek (wilayah unknown dengan error terbesar).

    Dipakai agar crop zoom selalu jatuh di tepi rambut/batas mask, bukan di
    tengah objek yang mudah.
    """
    a = np.asarray(alpha, np.float32)
    # piksel dengan alpha paling "abu-abu" = kandidat tepi halus
    score = 1.0 - np.abs(a - 0.5) * 2.0
    if trimap is not None:
        tri = np.asarray(trimap)
        score = score * ((tri > 0.02) & (tri < 0.98)).astype(np.float32)
        if score.max() <= 0:
            score = 1.0 - np.abs(a - 0.5) * 2.0
    import cv2

    k = max(3, size // 8)
    sm = cv2.boxFilter(score, -1, (k, k), normalize=True)
    y, x = np.unravel_index(int(np.argmax(sm)), sm.shape)
    h, w = a.shape[:2]
    x0 = int(np.clip(x - size // 2, 0, max(0, w - size)))
    y0 = int(np.clip(y - size // 2, 0, max(0, h - size)))
    return x0, y0, min(w, x0 + size), min(h, y0 + size)


def zoom_panel(
    titled_images: Iterable[tuple[str, np.ndarray]],
    box: tuple[int, int, int, int],
    path: Path,
    scale: int = 3,
    suptitle: str | None = None,
) -> None:
    items = [(t, zoom(img, box, scale)) for t, img in titled_images]
    save_grid(items, path, ncols=min(len(items), 4), suptitle=suptitle)


def plot_ablation(
    x_values: Sequence[float],
    series: dict[str, Sequence[float]],
    path: Path,
    xlabel: str,
    suptitle: str,
    ylabel: str = "nilai",
    logx: bool = False,
    ncols: int = 4,
) -> None:
    """Grafik ablation: satu panel per seri metrik, dibungkus jadi grid.

    Dibungkus (bukan satu baris panjang) supaya tetap terbaca saat ditempel
    di slide/laporan; ablation dengan 10 seri sebelumnya menjadi sangat lebar.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    keys = list(series.keys())
    n = len(keys)
    ncols = max(1, min(ncols, n))
    nrows = int(np.ceil(n / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(4.2 * ncols, 3.0 * nrows), dpi=130, squeeze=False)
    flat = axes.ravel()
    for ax, k in zip(flat, keys):
        ax.plot(x_values, series[k], marker="o")
        ax.set_title(k, fontsize=10)
        ax.set_xlabel(xlabel, fontsize=9)
        ax.set_ylabel(ylabel, fontsize=9)
        ax.grid(alpha=0.3)
        if logx:
            ax.set_xscale("log")
    for ax in flat[n:]:
        ax.axis("off")
    fig.suptitle(suptitle, fontsize=11)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
