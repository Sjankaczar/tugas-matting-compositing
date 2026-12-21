"""Estimasi alpha matte dan warna foreground.

Metode utama: closed-form matting (Levin et al., PAMI 2008) lewat pymatting.
Tersedia juga implementasi sendiri (`cf_own`) berbasis scipy.sparse yang
dipakai untuk verifikasi silang dan bahan ablation - berguna saat demo karena
dosen bisa minta menjelaskan solver linearnya.

Persamaan yang diselesaikan:
    (L + lambda * D) * alpha = lambda * b
dengan L matting Laplacian, D diagonal 1 pada piksel yang diketahui
(FG core / BG core), b = 1 pada FG core, dan lambda = 100 (nilai paper).
"""

from __future__ import annotations

import warnings

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import cg

METHODS = ("cf", "cf_own")


def _import_pymatting():
    """Import pymatting sambil meredam warning CuPy yang tidak relevan di CPU."""
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore")
        from pymatting import estimate_alpha_cf, estimate_foreground_ml

    return estimate_alpha_cf, estimate_foreground_ml


def estimate_alpha(
    image: np.ndarray,
    trimap: np.ndarray,
    method: str = "cf",
    max_side_own: int = 640,
) -> np.ndarray:
    """Hitung alpha matte dari citra RGB (float 0..1) dan trimap.

    method:
        "cf"     -> pymatting.estimate_alpha_cf (multigrid, cepat)
        "cf_own" -> implementasi Levin sendiri (scipy CG, lebih lambat)
    """
    img = np.asarray(image, dtype=np.float64)
    tri = np.asarray(trimap, dtype=np.float64)
    if img.shape[:2] != tri.shape[:2]:
        raise ValueError(f"Ukuran citra {img.shape[:2]} != trimap {tri.shape[:2]}")
    if not np.any((tri > 0.02) & (tri < 0.98)):
        raise ValueError(
            "Trimap tidak punya piksel unknown. Longgarkan band trimap "
            "(mis. --band 7) atau periksa file trimap."
        )

    if method == "cf":
        estimate_alpha_cf, _ = _import_pymatting()
        alpha = estimate_alpha_cf(img, tri)
    elif method == "cf_own":
        h, w = tri.shape[:2]
        if max(h, w) > max_side_own:
            raise ValueError(
                f"cf_own dibatasi {max_side_own}px (implementasi sendiri tanpa "
                f"preconditioner multigrid). Pakai --max-side {max_side_own} "
                "atau method='cf'."
            )
        alpha = closed_form_alpha_own(img, tri)
    else:
        raise ValueError(f"method tidak dikenal: {method!r} (pilih {METHODS})")

    return np.clip(np.asarray(alpha, dtype=np.float32), 0.0, 1.0)


def estimate_foreground(image: np.ndarray, alpha: np.ndarray, method: str = "ml") -> np.ndarray:
    """Estimasi warna foreground (decontamination tepi).

    Tanpa langkah ini, piksel semi-transparan masih mengandung warna
    background asal sehingga muncul halo gelap/terang saat ditempel.
    """
    if method == "ml":
        _, estimate_foreground_ml = _import_pymatting()
        fg = estimate_foreground_ml(
            np.asarray(image, dtype=np.float64),
            np.asarray(alpha, dtype=np.float64),
            regularization=1e-5,
        )
        return np.clip(np.asarray(fg, dtype=np.float32), 0.0, 1.0)
    if method == "none":
        return np.clip(np.asarray(image, dtype=np.float32), 0.0, 1.0)
    raise ValueError(f"method tidak dikenal: {method!r} (pilih 'ml' atau 'none')")


# --------------------------------------------------------------------------
# Implementasi closed-form matting sendiri (fallback / verifikasi)
# --------------------------------------------------------------------------
def _matting_laplacian(
    image: np.ndarray,
    eps: float = 1e-7,
    radius: int = 1,
    block: int = 128,
) -> sp.csr_matrix:
    """Bangun matting Laplacian Levin untuk window (2r+1)x(2r+1).

    Setiap window w_k (9 piksel untuk r=1) menyumbang matriks lokal
        L_k(i,j) = delta_ij - (1/|w|) * (1 + (I_i-mu)^T (Sigma + eps/|w| I)^-1 (I_j-mu))
    yang di-scatter ke matriks global berukuran (H*W)x(H*W). Pemrosesan per
    blok baris dilakukan agar puncak memori tetap wajar.
    """
    img = np.asarray(image, dtype=np.float64)
    h, w, c = img.shape
    k = 2 * radius + 1
    n = k * k
    pad = np.pad(img, ((radius, radius), (radius, radius), (0, 0)), mode="edge")
    offsets = [(dy, dx) for dy in range(k) for dx in range(k)]
    eye = np.eye(c)

    yy = np.arange(h)
    xx = np.arange(w)
    base = yy[:, None] * w + xx[None, :]  # indeks piksel global

    rows_all: list[np.ndarray] = []
    cols_all: list[np.ndarray] = []
    data_all: list[np.ndarray] = []

    for y0 in range(0, h, block):
        y1 = min(h, y0 + block)
        hh = y1 - y0

        windows = np.empty((hh, w, n, c), dtype=np.float64)
        for a, (dy, dx) in enumerate(offsets):
            windows[:, :, a, :] = pad[y0 + dy : y1 + dy, dx : dx + w]

        mean = windows.mean(axis=2, keepdims=True)
        x = windows - mean
        cov = np.einsum("hwki,hwkj->hwij", x, x) / n
        inv = np.linalg.inv(cov + (eps / n) * eye)
        # A[..., a, b] = (I_a - mu)^T inv (I_b - mu)
        a_mat = np.einsum("hwik,hwkl,hwjl->hwij", x, inv, x)
        m = -(1.0 / n) * (1.0 + a_mat)
        idx = np.arange(n)
        m[:, :, idx, idx] += 1.0

        base_block = base[y0:y1]
        for a, (dya, dxa) in enumerate(offsets):
            ya = yy[y0:y1] + dya - radius
            xa = xx + dxa - radius
            valid_a = ((ya >= 0) & (ya < h))[:, None] & ((xa >= 0) & (xa < w))[None, :]
            off_a = (dya - radius) * w + (dxa - radius)
            for b, (dyb, dxb) in enumerate(offsets):
                valid = valid_a.copy()
                yb = yy[y0:y1] + dyb - radius
                xb = xx + dxb - radius
                valid &= ((yb >= 0) & (yb < h))[:, None] & ((xb >= 0) & (xb < w))[None, :]
                if not valid.any():
                    continue
                off_b = (dyb - radius) * w + (dxb - radius)
                rows_all.append((base_block + off_a)[valid])
                cols_all.append((base_block + off_b)[valid])
                data_all.append(m[:, :, a, b][valid])

    rows = np.concatenate(rows_all)
    cols = np.concatenate(cols_all)
    data = np.concatenate(data_all).astype(np.float32)
    lap = sp.coo_matrix((data, (rows, cols)), shape=(h * w, h * w)).tocsr()
    lap.sum_duplicates()
    return lap


def closed_form_alpha_own(
    image: np.ndarray,
    trimap: np.ndarray,
    eps: float = 1e-7,
    radius: int = 1,
    lam: float = 100.0,
    max_iter: int = 4000,
    tol: float = 1e-6,
) -> np.ndarray:
    """Selesaikan closed-form matting dengan conjugate gradient (scipy)."""
    img = np.asarray(image, dtype=np.float64)
    tri = np.asarray(trimap, dtype=np.float64)
    h, w = tri.shape[:2]

    lap = _matting_laplacian(img, eps=eps, radius=radius)
    known = ((tri <= 0.02) | (tri >= 0.98)).ravel()
    d = sp.diags(known.astype(np.float64))
    b = (tri >= 0.98).ravel().astype(np.float64) * lam
    a_mat = (lap + lam * d).tocsr()

    x0 = np.clip(tri.ravel(), 0.0, 1.0)
    alpha, info = cg(a_mat, b, x0=x0, maxiter=max_iter, rtol=tol)
    if info != 0:
        warnings.warn(f"CG tidak konvergen penuh (info={info}); hasil tetap dipakai.")
    return np.clip(alpha, 0.0, 1.0).reshape(h, w)
