"""Utilitas I/O citra, seed, dan audit data.

Catatan Windows: `cv2.imread` gagal pada path non-ASCII. Semua baca/tulis di
sini memakai `np.fromfile` + `cv2.imdecode` (dan sebaliknya) supaya aman.
"""

from __future__ import annotations

import json
import os
import random
from pathlib import Path
from typing import Optional, Sequence

import cv2
import numpy as np

from . import config


# ---------------------------------------------------------------- seed -----
def set_seed(seed: int = config.SEED) -> None:
    """Tetapkan seed acak untuk semua library yang dipakai."""
    random.seed(seed)
    np.random.seed(seed & 0xFFFFFFFF)
    cv2.setRNGSeed(seed)
    os.environ.setdefault("PYTHONHASHSEED", str(seed))
    try:  # torch opsional (dipakai LPIPS)
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except Exception:  # pragma: no cover - torch selalu ada di env target
        pass


# -------------------------------------------------------------- direktori ---
def ensure_dirs(*dirs: Path) -> None:
    for d in dirs:
        Path(d).mkdir(parents=True, exist_ok=True)


def ensure_output_dirs() -> None:
    ensure_dirs(config.OUTPUTS, config.OUT_FIG, config.OUT_TAB, config.OUT_CMP, config.OUT_ALPHA)


# ------------------------------------------------------------------- I/O ---
def _imread(path: os.PathLike, flags: int) -> np.ndarray:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Citra tidak ditemukan: {path}")
    buf = np.fromfile(str(path), dtype=np.uint8)
    img = cv2.imdecode(buf, flags)
    if img is None:
        raise ValueError(f"Gagal decode citra: {path}")
    return img


def read_rgb(path: os.PathLike, max_side: Optional[int] = None) -> np.ndarray:
    """Baca citra sebagai float32 RGB 0..1 (resize bila sisi > max_side)."""
    bgr = _imread(path, cv2.IMREAD_COLOR)
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    if max_side:
        rgb = resize_max_side(rgb, max_side)
    return np.clip(rgb, 0.0, 1.0)


def read_rgba(path: os.PathLike) -> tuple[np.ndarray, Optional[np.ndarray]]:
    """Baca citra; kalau PNG punya kanal alpha, kembalikan (RGB, alpha)."""
    img = _imread(path, cv2.IMREAD_UNCHANGED)
    if img.ndim == 3 and img.shape[2] == 4:
        rgba = cv2.cvtColor(img, cv2.COLOR_BGRA2RGBA).astype(np.float32) / 255.0
        return rgba[..., :3], rgba[..., 3]
    if img.ndim == 2:
        rgb = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
    else:
        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    return rgb.astype(np.float32) / 255.0, None


def read_mask(path: os.PathLike, max_side: Optional[int] = None) -> np.ndarray:
    """Baca mask biner (bool). Nilai > 127 (uint8) atau > 0.5 (float)."""
    img = _imread(path, cv2.IMREAD_GRAYSCALE)
    if img.dtype != np.uint8:  # PNG 16-bit
        img = (img.astype(np.float32) * (255.0 / 65535.0)).astype(np.uint8)
    if max_side:
        img = resize_max_side(img, max_side)
    return img > 127


def read_alpha(path: os.PathLike, max_side: Optional[int] = None) -> np.ndarray:
    """Baca alpha/GT sebagai float32 0..1."""
    img = _imread(path, cv2.IMREAD_GRAYSCALE | cv2.IMREAD_ANYDEPTH)
    if img.dtype != np.uint8:
        img = img.astype(np.float32) / 65535.0
    else:
        img = img.astype(np.float32) / 255.0
    if max_side:
        img = resize_max_side(img, max_side)
    return np.clip(img, 0.0, 1.0)


def read_trimap_raw(path: os.PathLike) -> np.ndarray:
    """Baca trimap apa adanya (uint8/float) untuk dinormalisasi di trimap.py."""
    return _imread(path, cv2.IMREAD_GRAYSCALE | cv2.IMREAD_ANYDEPTH)


def write_rgb(path: os.PathLike, img: np.ndarray) -> None:
    """Tulis float32 RGB 0..1 atau uint8 RGB ke file (BGR di disk)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    arr = _to_uint8(img)
    bgr = cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)
    ok, buf = cv2.imencode(path.suffix or ".png", bgr)
    if not ok:
        raise ValueError(f"Gagal encode citra: {path}")
    buf.tofile(str(path))


def write_gray(path: os.PathLike, img: np.ndarray, scale: float = 255.0) -> None:
    """Tulis citra 1 kanal (mask/alpha/trimap)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    arr = np.clip(np.asarray(img, dtype=np.float32) * scale, 0, 255).astype(np.uint8)
    ok, buf = cv2.imencode(path.suffix or ".png", arr)
    if not ok:
        raise ValueError(f"Gagal encode citra: {path}")
    buf.tofile(str(path))


def _to_uint8(img: np.ndarray) -> np.ndarray:
    arr = np.asarray(img)
    if arr.dtype == np.uint8:
        return arr
    return np.clip(arr * 255.0, 0, 255).astype(np.uint8)


def resize_max_side(img: np.ndarray, max_side: int) -> np.ndarray:
    h, w = img.shape[:2]
    scale = max_side / float(max(h, w))
    if scale >= 1.0:
        return img
    size = (max(1, int(round(w * scale))), max(1, int(round(h * scale))))
    return cv2.resize(img, size, interpolation=cv2.INTER_AREA)


def save_json(path: os.PathLike, obj: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding="utf-8")


# ----------------------------------------------------------------- audit ---
def exif_summary(path: os.PathLike) -> dict:
    """Ringkas EXIF penting (untuk membuktikan file asli, bukan hasil kiriman chat)."""
    from PIL import Image, ExifTags

    path = Path(path)
    out = {
        "file": path.name,
        "size_bytes": path.stat().st_size if path.exists() else 0,
        "has_exif": False,
        "datetime_original": "",
        "make": "",
        "model": "",
        "width": "",
        "height": "",
    }
    try:
        with Image.open(path) as im:
            out["width"], out["height"] = im.size
            exif = im.getexif()
            if exif:
                out["has_exif"] = True
                tags = {ExifTags.TAGS.get(k, k): v for k, v in exif.items()}
                out["make"] = str(tags.get("Make", "")).replace("\x00", "").strip()[:40]
                out["model"] = str(tags.get("Model", "")).replace("\x00", "").strip()[:40]
                out["datetime_original"] = str(
                    tags.get("DateTimeOriginal") or tags.get("DateTime") or ""
                )
    except Exception as exc:  # file rusak / bukan citra
        out["error"] = str(exc)[:80]
    return out


def list_files(folder: os.PathLike, exts: Sequence[str] = (".jpg", ".jpeg", ".png", ".JPG", ".PNG")) -> list[Path]:
    folder = Path(folder)
    if not folder.exists():
        return []
    files = [p for p in sorted(folder.iterdir()) if p.suffix in exts and p.is_file()]
    return files


def human_size(n: int) -> str:
    for unit in ("B", "KB", "MB", "GB"):
        if n < 1024:
            return f"{n:.0f} {unit}"
        n /= 1024.0
    return f"{n:.1f} TB"
