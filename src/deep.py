"""Pembanding deep learning opsional - BUKAN pipeline utama.

Modul ini hanya dipakai kalau `run_all.py` / `run.py` diberi flag `--deep`.
Tujuannya satu: membandingkan alpha matte pada **region unknown yang sama**
dengan closed-form matting. Composite utama (alpha+feather, harmonization,
Poisson MIXED_CLONE) tetap dihitung dari alpha closed-form, dan metode deep
tidak pernah masuk ablation.

Model yang dipakai:
    vitmatte        ViTMatte-B (Yao et al., 2023), trimap-guided, ~100M param
    vitmatte-small  versi kecil, untuk mesin dengan VRAM/unduhan terbatas

Bobot diunduh otomatis dari Hugging Face pada pemakaian pertama ke cache
(`~/.cache/huggingface`), tidak pernah disimpan di repo. Tanpa flag `--deep`,
modul ini tidak diimpor berat dan tidak ada unduhan apa pun.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import numpy as np

# Nama pendek di CLI -> repo Hugging Face.
MODELS = {
    "vitmatte": "hustvl/vitmatte-base-composition-1k",
    "vitmatte-small": "hustvl/vitmatte-small-composition-1k",
}

CHOICES = ("none", *MODELS)

LABEL = {
    "vitmatte": "ViTMatte-B (ext)",
    "vitmatte-small": "ViTMatte-S (ext)",
}


class DeepUnavailable(RuntimeError):
    """Dipakai saat torch/transformers/bobot tidak tersedia."""


def resolve(choice: Optional[str]) -> Optional[str]:
    """Ubah pilihan CLI menjadi repo id, atau None kalau pembanding dimatikan."""
    if choice is None:
        return None
    name = str(choice).strip().lower()
    if name in ("", "none", "off"):
        return None
    if name not in MODELS:
        raise ValueError(f"Pembanding deep tidak dikenal: {choice!r} (pilih {CHOICES})")
    return MODELS[name]


def _trimap_to_uint8(trimap: np.ndarray) -> np.ndarray:
    """Trimap 0/0.5/1 -> 0/128/255.

    Processor ViTMatte mengalikan input dengan 1/255, jadi trimap harus
    dikirim dalam skala 0..255. Kalau dikirim float 0..1, nilai unknown
    menjadi 0.002 dan model melihat "hampir semua background".
    """
    tri = np.asarray(trimap, dtype=np.float32)
    return np.where(tri >= 0.75, 255, np.where(tri <= 0.25, 0, 128)).astype(np.uint8)


@dataclass
class ViTMatteMatting:
    """Wrapper tipis ViTMatte: satu forward per citra, tanpa training.

    `__call__(image, trimap)` menerima citra RGB float 0..1 dan trimap
    float 0/0.5/1, lalu mengembalikan alpha float32 0..1 pada ukuran asli.
    Bobot baru dimuat saat `load()` / panggilan pertama (lazy).
    """

    choice: str = "vitmatte"
    device: Optional[str] = None
    model_id: str = field(init=False)
    label: str = field(init=False)
    available: bool = field(init=False, default=False)
    _torch: object = field(init=False, default=None, repr=False)
    _processor: object = field(init=False, default=None, repr=False)
    _model: object = field(init=False, default=None, repr=False)
    _device: str = field(init=False, default="cpu", repr=False)

    def __post_init__(self) -> None:
        model_id = resolve(self.choice)
        if model_id is None:
            raise ValueError("choice='none' tidak perlu membuat ViTMatteMatting")
        self.model_id = model_id
        self.label = LABEL.get(self.choice, self.choice)

    # ------------------------------------------------------------------ load
    def load(self) -> "ViTMatteMatting":
        """Muat processor + bobot. Melempar DeepUnavailable bila gagal."""
        if self.available:
            return self
        try:
            import torch
            from transformers import VitMatteForImageMatting, VitMatteImageProcessor
        except Exception as exc:  # torch/transformers tidak terpasang
            raise DeepUnavailable(
                "Pembanding deep butuh `torch` dan `transformers`. "
                "Pasang dengan `pip install torch transformers`, atau jalankan "
                "tanpa flag --deep.\n"
                f"Detail: {type(exc).__name__}: {exc}"
            ) from exc

        self._torch = torch
        self._device = self.device or ("cuda" if torch.cuda.is_available() else "cpu")
        try:
            self._processor = VitMatteImageProcessor.from_pretrained(self.model_id)
            self._model = (
                VitMatteForImageMatting.from_pretrained(self.model_id)
                .to(self._device)
                .eval()
            )
        except Exception as exc:  # unduhan gagal / repo berubah / VRAM kurang
            raise DeepUnavailable(
                f"Gagal memuat {self.model_id} di device {self._device}. "
                "Pemakaian pertama mengunduh bobot (~0.4 GB untuk ViTMatte-B) ke "
                "cache Hugging Face; pastikan internet cukup, atau pakai "
                "`--deep vitmatte-small`, atau jalankan tanpa --deep.\n"
                f"Detail: {type(exc).__name__}: {exc}"
            ) from exc
        self.available = True
        return self

    # --------------------------------------------------------------- unload
    def unload(self) -> None:
        """Lepas bobot model + cache GPU supaya RAM pymatting tidak berebut."""
        self._model = None
        self._processor = None
        self.available = False
        import gc

        gc.collect()
        torch = self._torch
        try:
            if torch is not None and torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass

    # --------------------------------------------------------------- forward
    def __call__(self, image: np.ndarray, trimap: np.ndarray) -> np.ndarray:
        """Hitung alpha dengan ViTMatte. Satu forward, tanpa gradien."""
        if not self.available:
            self.load()
        torch = self._torch

        img = np.asarray(image, dtype=np.float32)
        tri = np.asarray(trimap, dtype=np.float32)
        if img.ndim != 3 or img.shape[2] != 3:
            raise ValueError(f"Citra harus RGB HxWx3, dapat {img.shape}")
        if tri.shape[:2] != img.shape[:2]:
            raise ValueError(f"Trimap {tri.shape[:2]} != citra {img.shape[:2]}")

        # Processor mengalikan dengan 1/255; kirim uint8 supaya skalanya benar.
        img_u8 = np.clip(np.rint(img * 255.0), 0, 255).astype(np.uint8)
        tri_u8 = _trimap_to_uint8(tri)

        inputs = self._processor(images=img_u8, trimaps=tri_u8, return_tensors="pt")
        inputs = {k: v.to(self._device) for k, v in inputs.items()}
        with torch.inference_mode():
            outputs = self._model(**inputs)
        alpha = outputs.alphas[0, 0].float().cpu().numpy()

        # Processor hanya mem-pad ke kelipatan 32 (tidak resize), jadi buang
        # padding kanan/bawah sebelum dikembalikan ke ukuran asli.
        h, w = tri.shape[:2]
        alpha = np.clip(alpha[:h, :w], 0.0, 1.0)
        if alpha.shape != (h, w):
            import cv2

            alpha = cv2.resize(alpha, (w, h), interpolation=cv2.INTER_LINEAR)
        return np.clip(alpha, 0.0, 1.0).astype(np.float32)

    def describe(self) -> str:
        return f"{self.label} ({self.model_id}) di {self._device}"
