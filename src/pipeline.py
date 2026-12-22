"""Pipeline utama: matting -> placement -> harmonization -> blending -> evaluasi.

Dipanggil oleh `run.py` (satu citra, untuk demo) dan `run_all.py`
(reproduksi seluruh tabel/gambar).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import time
from typing import Callable, Optional

import numpy as np

from . import blending, config, figures, harmonize, matting, metrics, trimap as trimap_mod
from .utils import read_alpha, read_mask, read_rgb, read_rgba, resize_max_side, write_gray, write_rgb


@dataclass
class Pair:
    """Satu unit eksperimen: foreground + background (+ anotasi opsional)."""

    name: str
    fg: str
    bg: str
    mask: Optional[str] = None
    trimap: Optional[str] = None
    gt_alpha: Optional[str] = None
    reference: Optional[str] = None
    gt_crop: Optional[tuple[int, int, int, int]] = None  # x0,y0,x1,y1
    band: int = config.DEFAULT_BAND
    feather: float = config.DEFAULT_FEATHER
    harmonize: float = config.DEFAULT_HARMONIZE
    scale: Optional[float] = None
    offset: Optional[tuple[int, int]] = None
    matting: str = "cf"
    poisson_erode: int = config.DEFAULT_POISSON_ERODE
    notes: str = ""

    @property
    def fg_path(self) -> Path:
        return config.ROOT / self.fg

    @property
    def bg_path(self) -> Path:
        return config.ROOT / self.bg

    def _p(self, value: Optional[str]) -> Optional[Path]:
        return (config.ROOT / value) if value else None


def run_pair(
    pair: Pair,
    max_side: int = config.MAX_SIDE,
    lpips_metric: Optional[metrics.LPIPSMetric] = None,
    save: bool = True,
    out_dir: Optional[Path] = None,
    deep_matting: Optional[Callable[[np.ndarray, np.ndarray], np.ndarray]] = None,
    deep_label: str = "deep",
    deep_model_id: str = "",
) -> dict:
    """Jalankan seluruh pipeline untuk satu pasangan FG/BG.

    Mengembalikan dict berisi citra antara, komposit tiap metode, metrik,
    waktu proses, dan baris tabel siap-CSV.

    `deep_matting` bersifat opsional dan **tidak mengubah composite utama**:
    callable `(rgb, trimap) -> alpha` ini hanya dipakai untuk membandingkan
    akurasi alpha pada region unknown yang sama. Kalau gagal, pipeline utama
    tetap selesai dan galatnya dicatat di `deep_row["error"]`.
    """
    out_dir = Path(out_dir) if out_dir else config.OUTPUTS / "pairs" / pair.name
    timers: dict[str, float] = {}
    t_start = time.perf_counter()

    with metrics.Timer() as t_read:
        fg_rgb, fg_alpha_in = read_rgba(pair.fg_path)
        fg_rgb = resize_max_side(fg_rgb, max_side)
        bg = read_rgb(pair.bg_path, max_side=max_side)

        mask_path = pair._p(pair.mask)
        tri_path = pair._p(pair.trimap)

        if tri_path is not None:
            tri = trimap_mod.load_trimap(tri_path)
            tri = resize_max_side(tri, max_side)
            # resize bisa menghasilkan 1.0000001 -> pymatting memperingatkan;
            # rapikan kembali ke tiga level 0 / 0.5 / 1.
            tri = np.where(tri <= 0.25, 0.0, np.where(tri >= 0.75, 1.0, 0.5))
            mask = trimap_mod.mask_from_trimap(tri)
            trimap_source = "file"
        else:
            if mask_path is not None:
                mask = read_mask(mask_path, max_side=max_side)
                trimap_source = "mask+band"
            elif fg_alpha_in is not None:
                mask = fg_alpha_in > 0.5
                trimap_source = "alpha>0.5+band"
            else:
                mask = trimap_mod.grabcut_mask(fg_rgb)
                trimap_source = "grabcut+band"
            tri = trimap_mod.trimap_from_mask(mask, band=pair.band)

        if mask.shape != tri.shape:
            raise ValueError(f"mask {mask.shape} != trimap {tri.shape}")
    timers["read"] = t_read.elapsed

    with metrics.Timer() as t:
        alpha = matting.estimate_alpha(fg_rgb, tri, method=pair.matting)
    timers["matting"] = t.elapsed

    # Alpha pembanding deep (opsional). Hanya untuk tabel ext_, bukan composite.
    deep_alpha: Optional[np.ndarray] = None
    deep_error = ""
    if deep_matting is not None:
        with metrics.Timer() as t:
            try:
                deep_alpha = np.asarray(deep_matting(fg_rgb, tri), dtype=np.float32)
                if deep_alpha.shape != alpha.shape:
                    import cv2

                    deep_alpha = cv2.resize(
                        deep_alpha,
                        (alpha.shape[1], alpha.shape[0]),
                        interpolation=cv2.INTER_LINEAR,
                    )
                deep_alpha = np.clip(deep_alpha, 0.0, 1.0)
            except Exception as exc:  # pembanding opsional tidak boleh menggagalkan pipeline
                deep_alpha = None
                deep_error = f"{type(exc).__name__}: {exc}"
        timers["deep"] = t.elapsed
        if deep_error:
            print(f"[warn] pembanding {deep_label} gagal: {deep_error}")

    with metrics.Timer() as t:
        fg_est = matting.estimate_foreground(fg_rgb, alpha, method="ml")
    timers["foreground"] = t.elapsed

    with metrics.Timer() as t:
        scale = pair.scale
        fg_canvas, alpha_canvas, place = blending.place_on_canvas(
            fg_est, alpha, bg.shape[:2], scale=scale, offset=pair.offset
        )
        # Wilayah background acuan: sekitar lokasi tempel, diperluas 25%
        x0, y0, x1, y1 = place["bbox"]
        pad = int(0.25 * max(x1 - x0, y1 - y0))
        bx0, by0, bx1, by1 = blending.bbox_of_mask(alpha_canvas > 0.01, pad=pad, shape=bg.shape[:2])
        bg_region = np.zeros(alpha_canvas.shape, bool)
        bg_region[by0:by1, bx0:bx1] = True
        bg_region &= alpha_canvas <= 0.01
        if bg_region.sum() < 50:  # objek menutupi hampir seluruh kanvas
            bg_region = np.ones(alpha_canvas.shape, bool)
    timers["placement"] = t.elapsed

    with metrics.Timer() as t:
        fg_harm, harm_report = harmonize.match_lab_stats(
            fg_canvas, alpha_canvas, bg, bg_region, strength=pair.harmonize
        )
    timers["harmonize"] = t.elapsed

    with metrics.Timer() as t:
        feather_a = blending.feather_alpha(alpha_canvas, pair.feather)
        comp_feather = blending.alpha_composite(fg_canvas, feather_a, bg)
        comp_feather_harm = blending.alpha_composite(fg_harm, feather_a, bg)
    timers["blend_feather"] = t.elapsed

    with metrics.Timer() as t:
        comp_poisson = blending.poisson_blend(
            fg_canvas, alpha_canvas, bg, mode="mixed", erode_px=pair.poisson_erode
        )
        comp_poisson_harm = blending.poisson_blend(
            fg_harm, alpha_canvas, bg, mode="mixed", erode_px=pair.poisson_erode
        )
        comp_poisson_normal = blending.poisson_blend(
            fg_harm, alpha_canvas, bg, mode="normal", erode_px=pair.poisson_erode
        )
        comp_poisson_dc = blending.poisson_blend(
            fg_harm,
            alpha_canvas,
            bg,
            mode="mixed",
            erode_px=pair.poisson_erode,
            dc_fix=True,
            dc_band=config.DEFAULT_SEAM_BAND,
            smooth_sigma=config.DEFAULT_SEAM_SIGMA,
            feather_sigma=pair.feather,
        )
    timers["blend_poisson"] = t.elapsed
    timers["total"] = time.perf_counter() - t_start

    composites = {
        "feather": comp_feather,
        "feather_harm": comp_feather_harm,
        "poisson": comp_poisson,
        "poisson_harm": comp_poisson_harm,
        "poisson_normal_harm": comp_poisson_normal,
        "poisson_dc_harm": comp_poisson_dc,
    }

    # ------------------------------------------------------------- metrik ---
    mask_region = alpha_canvas > 0.5
    metrics_row: dict[str, float | str] = {}
    ref = None
    ref_path = pair._p(pair.reference)
    if ref_path is not None:
        ref = read_rgb(ref_path)
        if ref.shape[:2] != bg.shape[:2]:
            import cv2

            ref = cv2.resize(ref, (bg.shape[1], bg.shape[0]), interpolation=cv2.INTER_AREA)
        for key, img in composites.items():
            metrics_row[f"psnr_{key}"] = metrics.psnr(img, ref)
            metrics_row[f"ssim_{key}"] = metrics.ssim(img, ref)
            metrics_row[f"psnr_mask_{key}"] = metrics.psnr(img, ref, region=mask_region)
            metrics_row[f"ssim_mask_{key}"] = metrics.ssim(img, ref, region=mask_region)
            if lpips_metric is not None and lpips_metric.available:
                metrics_row[f"lpips_{key}"] = lpips_metric(img, ref)
                metrics_row[f"lpips_mask_{key}"] = lpips_metric(img, ref, region=mask_region)

    # Akurasi alpha terhadap anotasi manual (dihitung di koordinat FG).
    gt_path = pair._p(pair.gt_alpha)
    alpha_metrics: dict[str, float | str] = {}
    gt_img: Optional[np.ndarray] = None
    deep_row: Optional[dict] = None
    if deep_matting is not None:
        deep_row = {
            "pair": pair.name,
            "model": deep_label,
            "model_id": deep_model_id,
            "t_deep_s": round(timers.get("deep", float("nan")), 3),
        }
        if deep_error:
            deep_row["error"] = deep_error
    if gt_path is not None:
        gt = read_alpha(gt_path, max_side=max_side)
        if gt.shape != alpha.shape:
            import cv2

            gt = cv2.resize(gt, (alpha.shape[1], alpha.shape[0]), interpolation=cv2.INTER_AREA)
        gt_img = gt
        region = trimap_mod.unknown_region(tri)
        if pair.gt_crop is not None:
            x0, y0, x1, y1 = pair.gt_crop
            bbox = np.zeros_like(region)
            bbox[y0:y1, x0:x1] = True
            region = region & bbox
        alpha_metrics = {
            "sad": metrics.sad(alpha, gt, region=region),
            "mse": metrics.mse(alpha, gt, region=region),
            "pixels": float(region.sum()),
            "mae01": float(np.mean(np.abs(alpha - gt)[region])) if region.any() else float("nan"),
        }

        if deep_row is not None and deep_alpha is not None:
            sad_deep = metrics.sad(deep_alpha, gt, region=region)
            sad_cf = float(alpha_metrics["sad"])
            if np.isfinite(sad_deep) and np.isfinite(sad_cf):
                winner = "deep" if sad_deep < sad_cf else ("cf" if sad_cf < sad_deep else "seri")
            else:
                winner = "n/a"
            deep_row.update(
                {
                    "pixels": float(region.sum()),
                    "sad_cf": sad_cf,
                    "mse_cf": float(alpha_metrics["mse"]),
                    "mae01_cf": float(alpha_metrics["mae01"]),
                    "sad_deep": sad_deep,
                    "mse_deep": metrics.mse(deep_alpha, gt, region=region),
                    "mae01_deep": float(np.mean(np.abs(deep_alpha - gt)[region]))
                    if region.any()
                    else float("nan"),
                    "delta_sad": sad_deep - sad_cf,
                    "winner": winner,
                }
            )

    lab_rows = [{**r, "pair": pair.name, "strength": harm_report.strength} for r in harm_report.as_rows()]

    # --------------------------------------------------------------- simpan ---
    if save:
        out_dir.mkdir(parents=True, exist_ok=True)
        write_gray(out_dir / "trimap.png", tri)
        write_gray(out_dir / "alpha.png", alpha)
        if deep_alpha is not None:
            write_gray(out_dir / "alpha_deep.png", deep_alpha)
        write_rgb(out_dir / "fg_estimated.png", fg_est)
        for key, img in composites.items():
            write_rgb(out_dir / f"composite_{key}.png", img)

        grid_items: list[tuple[str, np.ndarray]] = [
            ("1. FG input", fg_rgb),
            ("2. Trimap", tri),
            ("3. Alpha (closed-form)", alpha),
            ("4. Alpha+feather", composites["feather"]),
            ("5. Alpha+harmonize", composites["feather_harm"]),
            ("6. Poisson MIXED+harm", composites["poisson_harm"]),
            ("7. Poisson NORMAL+harm", composites["poisson_normal_harm"]),
            ("8. Poisson MIXED+seam", composites["poisson_dc_harm"]),
        ]
        if ref is not None:
            grid_items.append(("9. Referensi", ref))
        figures.save_grid(
            grid_items,
            out_dir / "grid.png",
            ncols=5,
            suptitle=f"{pair.name} - trimap={trimap_source}, band={pair.band}, "
            f"feather={pair.feather}, harmonize={pair.harmonize}",
        )

        # Kotak zoom harus dihitung di koordinat kanvas (setelah placement),
        # bukan di koordinat FG, supaya crop benar-benar jatuh di tepi objek.
        box = figures.critical_region(alpha_canvas, None, size=160)
        zoom_items = [
            ("Alpha+feather", composites["feather"]),
            ("Alpha+harm", composites["feather_harm"]),
            ("Poisson MIXED+harm", composites["poisson_harm"]),
            ("Poisson NORMAL+harm", composites["poisson_normal_harm"]),
            ("Poisson MIXED+seam", composites["poisson_dc_harm"]),
        ]
        if ref is not None:
            zoom_items.append(("Referensi", ref))
        figures.zoom_panel(zoom_items, box, out_dir / "zoom.png", scale=3, suptitle=f"{pair.name} - crop kritis {box}")

        if deep_alpha is not None:
            alpha_items = [
                ("Alpha closed-form", alpha),
                (f"Alpha {deep_label}", deep_alpha),
                ("|selisih|", np.abs(alpha - deep_alpha)),
            ]
            if gt_img is not None:
                alpha_items.append(("Alpha GT", gt_img))
            alpha_items.append(("Trimap", tri))
            figures.save_grid(
                alpha_items,
                out_dir / "alpha_compare.png",
                ncols=len(alpha_items),
                suptitle=f"{pair.name} - alpha closed-form vs {deep_label} (region unknown)",
            )

    row = {
        "pair": pair.name,
        "band": pair.band,
        "feather": pair.feather,
        "harmonize": pair.harmonize,
        "matting": pair.matting,
        "trimap_source": trimap_source,
        "scale": round(place["scale_requested"], 3),
        "area_frac": round(place["area_frac"], 4),
        "unknown_frac": round(trimap_mod.trimap_stats(tri)["unknown_frac"], 4),
        "poisson_erode": pair.poisson_erode,
        **{f"t_{k}": round(v, 3) for k, v in timers.items()},
        **{k: (round(v, 4) if isinstance(v, float) and np.isfinite(v) else v) for k, v in metrics_row.items()},
    }
    alpha_row = {"pair": pair.name, **{k: (round(v, 4) if isinstance(v, float) else v) for k, v in alpha_metrics.items()}}

    return {
        "pair": pair.name,
        "fg": fg_rgb,
        "trimap": tri,
        "alpha": alpha,
        "fg_estimated": fg_est,
        "fg_canvas": fg_canvas,
        "fg_harm": fg_harm,
        "alpha_canvas": alpha_canvas,
        "bg": bg,
        "bg_region": bg_region,
        "composites": composites,
        "reference": ref,
        "placement": place,
        "harmonize_report": harm_report,
        "row": row,
        "alpha_row": alpha_row,
        "deep_alpha": deep_alpha,
        "deep_row": deep_row,
        "lab_rows": lab_rows,
        "timers": timers,
        "zoom_box": figures.critical_region(alpha_canvas, None, size=160),
        "out_dir": str(out_dir),
    }


def pair_from_row(row: dict) -> Pair:
    """Bangun Pair dari satu baris CSV manifest (pandas record)."""

    def _s(key):
        val = row.get(key)
        if val is None or (isinstance(val, float) and np.isnan(val)) or str(val).strip() in ("", "nan"):
            return None
        return str(val).strip()

    def _f(key, default):
        val = row.get(key)
        try:
            if val is None or (isinstance(val, float) and np.isnan(val)):
                return default
            return float(val)
        except (TypeError, ValueError):
            return default

    gt_crop = None
    coords = [_f(f"gt_crop_{k}", None) for k in ("x0", "y0", "x1", "y1")]
    if all(c is not None for c in coords):
        gt_crop = tuple(int(c) for c in coords)  # type: ignore[assignment]

    offset = None
    ox, oy = _f("offset_x", None), _f("offset_y", None)
    if ox is not None and oy is not None:
        offset = (int(ox), int(oy))

    scale = _f("scale", None)
    return Pair(
        name=_s("name") or "pair",
        fg=_s("fg") or "",
        bg=_s("bg") or "",
        mask=_s("mask"),
        trimap=_s("trimap"),
        gt_alpha=_s("gt_alpha"),
        reference=_s("reference"),
        gt_crop=gt_crop,
        band=int(_f("band", config.DEFAULT_BAND)),
        feather=float(_f("feather", config.DEFAULT_FEATHER)),
        harmonize=float(_f("harmonize", config.DEFAULT_HARMONIZE)),
        scale=scale,
        offset=offset,
        matting=_s("matting") or "cf",
        poisson_erode=int(_f("poisson_erode", config.DEFAULT_POISSON_ERODE)),
        notes=_s("notes") or "",
    )
