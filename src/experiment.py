"""Orkestrasi eksperimen: tabel metrik, ablation, audit data, dan tally survei."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import Callable, Optional, Sequence

import numpy as np
import pandas as pd

from . import blending, config, figures, harmonize, metrics, pipeline, utils
from .utils import exif_summary, list_files


# ------------------------------------------------------------------ manifest
def load_pairs(csv_path: Optional[str | Path] = None) -> list[pipeline.Pair]:
    path = Path(csv_path) if csv_path else config.PAIRS_CSV
    if not path.exists():
        raise FileNotFoundError(
            f"Manifest tidak ditemukan: {path}\n"
            "Buat dulu dari template `data/pairs.example.csv` (panduan: `data/README.md`).\n"
            "Tidak ada data cadangan: pipeline hanya memakai data yang kamu isi sendiri."
        )
    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    required = {"name", "fg", "bg"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Kolom wajib hilang di {path}: {sorted(missing)}")
    return [pipeline.pair_from_row(r) for r in df.to_dict("records")]


# ------------------------------------------------------------------- run ----
def run_experiments(
    pairs: Sequence[pipeline.Pair],
    max_side: int = config.MAX_SIDE,
    quick: bool = False,
    use_lpips: bool = True,
    deep_matting: Optional[Callable] = None,
    deep_label: str = "deep",
    deep_model_id: str = "",
) -> list[dict]:
    lp = metrics.LPIPSMetric() if use_lpips else None
    if use_lpips and lp is not None and not lp.available:
        print("[warn] LPIPS tidak tersedia (torch/lpips/bobot) -> kolom LPIPS = n/a")

    results: list[dict] = []
    # Hanya pasangan pertama dan pasangan ber-referensi pertama yang array
    # besarnya perlu disimpan untuk ablation; sisanya cukup baris tabel.
    keep_names = {pairs[0].name}
    first_ref = next((p.name for p in pairs if p.reference), None)
    if first_ref is not None:
        keep_names.add(first_ref)
    heavy_keys = (
        "fg", "trimap", "alpha", "fg_estimated", "fg_canvas", "fg_harm",
        "alpha_canvas", "bg", "bg_region", "composites", "reference",
        "deep_alpha", "placement", "harmonize_report",
    )
    kept_any = False
    for i, pair in enumerate(pairs):
        if quick and i > 0:
            break
        print(f"[{i + 1}/{len(pairs)}] {pair.name} ... ", end="", flush=True)
        try:
            res = pipeline.run_pair(
                pair,
                max_side=max_side,
                lpips_metric=lp,
                save=True,
                deep_matting=deep_matting,
                deep_label=deep_label,
                deep_model_id=deep_model_id,
            )
        except Exception as exc:  # satu data gagal tidak menghentikan semuanya
            print(f"GAGAL: {exc}")
            continue
        sad = res["alpha_row"].get("sad")
        extra = f" SAD={sad:.1f}" if isinstance(sad, float) and np.isfinite(sad) else ""
        print(f"ok ({res['timers']['total']:.2f}s){extra}")
        if kept_any and pair.name not in keep_names:
            for key in heavy_keys:
                res.pop(key, None)
        else:
            kept_any = True
        results.append(res)
        unload = getattr(deep_matting, "unload", None)
        if callable(unload):
            # Bobot ViTMatte + cache CUDA dilepas sebelum pasangan berikutnya
            # menjalankan solver closed-form (butuh RAM besar).
            unload()
    return results


# ---------------------------------------------------------------- tabel -----
def _md_table(df: pd.DataFrame, floatfmt: str = "{:.4f}") -> str:
    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join(["---"] * len(cols)) + "|"]
    for _, row in df.iterrows():
        cells = []
        for c in cols:
            v = row[c]
            if isinstance(v, (float, np.floating)):
                cells.append(floatfmt.format(v) if np.isfinite(v) else "n/a")
            else:
                cells.append(str(v))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def write_tables(results: Sequence[dict]) -> dict[str, Path]:
    paths: dict[str, Path] = {}
    if not results:
        print("[warn] tidak ada hasil; tabel tidak dibuat.")
        return paths

    utils.ensure_output_dirs()
    per_pair = pd.DataFrame([r["row"] for r in results])
    paths["per_pair"] = config.OUT_TAB / "metrics_per_pair.csv"
    per_pair.to_csv(paths["per_pair"], index=False)

    alpha_df = pd.DataFrame([r["alpha_row"] for r in results if r["alpha_row"].get("pixels")])
    if not alpha_df.empty:
        paths["alpha"] = config.OUT_TAB / "alpha_accuracy.csv"
        alpha_df.to_csv(paths["alpha"], index=False)

    # Pembanding deep sengaja dipisah: bukan bagian dari metode wajib/ablation.
    deep_df = pd.DataFrame([r["deep_row"] for r in results if r.get("deep_row")])
    if not deep_df.empty:
        paths["deep"] = config.OUT_TAB / "deep_comparison.csv"
        deep_df.to_csv(paths["deep"], index=False)

    lab_df = pd.DataFrame([row for r in results for row in r["lab_rows"]])
    if not lab_df.empty:
        paths["lab"] = config.OUT_TAB / "lab_stats.csv"
        lab_df.to_csv(paths["lab"], index=False)

    # ---- ringkasan per metode (bahan slide 7) ----
    rows = []
    for m in config.METHODS:
        row = {"metode": config.METHOD_LABEL[m]}
        for name, col in (
            ("PSNR", f"psnr_{m}"),
            ("PSNR_mask", f"psnr_mask_{m}"),
            ("SSIM", f"ssim_{m}"),
            ("SSIM_mask", f"ssim_mask_{m}"),
        ):
            if col in per_pair:
                vals = pd.to_numeric(per_pair[col], errors="coerce")
                row[name] = float(vals.mean()) if vals.notna().any() else float("nan")
        lcol = f"lpips_{m}"
        if lcol in per_pair:
            vals = pd.to_numeric(per_pair[lcol], errors="coerce")
            row["LPIPS"] = float(vals.mean()) if vals.notna().any() else float("nan")

        # berapa kali metode ini menang PSNR antar pasangan
        pcol = f"psnr_{m}"
        wins = 0
        if pcol in per_pair:
            for _, grp in per_pair.groupby("pair"):
                vals = {k: pd.to_numeric(grp[f"psnr_{k}"], errors="coerce").iloc[0] for k in config.METHODS if f"psnr_{k}" in grp}
                vals = {k: v for k, v in vals.items() if pd.notna(v)}
                if vals and max(vals, key=vals.get) == m:
                    wins += 1
        row["Wins_PSNR"] = wins
        rows.append(row)

    summary = pd.DataFrame(rows)
    paths["summary_csv"] = config.OUT_TAB / "metrics_summary.csv"
    summary.to_csv(paths["summary_csv"], index=False)

    timing_cols = [c for c in per_pair.columns if c.startswith("t_")]
    timing = pd.DataFrame(
        {
            "tahap": [c.replace("t_", "") for c in timing_cols],
            "rata2_detik": [float(pd.to_numeric(per_pair[c], errors="coerce").mean()) for c in timing_cols],
            "maks_detik": [float(pd.to_numeric(per_pair[c], errors="coerce").max()) for c in timing_cols],
        }
    )
    paths["timing"] = config.OUT_TAB / "timing.csv"
    timing.to_csv(paths["timing"], index=False)

    md = ["# Ringkasan Metrik", ""]
    md.append("## Kualitas compositing (rata-rata semua pasangan)")
    md.append("")
    md.append(_md_table(summary))
    md.append("")
    if not alpha_df.empty:
        md.append("## Akurasi alpha matte (wilayah unknown, skala 0..255)")
        md.append("")
        md.append(_md_table(alpha_df))
        md.append("")
    if not deep_df.empty:
        md.append("## Pembanding deep (ext_, opsional - di luar ablation)")
        md.append("")
        md.append(
            "SAD/MSE dihitung pada region unknown yang sama dengan closed-form. "
            "Tabel ini bukan metode wajib dan tidak dipakai untuk memilih varian "
            "compositing; composite utama tetap memakai alpha closed-form."
        )
        md.append("")
        md.append(_md_table(deep_df))
        md.append("")
    if not lab_df.empty:
        piv = lab_df.pivot_table(
            index="pair", columns="stage", values=["dmean_total", "dstd_total"], aggfunc="mean"
        )
        piv.columns = [f"{a}_{b}" for a, b in piv.columns]
        piv = piv.reset_index()
        md.append("## Statistik Lab foreground vs background (semakin kecil semakin selaras)")
        md.append("")
        md.append(_md_table(piv))
        md.append("")
    md.append("## Waktu proses per citra (detik)")
    md.append("")
    md.append(_md_table(timing))
    md.append("")
    md.append(f"Perangkat: {metrics.device_info()}")
    paths["summary_md"] = config.OUT_TAB / "metrics_summary.md"
    paths["summary_md"].write_text("\n".join(md), encoding="utf-8")

    print(f"[tabel] {paths['summary_md']}")
    return paths


# --------------------------------------------------------------- ablation ---
def ablation_band(
    pair: pipeline.Pair,
    values: Sequence[int] = (3, 7, 15, 31),
    max_side: int = config.MAX_SIDE,
    use_lpips: bool = False,
) -> pd.DataFrame:
    """Ablation lebar unknown band trimap (metode wajib: trimap buatan sendiri)."""
    lp = metrics.LPIPSMetric() if use_lpips else None
    rows = []
    for band in values:
        print(f"[ablation band] band={band} ... ", end="", flush=True)
        res = pipeline.run_pair(replace(pair, band=int(band)), max_side=max_side, lpips_metric=lp, save=False)
        row = {
            "band": int(band),
            "unknown_frac": res["row"]["unknown_frac"],
            "t_matting_s": res["timers"]["matting"],
        }
        row.update({k: v for k, v in res["alpha_row"].items() if k != "pair"})
        row.update({k: v for k, v in res["row"].items() if k.startswith(("psnr_", "ssim_", "lpips_"))})
        rows.append(row)
        print("ok")

    df = pd.DataFrame(rows)
    path = config.OUT_TAB / f"ablation_band_{pair.name}.csv"
    df.to_csv(path, index=False)

    series = {}
    if "sad" in df and df["sad"].notna().any():
        series["SAD alpha (0..255)"] = df["sad"].tolist()
    if "mse" in df and df["mse"].notna().any():
        series["MSE alpha (0..255)"] = df["mse"].tolist()
    series["unknown fraction"] = df["unknown_frac"].tolist()
    series["waktu matting (s)"] = df["t_matting_s"].tolist()
    for m in config.METHODS:
        col = f"psnr_{m}"
        if col in df and pd.to_numeric(df[col], errors="coerce").notna().any():
            series[f"PSNR {config.METHOD_LABEL[m]}"] = pd.to_numeric(df[col], errors="coerce").tolist()
    figures.plot_ablation(
        df["band"].tolist(),
        series,
        config.OUT_FIG / f"ablation_band_{pair.name}.png",
        xlabel="lebar unknown band trimap (px)",
        suptitle=f"Ablation band trimap - {pair.name}",
    )
    return df


def ablation_feather(
    result: dict,
    values: Sequence[float] = (0.0, 1.0, 2.0, 4.0, 8.0),
) -> pd.DataFrame:
    """Ablation sigma feathering pada hasil matting yang sudah ada (tanpa re-matting)."""
    from scipy.ndimage import sobel

    bg, alpha_c, fg_h = result["bg"], result["alpha_canvas"], result["fg_harm"]
    ref = result["reference"]
    rows = []
    for s in values:
        a = blending.feather_alpha(alpha_c, s)
        img = blending.alpha_composite(fg_h, a, bg)
        edge = float(np.mean(np.hypot(sobel(a, 0), sobel(a, 1))[alpha_c > 0.01])) if (alpha_c > 0.01).any() else float("nan")
        row = {"feather_sigma": float(s), "edge_sharpness": edge}
        if ref is not None:
            row["psnr"] = metrics.psnr(img, ref)
            row["ssim"] = metrics.ssim(img, ref)
            row["psnr_mask"] = metrics.psnr(img, ref, region=alpha_c > 0.5)
            row["ssim_mask"] = metrics.ssim(img, ref, region=alpha_c > 0.5)
        rows.append(row)

    df = pd.DataFrame(rows)
    path = config.OUT_TAB / f"ablation_feather_{result['pair']}.csv"
    df.to_csv(path, index=False)
    series = {"edge sharpness": df["edge_sharpness"].tolist()}
    for col, label in (("psnr", "PSNR"), ("ssim", "SSIM")):
        if col in df and df[col].notna().any():
            series[label] = df[col].tolist()
    figures.plot_ablation(
        df["feather_sigma"].tolist(),
        series,
        config.OUT_FIG / f"ablation_feather_{result['pair']}.png",
        xlabel="sigma feathering (px)",
        suptitle=f"Ablation feathering - {result['pair']}",
    )
    return df


def ablation_harmonize(result: dict, values: Sequence[float] = (0.0, 0.25, 0.5, 0.75, 1.0)) -> pd.DataFrame:
    """Ablation kekuatan harmonization Lab."""
    bg, alpha_c, fg_c = result["bg"], result["alpha_canvas"], result["fg_canvas"]
    region = result["bg_region"]
    ref = result["reference"]
    a = blending.feather_alpha(alpha_c, result["row"]["feather"])
    rows = []
    for s in values:
        fg_h, rep = harmonize.match_lab_stats(fg_c, alpha_c, bg, region, strength=float(s))
        img = blending.alpha_composite(fg_h, a, bg)
        row = {
            "harmonize_strength": float(s),
            "dmean_total": float(np.abs(rep.mu_fg_after - rep.mu_bg).sum()),
            "dstd_total": float(np.abs(rep.sd_fg_after - rep.sd_bg).sum()),
        }
        if ref is not None:
            row["psnr"] = metrics.psnr(img, ref)
            row["ssim"] = metrics.ssim(img, ref)
        rows.append(row)

    df = pd.DataFrame(rows)
    path = config.OUT_TAB / f"ablation_harmonize_{result['pair']}.csv"
    df.to_csv(path, index=False)
    series = {
        "selisih mean Lab (FG vs BG)": df["dmean_total"].tolist(),
        "selisih std Lab (FG vs BG)": df["dstd_total"].tolist(),
    }
    for col, label in (("psnr", "PSNR vs referensi"), ("ssim", "SSIM vs referensi")):
        if col in df and df[col].notna().any():
            series[label] = df[col].tolist()
    figures.plot_ablation(
        df["harmonize_strength"].tolist(),
        series,
        config.OUT_FIG / f"ablation_harmonize_{result['pair']}.png",
        xlabel="kekuatan harmonization (0..1)",
        suptitle=f"Ablation harmonization Lab - {result['pair']}",
    )
    return df


def run_ablations(results: Sequence[dict], pairs: Sequence[pipeline.Pair], max_side: int) -> None:
    if not results:
        return
    # Hasil yang array besarnya masih disimpan (lihat run_experiments) dipakai
    # untuk ablation band + feather + harmonize. Kalau tidak ada (mis. pasangan
    # pertama gagal), ablasi dilewati daripada error KeyError.
    targets = [r for r in results if "bg" in r and "fg_harm" in r]
    if not targets:
        print("[ablation] dilewati: array hasil tidak tersedia")
        return
    pair_by_name = {p.name: p for p in pairs}
    for res in targets:
        pair = pair_by_name.get(res["pair"])
        if pair is None:
            continue
        ablation_band(pair, max_side=max_side)
        ablation_feather(res)
        ablation_harmonize(res)
    print("[ablation] selesai (lihat outputs/tables dan outputs/figures)")


# ------------------------------------------------------------------ audit ---
def audit_data() -> Optional[pd.DataFrame]:
    tagged = [(f, "raw") for f in list_files(config.RAW)]
    tagged += [(f, "frame pendamping") for f in list_files(config.FRAMES)]
    if not tagged:
        utils.ensure_output_dirs()
        msg = [
            "# Audit Data Personal",
            "",
            "**`data/raw/` dan `data/frame pendamping/` masih kosong.**",
            "",
            "Isi minimal 10 foto objek + 1 frame NRP per foto (EXIF utuh), lalu",
            "jalankan `python run_all.py` lagi. Panduan lengkap: `data/README.md`.",
            "",
            "Audit ini akan melaporkan: jumlah file, lebar/tinggi, ada/tidak EXIF,",
            "tanggal pengambilan, dan merek/model kamera per file.",
        ]
        (config.OUT_TAB / "data_audit.md").write_text("\n".join(msg), encoding="utf-8")
        print("[audit] data/raw dan data/frame pendamping masih kosong - isi 10 foto + frame NRP sebelum submit.")
        return None
    rows = []
    for f, folder in tagged:
        row = exif_summary(f)
        row["folder"] = folder
        row["is_frame"] = folder == "frame pendamping"
        rows.append(row)
    df = pd.DataFrame(rows)
    df["is_external"] = df["file"].str.startswith("ext_")
    cols = ["file", "folder", "is_frame", "size_bytes", "width", "height",
            "has_exif", "datetime_original", "make", "model", "is_external"]
    df = df[cols + [c for c in df.columns if c not in cols]]
    utils.ensure_output_dirs()
    path = config.OUT_TAB / "data_audit.csv"
    df.to_csv(path, index=False)

    n = len(df)
    n_raw = int((df["folder"] == "raw").sum())
    n_frames = int((df["folder"] == "frame pendamping").sum())
    n_exif = int(df["has_exif"].sum())
    n_ext = int(df["is_external"].sum())
    md = [
        "# Audit Data Personal",
        "",
        f"- File di `data/raw/`: **{n_raw}**",
        f"- File di `data/frame pendamping/`: **{n_frames}**",
        f"- Total file gambar: **{n}** (target minimal 10 foto + 10 frame NRP)",
        f"- File dengan EXIF terbaca: **{n_exif}/{n}**",
        f"- File pembanding `ext_`: **{n_ext}**",
        f"- Foto tanpa EXIF (curiga hasil kompresi chat): **{n - n_exif}**",
        "",
        _md_table(df[["file", "folder", "width", "height", "has_exif", "datetime_original", "make", "model"]]),
    ]
    (config.OUT_TAB / "data_audit.md").write_text("\n".join(md), encoding="utf-8")
    print(f"[audit] {n} file ({n_raw} raw, {n_frames} frame), EXIF {n_exif}/{n} -> {path}")
    return df
