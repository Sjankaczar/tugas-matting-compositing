"""Demo satu citra (dipakai untuk live demo unseen input).

Contoh:
    python run.py --fg data/raw/fg01.jpg --bg data/backgrounds/its.jpg --mask data/masks/fg01.png
    python run.py --fg x.jpg --bg y.jpg --mask m.png --band 15 --feather 4 --harmonize 0.5

Semua parameter yang mungkin diminta dosen saat demo bisa diubah dari CLI:
--band, --feather, --harmonize, --scale, --offset, --matting, --max-side.

Pembanding deep (opsional, di luar pipeline wajib):
    python run.py ... --deep vitmatte
"""

from __future__ import annotations

import argparse
from pathlib import Path

from src import config, deep, metrics, pipeline, utils


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Matting + compositing satu citra (Track M).")
    p.add_argument("--fg", required=True, help="citra foreground (objek)")
    p.add_argument("--bg", required=True, help="citra background target")
    p.add_argument("--mask", help="mask biner foreground (PNG)")
    p.add_argument("--trimap", help="trimap siap pakai (0/128/255). Override --band")
    p.add_argument("--gt-alpha", help="anotasi alpha manual (opsional)")
    p.add_argument("--reference", help="foto acuan objek yang sama di lokasi target")
    p.add_argument("--band", type=int, default=config.DEFAULT_BAND, help="lebar unknown band trimap (px)")
    p.add_argument("--feather", type=float, default=config.DEFAULT_FEATHER, help="sigma feathering alpha (px)")
    p.add_argument("--harmonize", type=float, default=config.DEFAULT_HARMONIZE, help="kekuatan harmonization 0..1")
    p.add_argument("--scale", type=float, default=None, help="skala penempatan (default otomatis)")
    p.add_argument("--offset", type=int, nargs=2, default=None, help="posisi kiri-atas x y (default tengah)")
    p.add_argument("--matting", choices=["cf", "cf_own"], default="cf")
    p.add_argument("--poisson-erode", type=int, default=config.DEFAULT_POISSON_ERODE,
                   help="erosi mask sebelum seamlessClone (px). 0 = tanpa erosi (rawan color bleeding)")
    p.add_argument("--max-side", type=int, default=config.MAX_SIDE)
    p.add_argument("--name", help="nama eksperimen (default: nama file FG)")
    p.add_argument("--out", help="folder output (default outputs/single/<name>)")
    p.add_argument("--no-lpips", action="store_true")
    p.add_argument(
        "--deep",
        choices=deep.CHOICES,
        default="none",
        help="pembanding alpha deep (ext_) di luar ablation; default mati",
    )
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    utils.set_seed()
    utils.ensure_output_dirs()

    fg = Path(args.fg).resolve()
    bg = Path(args.bg).resolve()
    name = args.name or fg.stem
    out = Path(args.out).resolve() if args.out else config.OUTPUTS / "single" / name

    pair = pipeline.Pair(
        name=name,
        fg=str(fg),
        bg=str(bg),
        mask=str(Path(args.mask).resolve()) if args.mask else None,
        trimap=str(Path(args.trimap).resolve()) if args.trimap else None,
        gt_alpha=str(Path(args.gt_alpha).resolve()) if args.gt_alpha else None,
        reference=str(Path(args.reference).resolve()) if args.reference else None,
        band=args.band,
        feather=args.feather,
        harmonize=args.harmonize,
        scale=args.scale,
        offset=tuple(args.offset) if args.offset else None,
        matting=args.matting,
        poisson_erode=args.poisson_erode,
    )
    lp = None if args.no_lpips else metrics.LPIPSMetric()

    deep_matting = None
    deep_label, deep_model_id = "deep", ""
    if args.deep != "none":
        try:
            deep_matting = deep.ViTMatteMatting(args.deep).load()
        except deep.DeepUnavailable as exc:
            print(f"[warn] pembanding deep dilewati: {exc}")
        else:
            deep_label, deep_model_id = deep_matting.label, deep_matting.model_id
            print(f"Pembanding: {deep_matting.describe()} (alpha saja, di luar ablation)")

    res = pipeline.run_pair(
        pair,
        max_side=args.max_side,
        lpips_metric=lp,
        save=True,
        out_dir=out,
        deep_matting=deep_matting,
        deep_label=deep_label,
        deep_model_id=deep_model_id,
    )

    print("\n=== Hasil ===")
    print(f"output      : {out}")
    print(f"trimap      : {res['row']['trimap_source']} | unknown {res['row']['unknown_frac']:.1%} piksel")
    print(f"penempatan  : skala {res['placement']['scale_requested']:.3f}, "
          f"area {res['placement']['area_frac']:.1%} kanvas")
    for key in config.METHODS:
        row = res["row"]
        psnr = row.get(f"psnr_{key}")
        ssim = row.get(f"ssim_{key}")
        if psnr is None:
            continue
        lp_v = row.get(f"lpips_{key}")
        lp_s = f", LPIPS {lp_v:.4f}" if isinstance(lp_v, float) else ""
        print(f"{config.METHOD_LABEL[key]:<24} PSNR {psnr:6.2f} dB, SSIM {ssim:.4f}{lp_s}")
    if all(res["row"].get(f"psnr_{key}") is None for key in config.METHODS):
        print("metrik      : tidak dihitung (tidak ada --reference; ini normal untuk input baru)")
    if res["alpha_row"].get("sad") is not None:
        print(f"alpha       : SAD {res['alpha_row']['sad']:.1f}, MSE {res['alpha_row']['mse']:.2f} "
              f"pada {res['alpha_row']['pixels']:.0f} piksel unknown")
    deep_row = res.get("deep_row")
    if deep_row:
        if deep_row.get("error"):
            print(f"pembanding  : gagal ({deep_row['error']})")
        elif deep_row.get("sad_deep") is not None:
            print(f"pembanding  : {deep_label} SAD {deep_row['sad_deep']:.1f}, "
                  f"MSE {deep_row['mse_deep']:.2f} vs closed-form "
                  f"SAD {deep_row['sad_cf']:.1f} (pemenang: {deep_row['winner']})")
        print(f"alpha banding: {out / 'alpha_compare.png'}")
    print("\nWaktu per tahap (detik):")
    for k, v in res["timers"].items():
        print(f"  {k:<14} {v:6.3f}")
    print(f"\nBuka: {out / 'grid.png'} dan {out / 'zoom.png'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
