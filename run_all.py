"""Reproduksi seluruh tabel dan gambar dari data/pairs.csv.

    python run_all.py                # semua pasangan di data/pairs.csv
    python run_all.py --quick        # hanya pasangan pertama (uji cepat)
    python run_all.py --no-ablation  # lewati ablation (lebih cepat)
    python run_all.py --deep vitmatte  # + pembanding alpha deep (opsional, ext_)

Output:
    outputs/pairs/<nama>/grid.png, zoom.png, alpha.png, composite_*.png
    outputs/pairs/<nama>/alpha_deep.png, alpha_compare.png  (hanya dengan --deep)
    outputs/tables/metrics_per_pair.csv, alpha_accuracy.csv, lab_stats.csv,
                   metrics_summary.csv/.md, timing.csv, ablation_*.csv,
                   deep_comparison.csv (hanya dengan --deep), data_audit.csv/.md
    outputs/figures/ablation_*.png
"""

from __future__ import annotations

import argparse
from pathlib import Path

from src import config, deep, experiment, metrics, utils


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Reproduksi semua hasil Tugas CPMK 4.")
    ap.add_argument("--pairs", help="manifest CSV (default data/pairs.csv)")
    ap.add_argument("--max-side", type=int, default=config.MAX_SIDE)
    ap.add_argument("--quick", action="store_true", help="hanya pasangan pertama")
    ap.add_argument("--no-lpips", action="store_true")
    ap.add_argument("--no-ablation", action="store_true")
    ap.add_argument(
        "--deep",
        choices=deep.CHOICES,
        default="none",
        help="pembanding alpha deep (ext_) di luar ablation; default mati",
    )
    args = ap.parse_args(argv)

    utils.set_seed()

    try:
        pairs = experiment.load_pairs(args.pairs)
    except FileNotFoundError as exc:
        print(f"\n{exc}")
        return 1
    utils.ensure_output_dirs()

    deep_matting = None
    deep_label = "deep"
    deep_model_id = ""
    if args.deep != "none":
        # Jangan memuat model sebelum loop: pipeline memuatnya malas (lazy)
        # setelah closed-form matting pasangan pertama, supaya RAM untuk
        # pymatting tidak berebut dengan bobot model.
        deep_matting = deep.ViTMatteMatting(args.deep)
        deep_label = deep_matting.label
        deep_model_id = deep_matting.model_id
        print(f"Pembanding: {deep_label} ({deep_model_id}) dimuat saat dipakai (alpha saja, di luar ablation)")

    print(f"Manifest  : {args.pairs or config.PAIRS_CSV}")
    print(f"Pasangan  : {len(pairs)}")
    print(f"Seed      : {config.SEED}")
    print(f"Perangkat : {metrics.device_info()}")
    print()

    results = experiment.run_experiments(
        pairs,
        max_side=args.max_side,
        quick=args.quick,
        use_lpips=not args.no_lpips,
        deep_matting=deep_matting,
        deep_label=deep_label,
        deep_model_id=deep_model_id,
    )
    if not results:
        print("\nTidak ada hasil. Periksa manifest dan file citra.")
        return 1

    experiment.write_tables(results)

    if deep_matting is not None:
        # Lepas model deep (GPU + RAM host) sebelum ablation yang butuh memori
        # besar untuk solver closed-form.
        deep_matting = None
        import gc

        gc.collect()
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass

    if not args.no_ablation:
        print()
        experiment.run_ablations(results, pairs, max_side=args.max_side)

    experiment.audit_data()

    if deep_matting is not None:
        print("\nPembanding deep: outputs/tables/deep_comparison.csv")
    print("\nSelesai. Lihat outputs/tables/metrics_summary.md")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
