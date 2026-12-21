"""Alat bantu penilaian subjektif ≥5 responden dengan urutan diacak.

Alur:
  1) python scripts/survey.py make --n 5
     -> membuat data/survey/votes.csv (template kosong) dan
        data/survey/<pair>__r<k>.png (3 panel tanpa label metode),
        ditambah data/survey/labels.json (kunci jawaban, JANGAN ditunjukkan).
  2) Tunjukkan gambar ke responden, isi votes.csv dengan huruf pilihan
     (A/B/C) pada kolom `choice`.
  3) python scripts/survey.py tally
     -> data/survey/tally.csv + data/survey/tally.md (jumlah suara per metode).

Catatan: gunakan 3 metode yang dibandingkan di laporan (default:
Alpha+feather, Alpha+feather+harmonize, Poisson MIXED+harmonize).
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import config  # noqa: E402
from src.figures import save_grid  # noqa: E402
from src.utils import read_rgb  # noqa: E402

DEFAULT_METHODS = ("feather", "feather_harm", "poisson_harm")
LABELS = ("A", "B", "C")


def _result_dirs() -> list[Path]:
    roots = [config.OUTPUTS / "pairs", config.OUTPUTS / "single"]
    found: list[Path] = []
    for root in roots:
        if not root.exists():
            continue
        for d in sorted(root.iterdir()):
            if d.is_dir() and (d / "composite_feather.png").exists():
                found.append(d)
    return found


def make(n_respondents: int, seed: int, methods: tuple[str, ...]) -> int:
    dirs = _result_dirs()
    if not dirs:
        print("Tidak ada hasil compositing. Jalankan `python run_all.py` dulu.")
        return 1

    survey = config.SURVEY
    survey.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)
    labels: dict[str, dict[str, str]] = {}
    rows = []

    for k in range(1, n_respondents + 1):
        rid = f"r{k:02d}"
        for d in dirs:
            pair = d.name
            order = list(methods)
            rng.shuffle(order)
            mapping = {LABELS[i]: order[i] for i in range(len(order))}
            labels[f"{pair}__{rid}"] = mapping

            items = []
            for lab in LABELS:
                img = read_rgb(d / f"composite_{mapping[lab]}.png")
                items.append((lab, img))
            save_grid(items, survey / f"{pair}__{rid}.png", ncols=3,
                      suptitle=f"Pasangan: {pair} - pilih yang paling realistis", cell=4.2)

            rows.append({"respondent": rid, "pair": pair, "choice": "", "comment": ""})

    pd.DataFrame(rows).to_csv(survey / "votes.csv", index=False)
    (survey / "labels.json").write_text(json.dumps(labels, indent=2), encoding="utf-8")
    print(f"[survey] {len(rows)} lembar penilaian -> {survey}")
    print("[survey] Isi kolom `choice` (A/B/C) di votes.csv, lalu: python scripts/survey.py tally")
    return 0


def tally() -> int:
    votes_path = config.SURVEY / "votes.csv"
    labels_path = config.SURVEY / "labels.json"
    if not votes_path.exists() or not labels_path.exists():
        print("Belum ada votes.csv / labels.json. Jalankan `python scripts/survey.py make` dulu.")
        return 1

    votes = pd.read_csv(votes_path, dtype=str, keep_default_na=False)
    labels = json.loads(labels_path.read_text(encoding="utf-8"))

    records = []
    for _, row in votes.iterrows():
        choice = str(row["choice"]).strip().upper()
        if choice not in LABELS:
            continue
        key = f"{row['pair']}__{row['respondent']}"
        mapping = labels.get(key)
        if not mapping or choice not in mapping:
            continue
        records.append({"respondent": row["respondent"], "pair": row["pair"], "method": mapping[choice]})

    if not records:
        print("Belum ada suara valid di votes.csv (kolom choice kosong?).")
        return 1

    df = pd.DataFrame(records)
    all_methods = sorted({m for mapping in labels.values() for m in mapping.values()})
    per_pair = df.pivot_table(index="pair", columns="method", aggfunc="size", fill_value=0)
    per_pair = per_pair.reindex(columns=all_methods, fill_value=0)
    overall = df["method"].value_counts().reindex(all_methods, fill_value=0)
    total = int(overall.sum())

    md = ["# Hasil Penilaian Responden", "", f"Total suara: **{total}** "
          f"({df['respondent'].nunique()} responden, {df['pair'].nunique()} pasangan)", ""]
    md.append("## Total suara")
    md.append("")
    md.append("| metode | suara | persen |")
    md.append("|---|---|---|")
    for method, count in overall.items():
        md.append(f"| {method} | {count} | {100.0 * count / total:.1f}% |")
    md.append("")
    md.append("## Per pasangan")
    md.append("")
    md.append(per_pair.to_markdown())

    (config.SURVEY / "tally.md").write_text("\n".join(md), encoding="utf-8")
    per_pair.reset_index().to_csv(config.SURVEY / "tally.csv", index=False)
    print("\n".join(md))
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Survei responden (urutan diacak).")
    sub = ap.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("make")
    m.add_argument("--n", type=int, default=5, help="jumlah responden")
    m.add_argument("--seed", type=int, default=config.SEED)
    m.add_argument("--methods", nargs="+", default=list(DEFAULT_METHODS))
    sub.add_parser("tally")
    args = ap.parse_args(argv)

    if args.cmd == "make":
        return make(args.n, args.seed, tuple(args.methods))
    return tally()


if __name__ == "__main__":
    raise SystemExit(main())
