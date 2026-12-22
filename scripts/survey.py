"""Alat bantu penilaian subjektif >=5 responden.

Alur:
  1) python scripts/survey.py make --n 5
     -> membuat data/survey/votes.csv (template kosong) dan
        data/survey/<pair>__r<k>.png (3 panel tanpa label metode),
        ditambah data/survey/labels.json (kunci jawaban, JANGAN ditunjukkan).
  1b) python scripts/survey.py cards --n 5
     -> gaya kartu soal: satu soal = satu gambar/pasangan (berbeda), berisi
        Input (Area Hilang / Mask) + Option A/B/C, judul "Soal n".
        Urutan opsi diacak sekali per soal (seeded). Hasil di data/survey_cards/
        beserta labels.json + votes.csv.
  2) Tunjukkan gambar ke responden, isi votes.csv dengan huruf pilihan
     (A/B/C) pada kolom `choice`.
  3) python scripts/survey.py tally [--dir data/survey_cards]
     -> tally.csv + tally.md (jumlah suara per metode).

Catatan: gunakan 3 metode yang dibandingkan di laporan (default:
Alpha+feather, Alpha+feather+harmonize, Poisson MIXED+harmonize).
"""

from __future__ import annotations

import argparse
import json
import random
import re
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import blending, config, experiment  # noqa: E402
from src.figures import save_grid  # noqa: E402
from src.utils import read_mask, read_rgb  # noqa: E402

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


def _card_id(pair) -> str:
    """ID soal dari nama file background, mis. IMG_20261221_112350_266 -> 20261221_112350."""
    stem = Path(pair.bg).stem
    m = re.search(r"(\d{8})_(\d{6})", stem)
    return f"{m.group(1)}_{m.group(2)}" if m else stem


def _input_panel(pair, hole: str = "alpha") -> np.ndarray:
    """Background target dengan area objek dikosongkan (putih).

    hole="alpha" -> mengikuti bentuk mask objek (area yang benar-benar diisi),
    hole="bbox"  -> persegi bounding box, mirip contoh kartu soal teman.
    """
    bg = read_rgb(pair.bg_path, max_side=config.MAX_SIDE)
    if not pair.mask:
        return bg
    mask_path = config.ROOT / pair.mask
    if not mask_path.exists():
        return bg

    mask = read_mask(mask_path, max_side=config.MAX_SIDE)
    if mask.shape != bg.shape[:2]:
        import cv2

        mask = (
            cv2.resize(
                mask.astype(np.uint8),
                (bg.shape[1], bg.shape[0]),
                interpolation=cv2.INTER_NEAREST,
            )
            > 0
        )
    dummy = np.zeros((mask.shape[0], mask.shape[1], 3), dtype=np.float32)
    _, alpha_canvas, info = blending.place_on_canvas(
        dummy,
        mask.astype(np.float32),
        bg.shape[:2],
        scale=pair.scale,
        offset=pair.offset,
    )

    img = bg.copy()
    if hole == "bbox":
        x0, y0, x1, y1 = info["bbox"]
        img[y0:y1, x0:x1] = 1.0
    else:
        img[alpha_canvas > 0.01] = 1.0
    return img


def _render_card(
    path: Path,
    question_no: int,
    panels: list[tuple[str, np.ndarray]],
) -> None:
    """Satu kartu soal: Input + Option A/B/C, judul dan caption tebal."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, len(panels), figsize=(4.0 * len(panels), 4.8), dpi=150)
    fig.patch.set_facecolor("white")
    axes = np.atleast_1d(axes)
    for ax, (label, img) in zip(axes, panels):
        ax.imshow(np.clip(np.asarray(img, dtype=np.float32), 0.0, 1.0))
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_visible(False)
        ax.text(
            0.5,
            -0.035,
            label,
            transform=ax.transAxes,
            ha="center",
            va="top",
            fontsize=11,
            fontweight="bold",
            linespacing=1.2,
        )
    fig.suptitle(
        f"Soal {question_no} — Pilih hasil paling realistis (Option A / B / C)",
        fontsize=14,
        fontweight="bold",
        y=0.98,
    )
    fig.subplots_adjust(left=0.01, right=0.99, top=0.90, bottom=0.14, wspace=0.04)
    fig.savefig(path, dpi=150, facecolor="white")
    plt.close(fig)


def cards(
    n_respondents: int,
    seed: int,
    methods: tuple[str, ...],
    out_dir: Path,
    hole: str = "alpha",
) -> int:
    """Buat kartu soal gaya Input + Option A/B/C.

    Satu soal = satu pasangan/gambar (berbeda). Urutan opsi A/B/C diacak sekali
    per soal (seeded) agar memenuhi ketentuan urutan acak, tapi gambar soal
    tidak diduplikasi per responden.
    """
    try:
        pairs = experiment.load_pairs()
    except (FileNotFoundError, ValueError) as exc:
        print(f"[survey] {exc}")
        return 1

    usable = []
    for pair in pairs:
        d = config.OUTPUTS / "pairs" / pair.name
        missing = [m for m in methods if not (d / f"composite_{m}.png").exists()]
        if missing:
            print(f"[survey] lewati {pair.name}: composite {missing} belum ada")
            continue
        usable.append(pair)
    if not usable:
        print("[survey] Tidak ada hasil compositing. Jalankan `python run_all.py` dulu.")
        return 1

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    # Bersihkan kartu soal lama agar tidak tercampur.
    for old in out_dir.glob("soal*.png"):
        old.unlink()
    for old in out_dir.glob("*__r*.png"):
        old.unlink()

    rng = random.Random(seed)
    labels: dict[str, dict[str, str]] = {}
    rows = []

    for qi, pair in enumerate(usable, start=1):
        order = list(methods)
        rng.shuffle(order)
        mapping = {LABELS[i]: order[i] for i in range(len(order))}
        labels[pair.name] = mapping

        panels: list[tuple[str, np.ndarray]] = [
            ("Input\n(Area Hilang / Mask)", _input_panel(pair, hole=hole))
        ]
        d = config.OUTPUTS / "pairs" / pair.name
        for lab in LABELS:
            img = read_rgb(d / f"composite_{mapping[lab]}.png")
            panels.append((f"Option {lab}\n(Hasil Metode {LABELS.index(lab) + 1})", img))

        out_name = f"soal{qi}_{pair.name}.png"
        _render_card(out_dir / out_name, qi, panels)

        for k in range(1, n_respondents + 1):
            rows.append(
                {
                    "respondent": f"r{k:02d}",
                    "pair": pair.name,
                    "question": qi,
                    "image": out_name,
                    "choice": "",
                    "comment": "",
                }
            )

    pd.DataFrame(rows).to_csv(out_dir / "votes.csv", index=False)
    (out_dir / "labels.json").write_text(json.dumps(labels, indent=2), encoding="utf-8")
    print(f"[survey] {len(usable)} kartu soal (gambar berbeda, urutan opsi diacak) -> {out_dir}")
    print(f"[survey] Template votes: {len(rows)} baris ({n_respondents} responden x {len(usable)} soal)")
    print(
        "[survey] Isi kolom `choice` (A/B/C) di votes.csv, lalu: "
        f"python scripts/survey.py tally --dir \"{out_dir}\""
    )
    return 0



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


def tally(directory: Path | None = None) -> int:
    base = Path(directory) if directory else config.SURVEY
    votes_path = base / "votes.csv"
    labels_path = base / "labels.json"
    if not votes_path.exists() or not labels_path.exists():
        print(f"Belum ada votes.csv / labels.json di {base}. Jalankan `make`/`cards` dulu.")
        return 1

    votes = pd.read_csv(votes_path, dtype=str, keep_default_na=False)
    labels = json.loads(labels_path.read_text(encoding="utf-8"))

    records = []
    for _, row in votes.iterrows():
        choice = str(row["choice"]).strip().upper()
        if choice not in LABELS:
            continue
        pair = str(row.get("pair", ""))
        respondent = str(row.get("respondent", ""))
        # Format baru: 1 mapping per soal/pair. Format lama: per pair__respondent.
        mapping = labels.get(pair) or labels.get(f"{pair}__{respondent}")
        if not mapping or choice not in mapping:
            continue
        records.append({"respondent": respondent, "pair": pair, "method": mapping[choice]})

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

    (base / "tally.md").write_text("\n".join(md), encoding="utf-8")
    per_pair.reset_index().to_csv(base / "tally.csv", index=False)
    print("\n".join(md))
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Survei responden (urutan diacak).")
    sub = ap.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("make")
    m.add_argument("--n", type=int, default=5, help="jumlah responden")
    m.add_argument("--seed", type=int, default=config.SEED)
    m.add_argument("--methods", nargs="+", default=list(DEFAULT_METHODS))

    c = sub.add_parser("cards", help="kartu soal Input + Option A/B/C (1 gambar per soal)")
    c.add_argument("--n", type=int, default=5, help="jumlah responden untuk template votes.csv")
    c.add_argument("--seed", type=int, default=config.SEED)
    c.add_argument("--methods", nargs="+", default=list(DEFAULT_METHODS))
    c.add_argument(
        "--out",
        type=Path,
        default=config.SURVEY_CARDS,
        help="folder keluaran (default: data/survey_cards)",
    )
    c.add_argument(
        "--hole",
        choices=("alpha", "bbox"),
        default="alpha",
        help="bentuk area kosong di panel Input (default: alpha/mask objek)",
    )

    t = sub.add_parser("tally")
    t.add_argument("--dir", type=Path, default=None, help="folder votes.csv/labels.json")
    args = ap.parse_args(argv)

    if args.cmd == "make":
        return make(args.n, args.seed, tuple(args.methods))
    if args.cmd == "cards":
        return cards(args.n, args.seed, tuple(args.methods), args.out, args.hole)
    return tally(args.dir)


if __name__ == "__main__":
    raise SystemExit(main())
