"""Konfigurasi global: lokasi folder, random seed, dan default parameter.

Semua path dihitung relatif terhadap root repo supaya `python run_all.py`
bisa dijalankan dari direktori mana pun tanpa hardcode path absolut.
"""

from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# --- data -----------------------------------------------------------------
DATA = ROOT / "data"
RAW = DATA / "raw"                 # 10 foto asli (EXIF utuh)
FRAMES = DATA / "frame pendamping" # foto frame NRP; audit memindai RAW + FRAMES
MASKS = DATA / "masks"             # mask biner foreground
TRIMAPS = DATA / "trimaps"         # trimap buatan sendiri (0 / 0.5 / 1)
GT_ALPHA = DATA / "gt_alpha"       # anotasi alpha manual (crop 200x200)
BACKGROUNDS = DATA / "backgrounds" # background target
SURVEY = DATA / "survey"           # respons penilaian responden (grid lama)
SURVEY_CARDS = DATA / "survey_cards"  # kartu soal gaya "Input + Option A/B/C"

PAIRS_CSV = DATA / "pairs.csv"     # manifest wajib: daftar pasangan FG/BG

# --- output ---------------------------------------------------------------
OUTPUTS = ROOT / "outputs"
OUT_FIG = OUTPUTS / "figures"
OUT_TAB = OUTPUTS / "tables"
OUT_CMP = OUTPUTS / "composites"
OUT_ALPHA = OUTPUTS / "alpha"

# --- reproducibility ------------------------------------------------------
SEED = 2026

# Batas resolusi sisi terpanjang saat memproses. Closed-form matting
# menyelesaikan sistem linear seukuran jumlah piksel; 1200 px masih nyaman
# di CPU dan cukup untuk evaluasi. Ubah lewat CLI (--max-side).
MAX_SIDE = 1200

# Default parameter pipeline (bisa diubah dari CLI saat demo).
DEFAULT_BAND = 7          # lebar unknown band trimap (piksel)
DEFAULT_FEATHER = 2.0     # sigma feathering alpha (piksel)
DEFAULT_HARMONIZE = 0.5   # kekuatan harmonization Lab (0..1); 1.0 = pencocokan penuh
DEFAULT_SCALE = None      # None = otomatis (foreground ~50% tinggi kanvas)
DEFAULT_POISSON_ERODE = 2 # erosi mask sebelum seamlessClone (piksel)
DEFAULT_SEAM_BAND = 1.0   # lebar pita crossfade seam Poisson varian perbaikan (piksel)
DEFAULT_SEAM_SIGMA = 5.0  # sigma penghalusan background di sekitar objek (piksel)

# Urutan varian compositing yang selalu dihasilkan run_all.
# Label ini dipakai di tabel dan grid gambar.
METHODS = (
    "feather",            # baseline: alpha blending + feathering, tanpa harmonization
    "feather_harm",       # baseline + harmonization Lab
    "poisson",            # metode wajib D2=2: MIXED_CLONE tanpa harmonization
    "poisson_harm",       # MIXED_CLONE + harmonization (metode wajib lengkap)
    "poisson_normal_harm",# pembanding: NORMAL_CLONE + harmonization
    "poisson_dc_harm",    # usulan perbaikan: MIXED_CLONE + harmonization + koreksi DC
)

METHOD_LABEL = {
    "feather": "Alpha+feather",
    "feather_harm": "Alpha+feather+harmonize",
    "poisson": "Poisson MIXED",
    "poisson_harm": "Poisson MIXED+harmonize",
    "poisson_normal_harm": "Poisson NORMAL+harm",
    "poisson_dc_harm": "Poisson MIXED+harm+seam",
}
