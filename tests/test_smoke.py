"""Smoke test pipeline (jalankan: pytest -q).

Semua citra uji dibangkitkan di memori oleh fixture di bawah ini. Tidak ada
file data yang dibaca dari `data/`, jadi tes berjalan tanpa foto asli dan
tanpa bergantung pada data tugas.
"""

from __future__ import annotations

import numpy as np
import pytest

from src import blending, config, harmonize, matting, metrics, pipeline, trimap as trimap_mod
from src.utils import write_gray, write_rgb

SIZE = 96


def _make_scene(seed: int = 0, size: int = SIZE):
    """Citra uji sintetis di memori untuk memverifikasi kode.

    Objek = piringan bertepi halus di atas layar hijau; background target
    berwarna gelap. Hanya dipakai untuk mengecek kebenaran implementasi.
    """
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:size, 0:size]
    center = (size - 1) / 2.0
    radius = np.sqrt((xx - center) ** 2 + (yy - center) ** 2)
    alpha = np.clip((size * 0.30 - radius) / 4.0, 0.0, 1.0).astype(np.float32)

    obj = np.stack(
        [
            0.75 + 0.10 * np.sin(xx / 6.0),
            0.25 + 0.10 * np.cos(yy / 5.0),
            0.20 + 0.10 * np.sin((xx + yy) / 7.0),
        ],
        axis=-1,
    )
    obj = np.clip(obj, 0.0, 1.0).astype(np.float32)
    green = np.array([0.10, 0.80, 0.25], np.float32)
    fg = alpha[..., None] * obj + (1.0 - alpha[..., None]) * green

    bg = np.stack(
        [
            0.10 + 0.25 * (xx / size),
            0.12 + 0.20 * (yy / size),
            0.30 + 0.25 * (xx / size),
        ],
        axis=-1,
    ).astype(np.float32)
    bg = np.clip(bg + rng.normal(0.0, 0.01, bg.shape), 0.0, 1.0).astype(np.float32)

    mask = alpha > 0.5
    return fg.astype(np.float32), mask, alpha, bg


@pytest.fixture(scope="module")
def scene():
    return _make_scene()


def test_trimap_three_levels(scene):
    _, mask, _, _ = scene
    tri = trimap_mod.trimap_from_mask(mask, band=7)
    assert tri.shape == mask.shape
    assert set(np.unique(tri)).issubset({0.0, 0.5, 1.0})
    stats = trimap_mod.trimap_stats(tri)
    assert stats["has_unknown"]
    assert stats["fg_frac"] > 0.05


def test_trimap_from_mask_handles_thin_object():
    mask = np.zeros((40, 40), bool)
    mask[18:22, 5:35] = True  # objek tipis (4 px)
    tri = trimap_mod.trimap_from_mask(mask, band=6)
    assert tri.max() == 1.0  # tetap ada FG core
    assert (tri == 0.5).any()


def test_alpha_in_range_and_close_to_gt(scene):
    fg, mask, gt, _ = scene
    tri = trimap_mod.trimap_from_mask(mask, band=8)
    alpha = matting.estimate_alpha(fg, tri, method="cf")
    assert alpha.shape == tri.shape
    assert alpha.min() >= 0.0 and alpha.max() <= 1.0
    region = trimap_mod.unknown_region(tri)
    mae = float(np.mean(np.abs(alpha - gt)[region]))
    assert mae < 0.10, f"MAE alpha terlalu besar: {mae:.3f}"


def test_closed_form_own_matches_pymatting(scene):
    fg, mask, _, _ = scene
    tri = trimap_mod.trimap_from_mask(mask, band=6)
    a_ref = matting.estimate_alpha(fg, tri, method="cf")
    a_own = matting.estimate_alpha(fg, tri, method="cf_own")
    diff = float(np.mean(np.abs(a_ref - a_own)))
    assert diff < 0.05, f"implementasi sendiri menyimpang: {diff:.4f}"


def test_alpha_composite_identity():
    fg = np.random.rand(32, 32, 3).astype(np.float32)
    bg = np.random.rand(32, 32, 3).astype(np.float32)
    one = np.ones((32, 32), np.float32)
    zero = np.zeros((32, 32), np.float32)
    assert np.allclose(blending.alpha_composite(fg, one, bg), fg, atol=1e-6)
    assert np.allclose(blending.alpha_composite(fg, zero, bg), bg, atol=1e-6)


def test_feather_blurs_but_keeps_range():
    a = np.zeros((64, 64), np.float32)
    a[20:44, 20:44] = 1.0
    soft = blending.feather_alpha(a, 3.0)
    assert soft.min() >= 0 and soft.max() <= 1
    assert (soft > 0).sum() > (a > 0).sum()  # tepi melebar


@pytest.fixture(scope="module")
def placed(scene):
    fg, mask, _, bg = scene
    tri = trimap_mod.trimap_from_mask(mask, band=8)
    alpha = matting.estimate_alpha(fg, tri)
    fg_c, a_c, _ = blending.place_on_canvas(fg, alpha, bg.shape[:2])
    return fg_c, a_c, bg, tri


def test_harmonize_reduces_lab_gap(placed):
    fg_c, a_c, bg, _ = placed
    region = a_c <= 0.01
    fg_h, rep = harmonize.match_lab_stats(fg_c, a_c, bg, region, strength=1.0)
    before = float(np.abs(rep.mu_fg_before - rep.mu_bg).sum())
    after = float(np.abs(rep.mu_fg_after - rep.mu_bg).sum())
    assert after < before
    assert fg_h.shape == fg_c.shape


def test_poisson_runs(placed):
    fg_c, a_c, bg, _ = placed
    out = blending.poisson_blend(fg_c, a_c, bg, mode="mixed")
    assert out.shape == bg.shape
    assert out.min() >= 0 and out.max() <= 1
    assert not np.allclose(out, bg)


def test_poisson_dc_restores_mean_color(placed):
    fg_c, a_c, bg, _ = placed

    plain = blending.poisson_blend(fg_c, a_c, bg, mode="mixed")
    fixed = blending.poisson_blend(fg_c, a_c, bg, mode="mixed", dc_fix=True)
    base = blending.alpha_composite(fg_c, blending.feather_alpha(a_c, 2.0), bg)

    core = a_c > 0.9
    err_plain = float(np.abs(plain[core] - base[core]).mean())
    err_fixed = float(np.abs(fixed[core] - base[core]).mean())
    assert err_fixed < err_plain, "koreksi DC harus mendekatkan warna objek ke aslinya"

    # Di luar mask, hasil Poisson praktis sama dengan background.
    # Toleransi diberikan karena seamlessClone bekerja di 8-bit (galat kuantisasi
    # ~1/255) dan solver menulis ulang piksel di sekitar bounding box mask.
    outside = a_c <= 0.0
    diff = np.abs(fixed[outside] - bg[outside])
    assert float(diff.mean()) < 4e-3
    assert float(np.percentile(diff, 99)) < 1.2e-2


def test_poisson_normal_mode_runs(placed):
    fg_c, a_c, bg, _ = placed
    out = blending.poisson_blend(fg_c, a_c, bg, mode="normal")
    assert out.shape == bg.shape
    assert out.min() >= 0 and out.max() <= 1


def test_metrics_finite():
    a = np.zeros((16, 16), np.float32)
    b = np.ones((16, 16), np.float32) * 0.5
    assert metrics.psnr(a, b) > 0
    assert 0.0 <= metrics.ssim(a, b) <= 1.0
    gt = np.full((16, 16), 0.5, np.float32)
    assert metrics.sad(a, gt) == pytest.approx(0.5 * 255 * 256)


def test_pipeline_end_to_end(tmp_path):
    fg, mask, gt, bg = _make_scene(seed=1)
    fg_p, bg_p = tmp_path / "fg.png", tmp_path / "bg.png"
    mask_p, ref_p = tmp_path / "mask.png", tmp_path / "reference.png"
    write_rgb(fg_p, fg)
    write_rgb(bg_p, bg)
    write_gray(mask_p, mask.astype(np.float32))
    write_rgb(ref_p, bg)

    pair = pipeline.Pair(
        name="test",
        fg=str(fg_p),
        bg=str(bg_p),
        mask=str(mask_p),
        reference=str(ref_p),
    )
    out = tmp_path / "out"
    res = pipeline.run_pair(pair, max_side=128, lpips_metric=None, save=True, out_dir=out)
    assert set(res["composites"]) == set(config.METHODS)
    for img in res["composites"].values():
        assert img.shape == res["bg"].shape
        assert img.min() >= 0 and img.max() <= 1
    assert (out / "grid.png").exists()
    assert res["timers"]["total"] > 0


def test_deep_choice_resolution():
    """Pilihan CLI deep dipetakan tanpa memuat torch/bobot."""
    from src import deep

    assert deep.resolve("none") is None
    assert deep.resolve(None) is None
    assert deep.resolve("vitmatte") == deep.MODELS["vitmatte"]
    assert deep.resolve("vitmatte-small") == deep.MODELS["vitmatte-small"]
    with pytest.raises(ValueError):
        deep.resolve("model-tidak-ada")


def test_deep_comparison_plumbing(tmp_path):
    """Callable deep diuji dengan alpha sempurna; tidak mengunduh model."""
    fg, mask, gt, bg = _make_scene(seed=2)
    fg_p, bg_p = tmp_path / "fg.png", tmp_path / "bg.png"
    mask_p, gt_p = tmp_path / "mask.png", tmp_path / "gt.png"
    write_rgb(fg_p, fg)
    write_rgb(bg_p, bg)
    write_gray(mask_p, mask.astype(np.float32))
    write_gray(gt_p, gt)

    pair = pipeline.Pair(
        name="deep_test",
        fg=str(fg_p),
        bg=str(bg_p),
        mask=str(mask_p),
        gt_alpha=str(gt_p),
    )
    calls = {}

    def fake_deep(image, trimap):
        calls["shape"] = image.shape
        calls["trimap_range"] = (float(trimap.min()), float(trimap.max()))
        return gt.copy()

    out = tmp_path / "out"
    res = pipeline.run_pair(
        pair,
        max_side=128,
        lpips_metric=None,
        save=True,
        out_dir=out,
        deep_matting=fake_deep,
        deep_label="fake-deep",
        deep_model_id="local/fake",
    )

    assert calls["shape"] == fg.shape
    assert calls["trimap_range"] == (0.0, 1.0)
    assert res["deep_alpha"] is not None
    row = res["deep_row"]
    assert row["pixels"] > 0
    assert row["sad_deep"] < row["sad_cf"]
    assert row["winner"] == "deep"
    assert (out / "alpha_deep.png").exists()
    assert (out / "alpha_compare.png").exists()
    # Composite utama tetap hanya varian wajib, tidak tercemar alpha deep.
    assert set(res["composites"]) == set(config.METHODS)


def test_deep_failure_keeps_main_pipeline(tmp_path):
    """Pembanding opsional gagal tidak boleh menggagalkan composite wajib."""
    fg, mask, gt, bg = _make_scene(seed=3)
    fg_p, bg_p = tmp_path / "fg.png", tmp_path / "bg.png"
    mask_p, gt_p = tmp_path / "mask.png", tmp_path / "gt.png"
    write_rgb(fg_p, fg)
    write_rgb(bg_p, bg)
    write_gray(mask_p, mask.astype(np.float32))
    write_gray(gt_p, gt)

    pair = pipeline.Pair(
        name="deep_fail",
        fg=str(fg_p),
        bg=str(bg_p),
        mask=str(mask_p),
        gt_alpha=str(gt_p),
    )

    def broken_deep(image, trimap):
        raise RuntimeError("bobot tidak tersedia")

    res = pipeline.run_pair(
        pair,
        max_side=128,
        lpips_metric=None,
        save=False,
        deep_matting=broken_deep,
        deep_label="broken",
    )

    assert "bobot tidak tersedia" in res["deep_row"]["error"]
    assert res["deep_alpha"] is None
    assert set(res["composites"]) == set(config.METHODS)
    assert res["alpha_row"]["pixels"] > 0
