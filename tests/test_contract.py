"""Interface contract tests.

Every member runs the tests of their own module before opening a pull request:

    pytest -k data        # Member 2
    pytest -k admm        # Member 1
    pytest -k baselines   # Member 3
    pytest -k metrics     # Member 3
    pytest -k plots       # Member 4
    pytest                # everything (Member 1 before merging)

A test that fails with NotImplementedError simply means "not written yet".
"""
import matplotlib

matplotlib.use("Agg")  # no window needed

import numpy as np
import pytest

from src import admm_tv, baselines, data, metrics, plots


@pytest.fixture
def rng():
    return np.random.default_rng(0)


def _toy_image(n=48):
    """Small piecewise-constant image so these tests do not depend on data.py."""
    img = np.zeros((n, n))
    img[n // 4: n // 2, n // 4: 3 * n // 4] = 0.8
    img[n // 2: 3 * n // 4, n // 3: 2 * n // 3] = 0.4
    return img


# ----------------------------------------------------------------- data (Member 2)
def test_data_phantom_shape_dtype_range():
    p = data.make_phantom(128)
    assert p.shape == (128, 128)
    assert p.dtype == np.float64
    assert p.min() >= 0.0 and p.max() <= 1.0


def test_data_phantom_is_piecewise_constant():
    assert len(np.unique(data.make_phantom(128))) <= 10


def test_data_phantom_border_is_background():
    p = data.make_phantom(128)
    assert np.all(p[0, :] == 0) and np.all(p[-1, :] == 0)
    assert np.all(p[:, 0] == 0) and np.all(p[:, -1] == 0)


def test_data_noise_is_reproducible_and_has_right_std():
    p = data.make_phantom(64)
    a = data.add_gaussian_noise(p, 0.1, seed=0)
    b = data.add_gaussian_noise(p, 0.1, seed=0)
    c = data.add_gaussian_noise(p, 0.1, seed=1)
    assert np.array_equal(a, b)
    assert not np.array_equal(a, c)
    assert abs((a - p).std() - 0.1) < 0.01


# ------------------------------------------------------------ admm_tv (Member 1)
def test_admm_forward_diff_shape_and_constant_image():
    u = np.full((10, 12), 3.0)
    Du = admm_tv.forward_diff(u)
    assert Du.shape == (2, 10, 12)
    assert np.allclose(Du, 0.0)  # a constant image has zero gradient


def test_admm_adjoint_identity(rng):
    u = rng.standard_normal((16, 20))
    p = rng.standard_normal((2, 16, 20))
    lhs = np.sum(admm_tv.forward_diff(u) * p)
    rhs = np.sum(u * admm_tv.adjoint_diff(p))
    assert np.isclose(lhs, rhs)


def test_admm_lambda_zero_returns_input(rng):
    f = rng.standard_normal((32, 32))
    u, _ = admm_tv.admm_tv_denoise(f, lam=0.0, max_iter=2000, tol=1e-10)
    assert np.allclose(u, f, atol=1e-4)


def test_admm_huge_lambda_gives_constant_image(rng):
    f = _toy_image(32) + 0.1 * rng.standard_normal((32, 32))
    u, _ = admm_tv.admm_tv_denoise(f, lam=50.0, max_iter=3000, tol=1e-8)
    # TV = 0 only for a constant image; the best constant is mean(f)
    assert np.allclose(u, f.mean(), atol=1e-2)


def test_admm_history_format_and_convergence(rng):
    clean = _toy_image()
    f = clean + 0.1 * rng.standard_normal(clean.shape)
    u, h = admm_tv.admm_tv_denoise(f, lam=0.1)
    assert u.shape == f.shape
    assert set(h) >= {"primal_res", "dual_res", "objective"}
    n = len(h["primal_res"])
    assert n == len(h["dual_res"]) == len(h["objective"]) >= 1
    assert min(h["primal_res"]) >= 0 and min(h["dual_res"]) >= 0
    assert h["primal_res"][-1] < h["primal_res"][0]
    assert admm_tv.tv_objective(u, f, 0.1) < admm_tv.tv_objective(f, f, 0.1)


def test_admm_denoises(rng):
    clean = _toy_image()
    f = clean + 0.1 * rng.standard_normal(clean.shape)
    u, _ = admm_tv.admm_tv_denoise(f, lam=0.1)
    mse = lambda a: np.mean((a - clean) ** 2)
    assert mse(u) < 0.5 * mse(f)


# --------------------------------------------------- baselines/metrics (Member 3)
def test_baselines_gaussian_sigma_zero_is_identity(rng):
    f = rng.standard_normal((20, 20))
    assert np.allclose(baselines.gaussian_denoise(f, 0.0), f)


def test_baselines_tune_gaussian_picks_from_grid(rng):
    clean = _toy_image()
    f = clean + 0.1 * rng.standard_normal(clean.shape)
    sigmas = [0.5, 1.0, 2.0]
    img, s = baselines.tune_gaussian(f, clean, sigmas)
    assert s in sigmas and img.shape == f.shape


def test_metrics_psnr_known_value():
    clean = np.zeros((10, 10))
    est = np.full((10, 10), 0.1)  # MSE = 0.01 -> PSNR = 10*log10(1/0.01) = 20 dB
    assert np.isclose(metrics.psnr(clean, est), 20.0)


def test_metrics_ssim_identical_is_one():
    img = _toy_image()
    assert np.isclose(metrics.ssim(img, img), 1.0)


# ---------------------------------------------------------------- plots (Member 4)
def test_plots_create_files(tmp_path, rng):
    img = _toy_image()
    plots.plot_image_grid({"Clean": img, "Noisy": img + 0.1}, tmp_path / "grid.png",
                          subtitles={"Noisy": "PSNR 20.0 dB"})
    h = {"primal_res": [1.0, 0.1, 0.01], "dual_res": [0.5, 0.05, 0.005],
         "objective": [3.0, 2.0, 1.9]}
    plots.plot_residuals({"rho=2": h}, tmp_path / "res.png")
    plots.plot_param_sweep([0.1, 0.2], {"sigma=0.1": [30.0, 31.0]}, "lambda", "PSNR",
                           tmp_path / "sub" / "sweep.png")
    for name in ["grid.png", "res.png", "sub/sweep.png"]:
        assert (tmp_path / name).stat().st_size > 0
