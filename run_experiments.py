"""Run every experiment and write all figures and tables used in the report.

Usage (from the repository root, with the virtual environment active):
    python run_experiments.py

Outputs:
    results/tables/e1_comparison.csv           E1: noisy / Gaussian / ADMM-TV per noise level
    results/tables/e1_reference_chambolle.csv  sanity check with an independent TV solver
    results/tables/e2_lambda_sweep.csv         E2: PSNR / SSIM versus lambda
    results/tables/e3_rho_sensitivity.csv      E3: convergence versus rho
    results/figures/*.png                      all figures (also copied to report/figures/)

All settings that affect the numbers are in CONFIG below; the README and the
report quote the same values. Runtimes depend on the machine, every other
number is deterministic for a fixed seed. In e1_comparison.csv, runtime_s is
the whole sigma_g grid search for the Gaussian baseline and one solve at the
chosen lambda for ADMM-TV.
"""
from __future__ import annotations

import csv
import shutil
import time
from pathlib import Path

import numpy as np

from src import admm_tv, baselines, data, metrics, plots

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
CONFIG = {
    "image_size": 128,
    "noise_levels": [0.05, 0.10, 0.20],
    "seed": 0,
    "lambdas": [0.02, 0.04, 0.06, 0.08, 0.10, 0.15, 0.20, 0.30],
    "gaussian_sigmas": [round(s, 2) for s in np.arange(0.3, 3.01, 0.1)],
    "chambolle_weights": [0.02, 0.05, 0.08, 0.10, 0.15, 0.20, 0.30],
    "rho_default": 2.0,
    "rhos": [0.5, 2.0, 8.0],
    "e3_sigma": 0.10,
    "e3_lambda": 0.10,
    "max_iter": 300,
    "tol": 1e-4,
}

FIG = Path("results/figures")
TAB = Path("results/tables")
REPORT_FIG = Path("report/figures")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _tag(sigma: float) -> str:
    """0.05 -> '005', 0.10 -> '010', 0.20 -> '020' (used in file names)."""
    return f"{int(round(sigma * 100)):03d}"


def _write_csv(path: Path, header: list[str], rows: list[list]) -> None:
    with open(path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh, lineterminator="\n")
        writer.writerow(header)
        writer.writerows(rows)


def _admm(f: np.ndarray, lam: float, rho: float | None = None):
    """Run ADMM-TV with the CONFIG settings; return (u, history, runtime_s)."""
    t0 = time.perf_counter()
    u, hist = admm_tv.admm_tv_denoise(
        f,
        lam,
        rho=CONFIG["rho_default"] if rho is None else rho,
        max_iter=CONFIG["max_iter"],
        tol=CONFIG["tol"],
    )
    return u, hist, time.perf_counter() - t0


def _noisy(clean: np.ndarray, sigma: float) -> np.ndarray:
    return data.add_gaussian_noise(clean, sigma, seed=CONFIG["seed"])


# ---------------------------------------------------------------------------
# Experiments
# ---------------------------------------------------------------------------
def experiment_1_main_comparison(clean: np.ndarray) -> list[list]:
    """E1: noisy input vs. PSNR-tuned Gaussian filter vs. PSNR-tuned ADMM-TV."""
    rows = []
    for sigma in CONFIG["noise_levels"]:
        f = _noisy(clean, sigma)

        # Gaussian baseline: best sigma_g on the grid (runtime = whole grid search)
        t0 = time.perf_counter()
        g, sg = baselines.tune_gaussian(f, clean, CONFIG["gaussian_sigmas"])
        g_time = time.perf_counter() - t0

        # ADMM-TV: best lambda on the grid by PSNR
        best = None
        for lam in CONFIG["lambdas"]:
            u, hist, rt = _admm(f, lam)
            score = metrics.psnr(clean, u)
            if best is None or score > best[0]:
                best = (score, lam, u, hist, rt)
        _, lam, u, hist, rt = best

        stats = {
            "Noisy": (metrics.psnr(clean, f), metrics.ssim(clean, f)),
            "Gaussian": (metrics.psnr(clean, g), metrics.ssim(clean, g)),
            "ADMM-TV": (metrics.psnr(clean, u), metrics.ssim(clean, u)),
        }
        rows += [
            [sigma, "Noisy", "", round(stats["Noisy"][0], 4), round(stats["Noisy"][1], 4), 0, 0.0],
            [sigma, "Gaussian", f"sigma_g={sg:.2f}", round(stats["Gaussian"][0], 4),
             round(stats["Gaussian"][1], 4), 0, round(g_time, 5)],
            [sigma, "ADMM-TV", f"lam={lam:.2f}", round(stats["ADMM-TV"][0], 4),
             round(stats["ADMM-TV"][1], 4), len(hist["primal_res"]), round(rt, 5)],
        ]

        sub = {k: f"PSNR {p:.2f} dB / SSIM {s:.3f}" for k, (p, s) in stats.items()}
        plots.plot_image_grid(
            {
                "Clean": clean,
                rf"Noisy ($\sigma={sigma:.2f}$)": f,
                rf"Gaussian ($\sigma_g={sg:.1f}$)": g,
                rf"ADMM-TV ($\lambda={lam:.2f}$)": u,
            },
            FIG / f"e1_grid_sigma{_tag(sigma)}.png",
            subtitles={
                "Clean": "Ground truth",
                rf"Noisy ($\sigma={sigma:.2f}$)": sub["Noisy"],
                rf"Gaussian ($\sigma_g={sg:.1f}$)": sub["Gaussian"],
                rf"ADMM-TV ($\lambda={lam:.2f}$)": sub["ADMM-TV"],
            },
        )
        rho = CONFIG["rho_default"]
        plots.plot_residuals(
            {rf"$\sigma={sigma:.2f},\ \lambda={lam:.2f},\ \rho={rho}$": hist},
            FIG / f"e1_residuals_sigma{_tag(sigma)}.png",
        )

    _write_csv(TAB / "e1_comparison.csv",
               ["sigma", "method", "param", "psnr", "ssim", "iterations", "runtime_s"], rows)
    return rows


def reference_chambolle(clean: np.ndarray) -> list[list]:
    """Sanity check: scikit-image's Chambolle TV solver, weight tuned on a coarse grid."""
    rows = []
    for sigma in CONFIG["noise_levels"]:
        f = _noisy(clean, sigma)
        best = max(
            (metrics.psnr(clean, baselines.tv_chambolle_reference(f, w)), w)
            for w in CONFIG["chambolle_weights"]
        )
        img = baselines.tv_chambolle_reference(f, best[1])
        rows.append([sigma, best[1], round(best[0], 4), round(metrics.ssim(clean, img), 4)])
    _write_csv(TAB / "e1_reference_chambolle.csv", ["sigma", "weight", "psnr", "ssim"], rows)
    return rows


def experiment_2_lambda_sweep(clean: np.ndarray) -> list[list]:
    """E2: PSNR and SSIM versus lambda, one curve per noise level."""
    rows, psnr_series, ssim_series = [], {}, {}
    for sigma in CONFIG["noise_levels"]:
        f = _noisy(clean, sigma)
        label = rf"$\sigma={sigma:.2f}$"
        psnr_series[label], ssim_series[label] = [], []
        for lam in CONFIG["lambdas"]:
            u, hist, _ = _admm(f, lam)
            p, s = metrics.psnr(clean, u), metrics.ssim(clean, u)
            psnr_series[label].append(p)
            ssim_series[label].append(s)
            rows.append([sigma, lam, round(p, 4), round(s, 4), len(hist["primal_res"])])

    plots.plot_param_sweep(CONFIG["lambdas"], psnr_series, r"Regularization weight $\lambda$",
                           "PSNR [dB]", FIG / "e2_psnr_vs_lambda.png")
    plots.plot_param_sweep(CONFIG["lambdas"], ssim_series, r"Regularization weight $\lambda$",
                           "SSIM", FIG / "e2_ssim_vs_lambda.png")
    _write_csv(TAB / "e2_lambda_sweep.csv", ["sigma", "lam", "psnr", "ssim", "iterations"], rows)
    return rows


def experiment_3_rho_sensitivity(clean: np.ndarray) -> list[list]:
    """E3: residual curves and iteration count for each rho (fixed sigma and lambda)."""
    sigma, lam = CONFIG["e3_sigma"], CONFIG["e3_lambda"]
    f = _noisy(clean, sigma)
    rows, histories = [], {}
    for rho in CONFIG["rhos"]:
        u, hist, rt = _admm(f, lam, rho=rho)
        histories[rf"$\rho={rho:g}$"] = hist
        rows.append([
            rho,
            len(hist["primal_res"]),
            f"{hist['primal_res'][-1]:.3e}",
            f"{hist['dual_res'][-1]:.3e}",
            round(hist["objective"][-1], 4),
            round(metrics.psnr(clean, u), 4),
            round(metrics.ssim(clean, u), 4),
            round(rt, 5),
        ])
    plots.plot_residuals(histories, FIG / "e3_rho_sensitivity.png")
    _write_csv(TAB / "e3_rho_sensitivity.csv",
               ["rho", "iterations", "final_primal_res", "final_dual_res",
                "final_objective", "psnr", "ssim", "runtime_s"], rows)
    return rows


# ---------------------------------------------------------------------------
# Console summary (this is the program output shown in the report screenshots)
# ---------------------------------------------------------------------------
def _print_summary(e1: list[list], ref: list[list], e3: list[list]) -> None:
    line = "-" * 74
    print(line)
    print("E1  Restoration quality on the 128x128 phantom (seed 0)")
    print(line)
    print(f"{'sigma':>6} | {'method':<9} | {'best param':<13} | {'PSNR [dB]':>9} | {'SSIM':>6} | {'iters':>5}")
    for sigma, method, param, p, s, it, _ in e1:
        print(f"{sigma:>6.2f} | {method:<9} | {param or '-':<13} | {p:>9.2f} | {s:>6.3f} | {it or '-':>5}")
    print(line)
    print("Reference: scikit-image Chambolle TV (coarse weight grid)")
    for sigma, w, p, s in ref:
        print(f"{sigma:>6.2f} | weight={w:<6} | PSNR {p:6.2f} dB | SSIM {s:.3f}")
    print(line)
    print(f"E3  rho sensitivity (sigma={CONFIG['e3_sigma']}, lambda={CONFIG['e3_lambda']})")
    for rho, it, r, s, obj, p, _, rt in e3:
        print(f"rho={rho:<4} | iters={it:>4} | r={r} | s={s} | obj={obj:.2f} | PSNR {p:.2f} dB")
    print(line)


def main() -> None:
    for folder in (FIG, TAB, REPORT_FIG):
        folder.mkdir(parents=True, exist_ok=True)
    clean = data.make_phantom(CONFIG["image_size"])

    t0 = time.perf_counter()
    e1 = experiment_1_main_comparison(clean)
    ref = reference_chambolle(clean)
    experiment_2_lambda_sweep(clean)
    e3 = experiment_3_rho_sensitivity(clean)

    # keep the report's copies of the figures in sync with results/figures
    for png in sorted(FIG.glob("*.png")):
        shutil.copy2(png, REPORT_FIG / png.name)

    _print_summary(e1, ref, e3)
    print(f"Done in {time.perf_counter() - t0:.1f} s. "
          f"Tables in {TAB}/, figures in {FIG}/ (copied to {REPORT_FIG}/).")


if __name__ == "__main__":
    main()
