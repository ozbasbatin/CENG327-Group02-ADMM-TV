"""Run every experiment and write all figures and tables used in the report.

Owner: Member 2 (experiment runner), figures by Member 4's src/plots.py

Usage (from the repository root):
    python run_experiments.py

Outputs:
    results/tables/*.csv
    results/figures/*.png
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from src import admm_tv, baselines, data, metrics, plots

# ---------------------------------------------------------------------------
# Configuration: every setting that affects the numbers lives here
# (the README and the report must quote these values).
# ---------------------------------------------------------------------------
CONFIG = {
    "image_size": 128,
    "noise_levels": [0.05, 0.10, 0.20],
    "seed": 0,
    "lambdas": [0.02, 0.04, 0.06, 0.08, 0.10, 0.15, 0.20, 0.30],
    "gaussian_sigmas": list(np.round(np.arange(0.3, 3.01, 0.1), 2)),
    "rho_default": 2.0,
    "rhos": [0.5, 2.0, 8.0],
    "max_iter": 300,
    "tol": 1e-4,
}

FIG = Path("results/figures")
TAB = Path("results/tables")


def experiment_1_main_comparison(clean: np.ndarray) -> None:
    """E1: for each noise level compare noisy / best Gaussian / best ADMM-TV.

    TODO(Member 2):
      * noisy = data.add_gaussian_noise(clean, sigma, seed)
      * Gaussian: baselines.tune_gaussian over CONFIG['gaussian_sigmas']
      * ADMM-TV : best lam over CONFIG['lambdas'] by PSNR
      * write results/tables/e1_comparison.csv
        (columns: sigma, method, param, psnr, ssim, iterations, runtime_s)
      * plots.plot_image_grid(...) one figure per noise level
      * plots.plot_residuals({'ADMM-TV': history}, ...) for the best lam
    """
    raise NotImplementedError


def experiment_2_lambda_sweep(clean: np.ndarray) -> None:
    """E2: PSNR and SSIM versus lam, one curve per noise level -> plots.plot_param_sweep."""
    raise NotImplementedError


def experiment_3_rho_sensitivity(clean: np.ndarray) -> None:
    """E3: residual curves and iteration count for each rho in CONFIG['rhos'] (fixed lam)."""
    raise NotImplementedError


def main() -> None:
    FIG.mkdir(parents=True, exist_ok=True)
    TAB.mkdir(parents=True, exist_ok=True)
    clean = data.make_phantom(CONFIG["image_size"])
    experiment_1_main_comparison(clean)
    experiment_2_lambda_sweep(clean)
    experiment_3_rho_sensitivity(clean)
    print("Done. Figures in results/figures, tables in results/tables.")


if __name__ == "__main__":
    main()
