"""Figures for the report and the presentation.

Owner: Member 4

Rules: use matplotlib, save to `path` (create parent folders if needed),
dpi >= 150, close the figure afterwards (plt.close(fig)) so long experiment
runs do not leak memory.

Run the contract tests for this module with:   pytest -k plots
"""
from __future__ import annotations

from pathlib import Path
from typing import Mapping, Sequence

import numpy as np


def plot_image_grid(
    images: Mapping[str, np.ndarray],
    path: str | Path,
    subtitles: Mapping[str, str] | None = None,
) -> None:
    """Show images side by side in grey scale with a fixed range (vmin=0, vmax=1).

    images    : e.g. {'Clean': ..., 'Noisy': ..., 'Gaussian': ..., 'ADMM-TV': ...}
    subtitles : optional extra line per image, e.g. {'ADMM-TV': 'PSNR 35.4 dB / SSIM 0.91'}
    """
    raise NotImplementedError("Member 4: implement plot_image_grid")


def plot_residuals(histories: Mapping[str, dict], path: str | Path) -> None:
    """Primal and dual residual versus iteration, semilog-y.

    histories : label -> history dict returned by admm_tv_denoise, e.g.
                {'rho=0.5': h1, 'rho=2': h2, 'rho=8': h3}
                (for a single run pass {'ADMM-TV': h})
    """
    raise NotImplementedError("Member 4: implement plot_residuals")


def plot_param_sweep(
    xs: Sequence[float],
    series: Mapping[str, Sequence[float]],
    xlabel: str,
    ylabel: str,
    path: str | Path,
    logx: bool = False,
) -> None:
    """One curve per entry of `series`, e.g. PSNR versus lam for each noise level:

        plot_param_sweep(lams, {'sigma=0.05': [...], 'sigma=0.10': [...]},
                         'lambda', 'PSNR [dB]', 'results/figures/psnr_vs_lambda.png')
    """
    raise NotImplementedError("Member 4: implement plot_param_sweep")
