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

import matplotlib.pyplot as plt
import numpy as np

DEFAULT_DPI = 200
_MARKERS = ("o", "s", "^", "D", "v", "P", "X")


def _prepare_output_path(path: str | Path) -> Path:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    return out


def plot_image_grid(
    images: Mapping[str, np.ndarray],
    path: str | Path,
    subtitles: Mapping[str, str] | None = None,
) -> None:
    """Show images side by side in grey scale with a fixed range (vmin=0, vmax=1).

    images    : e.g. {'Clean': ..., 'Noisy': ..., 'Gaussian': ..., 'ADMM-TV': ...}
    subtitles : optional extra line per image, e.g. {'ADMM-TV': 'PSNR 35.4 dB / SSIM 0.91'}
    """
    if not images:
        raise ValueError("images must not be empty")

    out = _prepare_output_path(path)
    n = len(images)
    fig, axes = plt.subplots(1, n, figsize=(3.1 * n, 3.4), squeeze=False)
    try:
        for ax, (title, img) in zip(axes.ravel(), images.items()):
            arr = np.asarray(img, dtype=np.float64)
            ax.imshow(arr, cmap="gray", vmin=0.0, vmax=1.0, interpolation="nearest")
            ax.set_title(title, fontsize=11, fontweight="bold", pad=6)
            ax.set_xticks([])
            ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_edgecolor("#777777")
                spine.set_linewidth(0.7)
            if subtitles and title in subtitles and subtitles[title]:
                ax.set_xlabel(subtitles[title], fontsize=9.5, labelpad=5)

        fig.tight_layout(w_pad=0.8)
        fig.savefig(out, dpi=DEFAULT_DPI, bbox_inches="tight")
    finally:
        plt.close(fig)


def plot_residuals(histories: Mapping[str, dict], path: str | Path) -> None:
    """Primal and dual residual versus iteration, semilog-y.

    histories : label -> history dict returned by admm_tv_denoise, e.g.
                {'rho=0.5': h1, 'rho=2': h2, 'rho=8': h3}
                (for a single run pass {'ADMM-TV': h})
    """
    if not histories:
        raise ValueError("histories must not be empty")

    out = _prepare_output_path(path)
    eps = 1e-16

    if len(histories) == 1:
        label, hist = next(iter(histories.items()))
        primal = np.maximum(np.asarray(hist["primal_res"], dtype=np.float64), eps)
        dual = np.maximum(np.asarray(hist["dual_res"], dtype=np.float64), eps)
        iters = np.arange(1, len(primal) + 1)

        fig, ax = plt.subplots(figsize=(6.2, 4.0))
        try:
            ax.semilogy(iters, primal, linewidth=1.8, label=r"Primal residual $\|Du^k - z^k\|_2$")
            ax.semilogy(
                iters,
                dual,
                linewidth=1.8,
                linestyle="--",
                label=r"Dual residual $\rho\|D^T(z^k - z^{k-1})\|_2$",
            )
            ax.set_xlabel("Iteration $k$", fontsize=10.5)
            ax.set_ylabel("Residual norm (log scale)", fontsize=10.5)
            ax.set_title(f"ADMM Convergence ({label})", fontsize=11, fontweight="bold")
            ax.grid(True, which="both", linestyle="--", alpha=0.3)
            ax.legend(frameon=True, framealpha=0.9, fontsize=9.5)
            fig.tight_layout()
            fig.savefig(out, dpi=DEFAULT_DPI, bbox_inches="tight")
        finally:
            plt.close(fig)
        return

    fig, (ax_pri, ax_dual) = plt.subplots(1, 2, figsize=(10.2, 4.0), sharey=True)
    try:
        for label, hist in histories.items():
            primal = np.maximum(np.asarray(hist["primal_res"], dtype=np.float64), eps)
            dual = np.maximum(np.asarray(hist["dual_res"], dtype=np.float64), eps)
            iters = np.arange(1, len(primal) + 1)
            ax_pri.semilogy(iters, primal, linewidth=1.8, label=label)
            ax_dual.semilogy(iters, dual, linewidth=1.8, label=label)

        ax_pri.set_title(r"Primal Residual $\|Du^k - z^k\|_2$", fontsize=11, fontweight="bold")
        ax_pri.set_xlabel("Iteration $k$", fontsize=10.5)
        ax_pri.set_ylabel("Residual norm (log scale)", fontsize=10.5)
        ax_pri.grid(True, which="both", linestyle="--", alpha=0.3)
        ax_pri.legend(frameon=True, framealpha=0.9, fontsize=9.5)

        ax_dual.set_title(r"Dual Residual $\rho\|D^T(z^k - z^{k-1})\|_2$", fontsize=11, fontweight="bold")
        ax_dual.set_xlabel("Iteration $k$", fontsize=10.5)
        ax_dual.grid(True, which="both", linestyle="--", alpha=0.3)
        ax_dual.legend(frameon=True, framealpha=0.9, fontsize=9.5)

        fig.tight_layout()
        fig.savefig(out, dpi=DEFAULT_DPI, bbox_inches="tight")
    finally:
        plt.close(fig)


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
    x_arr = np.asarray(xs, dtype=np.float64)
    if x_arr.size == 0:
        raise ValueError("xs must not be empty")
    if not series:
        raise ValueError("series must not be empty")

    out = _prepare_output_path(path)
    fig, ax = plt.subplots(figsize=(6.2, 4.0))
    try:
        for idx, (label, ys) in enumerate(series.items()):
            y_arr = np.asarray(ys, dtype=np.float64)
            if y_arr.shape != x_arr.shape:
                raise ValueError(
                    f"Length mismatch for '{label}': expected {x_arr.size}, got {y_arr.size}"
                )
            marker = _MARKERS[idx % len(_MARKERS)]
            ax.plot(
                x_arr,
                y_arr,
                marker=marker,
                linewidth=1.8,
                markersize=5.5,
                label=label,
            )

        if logx:
            ax.set_xscale("log")

        ax.set_xlabel(xlabel, fontsize=10.5)
        ax.set_ylabel(ylabel, fontsize=10.5)
        ax.grid(True, which="both", linestyle="--", alpha=0.3)
        ax.legend(frameon=True, framealpha=0.9, fontsize=9.5)
        fig.tight_layout()
        fig.savefig(out, dpi=DEFAULT_DPI, bbox_inches="tight")
    finally:
        plt.close(fig)
