"""Reference methods used for comparison with ADMM-TV.

Owner: Member 3

  * noisy input (no processing)            -> just use f itself
  * Gaussian filtering                     -> gaussian_denoise / tune_gaussian
  * independent TV solver (optional check) -> tv_chambolle_reference

Note for the report: sigma (Gaussian) and lam (ADMM-TV) are both tuned with the
ground-truth image ("oracle" tuning). This is fair between methods but optimistic
compared with real use; mention it under Limitations.

Run the contract tests for this module with:   pytest -k baselines
"""
from __future__ import annotations

from typing import Sequence

import numpy as np
from scipy.ndimage import gaussian_filter
from skimage.restoration import denoise_tv_chambolle

from src import metrics


def gaussian_denoise(f: np.ndarray, sigma: float) -> np.ndarray:
    """Gaussian low-pass filter, e.g. scipy.ndimage.gaussian_filter(f, sigma).

    sigma = 0 must return f unchanged.
    """
    f = np.asarray(f, dtype=np.float64)
    if sigma == 0:
        return f.copy()
    return gaussian_filter(f, sigma)


def tune_gaussian(
    f: np.ndarray, clean: np.ndarray, sigmas: Sequence[float]
) -> tuple[np.ndarray, float]:
    """Try every sigma in `sigmas`, return (best_image, best_sigma) by PSNR against `clean`."""
    if len(sigmas) == 0:
        raise ValueError("sigmas must not be empty")
    best_img, best_sigma, best_psnr = None, None, -np.inf
    for sigma in sigmas:
        img = gaussian_denoise(f, sigma)
        score = metrics.psnr(clean, img)
        if score > best_psnr:
            best_img, best_sigma, best_psnr = img, float(sigma), score
    return best_img, best_sigma


def tv_chambolle_reference(f: np.ndarray, weight: float) -> np.ndarray:
    """Optional: an independent TV solver, skimage.restoration.denoise_tv_chambolle.

    Useful as a sanity check that our ADMM result is in the same quality range.
    Its `weight` is not on the same scale as our `lam`, so tune it separately.
    """
    return denoise_tv_chambolle(np.asarray(f, dtype=np.float64), weight=weight)
