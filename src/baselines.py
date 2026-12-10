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


def gaussian_denoise(f: np.ndarray, sigma: float) -> np.ndarray:
    """Gaussian low-pass filter, e.g. scipy.ndimage.gaussian_filter(f, sigma).

    sigma = 0 must return f unchanged.
    """
    raise NotImplementedError("Member 3: implement gaussian_denoise")


def tune_gaussian(
    f: np.ndarray, clean: np.ndarray, sigmas: Sequence[float]
) -> tuple[np.ndarray, float]:
    """Try every sigma in `sigmas`, return (best_image, best_sigma) by PSNR against `clean`."""
    raise NotImplementedError("Member 3: implement tune_gaussian")


def tv_chambolle_reference(f: np.ndarray, weight: float) -> np.ndarray:
    """Optional: an independent TV solver, skimage.restoration.denoise_tv_chambolle.

    Useful as a sanity check that our ADMM result is in the same quality range.
    Its `weight` is not on the same scale as our `lam`, so tune it separately.
    """
    raise NotImplementedError("Member 3: implement tv_chambolle_reference (optional)")
