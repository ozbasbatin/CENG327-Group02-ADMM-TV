"""Synthetic test data: piecewise-constant phantom and additive Gaussian noise.

Owner: Member 2

Run the contract tests for this module with:   pytest -k data
"""
from __future__ import annotations

import numpy as np


def make_phantom(n: int = 128) -> np.ndarray:
    """Return an (n, n) piecewise-constant phantom with values in [0, 1].

    Requirements (checked by tests/test_contract.py):
      * dtype float64, shape (n, n), min >= 0, max <= 1
      * piecewise constant: only a few distinct intensity levels (<= 10)
      * background 0 near the image border (keeps periodic-boundary
        artefacts of the FFT solver away from the objects)

    Ideas: ellipses, rectangles and discs with different intensities.
    If you use an external phantom (e.g. skimage.data.shepp_logan_phantom),
    cite it in the report and in the README.
    """
    raise NotImplementedError("Member 2: implement make_phantom")


def add_gaussian_noise(img: np.ndarray, sigma: float, seed: int) -> np.ndarray:
    """Return img + N(0, sigma^2) i.i.d. noise, generated with np.random.default_rng(seed).

    * The same (img, sigma, seed) must always give the same output.
    * Do not clip to [0, 1]: the data term 0.5*||u - f||^2 assumes pure
      Gaussian noise. Mention this choice in the report.
    """
    raise NotImplementedError("Member 2: implement add_gaussian_noise")
