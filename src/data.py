"""Synthetic test data: piecewise-constant phantom and additive Gaussian noise.

Owner: Member 2

Run the contract tests for this module with:   pytest -k data
"""
from __future__ import annotations

import numpy as np


def make_phantom(n: int = 128) -> np.ndarray:
    """Return an (n, n) piecewise-constant phantom with values in [0, 1]."""
    img = np.zeros((n, n), dtype=np.float64)
    y, x = np.ogrid[-1.0 : 1.0 : n * 1j, -1.0 : 1.0 : n * 1j]

    # Outer ellipse (kept away from borders so border pixels remain 0.0)
    outer = (x / 0.72) ** 2 + (y / 0.85) ** 2 <= 1.0
    img[outer] = 0.30

    # Inner cavity ellipse
    inner = (x / 0.60) ** 2 + (y / 0.72) ** 2 <= 1.0
    img[inner] = 0.60

    # Left high-intensity disc
    left_disc = (x + 0.25) ** 2 + (y + 0.10) ** 2 <= 0.16**2
    img[left_disc] = 0.85

    # Right medium-intensity disc
    right_disc = (x - 0.25) ** 2 + (y + 0.10) ** 2 <= 0.14**2
    img[right_disc] = 0.45

    # Bottom high-contrast small rectangle
    rect = (np.abs(x) <= 0.18) & (y >= 0.22) & (y <= 0.42)
    img[rect] = 1.0

    return img


def add_gaussian_noise(img: np.ndarray, sigma: float, seed: int) -> np.ndarray:
    """Return img + N(0, sigma^2) i.i.d. noise, generated with np.random.default_rng(seed)."""
    rng = np.random.default_rng(seed)
    base = np.asarray(img, dtype=np.float64)
    noise = rng.normal(loc=0.0, scale=sigma, size=base.shape)
    return base + noise