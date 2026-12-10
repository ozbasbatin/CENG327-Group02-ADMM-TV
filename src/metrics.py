"""Image-quality metrics.

Owner: Member 3

Images live in [0, 1], so always pass data_range=1.0 (the noisy image may leave
[0, 1]; a fixed data_range keeps the numbers comparable between methods).

Run the contract tests for this module with:   pytest -k metrics
"""
from __future__ import annotations

import numpy as np


def psnr(clean: np.ndarray, est: np.ndarray) -> float:
    """Peak signal-to-noise ratio in dB.

    skimage.metrics.peak_signal_noise_ratio(clean, est, data_range=1.0)
    """
    raise NotImplementedError("Member 3: implement psnr")


def ssim(clean: np.ndarray, est: np.ndarray) -> float:
    """Structural similarity index in [-1, 1] (1 = identical).

    skimage.metrics.structural_similarity(clean, est, data_range=1.0)
    """
    raise NotImplementedError("Member 3: implement ssim")
