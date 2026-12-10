"""ADMM solver for anisotropic total-variation (TV) denoising.

Owner: Member 1

Problem (Rudin-Osher-Fatemi model, anisotropic TV):

    minimize_u   0.5 * ||u - f||_2^2  +  lam * ||D u||_1

    f   : noisy image, shape (n1, n2)
    u   : decision variable (restored image), shape (n1, n2)
    D   : forward-difference operator, D u has shape (2, n1, n2)
          [0] = horizontal differences, [1] = vertical differences,
          periodic boundary conditions (so D^T D is diagonalised by the 2-D FFT)

ADMM splitting (scaled form, Boyd et al. 2011): introduce z = D u.

    u-step : (I + rho D^T D) u = f + rho D^T (z - w)      -> solve with FFT
    z-step : z = shrink(D u + w, lam / rho)               -> soft-thresholding
    w-step : w = w + D u - z                              -> scaled dual update

Residuals logged at every iteration k:
    primal  r_k = || D u_k - z_k ||_2
    dual    s_k = rho * || D^T (z_k - z_{k-1}) ||_2

Run the contract tests for this module with:   pytest -k admm
"""
from __future__ import annotations

import numpy as np


def forward_diff(u: np.ndarray) -> np.ndarray:
    """Return D u with shape (2, n1, n2), periodic boundary conditions.

    [0][i, j] = u[i, j+1] - u[i, j]   (horizontal, wraps around)
    [1][i, j] = u[i+1, j] - u[i, j]   (vertical, wraps around)
    Hint: np.roll.
    """
    raise NotImplementedError("Member 1: implement forward_diff")


def adjoint_diff(p: np.ndarray) -> np.ndarray:
    """Return D^T p with shape (n1, n2).

    Must satisfy the adjoint identity  <D u, p> = <u, D^T p>  for all u, p
    (checked by tests/test_contract.py::test_admm_adjoint_identity).
    """
    raise NotImplementedError("Member 1: implement adjoint_diff")


def tv_objective(u: np.ndarray, f: np.ndarray, lam: float) -> float:
    """Return 0.5 * ||u - f||^2 + lam * ||D u||_1."""
    raise NotImplementedError("Member 1: implement tv_objective")


def admm_tv_denoise(
    f: np.ndarray,
    lam: float,
    rho: float = 2.0,
    max_iter: int = 300,
    tol: float = 1e-4,
) -> tuple[np.ndarray, dict]:
    """Denoise f with ADMM-TV.

    Parameters
    ----------
    f        : noisy image, float64, shape (n1, n2)
    lam      : regularisation weight (lam = 0 must return f)
    rho      : ADMM penalty parameter (> 0)
    max_iter : maximum number of ADMM iterations
    tol      : stop when r_k <= sqrt(N) * tol and s_k <= sqrt(N) * tol,
               N = number of entries of the corresponding vector

    Returns
    -------
    u       : restored image, same shape as f
    history : dict with equal-length lists
              'primal_res' : r_k per iteration
              'dual_res'   : s_k per iteration
              'objective'  : tv_objective(u_k, f, lam) per iteration
    """
    raise NotImplementedError("Member 1: implement admm_tv_denoise")
