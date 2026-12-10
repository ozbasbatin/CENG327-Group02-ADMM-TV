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
    """
    dx = np.roll(u, -1, axis=1) - u   # roll(-1) brings u[i, j+1] to position [i, j]
    dy = np.roll(u, -1, axis=0) - u   # roll(-1) brings u[i+1, j] to position [i, j]
    return np.stack([dx, dy])


def adjoint_diff(p: np.ndarray) -> np.ndarray:
    """Return D^T p with shape (n1, n2).

    Summation by parts with periodic boundaries gives (D_x^T p)_j = p_{j-1} - p_j,
    so D^T p = (p_x[j-1] - p_x[j]) + (p_y[i-1] - p_y[i]).
    Satisfies the adjoint identity  <D u, p> = <u, D^T p>.
    """
    px, py = p[0], p[1]
    return (np.roll(px, 1, axis=1) - px) + (np.roll(py, 1, axis=0) - py)


def tv_objective(u: np.ndarray, f: np.ndarray, lam: float) -> float:
    """Return 0.5 * ||u - f||^2 + lam * ||D u||_1."""
    return float(0.5 * np.sum((u - f) ** 2) + lam * np.sum(np.abs(forward_diff(u))))


def soft_threshold(v: np.ndarray, kappa: float) -> np.ndarray:
    """Proximal operator of kappa * ||.||_1:  sign(v) * max(|v| - kappa, 0), element-wise."""
    return np.sign(v) * np.maximum(np.abs(v) - kappa, 0.0)


def _dtd_eigenvalues(shape: tuple[int, int]) -> np.ndarray:
    """Eigenvalues of D^T D in the 2-D DFT basis (periodic boundary conditions).

    The 1-D periodic difference operator has |K(l)|^2 = 2 - 2 cos(2 pi l / n),
    so D^T D = D_x^T D_x + D_y^T D_y has eigenvalue (2 - 2cos(2 pi l/n2)) + (2 - 2cos(2 pi k/n1)).
    """
    n1, n2 = shape
    eig_y = 2.0 - 2.0 * np.cos(2.0 * np.pi * np.arange(n1) / n1)
    eig_x = 2.0 - 2.0 * np.cos(2.0 * np.pi * np.arange(n2) / n2)
    return eig_y[:, None] + eig_x[None, :]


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
    if lam < 0:
        raise ValueError("lam must be >= 0")
    if rho <= 0:
        raise ValueError("rho must be > 0")

    f = np.asarray(f, dtype=np.float64)
    denom = 1.0 + rho * _dtd_eigenvalues(f.shape)   # Fourier symbol of (I + rho D^T D)

    z = np.zeros((2,) + f.shape)   # split variable, z ~ D u
    w = np.zeros_like(z)           # scaled dual variable
    u = f.copy()
    eps_pri = np.sqrt(z.size) * tol
    eps_dual = np.sqrt(f.size) * tol
    history = {"primal_res": [], "dual_res": [], "objective": []}

    for _ in range(max_iter):
        # u-step: solve (I + rho D^T D) u = f + rho D^T (z - w) exactly with the FFT
        rhs = f + rho * adjoint_diff(z - w)
        u = np.real(np.fft.ifft2(np.fft.fft2(rhs) / denom))

        # z-step: element-wise soft-thresholding
        Du = forward_diff(u)
        z_old = z
        z = soft_threshold(Du + w, lam / rho)

        # w-step: scaled dual update (running sum of constraint violations)
        w = w + Du - z

        # residuals and objective
        r = np.linalg.norm(Du - z)
        s = rho * np.linalg.norm(adjoint_diff(z - z_old))
        history["primal_res"].append(float(r))
        history["dual_res"].append(float(s))
        history["objective"].append(tv_objective(u, f, lam))

        if r <= eps_pri and s <= eps_dual:
            break

    return u, history