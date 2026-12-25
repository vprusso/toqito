"""Standalone prototype for PSD rank factorization (least-squares only).

This module is *not* part of the public API. It is a numerical exploration
intended to be validated against known PSD ranks before any decision is made
about integrating it into :func:`toqito.matrix_props.positive_semidefinite_rank`.

The positive semidefinite rank of a nonnegative matrix M is the smallest k
such that there exist PSD matrices A_1,...,A_m and B_1,...,B_n (each k x k)
with M[i,j] = Tr(A_i B_j).

Because computing the PSD rank exactly is hard in general, this prototype
searches for an *upper bound* via numerical factorization. A small residual is
evidence of an approximate factorization, not a rigorous certificate of
minimality. A failed search (None / residual above tolerance) does *not*
certify infeasibility.
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import least_squares


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _psd_rank_lower_bound(mat: np.ndarray) -> int:
    """Estimate a lower bound on the real PSD rank.

    For real symmetric PSD factors of size k:

        rank(M) <= k(k + 1) / 2

    Numerical matrix rank is used to estimate this bound.

    Returns
    -------
    int
        A theoretical lower bound on the PSD rank. The bound never exceeds
        the true PSD rank, but it need not equal it.
    """
    rank = int(np.linalg.matrix_rank(mat))

    return int(np.ceil((np.sqrt(8 * rank + 1) - 1) / 2))


def _reconstruction_error(
    mat: np.ndarray, A_factors: list[np.ndarray], B_factors: list[np.ndarray]
) -> float:
    """Relative Frobenius error ||M - M_hat||_F / ||M||_F."""
    m, n = mat.shape
    M_hat = np.zeros((m, n), dtype=float)
    for i in range(m):
        for j in range(n):
            M_hat[i, j] = float(np.trace(A_factors[i] @ B_factors[j]))
    denom = float(np.linalg.norm(mat, "fro"))
    if denom < 1e-15:
        return float(np.linalg.norm(M_hat, "fro"))
    return float(np.linalg.norm(mat - M_hat, "fro") / denom)


def _unpack_cholesky(vec: np.ndarray, k: int) -> np.ndarray:
    """Pack a vector into a lower-triangular k x k matrix."""
    L = np.zeros((k, k), dtype=float)
    idx = 0
    for i in range(k):
        for j in range(i + 1):
            L[i, j] = vec[idx]
            idx += 1
    return L


def _objective_full(x: np.ndarray, mat: np.ndarray, k: int, m: int, n: int) -> np.ndarray:
    """Residuals for the full nonlinear factorization problem.

    Variables: packed lower-triangular Cholesky factors for all A_i and B_j.
    A_i = L_i L_i^T, B_j = R_j R_j^T; residual = Tr(A_i B_j) - M_ij.
    """
    p = k * (k + 1) // 2
    U_flat = x[: m * p].reshape(m, p)
    V_flat = x[m * p :].reshape(n, p)

    residuals = np.empty(m * n, dtype=float)
    idx = 0
    for i in range(m):
        L_i = _unpack_cholesky(U_flat[i], k)
        A_i = L_i @ L_i.T
        for j in range(n):
            R_j = _unpack_cholesky(V_flat[j], k)
            B_j = R_j @ R_j.T
            residuals[idx] = float(np.trace(A_i @ B_j)) - mat[i, j]
            idx += 1
    return residuals


def _build_factors(
    x: np.ndarray, k: int, m: int, n: int
) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """Unpack a flat optimizer vector into PSD factor lists A_i and B_j."""
    p = k * (k + 1) // 2
    U_flat = x[: m * p].reshape(m, p)
    V_flat = x[m * p :].reshape(n, p)

    A_factors = [
        _unpack_cholesky(U_flat[i], k) @ _unpack_cholesky(U_flat[i], k).T
        for i in range(m)
    ]
    B_factors = [
        _unpack_cholesky(V_flat[j], k) @ _unpack_cholesky(V_flat[j], k).T
        for j in range(n)
    ]
    return A_factors, B_factors


# ---------------------------------------------------------------------------
# Method: Full nonlinear least_squares over packed Cholesky factors
# ---------------------------------------------------------------------------


def _find_psd_factorization_least_squares(
    mat: np.ndarray,
    k: int,
    *,
    tol: float = 1e-7,
    max_restarts: int = 20,
    max_nfev: int = 1000,
    seed: int = 0,
    opt_ftol: float = 1e-12,
    opt_xtol: float = 1e-12,
    opt_gtol: float = 1e-12,
):
    """Full nonlinear least_squares over all packed Cholesky factors at once.

    Parameters
    ----------
    mat : (m, n) ndarray
        Nonnegative (and typically normalized) matrix.
    k : int
        Candidate PSD rank (size of the PSD factors).
    tol : float
        Reconstruction acceptance tolerance. Success if relative error < tol.
    max_restarts : int
        Number of random restarts (required to mitigate local minima).
    max_nfev : int
        Maximum number of function evaluations per restart.
    seed : int
        RNG seed for deterministic initialization.
    opt_ftol, opt_xtol, opt_gtol : float
        Optimizer termination tolerances. Kept tight (1e-12) and separate
        from the reconstruction acceptance tolerance ``tol`` so that the
        optimizer converges fully before the residual gate is applied.

    Returns
    -------
    A_factors, B_factors, err
        Lists of k x k PSD factors and the relative reconstruction error.
        Returns (None, None, inf) if no factorization was found.
    """
    m, n = mat.shape
    p = k * (k + 1) // 2
    n_vars = (m + n) * p
    n_resid = m * n

    rng = np.random.default_rng(seed)
    best_err = np.inf
    best_A = None
    best_B = None

    # 'lm' requires n_resid >= n_vars; 'trf' works generally.
    method = "lm" if n_resid >= n_vars else "trf"

    for _ in range(max_restarts):
        x0 = rng.normal(0.0, 0.1, n_vars)
        try:
            res = least_squares(
                _objective_full,
                x0,
                args=(mat, k, m, n),
                method=method,
                max_nfev=max_nfev,
                ftol=opt_ftol,
                xtol=opt_xtol,
                gtol=opt_gtol,
            )
        except (ValueError, RuntimeError, FloatingPointError):
            continue

        if not res.success and res.cost > best_err:
            continue

        A_factors, B_factors = _build_factors(res.x, k, m, n)
        err = _reconstruction_error(mat, A_factors, B_factors)
        if err < best_err:
            best_err = err
            best_A = A_factors
            best_B = B_factors
        if best_err < tol:
            break

    return best_A, best_B, best_err


# ---------------------------------------------------------------------------
# Convenience dispatcher (least-squares only)
# ---------------------------------------------------------------------------


def find_psd_factorization(
    mat: np.ndarray,
    k: int,
    *,
    tol: float = 1e-7,
    max_restarts: int = 20,
    max_nfev: int = 1000,
    seed: int = 0,
    opt_ftol: float = 1e-12,
    opt_xtol: float = 1e-12,
    opt_gtol: float = 1e-12,
):
    """Run a numerical PSD factorization search for candidate rank k.

    Uses the least-squares Cholesky-factor method only.

    Parameters
    ----------
    mat : (m, n) ndarray
        Nonnegative matrix.
    k : int
        Candidate PSD rank (size of the PSD factors).
    tol : float
        Relative reconstruction tolerance. Success if err < tol.
    max_restarts : int
        Number of random restarts (required to mitigate local minima).
    max_nfev : int
        Maximum number of function evaluations per restart.
    seed : int
        RNG seed for reproducibility.
    opt_ftol, opt_xtol, opt_gtol : float
        Optimizer termination tolerances, separate from ``tol``.

    Returns
    -------
    A_factors, B_factors, err
        Lists of k x k PSD factors and the relative reconstruction error.
        Returns (None, None, inf) if no factorization was found.
    """
    return _find_psd_factorization_least_squares(
        mat,
        k,
        tol=tol,
        max_restarts=max_restarts,
        max_nfev=max_nfev,
        seed=seed,
        opt_ftol=opt_ftol,
        opt_xtol=opt_xtol,
        opt_gtol=opt_gtol,
    )
