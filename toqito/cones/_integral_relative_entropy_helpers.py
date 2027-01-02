"""Numeric helpers for integral relative-entropy sandwich grids."""

import cvxpy
import numpy as np
from scipy.linalg import LinAlgError, eig, eigh


def _generalized_eigenvalues(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Return real generalized eigenvalues for the pencil ``(a, b)``."""
    try:
        return np.real(eigh(a, b, check_finite=False)[0])
    except LinAlgError:
        return np.real(eig(a, b, left=False, right=False)[0])


def _compress_to_second_support(rho: np.ndarray, sigma: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Compress both PSD matrices to the support of ``sigma``, which must contain the support of ``rho``."""
    eigvals, eigvecs = np.linalg.eigh((sigma + sigma.conj().T) / 2)
    support = eigvals > 1e-12 * eigvals[-1]
    if np.all(support):
        return rho, sigma
    kernel = eigvecs[:, ~support]
    if np.trace(kernel.conj().T @ rho @ kernel).real > 1e-9 * np.trace(rho).real:
        raise ValueError("The relative entropy is infinite because the support of X is not contained in that of Y.")
    basis = eigvecs[:, support]
    return basis.conj().T @ rho @ basis, basis.conj().T @ sigma @ basis


def _sandwich_parameters(
    rho: np.ndarray,
    sigma: np.ndarray,
    epsilon_dec: float = 1e-2,
) -> tuple[float, float]:
    r"""Return sandwich bounds \(\mu\) and \(\lambda\) for PSD matrices \(X\) and \(Y\).

    A singular \(X\) gives the exact endpoint \(\mu = 0\), which Corollary 1 of
    [@kossmann2024optimisingrelativeentropy] excludes. The remark following that
    corollary instead applies the method on \([\varepsilon, \lambda]\), leaving an
    error of at most \(\varepsilon \mathrm{tr}(Y)\) on the omitted \([0, \varepsilon]\).

    Generalized eigenvalues are undefined on a common kernel, so a singular \(Y\) is handled by
    compressing both matrices to its support. This does not change \(D(X\|Y)\).
    """
    rho, sigma = _compress_to_second_support(rho, sigma)
    try:
        w_xy = _generalized_eigenvalues(rho, sigma)
    except LinAlgError as exc:
        raise ValueError("Failed to compute sandwich parameters from generalized eigenvalues.") from exc
    finite_xy = w_xy[np.isfinite(w_xy)]
    if finite_xy.size == 0:
        raise ValueError("Failed to compute sandwich parameters from generalized eigenvalues.")
    lam = float(np.max(finite_xy))
    mu = float(np.min(finite_xy))
    if mu <= 0:
        mu = float(epsilon_dec)
    return mu, lam


def _make_grid(mu: float, lam: float, epsilon: float) -> np.ndarray:
    r"""Make a grid of points for the integral representation of the relative entropy.

    The first point of the grid is set to \(\mu\). For the k-th point \(t_k\), where
    \(k \gt 1\), \(t_k = t_{k-1} + \sqrt{8 \epsilon t_{k-1}}\).

    This formula yields \(O(\sqrt{\lambda/\epsilon})\) points in the grid.
    """
    if not np.isfinite(epsilon) or epsilon <= 0:
        raise ValueError("epsilon_dec must be finite and strictly positive.")
    grid = [mu]
    curr = mu + np.sqrt(epsilon * mu * 8)
    while curr < lam:
        if curr <= grid[-1]:
            raise ValueError("epsilon_dec is too small to advance the grid.")
        grid.append(curr)
        curr = curr + np.sqrt(epsilon * 8 * curr)
    return np.array(grid + [lam])


def _make_delta(t: np.ndarray) -> np.ndarray:
    r"""Make the delta coefficients for the integral representation.

    The first coefficient also covers \([0, t_0]\), so that the upper bound holds for a singular \(X\). There,
    \(\mathrm{tr}^+(sY - X)\) is convex in \(s\) and zero at \(s = 0\), so its integral against \(ds/s\) is at most
    \(\mathrm{tr}^+(t_0 Y - X)\). This is zero when \(t_0 Y \leq X\).
    """
    delta = np.zeros(len(t))
    delta[0] = t[0] * (1 + t[0] / (t[1] - t[0])) * np.log(t[1] / t[0])
    delta[-1] = t[-1] * (1 - (np.log(t[-1] / t[-2]) * t[-2] / (t[-1] - t[-2])))
    for i in range(1, len(t) - 1):
        delta[i] = t[i] * (
            (1 + t[i] / (t[i + 1] - t[i])) * np.log(t[i + 1] / t[i])
            - t[i - 1] * np.log(t[i] / t[i - 1]) / (t[i] - t[i - 1])
        )
    return delta


def _make_gamma(t: np.ndarray) -> np.ndarray:
    r"""Make the gamma coefficients for the integral representation, equal to \(-\delta_k / t_k\)."""
    gamma = np.zeros(len(t))
    gamma[0] = -1 * (1 + t[0] / (t[1] - t[0])) * np.log(t[1] / t[0])
    gamma[-1] = -1 * (1 - t[-2] * np.log(t[-1] / t[-2]) / (t[-1] - t[-2]))
    for i in range(1, len(t) - 1):
        gamma[i] = -1 * (
            (1 + t[i] / (t[i + 1] - t[i])) * np.log(t[i + 1] / t[i])
            - np.log(t[i] / t[i - 1]) * t[i - 1] / (t[i] - t[i - 1])
        )
    return gamma


def _integral_correction(mat_x: cvxpy.Expression, mat_y: cvxpy.Expression, lam: float) -> cvxpy.Expression:
    r"""Return the terms outside the integral, \(\mathrm{tr}(X) (\log\lambda + 1) - \lambda \mathrm{tr}(Y)\)."""
    return float(np.log(lam) + 1) * cvxpy.trace(mat_x) - float(lam) * cvxpy.trace(mat_y)


def _require_valid_sandwich(mu: float, lam: float) -> None:
    if mu <= 0 or lam <= mu:
        raise ValueError(
            "The integral representation requires 0 < mu < lambda. "
            "This typically means the matrices are too close for the bound "
            "(support of X may not be contained in support of Y)."
        )


def _numeric_pair_for_sandwich(
    mat_x: cvxpy.Expression,
    mat_y: cvxpy.Expression,
) -> tuple[np.ndarray, np.ndarray]:
    if mat_x.value is None or mat_y.value is None:
        raise ValueError(
            "Sandwich parameters require numeric `.value` on mat_x and mat_y, or pass mu and lam explicitly."
        )
    return np.asarray(mat_x.value), np.asarray(mat_y.value)
