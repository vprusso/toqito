"""Shared numerics of the conditional Rényi entropies."""

import numpy as np
from scipy.linalg import qr


def eigenvector_amplitudes(rho: np.ndarray, rho_b: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    r"""Expand the eigenvectors of a bipartite state in the eigenbasis of its marginal on the second subsystem.

    Args:
        rho: The bipartite state.
        rho_b: Its marginal on the second subsystem.

    Returns:
        The positive eigenvalues \(r_i\) of `rho`, the positive eigenvalues \(b_j\) of `rho_b`, both in ascending order,
        and the array whose entry `[j, a, i]` is the component of the \(i\)-th eigenvector of `rho` along
        \(|a\rangle \otimes |b_j\rangle\).

    """
    r_vals, r_vecs = _positive_eigenpairs(rho)
    b_vals, b_vecs = _positive_eigenpairs(rho_b)
    amplitudes = np.einsum("bj,abi->jai", b_vecs.conj(), r_vecs.reshape(-1, len(rho_b), len(r_vals)))
    # Large powers of the eigenvalues would amplify components that are only rounding error.
    amplitudes[np.abs(amplitudes) < 100 * len(rho) * np.finfo(float).eps] = 0
    return r_vals, b_vals, amplitudes


def graded_singular_values(mat: np.ndarray) -> np.ndarray:
    """Return the nonzero singular values of a matrix whose rows or columns differ in size by many orders of magnitude.

    A QR decomposition with sorted rows and pivoted columns comes first, which keeps the small singular values accurate.
    """
    mat = mat[np.argsort(-np.max(np.abs(mat), axis=1))]
    sing_vals = np.linalg.svd(qr(mat, mode="r", pivoting=True)[0], compute_uv=False)
    return sing_vals[sing_vals > 0]


def _positive_eigenpairs(mat: np.ndarray, tol: float = 1e-12) -> tuple[np.ndarray, np.ndarray]:
    """Return the eigenvalues above `tol` times the largest one, and their eigenvectors."""
    eigvals, eigvecs = np.linalg.eigh((mat + mat.conj().T) / 2)
    positive = eigvals > tol * eigvals[-1]
    return eigvals[positive], eigvecs[:, positive]
