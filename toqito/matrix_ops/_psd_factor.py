"""Shared internal helper for functions that need a factor of a positive semidefinite matrix."""

import numpy as np


def _psd_factor(mat: np.ndarray) -> np.ndarray:
    r"""Return a matrix \(A\) with \(A A^* = \) `mat` for a Hermitian positive semidefinite `mat`.

    The columns of \(A\) are the eigenvectors of `mat` scaled by the square roots of their eigenvalues. An eigenvalue of
    at most \(10 n \varepsilon \lambda_{\max}\), for an \(n \times n\) matrix with largest eigenvalue
    \(\lambda_{\max}\) and machine epsilon \(\varepsilon\), counts as zero and is dropped with its eigenvector.
    Rounding error can return a zero eigenvalue as \(10^{-16}\), which would add a column of norm \(10^{-8}\).

    The cutoff is ten times that of `numpy.linalg.matrix_rank`, which the rounding error can exceed for a small `mat`.
    """
    eigvals, eigvecs = np.linalg.eigh(mat)
    keep = eigvals > 10 * len(eigvals) * np.finfo(eigvals.dtype).eps * eigvals[-1]
    return eigvecs[:, keep] * np.sqrt(eigvals[keep])
