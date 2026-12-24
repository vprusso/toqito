"""Shared internal helper for functions that need a factor of a positive semidefinite matrix."""

import numpy as np


def _psd_factor(mat: np.ndarray) -> np.ndarray:
    r"""Return a matrix \(A\) with \(A A^* = \) `mat` for a Hermitian positive semidefinite `mat`.

    The columns of \(A\) are the eigenvectors of `mat` scaled by the square roots of their eigenvalues. Eigenvalues
    that are zero up to rounding error are dropped together with their eigenvectors, so \(A\) has as many columns as
    the numerical rank of `mat`.

    Dropping them matters to callers that go on to take singular values. An eigenvalue that should be zero comes
    back from `numpy.linalg.eigh` as rounding noise of either sign, around \(10^{-16}\) for a density matrix. Kept
    and clipped at zero, a positive one would add a column of norm \(10^{-8}\) to \(A\).

    The cutoff is relative to the largest eigenvalue \(\lambda_{\max}\): an eigenvalue is kept when it exceeds
    \(10 n \varepsilon \lambda_{\max}\) for an \(n \times n\) matrix and machine epsilon \(\varepsilon\). That is
    ten times the cutoff of `numpy.linalg.matrix_rank`. The extra factor is for small matrices, where the noise is
    as large as that cutoff: among random pure qubit states, about one in a million has its zero eigenvalue
    returned just above \(2 \varepsilon \lambda_{\max}\).
    """
    eigvals, eigvecs = np.linalg.eigh(mat)
    keep = eigvals > 10 * len(eigvals) * np.finfo(eigvals.dtype).eps * eigvals[-1]
    return eigvecs[:, keep] * np.sqrt(eigvals[keep])
