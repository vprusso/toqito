"""Calculates the positive semidefinite rank of a nonnegative matrix."""

import numpy as np
from scipy.optimize import least_squares

from toqito.matrix_props import is_nonnegative, is_square


def positive_semidefinite_rank(mat: np.ndarray, max_rank: int = 10) -> int | None:
    r"""Compute the positive semidefinite rank (PSD rank) of a nonnegative matrix.

    The PSD rank of an \(n \times n\) nonnegative matrix \(M\) is the smallest integer \(k\) such that there are real
    positive semidefinite \(k \times k\) matrices \(A_1, \ldots, A_n\) and \(B_1, \ldots, B_n\) with

    \[
        M_{ij} = \operatorname{Tr}(A_i B_j)
    \]

    for all \(i\) and \(j\) [@fawzi2015positive]. It is at most \(n\).

    This function starts from a lower bound and searches for such matrices for increasing values of \(k\), using
    nonlinear least squares from several starting points.

    Args:
        mat: Matrix of interest.
        max_rank: The maximum rank to check (default is 10).

    Returns:
        An upper bound on the PSD rank, or `None` if no factorization was found within `max_rank`. The search can miss
        a feasible smaller rank. The rank of the zero matrix is 0.

    Raises:
        ValueError: If `mat` is not nonnegative, or is not square.

    Examples:
        As an example (Equation 21 from [@heinosaari2024can]), the PSD rank of the following matrix

        \[
            A = \frac{1}{2}
            \begin{pmatrix}
                0 & 1 & 1 \\
                1 & 0 & 1 \\
                1 & 1 & 0
            \end{pmatrix}
        \]

        is known to be \(2\).

        ```python exec="1" source="above" result="text"
        import numpy as np
        from toqito.matrix_props import positive_semidefinite_rank

        A = 1/2 * np.array([[0, 1, 1], [1,0,1], [1,1,0]])

        print(positive_semidefinite_rank(A))
        ```

        The PSD rank of the identity matrix is the dimension of the matrix [@fawzi2015positive].

        ```python exec="1" source="above" result="text"
        import numpy as np
        from toqito.matrix_props import positive_semidefinite_rank

        print(positive_semidefinite_rank(np.identity(3)))
        ```

    """
    if not is_nonnegative(mat):
        raise ValueError("Matrix must be nonnegative.")
    if not is_square(mat):
        raise ValueError("Matrix must be square.")

    mat = np.asarray(mat, dtype=float)
    # Zero rows and columns do not change the rank.
    mat = mat[mat.any(axis=1)][:, mat.any(axis=0)]
    if mat.size == 0:
        return 0

    # Scaling a row or a column by a positive number does not change the rank.
    mat = mat / mat.sum(axis=1, keepdims=True)
    mat = mat / mat.sum(axis=0)

    # Symmetric k x k matrices form a space of dimension k(k + 1)/2, so the rank of `mat` is at most that.
    dimension_bound = (np.sqrt(8 * np.linalg.matrix_rank(mat) + 1) - 1) / 2
    # With unit column sums, mat[i, j] is the probability of outcome i for state j under some measurement in dimension
    # k. Its operators sum to the identity, which has trace k, so the largest entries of the rows add up to at most k.
    measurement_bound = mat.max(axis=1).sum()
    lower_bound = int(np.ceil(max(dimension_bound, measurement_bound) - 1e-9))

    # The matrices diag(mat[i]) and e_j e_j^T, or the same for the transpose, give a factorization of size `limit`.
    limit = min(mat.shape)
    for k in range(lower_bound, min(max_rank, limit) + 1):
        if k == limit or _has_psd_factorization(mat, k):
            return k
    return None


def _has_psd_factorization(mat: np.ndarray, k: int, tol: float = 1e-6, restarts: int = 5) -> bool:
    """Search for real `k x k` matrices with `Tr(X_i X_i^T Y_j Y_j^T) = mat[i, j]` by nonlinear least squares."""
    rows, cols = mat.shape

    def unpack(factors: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        factors = factors.reshape(rows + cols, k, k)
        return factors[:rows], factors[rows:]

    def residual(factors: np.ndarray) -> np.ndarray:
        x, y = unpack(factors)
        return (np.einsum("iab,jac->ijbc", x, y) ** 2).sum(axis=(2, 3)).ravel() - mat.ravel()

    def jacobian(factors: np.ndarray) -> np.ndarray:
        x, y = unpack(factors)
        jac = np.zeros((rows, cols, rows + cols, k, k))
        i, j = np.ogrid[:rows, :cols]
        jac[i, j, i] = 2 * np.einsum("jab,jcb,icd->ijad", y, y, x)
        jac[i, j, rows + j] = 2 * np.einsum("iab,icb,jcd->ijad", x, x, y)
        return jac.reshape(rows * cols, -1)

    rng = np.random.default_rng(0)
    # This spread makes the entries of the starting product about as large as those of `mat`.
    spread = (mat.mean() / k**3) ** 0.25
    for _ in range(restarts):
        start = rng.normal(scale=spread, size=(rows + cols) * k * k)
        solution = least_squares(residual, start, jac=jacobian, ftol=1e-12, xtol=1e-12, gtol=1e-12, max_nfev=1000)
        if np.sqrt(2 * solution.cost) < tol * np.linalg.norm(mat):
            return True
    return False
