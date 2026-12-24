"""Checks if the matrix is totally positive."""

from itertools import combinations

import numpy as np


def is_totally_positive(
    mat: np.ndarray,
    rtol: float = 0.0,
    atol: float = 1e-6,
    sub_sizes: list | None = None,
) -> bool:
    r"""Determine whether a matrix is totally positive [@wikipediatotallypositive].

    A totally positive matrix is a square matrix where all the minors are positive. Equivalently, the determinant of
    every square submatrix is a positive number.

    By default, all minors are checked at once: they are positive exactly when the pivots of the Neville elimination of
    the matrix and of its transpose are [@gasca1992total]. With `sub_sizes`, the minors of those sizes are computed one
    by one.

    Args:
        mat: Matrix to check.
        rtol: Without `sub_sizes`, the cutoff for a pivot, relative to the entry of `mat` in the same position, where
            ``0.0`` (the default) stands for ``1e-13``. With `sub_sizes`, a tolerance for the entries, relative to the
            largest one.
        atol: Without `sub_sizes`, the largest imaginary part allowed, relative to the largest entry. With `sub_sizes`,
            an absolute tolerance for the entries and the larger minors. Defaults to ``1e-6``.
        sub_sizes: List of sizes of submatrices to consider. Default is all sizes up to `min(mat.shape)`.

    Returns:
        Return `True` if matrix is totally positive, and `False` otherwise.

    Raises:
        ValueError: If `mat` is empty.

    Examples:
        Consider the matrix

        \[
            X = \begin{pmatrix}
                5 & 2 \\
                2 & 1
            \end{pmatrix}
        \]

        To determine if this matrix is totally positive, we need to check the positivity of all of its minors. The 1x1
        minors are simply the individual entries of the matrix. For \(X\), these are

        \[
            \begin{equation}
                \begin{aligned}
                    X_{1,1} &= 5 \\
                    X_{1,2} &= 2 \\
                    X_{2,1} &= 2 \\
                    X_{2,2} &= 1 \\
                \end{aligned}
            \end{equation}
        \]

        Each of these entries is positive. There is only one 2x2 minor in this case, which is the determinant of
        the entire matrix \(X\). The determinant of \(X\) is calculated as:

        \[
            \text{det}(X) = 5 \times 1 - 2 \times 2 = 5 - 4 = 1
        \]

        Our function indicates that this matrix is indeed totally positive.

        ```python exec="1" source="above" result="text"
        import numpy as np
        from toqito.matrix_props import is_totally_positive

        A = np.array([[5, 2], [2, 1]])

        print(is_totally_positive(A))
        ```

        However, the following example matrix \(B\) defined as

        \[
            B = \begin{pmatrix}
                    1 & 2 \\
                    3 & 4
                \end{pmatrix}
        \]

        is not totally positive. The determinant of \(B\) is calculated as:

        \[
            \text{det}(B) = 1 \times 4 - 2 \times 3 = 4 - 6 = -2
        \]

        Since the determinant is negative, \(B\) is not totally positive.

        ```python exec="1" source="above" result="text"
        import numpy as np
        from toqito.matrix_props import is_totally_positive

        B = np.array([[1, 2], [3, 4]])

        print(is_totally_positive(B))
        ```

    """
    if mat.size == 0:
        raise ValueError("Cannot determine total positivity of an empty matrix.")

    if sub_sizes is None:
        if np.any(np.abs(np.imag(mat)) > atol * np.abs(mat).max()):
            return False
        real_mat = np.real(mat).astype(float, copy=False)
        if not np.all(real_mat > 0):
            return False
        tol = rtol if rtol > 0 else 1e-13
        return _neville_positive(real_mat, tol) and _neville_positive(real_mat.T, tol)

    dims = mat.shape

    # Entries must be above the combined relative/absolute threshold to count as positive.
    thresh = atol + rtol * np.abs(mat).max()

    for j in sub_sizes:
        # Handle 1x1 determinants separately.
        if j == 1:
            if np.any(np.real(mat) < thresh) or np.any(np.abs(np.imag(mat)) > thresh):
                return False

        # Handle larger determinants.
        else:
            sub_ind_r = list(combinations(range(dims[0]), j))
            sub_ind_c = list(combinations(range(dims[1]), j)) if dims[0] != dims[1] else sub_ind_r

            for kr in sub_ind_r:
                for kc in sub_ind_c:
                    d = np.linalg.det(mat[np.ix_(kr, kc)])
                    if d < atol or abs(np.imag(d)) > atol:
                        return False
    return True


def _neville_positive(a: np.ndarray, tol: float) -> bool:
    """Check whether every pivot of the Neville elimination of `a` is above `tol` times the entry it started from."""
    scale, work = a, a.astype(float, copy=True)
    for k in range(min(work.shape)):
        if np.any(work[k:, k] <= tol * scale[k:, k]):
            return False
        work[k + 1 :, k:] -= (work[k + 1 :, k] / work[k:-1, k])[:, None] * work[k:-1, k:]
    return True
