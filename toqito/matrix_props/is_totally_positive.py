"""Checks if the matrix is totally positive."""

from itertools import combinations

import numpy as np


def is_totally_positive(
    mat: np.ndarray,
    rtol: float = 0.0,
    atol: float = 1e-15,
    sub_sizes: list | None = None,
) -> bool:
    r"""Determine whether a matrix is totally positive [@wikipediatotallypositive].

    A matrix is totally positive when all its minors are positive. Equivalently, the determinant of
    every square submatrix is a positive number.

    Args:
        mat: Matrix to check.
        rtol: Relative tolerance applied (against the largest matrix entry) when testing whether
            entries are positive. Defaults to ``0.0``.
        atol: Tolerance for determinants after scaling each row to unit length (default 1e-15).
            For individual entries this bounds the imaginary component.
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

    rows, cols = mat.shape

    def positive_minor(block: np.ndarray) -> bool:
        """Divide out a positive scale per row before comparing determinants."""
        scales = np.max(np.abs(block), axis=1, keepdims=True)
        if np.any(scales == 0):
            return False
        normalized = block / scales
        det = np.linalg.det(normalized / np.linalg.norm(normalized, axis=1, keepdims=True))
        return bool(det.real > atol and abs(det.imag) <= atol)

    if sub_sizes is None:
        # The initial minors characterize strict total positivity. Each is
        # the largest contiguous square ending at (row, col) touching the top or left.
        threshold = rtol * np.abs(mat).max()
        if np.any(mat.real <= threshold) or np.any(np.abs(mat.imag) > atol):
            return False
        for row in range(1, rows):
            for col in range(1, cols):
                offset = min(row, col)
                if not positive_minor(mat[row - offset : row + 1, col - offset : col + 1]):
                    return False
        return True

    # The initial-minor criterion requires all orders. A subset still needs every requested minor.
    for size in sub_sizes:
        if size == 1:
            if np.any(mat.real <= rtol * np.abs(mat).max()) or np.any(np.abs(mat.imag) > atol):
                return False
            continue
        for row_indices in combinations(range(rows), size):
            for col_indices in combinations(range(cols), size):
                if not positive_minor(mat[np.ix_(row_indices, col_indices)]):
                    return False
    return True
