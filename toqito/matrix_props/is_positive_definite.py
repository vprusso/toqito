"""Checks if the matrix is a positive definite matrix."""

import numpy as np

from toqito.matrix_props import is_hermitian


def is_positive_definite(mat: np.ndarray, rtol: float = 1e-05, atol: float = 1e-08) -> bool:
    r"""Check if matrix is positive definite (PD) [@wikipediadefinite].

    A Hermitian matrix is reported as positive definite when its smallest eigenvalue
    \(\lambda_{\min}\) satisfies

    \[
        \lambda_{\min} > \text{atol} + \text{rtol} \cdot \max_i |\lambda_i|,
    \]

    so a matrix that is singular to within the tolerances, such as a rank-deficient
    projector, is not positive definite.

    Args:
        mat: Matrix to check.
        rtol: The relative tolerance parameter (default 1e-05).
        atol: The absolute tolerance parameter (default 1e-08).

    Returns:
        Return `True` if matrix is positive definite, and `False` otherwise.

    Examples:
        Consider the following matrix

        \[
            A = \begin{pmatrix}
                    2 & -1 & 0 \\
                    -1 & 2 & -1 \\
                    0 & -1 & 2
                \end{pmatrix}
        \]

        our function indicates that this is indeed a positive definite matrix.

        ```python exec="1" source="above" result="text"
        import numpy as np
        from toqito.matrix_props import is_positive_definite

        A = np.array([[2, -1, 0], [-1, 2, -1], [0, -1, 2]])

        print(is_positive_definite(A))
        ```

        Alternatively, the following example matrix \(B\) defined as

        \[
            B = \begin{pmatrix}
                    -1 & -1 \\
                    -1 & -1
                \end{pmatrix}
        \]

        is not positive definite.

        ```python exec="1" source="above" result="text"
        import numpy as np
        from toqito.matrix_props import is_positive_definite

        B = np.array([[-1, -1], [-1, -1]])

        print(is_positive_definite(B))
        ```

        A singular positive semidefinite matrix, such as the projector onto
        \(|+\rangle = (|0\rangle + |1\rangle) / \sqrt{2}\), is not positive definite either.

        ```python exec="1" source="above" result="text"
        import numpy as np
        from toqito.matrix_props import is_positive_definite

        plus = np.full((2, 2), 0.5)

        print(is_positive_definite(plus))
        ```

        !!! See Also
            [`is_positive_semidefinite`][toqito.matrix_props.is_positive_semidefinite.is_positive_semidefinite]

    """
    if not is_hermitian(mat, rtol, atol):
        return False
    # A Cholesky factorization is not a reliable test here: for a singular
    # matrix it succeeds or fails depending on the sign of the rounding error
    # in the last pivot. Compare the smallest eigenvalue with the tolerances
    # instead, so that a matrix that is singular to within them is rejected.
    evals = np.linalg.eigvalsh(mat)
    if evals.size == 0:
        return True
    return bool(evals[0] > atol + rtol * np.abs(evals).max())
