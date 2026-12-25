"""Calculates the positive semidefinite rank of a nonnegative matrix."""

from __future__ import annotations

import numpy as np

from toqito.matrix_props import is_nonnegative, is_square
from toqito.matrix_props._psd_rank_prototype import (
    _find_psd_factorization_least_squares,
    _psd_rank_lower_bound,
)


def positive_semidefinite_rank(mat: np.ndarray, max_rank: int = 10) -> int | None:
    r"""Compute the positive semidefinite rank (PSD rank) of a nonnegative matrix.

    The PSD rank of a nonnegative matrix \(M \in \mathbb{R}_{\geq 0}^{m \times n}\)
    is the smallest integer \(k\) such that there exist positive semidefinite
    matrices \(A_1, \dots, A_m\) and \(B_1, \dots, B_n\), each of size
    \(k \times k\), satisfying

    \[
        M_{ij} = \operatorname{Tr}(A_i B_j).
    \]

    The definition follows [@fawzi2015positive]. This function searches for a
    PSD factorization of increasing size \(k\) using a numerical nonlinear
    least-squares method over Cholesky factors \(A_i = L_i L_i^\top\),
    \(B_j = R_j R_j^\top\).

    .. note::

        Computing the PSD rank exactly is hard in general. The value returned
        by this function is a *numerical candidate rank* (an upper bound on
        the true PSD rank), not a rigorous certificate of minimality. A return
        value of ``None`` means that no factorization was found within
        ``max_rank`` and the optimization budget; it does not certify
        mathematical infeasibility.

    Args:
        mat: Matrix of interest. Must be nonnegative and square.
        max_rank: The maximum rank to check (default is 10).

    Returns:
        The positive semidefinite rank if found within `max_rank`, or `None`
        otherwise.

    Raises:
        ValueError: If `mat` is not nonnegative, or is not square.

    Examples:
        As an example (Equation 21 from [@heinosaari2024can]), the PSD rank of
        the following matrix

        \[
            A = \frac{1}{2}
            \begin{pmatrix}
                0 & 1 & 1 \\
                1 & 0 & 1 \\
                1 & 1 & 0
            \end{pmatrix}
        \]

        is known to be \(\text{rank}_{\text{PSD}}(A) = 2\).

        ```python exec="1" source="above" result="text"
        import numpy as np
        from toqito.matrix_props import positive_semidefinite_rank

        A = 1/2 * np.array([[0, 1, 1], [1, 0, 1], [1, 1, 0]])
        print(positive_semidefinite_rank(A))
        ```

        The PSD rank of the identity matrix is the dimension of the matrix
        [@fawzi2015positive].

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
    m, n = mat.shape

    # Zero matrix: PSD rank 0 by convention (matches nonnegative_rank).
    if not np.any(mat):
        return 0

    # Normalize by the largest entry to keep the optimization well-scaled.
    # PSD rank is invariant under positive scaling, so this does not change
    # the answer.
    mat = mat / mat.max()

    # Theoretical lower bound: rank(M) <= k(k+1)/2, so
    # k >= ceil((sqrt(8*rank(M)+1) - 1)/2).
    lower_bound = max(1, _psd_rank_lower_bound(mat))

    for k in range(lower_bound, max_rank + 1):
        _, _, err = _find_psd_factorization_least_squares(
            mat,
            k,
            tol=1e-6,
            max_restarts=5,
            max_nfev=2000,
            seed=42,
        )
        if err < 1e-6:
            return k
    return None
