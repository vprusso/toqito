"""Symmetric projection operator produces a projection onto a symmetric subspace."""

from math import comb

import numpy as np
from scipy import sparse


def _type_classes(dim: int, level: int) -> tuple[np.ndarray, np.ndarray]:
    """Return the type class of each basis state of ``level`` copies of a ``dim``-dimensional space and the class sizes.

    Two basis states are in the same class when their digits are permutations of each other. Classes are numbered in
    lexicographic order of their sorted digits.
    """
    digits = np.indices((dim,) * level).reshape(level, -1).T
    # Encode the sorted digits as integers so the classes are found by a one-dimensional `np.unique`, which is much
    # faster than comparing rows.
    keys = np.sort(digits, axis=1) @ dim ** np.arange(level)
    _, col, counts = np.unique(keys, return_inverse=True, return_counts=True)
    return col, counts


def _symmetric_isometry(dim: int, level: int) -> sparse.csr_array:
    r"""Return a sparse isometry onto the symmetric subspace of \((\mathbb{C}^{d})^{\otimes k}\).

    Column \(j\) is the normalized uniform superposition of all computational basis states
    whose digits are a permutation of the \(j\)-th multiset, so \(V^T V = \mathbb{I}\) and
    \(V V^T\) is the projector onto the symmetric subspace. Every basis state belongs to exactly
    one multiset, so the matrix has a single nonzero entry per row.
    """
    col, counts = _type_classes(dim, level)
    vals = 1 / np.sqrt(counts[col])
    return sparse.csr_array((vals, (np.arange(dim**level), col)), shape=(dim**level, comb(dim + level - 1, level)))


def symmetric_projection(dim: int, p_val: int = 2, partial: bool = False) -> np.ndarray:
    r"""Produce the projection onto the symmetric subspace [@chen2014symmetric].

    For a complex Euclidean space \(\mathcal{X}\) and a positive integer \(n\), the projection onto the
    symmetric subspace is given by

    \[
        \frac{1}{n!} \sum_{\pi \in S_n} W_{\pi}
    \]

    where \(W_{\pi}\) is the swap operator and where \(S_n\) is the symmetric group on \(n\) symbols.

    Produces the orthogonal projection onto the symmetric subspace of `p_val` copies of `dim`-dimensional space.
    If `partial = True`, then the symmetric projection (PS) isn't the orthogonal projection itself, but rather a matrix
    whose columns form an orthonormal basis for the symmetric subspace (and hence the PS * PS' is the orthogonal
    projection onto the symmetric subspace).

    This function was adapted from the QETLAB package [@qetlablink].

    Args:
        dim: The dimension of the local systems.
        p_val: Default value of 2.
        partial: Default value of 0.

    Returns:
        Projection onto the symmetric subspace.

    Raises:
        ValueError: If `dim` is less than 1, or `p_val` is less than 1.

    Examples:
        The \(2\)-dimensional symmetric projection with \(p=1\) is given as \(2\)-by-\(2\) identity matrix

        \[
            \begin{pmatrix}
                1 & 0 \\
                0 & 1
            \end{pmatrix}.
        \]

        Using `|toqito⟩`, we can see this gives the proper result.

        ```python exec="1" source="above" result="text"
        from toqito.perms import symmetric_projection

        print(symmetric_projection(2, 1))
        ```


        When \(d = 2\) and \(p = 2\) we have that

        \[
            \begin{pmatrix}
                1 & 0 & 0 & 0 \\
                0 & 1/2 & 1/2 & 0 \\
                0 & 1/2 & 1/2 & 0 \\
                0 & 0 & 0 & 1
            \end{pmatrix}.
        \]

        Using `|toqito⟩` we can see this gives the proper result.

        ```python exec="1" source="above" result="text"
        from toqito.perms import symmetric_projection

        print(symmetric_projection(dim=2))
        ```

    """
    if dim < 1:
        raise ValueError("InvalidDim: `dim` must be at least 1.")
    if p_val < 1:
        raise ValueError("InvalidPVal: `p_val` must be at least 1.")

    if p_val == 1:
        return np.eye(dim)

    # Averaging the permutation operators gives entry 1/|T| at every pair of basis states in the same type class T
    # (the basis states whose digits are permutations of each other) and 0 elsewhere, which is V V^T for the isometry
    # V whose columns are the normalized indicator vectors of the type classes. Reading the projector off the classes
    # avoids the sum over all p_val! permutations, and V itself is the orthonormal basis that `partial` returns, so no
    # SVD is needed either.
    col, counts = _type_classes(dim, p_val)
    if partial:
        isometry = np.zeros((dim**p_val, len(counts)))
        isometry[np.arange(dim**p_val), col] = 1 / np.sqrt(counts[col])
        return isometry
    return np.where(col[:, np.newaxis] == col, 1 / counts[col][:, np.newaxis], 0.0)
