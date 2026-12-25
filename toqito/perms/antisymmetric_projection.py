"""Antisymmetric projection operator produces an orthogonal projection onto an anti-symmetric subspace."""

import math

import numpy as np


def _antisymmetric_basis(dim: int, level: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    r"""Return the entries of an orthonormal basis of the antisymmetric subspace of \((\mathbb{C}^{d})^{\otimes k}\).

    Basis vector \(j\) is the normalized antisymmetrization of the \(j\)-th set of ``level`` distinct digits: the
    basis state whose digits are that set in the order given by a permutation \(\pi\) has coefficient
    \(\operatorname{sgn}(\pi) / \sqrt{k!}\). Basis states with a repeated digit have no component in the subspace.
    Returns the rows (basis states) carrying a nonzero entry, the basis vector each belongs to, and the entries.
    """
    digits = np.indices((dim,) * level).reshape(level, -1).T
    sorted_digits = np.sort(digits, axis=1)
    rows = np.flatnonzero(np.all(np.diff(sorted_digits, axis=1) > 0, axis=1))
    _, col = np.unique(sorted_digits[rows] @ dim ** np.arange(level), return_inverse=True)
    # The sign of the permutation that sorts a tuple of distinct digits is the parity of its inversions.
    distinct = digits[rows]
    inversions = sum((distinct[:, i] > distinct[:, j]).astype(int) for i in range(level) for j in range(i + 1, level))
    vals = (1 - 2 * (inversions % 2)) / np.sqrt(math.factorial(level))
    return rows, col, vals


def antisymmetric_projection(dim: int, p_param: int = 2, partial: bool = False) -> np.ndarray:
    r"""Produce the projection onto the antisymmetric subspace [@wikipediaantisymmetric].

    Produces the orthogonal projection onto the anti-symmetric subspace of `p_param` copies of
    `dim`-dimensional space. If `partial = True`, then the antisymmetric projection (PA) isn't the
    orthogonal projection itself, but rather a matrix whose columns form an orthonormal basis for the antisymmetric
    subspace (and hence PA * PA' is the orthogonal projection onto the antisymmetric subspace.)

    Args:
        dim: The dimension of the local systems.
        p_param: Default value of 2.
        partial: Default value of 0.

    Returns:
        Projection onto the antisymmetric subspace.

    Raises:
        ValueError: If `dim` or `p_param` is less than 1.

    Examples:
        The \(2\)-dimensional antisymmetric projection with \(p=1\) is given as
        \(2\)-by-\(2\) identity matrix

        \[
            A_{2,1} =
            \begin{pmatrix}
                1 & 0 \\
                0 & 1
            \end{pmatrix}.
        \]

        Using `|toqito⟩`, we can see this gives the proper result.

        ```python exec="1" source="above" result="text"
        from toqito.perms import antisymmetric_projection

        print(antisymmetric_projection(2, 1))
        ```

        When the \(p\) value is greater than the dimension of the antisymmetric projection, this just gives the matrix
        consisting of all zero entries. For instance, when \(d = 2\) and \(p = 3\) we have that

        \[
            A_{2, 3} =
            \begin{pmatrix}
                0 & 0 & 0 & 0 & 0 & 0 & 0 & 0 \\
                0 & 0 & 0 & 0 & 0 & 0 & 0 & 0 \\
                0 & 0 & 0 & 0 & 0 & 0 & 0 & 0 \\
                0 & 0 & 0 & 0 & 0 & 0 & 0 & 0 \\
                0 & 0 & 0 & 0 & 0 & 0 & 0 & 0 \\
                0 & 0 & 0 & 0 & 0 & 0 & 0 & 0 \\
                0 & 0 & 0 & 0 & 0 & 0 & 0 & 0 \\
                0 & 0 & 0 & 0 & 0 & 0 & 0 & 0
            \end{pmatrix}.
        \]

        Using `|toqito⟩` we can see this gives the proper result.

        ```python exec="1" source="above" result="text"
        from toqito.perms import antisymmetric_projection

        print(antisymmetric_projection(2, 3))
        ```

    """
    if dim < 1:
        raise ValueError("InvalidDim: `dim` must be at least 1.")
    if p_param < 1:
        raise ValueError("InvalidPVal: `p_param` must be at least 1.")
    dimp = dim**p_param

    if p_param == 1:
        return np.eye(dim)
    # The antisymmetric subspace is empty if `dim < p`.
    if dim < p_param:
        return np.zeros((dimp, dimp * (1 - partial)))

    # Averaging the signed permutation operators gives entry sgn(pi_i) sgn(pi_j) / p! at every pair of basis states
    # whose digits are the same set of distinct values (arranged by pi_i and pi_j), which is W W^T for the isometry W
    # onto the antisymmetric subspace. Reading the projector off those sets avoids the sum over all p_param!
    # permutations, and W itself is the orthonormal basis that `partial` returns, so no SVD is needed either.
    rows, col, vals = _antisymmetric_basis(dim, p_param)
    if partial:
        isometry = np.zeros((dimp, math.comb(dim, p_param)))
        isometry[rows, col] = vals
        return isometry
    anti_proj = np.zeros((dimp, dimp))
    anti_proj[np.ix_(rows, rows)] = np.where(col[:, np.newaxis] == col, np.outer(vals, vals), 0.0)
    return anti_proj
