"""Determine if one vector or matrix majorizes another."""

import numpy as np


def majorizes(a_var: np.ndarray | list[int], b_var: np.ndarray | list[int]) -> bool:
    r"""Determine if one vector or matrix majorizes another [@wikipediamajorization].

    Given \(a, b \in \mathbb{R}^d\), we say that \(a\) **majorizes**
    \(b\) from below if and only if

    \[
        \sum_{i=1}^k a_i^{\downarrow} \geq \sum_{i=1}^k b_i^{\downarrow}
    \]

    for all \(k \in \{1, \ldots, d\}\).

    This function was adapted from the QETLAB package [@qetlablink].

    Args:
        a_var: Matrix or vector provided as list or np.array. A vector can be 1-D, a column, or a row.
        b_var: Matrix or vector provided as list or np.array. A vector can be 1-D, a column, or a row.

    Returns:
        Return `True` if `a_var` majorizes `b_var` and `False` otherwise.

    Examples:
        Simple example illustrating that the vector \((3, 0, 0)\) majorizes the vector
        \((1, 1, 1)\).

        ```python exec="1" source="above" result="text"
        from toqito.matrix_props import majorizes

        print(majorizes([3, 0, 0], [1, 1, 1]))
        ```


        The majorization criterion says that every separable state
        \(\rho \in \text{D}(\mathcal{A} \otimes \mathcal{B})\) is such that
        \(\text{Tr}_{\mathcal{B}}(\rho)\) majorizes
        \(\text{Tr}_{\mathcal{A}}(\rho)\).

        ```python exec="1" source="above" result="text"
        from toqito.matrix_props import majorizes
        from toqito.states import max_entangled
        from toqito.matrix_ops import partial_trace

        v_vec = max_entangled(3)
        rho = v_vec @ v_vec.conj().T

        print(majorizes(partial_trace(rho, [1]), rho))
        ```

    """
    a_var = _descending_values(a_var)
    b_var = _descending_values(b_var)

    la_var = len(a_var)
    lb_var = len(b_var)

    # If different length vectors, pad with zeros.
    if la_var < lb_var:
        a_var = np.pad(a_var, (0, lb_var - la_var), "constant")
    elif lb_var < la_var:
        b_var = np.pad(b_var, (0, la_var - lb_var), "constant")

    cta = 0
    ctb = -np.linalg.norm(a_var) * np.finfo(float).eps ** (3 / 4)

    # Check for majorization.
    for k, _ in enumerate(a_var):
        cta = cta + a_var[k]
        ctb = ctb + b_var[k]
        if cta < ctb:
            return False
    return True


def _descending_values(var: np.ndarray | list[int]) -> np.ndarray:
    """Sort the entries of a vector, or take the singular values of a matrix, in descending order."""
    var = np.asarray(var)
    # Column and row vectors are vectors, not matrices with a single singular value.
    if var.ndim == 1 or 1 in var.shape:
        return np.sort(var.ravel())[::-1]
    return np.linalg.svd(var, compute_uv=False)
