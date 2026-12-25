"""Permutation operator is a unitary operator that permutes subsystems."""

import numpy as np
from scipy import sparse


def permutation_operator(
    dim: list[int] | int,
    perm: list[int],
    inv_perm: bool = False,
    is_sparse: bool = False,
) -> np.ndarray | sparse.csr_array:
    r"""Produce a unitary operator that permutes subsystems.

    Generates a unitary operator that permutes the order of subsystems according to the permutation vector `perm`,
    where the \(i^{th}\) subsystem has dimension `dim[i]`.

    If `inv_perm` = True, it implements the inverse permutation of `perm`. The permutation operator return
    is full if `is_sparse` is `False` and sparse if `is_sparse` is `True`.

    Args:
        dim: The dimensions of the subsystems to be permuted.
        perm: A permutation vector.
        inv_perm: Boolean dictating if `perm` is inverse or not.
        is_sparse: Boolean indicating if return is sparse or not.

    Raises:
        ValueError: If `perm` is not a permutation of the subsystem indices.
        ValueError: If a subsystem dimension is less than 1.

    Returns:
        Permutation operator of dimension `dim`, as a `scipy.sparse.csr_array` if `is_sparse` is `True`.

    Examples:
        The permutation operator obtained with dimension \(d = 2\) is equivalent to the standard swap operator on two
        qubits

        \[
            P_{2, [1, 0]} =
            \begin{pmatrix}
                1 & 0 & 0 & 0 \\
                0 & 0 & 1 & 0 \\
                0 & 1 & 0 & 0 \\
                0 & 0 & 0 & 1
            \end{pmatrix}
        \]

        Using `|toqito⟩`, this can be achieved in the following manner.

        ```python exec="1" source="above" result="text"
        from toqito.perms import permutation_operator

        print(permutation_operator(2, [1, 0]))
        ```


    """
    # Allow the user to enter a single number for `dim`.
    dims = np.full(max(perm) + 1, int(dim)) if np.ndim(dim) == 0 else np.asarray(dim, dtype=int).ravel()
    if sorted(perm) != list(range(len(dims))):
        raise ValueError("InvalidPerm: `perm` must be a permutation vector.")
    if np.any(dims < 1):
        raise ValueError(f"InvalidDim: each subsystem dimension must be at least 1; got {dims.tolist()}.")

    # Row i of the operator is row cols[i] of the identity. Permuting the subsystems of the list of row indices gives
    # cols, in the same way that `permute_systems` permutes the rows of a matrix.
    num = int(np.prod(dims))
    cols = np.arange(num).reshape(dims).transpose(np.argsort(perm) if inv_perm else perm).ravel()
    if is_sparse:
        return sparse.csr_array((np.ones(num), (np.arange(num), cols)), shape=(num, num))
    mat = np.zeros((num, num))
    mat[np.arange(num), cols] = 1
    return mat
