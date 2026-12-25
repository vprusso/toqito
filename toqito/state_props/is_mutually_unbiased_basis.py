"""Checks if the quantum states form a mutually unbiased basis."""

from typing import Any

import numpy as np

from toqito.matrix_ops._vectors import _to_flat_vectors


def is_mutually_unbiased_basis(vectors: list[np.ndarray | list[float | Any]]) -> bool:
    r"""Check if list of vectors constitute a mutually unbiased basis [@wikipediamub].

    We say that two orthonormal bases

    \[
        \begin{equation}
            \mathcal{B}_0 = \left\{u_a: a \in \Sigma \right\} \subset \mathbb{C}^{\Sigma}
            \quad \text{and} \quad
            \mathcal{B}_1 = \left\{v_a: a \in \Sigma \right\} \subset \mathbb{C}^{\Sigma}
        \end{equation}
    \]

    are *mutually unbiased* if and only if
    \(\left|\langle u_a, v_b \rangle\right| = 1/\sqrt{\Sigma}\) for all \(a, b \in \Sigma\).

    For \(n \in \mathbb{N}\), a set of orthonormal bases \(\left\{
    \mathcal{B}_0, \ldots, \mathcal{B}_{n-1} \right\}\) are mutually unbiased bases if and only if
    every basis is mutually unbiased with every other basis in the set, i.e. \(\mathcal{B}_x\)
    is mutually unbiased with \(\mathcal{B}_x^{\prime}\) for all \(x \not= x^{\prime}\) with
    \(x, x^{\prime} \in \Sigma\).

    Args:
        vectors: The list of vectors to check, with the vectors of each basis listed together. Each vector may be a
            column of shape `(n, 1)`, a row of shape `(1, n)`, or a 1-D array of shape `(n,)`. A list of bases, each
            a list of vectors, is also accepted.

    Returns:
        `True` if `vec_list` constitutes a mutually unbiased basis, and `False` otherwise.

    Raises:
        ValueError: If no vectors are provided.

    Examples:
        MUB of dimension \(2\).

        For \(d=2\), the following constitutes a mutually unbiased basis:

        \[
            \begin{equation}
                \begin{aligned}
                    M_0 &= \left\{ |0 \rangle, |1 \rangle \right\}, \\
                    M_1 &= \left\{ \frac{|0 \rangle + |1 \rangle}{\sqrt{2}},
                    \frac{|0 \rangle - |1 \rangle}{\sqrt{2}} \right\}, \\
                    M_2 &= \left\{ \frac{|0 \rangle i|1 \rangle}{\sqrt{2}},
                    \frac{|0 \rangle - i|1 \rangle}{\sqrt{2}} \right\}. \\
                \end{aligned}
            \end{equation}
        \]

        ```python exec="1" source="above" result="text"
        import numpy as np
        from toqito.states import basis
        from toqito.state_props import is_mutually_unbiased_basis
        e_0, e_1 = basis(2, 0), basis(2, 1)
        mub_1 = [e_0, e_1]
        mub_2 = [1 / np.sqrt(2) * (e_0 + e_1), 1 / np.sqrt(2) * (e_0 - e_1)]
        mub_3 = [1 / np.sqrt(2) * (e_0 + 1j * e_1), 1 / np.sqrt(2) * (e_0 - 1j * e_1)]
        nested_mubs = [mub_1, mub_2, mub_3]
        mubs = sum(nested_mubs, [])
        print(is_mutually_unbiased_basis(mubs))
        ```

        Non-MUB of dimension \(2\).

        ```python exec="1" source="above" result="text"
        import numpy as np
        from toqito.states import basis
        from toqito.state_props import is_mutually_unbiased_basis
        e_0, e_1 = basis(2, 0), basis(2, 1)
        mub_1 = [e_0, e_1]
        mub_2 = [1 / np.sqrt(2) * (e_0 + e_1), e_1]
        mub_3 = [1 / np.sqrt(2) * (e_0 + 1j * e_1), e_0]
        mubs = [mub_1, mub_2, mub_3]
        print(is_mutually_unbiased_basis(mubs))
        ```

    """
    # A list of bases, such as the one `bb84()` returns, is read as the bases concatenated in order. An entry is a
    # basis rather than a vector when it is a sequence whose own entries are arrays.
    if all(
        isinstance(entry, (list, tuple)) and len(entry) > 0 and isinstance(entry[0], np.ndarray) for entry in vectors
    ):
        vectors = [vector for basis in vectors for vector in basis]

    if len(vectors) == 0:
        raise ValueError("At least one vector must be provided.")

    # Read the dimension from the flattened vectors so that a row vector of shape `(1, n)` has dimension `n`, not 1.
    flat_vectors = _to_flat_vectors(vectors)
    num_vectors = len(flat_vectors)
    dim = flat_vectors[0].size

    # We expect the number of vectors to be a multiple of the dimension.
    if num_vectors % dim != 0:
        return False

    # Stack the vectors as the columns of a `dim x num_vectors` matrix and form the
    # Gram matrix of squared-magnitude inner products in a single BLAS matmul:
    # `gram[a, b] = |<vectors[a], vectors[b]>|^2`.
    mat = np.column_stack(flat_vectors)
    gram = np.abs(mat.conj().T @ mat) ** 2

    # Check that each consecutive block of `dim` vectors forms an orthonormal basis.
    identity = np.eye(dim)

    for basis_start in range(0, num_vectors, dim):
        basis_block = gram[
            basis_start : basis_start + dim,
            basis_start : basis_start + dim,
        ]

        if not np.allclose(basis_block, identity, atol=1e-10):
            return False

    # Mutual unbiasedness requires |<e_i|f_j>|^2 = 1/dim for every pair of vectors drawn
    # from two *different* bases.
    basis_index = np.arange(num_vectors) // dim
    cross_basis = basis_index[:, None] != basis_index[None, :]

    return bool(np.allclose(gram[cross_basis], 1 / dim, atol=1e-10))
