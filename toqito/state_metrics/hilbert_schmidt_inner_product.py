"""Hilbert-Schmidt Inner Product refers to the inner product between two Hilbert-Schmidt operators."""

import numpy as np


def hilbert_schmidt_inner_product(a_mat: np.ndarray, b_mat: np.ndarray) -> complex:
    r"""Compute the Hilbert-Schmidt inner product between two matrices [@wikipediahilbertschmidt].

    The Hilbert-Schmidt inner product between `a_mat` and `b_mat` is defined as

    \[
        HS = (A|B) = Tr[A^\dagger B]
    \]

    where \(|B\rangle = \text{vec}(B)\) and \(\langle A|\) is the dual vector to \(|A \rangle\).

    Note: This function has been adapted from [@rigetti2022forest].

    Args:
        a_mat: An input matrix provided as a numpy array.
        b_mat: An input matrix provided as a numpy array.

    Returns:
        The Hilbert-Schmidt inner product between `a_mat` and `b_mat`.

    Raises:
        ValueError: If `a_mat` and `b_mat` do not have the same shape.

    Examples:
        One may consider taking the Hilbert-Schmidt distance between two Hadamard matrices.

        ```python exec="1" source="above" result="text"
        import numpy as np
        from toqito.matrices import hadamard
        from toqito.state_metrics import hilbert_schmidt_inner_product

        h = hadamard(1)

        print(np.around(hilbert_schmidt_inner_product(h, h), decimals=2))
        ```

    """
    if a_mat.shape != b_mat.shape:
        raise ValueError(f"`a_mat` and `b_mat` must have the same shape; got {a_mat.shape} and {b_mat.shape}.")
    if (
        type(a_mat) is np.ndarray
        and type(b_mat) is np.ndarray
        and a_mat.ndim == 2
        and a_mat.shape == b_mat.shape
        and np.issubdtype(np.result_type(a_mat, b_mat), np.inexact)
    ):
        return np.vdot(a_mat, b_mat)
    # The trace also handles sparse operators, and it sums small integer types in a wider one.
    return np.trace(a_mat.conj().T @ b_mat)
