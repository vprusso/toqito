"""Checks if a set of vectors are linearly independent."""

import numpy as np

from toqito.matrix_ops._vectors import _to_flat_vectors


def is_linearly_independent(vectors: list[np.ndarray]) -> bool:
    r"""Check if set of vectors are linearly independent [@wikipedialinearindependence].

    Args:
        vectors: Vectors to check the linear independence of. Each vector may be a column of shape `(n, 1)`, a row
            of shape `(1, n)`, or a 1-D array of shape `(n,)`.

    Returns:
        Return `True` if vectors are linearly independent `False` otherwise.

    Examples:
        The following vectors are an example of a linearly independent set of vectors in \(\mathbb{R}^3\).

        \[
            \begin{pmatrix}
                1 \\ 0 \\ 1
            \end{pmatrix}, \quad
            \begin{pmatrix}
                1 \\ 1 \\ 0
            \end{pmatrix}, \quad \text{and} \quad
            \begin{pmatrix}
                0 \\ 0 \\ 1
            \end{pmatrix}
        \]

        We can see that these are linearly independent.

        ```python exec="1" source="above" result="text"
        import numpy as np
        from toqito.matrix_props import is_linearly_independent

        v_1 = np.array([[1], [0], [1]])
        v_2 = np.array([[1], [1], [0]])
        v_3 = np.array([[0], [0], [1]])

        print(is_linearly_independent([v_1, v_2, v_3]))
        ```

    """
    # Check if the rank of the matrix equals the number of vectors.
    # Flattening first keeps a row vector of shape `(1, n)` from being stacked as `n` separate columns.
    return bool(np.linalg.matrix_rank(np.column_stack(_to_flat_vectors(vectors))) == len(vectors))
