"""Check if a set of vectors constitutes a tight frame."""

import numpy as np

from toqito.matrix_ops._vectors import _to_flat_vectors


def is_tight_frame(vectors: list[np.ndarray], tol: float = 1e-8) -> bool:
    r"""Check if a set of vectors constitutes a tight frame.

    A set of vectors \(\{v_1, v_2, \ldots, v_n\}\) in \(\mathbb{C}^d\) forms a
    *tight frame* if there exists a constant \(A > 0\) such that

    \[
        \sum_{i=1}^{n} v_i v_i^* = A \cdot I_d
    \]

    where \(I_d\) is the \(d \times d\) identity matrix. The constant \(A\) is
    called the *frame bound* and equals \(n/d\) when the vectors all have unit norm.

    Args:
        vectors: A list of vectors of the same dimension. Each vector may be a column of shape `(n, 1)`, a row of
            shape `(1, n)`, or a 1-D array of shape `(n,)`.
        tol: Numerical tolerance relative to the frame bound. Default 1e-8.

    Returns:
        `True` if the vectors form a tight frame; `False` otherwise.

    Raises:
        ValueError: If the list of vectors is empty or vectors have inconsistent dimensions.

    Examples:
        The standard basis vectors in \(\mathbb{R}^2\) form a tight frame.

        ```python exec="1" source="above" result="text"
        import numpy as np
        from toqito.matrix_props import is_tight_frame

        e0 = np.array([1, 0])
        e1 = np.array([0, 1])
        print(is_tight_frame([e0, e1]))
        ```

        The Mercedes-Benz (trine) vectors form a tight frame in \(\mathbb{R}^2\).

        ```python exec="1" source="above" result="text"
        import numpy as np
        from toqito.matrix_props import is_tight_frame

        v0 = np.array([0, 1])
        v1 = np.array([np.sqrt(3)/2, -1/2])
        v2 = np.array([-np.sqrt(3)/2, -1/2])
        print(is_tight_frame([v0, v1, v2]))
        ```

    """
    if not vectors:
        raise ValueError("At least one vector must be provided.")

    # Read the dimension from the flattened vectors so that a row vector of shape `(1, n)` has dimension `n`, not 1.
    flat_vectors = _to_flat_vectors(vectors)
    dim = flat_vectors[0].size
    if any(v.size != dim for v in flat_vectors):
        raise ValueError("All vectors must have the same dimension.")

    # Compute the frame operator S = sum_i v_i v_i^* = V V^* where V stacks the vectors as columns.
    v_mat = np.column_stack(flat_vectors)
    frame_op = v_mat @ v_mat.conj().T

    # A tight frame requires S = A * I for some scalar A > 0.
    # The frame bound A is trace(S) / d.
    frame_bound = np.real(np.trace(frame_op)) / dim

    if frame_bound <= 0:
        return False

    return bool(np.allclose(frame_op, frame_bound * np.eye(dim), rtol=0, atol=tol * frame_bound))
