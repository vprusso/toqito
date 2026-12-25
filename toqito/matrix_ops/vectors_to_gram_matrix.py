"""Calculates the Gram matrix from a list of vectors."""

import numpy as np

from toqito.matrix_ops._vectors import _to_flat_vectors


def vectors_to_gram_matrix(vectors: list[np.ndarray]) -> np.ndarray:
    r"""Construct the Gram matrix from a list of vectors or density matrices [@wikipediagram].

    The Gram matrix is a matrix of inner products. This function automatically detects whether the inputs
    are vectors (pure states) or density matrices (mixed states) and computes the appropriate Gram matrix.

    For vectors \(|\psi_i\rangle\): \(G[i, j] = \langle \psi_i | \psi_j \rangle\).
    For density matrices \(\rho_i\): \(G[i, j] = \mathrm{Tr}(\rho_i \rho_j)\).

    Args:
        vectors: A list of vectors (1D, column or row arrays for pure states) or density matrices (2D arrays for mixed
            states).

    Returns:
        The Gram matrix with entries \(G[i,j] = \langle v_i | v_j \rangle\) for vectors,
        or \(\mathrm{Tr}(\rho_i \rho_j)\) for density matrices.

    Raises:
        ValueError: If no vectors are given or they are not all of the same shape.

    Examples:
        Example with real vectors:
        ```python exec="1" source="above" result="text"
        import numpy as np
        from toqito.matrix_ops import vectors_to_gram_matrix

        vectors = [np.array([1, 2]), np.array([3, 4])]
        gram_matrix = vectors_to_gram_matrix(vectors)

        print(gram_matrix)
        ```

        Example with complex vectors:
        ```python exec="1" source="above" result="text"
        import numpy as np
        from toqito.matrix_ops import vectors_to_gram_matrix

        vectors = [np.array([1+1j, 2+2j]), np.array([3+3j, 4+4j])]
        gram_matrix = vectors_to_gram_matrix(vectors)

        print(gram_matrix)
        ```

        Example with density matrices (mixed states):
        ```python exec="1" source="above" result="text"
        import numpy as np
        from toqito.matrix_ops import vectors_to_gram_matrix

        # Two mixed states
        rho1 = 0.7 * np.array([[1., 0.], [0., 0.]]) + 0.3 * np.eye(2) / 2
        rho2 = 0.7 * np.array([[0., 0.], [0., 1.]]) + 0.3 * np.eye(2) / 2
        states = [rho1, rho2]

        gram_matrix = vectors_to_gram_matrix(states)
        print(gram_matrix)
        ```

    """
    if len(vectors) == 0:
        raise ValueError("At least one vector must be provided.")

    # Check that all vectors are of the same shape
    expected_shape = vectors[0].shape
    for v in vectors:
        if v.shape != expected_shape:
            raise ValueError(f"All vectors must have the same shape; expected {expected_shape}, got {v.shape}.")

    first_input = vectors[0]

    # Check if inputs are vectors (1D, column or row vectors) or density matrices (2D with d > 1). An input whose
    # smaller side is 1 is a vector, so a row of shape `(1, n)` is not mistaken for a density matrix.
    if first_input.ndim == 1 or min(first_input.shape) == 1:
        # Pure states: use standard Gram matrix construction
        # Stack vectors into a matrix
        stacked_vectors = np.column_stack(_to_flat_vectors(vectors))
        # Compute Gram matrix using vectorized operations
        return np.dot(stacked_vectors.conj().T, stacked_vectors)
    else:
        # Mixed states: compute G[i, j] = Tr(ρᵢ ρⱼ). Stacking the density matrices and contracting with einsum avoids
        # the O(n^2) Python loop and the full ρᵢ ρⱼ products (only the trace is needed).
        stacked = np.stack(vectors)
        return np.einsum("ikl,jlk->ij", stacked, stacked)
