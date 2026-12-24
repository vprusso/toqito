"""Generates a cyclic permutation matrix."""

import numpy as np


def cyclic_permutation(n: int, k: int = 1) -> np.ndarray:
    r"""Create the cyclic permutation matrix for a given dimension `n` [@wikipediacyclic].

    This function creates a cyclic permutation matrix of 0's and 1's which is a special type of square matrix
    that represents a cyclic permutation of its rows. The function allows fixed points and successive applications.

    Args:
        n: int The number of rows and columns in the cyclic permutation matrix.
        k: int The power to which the elements are raised, representing successive applications.

    Returns:
         A NumPy array representing a cyclic permutation matrix of dimension `n x n`. Each row of the matrix is shifted
         one position to the right in a cyclic manner, creating a circular permutation pattern. If `k` is specified, the
         function raises the matrix to the power of `k`, representing successive applications of the cyclic permutation.

    Raises:
        TypeError: If `n` or `k` is not an integer.
        ValueError: If `n` is not a positive integer.

    Examples:
        Generate fixed point.

        ```python exec="1" source="above" result="text"
        from toqito.matrices import cyclic_permutation

        print(cyclic_permutation(n=4))
        ```

        Generate successive application.

        ```python exec="1" source="above" result="text"
        from toqito.matrices import cyclic_permutation

        print(cyclic_permutation(n=4, k=3))
        ```



    """
    if not isinstance(n, (int, np.integer)):
        raise TypeError("'n' must be an integer.")
    if n <= 0:
        raise ValueError("'n' must be a positive integer.")
    if not isinstance(k, (int, np.integer)):
        raise TypeError("'k' must be an integer.")

    # P^k cyclically shifts the rows of the identity down by k, equivalent to rolling the identity
    # by k % n along axis 0. This matches np.linalg.matrix_power(P, k), including negative k, since
    # Python's modulo maps -k to n - k.
    return np.roll(np.identity(n, dtype=int), k % n, axis=0)
