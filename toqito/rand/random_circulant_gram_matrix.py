"""Generates a random circulant Gram matrix."""

import numpy as np
from scipy.linalg import circulant


def random_circulant_gram_matrix(dim: int, seed: int | None = None) -> np.ndarray:
    r"""Generate a random circulant Gram matrix of specified dimension.

    A circulant matrix is a square matrix where the elements of each row are identical to the elements of the
    previous row such that the elements in one row are relocated by 1 position (in a cyclic manner) compared
    to the previous row. The eigenvalues and eigenvectors of this matrix are derived from the Discrete
    Fourier Transform (DFT).

    For more information on circulant matrices, see [@wikipediacirculant]. This function utilizes the
    normalized DFT, a variation of DFT with normalized basis vectors.

    For additional information, see [@dspnormdft].

    The function generates a random non-negative diagonal, computes the real part of its inverse FFT, and
    uses the result as the first column of the real circulant Gram matrix.

    Args:
        dim: int The dimension of the circulant matrix to generate.
        seed: int | None A seed used to instantiate numpy's random number generator.

    Returns:
        numpy.ndarray A `dim` x `dim` real, symmetric, circulant matrix.

    Raises:
        ValueError: If `dim` is less than 1.

    Examples:
        Generate a random circulant Gram matrix of dimension 4.

        ```python exec="1" source="above" result="text" session="random_circulant_gram_matrix_example"
        import numpy as np
        from toqito.rand import random_circulant_gram_matrix

        circulant_matrix = random_circulant_gram_matrix(4)

        print(f"Shape of circulant matrix is {circulant_matrix.shape}")
        ```

        ```python exec="1" source="above" result="text" session="random_circulant_gram_matrix_example"
        print(np.allclose(circulant_matrix, circulant_matrix.T))
        ```

        ```python exec="1" source="above" result="text" session="random_circulant_gram_matrix_example"
        print(circulant_matrix)
        ```

        It is also possible to pass a seed to this function for reproducibility.

        ```python exec="1" source="above" result="text"
        from toqito.rand import random_circulant_gram_matrix

        circulant_matrix = random_circulant_gram_matrix(4, seed=42)

        print(circulant_matrix)
        ```


    """
    if dim < 1:
        raise ValueError(f"The dimension must be a positive integer; got {dim}.")
    gen = np.random.default_rng(seed=seed)
    # The first column of the real Fourier-conjugated diagonal matrix is the real inverse FFT of its diagonal.
    return circulant(np.fft.ifft(gen.random(dim)).real)
