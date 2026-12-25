"""Produces a generalized Pauli-Z operator matrix."""

from math import pi

import numpy as np


def gen_pauli_z(dim: int) -> np.ndarray:
    r"""Produce gen_pauli_z matrix [@wikipediaclock].

    Returns the gen_pauli_z matrix of dimension `dim` described in [@wikipediaclock].
    The gen_pauli_z matrix generates the following `dim`-by-`dim` matrix

    \[
        \Sigma_{1, d} = \begin{pmatrix}
                        1 & 0 & 0 & \ldots & 0 \\
                        0 & \omega & 0 & \ldots & 0 \\
                        0 & 0 & \omega^2 & \ldots & 0 \\
                        \vdots & \vdots & \vdots & \ddots & \vdots \\
                        0 & 0 & 0 & \ldots & \omega^{d-1}
                   \end{pmatrix}
    \]

    where \(\omega\) is the n-th primitive root of unity.

    The gen_pauli_z matrix is primarily used in the construction of the generalized
    Pauli operators.

    Args:
        dim: Dimension of the matrix.

    Returns:
        `dim`-by-`dim` gen_pauli_z matrix.

    Raises:
        ValueError: If `dim` is not a positive integer.

    Examples:
        The gen_pauli_z matrix generated from \(d = 3\) yields the following matrix:

        \[
            \Sigma_{1, 3} = \begin{pmatrix}
                1 & 0 & 0 \\
                0 & \omega & 0 \\
                0 & 0 & \omega^2
            \end{pmatrix}
        \]

        ```python exec="1" source="above" result="text"
        from toqito.matrices import gen_pauli_z

        print(gen_pauli_z(3))
        ```

    """
    if dim < 1:
        raise ValueError(f"The dimension must be a positive integer; got {dim}.")
    c_var = 2j * pi / dim
    omega = np.exp(np.arange(dim) * c_var)
    return np.diag(omega)
