"""Construct a set of mutually unbiased bases."""

import itertools

import numpy as np

from toqito.matrices import standard_basis
from toqito.matrix_ops import tensor


def pusey_barrett_rudolph(n: int, theta: float) -> list[np.ndarray]:
    r"""Produce set of Pusey-Barrett-Rudolph (PBR) states [@pusey2012reality].

    Let \(\theta \in [0, \pi/2]\) be an angle. Define the states

    \[
        |\psi_0\rangle = \cos(\frac{\theta}{2})|0\rangle +
                         \sin(\frac{\theta}{2})|1\rangle
        \quad \text{and} \quad
        |\psi_1\rangle = \cos(\frac{\theta}{2})|0\rangle -
                         \sin(\frac{\theta}{2})|1\rangle.
    \]

    For some \(n \geq 1\), define a basis of \(2^n\) states where

    \[
        |\Psi_i\rangle = |\psi_{x_i}\rangle \otimes \cdots \otimes |\psi_{x_n}\rangle.
    \]

    These PBR states are defined in Equation (A6) from [@pusey2012reality].

    Args:
        n: The number of tensor copies used to construct the state set.
        theta: Angle parameter that defines the states.

    Returns:
        List of Pusey-Barrett-Rudolph state vectors.

    Raises:
        ValueError: If `n` is less than 1.

    Examples:
        Generating the PBR states can be done by simply invoking the function with a given choice of `n` and
        `theta`:

        ```python exec="1" source="above" result="text"
        from toqito.states import pusey_barrett_rudolph
        print(pusey_barrett_rudolph(n=1, theta=0.5))
        ```

    """
    if n < 1:
        raise ValueError(f"The number of copies `n` must be a positive integer; got {n}.")
    e_0, e_1 = standard_basis(2)

    psi_0 = np.cos(theta / 2) * e_0 + np.sin(theta / 2) * e_1
    psi_1 = np.cos(theta / 2) * e_0 - np.sin(theta / 2) * e_1
    psi = [psi_0, psi_1]

    binary_strings = list(itertools.product([0, 1], repeat=n))

    states = []
    for b_str in binary_strings:
        state = []
        for b in b_str:
            state.append(psi[b])
        states.append(tensor(state))
    return states
