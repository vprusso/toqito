"""GHZ (Greenberger-Horne-Zeilinger) is used to represent a maximally entangled state.

In the GHZ state, the state of qubits are completely dependent on the state of other qubits. This state is an important
part of quantum computing as it is commonly used in algorithms, protocols, error corrections, cryptography, etc.
"""

import numpy as np


def ghz(dim: int, num_qubits: int, coeff: list[int] | None = None) -> np.ndarray:
    r"""Generate a (generalized) GHZ state [@greenberger2007going].

    Returns a `num_qubits`-partite GHZ state acting on `dim` local dimensions, described
    in [@greenberger2007going]. For example, `ghz(2, 3)` returns the standard 3-qubit GHZ state on
    qubits. The output of this function is a dense NumPy array.

    For a system of `num_qubits` qubits (i.e., `dim = 2`), the GHZ state can be written
    as

    \[
        |GHZ \rangle = \frac{1}{\sqrt{2}} \left(|0\rangle^{\otimes n} +
        |1 \rangle^{\otimes n} \right).
    \]

    Args:
        dim: The local dimension.
        num_qubits: The number of parties (qubits/qudits)
        coeff: Default is `[1, 1, ..., 1] / sqrt(dim)`, a 1-by-`dim` vector of coefficients.

    Returns:
        Numpy vector array as GHZ state.

    Raises:
        ValueError: Number of qubits is not a positive integer.
        ValueError: Coefficient vector has zero norm.

    Examples:
        When `dim = 2`, and `num_qubits = 3` this produces the standard GHZ state

        \[
            \frac{1}{\sqrt{2}} \left( |000 \rangle + |111 \rangle \right).
        \]

        Using `|toqito⟩`, we can see that this yields the proper state.

        ```python exec="1" source="above" result="text"
        from toqito.states import ghz
        print(ghz(2, 3))
        ```

        As this function covers the generalized GHZ state, we can consider higher dimensions. For instance here
        is the GHZ
        state in \(\mathbb{C}^{4^{\otimes 7}}\) as

        \[
            \frac{1}{\sqrt{30}} \left(|0000000 \rangle + 2|1111111 \rangle +
            3|2222222 \rangle + 4|3333333\rangle \right).
        \]

    """
    if dim < 1:
        raise ValueError("InvalidDim: `dim` must be at least 1.")
    if num_qubits < 1:
        raise ValueError("InvalidNumQubits: `num_qubits` must be at least 1.")

    if coeff is None:
        coeff = np.ones(dim)
    else:
        # Flatten so column-vector input keeps working with the vectorized fill below.
        coeff = np.array(coeff).ravel()
    if len(coeff) != dim:
        raise ValueError("InvalidCoeff: The variable `coeff` must be a vector of length equal to `dim`.")

    # Normalize coefficients. An exactly unit-norm vector is left as is, so its dtype survives.
    norm = np.linalg.norm(coeff)
    if norm == 0:
        raise ValueError("InvalidCoeff: The variable `coeff` must have nonzero norm.")
    if norm != 1.0:
        coeff = coeff / norm

    # Initialize the GHZ state vector, matching the coefficient dtype so complex coefficients are preserved.
    ghz_state = np.zeros((dim**num_qubits, 1), dtype=coeff.dtype)
    # Fill the state vector with the corresponding coefficients. The tensor product state
    # |i, i, ..., i> lives at index i * (1 + dim + dim^2 + ... + dim^(num_qubits - 1)).
    step = sum(dim**k for k in range(num_qubits))
    ghz_state[np.arange(dim) * step, 0] = coeff

    return ghz_state
