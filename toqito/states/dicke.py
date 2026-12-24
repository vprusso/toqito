"""Dicke states are an equal-weight superposition of all n-qubit states with Hamming Weight k."""

import math

import numpy as np


def dicke(num_qubit: int, num_excited: int, return_dm: bool = False) -> np.ndarray:
    r"""Produce a Dicke state with specified excitations.

    The Dicke state is a quantum state with a fixed number of excitations (i.e., `num_excited`)
    distributed across the given number of qubits (i.e., `num_qubit`). It is symmetric and represents
    an equal superposition of all possible states with the specified number of excited qubits.

    Examples:
        Consider generating a Dicke state with 3 qubits and 1 excitation:

        ```python exec="1" source="above" result="text"
        from toqito.states import dicke
        print(dicke(3, 1))
        ```

        If we request the density matrix for this state, the return value is:

        ```python exec="1" source="above" result="text"
        from toqito.states import dicke
        print(dicke(3, 1, return_dm=True))
        ```


    Raises:
        ValueError: If the number of excitations exceeds the number of qubits.

    Args:
        num_qubit: The total number of qubits in the system.
        num_excited: The number of qubits that are in the excited state.
        return_dm: If True, returns the state as a density matrix (default is False).

    Returns:
        The Dicke state vector or density matrix as a NumPy array.

    """
    if num_excited > num_qubit:
        raise ValueError("Number of excitations cannot exceed the number of qubits.")

    # The basis states with `num_excited` ones in their binary form.
    dicke_state = (np.bitwise_count(np.arange(2**num_qubit)) == num_excited).astype(np.float64)
    dicke_state /= np.sqrt(math.comb(num_qubit, num_excited))

    if return_dm:
        return dicke_state[:, np.newaxis] @ dicke_state[np.newaxis, :]
    return dicke_state
