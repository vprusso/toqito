"""Test dicke."""

import numpy as np
import pytest

from toqito.states import dicke


@pytest.mark.parametrize(
    "num_qubit, num_excited, expected_state",
    [
        # Dicke state for 3 qubits and 0 excitations
        (3, 0, np.array([1, 0, 0, 0, 0, 0, 0, 0])),
        # Dicke state for 3 qubits and 1 excitation
        (3, 1, np.array([0, 1 / np.sqrt(3), 1 / np.sqrt(3), 0, 1 / np.sqrt(3), 0, 0, 0])),
        # Dicke state for 3 qubits and 3 excitations
        (3, 3, np.array([0, 0, 0, 0, 0, 0, 0, 1])),
        # Dicke state for 4 qubits and 2 excitations (corrected expected state)
        (
            4,
            2,
            np.array(
                [
                    0,
                    0,
                    0,
                    1 / np.sqrt(6),
                    0,
                    1 / np.sqrt(6),
                    1 / np.sqrt(6),
                    0,
                    0,
                    1 / np.sqrt(6),
                    1 / np.sqrt(6),
                    0,
                    1 / np.sqrt(6),
                    0,
                    0,
                    0,
                ]
            ),
        ),
    ],
)
def test_dicke_state(num_qubit, num_excited, expected_state):
    """Test that dicke_state produces the correct vector state."""
    result = dicke(num_qubit, num_excited)
    assert np.allclose(result, expected_state, atol=1e-6), f"Result: {result} does not match expected: {expected_state}"


@pytest.mark.parametrize("num_qubit", range(1, 7))
def test_dicke_states_have_fixed_hamming_weight(num_qubit):
    """The entry at each index is 1 / sqrt(C(n, k)) if the index has k ones in binary, and 0 otherwise."""
    weights = np.array([format(index, "b").count("1") for index in range(2**num_qubit)])
    for num_excited in range(num_qubit + 1):
        support = weights == num_excited
        np.testing.assert_allclose(dicke(num_qubit, num_excited), support / np.sqrt(support.sum()))


@pytest.mark.parametrize(
    "num_qubit, num_excited, expected_dm_shape",
    [
        # Density matrix for 3 qubits and 1 excitation
        (3, 1, (8, 8)),
        # Density matrix for 4 qubits and 2 excitations
        (4, 2, (16, 16)),
    ],
)
def test_dicke_state_density_matrix(num_qubit, num_excited, expected_dm_shape):
    """Test that dicke_state returns correct density matrix dimensions."""
    dm = dicke(num_qubit, num_excited, return_dm=True)
    assert dm.shape == expected_dm_shape, f"Expected shape: {expected_dm_shape}, but got {dm.shape}"
    assert np.isclose(np.trace(dm), 1), f"Trace of the density matrix is not 1, but {np.trace(dm)}"


@pytest.mark.parametrize(
    "num_qubit, num_excited",
    [
        # Number of excitations exceeds the number of qubits
        (2, 3),
    ],
)
def test_dicke_state_invalid_input(num_qubit, num_excited):
    """Test that dicke_state raises an error for invalid input."""
    with pytest.raises(ValueError):
        dicke(num_qubit, num_excited)
