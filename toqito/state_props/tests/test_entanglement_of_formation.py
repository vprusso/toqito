"""Test entanglement_of_formation."""

import numpy as np
import pytest

from toqito.state_props import entanglement_of_formation
from toqito.states import bell, max_mixed

e_0, e_1 = np.array([[1], [0]]), np.array([[0], [1]])


@pytest.mark.parametrize(
    "rho, dim, expected_result",
    [
        # The entanglement-of-formation on a Bell state.
        (bell(0) @ bell(0).conj().T, None, 1),
        # The entanglement-of-formation on a maximally mixed.
        (max_mixed(4, False) @ max_mixed(4, False).conj().T, None, 0),
        # The entanglement-of-formation on a Bell state with int dim
        (bell(0) @ bell(0).conj().T, 2, 1),
        # The entanglement-of-formation on a maximally mixed with int dim
        (max_mixed(4, False) @ max_mixed(4, False).conj().T, 1, 0),
        # The entanglement-of-formation on a Bell state with list dim
        (bell(0) @ bell(0).conj().T, [2, 2], 1),
        # The entanglement-of-formation on a maximally mixed with list dim
        (max_mixed(4, False) @ max_mixed(4, False).conj().T, [2, 2], 0),
    ],
)
def test_entanglement_of_formation(rho, dim, expected_result):
    """Test function works as expected for a valid input."""
    assert np.isclose(entanglement_of_formation(rho, dim), expected_result)


@pytest.mark.parametrize(
    "rho, dim, error_msg",
    [
        # Invalid local dimension for entanglement_of_formation.
        (np.identity(4), 3, "Invalid dimension: Please provide local dimensions that match the size of `rho`."),
        # Not presently known how to calculate for mixed states.
        (
            3 / 4 * e_0 @ e_0.conj().T + 1 / 4 * e_1 @ e_1.conj().T,
            None,
            "Invalid input: It is presently only known how to compute "
            "the entanglement-of-formation for two-qubit states and pure "
            "states.",
        ),
        # Invalid non-square matrix for entanglement_of_formation.
        (
            np.array([[1, 2, 3], [4, 5, 6], [7, 8, 9], [10, 11, 12]]),
            None,
            "Invalid dimension: `rho` must be either a vector or square matrix.",
        ),
        # The entanglement-of-formation on a maximally mixed with list dim
        (
            max_mixed(4, False) @ max_mixed(4, False).conj().T,
            [1, 1],
            "Invalid dimension: Please provide local dimensions that match the size of `rho`.",
        ),
    ],
)
def test_entanglement_of_formation_invalid(rho, dim, error_msg):
    """Ensures that an integer above 4 is error-checked."""
    with pytest.raises(ValueError, match=error_msg):
        entanglement_of_formation(rho, dim)


@pytest.mark.parametrize("dim", [None, [2, 2]])
def test_entanglement_of_formation_vector_shapes(dim):
    """1-D, row and column vectors give the same entanglement-of-formation."""
    # Schmidt coefficients cos(pi/8) and sin(pi/8), so the value is the binary entropy of cos(pi/8)**2.
    vec = np.array([np.cos(np.pi / 8), 0, 0, np.sin(np.pi / 8)])
    prob = np.cos(np.pi / 8) ** 2
    expected = -prob * np.log2(prob) - (1 - prob) * np.log2(1 - prob)

    for shaped in (vec, vec.reshape(-1, 1), vec.reshape(1, -1)):
        np.testing.assert_allclose(entanglement_of_formation(shaped, dim), expected)


def test_entanglement_of_formation_row_vector_unequal_dims():
    """A row vector on C^2 x C^3 matches the column-vector value."""
    vec = np.array([1, 0, 0, 0, 1, 0]) / np.sqrt(2)
    np.testing.assert_allclose(entanglement_of_formation(vec.reshape(1, -1), [2, 3]), 1)
    np.testing.assert_allclose(entanglement_of_formation(vec, [2, 3]), 1)


def test_entanglement_of_formation_numpy_integer_dim():
    """A NumPy integer `dim` gives the same result as a Python integer."""
    vec = bell(0).ravel()
    np.testing.assert_allclose(entanglement_of_formation(vec, np.int64(2)), entanglement_of_formation(vec, 2))
