"""Test pretty_bad_measurement."""

import numpy as np
import pytest

from toqito.measurements import pretty_bad_measurement
from toqito.states import basis, bell, trine


@pytest.mark.parametrize(
    "states, probs, expected_result",
    [
        # Trine states (with probabilities).
        (
            trine(),
            [1 / 3, 1 / 3, 1 / 3],
            [
                np.array([[1 / 6, 0], [0, 1 / 2]]),
                np.array([[5 / 12, -1 / (4 * np.sqrt(3))], [-1 / (4 * np.sqrt(3)), 1 / 4]]),
                np.array([[5 / 12, 1 / (4 * np.sqrt(3))], [1 / (4 * np.sqrt(3)), 1 / 4]]),
            ],
        ),
        # Trine states (without probabilities).
        (
            trine(),
            None,
            [
                np.array([[1 / 6, 0], [0, 1 / 2]]),
                np.array([[5 / 12, -1 / (4 * np.sqrt(3))], [-1 / (4 * np.sqrt(3)), 1 / 4]]),
                np.array([[5 / 12, 1 / (4 * np.sqrt(3))], [1 / (4 * np.sqrt(3)), 1 / 4]]),
            ],
        ),
        # Bell states.
        (
            [bell(0), bell(1), bell(2), bell(3)],
            [1 / 4, 1 / 4, 1 / 4, 1 / 4],
            [
                1 / 6 * np.array([[1, 0, 0, -1], [0, 2, 0, 0], [0, 0, 2, 0], [-1, 0, 0, 1]]),
                1 / 6 * np.array([[1, 0, 0, 1], [0, 2, 0, 0], [0, 0, 2, 0], [1, 0, 0, 1]]),
                1 / 6 * np.array([[2, 0, 0, 0], [0, 1, -1, 0], [0, -1, 1, 0], [0, 0, 0, 2]]),
                1 / 6 * np.array([[2, 0, 0, 0], [0, 1, 1, 0], [0, 1, 1, 0], [0, 0, 0, 2]]),
            ],
        ),
    ],
)
def test_pretty_bad_measurement(states, probs, expected_result):
    """Test function works as expected for a valid input."""
    np.testing.assert_allclose(pretty_bad_measurement(states, probs), expected_result)


@pytest.mark.parametrize(
    "states, probs",
    [
        # Invalid vector of probabilities.
        (trine(), [1 / 3, 1 / 2, 1 / 2]),
    ],
)
def test_pbm_invalid_probs(states, probs):
    """Ensures that probability vectors must sum to 1."""
    with np.testing.assert_raises(ValueError):
        pretty_bad_measurement(states, probs)


@pytest.mark.parametrize(
    "states, probs",
    [
        # Unequal set of states and probabilities.
        (trine(), [1 / 4, 1 / 4, 1 / 4, 1 / 4]),
    ],
)
def test_pbm_invalid_states(states, probs):
    """Ensures that number of states and number of probabilities are equal."""
    with np.testing.assert_raises(ValueError):
        pretty_bad_measurement(states, probs)


def test_pretty_bad_measurement_invalid_inputs():
    """A single state and negative probabilities are rejected."""
    e_0, e_1 = basis(2, 0), basis(2, 1)
    rho0, rho1 = e_0 @ e_0.conj().T, e_1 @ e_1.conj().T
    with pytest.raises(ValueError, match="fewer than two states"):
        pretty_bad_measurement([rho0])
    with pytest.raises(ValueError, match="nonnegative"):
        pretty_bad_measurement([rho0, rho1], [-0.5, 1.5])


def _nearly_parallel_pair(angle=1e-4):
    """Two pure states that span the qubit space but are almost parallel."""
    return [np.array([[1.0], [0.0]]), np.array([[np.cos(angle)], [np.sin(angle)]])]


@pytest.mark.parametrize(
    "states",
    [
        # States that do not span the space.
        [basis(3, 0), basis(3, 1)],
        [basis(4, 0), basis(4, 0), basis(4, 2)],
        # States that span the space, but whose average has a small eigenvalue.
        _nearly_parallel_pair(),
    ],
)
def test_pbm_is_povm(states):
    """The operators are positive semidefinite and sum to the identity."""
    operators = pretty_bad_measurement(states)
    for operator in operators:
        assert np.linalg.eigvalsh(operator).min() > -1e-7
    np.testing.assert_allclose(sum(operators), np.identity(len(states[0])), atol=1e-7)
