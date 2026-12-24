"""Test pretty_good_measurement."""

import numpy as np
import pytest

from toqito.measurements import pretty_good_measurement
from toqito.states import basis, bell, trine


@pytest.mark.parametrize(
    "states, probs, expected_result",
    [
        # Trine states (with probabilities).
        (
            trine(),
            [1 / 3, 1 / 3, 1 / 3],
            [
                np.array([[2 / 3, 0], [0, 0]]),
                np.array([[1 / 6, 1 / (2 * np.sqrt(3))], [1 / (2 * np.sqrt(3)), 1 / 2]]),
                np.array([[1 / 6, -1 / (2 * np.sqrt(3))], [-1 / (2 * np.sqrt(3)), 1 / 2]]),
            ],
        ),
        # Trine states (without probabilities).
        (
            trine(),
            None,
            [
                np.array([[2 / 3, 0], [0, 0]]),
                np.array([[1 / 6, 1 / (2 * np.sqrt(3))], [1 / (2 * np.sqrt(3)), 1 / 2]]),
                np.array([[1 / 6, -1 / (2 * np.sqrt(3))], [-1 / (2 * np.sqrt(3)), 1 / 2]]),
            ],
        ),
        # Bell states.
        (
            [bell(0), bell(1), bell(2), bell(3)],
            [1 / 4, 1 / 4, 1 / 4, 1 / 4],
            [
                1 / 2 * np.array([[1, 0, 0, 1], [0, 0, 0, 0], [0, 0, 0, 0], [1, 0, 0, 1]]),
                1 / 2 * np.array([[1, 0, 0, -1], [0, 0, 0, 0], [0, 0, 0, 0], [-1, 0, 0, 1]]),
                1 / 2 * np.array([[0, 0, 0, 0], [0, 1, 1, 0], [0, 1, 1, 0], [0, 0, 0, 0]]),
                1 / 2 * np.array([[0, 0, 0, 0], [0, 1, -1, 0], [0, -1, 1, 0], [0, 0, 0, 0]]),
            ],
        ),
    ],
)
def test_pretty_good_measurement(states, probs, expected_result):
    """Test function works as expected for a valid input."""
    np.testing.assert_allclose(pretty_good_measurement(states, probs), expected_result)


@pytest.mark.parametrize(
    "states, probs",
    [
        # Invalid vector of probabilities.
        (trine(), [1 / 3, 1 / 2, 1 / 2]),
    ],
)
def test_pgm_invalid_probs(states, probs):
    """Ensures that probability vectors must sum to 1."""
    with np.testing.assert_raises(ValueError):
        pretty_good_measurement(states, probs)


def test_pgm_negative_probability_raises():
    """Ensures that probability vectors must be nonnegative."""
    with pytest.raises(ValueError, match="nonnegative"):
        pretty_good_measurement(trine(), [-1 / 3, 2 / 3, 2 / 3])


@pytest.mark.parametrize(
    "states, probs",
    [
        # Unequal set of states and probabilities.
        (trine(), [1 / 4, 1 / 4, 1 / 4, 1 / 4]),
    ],
)
def test_pgm_invalid_states(states, probs):
    """Ensures that number of states and number of probabilities are equal."""
    with np.testing.assert_raises(ValueError):
        pretty_good_measurement(states, probs)


def test_pgm_empty_states():
    """Ensures at least one state is provided."""
    with np.testing.assert_raises(ValueError):
        pretty_good_measurement([])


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
def test_pgm_is_povm(states):
    """The operators are positive semidefinite and sum to the identity."""
    operators = pretty_good_measurement(states)
    for operator in operators:
        assert np.linalg.eigvalsh(operator).min() > -1e-7
    np.testing.assert_allclose(sum(operators), np.identity(len(states[0])), atol=1e-7)


def test_pgm_explicit_tol():
    """An eigenvalue of the average state that is at most `tol` is treated as zero."""
    states = _nearly_parallel_pair()
    # The small eigenvalue is about 2.5e-9, so only one direction is left and the two states look the same.
    for operator in pretty_good_measurement(states, tol=1e-8):
        np.testing.assert_allclose(operator, np.identity(2) / 2, atol=1e-7)
    # The default cutoff keeps that eigenvalue, so the operators tell the states apart.
    assert not np.allclose(pretty_good_measurement(states)[0], np.identity(2) / 2, atol=1e-1)
