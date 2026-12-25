"""Test negativity."""

import numpy as np
import pytest

from toqito.rand import random_state_vector
from toqito.state_props import log_negativity, negativity
from toqito.states import bell


@pytest.mark.parametrize(
    "rho, dim, expected_result",
    [
        # Test for log_negativity on rho.
        (
            np.array([[1 / 2, 0, 0, 1 / 2], [0, 0, 0, 0], [0, 0, 0, 0], [1 / 2, 0, 0, 1 / 2]]),
            None,
            1 / 2,
        ),
        # Test for negativity on rho for dimension as integer.
        (
            np.array([[1 / 2, 0, 0, 1 / 2], [0, 0, 0, 0], [0, 0, 0, 0], [1 / 2, 0, 0, 1 / 2]]),
            2,
            1 / 2,
        ),
    ],
)
def test_negativity(rho, dim, expected_result):
    """Test function works as expected for a valid input."""
    np.testing.assert_allclose(negativity(rho, dim), expected_result)


@pytest.mark.parametrize(
    "rho, dim",
    [
        # Invalid dim parameters.
        (np.array([[1 / 2, 0, 0, 1 / 2], [0, 0, 0, 0], [0, 0, 0, 0], [1 / 2, 0, 0, 1 / 2]]), 5),
        # Invalid dim parameters as list.
        (
            np.array([[1 / 2, 0, 0, 1 / 2], [0, 0, 0, 0], [0, 0, 0, 0], [1 / 2, 0, 0, 1 / 2]]),
            [2, 5],
        ),
    ],
)
def test_negativity_invalid_input(rho, dim):
    """Test function works as expected for an invalid input."""
    with np.testing.assert_raises(ValueError):
        negativity(rho, dim)


def test_negativity_numpy_integer_dim():
    """A NumPy integer `dim` gives the same result as a Python integer."""
    vec = bell(0).ravel()
    np.testing.assert_allclose(negativity(vec, np.int64(2)), negativity(vec, 2))


def test_complex_rectangular_pure_state():
    """Both metrics agree with the density matrix for all vector orientations."""
    vec = np.array([1, 2j, 3j, 4, 5j, 6])
    vec = vec / np.linalg.norm(vec)
    rho = np.outer(vec, vec.conj())
    for metric in (negativity, log_negativity):
        expected = metric(rho, [2, 3])
        for shape in ((6,), (1, 6), (6, 1)):
            np.testing.assert_allclose(metric(vec.reshape(shape), 2), expected)


@pytest.mark.parametrize("dim", [[2, 2, 2], [2, 3, 4], [3, 2, 1, 2]])
def test_pure_state_on_several_subsystems(dim):
    """The second subsystem is transposed for a vector as for its density matrix."""
    vec = random_state_vector(int(np.prod(dim)), seed=0)
    for metric in (negativity, log_negativity):
        np.testing.assert_allclose(metric(vec, dim), metric(vec @ vec.conj().T, dim))


def test_pure_state_allocation(monkeypatch):
    """Large Bell-type vectors need no density matrix."""

    def unexpected_density(*args):
        raise AssertionError("Unexpected density matrix allocation")

    monkeypatch.setitem(negativity.__globals__, "to_density_matrix", unexpected_density)
    vec = np.eye(48).ravel() / np.sqrt(48)
    np.testing.assert_allclose(negativity(vec), 23.5)
    np.testing.assert_allclose(log_negativity(vec), np.log2(48))


@pytest.mark.parametrize("dim", [0, -2, [-2, -2], [-1, -4]])
def test_negativity_nonpositive_dim(dim):
    """Dimensions below 1 raise a clear error instead of a ZeroDivisionError or a reshape error."""
    rho = bell(0) @ bell(0).conj().T
    with pytest.raises(ValueError, match="must be positive"):
        negativity(rho, dim)
