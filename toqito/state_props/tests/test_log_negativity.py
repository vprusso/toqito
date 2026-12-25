"""Test log_negativity."""

import numpy as np
import pytest

from toqito.state_props import log_negativity
from toqito.states import bell


@pytest.mark.parametrize(
    "rho, dim, expected_result",
    [
        # Test for log_negativity on rho.
        (
            np.array([[1 / 2, 0, 0, 1 / 2], [0, 0, 0, 0], [0, 0, 0, 0], [1 / 2, 0, 0, 1 / 2]]),
            None,
            1,
        ),
        # Test for log_negativity on rho (with dimension).
        (np.array([[1 / 2, 0, 0, 1 / 2], [0, 0, 0, 0], [0, 0, 0, 0], [1 / 2, 0, 0, 1 / 2]]), 2, 1),
    ],
)
def test_log_negativity(rho, dim, expected_result):
    """Test function works as expected for a valid input."""
    np.testing.assert_allclose(log_negativity(rho, dim), expected_result)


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
def test_log_negativity_invalid_input(rho, dim):
    """Test function works as expected for an invalid input."""
    with np.testing.assert_raises(ValueError):
        log_negativity(rho, dim)


def test_log_negativity_numpy_integer_dim():
    """A NumPy integer `dim` gives the same result as a Python integer."""
    vec = bell(0).ravel()
    np.testing.assert_allclose(log_negativity(vec, np.int64(2)), log_negativity(vec, 2))


@pytest.mark.parametrize("dim", [0, -2, [-2, -2], [-1, -4]])
def test_log_negativity_nonpositive_dim(dim):
    """Dimensions below 1 raise a clear error instead of a ZeroDivisionError or a reshape error."""
    rho = bell(0) @ bell(0).conj().T
    with pytest.raises(ValueError, match="must be positive"):
        log_negativity(rho, dim)
