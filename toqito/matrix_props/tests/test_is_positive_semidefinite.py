"""Test is_positive_semidefinite."""

import numpy as np
import pytest

from toqito.channel_metrics import diamond_distance
from toqito.channel_ops import kraus_to_choi
from toqito.channel_props import is_completely_positive
from toqito.matrix_props import is_positive_semidefinite
from toqito.perms import swap_operator


def test_is_positive_semidefinite():
    """Test that positive semidefinite matrix returns True."""
    mat = np.array([[1, -1], [-1, 1]])
    np.testing.assert_equal(is_positive_semidefinite(mat), True)


def test_is_not_positive_semidefinite():
    """Test that non-positive semidefinite matrix returns False."""
    mat = np.array([[-1, -1], [-1, -1]])
    np.testing.assert_equal(is_positive_semidefinite(mat), False)


def test_is_positive_semidefinite_uses_relative_tolerance():
    """Test that the eigenvalue cutoff honors relative tolerance."""
    mat = np.diag([1e6, -2e-2])
    np.testing.assert_equal(is_positive_semidefinite(mat, rtol=1e-8, atol=1e-8), False)
    np.testing.assert_equal(is_positive_semidefinite(mat, rtol=3e-8, atol=1e-8), True)


@pytest.mark.parametrize("factor", [1, 1e-5, 1e-7])
def test_small_indefinite_matrix_is_not_positive_semidefinite(factor):
    """Test that scaling an indefinite matrix down does not make it pass (issue #2142).

    Only `atol` (1e-8) should forgive a negative eigenvalue of a small matrix, not `rtol`.
    """
    pauli_z = np.diag([1.0, -1.0])
    np.testing.assert_equal(is_positive_semidefinite(factor * pauli_z), False)


def test_small_matrix_keeps_relative_tolerance():
    """Test that a matrix with small eigenvalues still gets `atol + rtol * max|eigenvalue|`.

    The -1.5e-8 eigenvalue is beyond `atol`, so the Cholesky fast path fails, but within
    `atol + rtol * 1e-3 = 2e-8`, so the eigenvalue test accepts it.
    """
    mat = np.diag([1e-3, -1.5e-8])
    np.testing.assert_equal(is_positive_semidefinite(mat), True)
    np.testing.assert_equal(is_positive_semidefinite(1e-5 * np.diag([1.0, 0.0])), True)


def test_scaled_transpose_map_is_not_completely_positive():
    """Test that the Choi matrix of the transpose map stays non-CP when scaled down (issue #2142)."""
    transpose_choi = swap_operator(2).astype(float)
    np.testing.assert_equal(is_completely_positive(transpose_choi), False)
    np.testing.assert_equal(is_completely_positive(1e-5 * transpose_choi), False)


@pytest.mark.parametrize("angle", [2e-5, 1e-5])
def test_diamond_distance_of_nearby_channels(angle):
    """Test that the diamond distance of channels about 1e-5 apart is not reported as 0 (issue #2142)."""
    identity = kraus_to_choi([np.eye(2)])
    rotation = kraus_to_choi([np.diag([1, np.exp(1j * angle)])])
    assert diamond_distance(rotation, identity) == pytest.approx(2 * np.sin(angle / 2), rel=1e-3)
