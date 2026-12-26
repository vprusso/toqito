"""Test is_positive_semidefinite."""

import numpy as np

from toqito.matrix_props import is_positive_semidefinite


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


def test_is_positive_semidefinite_small_matrix_uses_eigenvalue_scale():
    """The tolerance follows the eigenvalue scale instead of a floor of one."""
    pauli_z = np.diag([1.0, -1.0])
    np.testing.assert_equal(is_positive_semidefinite(1e-5 * pauli_z), False)
    np.testing.assert_equal(is_positive_semidefinite(1e-5 * np.eye(2)), True)


def test_small_matrix_keeps_relative_tolerance():
    """A small matrix still gets the tolerance `atol + rtol * max|eigenvalue|`.

    The eigenvalue -1.5e-8 is below `-atol = -1e-8` but above `-(atol + rtol * 1e-3) = -2e-8`.
    """
    np.testing.assert_equal(is_positive_semidefinite(np.diag([1e-3, -1.5e-8])), True)
