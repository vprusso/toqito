"""Test is_commuting."""

import numpy as np

from toqito.matrix_props import is_commuting


def test_is_commuting_false():
    """Test if non-commuting matrices return False."""
    mat_1 = np.array([[0, 1], [0, 0]])
    mat_2 = np.array([[1, 0], [0, 0]])
    np.testing.assert_equal(is_commuting(mat_1, mat_2), False)


def test_is_commuting_true():
    """Test commuting matrices return True."""
    mat_1 = np.array([[1, 0, 0], [0, 1, 0], [1, 0, 2]])
    mat_2 = np.array([[2, 4, 0], [3, 1, 0], [-1, -4, 1]])
    np.testing.assert_equal(is_commuting(mat_1, mat_2), True)


def test_commuting_large_scale():
    """Matrices with a shared eigenbasis commute even at large scale."""
    rng = np.random.default_rng(42)
    u, _ = np.linalg.qr(rng.standard_normal((4, 4)) + 1j * rng.standard_normal((4, 4)))
    a = 1e4 * u @ np.diag([1, 2, 3, 4]) @ u.conj().T
    b = 1e4 * u @ np.diag([0.5, -1, 2.5, 7]) @ u.conj().T
    assert is_commuting(a, b)
    assert not is_commuting(1e4 * np.array([[0, 1], [0, 0]]), 1e4 * np.diag([1, 0]))
