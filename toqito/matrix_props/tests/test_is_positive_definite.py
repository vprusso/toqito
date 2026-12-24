"""Test is_positive_definite."""

import numpy as np
import pytest

from toqito.matrix_props import is_positive_definite


def test_is_positive_definite():
    """Check that positive definite matrix returns True."""
    mat = np.array([[2, -1, 0], [-1, 2, -1], [0, -1, 2]])
    np.testing.assert_equal(is_positive_definite(mat), True)


def test_is_not_positive_definite_negative_definite():
    """Check that negative definite matrix returns False."""
    mat = np.array([[-1, -1], [-1, -1]])
    np.testing.assert_equal(is_positive_definite(mat), False)


def test_is_not_positive_definite_rank_deficient():
    """Check that non-positive definite matrix returns False."""
    c_var = 1 / np.sqrt(3)
    gram = np.array(
        [
            [1, c_var, c_var, c_var],
            [c_var, 1, c_var * 1j, (1 + c_var * 1j) / 2],
            [c_var, -c_var * 1j, 1, (1 - c_var * 1j) / 2],
            [c_var, (1 - c_var * 1j) / 2, (1 + c_var * 1j) / 2, 1],
        ]
    )
    np.testing.assert_equal(is_positive_definite(gram), False)


def test_is_positive_definite_not_hermitian():
    """Input must be a Hermitian matrix."""
    mat = np.array([[1, 2, 3], [4, 5, 6], [7, 8, 9]])
    np.testing.assert_equal(is_positive_definite(mat), False)


def test_is_positive_definite_blas_accuracy():
    """Mathematically PSD matrix is identified as such regardless of BLAS implementation."""
    rng = np.random.default_rng(100)
    dim = 6
    x = rng.standard_normal((dim, dim)) + 1j * rng.standard_normal((dim, dim)) + 0.1 * np.eye(dim)
    np.testing.assert_equal(is_positive_definite(x @ x.conj().T + 0.1 * np.eye(dim)), True)


@pytest.mark.parametrize(
    "mat",
    [
        # Projector onto |+>.
        np.full((2, 2), 0.5),
        # Projector onto |0>.
        np.diag([1.0, 0.0]),
        # Zero matrix.
        np.zeros((3, 3)),
        # Complex rank-one projector.
        np.array([[0.5, -0.5j], [0.5j, 0.5]]),
    ],
)
def test_is_not_positive_definite_singular(mat):
    """A singular positive semidefinite matrix is not positive definite."""
    np.testing.assert_equal(is_positive_definite(mat), False)


def test_is_not_positive_definite_random_rank_deficient():
    """No rank-deficient Gram matrix is accepted, whatever the rounding in its last pivot."""
    rng = np.random.default_rng(0)
    grams = [x @ x.T for x in rng.standard_normal((1000, 4, 3))]
    assert sum(is_positive_definite(gram) for gram in grams) == 0


def test_is_not_positive_definite_within_tolerance():
    """An eigenvalue at or below `atol + rtol * max|eigenvalue|` counts as zero."""
    np.testing.assert_equal(is_positive_definite(np.diag([1.0, 1e-6])), False)
    np.testing.assert_equal(is_positive_definite(np.diag([1.0, 1e-6]), rtol=1e-8), True)
    np.testing.assert_equal(is_positive_definite(np.diag([1.0, 1e-4])), True)


def test_is_positive_definite_returns_bool():
    """The result is a built-in bool for both outcomes."""
    assert isinstance(is_positive_definite(np.eye(2)), bool)
    assert isinstance(is_positive_definite(np.diag([1.0, 0.0])), bool)


def test_is_positive_definite_empty_matrix():
    """The empty matrix is vacuously positive definite."""
    np.testing.assert_equal(is_positive_definite(np.zeros((0, 0))), True)
