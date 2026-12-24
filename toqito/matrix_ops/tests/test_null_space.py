"""Tests for null_space."""

import numpy as np
import pytest

from toqito.matrix_ops import null_space


def test_null_space_simple_matrix():
    """Null space basis should annihilate the input matrix."""
    mat = np.array([[1, 1, 0], [0, 0, 0]], dtype=float)
    basis = null_space(mat)
    np.testing.assert_allclose(
        mat @ basis,
        np.zeros((2, basis.shape[1])),
        atol=1e-12,
    )


def test_null_space_empty_matrix_returns_empty_basis():
    """Zero-dimensional matrices yield an empty null space basis."""
    mat = np.zeros((0, 0), dtype=float)
    basis = null_space(mat)
    assert basis.shape == (0, 0)


def test_null_space_full_rank_returns_empty():
    """Full-rank matrices have a zero-dimensional null space."""
    mat = np.eye(3)
    basis = null_space(mat)
    assert basis.shape == (3, 0)


def test_null_space_invalid_dimension_raises():
    """Reject one-dimensional inputs that are not matrices."""
    with pytest.raises(ValueError):
        null_space(np.array([1, 2, 3]))


def test_null_space_scale_invariant():
    """A small scalar multiple of a full-rank matrix still has an empty null space."""
    assert null_space(1e-9 * np.eye(3)).shape[1] == 0


@pytest.mark.parametrize("shape", [(0, 3), (3, 0)])
def test_null_space_rectangular_empty_matrix(shape):
    """The kernel is a subspace of the input's column space, including empty matrices."""
    basis = null_space(np.zeros(shape))
    np.testing.assert_array_equal(basis, np.eye(shape[1]))


def test_null_space_tall_rank_deficient_matrix():
    """A tall matrix's kernel remains orthonormal and has the expected dimension."""
    rng = np.random.default_rng(42)
    mat = rng.standard_normal((100, 4))
    mat[:, 3] = mat[:, 0] + mat[:, 1]
    basis = null_space(mat)
    assert basis.shape == (4, 1)
    np.testing.assert_allclose(mat @ basis, 0, atol=1e-12)
    np.testing.assert_allclose(basis.conj().T @ basis, np.eye(1), atol=1e-12)
