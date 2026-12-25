"""Tests for the PSD rank of a matrix."""

import numpy as np
import pytest

from toqito.matrix_props import positive_semidefinite_rank

# Heinosaari matrix: PSD rank known to be 2 [@heinosaari2024can, Eq. 21].
_HEINOSAARI = 0.5 * np.array([[0, 1, 1], [1, 0, 1], [1, 1, 0]])


@pytest.mark.parametrize(
    "mat, expected",
    [
        # The PSD rank of the identity matrix is the dimension of the matrix.
        (np.eye(3), 3),
        # Scaling invariance: multiplying by a positive constant does not change PSD rank.
        (2 * np.eye(3), 3),
        (0.1 * np.eye(3), 3),
        # Rank-1 nonnegative matrix: J_3 = 1 * 1^T has PSD rank 1.
        (np.ones((3, 3)), 1),
        # Permutation invariance: reordering rows does not change PSD rank.
        (np.eye(3)[[1, 2, 0]], 3),
        # Heinosaari matrix: known PSD rank 2.
        (_HEINOSAARI, 2),
    ],
)
def test_positive_semidefinite_rank(mat, expected):
    """Checks the PSD rank of known cases."""
    assert positive_semidefinite_rank(mat) == expected


@pytest.mark.parametrize(
    "mat, expected_msg",
    [
        # Cannot compute PSD rank of negative matrix.
        (
            np.array([[-1, 2, 3], [4, -5, 6], [7, 8, 9]]),
            "Matrix must be nonnegative.",
        ),
        # Cannot compute PSD rank of non-square matrix.
        (
            np.array([[0, 1, 1], [1, 0, 1]]),
            "Matrix must be square.",
        ),
    ],
)
def test_positive_semidefinite_rank_raises_error(mat, expected_msg):
    """Ensure PSD rank catches non-compliant input matrices."""
    with pytest.raises(ValueError, match=expected_msg):
        positive_semidefinite_rank(mat)


def test_positive_semidefinite_rank_zero_matrix():
    """Zero matrix has PSD rank 0 by convention."""
    assert positive_semidefinite_rank(np.zeros((3, 3))) == 0


def test_positive_semidefinite_rank_scaling_invariance():
    """PSD rank is invariant under positive scaling."""
    mat = _HEINOSAARI
    base = positive_semidefinite_rank(mat)
    for scale in (0.5, 2.0, 10.0):
        assert positive_semidefinite_rank(scale * mat) == base


def test_positive_semidefinite_rank_deterministic():
    """Repeated calls produce the same result (deterministic seed)."""
    mat = _HEINOSAARI
    results = [positive_semidefinite_rank(mat) for _ in range(3)]
    assert all(r == results[0] for r in results)


def test_positive_semidefinite_rank_insufficient_max_rank():
    """When max_rank is below the true PSD rank, return None."""
    assert positive_semidefinite_rank(np.eye(3), max_rank=2) is None


def test_positive_semidefinite_rank_max_rank_none():
    """Identity matrix of size 4 found within default max_rank=10."""
    assert positive_semidefinite_rank(np.eye(4)) == 4
