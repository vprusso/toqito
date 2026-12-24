"""Test is_totally_positive."""

import re

import numpy as np
import pytest
from scipy.linalg import hilbert, pascal

from toqito.matrix_props import is_totally_positive


@pytest.mark.parametrize(
    "mat, tol, sub_sizes, expected_result",
    [
        # 2x2 matrix that is known to be totally positive.
        (np.array([[1, 2], [2, 5]]), 1e-6, None, True),
        # 2x2 matrix that is not totally positive.
        (np.array([[1, -2], [3, 4]]), 1e-6, None, False),
        # 3x3 that is totally positive.
        (np.array([[1, 2, 3], [2, 5, 8], [3, 8, 14]]), 1e-6, None, True),
        # 3x3 that is not totally positive
        (np.array([[1, 2, 3], [-1, -2, -3], [2, 5, 8]]), 1e-6, None, False),
        # Matrix with complex entries (which should not be totally positive).
        (np.array([[1 + 1j, 2], [3, 4]]), 1e-6, None, False),
        # Matrix that is borderline not totally positive due to a very small negative determinant.
        (np.array([[1, 2], [3, 4 - 1e-10]]), 1e-6, None, False),
        # Test specifying custom sizes for submatrices.
        (np.array([[1, 2, 3], [4, 5, 6], [7, 8, 9]]), 1e-6, [1, 2], False),
        # Test specifying a custom tolerance level.
        (np.array([[1, 2], [3, 4 - 1e-10]]), 1e-9, None, False),
        # Test a matrix that is just a single row or column.
        (np.array([[1, 2, 3]]), 1e-6, None, True),
        # Test the identity matrix, which is not totally positive.
        (np.identity(3), 1e-6, None, False),
        # Test a matrix with a zero determinant.
        (np.array([[1, 2], [2, 4]]), 1e-6, None, False),
        # A zero entry is a zero 1x1 minor.
        (np.identity(2), 1e-6, None, False),
        (np.array([[0]]), 1e-6, None, False),
    ],
)
def test_is_totally_positive(mat, tol, sub_sizes, expected_result):
    """Test function works as expected for a valid input."""
    np.testing.assert_equal(is_totally_positive(mat, atol=tol, sub_sizes=sub_sizes), expected_result)


@pytest.mark.parametrize(
    "mat, tol, sub_sizes",
    [
        # Empty matrix is an invalid input
        (np.array([]), 1e-6, None),
    ],
)
def test_is_totally_positive_invalid(mat, tol, sub_sizes):
    """Test function works as expected for an invalid input."""
    with pytest.raises(ValueError, match=re.escape("Cannot determine total positivity of an empty matrix.")):
        is_totally_positive(mat, atol=tol, sub_sizes=sub_sizes)


def test_scaled_hilbert_and_rectangular_pascal():
    """Positive scaling preserves total positivity even for small high-order minors."""
    for mat in (hilbert(4), pascal(5)[:4, :], pascal(5)[:, :4]):
        for scale in (1e-12, 1.0, 1e12):
            assert is_totally_positive(scale * mat)
            assert is_totally_positive(scale * mat, sub_sizes=[2, 3])


def test_noninitial_minor_when_order_is_restricted():
    """For order two alone, a non-adjacent column pair can give a negative determinant."""
    mat = np.array([[1, -1, 1], [1, -0.75, 0.5]])
    assert not is_totally_positive(mat, sub_sizes=[2])
    assert not is_totally_positive(np.eye(2), atol=0)
