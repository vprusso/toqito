"""Test is_permutation."""

import numpy as np
from scipy import sparse

from toqito.matrix_props import is_permutation


def test_is_simple_permutation():
    """Test if matrix is a simple permutation matrix."""
    mat = np.array([[1, 0, 0], [0, 0, 1], [0, 1, 0]])
    np.testing.assert_equal(is_permutation(mat), True)


def test_is_not_square_matrix():
    """Test non-square matrix and thus will fail."""
    mat = np.array([[1, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]])
    np.testing.assert_equal(is_permutation(mat), False)


def test_is_not_binary_value_matrix():
    """Test a non-permutation matrix with one element being 9 which is not in set (0,1)."""
    mat = np.array([[0, 0, 0, 9], [1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0]])
    np.testing.assert_equal(is_permutation(mat), False)


def test_is_matrix_with_nonunitary_row_sum():
    """Test a non-permutation matrix where the unitary row sum check will fail."""
    mat = np.array([[0, 1, 1, 0], [1, 0, 0, 0], [0, 0, 0, 1], [0, 0, 1, 0]])
    np.testing.assert_equal(is_permutation(mat), False)


def test_is_matrix_with_nonunitary_column_sum():
    """Test a non-permutation matrix where the unitary column sum check will fail."""
    mat = np.array([[0, 0, 1, 0], [1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0]])
    np.testing.assert_equal(is_permutation(mat), False)


def test_is_matrix_with_fractional_values_and_unitary_sums():
    """Test a non-permutation matrix with fractional values that passes the unitary sum check."""
    mat = np.array([[0.5, 0.5], [0.5, 0.5]])
    np.testing.assert_equal(is_permutation(mat), False)


def test_is_matrix_with_negative_values_and_unitary_sums():
    """Test a non-permutation matrix with some negative values that passes the unitary sum check."""
    mat = np.array([[2, -1], [-1, 2]])
    np.testing.assert_equal(is_permutation(mat), False)


def test_is_permutation_tolerance_and_shape():
    """Float noise is tolerated; non-square and fractional matrices are rejected."""
    np.testing.assert_equal(is_permutation(np.array([[0.0, 1.0], [1.0, 0.0]]) + 1e-12), True)
    np.testing.assert_equal(is_permutation(np.array([[1, 0, 0], [0, 1, 0]])), False)
    np.testing.assert_equal(is_permutation(np.array([[0.5, 0.5], [0.5, 0.5]])), False)


def test_sparse_permutation_matrix():
    """Check sparse permutations without requiring a dense array."""
    assert is_permutation(sparse.eye_array(3, format="csr"))
    assert is_permutation(sparse.coo_matrix([[0, 1], [1, 0]]))
    assert not is_permutation(sparse.csr_array([[1, 0], [1, 0]]))
    assert not is_permutation(sparse.csr_array([[0.5, 0.5], [0.5, 0.5]]))


def test_sparse_permutation_with_duplicate_entries():
    """Duplicate coordinates must be combined before checking matrix values."""
    mat = sparse.coo_array(([0.5, 0.5, 1.0], ([0, 0, 1], [1, 1, 0])), shape=(2, 2))
    assert is_permutation(mat)
