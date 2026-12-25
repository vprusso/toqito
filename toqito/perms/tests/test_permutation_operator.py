"""Test permutation_operator."""

import numpy as np
import pytest
from scipy import sparse

from toqito.perms import permutation_operator, swap_operator


def test_permutation_operator_standard_swap():
    """Generates the standard swap operator on two qubits with zero-based indexing."""
    expected_res = np.array([[1, 0, 0, 0], [0, 0, 1, 0], [0, 1, 0, 0], [0, 0, 0, 1]])

    res = permutation_operator(2, [1, 0])

    bool_mat = np.isclose(res, expected_res)
    np.testing.assert_equal(np.all(bool_mat), True)


def test_permutation_operator_standard_swap_list_dim():
    """Generates the standard swap operator on two qubits with zero-based indexing."""
    expected_res = np.array([[1, 0, 0, 0], [0, 0, 1, 0], [0, 1, 0, 0], [0, 0, 0, 1]])

    res = permutation_operator([2, 2], [1, 0])

    bool_mat = np.isclose(res, expected_res)
    np.testing.assert_equal(np.all(bool_mat), True)


def test_permutation_operator_sparse_option():
    """Sparse swap operator on two qutrits with zero-based indexing."""
    res = permutation_operator(3, [1, 0], False, True)
    assert isinstance(res, sparse.csr_array)
    res = res.toarray()

    expected_res = np.array(
        [
            [1, 0, 0, 0, 0, 0, 0, 0, 0],
            [0, 0, 0, 1, 0, 0, 0, 0, 0],
            [0, 0, 0, 0, 0, 0, 1, 0, 0],
            [0, 1, 0, 0, 0, 0, 0, 0, 0],
            [0, 0, 0, 0, 1, 0, 0, 0, 0],
            [0, 0, 0, 0, 0, 0, 0, 1, 0],
            [0, 0, 1, 0, 0, 0, 0, 0, 0],
            [0, 0, 0, 0, 0, 1, 0, 0, 0],
            [0, 0, 0, 0, 0, 0, 0, 0, 1],
        ]
    )
    bool_mat = np.isclose(res, expected_res)
    np.testing.assert_equal(np.all(bool_mat), True)


def test_permutation_operator_dim_3_perm_0_1():
    """Test permutation operator when dim is 3 and perm is [0, 1] using zero-based indexing."""
    res = permutation_operator(3, [0, 1])
    expected_res = np.identity(9)
    bool_mat = np.isclose(res, expected_res)
    np.testing.assert_equal(np.all(bool_mat), True)


def test_permutation_operator_dim_2_perm_0_2_1():
    """Test permutation operator when dim is 2 and perm is [0, 2, 1] using zero-based indexing."""
    res = permutation_operator(2, [0, 2, 1])
    expected_res = np.array(
        [
            [
                [1, 0, 0, 0, 0, 0, 0, 0],
                [0, 0, 1, 0, 0, 0, 0, 0],
                [0, 1, 0, 0, 0, 0, 0, 0],
                [0, 0, 0, 1, 0, 0, 0, 0],
                [0, 0, 0, 0, 1, 0, 0, 0],
                [0, 0, 0, 0, 0, 0, 1, 0],
                [0, 0, 0, 0, 0, 1, 0, 0],
                [0, 0, 0, 0, 0, 0, 0, 1],
            ]
        ]
    )
    bool_mat = np.isclose(res, expected_res)
    np.testing.assert_equal(np.all(bool_mat), True)


def test_permutation_operator_dim_2_2_perm_0_1():
    """Test permutation operator when dim is [2, 2] and perm is [0, 1] using zero-based indexing."""
    res = permutation_operator([2, 2], [0, 1])
    expected_res = np.identity(4)
    bool_mat = np.isclose(res, expected_res)
    np.testing.assert_equal(np.all(bool_mat), True)


def test_permutation_operator_dim_2_2_perm_1_0():
    """Test permutation operator when dim is [2, 2] and perm is [1, 0] using zero-based indexing."""
    res = permutation_operator([2, 2], [1, 0])
    expected_res = np.array([[1, 0, 0, 0], [0, 0, 1, 0], [0, 1, 0, 0], [0, 0, 0, 1]])
    bool_mat = np.isclose(res, expected_res)
    np.testing.assert_equal(np.all(bool_mat), True)


def test_permutation_operator_dim_as_array():
    """`dim` provided as a numpy array is accepted (covers the ndarray branch)."""
    res = permutation_operator(np.array([2, 2]), [1, 0])
    expected_res = np.array([[1, 0, 0, 0], [0, 0, 1, 0], [0, 1, 0, 0], [0, 0, 0, 1]])
    np.testing.assert_allclose(res, expected_res)


@pytest.mark.parametrize("inv_perm", [False, True])
def test_permutation_operator_sparse_matches_dense(inv_perm):
    """The sparse operator has the same entries as the dense one, for unequal dimensions and an inverse permutation."""
    dense = permutation_operator([2, 3, 4], [2, 0, 1], inv_perm)
    res = permutation_operator([2, 3, 4], [2, 0, 1], inv_perm, True)
    assert isinstance(res, sparse.csr_array)
    np.testing.assert_array_equal(res.toarray(), dense)


def test_permutation_operator_invalid_perm():
    """A `perm` that is not a permutation of the subsystem indices is rejected."""
    with pytest.raises(ValueError, match="InvalidPerm"):
        permutation_operator([2, 2], [0, 0])


@pytest.mark.parametrize("dim", [0, -1, [2, 0], [0, 0]])
def test_permutation_operator_nonpositive_dim(dim):
    """A subsystem dimension below 1 raises instead of returning an empty matrix or failing in a reshape."""
    with pytest.raises(ValueError, match="at least 1"):
        permutation_operator(dim, [1, 0])


def test_swap_operator_nonpositive_dim():
    """swap_operator goes through permutation_operator, so a zero dimension raises there too."""
    with pytest.raises(ValueError, match="at least 1"):
        swap_operator(0)
