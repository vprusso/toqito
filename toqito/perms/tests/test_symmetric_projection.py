"""Test symmetric_projection."""

import math
import re
from itertools import permutations

import numpy as np
import pytest

from toqito.perms import permutation_operator, symmetric_projection


def test_symmetric_projection_dim_2_pval_1():
    """Symmetric_projection where the dimension is 2 and p_val is 1."""
    res = symmetric_projection(dim=2, p_val=1)
    expected_res = np.array([[1, 0], [0, 1]])

    bool_mat = np.isclose(res, expected_res)
    np.testing.assert_equal(np.all(bool_mat), True)


def test_symmetric_projection_dim_2_pval_default_2():
    """Generates the symmetric_projection where the dimension is 2."""
    res = symmetric_projection(dim=2)
    expected_res = np.array([[1, 0, 0, 0], [0, 0.5, 0.5, 0], [0, 0.5, 0.5, 0], [0, 0, 0, 1]])

    bool_mat = np.isclose(res, expected_res)
    np.testing.assert_equal(np.all(bool_mat), True)


# def test_symmetric_projection_dim_2_pval_2_partial_true():
#     """Generates the symmetric_projection where the dimension is 2 and partial is True."""
#     res = symmetric_projection(dim=2, p_val=2, partial=True)
#     expected_res = np.array([[1, 0, 0, 0], [0, 0.5, 0.5, 0], [0, 0.5, 0.5, 0], [0, 0, 0, 1]])
#
#     bool_mat = np.isclose(res, expected_res)
#     np.testing.assert_equal(np.all(bool_mat), True)


def test_symmetric_projection_dim_2_partial_true():
    """Symmetric_projection where the dimension is 2 and partial is True."""
    res = symmetric_projection(dim=2, p_val=2, partial=True)
    expected_res = symmetric_projection(dim=2, p_val=2, partial=False)

    bool_mat = np.isclose(res @ res.conj().T, expected_res)
    np.testing.assert_equal(np.all(bool_mat), True)


def test_symmetric_projection_dim_2_pval_3():
    """Symmetric_projection where the dimension is 2 and p_val is 3."""
    res = symmetric_projection(dim=2, p_val=3)
    expected_res = np.array(
        [
            [1, 0, 0, 0, 0, 0, 0, 0],
            [0, 1 / 3, 1 / 3, 0, 1 / 3, 0, 0, 0],
            [0, 1 / 3, 1 / 3, 0, 1 / 3, 0, 0, 0],
            [0, 0, 0, 1 / 3, 0, 1 / 3, 1 / 3, 0],
            [0, 1 / 3, 1 / 3, 0, 1 / 3, 0, 0, 0],
            [0, 0, 0, 1 / 3, 0, 1 / 3, 1 / 3, 0],
            [0, 0, 0, 1 / 3, 0, 1 / 3, 1 / 3, 0],
            [0, 0, 0, 0, 0, 0, 0, 1],
        ]
    )

    bool_mat = np.isclose(res, expected_res)
    np.testing.assert_equal(np.all(bool_mat), True)


def test_symmetric_projection_dim_3_pval_2():
    """Symmetric_projection where the dimension is 3 and p_val is 2."""
    res = symmetric_projection(dim=3, p_val=2)
    expected_res = np.array(
        [
            [1, 0, 0, 0, 0, 0, 0, 0, 0],
            [0, 1 / 2, 0, 1 / 2, 0, 0, 0, 0, 0],
            [0, 0, 1 / 2, 0, 0, 0, 1 / 2, 0, 0],
            [0, 1 / 2, 0, 1 / 2, 0, 0, 0, 0, 0],
            [0, 0, 0, 0, 1, 0, 0, 0, 0],
            [0, 0, 0, 0, 0, 1 / 2, 0, 1 / 2, 0],
            [0, 0, 1 / 2, 0, 0, 0, 1 / 2, 0, 0],
            [0, 0, 0, 0, 0, 1 / 2, 0, 1 / 2, 0],
            [0, 0, 0, 0, 0, 0, 0, 0, 1],
        ]
    )

    bool_mat = np.isclose(res, expected_res)
    np.testing.assert_equal(np.all(bool_mat), True)


def test_symmetric_projection_dim_4_pval_2():
    """Symmetric_projection where the dimension is 4 and p_val is 2."""
    res = symmetric_projection(dim=4, p_val=2)
    expected_res = np.array(
        [
            [1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
            [0, 1 / 2, 0, 0, 1 / 2, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
            [0, 0, 1 / 2, 0, 0, 0, 0, 0, 1 / 2, 0, 0, 0, 0, 0, 0, 0],
            [0, 0, 0, 1 / 2, 0, 0, 0, 0, 0, 0, 0, 0, 1 / 2, 0, 0, 0],
            [0, 1 / 2, 0, 0, 1 / 2, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
            [0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
            [0, 0, 0, 0, 0, 0, 1 / 2, 0, 0, 1 / 2, 0, 0, 0, 0, 0, 0],
            [0, 0, 0, 0, 0, 0, 0, 1 / 2, 0, 0, 0, 0, 0, 1 / 2, 0, 0],
            [0, 0, 1 / 2, 0, 0, 0, 0, 0, 1 / 2, 0, 0, 0, 0, 0, 0, 0],
            [0, 0, 0, 0, 0, 0, 1 / 2, 0, 0, 1 / 2, 0, 0, 0, 0, 0, 0],
            [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0],
            [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1 / 2, 0, 0, 1 / 2, 0],
            [0, 0, 0, 1 / 2, 0, 0, 0, 0, 0, 0, 0, 0, 1 / 2, 0, 0, 0],
            [0, 0, 0, 0, 0, 0, 0, 1 / 2, 0, 0, 0, 0, 0, 1 / 2, 0, 0],
            [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1 / 2, 0, 0, 1 / 2, 0],
            [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1],
        ]
    )

    bool_mat = np.isclose(res, expected_res)
    np.testing.assert_equal(np.all(bool_mat), True)


def test_symmetric_projection_dim_4_pval_2_partial_true():
    """Dimension is 4, p_val is 2, and partial is True."""
    res = symmetric_projection(dim=4, p_val=2, partial=True)
    expected_res = symmetric_projection(dim=4, p_val=2, partial=False)

    bool_mat = np.isclose(res @ res.conj().T, expected_res)
    np.testing.assert_equal(np.all(bool_mat), True)


def test_symmetric_projection_invalid_dim():
    """Test for invalid dimension."""
    with pytest.raises(ValueError, match=re.escape("InvalidDim: `dim` must be at least 1.")):
        symmetric_projection(dim=0, p_val=2)


def test_symmetric_projection_invalid_pval():
    """Test for invalid p_val."""
    with pytest.raises(ValueError, match=re.escape("InvalidPVal: `p_val` must be at least 1.")):
        symmetric_projection(dim=2, p_val=0)


@pytest.mark.parametrize("dim, p_val", [(2, 2), (2, 4), (3, 3), (4, 2), (2, 5), (3, 4)])
def test_symmetric_projection_matches_permutation_average(dim, p_val):
    """The projection equals the average of the permutation operators, and `partial` is an orthonormal basis of it."""
    expected = sum(permutation_operator(dim, list(perm)) for perm in permutations(range(p_val)))
    expected /= math.factorial(p_val)
    np.testing.assert_allclose(symmetric_projection(dim, p_val), expected, atol=1e-12)

    basis = symmetric_projection(dim, p_val, partial=True)
    assert basis.shape == (dim**p_val, math.comb(dim + p_val - 1, p_val))
    np.testing.assert_allclose(basis.T @ basis, np.eye(basis.shape[1]), atol=1e-12)
    np.testing.assert_allclose(basis @ basis.T, expected, atol=1e-12)
