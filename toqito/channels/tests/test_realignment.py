"""Test realignment."""

import cvxpy
import numpy as np
import pytest
from scipy import sparse

from toqito.channels import realignment


def test_realignment_two_qubit():
    """Standard realignment map.

    When viewed as a map on block matrices, the realignment map takes each block of the original matrix and makes its
    vectorization the rows of the realignment matrix. This is illustrated by the following small example:
    """
    test_input_mat = np.array([[1, 2, 3, 4], [5, 6, 7, 8], [9, 10, 11, 12], [13, 14, 15, 16]])
    expected_res = np.array([[1, 2, 5, 6], [3, 4, 7, 8], [9, 10, 13, 14], [11, 12, 15, 16]])
    np.testing.assert_array_equal(realignment(test_input_mat), expected_res)


def test_realignment_non_square():
    """The realignment map sends |i⟩⟨j|⊗|k⟩⟨ℓ| to |i⟩⟨k|⊗|j⟩⟨ℓ|.

    Thus it changes the dimensions of matrices if the subsystems aren't square and of the same size. The following code
    computes the realignment of an operator X∈M5,2⊗M3,7:
    """
    test_input_mat = np.arange(1, 211).reshape(15, 14)
    expected_res = np.array(
        [
            [1, 2, 3, 4, 5, 6, 7, 15, 16, 17, 18, 19, 20, 21, 29, 30, 31, 32, 33, 34, 35],
            [8, 9, 10, 11, 12, 13, 14, 22, 23, 24, 25, 26, 27, 28, 36, 37, 38, 39, 40, 41, 42],
            [43, 44, 45, 46, 47, 48, 49, 57, 58, 59, 60, 61, 62, 63, 71, 72, 73, 74, 75, 76, 77],
            [50, 51, 52, 53, 54, 55, 56, 64, 65, 66, 67, 68, 69, 70, 78, 79, 80, 81, 82, 83, 84],
            [85, 86, 87, 88, 89, 90, 91, 99, 100, 101, 102, 103, 104, 105, 113, 114, 115, 116, 117, 118, 119],
            [92, 93, 94, 95, 96, 97, 98, 106, 107, 108, 109, 110, 111, 112, 120, 121, 122, 123, 124, 125, 126],
            [127, 128, 129, 130, 131, 132, 133, 141, 142, 143, 144, 145, 146, 147, 155, 156, 157, 158, 159, 160, 161],
            [134, 135, 136, 137, 138, 139, 140, 148, 149, 150, 151, 152, 153, 154, 162, 163, 164, 165, 166, 167, 168],
            [169, 170, 171, 172, 173, 174, 175, 183, 184, 185, 186, 187, 188, 189, 197, 198, 199, 200, 201, 202, 203],
            [176, 177, 178, 179, 180, 181, 182, 190, 191, 192, 193, 194, 195, 196, 204, 205, 206, 207, 208, 209, 210],
        ]
    )
    res = realignment(test_input_mat, np.array([[5, 3], [2, 7]]))
    np.testing.assert_array_equal(res, expected_res)


def test_realignment_non_square_list_dims():
    """Pass in dimensions are list (not np.array)."""
    test_input_mat = np.arange(1, 211).reshape(15, 14)
    expected_res = np.array(
        [
            [1, 2, 3, 4, 5, 6, 7, 15, 16, 17, 18, 19, 20, 21, 29, 30, 31, 32, 33, 34, 35],
            [8, 9, 10, 11, 12, 13, 14, 22, 23, 24, 25, 26, 27, 28, 36, 37, 38, 39, 40, 41, 42],
            [43, 44, 45, 46, 47, 48, 49, 57, 58, 59, 60, 61, 62, 63, 71, 72, 73, 74, 75, 76, 77],
            [50, 51, 52, 53, 54, 55, 56, 64, 65, 66, 67, 68, 69, 70, 78, 79, 80, 81, 82, 83, 84],
            [85, 86, 87, 88, 89, 90, 91, 99, 100, 101, 102, 103, 104, 105, 113, 114, 115, 116, 117, 118, 119],
            [92, 93, 94, 95, 96, 97, 98, 106, 107, 108, 109, 110, 111, 112, 120, 121, 122, 123, 124, 125, 126],
            [127, 128, 129, 130, 131, 132, 133, 141, 142, 143, 144, 145, 146, 147, 155, 156, 157, 158, 159, 160, 161],
            [134, 135, 136, 137, 138, 139, 140, 148, 149, 150, 151, 152, 153, 154, 162, 163, 164, 165, 166, 167, 168],
            [169, 170, 171, 172, 173, 174, 175, 183, 184, 185, 186, 187, 188, 189, 197, 198, 199, 200, 201, 202, 203],
            [176, 177, 178, 179, 180, 181, 182, 190, 191, 192, 193, 194, 195, 196, 204, 205, 206, 207, 208, 209, 210],
        ]
    )
    res = realignment(test_input_mat, [[5, 3], [2, 7]])
    np.testing.assert_array_equal(res, expected_res)


def test_realignment_int_dim():
    """Pass in dimension argument as integer."""
    test_input_mat = np.arange(1, 17).reshape(4, 4)

    expected_res = np.arange(1, 17).reshape(1, 16)

    res = realignment(test_input_mat, 1)
    np.testing.assert_array_equal(res, expected_res)


@pytest.mark.parametrize(
    "shape, dim, dims",
    [
        ((1, 6), [[1, 1], [2, 3]], (1, 1, 2, 3)),
        ((6, 1), [[2, 3], [1, 1]], (2, 3, 1, 1)),
        ((4, 4), 4, (4, 1, 4, 1)),
        ((4, 9), None, (2, 2, 3, 3)),
        ((6, 6), 2, (2, 3, 2, 3)),
    ],
)
def test_realignment_unequal_dims(shape, dim, dims):
    """Entry |i⟩|j⟩⟨k|⟨l| moves to |i⟩|k⟩⟨j|⟨l| when the subsystem dimensions differ."""
    row_a, row_b, col_a, col_b = dims
    mat = np.arange(np.prod(shape)).reshape(shape)

    expected_res = np.zeros((row_a * col_a, row_b * col_b), dtype=mat.dtype)
    for i, j, k, m in np.ndindex(dims):
        expected_res[i * col_a + k, j * col_b + m] = mat[i * row_b + j, k * col_b + m]

    np.testing.assert_array_equal(realignment(mat, dim), expected_res)


def test_realignment_invalid_dim():
    """Dimensions that do not match the matrix are rejected."""
    with pytest.raises(ValueError, match="InvalidDim"):
        realignment(np.eye(4), [3, 3])


def test_realignment_column_dim():
    """A column of dimensions applies to both the rows and the columns."""
    mat = np.arange(1, 17).reshape(4, 4)
    np.testing.assert_array_equal(realignment(mat, np.array([[2], [2]])), realignment(mat))


@pytest.mark.parametrize("dim", [1, 2, 4])
def test_realignment_numpy_integer_dim(dim):
    """A NumPy integer dimension gives the same result as the Python integer."""
    mat = np.arange(1, 17).reshape(4, 4)
    np.testing.assert_array_equal(realignment(mat, np.int64(dim)), realignment(mat, dim))


@pytest.mark.parametrize(
    "shape, dim",
    [
        ((4, 4), None),
        ((4, 4), 2),
        ((4, 4), [2, 2]),
        ((6, 6), np.int64(2)),
        ((4, 9), None),
        ((15, 14), [[5, 3], [2, 7]]),
        ((1, 6), [[1, 1], [2, 3]]),
    ],
)
def test_realignment_cvxpy(shape, dim):
    """The realignment of a cvxpy variable evaluates to the numeric realignment."""
    mat = np.arange(np.prod(shape)).reshape(shape)
    var = cvxpy.Variable(shape)
    var.value = mat

    res = realignment(var, dim)
    expected_res = realignment(mat, dim)

    assert isinstance(res, cvxpy.Expression)
    assert res.is_affine()
    assert res.shape == expected_res.shape
    np.testing.assert_array_equal(res.value, expected_res)


def test_realignment_cvxpy_invalid_dim():
    """Dimensions that do not match a cvxpy variable are rejected."""
    with pytest.raises(ValueError, match="InvalidDim"):
        realignment(cvxpy.Variable((4, 4)), [3, 3])


@pytest.mark.parametrize("to_sparse", [sparse.csr_array, sparse.csc_matrix])
def test_realignment_sparse(to_sparse):
    """The realignment of a sparse matrix is the dense realignment."""
    mat = np.arange(1, 17).reshape(4, 4)
    res = realignment(to_sparse(mat), 2)
    assert isinstance(res, np.ndarray)
    np.testing.assert_array_equal(res, realignment(mat, 2))


@pytest.mark.parametrize("dim", [0, -2, [-2, -2], [[-2, -2], [-2, -2]]])
def test_realignment_nonpositive_dim(dim):
    """Dimensions below 1 raise a clear error instead of a ZeroDivisionError or a reshape error."""
    with pytest.raises(ValueError, match="must be positive"):
        realignment(np.identity(4), dim)
