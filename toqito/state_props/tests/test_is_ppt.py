"""Test is_ppt."""

import numpy as np
import pytest

from toqito.state_props import is_npt, is_ppt
from toqito.states import bell, horodecki, isotropic


@pytest.mark.parametrize(
    "mat, sys, dim, tol, expected_result",
    [
        # Check that PPT matrix returns True.
        (np.identity(9), 2, None, None, True),
        # Check that PPT matrix returns True with dim and sys specified.
        (np.identity(9), 2, [3], None, True),
        # Check that PPT matrix returns True.
        (np.identity(9), 2, [3], 1e-10, True),
        # Entangled state of dimension 2 will violate PPT criterion.
        (bell(2) @ bell(2).conj().T, 2, None, None, False),
        # Horodecki state is an example of an entangled PPT state.
        (horodecki(0.5, [3, 3]), 2, None, None, True),
    ],
)
def test_is_ppt(mat, sys, dim, tol, expected_result):
    """Test function works as expected for a valid input."""
    np.testing.assert_equal(is_ppt(mat=mat, sys=sys, dim=dim, tol=tol), expected_result)


def test_is_ppt_dimension_not_a_perfect_square():
    """A matrix whose dimension is not a perfect square cannot be split into two subsystems."""
    mat = np.array([[1, 2], [0, 1]])  # 2 is not a perfect square, so dim becomes [[1, 1], [1, 1]]

    with pytest.raises(ValueError, match="cannot reshape"):
        is_ppt(mat)


@pytest.mark.parametrize("sys, dim", [(2, 2), (2, np.int64(2)), ([2], [2, 2]), (np.array([2]), np.array([2, 2]))])
def test_is_ppt_scalar_dim_and_vector_sys(sys, dim):
    """A scalar `dim` and a vector `sys` agree with the default arguments."""
    rho = bell(0) @ bell(0).conj().T
    assert not is_ppt(rho, sys, dim)
    assert is_npt(rho, sys, dim)
    assert is_ppt(np.identity(4), sys, dim)


def test_is_ppt_forwards_small_tol_as_atol():
    """A small `tol` is used as both the relative and the absolute tolerance."""
    rho = isotropic(2, 1 / 3 + 1e-8)
    assert not is_ppt(rho, tol=0)


@pytest.mark.parametrize("sys", [0, 3, -1, [2, 2]])
def test_is_ppt_invalid_sys(sys):
    """Subsystems are counted from 1; a bad or repeated index raises instead of wrapping or cancelling out."""
    rho = bell(0) @ bell(0).conj().T
    with pytest.raises(ValueError, match="Each index in `sys`"):
        is_ppt(rho, sys, [2, 2])


def test_is_npt_invalid_sys():
    """is_npt passes `sys` to is_ppt, so a repeated index raises there too."""
    rho = bell(0) @ bell(0).conj().T
    with pytest.raises(ValueError, match="Each index in `sys`"):
        is_npt(rho, [2, 2], [2, 2])


def test_is_ppt_column_dim():
    """Dimensions given as a column work like a list."""
    rho = bell(0) @ bell(0).conj().T
    assert not is_ppt(rho, 2, np.array([[2], [2]]))
    assert is_ppt(np.identity(8), 3, np.array([[2], [2], [2]]))
