"""Test is_block_positive."""

import sys

import numpy as np
import pytest
from picos import partial_transpose

from toqito.channels import choi
from toqito.matrix_props import is_block_positive
from toqito.perms import swap, swap_operator
from toqito.states import bell

# matrix for lemma 3 of :footcite:`Bandyopadhyay_2015_Limitations`
b_0 = bell(0)
b_3 = bell(3)
v_0 = np.kron(b_0, b_0)
y_mat = (
    np.kron(np.eye(4), b_0 @ b_0.T) / 2 + np.kron(b_3 @ b_3.T, partial_transpose(b_3 @ b_3.T, [0]))
) / 3 - v_0 @ v_0.T / 4
mat = swap(y_mat, [2, 3], [2, 2, 2, 2])


def test_is_block_positive_not_block_positive():
    """Small tolerance for lower bound block positive condition."""
    # Create a matrix that is definitely not block positive
    mat = np.array([[-1, 0], [0, 1]])

    # Set a very small tolerance to ensure the lower bound condition is met
    assert not is_block_positive(mat, rtol=1e-10)


@pytest.mark.parametrize(
    "input_mat, expected_bool_1_block, expected_bool_2_block",
    [
        # Test Swap is 1-block positive but not 2-block positive
        (swap_operator(2), True, False),
        (swap_operator(3), True, False),
        (swap_operator(4), True, False),
        # Test Choi map is 1-block positive but not 2-block positive.
        (choi(), True, False),
        # Test that the positive linear map introduced in :footcite:`Bandyopadhyay_2015_Limitations` is block positive
        (mat, True, None),
        # non-hermitian input is not is_block_positive
        (np.array([[1, 2, 3], [4, 5, 6], [7, 8, 9]]), False, None),
    ],
)
def test_is_block_positive(input_mat, expected_bool_1_block, expected_bool_2_block):
    """Test function works as expected for valid default inputs."""
    if expected_bool_2_block is not None:
        if expected_bool_1_block is True:
            assert is_block_positive(input_mat, rtol=0.001)
        else:
            assert not is_block_positive(input_mat, rtol=0.001)
        if expected_bool_2_block is True:
            assert is_block_positive(input_mat, k=2, rtol=0.001)
        else:
            assert not is_block_positive(input_mat, k=2, rtol=0.001)

    # when expected_bool_2_block  is None
    if expected_bool_1_block is True:
        assert is_block_positive(input_mat, rtol=0.001)
    else:
        assert not is_block_positive(input_mat, rtol=0.001)


@pytest.mark.parametrize(
    "input_mat, expected_bool",
    [
        # Test Swap is 1-block positive but not 2-block positive
        (swap_operator(2), True),
        (swap_operator(3), True),
        (swap_operator(4), True),
    ],
)
def test_dim_None(input_mat, expected_bool):
    """Check input dimensions are set correctly when the input is None."""
    if expected_bool is True:
        assert is_block_positive(input_mat, 1, None)


@pytest.mark.parametrize(
    "input_mat, input_dim",
    [
        # Test Swap is 1-block positive but not 2-block positive
        (swap_operator(2), 2),
        ((swap_operator(2), [2, 2])),
    ],
)
def test_dim_input(input_mat, input_dim):
    """Check input dimensions are set correctly when the input dim is an int or list."""
    assert is_block_positive(input_mat, 1, input_dim)


def test_is_block_positive_raises_when_bounds_inconclusive(monkeypatch):
    """If the S(k)-norm bounds don't decide k-block positivity, a clear RuntimeError is raised."""
    bp_module = sys.modules["toqito.matrix_props.is_block_positive"]

    def _fake_sk_operator_norm(mat, k, dim, op_norm, effort):
        # Return bounds that straddle op_norm beyond the rtol band so both
        # upper_bound <= op_norm*(1+rtol) and lower_bound >= op_norm*(1-rtol)
        # are false; this forces the inconclusive branch.
        return 0.5, 2.0

    monkeypatch.setattr(bp_module, "sk_operator_norm", _fake_sk_operator_norm)

    with pytest.raises(RuntimeError, match="Unable to determine k-block positivity"):
        is_block_positive(swap_operator(3), k=1, rtol=1e-5)


def test_is_block_positive_symmetric_k_block_and_inconclusive():
    """2-block positivity holds under party swap, and inconclusive bounds raise RuntimeError (#2151)."""
    s_sq = np.array([0.3, 0.3, 0.4])
    psi = np.zeros(9)
    psi[[0, 4, 8]] = np.sqrt(s_sq)
    x_mat = 2 * np.kron(np.eye(3), np.diag(s_sq)) - np.outer(psi, psi)

    assert is_block_positive(x_mat, k=2)
    assert is_block_positive(swap(x_mat, [1, 2], [3, 3]), k=2)

    for kwargs in (
        {"mat": swap_operator(3), "effort": 0},
        {"mat": choi(), "effort": 1},
        {"mat": choi(), "rtol": 1e-6},
    ):
        with pytest.raises(RuntimeError, match="Unable to determine k-block positivity"):
            is_block_positive(**kwargs)


def test_is_block_positive_numpy_integer_dim():
    """A NumPy integer `dim` gives the same result as a Python integer."""
    mat = swap_operator(2)
    assert is_block_positive(mat, 1, np.int64(2)) == is_block_positive(mat, 1, 2)


@pytest.mark.parametrize("k", [0, -1])
def test_is_block_positive_nonpositive_k(k):
    """A k below 1 raises a clear error, also for PSD inputs that used to return True."""
    with pytest.raises(ValueError, match="positive integer"):
        is_block_positive(np.identity(4) / 4, k)


@pytest.mark.parametrize("dim", [3, 5, -2, 0, [3, 3], [2, 3], [-2, -2]])
def test_is_block_positive_invalid_dim(dim):
    """A dim that does not split the matrix raises instead of silently returning False or failing later."""
    witness = np.identity(4) - 2 * bell(0) @ bell(0).conj().T
    with pytest.raises(ValueError, match="dim"):
        is_block_positive(witness, dim=dim)


def test_is_block_positive_witness_with_valid_dim():
    """The same witness is block positive when the dimensions are right."""
    witness = np.identity(4) - 2 * bell(0) @ bell(0).conj().T
    assert is_block_positive(witness, dim=2)
    assert is_block_positive(witness, dim=[2, 2])


def test_is_block_positive_size_without_default_split():
    """A size that cannot be split by default asks for `dim` instead of guessing [3, 3] for a size of 8."""
    with pytest.raises(ValueError, match="please provide `dim`"):
        is_block_positive(-np.identity(8))
