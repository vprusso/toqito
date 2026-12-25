"""Test max_mixed."""

import numpy as np
import pytest

from toqito.states import max_mixed


def test_max_mixed_dim_2_full():
    """Generate full 2-dimensional maximally mixed state."""
    expected_res = 1 / 2 * np.array([[1, 0], [0, 1]])
    res = max_mixed(2, is_sparse=False)
    np.testing.assert_allclose(res, expected_res)


def test_max_mixed_dim_2_sparse():
    """Generate sparse 2-dimensional maximally mixed state."""
    expected_res = 1 / 2 * np.array([[1, 0], [0, 1]])
    res = max_mixed(2, is_sparse=True).toarray()
    np.testing.assert_allclose(res, expected_res)


@pytest.mark.parametrize("dim", [-1, 0])
@pytest.mark.parametrize("is_sparse", [False, True])
def test_max_mixed_nonpositive_dim(dim, is_sparse):
    """A dimension below 1 raises ValueError instead of dividing by zero."""
    with pytest.raises(ValueError, match="positive integer"):
        max_mixed(dim, is_sparse)
