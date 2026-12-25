"""Test fourier."""

import numpy as np
import pytest

from toqito.matrices import fourier


def test_fourier_dim_2():
    """Fourier matrix of dimension 2."""
    expected_res = np.array([[1 / np.sqrt(2), 1 / np.sqrt(2)], [1 / np.sqrt(2), -1 / np.sqrt(2)]])

    res = fourier(2)

    bool_mat = np.isclose(res, expected_res)
    np.testing.assert_equal(np.all(bool_mat), True)


@pytest.mark.parametrize("dim", [-1, 0])
def test_fourier_nonpositive_dim(dim):
    """A dimension below 1 raises ValueError instead of dividing by zero or returning an empty array."""
    with pytest.raises(ValueError, match="positive integer"):
        fourier(dim)
