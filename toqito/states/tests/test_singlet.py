"""Test singlet."""

import numpy as np
import pytest

from toqito.states import bell, singlet


def test_gen_bell_dim_2():
    """Generalized singlet state for dim = 2."""
    dim = 2

    expected_res = bell(3) @ bell(3).conj().T

    res = singlet(dim)
    np.testing.assert_allclose(res, expected_res)


@pytest.mark.parametrize("dim", [-1, 0, 1])
def test_singlet_dim_too_small(dim):
    """There is no singlet state for dim < 2, so a ValueError is raised instead of returning NaN."""
    with pytest.raises(ValueError, match="dim >= 2"):
        singlet(dim)
