"""Test private_singlet."""

import numpy as np
import pytest

from toqito.matrix_ops import partial_transpose
from toqito.matrix_props import is_density
from toqito.perms import permute_systems
from toqito.state_props import is_ppt, is_separable
from toqito.states import private_singlet


@pytest.mark.parametrize("shield_dim", [2, 3])
def test_private_singlet_bound_entangled(shield_dim):
    """The state is a density operator on C^{2d} x C^{2d}, PT-invariant across the Alice|Bob cut, and entangled."""
    rho = private_singlet(shield_dim)
    dims = [2 * shield_dim, 2 * shield_dim]
    assert rho.shape == (4 * shield_dim**2, 4 * shield_dim**2)
    assert is_density(rho)
    np.testing.assert_allclose(partial_transpose(rho, [1], dims), rho, atol=1e-12)
    assert is_ppt(rho, dim=dims)
    separable, witness = is_separable(rho, dim=dims)
    assert not separable
    assert "inconclusive" not in witness


@pytest.mark.parametrize("d", [2, 3, 5])
def test_private_singlet_matches_definition(d):
    """The entries agree with the sum over kets in the docstring."""
    p_1 = np.sqrt(d) / (1 + np.sqrt(d))
    kets = np.eye(4 * d * d).reshape(2, 2, d, d, -1)
    expected = np.zeros((4 * d * d, 4 * d * d), dtype=complex)
    for i, j in np.ndindex(d, d):
        phase = np.exp(2j * np.pi * i * j / d) / np.sqrt(d)
        for key in (0, 1):
            expected += p_1 / (2 * d**2) * np.outer(kets[key, key, i, j], kets[key, key, i, j])
        cross = p_1 / (2 * d**1.5) * phase * np.outer(kets[0, 0, i, j], kets[1, 1, j, i])
        cross += (1 - p_1) / (2 * d) * phase * np.outer(kets[0, 1, i, i], kets[1, 0, j, j])
        expected += cross + cross.conj().T
    for i in range(d):
        for key in (0, 1):
            expected += (1 - p_1) / (2 * d) * np.outer(kets[key, 1 - key, i, i], kets[key, 1 - key, i, i])
    np.testing.assert_allclose(private_singlet(d), permute_systems(expected, [0, 2, 1, 3], [2, 2, d, d]), atol=1e-14)


def test_private_singlet_invalid():
    """A shield dimension below 2 is rejected."""
    with pytest.raises(ValueError):
        private_singlet(1)
