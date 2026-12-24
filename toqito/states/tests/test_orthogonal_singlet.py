"""Test orthogonal_singlet."""

import numpy as np
import pytest

from toqito.matrix_ops import partial_transpose
from toqito.matrix_props import is_density
from toqito.perms import permute_systems
from toqito.state_props import is_ppt, is_separable
from toqito.states import orthogonal_singlet


@pytest.mark.parametrize("shield_dim", [2, 3, 4])
def test_orthogonal_singlet_bound_entangled(shield_dim):
    """The state is a PPT density operator on C^{2d} x C^{2d} that is certified entangled."""
    rho = orthogonal_singlet(shield_dim)
    dims = [2 * shield_dim, 2 * shield_dim]
    assert rho.shape == (4 * shield_dim**2, 4 * shield_dim**2)
    assert is_density(rho)
    assert is_ppt(rho, dim=dims)
    separable, witness = is_separable(rho, dim=dims)
    assert not separable
    assert "inconclusive" not in witness


def test_orthogonal_singlet_not_pt_invariant():
    """Unlike the private singlet, the state is not invariant under partial transposition."""
    rho = orthogonal_singlet(2)
    assert not np.allclose(partial_transpose(rho, [1], [4, 4]), rho)


def test_orthogonal_singlet_matches_definition():
    """For d = 2 the entries agree with the sum over kets in the docstring, where Q^0 = I and Q^1 = X."""
    d = 2
    p_1 = np.sqrt(d) / (1 + np.sqrt(d))
    q_mats = [np.eye(2), np.array([[0, 1], [1, 0]])]
    kets = np.eye(16).reshape(2, 2, d, d, 16)
    expected = np.zeros((16, 16))
    for i, j in np.ndindex(d, d):
        z_vec = (kets[0, 0, i, j] + q_mats[j][i] @ kets[1, 1, j]) / np.sqrt(2)
        expected += p_1 / d**2 * np.outer(z_vec, z_vec)
    for k in range(d):
        s_vec = np.tensordot(q_mats[k], kets[0, 1], axes=2) / np.sqrt(d)
        expected += (1 - p_1) / (2 * d) * (np.outer(s_vec, s_vec) + np.outer(kets[1, 0, k, k], kets[1, 0, k, k]))
    expected = permute_systems(expected, [0, 2, 1, 3], [2, 2, d, d])
    np.testing.assert_allclose(orthogonal_singlet(d), expected, atol=1e-14)


@pytest.mark.parametrize("shield_dim", [2, 3, 4])
def test_orthogonal_singlet_accepts_numpy_integer(shield_dim):
    """A NumPy integer gives the same state as a Python one."""
    np.testing.assert_array_equal(orthogonal_singlet(np.int64(shield_dim)), orthogonal_singlet(shield_dim))


@pytest.mark.parametrize("shield_dim", [1, 5, 6])
def test_orthogonal_singlet_invalid(shield_dim):
    """Shield dimensions other than 3 or a power of 2 are rejected."""
    with pytest.raises(ValueError):
        orthogonal_singlet(shield_dim)
