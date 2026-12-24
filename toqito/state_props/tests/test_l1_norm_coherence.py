"""Test l1_norm_coherence."""

import numpy as np
import pytest

from toqito.state_props import l1_norm_coherence


def test_l1_norm_coherence_maximally_coherence():
    """The l1-norm coherence of the maximally coherent state."""
    v_vec = np.ones((3, 1)) / np.sqrt(3)
    res = l1_norm_coherence(v_vec)
    np.testing.assert_allclose(res, 2)


def test_l1_norm_coherence_complex_state_is_real():
    """A state with complex entries gives a real float."""
    v_vec = np.array([1, 1j]) / np.sqrt(2)
    res = l1_norm_coherence(v_vec)
    assert isinstance(res, float)
    np.testing.assert_allclose(res, 1)


@pytest.mark.parametrize(
    "rho",
    [
        np.eye(13) / 13,
        np.eye(20) / 20,
        np.diag([0.4, 0.3, 0.2, 0.1]),
        np.diag([0.4, 0.3, 0.2, 0.1]).astype(complex),
    ],
)
def test_l1_norm_coherence_incoherent_state_is_exactly_zero(rho):
    """A diagonal state has coherence exactly zero, with no rounding residue of either sign."""
    assert l1_norm_coherence(rho) == 0


def test_l1_norm_coherence_small_off_diagonal():
    """Off-diagonal entries far smaller than the diagonal are summed without cancellation."""
    rho = np.diag([0.1, 0.2, 0.3, 0.4]).astype(complex)
    rho[0, 1], rho[1, 0] = 1e-14j, -1e-14j
    np.testing.assert_allclose(l1_norm_coherence(rho), 2e-14, rtol=1e-12)
