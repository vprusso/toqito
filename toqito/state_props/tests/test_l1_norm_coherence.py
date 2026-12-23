"""Test l1_norm_coherence."""

import numpy as np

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
