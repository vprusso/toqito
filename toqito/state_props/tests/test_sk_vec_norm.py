"""Test sk_vector_norm."""

import numpy as np
import pytest

from toqito.state_props import sk_vector_norm
from toqito.states import bell, max_entangled


@pytest.mark.parametrize("n, k", [(4, 1), (4, 2), (5, 2)])
def test_sk_norm_maximally_entangled_state(n, k):
    """The S(k)-norm of the maximally entangled state."""
    v_vec = max_entangled(n)
    res = sk_vector_norm(v_vec, k=k)
    assert np.isclose(res, np.sqrt(k / n))


@pytest.mark.parametrize("n, k, dim", [(4, 2, 1), (4, 2, [1, 16]), (5, 2, 1), (5, 2, [1, 25])])
def test_sk_norm_maximally_entangled_state_with_dim(n, k, dim):
    """The S(k)-norm of the maximally entangled state where k> input_dim."""
    v_vec = max_entangled(n)
    res = sk_vector_norm(v_vec, k=k, dim=dim)
    assert np.isclose(res, 1.0)


@pytest.mark.parametrize("n, k, expected_result", [(4, 2, 0.7), (5, 2, 0.63)])
def test_sk_norm_maximally_entangled_state_with_none_dim(n, k, expected_result):
    """The S(k)-norm of the maximally entangled state dim = None."""
    v_vec = max_entangled(n)
    res = sk_vector_norm(v_vec, k=k, dim=None)
    assert np.isclose(res, expected_result, atol=0.01)


@pytest.mark.parametrize("k", [1, 2])
def test_sk_norm_vector_shapes(k):
    """1-D, row and column vectors have the same S(k)-norm."""
    vec = np.array([3, 1j, -1, 2, 0, 1, 1, -2j, 1]) / np.sqrt(22)
    singular_vals = np.linalg.svd(vec.reshape(3, 3), compute_uv=False)
    expected = np.sqrt(np.sum(singular_vals[:k] ** 2))

    for shaped in (vec, vec.reshape(-1, 1), vec.reshape(1, -1)):
        np.testing.assert_allclose(sk_vector_norm(shaped, k, 3), expected)
        np.testing.assert_allclose(sk_vector_norm(shaped, k), expected)


def test_sk_vec_norm_numpy_integer_dim():
    """A NumPy integer `dim` gives the same result as a Python integer."""
    vec = bell(0).ravel()
    np.testing.assert_allclose(sk_vector_norm(vec, 1, np.int64(2)), sk_vector_norm(vec, 1, 2))


@pytest.mark.parametrize("dim", [3, -2, 0, [-2, -2], [2, 3], [3]])
def test_sk_vector_norm_invalid_dim(dim):
    """A dim that does not split the vector raises instead of silently returning 1.0."""
    with pytest.raises(ValueError, match="dim"):
        sk_vector_norm(bell(0), 1, dim)


@pytest.mark.parametrize("k", [0, -1])
def test_sk_vector_norm_nonpositive_k(k):
    """A k below 1 raises instead of returning the plain vector norm."""
    with pytest.raises(ValueError, match="positive integer"):
        sk_vector_norm(bell(0), k)
