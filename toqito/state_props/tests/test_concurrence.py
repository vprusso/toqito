"""Test concurrence."""

import numpy as np
import pytest

from toqito.state_props import concurrence
from toqito.states import bell

e_0, e_1 = np.array([[1], [0]]), np.array([[0], [1]])


@pytest.mark.parametrize(
    "rho, expected_result",
    [
        # Concurrence of maximally entangled Bell state.
        (bell(0) @ bell(0).conj().T, 1),
        # Concurrence of a product state is zero.
        (np.kron(e_0, e_1) @ np.kron(e_0, e_1).conj().T, 0),
        # Non-maximally entangled pure state cos(t)|00> + sin(t)|11> has concurrence |sin(2t)|.
        # For t = pi/6 this is sin(pi/3) = sqrt(3)/2.
        (
            (
                (np.cos(np.pi / 6) * np.kron(e_0, e_0) + np.sin(np.pi / 6) * np.kron(e_1, e_1))
                @ (np.cos(np.pi / 6) * np.kron(e_0, e_0) + np.sin(np.pi / 6) * np.kron(e_1, e_1)).conj().T
            ),
            np.sqrt(3) / 2,
        ),
        # The maximally mixed two-qubit state is separable, so its concurrence is zero.
        (np.identity(4) / 4, 0),
    ],
)
def test_concurrence(rho, expected_result):
    """Test function works as expected for a valid input."""
    res = concurrence(rho)
    np.testing.assert_allclose(res, expected_result, atol=1e-8)


@pytest.mark.parametrize("seed", range(5))
def test_concurrence_random_pure_state(seed):
    """A pure state with amplitudes (a, b, c, d) has concurrence 2 * |a * d - b * c|."""
    rng = np.random.default_rng(seed)
    vec = rng.normal(size=4) + 1j * rng.normal(size=4)
    vec /= np.linalg.norm(vec)
    expected = 2 * abs(vec[0] * vec[3] - vec[1] * vec[2])
    np.testing.assert_allclose(concurrence(np.outer(vec, vec.conj())), expected, rtol=0, atol=1e-12)


@pytest.mark.parametrize("seed", range(5))
def test_concurrence_random_product_state(seed):
    """A pure product state has concurrence 0, to far better than the 1e-8 it used to be off by."""
    rng = np.random.default_rng(seed)
    vec_a = rng.normal(size=2) + 1j * rng.normal(size=2)
    vec_b = rng.normal(size=2) + 1j * rng.normal(size=2)
    vec = np.kron(vec_a, vec_b) / np.linalg.norm(np.kron(vec_a, vec_b))
    np.testing.assert_allclose(concurrence(np.outer(vec, vec.conj())), 0, rtol=0, atol=1e-12)


@pytest.mark.parametrize(
    "probs",
    [
        # Rank 2, entangled.
        [0.8, 0.2, 0, 0],
        # Rank 2, separable.
        [0.5, 0.5, 0, 0],
        # Rank 3, entangled.
        [0.7, 0.2, 0.1, 0],
        # Full rank, entangled.
        [0.6, 0.2, 0.1, 0.1],
    ],
)
def test_concurrence_bell_diagonal_state(probs):
    """A mixture of the four Bell states with weights p_i has concurrence max(0, 2 * max(p_i) - 1)."""
    rho = sum(prob * bell(idx) @ bell(idx).conj().T for idx, prob in enumerate(probs))
    np.testing.assert_allclose(concurrence(rho), max(0, 2 * max(probs) - 1), rtol=0, atol=1e-12)


def test_concurrence_zero_matrix():
    """The zero matrix has no nonzero eigenvalue and is given concurrence 0."""
    assert concurrence(np.zeros((4, 4))) == 0


@pytest.mark.parametrize(
    "rho",
    [
        # Tests for invalid dimension inputs.
        (np.identity(5)),
    ],
)
def test_concurrence_invalid_input(rho):
    """Test function works as expected for an invalid input."""
    with np.testing.assert_raises(ValueError):
        concurrence(rho)
