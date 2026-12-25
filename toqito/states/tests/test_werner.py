"""Test werner."""

import itertools

import numpy as np
import pytest

from toqito.matrix_props import is_density
from toqito.perms import permutation_operator
from toqito.states import werner


def test_werner_qutrit():
    """Test for qutrit Werner state."""
    res = werner(3, 1 / 2)
    np.testing.assert_equal(np.isclose(res[0][0], 0.0666666), True)
    np.testing.assert_equal(np.isclose(res[1][3], -0.066666), True)


def test_werner_multipartite():
    """Test for multipartite Werner state."""
    res = werner(2, [0.01, 0.02, 0.03, 0.03, 0.05])
    np.testing.assert_allclose(res[0, 0], 0.86 / 7.56)
    assert is_density(res)


def test_werner_four_parties():
    """A four-party state is a density operator when each permutation and its inverse have equal weights."""
    perms = list(itertools.permutations(range(4)))[1:]
    alpha = [0.001 * (1 + min(i, perms.index(tuple(np.argsort(perm))))) for i, perm in enumerate(perms)]
    assert is_density(werner(2, alpha))


@pytest.mark.parametrize("length", [0, 2, 3, 4, 6, 7, 22, 24, 28, 120])
def test_werner_multipartite_invalid_length(length):
    """Lengths other than p! - 1 for an integer p > 1 are rejected."""
    with pytest.raises(ValueError, match="must contain p!-1 entries"):
        werner(2, [0.001] * length)


@pytest.mark.parametrize(
    "alpha",
    [
        # p = 3: the two 3-cycles are inverses of each other.
        [0.01, 0.02, 0.03, 0.04, 0.05],
        # p = 4: distinct weights for every permutation.
        [0.001 * i for i in range(1, 24)],
    ],
)
def test_werner_multipartite_unequal_inverse_weights(alpha):
    """Different weights for a permutation and its inverse would give a non-Hermitian matrix and are rejected."""
    with pytest.raises(ValueError, match="inverse must have equal weights"):
        werner(2, alpha)


@pytest.mark.parametrize(
    "dim, alpha",
    [
        # p = 2: outside [-1, 1], as for a scalar alpha.
        (2, [1.5]),
        (2, [-1.1]),
        # p = 2: the matrix has trace zero, so it cannot be normalized.
        (2, [2.0]),
        # p = 3: equal weights must lie in [-1, 1/5].
        (2, [0.9] * 5),
        (2, [0.21] * 5),
        (3, [-1.1] * 5),
    ],
)
def test_werner_multipartite_not_positive(dim, alpha):
    """Weights that give a matrix with a negative eigenvalue are rejected."""
    with pytest.raises(ValueError, match="positive semidefinite"):
        werner(dim, alpha)


@pytest.mark.parametrize(
    "dim, alpha",
    [(2, [1.0]), (2, [-1.0]), (2, [0.2] * 5), (3, [0.2] * 5), (3, [-1.0] * 5), (2, [1 / 23] * 23)],
)
def test_werner_multipartite_boundary(dim, alpha):
    """Weights on the boundary give a singular density operator, which is accepted."""
    rho = werner(dim, alpha)
    assert is_density(rho)
    np.testing.assert_allclose(np.linalg.eigvalsh(rho).min(), 0, atol=1e-12)


def test_werner_multipartite_valid():
    """Test multipartite Werner states with valid alpha lengths."""
    # Valid alpha length for p=3 (2!-1 = 1)
    alpha = [0.5]
    dim = 2
    state = werner(dim, alpha)
    np.testing.assert_equal(is_density(state), True)


@pytest.mark.parametrize(
    "dim, alpha",
    [
        # Invalid alpha length (not matching p!-1 for any integer p > 1)
        (2, [0.5, 0.6, 0.7]),
        # Test with an integer (which is not a valid type for alpha)
        (2, 5),
        # Test with a string (which is not a valid type for alpha)
        (2, "invalid"),
        # Test with a dictionary (which is not a valid type for alpha)
        (2, {"key": "value"}),
    ],
)
def test_werner_state_invalid(dim, alpha):
    """Test function works as expected for an invalid input."""
    with pytest.raises(ValueError):
        werner(dim, alpha)


def test_werner_integer_alpha():
    """Integer scalar alpha is accepted; werner(d, 1) is the antisymmetric projector state."""
    state = werner(3, 1)
    np.testing.assert_equal(is_density(state), True)


def test_werner_bipartite_alpha_out_of_range():
    """A bipartite alpha outside [-1, 1] is rejected."""
    with pytest.raises(ValueError, match="must be in the interval"):
        werner(2, 5)


def test_werner_multipartite_permutation_weights():
    """Test that alpha weights are applied to the correct permutations."""
    dim = 2
    alpha = [0.01, 0.02, 0.03, 0.03, 0.05]

    perms = [
        [0, 1, 2],
        [0, 2, 1],
        [1, 0, 2],
        [1, 2, 0],
        [2, 0, 1],
        [2, 1, 0],
    ]

    expected = np.identity(dim**3)

    for weight, perm in zip(alpha, perms[1:]):
        expected -= weight * permutation_operator(dim, perm, False, True)

    expected /= np.trace(expected)

    np.testing.assert_allclose(werner(dim, alpha), expected)


def test_werner_multipartite_two_parties_matches_bipartite():
    """A one-element alpha list gives the bipartite Werner state with that alpha."""
    np.testing.assert_allclose(werner(3, [0.5]), werner(3, 0.5))


@pytest.mark.parametrize("dim", [0, -1])
@pytest.mark.parametrize("alpha", [0.5, [0.1]])
def test_werner_nonpositive_dim(dim, alpha):
    """A dimension below 1 raises instead of returning an empty matrix or failing inside a reshape."""
    with pytest.raises(ValueError, match="positive integer"):
        werner(dim, alpha)


def test_werner_dim_one_alpha_one():
    """werner(1, 1) has no state to normalize, so it raises instead of returning NaN."""
    with pytest.raises(ValueError, match="antisymmetric subspace"):
        werner(1, 1)
