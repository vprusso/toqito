"""Test schmidt_rank."""

import numpy as np
import pytest

from toqito.state_props import schmidt_rank
from toqito.states import bell

e_0, e_1 = np.array([[1], [0]]), np.array([[0], [1]])


@pytest.mark.parametrize(
    "rho, dim, expected_result",
    [
        # Computing the Schmidt rank of the entangled Bell state should yield a value greater than 1.
        (bell(0), None, 2),
        # Computing the Schmidt rank of Bell state with dim 1.
        (bell(0), 1, 1),
        # Computing the Schmidt rank of Bell state with list as argument for dims.
        (bell(0), [2, 2], 2),
        # Computing the Schmidt rank of a separable state should yield a value equal to 1.
        (
            1 / 2 * (np.kron(e_0, e_0) - np.kron(e_0, e_1) - np.kron(e_1, e_0) + np.kron(e_1, e_1)),
            None,
            1,
        ),
        # Computing Schmidt rank of separable density matrix should be 1.
        (np.identity(4), None, 1),
        # Computing Schmidt rank of separable density matrix should be 1.
        (np.identity(16), None, 1),
        # Computing Schmidt rank of first Bell density matrices should be 4.
        (bell(0) @ bell(0).conj().T, None, 4),
        # Computing Schmidt rank of second Bell density matrices should be 4.
        (bell(1) @ bell(1).conj().T, None, 4),
        # Computing Schmidt rank of third Bell density matrices should be 4.
        (bell(2) @ bell(2).conj().T, None, 4),
        # Computing Schmidt rank of fourth Bell density matrices should be 4.
        (bell(3) @ bell(3).conj().T, None, 4),
        # Computing Schmidt rank of first Bell density matrices should be 4 (dimension as integer).
        (bell(0) @ bell(0).conj().T, 2, 4),
        # Computing Schmidt rank of first Bell density matrices should be 4 (dimension as list).
        (bell(0) @ bell(0).conj().T, [2, 2], 4),
    ],
)
def test_schmidt_rank_bell_state(rho, dim, expected_result):
    """Test function works as expected for a valid input."""
    np.testing.assert_allclose(schmidt_rank(rho, dim), expected_result)


def test_schmidt_rank_entangled_state():
    """Computing Schmidt rank of entangled state should be > 1."""
    phi = (
        (1 + np.sqrt(6)) / (2 * np.sqrt(6)) * np.kron(e_0, e_0)
        + (1 - np.sqrt(6)) / (2 * np.sqrt(6)) * np.kron(e_0, e_1)
        + (np.sqrt(2) - np.sqrt(3)) / (2 * np.sqrt(6)) * np.kron(e_1, e_0)
        + (np.sqrt(2) + np.sqrt(3)) / (2 * np.sqrt(6)) * np.kron(e_1, e_1)
    )
    np.testing.assert_equal(schmidt_rank(phi) == 2, True)


def test_schmidt_rank_singlet_state():
    """Computing the Schmidt rank of the entangled singlet state should yield a value greater than 1."""
    rho = 1 / np.sqrt(2) * (np.kron(e_0, e_1) - np.kron(e_1, e_0))
    np.testing.assert_equal(schmidt_rank(rho) > 1, True)


def test_schmidt_rank_one_dimensional_vector():
    """A 1D (non-column) vector input is handled (covers the vector branch)."""
    bell_1d = np.array([1, 0, 0, 1]) / np.sqrt(2)
    assert schmidt_rank(bell_1d) == 2


@pytest.mark.parametrize(
    "vec, dim, expected_result",
    [
        # Product states with unequal subsystem dimensions have Schmidt rank 1.
        (np.kron(np.array([[1], [2]]) / np.sqrt(5), np.array([[1], [0], [0]])), [2, 3], 1),
        (np.kron(np.array([[1], [0]]), np.array([[1], [2], [3]]) / np.sqrt(14)), [2, 3], 1),
        (np.kron(np.array([[1], [2], [3]]) / np.sqrt(14), np.array([[1], [1j]]) / np.sqrt(2)), [3, 2], 1),
        # (|00> + |11>) / sqrt(2) embedded in 2x3 and 3x2 has Schmidt rank 2.
        ((np.kron([[1], [0]], [[1], [0], [0]]) + np.kron([[0], [1]], [[0], [1], [0]])) / np.sqrt(2), [2, 3], 2),
        ((np.kron([[1], [0], [0]], [[1], [0]]) + np.kron([[0], [1], [0]], [[0], [1]])) / np.sqrt(2), [3, 2], 2),
        # Integer `dim` gives the dimension of the first subsystem.
        ((np.kron([[1], [0]], [[1], [0], [0]]) + np.kron([[0], [1]], [[0], [1], [0]])) / np.sqrt(2), 2, 2),
    ],
)
def test_schmidt_rank_unequal_dimensions(vec, dim, expected_result):
    """Schmidt rank is correct when the two subsystems have different dimensions."""
    assert schmidt_rank(vec, dim) == expected_result


@pytest.mark.parametrize(
    "vec, dims, expected_result",
    [
        # Product state on 2x3: operator Schmidt rank 1.
        (np.kron(np.array([[1], [2]]) / np.sqrt(5), np.array([[1], [2], [3]]) / np.sqrt(14)), [2, 3], 1),
        # Pure state with Schmidt rank 2 on 2x3: operator Schmidt rank 2**2 = 4.
        ((np.kron([[1], [0]], [[1], [0], [0]]) + np.kron([[0], [1]], [[0], [1], [0]])) / np.sqrt(2), [2, 3], 4),
    ],
)
def test_operator_schmidt_rank_unequal_dimensions(vec, dims, expected_result):
    """Operator Schmidt rank is correct when the two subsystems have different dimensions."""
    rho = vec @ vec.conj().T
    assert schmidt_rank(rho, dims) == expected_result


@pytest.mark.parametrize("dim", [None, 2, [2, 2]])
def test_schmidt_rank_row_vector(dim):
    """The shape of a state vector does not change its Schmidt rank."""
    vec = np.array([[1, 0, 0, 1j]]) / np.sqrt(2)
    assert schmidt_rank(vec, dim) == 2


def test_schmidt_rank_operator_rectangular_subsystems():
    """Operator Schmidt rank when the row and column dimensions of a subsystem differ."""
    rng = np.random.default_rng(1)
    dim = [[2, 3], [3, 2]]
    a_1, a_2 = rng.random((2, 3)), rng.random((2, 3))
    b_1, b_2 = rng.random((3, 2)), rng.random((3, 2))
    np.testing.assert_equal(schmidt_rank(np.kron(a_1, b_1), dim), 1)
    np.testing.assert_equal(schmidt_rank(np.kron(a_1, b_1) + np.kron(a_2, b_2), dim), 2)


def test_schmidt_rank_numpy_integer_dim():
    """A NumPy integer `dim` gives the same result as a Python integer."""
    vec = bell(0).ravel()
    np.testing.assert_allclose(schmidt_rank(vec, np.int64(2)), schmidt_rank(vec, 2))


@pytest.mark.parametrize("dim", [[2, 2, 2], np.array([2, 2, 2])])
def test_schmidt_rank_rejects_multipartite_dimensions(dim):
    """The Schmidt rank of a vector needs a bipartition."""
    ghz = np.array([1, 0, 0, 0, 0, 0, 0, 1]) / np.sqrt(2)
    with pytest.raises(ValueError, match="two subsystem dimensions"):
        schmidt_rank(ghz, dim)


@pytest.mark.parametrize("dim", [4, [2, 2], [3, 3]])
def test_schmidt_rank_vector_dim_mismatch(dim):
    """Dimensions whose product is not the vector length raise a clear error instead of a failed reshape."""
    with pytest.raises(ValueError, match="product of `dim`"):
        schmidt_rank(np.ones(6) / np.sqrt(6), dim)


@pytest.mark.parametrize("dim", [3, [2, 3], [3, 3]])
def test_schmidt_rank_operator_dim_mismatch(dim):
    """Dimensions whose product is not the operator size raise a clear error instead of a failed reshape."""
    with pytest.raises(ValueError, match="product of `dim`"):
        schmidt_rank(np.identity(4), dim)


@pytest.mark.parametrize("dim", [0, -2, [-2, -2], [-1, -4]])
@pytest.mark.parametrize("as_operator", [False, True])
def test_schmidt_rank_nonpositive_dim(dim, as_operator):
    """Dimensions below 1 raise a clear error for vectors and operators."""
    rho = bell(0) @ bell(0).conj().T if as_operator else bell(0)
    with pytest.raises(ValueError, match="must be positive"):
        schmidt_rank(rho, dim)
