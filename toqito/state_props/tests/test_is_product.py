"""Test is_product_vector."""

import functools

import numpy as np
import pytest

from toqito.state_props import is_product
from toqito.states import bell, max_entangled

e_0, e_1 = np.array([[1], [0]]), np.array([[0], [1]])


@pytest.mark.parametrize(
    "rho, dim, expected_result",
    [
        # Check that is_product_vector returns False for an entangled state.
        (max_entangled(3), None, False),
        # Check that dimension argument as list is supported.
        (max_entangled(4), [4, 4], False),
        # Check that dimension argument as list is supported.
        (max_entangled(4), [2, 2, 2, 2], False),
        # Check that is_product_vector returns True for a separable state.
        (
            1 / 2 * (np.kron(e_0, e_0) - np.kron(e_0, e_1) - np.kron(e_1, e_0) + np.kron(e_1, e_1)),
            None,
            True,
        ),
        # Check to ensure that pure state living in C^2 x C^2 x C^2 is product.
        (1 / np.sqrt(2) * np.array([1, 0, 0, 0, 1, 0, 0, 0]), [2, 2, 2], True),
        # Check to ensure that a separable density matrix is product.
        (np.identity(4), None, True),
        # Check to ensure that an entangled density matrix is not product.
        (bell(0) @ bell(0).conj().T, None, False),
        # Check to ensure that an entangled density matrix is not product (with dimension).
        (bell(0) @ bell(0).conj().T, [2, 2], False),
    ],
)
def test_is_product(rho, dim, expected_result):
    """Test function works as expected for a valid input."""
    ipv, _ = is_product(rho=rho, dim=dim)
    np.testing.assert_equal(ipv, expected_result)


def test_is_product_multipartite_entangled_subfactor():
    """A tripartite state that is product across (12|3) but entangled in (1|2) is not a product state."""
    bell_12 = np.array([1, 0, 0, 1]) / np.sqrt(2)
    state = np.kron(bell_12, np.array([1, 0]))
    ipv, _ = is_product(state, [2, 2, 2])
    assert not np.all(ipv)


@pytest.mark.parametrize("dim", [2, 2.0, np.int64(2)])
def test_is_product_scalar_dim(dim):
    """A single number for `dim` is the dimension of the first subsystem, for vectors and operators."""
    vec_a = np.array([[1], [1j]]) / np.sqrt(2)
    vec_b = np.array([[1], [2], [-1]]) / np.sqrt(6)
    prod_vec = np.kron(vec_a, vec_b)
    ent_vec = (np.kron(vec_a, vec_b) + np.kron(np.array([[1], [-1j]]) / np.sqrt(2), np.array([[1], [0], [1]]))) / 2

    assert is_product(prod_vec, dim)[0] == is_product(prod_vec, [2, 3])[0]
    assert is_product(prod_vec, dim)[0]
    assert not is_product(ent_vec, dim)[0]

    prod_op = np.kron(np.diag([0.3, 0.7]), np.diag([0.5, 0.25, 0.25]))
    assert is_product(prod_op, dim)[0]
    assert not is_product(max_entangled(2) @ max_entangled(2).conj().T, dim)[0]


def test_is_product_operator_rectangular_subsystems():
    """A tensor product of rectangular operators is product."""
    rng = np.random.default_rng(1)
    rho = np.kron(rng.random((2, 3)), rng.random((3, 2)))
    ipv, _ = is_product(rho, [[2, 3], [3, 2]])
    assert np.all(ipv)


def test_is_product_random_product_states():
    """Rounding error in a tensor product of random vectors does not make it entangled."""
    rng = np.random.default_rng(176)
    for _ in range(1000):
        factors = rng.normal(size=(5, 2)) + 1j * rng.normal(size=(5, 2))
        state = functools.reduce(np.kron, [vec / np.linalg.norm(vec) for vec in factors])
        assert is_product(state, [2] * 5)[0]


@pytest.mark.parametrize(
    "rho, dim",
    [
        # A row vector.
        (np.kron([[1.0, 0.0]], [[0.6, 0.8]]), 2),
        (np.kron([[1.0, 0.0]], [[0.6, 0.8]]), None),
        # An operator on three subsystems, with row and column dimensions.
        (np.kron(np.kron(np.diag([0.3, 0.7]), np.eye(3) / 3), np.eye(2) / 2), [[2, 3, 2], [2, 3, 2]]),
        # A subsystem of dimension one.
        (np.kron([1.0, 0.0], [0.6, 0.8]), [2, 1, 2]),
    ],
)
def test_is_product_input_forms(rho, dim):
    """Product states are recognized for every documented form of `rho` and `dim`."""
    assert is_product(rho, dim)[0]


def test_is_product_three_subsystems_entangled_operator():
    """An entangled pair next to a third subsystem is not product when row and column dimensions are given."""
    rho = np.kron(bell(0) @ bell(0).conj().T, np.eye(3) / 3)
    assert not is_product(rho, [[2, 2, 3], [2, 2, 3]])[0]


@pytest.mark.parametrize(
    "rho, dim",
    [
        (np.kron([1, 0], [0, 1]).reshape(-1, 1), None),
        (bell(0), None),
        (bell(0) @ bell(0).conj().T, None),
        (np.kron(np.kron([1, 0], [0, 1]), [1, 0]).reshape(-1, 1), [2, 2, 2]),
    ],
)
def test_is_product_returns_bool(rho, dim):
    """The first entry is a plain bool, as documented."""
    assert type(is_product(rho, dim)[0]) is bool


@pytest.mark.parametrize("as_operator", [False, True])
@pytest.mark.parametrize(
    ("dim", "match"),
    [
        (0, "must be positive"),
        (-2, "must be positive"),
        ([-2, -2], "must be positive"),
        (3, "must divide"),
        ([2, 3], "product"),
    ],
)
def test_is_product_invalid_dim(dim, match, as_operator):
    """Bad dimensions raise a clear error instead of a ZeroDivisionError or a reshape error."""
    rho = bell(0) @ bell(0).conj().T if as_operator else bell(0)
    with pytest.raises(ValueError, match=match):
        is_product(rho, dim)
