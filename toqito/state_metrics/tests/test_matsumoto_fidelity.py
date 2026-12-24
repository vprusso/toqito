"""Tests for matsumoto_fidelity."""

import cvxpy
import numpy as np
import pytest

from toqito.rand import random_state_vector, random_unitary
from toqito.state_metrics import matsumoto_fidelity
from toqito.states import basis

rho = np.array([[1 / 2, 0, 0, 1 / 2], [0, 0, 0, 0], [0, 0, 0, 0], [1 / 2, 0, 0, 1 / 2]])

e_0, e_1 = basis(2, 0), basis(2, 1)
rho1 = 3 / 4 * e_0 @ e_0.conj().T + 1 / 4 * e_1 @ e_1.conj().T
sigma1 = 2 / 3 * e_0 @ e_0.conj().T + 1 / 3 * e_1 @ e_1.conj().T

rho2 = 3 / 4 * e_0 @ e_0.conj().T + 1 / 4 * e_1 @ e_1.conj().T
sigma2 = 1 / 8 * e_0 @ e_0.conj().T + 7 / 8 * e_1 @ e_1.conj().T

rho5 = cvxpy.bmat([[1 / 2, 0, 0, 1 / 2], [0, 0, 0, 0], [0, 0, 0, 0], [1 / 2, 0, 0, 1 / 2]])


@pytest.mark.parametrize(
    "input1, input2, expected",
    [
        # when inputs are the same
        (rho, rho, 1),
        # inputs are non-identical
        (rho1, sigma1, 0.996),
        (rho2, sigma2, 0.774),
        # when inputs are the same for cvxpy variable
        (rho5, rho5, 1),
    ],
)
def test_matsumoto_fidelity(input1, input2, expected):
    """Test function works as expected for valid inputs."""
    calculated_result = matsumoto_fidelity(input1, input2)
    assert abs(calculated_result - expected) <= 1e-03


def test_matsumoto_fidelity_identical_singular_states():
    """Test identical singular pure states have Matsumoto fidelity one."""
    rho = e_0 @ e_0.conj().T

    np.testing.assert_allclose(matsumoto_fidelity(rho, rho), 1)


def test_matsumoto_fidelity_orthogonal_singular_states():
    """Test orthogonal singular pure states have Matsumoto fidelity zero."""
    rho = e_0 @ e_0.conj().T
    sigma = e_1 @ e_1.conj().T

    np.testing.assert_allclose(matsumoto_fidelity(rho, sigma), 0, atol=1e-10)


def test_matsumoto_fidelity_noncommuting_singular_supports():
    """Two singular pure states with distinct, non-orthogonal supports (|0> and |+>).

    Their supports intersect only at the origin, so the matrix geometric mean is zero and the
    Matsumoto fidelity is zero. The closed-form pseudoinverse expression instead returns
    ``1/sqrt(2)`` here, so this exercises the support reduction for both-singular inputs.
    """
    plus = (e_0 + e_1) / np.sqrt(2)
    rho = e_0 @ e_0.conj().T
    sigma = plus @ plus.conj().T

    np.testing.assert_allclose(matsumoto_fidelity(rho, sigma), 0, atol=1e-10)


def test_matsumoto_fidelity_rank_deficient_matches_limit():
    """A rank-two pair in a three-dimensional space matches the eps-regularized limit value 1/2."""
    v = np.array([[0], [1], [1]]) / np.sqrt(2)
    rho = (basis(3, 0) @ basis(3, 0).conj().T + basis(3, 1) @ basis(3, 1).conj().T) / 2
    sigma = (basis(3, 0) @ basis(3, 0).conj().T + v @ v.conj().T) / 2

    np.testing.assert_allclose(matsumoto_fidelity(rho, sigma), 0.5, atol=1e-10)


def test_matsumoto_fidelity_distinct_pure_states_dim_four():
    """Distinct pure states in dimension four have Matsumoto fidelity zero (their supports meet only at 0)."""
    psi = np.array([[1], [1j], [0], [1]]) / np.sqrt(3)
    phi = np.array([[1], [0], [2], [-1j]]) / np.sqrt(6)

    np.testing.assert_allclose(matsumoto_fidelity(psi @ psi.conj().T, phi @ phi.conj().T), 0, atol=1e-12)
    np.testing.assert_allclose(matsumoto_fidelity(psi @ psi.conj().T, psi @ psi.conj().T), 1)


@pytest.mark.parametrize("seed", range(10))
def test_matsumoto_fidelity_rank_deficient_full_precision(seed):
    """Commuting states of different ranks keep full precision."""
    u_mat = random_unitary(3, seed=seed)
    p, q = (np.outer(u_mat[:, i], u_mat[:, i].conj()) for i in range(2))
    expected = 1 / np.sqrt(2)
    np.testing.assert_allclose(matsumoto_fidelity(p, (p + q) / 2), expected, rtol=0, atol=1e-12)
    np.testing.assert_allclose(matsumoto_fidelity((p + q) / 2, p), expected, rtol=0, atol=1e-12)
    np.testing.assert_allclose(matsumoto_fidelity(p, q), 0.0, rtol=0, atol=1e-12)


@pytest.mark.parametrize("seed", range(10))
def test_matsumoto_fidelity_noncommuting_rank_deficient(seed):
    """For linearly independent a, b, and c, the states cc^* + aa^* and cc^* + bb^* have Matsumoto fidelity |c|^2."""
    a, b, c = (random_state_vector(4, seed=10 * seed + i) for i in range(3))
    rho, sigma = (0.3 * c @ c.conj().T + 0.7 * v @ v.conj().T for v in (a, b))
    np.testing.assert_allclose(matsumoto_fidelity(rho, sigma), 0.3, rtol=0, atol=1e-12)
    np.testing.assert_allclose(matsumoto_fidelity(a @ a.conj().T, b @ b.conj().T), 0, atol=1e-12)


def test_matsumoto_fidelity_commuting_rank_deficient_dim_four():
    """For commuting states the geometric mean is the entrywise sqrt(p_i q_i) on the shared support."""
    rho = np.diag([0.6, 0.4, 0, 0])
    sigma = np.diag([0.3, 0, 0.7, 0])

    np.testing.assert_allclose(matsumoto_fidelity(rho, sigma), np.sqrt(0.18))
    np.testing.assert_allclose(matsumoto_fidelity(sigma, rho), np.sqrt(0.18))


rho3 = np.array([[1 / 2, 0, 0, 1 / 2], [0, 0, 0, 0], [1 / 2, 0, 0, 1 / 2]])
sigma3 = np.array([[1 / 2, 0, 0, 1 / 2], [0, 0, 0, 0], [1 / 2, 0, 0, 1 / 2]])

rho4 = np.array([[1 / 2, 0, 0, 1 / 2], [0, 0, 0, 0], [0, 0, 0, 0], [1 / 2, 0, 0, 1 / 2]])
sigma4 = np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1]])


@pytest.mark.parametrize(
    "input1, input2, expected_msg",
    [
        # non square dims
        (rho3, sigma3, "Matsumoto fidelity is only defined for density operators."),
        # invalid dims
        (rho4, sigma4, "InvalidDim: `rho` and `sigma` must be matrices of the same size."),
    ],
)
def test_matsumoto_fidelity_invalid_input(input1, input2, expected_msg):
    """Test function raises an error for invalid inputs."""
    with pytest.raises(ValueError, match=expected_msg):
        matsumoto_fidelity(input1, input2)
