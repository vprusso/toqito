"""Tests for fidelity."""

import cvxpy
import numpy as np
import pytest

from toqito.rand import random_unitary
from toqito.state_metrics import fidelity
from toqito.states import basis


def test_fidelity_default():
    """Test fidelity default arguments."""
    rho = np.array([[1 / 2, 0, 0, 1 / 2], [0, 0, 0, 0], [0, 0, 0, 0], [1 / 2, 0, 0, 1 / 2]])
    sigma = rho

    res = fidelity(rho, sigma)
    np.testing.assert_equal(np.isclose(res, 1), True)


def test_fidelity_cvx():
    """Test fidelity for cvx objects."""
    rho = cvxpy.bmat([[1 / 2, 0, 0, 1 / 2], [0, 0, 0, 0], [0, 0, 0, 0], [1 / 2, 0, 0, 1 / 2]])
    sigma = rho

    res = fidelity(rho, sigma)
    np.testing.assert_equal(np.isclose(res, 1), True)


def test_fidelity_non_identical_states_1():
    """Test the fidelity between two non-identical states."""
    e_0, e_1 = basis(2, 0), basis(2, 1)
    rho = 3 / 4 * e_0 @ e_0.conj().T + 1 / 4 * e_1 @ e_1.conj().T
    sigma = 2 / 3 * e_0 @ e_0.conj().T + 1 / 3 * e_1 @ e_1.conj().T
    np.testing.assert_equal(np.isclose(fidelity(rho, sigma), 0.996, rtol=1e-03), True)


def test_fidelity_non_identical_states_2():
    """Test the fidelity between two non-identical states."""
    e_0, e_1 = basis(2, 0), basis(2, 1)
    rho = 3 / 4 * e_0 @ e_0.conj().T + 1 / 4 * e_1 @ e_1.conj().T
    sigma = 1 / 8 * e_0 @ e_0.conj().T + 7 / 8 * e_1 @ e_1.conj().T
    np.testing.assert_equal(np.isclose(fidelity(rho, sigma), 0.774, rtol=1e-03), True)


def test_fidelity_non_square():
    """Tests for invalid dim."""
    rho = np.array([[1 / 2, 0, 0, 1 / 2], [0, 0, 0, 0], [1 / 2, 0, 0, 1 / 2]])
    sigma = np.array([[1 / 2, 0, 0, 1 / 2], [0, 0, 0, 0], [1 / 2, 0, 0, 1 / 2]])
    with np.testing.assert_raises(ValueError):
        fidelity(rho, sigma)


def test_fidelity_invalid_dim():
    """Tests for invalid dim."""
    rho = np.array([[1 / 2, 0, 0, 1 / 2], [0, 0, 0, 0], [0, 0, 0, 0], [1 / 2, 0, 0, 1 / 2]])
    sigma = np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1]])
    with np.testing.assert_raises(ValueError):
        fidelity(rho, sigma)


def test_fidelity_pure_state_with_itself():
    """The fidelity of a pure state with itself is 1 to far better than the 1e-8 it used to be off by."""
    u_mat = random_unitary(8, seed=1)
    rho = u_mat[:, [0]] @ u_mat[:, [0]].conj().T
    np.testing.assert_allclose(fidelity(rho, rho), 1, rtol=0, atol=1e-12)


def test_fidelity_orthogonal_pure_states():
    """The fidelity of two orthogonal pure states is 0 to far better than the 1e-8 it used to be off by."""
    u_mat = random_unitary(8, seed=1)
    rho = u_mat[:, [0]] @ u_mat[:, [0]].conj().T
    sigma = u_mat[:, [1]] @ u_mat[:, [1]].conj().T
    np.testing.assert_allclose(fidelity(rho, sigma), 0, rtol=0, atol=1e-12)


@pytest.mark.parametrize("angle", [1e-4, 3e-4, 1e-3, 0.3, 1.2])
def test_fidelity_pure_states_at_angle(angle):
    """Pure states at angle t have fidelity cos(t), also when t is small."""
    u_mat = random_unitary(8, seed=1)
    e_0, e_1 = u_mat[:, [0]], u_mat[:, [1]]
    phi = np.cos(angle) * e_0 + np.sin(angle) * e_1
    res = fidelity(e_0 @ e_0.conj().T, phi @ phi.conj().T)
    np.testing.assert_allclose(res, np.cos(angle), rtol=0, atol=1e-12)


@pytest.mark.parametrize(
    "probs_rho, probs_sigma",
    [
        # Rank-deficient states whose supports overlap in one dimension.
        ([1 / 2, 1 / 2, 0, 0], [0, 1 / 3, 2 / 3, 0]),
        # A pure state against a rank-deficient mixed state.
        ([0, 1, 0, 0], [1 / 4, 1 / 4, 1 / 2, 0]),
        # A rank-deficient state against a full-rank state.
        ([1 / 2, 0, 1 / 2, 0], [0.1, 0.2, 0.3, 0.4]),
        # Two full-rank states.
        ([0.4, 0.3, 0.2, 0.1], [0.1, 0.2, 0.3, 0.4]),
    ],
)
def test_fidelity_commuting_states(probs_rho, probs_sigma):
    """States that are diagonal in the same basis have fidelity sum_i sqrt(p_i * q_i)."""
    u_mat = random_unitary(4, seed=3)
    rho = (u_mat * np.array(probs_rho)) @ u_mat.conj().T
    sigma = (u_mat * np.array(probs_sigma)) @ u_mat.conj().T
    expected = np.sum(np.sqrt(np.array(probs_rho) * np.array(probs_sigma)))
    np.testing.assert_allclose(fidelity(rho, sigma), expected, rtol=0, atol=1e-12)
    np.testing.assert_allclose(fidelity(sigma, rho), expected, rtol=0, atol=1e-12)
