"""Tests for measured relative entropy."""

import cvxpy as cvx
import numpy as np
import pytest
from scipy.special import rel_entr

from toqito.matrices import pauli
from toqito.state_metrics import measured_relative_entropy


def bernoulli_relative_entropy(r: np.ndarray, s: np.ndarray, alpha: float | np.ndarray) -> float | np.ndarray:
    """Bernoulli relative entropy."""
    rnorm = np.linalg.norm(r)
    snorm = np.linalg.norm(s)
    p = (1 + rnorm * np.cos(alpha)) / 2
    phi = np.arccos(np.dot(r, s) / rnorm / snorm)
    q = (1 + snorm * np.cos(alpha - phi)) / 2
    # rel_entr treats p = 0 as contributing 0, so pure states (|r| = 1) are handled.
    return rel_entr(p, q) + rel_entr(1 - p, 1 - q)


def state(vec: np.ndarray) -> np.ndarray:
    """Vector to matrix representation of state."""
    return 0.5 * (pauli("I") + vec[0] * pauli("X") + vec[1] * pauli("Y") + vec[2] * pauli("Z"))


def qubit_measured_relative_entropy(r: np.ndarray, s: np.ndarray) -> float:
    """Measured relative entropy for qubit states."""
    # sampling 1000 points in the interval [0, 2pi] usually achieves enough precision
    n = 1000
    results = np.zeros(n)
    for i in range(n):
        alpha = 2 * np.pi * i / n
        results[i] = bernoulli_relative_entropy(r, s, alpha)
    return np.max(results)


def refined_qubit_measured_relative_entropy(r: np.ndarray, s: np.ndarray) -> float:
    """Measured relative entropy for qubit states, with a second grid for the narrow peak of a nearly pure sigma."""
    alphas = np.linspace(0, 2 * np.pi, 20_001)
    best = alphas[np.argmax(bernoulli_relative_entropy(r, s, alphas))]
    return np.max(bernoulli_relative_entropy(r, s, np.linspace(best - 1e-3, best + 1e-3, 20_001)))


eps = 1e-5

r1 = np.array([0.9, 0.05, -0.02])
s1 = np.array([-0.8, 0.1, 0.1])

r2 = np.array([0.1, 0.2, 0.3])
s2 = np.array([-0.1, -0.2, -0.3])

r3 = np.array([-0.4, -0.12, 0.35])
s3 = np.array([0.23, -0.15, 0.06])

r4 = np.array([0.1, 0.1, 0.1])
s4 = np.array([0.1, 0.1, 0.1])

# Pure rho (|r| = 1) against full-rank sigma. The previous implementation inverted sqrtm(rho)
# here and read a platform-dependent quadrature size off a singular matrix.
r7 = np.array([0.0, 1.0, 0.0])
s7 = np.array([0.3, 0.2, 0.1])

r8 = np.array([0.6, 0.0, 0.8])
s8 = np.array([-0.1, 0.4, 0.2])


@pytest.mark.parametrize(
    "r, s, eps",
    [
        (r1, s1, eps),
        (r2, s2, eps),
        (r3, s3, eps),
        # test when states are the same
        (r4, s4, eps),
        # pure rho, full-rank sigma
        (r7, s7, eps),
        (r8, s8, eps),
    ],
)
def test_measured_relative_entropy(r: np.ndarray, s: np.ndarray, eps: float):
    """Test function works as expected for valid inputs."""
    rho = state(r)
    sigma = state(s)
    calculated_result = measured_relative_entropy(rho, sigma, eps)
    expected = qubit_measured_relative_entropy(r, s)
    assert abs(calculated_result - expected) <= 1e-04


r5 = np.array([1, 1, 1])
s5 = np.array([0.5, 0.5, 0.5])

r6 = np.array([0.1, 0.1, 0.1])
s6 = np.array([1, 1, 1])


@pytest.mark.parametrize(
    "r, s, eps, expected_msg",
    [
        # rho not density operator
        (r5, s5, eps, "Measured relative entropy is only defined if rho is a density operator."),
        # sigma is not positive semi-definite
        (r6, s6, eps, "Measured relative entropy is only defined if sigma is positive semi-definite."),
    ],
)
def test_meausred_relative_entropy_invalid_input(r: np.ndarray, s: np.ndarray, eps: float, expected_msg: str):
    """Test function raises an epsor for invalid inputs."""
    rho = state(r)
    sigma = state(s)
    with pytest.raises(ValueError, match=expected_msg):
        measured_relative_entropy(rho, sigma, eps)


@pytest.mark.parametrize("t", [0.05, 0.01, 1e-7])
def test_measured_relative_entropy_close_commuting_states(t):
    """Close commuting states agree with classical relative entropy to the requested tolerance."""
    p = np.array([(1 + t) / 2, (1 - t) / 2])
    q = np.full(2, 0.5)
    expected = rel_entr(p, q).sum()
    assert measured_relative_entropy(np.diag(p), np.diag(q), eps) == pytest.approx(expected, abs=eps)


def test_measured_relative_entropy_equivalent_pure_states():
    """Round-off in equivalent rank-one states does not produce an invalid quadrature size."""
    plus = np.array([[1.0], [1.0]]) / np.sqrt(2)
    rho = plus @ plus.T
    sigma = np.full((2, 2), 0.5)
    assert measured_relative_entropy(rho, sigma, eps) == pytest.approx(0.0, abs=eps)


def test_measured_relative_entropy_pure_against_maximally_mixed():
    """|0><0| against I/2 is ln(2): the computational-basis measurement attains the Umegaki value."""
    rho = np.diag([1.0, 0.0])
    sigma = np.identity(2) / 2
    assert abs(measured_relative_entropy(rho, sigma, eps) - np.log(2)) <= 1e-4


def test_measured_relative_entropy_singular_sigma_on_support():
    """A singular sigma whose support contains rho is handled by compressing onto that support."""
    plus = np.array([[1.0], [1.0], [0.0]]) / np.sqrt(2)
    rho = plus @ plus.conj().T
    sigma = np.diag([0.5, 0.5, 0.0])
    assert abs(measured_relative_entropy(rho, sigma, eps) - np.log(2)) <= 1e-4


def test_measured_relative_entropy_commuting_singular_sigma():
    """Commuting rank-deficient inputs reduce to the classical relative entropy of the spectra."""
    rho = np.diag([0.5, 0.5, 0.0])
    sigma = np.diag([0.2, 0.8, 0.0])
    expected = 0.5 * np.log(0.5 / 0.2) + 0.5 * np.log(0.5 / 0.8)
    assert abs(measured_relative_entropy(rho, sigma, eps) - expected) <= 1e-4


def test_measured_relative_entropy_support_not_contained():
    """If rho has weight outside the support of sigma, the value is infinite and an error is raised."""
    rho = np.diag([0.7, 0.3])
    sigma = np.diag([1.0, 0.0])
    with pytest.raises(ValueError, match="support of rho is not contained in the support of sigma"):
        measured_relative_entropy(rho, sigma, eps)


@pytest.mark.parametrize("q", [1e-2, 1e-3, 1e-4, 1e-6, 1e-8])
def test_measured_relative_entropy_small_sigma_eigenvalue(q):
    """Small eigenvalues of sigma still satisfy the requested error bound (#2163)."""
    rho = np.eye(2) / 2
    sigma = np.diag([1 - q, q])
    expected = 0.5 * np.log(0.5 / (1 - q)) + 0.5 * np.log(0.5 / q)
    assert measured_relative_entropy(rho, sigma, eps) == pytest.approx(expected, abs=eps)


@pytest.mark.parametrize("r", [np.array([0.3, 0.0, 0.4]), np.array([0.6, 0.0, 0.8])])
@pytest.mark.parametrize("q", [1e-2, 1e-4])
def test_measured_relative_entropy_small_sigma_eigenvalue_non_commuting(r, q):
    """For mixed and pure rho that do not commute with sigma, the error is far below eps (#2163).

    The optimal value that SCS reports is off by about 1e-7 here.
    """
    s = np.array([0.0, 0.0, 1 - 2 * q])
    expected = refined_qubit_measured_relative_entropy(r, s)
    assert measured_relative_entropy(state(r), state(s), eps) == pytest.approx(expected, abs=1e-8)


@pytest.mark.parametrize(
    "rho, expected",
    [
        (np.ones((3, 3)) / 3, 5.8418311588),
        (np.array([[4, 1, 1j], [1, 3, 1], [-1j, 1, 3]]) / 10, 5.1315549202),
    ],
)
def test_measured_relative_entropy_two_small_sigma_eigenvalues(rho, expected):
    """Two small eigenvalues of different size, for a pure and a mixed rho that do not commute with sigma (#2163).

    The expected values maximize Tr[rho ln(omega)] + 1 - Tr[omega sigma] over omega > 0 with BFGS, without the SDP.
    """
    sigma = np.diag([1 - 1e-3 - 1e-6, 1e-3, 1e-6])
    assert measured_relative_entropy(rho, sigma, eps) == pytest.approx(expected, abs=eps)


def test_measured_relative_entropy_solver_does_not_converge(monkeypatch):
    """If SCS does not converge for a small eps, the result for the default eps is returned with a warning (#2163)."""
    solve = cvx.Problem.solve

    def stop_early(problem, **kwargs):
        # Which inputs make SCS stall can depend on the platform, so give the small eps too few iterations.
        if kwargs["eps_abs"] < 1e-7:
            kwargs["max_iters"] = 50
        return solve(problem, **kwargs)

    monkeypatch.setattr(cvx.Problem, "solve", stop_early)
    r, s = np.array([0.3, 0.0, 0.4]), np.array([0.0, 0.0, 0.8])
    with pytest.warns(UserWarning, match="the result for eps=1e-5 is returned"):
        result = measured_relative_entropy(state(r), state(s), 1e-7)
    assert result == pytest.approx(refined_qubit_measured_relative_entropy(r, s), abs=1e-8)


@pytest.mark.parametrize("scale", [1e-3, 1e-12])
def test_measured_relative_entropy_unnormalized_sigma(scale):
    """Scaling sigma by c shifts the measured relative entropy by -ln(c) (#2163)."""
    rho = np.eye(2) / 2
    sigma = np.diag([0.7, 0.3])
    shift = measured_relative_entropy(rho, scale * sigma, eps) - measured_relative_entropy(rho, sigma, eps)
    assert shift == pytest.approx(-np.log(scale), abs=eps)


def test_measured_relative_entropy_tight_eps():
    """A very small eps gives the exact value here, also where SCS does not converge (#2163)."""
    rho = np.eye(2) / 2
    sigma = np.diag([0.7, 0.3])
    expected = 0.5 * np.log(0.5 / 0.7) + 0.5 * np.log(0.5 / 0.3)
    assert measured_relative_entropy(rho, sigma, 1e-10) == pytest.approx(expected, abs=1e-8)


def test_measured_relative_entropy_zero_sigma_raises():
    """A zero sigma matrix has trivial support and raises ValueError (#2163)."""
    with pytest.raises(ValueError, match="support of rho is not contained in the support of sigma"):
        measured_relative_entropy(np.eye(2) / 2, np.zeros((2, 2)), eps)


@pytest.mark.parametrize("sigma", [np.array([[1.0]]), np.eye(4) / 4])
def test_measured_relative_entropy_shape_mismatch(sigma):
    """Operators of different sizes raise a clear error instead of a matmul error."""
    with pytest.raises(ValueError, match="same shape"):
        measured_relative_entropy(np.eye(2) / 2, sigma)
