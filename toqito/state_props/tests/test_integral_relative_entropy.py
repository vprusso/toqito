"""Tests for integral_relative_entropy."""

import re

import cvxpy
import numpy as np
import pytest
from scipy.linalg import LinAlgError

from toqito.channels import depolarizing
from toqito.cones._utils import _AFFINE_VARIABLE_USE_CONE
from toqito.state_props.integral_relative_entropy import (
    _generalized_eigenvalues,
    _make_delta,
    _make_gamma,
    _make_grid,
    _sandwich_parameters,
    evaluate_relative_entropy_integral,
)

_NOT_SUPPORTED = re.escape(_AFFINE_VARIABLE_USE_CONE)


def _commuting_relative_entropy(diag_x: list[float], diag_y: list[float]) -> float:
    r"""Return the closed-form (D(X|Y)) in nats for commuting diagonal states."""
    dx = np.array(diag_x, dtype=float)
    dy = np.array(diag_y, dtype=float)
    support = dx > 0
    return float(np.sum(dx[support] * np.log(dx[support] / dy[support])))


def test_generalized_eigenvalues_eig_fallback():
    """``eigh`` may fail when the right factor is singular; ``eig`` is used instead."""
    choi_1 = np.asarray(depolarizing(2, 1))
    choi_2 = np.asarray(depolarizing(2, 0.2))
    w_yx = _generalized_eigenvalues(choi_2, choi_1)
    assert np.any(np.isfinite(w_yx))


def test_sandwich_parameters_no_finite_eigenvalues(monkeypatch):
    """All non-finite pencil eigenvalues should raise ``ValueError``."""

    def all_infinite(*args, **kwargs):
        return np.array([np.inf, np.inf])

    monkeypatch.setattr(
        "toqito.cones._integral_relative_entropy_helpers._generalized_eigenvalues",
        all_infinite,
    )

    with pytest.raises(
        ValueError,
        match=re.escape("Failed to compute sandwich parameters from generalized eigenvalues."),
    ):
        _sandwich_parameters(np.eye(2), np.eye(2) / 2)


def test_make_grid_endpoints():
    """Grid should start at ``mu`` and end at ``lam``."""
    mu, lam, epsilon = 0.5, 2.0, 0.01
    grid = _make_grid(mu, lam, epsilon)
    assert grid[0] == pytest.approx(mu)
    assert grid[-1] == pytest.approx(lam)
    assert len(grid) >= 2


def test_make_gamma_and_delta_match_grid_length():
    """Coefficient vectors should match the grid length."""
    grid = _make_grid(0.25, 1.5, 1e-2)
    gamma = _make_gamma(grid)
    delta = _make_delta(grid)
    assert len(gamma) == len(grid)
    assert len(delta) == len(grid)


def test_evaluate_relative_entropy_integral_shape_mismatch():
    """Mismatched shapes should raise ``ValueError``."""
    with pytest.raises(ValueError, match="must have the same shape"):
        evaluate_relative_entropy_integral(np.eye(2), np.eye(3))


def test_evaluate_relative_entropy_integral_mat_x_not_psd():
    """Non-PSD ``mat_x`` should raise ``ValueError``."""
    mat_x = np.array([[1.0, 2.0], [2.0, 1.0]])
    with pytest.raises(ValueError, match="mat_x must be a positive semidefinite matrix"):
        evaluate_relative_entropy_integral(mat_x, np.eye(2))


def test_evaluate_relative_entropy_integral_mat_y_not_psd():
    """Non-PSD ``mat_y`` should raise ``ValueError``."""
    mat_y = np.array([[1.0, 2.0], [2.0, 1.0]])
    with pytest.raises(ValueError, match="mat_y must be a positive semidefinite matrix"):
        evaluate_relative_entropy_integral(np.eye(2), mat_y)


def test_evaluate_relative_entropy_integral_identical_inputs():
    """Identical inputs should return zero without solving SDPs."""
    mat = np.eye(2) / 2
    assert evaluate_relative_entropy_integral(mat, mat) == 0.0
    assert evaluate_relative_entropy_integral(mat, mat, mean=False) == (0.0, 0.0)


@pytest.mark.parametrize("epsilon", [0.0, -0.01, np.inf, np.nan])
@pytest.mark.parametrize(
    ("mat_x", "mat_y"),
    [
        (np.eye(2) / 2, np.eye(2) / 2),
        (np.eye(2) / 2, np.eye(2) / 4),
    ],
)
def test_evaluate_relative_entropy_integral_invalid_epsilon_early_return(mat_x, mat_y, epsilon):
    """Invalid ``epsilon_dec`` must raise even on identical or proportional early-return paths."""
    with pytest.raises(ValueError, match="epsilon_dec"):
        evaluate_relative_entropy_integral(mat_x, mat_y, epsilon_dec=epsilon)


@pytest.mark.parametrize(
    ("mat_x", "mat_y"),
    [
        (np.array([[0.3]]), np.array([[0.8]])),
        (np.diag([0.5, 0.0]), np.diag([1.0, 0.0])),
        (2 * np.array([[0.7, 0.2], [0.2, 0.3]]), np.array([[0.7, 0.2], [0.2, 0.3]])),
    ],
)
def test_evaluate_relative_entropy_integral_proportional_inputs(mat_x, mat_y):
    """For X = cY the integration range is one point and the value is c log(c) tr(Y)."""
    ratio = np.trace(mat_x) / np.trace(mat_y)
    expected = ratio * np.log(ratio) * np.trace(mat_y)
    assert evaluate_relative_entropy_integral(mat_x, mat_y) == pytest.approx(expected)
    lower, upper = evaluate_relative_entropy_integral(mat_x, mat_y, mean=False)
    assert lower == pytest.approx(expected)
    assert upper == pytest.approx(expected)


def test_evaluate_relative_entropy_integral_degenerate_sandwich(monkeypatch):
    """Degenerate ``mu``/``lambda`` should raise ``ValueError``."""
    monkeypatch.setattr(
        "toqito.state_props.integral_relative_entropy._sandwich_parameters",
        lambda mat_x, mat_y, epsilon_dec=1e-2: (1.0, 1.0),
    )
    with pytest.raises(ValueError, match="0 < mu < lambda"):
        evaluate_relative_entropy_integral(np.eye(2) / 2, np.eye(2) / 4)


def test_evaluate_relative_entropy_integral_mean_false():
    """``mean=False`` should return separate lower and upper bounds."""
    mat_x = np.diag([0.7, 0.3])
    mat_y = np.diag([0.4, 0.6])
    lower, upper = evaluate_relative_entropy_integral(mat_x, mat_y, mean=False)
    assert np.isfinite(lower)
    assert np.isfinite(upper)
    assert upper >= lower - 1e-8


def test_evaluate_relative_entropy_integral_complex_hermitian():
    """Complex Hermitian inputs should use Hermitian CVXPY variables."""
    mat_x = np.diag([0.6, 0.4]).astype(complex)
    mat_y = np.diag([0.5, 0.5]).astype(complex)
    result = evaluate_relative_entropy_integral(mat_x, mat_y)
    assert np.isfinite(result)
    assert result >= 0.0


@pytest.mark.parametrize(
    ("diag_x", "diag_y"),
    [
        ([0.75, 0.25], [0.5, 0.5]),
        ([0.7, 0.3], [0.4, 0.6]),
        ([0.9, 0.1], [0.5, 0.5]),
        # Positive semidefinite matrices whose traces are not one.
        ([1.5, 0.5], [0.5, 0.5]),
        ([0.7, 0.3], [1.0, 1.0]),
        ([1.4, 0.6], [1.5, 0.5]),
    ],
)
def test_evaluate_relative_entropy_integral_matches_closed_form(diag_x, diag_y):
    """For a qubit pair both sandwich endpoints are grid points, so the bounds are exact.

    This pins the endpoints themselves: an inexact ``mu`` shrinks the integration
    range and silently biases the estimate downwards.
    """
    expected = _commuting_relative_entropy(diag_x, diag_y)
    result = evaluate_relative_entropy_integral(np.diag(diag_x), np.diag(diag_y))
    assert result == pytest.approx(expected, abs=1e-6)


@pytest.mark.parametrize("epsilon_dec", [1e-1, 1e-2, 1e-3])
def test_evaluate_relative_entropy_integral_obeys_discretization_bound(epsilon_dec):
    """Corollary 1 of [@kossmann2024optimisingrelativeentropy] caps the error at ``epsilon_dec``.

    The third eigenvalue puts a kink strictly inside the grid, so unlike the qubit
    case the estimate is not exact and has to converge as the grid is refined.
    """
    diag_x, diag_y = [0.5, 0.3, 0.2], [1 / 3, 1 / 3, 1 / 3]
    expected = _commuting_relative_entropy(diag_x, diag_y)
    result = evaluate_relative_entropy_integral(
        np.diag(diag_x),
        np.diag(diag_y),
        epsilon_dec=epsilon_dec,
    )
    assert abs(result - expected) <= epsilon_dec


def test_evaluate_relative_entropy_integral_singular_mat_x_converges():
    """A singular ``mat_x`` truncates the integral at ``epsilon_dec``, costing at most that much."""
    diag_x, diag_y = [0.6, 0.4, 0.0], [1 / 3, 1 / 3, 1 / 3]
    expected = _commuting_relative_entropy(diag_x, diag_y)

    errors = []
    for epsilon_dec in (1e-1, 1e-2, 1e-3):
        result = evaluate_relative_entropy_integral(
            np.diag(diag_x),
            np.diag(diag_y),
            epsilon_dec=epsilon_dec,
        )
        errors.append(abs(result - expected))
        assert errors[-1] <= epsilon_dec

    assert errors[0] > errors[1] > errors[2]


@pytest.mark.parametrize("epsilon_dec", [1e-1, 1e-2])
def test_evaluate_relative_entropy_integral_singular_mat_x_encloses_exact_value(epsilon_dec):
    """The bounds hold for a singular ``mat_x``, where the grid starts above the smallest eigenvalue."""
    diag_x, diag_y = [0.5, 0.0], [0.1, 0.9]
    expected = _commuting_relative_entropy(diag_x, diag_y)
    lower, upper = evaluate_relative_entropy_integral(
        np.diag(diag_x), np.diag(diag_y), epsilon_dec=epsilon_dec, mean=False
    )
    assert lower - 1e-6 <= expected <= upper + 1e-6
    assert upper - lower <= 2 * epsilon_dec


def test_evaluate_relative_entropy_integral_lower_sdp_failure(monkeypatch):
    """A failed lower-bound solve should raise ``RuntimeError``."""

    class FakeProblem:
        created = 0

        def __init__(self, objective, constraints):
            self.value = 1.0
            FakeProblem.created += 1
            self.status = cvxpy.INFEASIBLE if FakeProblem.created == 1 else cvxpy.OPTIMAL

        def solve(self, **kwargs):
            pass

    FakeProblem.created = 0
    monkeypatch.setattr(cvxpy, "Problem", FakeProblem)

    with pytest.raises(RuntimeError, match="Lower-bound SDP failed"):
        evaluate_relative_entropy_integral(np.diag([0.7, 0.3]), np.diag([0.4, 0.6]))


def test_evaluate_relative_entropy_integral_upper_sdp_failure(monkeypatch):
    """A failed upper-bound solve should raise ``RuntimeError``."""

    class FakeProblem:
        created = 0

        def __init__(self, objective, constraints):
            self.value = 1.0
            FakeProblem.created += 1
            if FakeProblem.created == 1:
                self.status = cvxpy.OPTIMAL
            else:
                self.status = cvxpy.INFEASIBLE

        def solve(self, **kwargs):
            pass

    FakeProblem.created = 0
    monkeypatch.setattr(cvxpy, "Problem", FakeProblem)

    with pytest.raises(RuntimeError, match="Upper-bound SDP failed"):
        evaluate_relative_entropy_integral(np.diag([0.7, 0.3]), np.diag([0.4, 0.6]))


def test_evaluate_relative_entropy_integral_warns_on_inaccurate_lower(monkeypatch):
    """``OPTIMAL_INACCURATE`` on the lower SDP should warn."""

    class FakeProblem:
        created = 0

        def __init__(self, objective, constraints):
            self.value = 0.1
            FakeProblem.created += 1
            self.status = cvxpy.OPTIMAL_INACCURATE if FakeProblem.created == 1 else cvxpy.OPTIMAL

        def solve(self, **kwargs):
            pass

    FakeProblem.created = 0
    monkeypatch.setattr(cvxpy, "Problem", FakeProblem)

    with pytest.warns(UserWarning, match="Lower-bound SDP returned OPTIMAL_INACCURATE"):
        evaluate_relative_entropy_integral(np.diag([0.7, 0.3]), np.diag([0.4, 0.6]))


def test_evaluate_relative_entropy_integral_warns_on_inaccurate_upper(monkeypatch):
    """``OPTIMAL_INACCURATE`` on the upper SDP should warn."""

    class FakeProblem:
        created = 0

        def __init__(self, objective, constraints):
            self.value = 0.1
            FakeProblem.created += 1
            self.status = cvxpy.OPTIMAL if FakeProblem.created == 1 else cvxpy.OPTIMAL_INACCURATE

        def solve(self, **kwargs):
            pass

    FakeProblem.created = 0
    monkeypatch.setattr(cvxpy, "Problem", FakeProblem)

    with pytest.warns(UserWarning, match="Upper-bound SDP returned OPTIMAL_INACCURATE"):
        evaluate_relative_entropy_integral(np.diag([0.7, 0.3]), np.diag([0.4, 0.6]))


def test_sandwich_parameters_raises_on_lin_alg_error(monkeypatch):
    """``LinAlgError`` from the pencil solver should be wrapped in ``ValueError``."""

    def failing(*args, **kwargs):
        raise LinAlgError("singular pencil")

    monkeypatch.setattr(
        "toqito.cones._integral_relative_entropy_helpers._generalized_eigenvalues",
        failing,
    )

    with pytest.raises(
        ValueError,
        match=re.escape("Failed to compute sandwich parameters from generalized eigenvalues."),
    ):
        _sandwich_parameters(np.eye(2), np.eye(2) / 2)


def test_evaluate_relative_entropy_integral_numpy_still_works():
    """Numeric numpy path is unaffected by the guard."""
    mat_x = np.diag([0.7, 0.3])
    mat_y = np.diag([0.6, 0.4])
    result = evaluate_relative_entropy_integral(mat_x, mat_y)
    assert np.isfinite(result)


def test_evaluate_relative_entropy_integral_free_variable_mat_x_raises():
    """A free CVXPY Variable in mat_x must raise (use integral cones instead)."""
    x_var = cvxpy.Variable((2, 2), symmetric=True)
    x_var.value = np.diag([0.7, 0.3])
    mat_y = np.diag([0.6, 0.4])
    with pytest.raises(
        ValueError,
        match=_NOT_SUPPORTED,
    ):
        evaluate_relative_entropy_integral(x_var, mat_y)


def test_evaluate_relative_entropy_integral_free_variable_mat_y_raises():
    """A free CVXPY Variable in mat_y must raise the shared nonconstant guard message."""
    mat_x = np.diag([0.7, 0.3])
    y_var = cvxpy.Variable((2, 2), symmetric=True)
    y_var.value = np.diag([0.6, 0.4])
    with pytest.raises(
        ValueError,
        match=_NOT_SUPPORTED,
    ):
        evaluate_relative_entropy_integral(mat_x, y_var)
