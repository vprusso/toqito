"""Test safe cvxopt fallback and numerical recovery in the state optimizers."""

from unittest.mock import Mock, call

import numpy as np
import picos  # type: ignore[import-untyped]  # PICOS has no typing metadata.
import pytest

from toqito.state_opt import state_distinguishability, state_exclusion
from toqito.state_opt.state_distinguishability import _reconstruct_povm_mixed, _solve_problem


def test_successful_solve_preserves_options():
    """Successful calls keep the selected solver and caller options unchanged."""
    problem = Mock(spec=picos.Problem)
    options = {"max_iterations": 5, "primals": None}
    result = _solve_problem(problem, "cvxopt", **options)
    assert result is problem.solve.return_value
    problem.solve.assert_called_once_with(solver="cvxopt", **options)
    assert options == {"max_iterations": 5, "primals": None}


@pytest.mark.parametrize("error", [ArithmeticError("factorization"), ZeroDivisionError()])
def test_default_cvxopt_retries_arithmetic_failure(error):
    """An arithmetic failure retries once without discarding caller options."""
    result = object()
    problem = Mock(spec=picos.Problem)
    problem.solve.side_effect = [error, result]
    assert _solve_problem(problem, "cvxopt", primals=None, max_iterations=5) is result
    assert problem.solve.call_args_list == [
        call(solver="cvxopt", primals=None, max_iterations=5),
        call(solver="cvxopt", cvxopt_kktsolver="ldl", primals=None, max_iterations=5),
    ]


@pytest.mark.parametrize("options", [{"cvxopt_kktsolver": "chol"}, {"cvxopt_kktsolver": "ldl"}])
def test_explicit_kkt_solver_is_not_overridden(options):
    """A caller's explicit factorization choice must remain authoritative."""
    error = ArithmeticError("explicit factorization failed")
    problem = Mock(spec=picos.Problem)
    problem.solve.side_effect = error
    with pytest.raises(ArithmeticError) as caught:
        _solve_problem(problem, "cvxopt", **options)
    assert caught.value is error
    problem.solve.assert_called_once_with(solver="cvxopt", **options)


@pytest.mark.parametrize(
    "solver,error",
    [
        ("scs", ArithmeticError("other solver")),
        ("cvxopt", ValueError("invalid option")),
        ("cvxopt", RuntimeError("failed solve")),
    ],
)
def test_unrelated_failures_propagate(solver, error):
    """Other solvers and non-arithmetic failures are not silently retried."""
    problem = Mock(spec=picos.Problem)
    problem.solve.side_effect = error
    with pytest.raises(type(error)) as caught:
        _solve_problem(problem, solver)
    assert caught.value is error
    problem.solve.assert_called_once_with(solver=solver)


def test_retry_failure_propagates_without_another_attempt():
    """A failing LDL solve remains visible to the caller."""
    error = ArithmeticError("LDL failed")
    problem = Mock(spec=picos.Problem)
    problem.solve.side_effect = [ArithmeticError("Cholesky failed"), error]
    with pytest.raises(ArithmeticError) as caught:
        _solve_problem(problem, "cvxopt")
    assert caught.value is error
    assert problem.solve.call_count == 2


@pytest.mark.parametrize("optimize", [state_exclusion, state_distinguishability])
def test_complex_ensemble_primal_recovers_and_matches_dual(optimize):
    """The default Cholesky failure must not prevent a valid eight-state SDP solve."""
    rng = np.random.default_rng(0)
    states = rng.normal(size=(8, 8)) + 1j * rng.normal(size=(8, 8))
    vectors = [(state / np.linalg.norm(state)).reshape(-1, 1) for state in states]
    primal, measurements = optimize(vectors, primal_dual="primal")
    dual, _ = optimize(vectors, primal_dual="dual")
    assert abs(primal - dual) < 1e-7
    povm = [np.asarray(measurement.value) for measurement in measurements]
    assert np.allclose(sum(povm), np.eye(8), atol=1e-7)
    assert all(np.linalg.eigvalsh(measurement).min() >= -1e-7 for measurement in povm)


def test_mixed_povm_reconstruction_retries_arithmetic_failure(monkeypatch):
    """Reconstruction also recovers from a default cvxopt factorization failure."""
    original_solve = picos.Problem.solve
    attempts = []

    def solve(problem, **options):
        attempts.append(options)
        if len(attempts) == 1:
            raise ArithmeticError("initial reconstruction factorization failed")
        return original_solve(problem, **options)

    monkeypatch.setattr(picos.Problem, "solve", solve)
    vectors = [np.diag([1.0, 0.0]), np.diag([0.0, 1.0])]
    measurements = _reconstruct_povm_mixed(vectors, np.ones(2), 2, np.eye(2))
    assert attempts == [{"solver": "cvxopt"}, {"solver": "cvxopt", "cvxopt_kktsolver": "ldl"}]
    assert len(measurements) == 3
    assert np.allclose(sum(measurements), np.eye(2), atol=1e-7)
    assert all(np.linalg.eigvalsh(measurement).min() >= -1e-7 for measurement in measurements)
    assert np.isclose(np.trace(measurements[1] @ vectors[0]), 1, atol=1e-7)
    assert np.isclose(np.trace(measurements[2] @ vectors[1]), 1, atol=1e-7)
