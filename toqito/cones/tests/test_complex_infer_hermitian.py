"""Tests that cones infer ``hermitian=True`` when given complex matrices (#2140)."""

import cvxpy
import numpy as np
import pytest

from toqito.cones import (
    geometric_mean_epi_cone,
    geometric_mean_hypo_cone,
    integral_relative_entropy_lower_cone,
    integral_relative_entropy_upper_cone,
    lieb_ando_epi_cone,
    lieb_ando_hypo_cone,
    ln_quantum_entropy_hypo_cone,
    quantum_relative_entropy_epi_cone,
    trace_matrix_log_hypo_cone,
    trace_matrix_power_epi_cone,
    trace_matrix_power_hypo_cone,
    tsallis_entropy_hypo_cone,
    tsallis_relative_entropy_epi_cone,
)
from toqito.cones._utils import _infer_hermitian

pytestmark = [
    pytest.mark.filterwarnings("ignore:Solution may be inaccurate"),
    pytest.mark.filterwarnings("ignore:Converting A to a CSC"),
    pytest.mark.filterwarnings("ignore:Converting P to a CSC"),
]


def _random_complex_state(rng: np.random.Generator) -> np.ndarray:
    g = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    rho = g @ g.conj().T
    return rho / np.trace(rho).real


def test_infer_hermitian_helper():
    """``_infer_hermitian`` returns True for explicit flag or complex CVXPY/NumPy inputs."""
    real_c = cvxpy.Constant(np.eye(2))
    complex_c = cvxpy.Constant(np.array([[1.0, 1j], [-1j, 1.0]]))
    herm_var = cvxpy.Variable((2, 2), hermitian=True)
    real_arr = np.eye(2)
    complex_arr = np.array([[1.0, 1j], [-1j, 1.0]])

    assert _infer_hermitian(True, real_c) is True
    assert _infer_hermitian(False, real_c, real_arr) is False
    assert _infer_hermitian(False, complex_c) is True
    assert _infer_hermitian(False, herm_var) is True
    assert _infer_hermitian(False, complex_arr) is True


@pytest.mark.parametrize(
    "name, sense, make_constraints",
    [
        (
            "quantum_relative_entropy_epi_cone",
            "min",
            lambda x, y, t, h: quantum_relative_entropy_epi_cone(x, y, t, hermitian=h),
        ),
        (
            "ln_quantum_entropy_hypo_cone",
            "max",
            lambda x, y, t, h: ln_quantum_entropy_hypo_cone(x, t, hermitian=h),
        ),
        (
            "lieb_ando_hypo_cone",
            "max",
            lambda x, y, t, h: lieb_ando_hypo_cone(x, y, np.eye(2), t, 0.5, hermitian=h),
        ),
        (
            "lieb_ando_epi_cone",
            "min",
            lambda x, y, t, h: lieb_ando_epi_cone(x, y, np.eye(2), t, 1.5, hermitian=h),
        ),
        (
            "tsallis_entropy_hypo_cone",
            "max",
            lambda x, y, t, h: tsallis_entropy_hypo_cone(x, t, 0.5, hermitian=h),
        ),
        (
            "tsallis_relative_entropy_epi_cone",
            "min",
            lambda x, y, t, h: tsallis_relative_entropy_epi_cone(x, y, t, 0.5, hermitian=h),
        ),
        (
            "integral_relative_entropy_lower_cone",
            "min",
            lambda x, y, t, h: integral_relative_entropy_lower_cone(x, y, t, epsilon_dec=0.1, hermitian=h),
        ),
        (
            "integral_relative_entropy_upper_cone",
            "min",
            lambda x, y, t, h: integral_relative_entropy_upper_cone(x, y, t, epsilon_dec=0.1, hermitian=h),
        ),
        (
            "trace_matrix_log_hypo_cone",
            "max",
            lambda x, y, t, h: trace_matrix_log_hypo_cone(x, t, hermitian=h),
        ),
        (
            "trace_matrix_power_hypo_cone",
            "max",
            lambda x, y, t, h: trace_matrix_power_hypo_cone(x, t, 0.5, hermitian=h),
        ),
        (
            "trace_matrix_power_epi_cone",
            "min",
            lambda x, y, t, h: trace_matrix_power_epi_cone(x, t, 1.5, hermitian=h),
        ),
    ],
)
def test_scalar_cones_match_explicit_hermitian_on_complex_data(name, sense, make_constraints):
    """Cones produce the same optimal value with default hermitian=False and hermitian=True on complex states."""
    rng = np.random.default_rng(5)
    x = cvxpy.Constant(_random_complex_state(rng))
    y = cvxpy.Constant(_random_complex_state(rng))

    values = {}
    for flag in (False, True):
        t = cvxpy.Variable()
        obj = cvxpy.Minimize(t) if sense == "min" else cvxpy.Maximize(t)
        prob = cvxpy.Problem(obj, make_constraints(x, y, t, flag))
        prob.solve(solver="CLARABEL")
        assert prob.status in (cvxpy.OPTIMAL, cvxpy.OPTIMAL_INACCURATE), f"{name} ({flag}) failed: {prob.status}"
        values[flag] = float(prob.value)

    np.testing.assert_allclose(values[False], values[True], rtol=1e-4, atol=1e-4)


@pytest.mark.parametrize(
    "name, sense, power, builder",
    [
        ("geometric_mean_hypo_cone", "max", 0.5, geometric_mean_hypo_cone),
        ("geometric_mean_epi_cone", "min", 1.5, geometric_mean_epi_cone),
    ],
)
def test_geometric_mean_cones_match_explicit_hermitian_on_complex_data(name, sense, power, builder):
    """Geometric mean cones infer Hermitian auxiliaries for complex matrices."""
    rng = np.random.default_rng(5)
    a = cvxpy.Constant(_random_complex_state(rng))
    b = cvxpy.Constant(_random_complex_state(rng))

    values = {}
    for flag in (False, True):
        t_var = cvxpy.Variable((2, 2), hermitian=True)
        obj = (
            cvxpy.Maximize(cvxpy.real(cvxpy.trace(t_var)))
            if sense == "max"
            else cvxpy.Minimize(cvxpy.real(cvxpy.trace(t_var)))
        )
        prob = cvxpy.Problem(obj, builder(a, b, t_var, power, hermitian=flag))
        prob.solve(solver="CLARABEL")
        assert prob.status in (cvxpy.OPTIMAL, cvxpy.OPTIMAL_INACCURATE), f"{name} ({flag}) failed: {prob.status}"
        values[flag] = float(prob.value)

    np.testing.assert_allclose(values[False], values[True], rtol=1e-4, atol=1e-4)
