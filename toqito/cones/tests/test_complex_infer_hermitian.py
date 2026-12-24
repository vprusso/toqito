"""Tests that the cones use Hermitian variables for complex matrices without being told to."""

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
    operator_relative_entropy_epi_cone,
    quantum_conditional_entropy_hypo_cone,
    quantum_relative_entropy_epi_cone,
    trace_matrix_log_hypo_cone,
    trace_matrix_power_epi_cone,
    trace_matrix_power_hypo_cone,
    tsallis_entropy_hypo_cone,
    tsallis_relative_entropy_epi_cone,
)
from toqito.cones._utils import _infer_hermitian
from toqito.rand import random_density_matrix

pytestmark = [
    pytest.mark.filterwarnings("ignore:Solution may be inaccurate"),
    pytest.mark.filterwarnings("ignore:Converting A to a CSC"),
    pytest.mark.filterwarnings("ignore:Converting P to a CSC"),
]

# Each entry builds the constraints from two states `x` and `y` and the bounded variable `t`.
SCALAR_CONES = {
    "quantum_relative_entropy_epi": quantum_relative_entropy_epi_cone,
    "quantum_conditional_entropy_hypo": lambda x, y, t, **h: quantum_conditional_entropy_hypo_cone(
        cvxpy.kron(x, y), t, [2, 2], **h
    ),
    "ln_quantum_entropy_hypo": lambda x, _, t, **h: ln_quantum_entropy_hypo_cone(x, t, **h),
    "lieb_ando_hypo": lambda x, y, t, **h: lieb_ando_hypo_cone(x, y, np.eye(2), t, 0.5, **h),
    "lieb_ando_epi": lambda x, y, t, **h: lieb_ando_epi_cone(x, y, np.eye(2), t, 1.5, **h),
    "tsallis_entropy_hypo": lambda x, _, t, **h: tsallis_entropy_hypo_cone(x, t, 0.5, **h),
    "tsallis_relative_entropy_epi": lambda x, y, t, **h: tsallis_relative_entropy_epi_cone(x, y, t, 0.5, **h),
    "integral_relative_entropy_lower_epi": lambda x, y, t, **h: integral_relative_entropy_lower_cone(
        x, y, t, epsilon_dec=0.1, **h
    ),
    "integral_relative_entropy_upper_epi": lambda x, y, t, **h: integral_relative_entropy_upper_cone(
        x, y, t, epsilon_dec=0.1, **h
    ),
    "trace_matrix_log_hypo": lambda x, _, t, **h: trace_matrix_log_hypo_cone(x, t, **h),
    "trace_matrix_power_hypo": lambda x, _, t, **h: trace_matrix_power_hypo_cone(x, t, 0.5, **h),
    "trace_matrix_power_epi": lambda x, _, t, **h: trace_matrix_power_epi_cone(x, t, 1.5, **h),
}
MATRIX_CONES = {
    "geometric_mean_hypo": lambda x, y, t, **h: geometric_mean_hypo_cone(x, y, t, 0.5, **h),
    "geometric_mean_epi": lambda x, y, t, **h: geometric_mean_epi_cone(x, y, t, 1.5, **h),
    "operator_relative_entropy_epi": operator_relative_entropy_epi_cone,
}


@pytest.mark.parametrize("name", [*SCALAR_CONES, *MATRIX_CONES])
def test_complex_input_matches_explicit_hermitian(name):
    """The default gives the same optimal value as `hermitian=True` on complex states."""
    x, y = (cvxpy.Constant(random_density_matrix(2, seed=seed)) for seed in (1, 2))
    values = []
    for kwargs in ({}, {"hermitian": True}):
        if name in SCALAR_CONES:
            var = cvxpy.Variable()
            bound, constraints = var, SCALAR_CONES[name](x, y, var, **kwargs)
        else:
            var = cvxpy.Variable((2, 2), hermitian=True)
            bound, constraints = cvxpy.real(cvxpy.trace(var)), MATRIX_CONES[name](x, y, var, **kwargs)
        objective = cvxpy.Minimize(bound) if name.endswith("epi") else cvxpy.Maximize(bound)
        problem = cvxpy.Problem(objective, constraints)
        problem.solve(solver="CLARABEL")
        assert problem.status in (cvxpy.OPTIMAL, cvxpy.OPTIMAL_INACCURATE)
        values.append(problem.value)

    np.testing.assert_allclose(values[0], values[1], rtol=1e-4, atol=1e-4)


def test_infer_hermitian():
    """The flag or any complex NumPy or CVXPY matrix selects Hermitian variables."""
    real, hermitian = np.eye(2), np.array([[1, 1j], [-1j, 1]])

    assert not _infer_hermitian(False, real, cvxpy.Constant(real), cvxpy.Variable((2, 2), symmetric=True))
    assert _infer_hermitian(True, real)
    for mat in (hermitian, cvxpy.Constant(hermitian), cvxpy.Variable((2, 2), hermitian=True)):
        assert _infer_hermitian(False, real, mat)
