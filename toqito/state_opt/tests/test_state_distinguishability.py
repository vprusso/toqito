"""Test state_distinguishability."""

import numpy as np
import pytest

from toqito.matrices import standard_basis
from toqito.matrix_ops import to_density_matrix
from toqito.rand import random_state_vector
from toqito.state_opt import state_distinguishability
from toqito.states import bb84, bell

e_0, e_1 = standard_basis(2)

states_min_error = [
    # Bell states (should be perfectly distinguishable)
    ([bell(0), bell(1), bell(2), bell(3)], 1),
    # Bell states as density matrices
    ([to_density_matrix(bell(i)) for i in range(4)], 1),
    # BB84 states
    (bb84()[0] + bb84()[1], 0.5),
]

states_unambiguous = [
    # Bell states (should be perfectly distinguishable)
    ([bell(0), bell(1)], 1),
    # |0> and |+> states (should be unambiguously distinguishable with probability 1 - 1 / sqrt(2))
    ([np.array([[1.0], [0.0]]), np.array([[1.0], [1.0]]) / np.sqrt(2)], 0.29289321881345254),
]

# Mixed states for unambiguous discrimination
states_unambiguous_mixed = [
    # Full-rank mixed states have trivial kernels, so no nonzero POVM element can satisfy
    # Tr(M_i rho_j) = 0 for i != j; the unambiguous discrimination probability is 0.0.
    (
        [
            0.7 * np.array([[1.0, 0.0], [0.0, 0.0]]) + 0.3 * np.eye(2) / 2,
            0.7 * np.array([[0.0, 0.0], [0.0, 1.0]]) + 0.3 * np.eye(2) / 2,
        ],
        0.0,
    ),
]

probs_min_error = [None, [1 / 4, 1 / 4, 1 / 4, 1 / 4]]

probs_unambiguous = [None, [1 / 2, 1 / 2]]

solvers = ["cvxopt"]
primal_duals = ["primal", "dual"]


@pytest.mark.parametrize("vectors, expected_result", states_min_error)
@pytest.mark.parametrize("solver", solvers)
@pytest.mark.parametrize("primal_dual", primal_duals)
@pytest.mark.parametrize("probs", probs_min_error)
def test_state_distinguishability_min_error(vectors, probs, solver, primal_dual, expected_result):
    """Test function works as expected for a valid input for the min_error strategy."""
    val, _ = state_distinguishability(vectors=vectors, probs=probs, solver=solver, primal_dual=primal_dual)
    assert abs(val - expected_result) <= 1e-8


def test_state_distinguishability_vector_with_density_matrix():
    """A pure state vector and the density matrix of a mixed state can be in one list."""
    val, _ = state_distinguishability([np.array([[1], [0]]), np.eye(2) / 2])
    assert val == pytest.approx(3 / 4)


@pytest.mark.parametrize("vectors, expected_result", states_unambiguous)
@pytest.mark.parametrize("solver", solvers)
@pytest.mark.parametrize("primal_dual", primal_duals)
@pytest.mark.parametrize("probs", probs_unambiguous)
def test_state_distinguishability_unambiguous(vectors, probs, solver, primal_dual, expected_result):
    """Test function works as expected for a valid input for the unambiguous strategy."""
    val, _ = state_distinguishability(
        vectors=vectors, probs=probs, solver=solver, primal_dual=primal_dual, strategy="unambiguous"
    )
    assert abs(val - expected_result) <= 1e-8


@pytest.mark.parametrize("vectors, expected_result", states_unambiguous_mixed)
@pytest.mark.parametrize("solver", solvers)
@pytest.mark.parametrize("primal_dual", primal_duals)
@pytest.mark.parametrize("probs", probs_unambiguous)
def test_state_distinguishability_unambiguous_mixed(vectors, probs, solver, primal_dual, expected_result):
    """Test function works as expected for mixed states with the unambiguous strategy."""
    val, measurements = state_distinguishability(
        vectors=vectors, probs=probs, solver=solver, primal_dual=primal_dual, strategy="unambiguous"
    )
    assert abs(val - expected_result) <= 1e-2

    # For primal, also verify POVM properties
    if primal_dual == "primal":
        # Check that measurements sum to at most identity
        povm_sum = sum(measurements)
        assert np.allclose(povm_sum, np.eye(len(vectors[0])), atol=1e-6)

        # Check that all measurements are positive semidefinite
        for m in measurements:
            eigvals = np.linalg.eigvalsh(m)
            assert np.all(eigvals >= -1e-8)


@pytest.mark.parametrize(
    "vectors, probs, solver, primal_dual",
    [
        # Bell states (default uniform probs with dual).
        ([bell(0), bell(1), bell(2), e_0], None, "cvxopt", "dual"),
    ],
)
@pytest.mark.parametrize(
    "strategy",
    [
        "min_error",
        "unambiguous",
    ],
)
def test_state_distinguishability_invalid_vectors(vectors, probs, solver, primal_dual, strategy):
    """Test function works as expected for an invalid input."""
    with pytest.raises(ValueError, match="Vectors for state distinguishability must all have the same dimension."):
        state_distinguishability(
            vectors=vectors, probs=probs, solver=solver, primal_dual=primal_dual, strategy=strategy
        )


def test_state_distinguishability_ppt_requires_subsystems_and_dimensions():
    """Using `measurement='ppt'` without subsystems/dimensions should raise a clear ValueError."""
    with pytest.raises(ValueError, match="subsystems.*dimensions.*required"):
        state_distinguishability(vectors=[bell(0), bell(1)], measurement="ppt")


def test_state_distinguishability_ppt_wrong_dimensions():
    """PPT dimensions must multiply to the state dimension."""
    with pytest.raises(ValueError, match="product of `dimensions`"):
        state_distinguishability(
            vectors=[bell(0), bell(1)],
            measurement="ppt",
            subsystems=[0],
            dimensions=[2, 3],
        )


def test_state_distinguishability_ppt_subsystems_out_of_range():
    """PPT subsystem indices must be valid for the provided dimensions."""
    with pytest.raises(ValueError, match="index into `dimensions`"):
        state_distinguishability(
            vectors=[bell(0), bell(1)],
            measurement="ppt",
            subsystems=[5],
            dimensions=[2, 2],
        )


@pytest.mark.parametrize(
    "kwargs, match",
    [
        ({"probs": [0.5]}, "must equal the number of states"),
        ({"probs": [-0.5, 1.5]}, "nonnegative"),
        ({"strategy": "bogus"}, "strategy must be either"),
        ({"measurement": "bogus"}, "measurement.*positive.*ppt"),
        ({"primal_dual": "bogus"}, "primal_dual option"),
    ],
)
def test_state_distinguishability_invalid_inputs(kwargs, match):
    """Invalid probs/strategy are rejected before the SDP is set up."""
    vectors = [bell(0), bell(1)]
    with pytest.raises(ValueError, match=match):
        state_distinguishability(vectors, **kwargs)


def test_unambiguous_dual_matches_primal_for_complex_states():
    """The unambiguous dual must equal the primal for complex states (Hermitian dual var, #1657)."""
    v0 = np.array([[1.0], [0.0]], dtype=complex)
    v1 = np.array([[1.0], [1.0j]], dtype=complex) / np.sqrt(2)
    states = [v0, v1]
    primal, _ = state_distinguishability(states, strategy="unambiguous", primal_dual="primal")
    dual, _ = state_distinguishability(states, strategy="unambiguous", primal_dual="dual")
    np.testing.assert_allclose(primal, dual, atol=1e-5)


def test_unambiguous_primal_accepts_1d_vectors():
    """The unambiguous primal accepts 1-D state vectors, as the other strategies do."""
    v0 = np.array([1.0, 0.0])
    v1 = np.array([1.0, 1.0j]) / np.sqrt(2)
    val, measurements = state_distinguishability([v0, v1], strategy="unambiguous", primal_dual="primal")
    col_val, col_measurements = state_distinguishability(
        [v0.reshape(-1, 1), v1.reshape(-1, 1)], strategy="unambiguous", primal_dual="primal"
    )
    np.testing.assert_allclose(val, 1 - 1 / np.sqrt(2), atol=1e-5)
    np.testing.assert_allclose(val, col_val, atol=1e-8)
    for m, col_m in zip(measurements, col_measurements):
        np.testing.assert_allclose(m, col_m, atol=1e-8)
    np.testing.assert_allclose(sum(measurements), np.eye(2), atol=1e-6)


def test_unambiguous_density_matrices_match_kets():
    """Unambiguous discrimination of pure density matrices must match ket inputs (#2089)."""
    kets = [np.array([[1.0], [0.0]]), np.array([[1.0], [1.0]]) / np.sqrt(2)]
    dms = [to_density_matrix(k) for k in kets]
    expected = 1.0 - 1.0 / np.sqrt(2)

    primal_val, measurements = state_distinguishability(dms, strategy="unambiguous", primal_dual="primal")
    dual_val, _ = state_distinguishability(dms, strategy="unambiguous", primal_dual="dual")

    np.testing.assert_allclose(primal_val, expected, atol=1e-6)
    np.testing.assert_allclose(dual_val, expected, atol=1e-6)
    np.testing.assert_allclose(sum(measurements), np.eye(2), atol=1e-6)
    for i, dm in enumerate(dms):
        for j, m_j in enumerate(measurements[:-1]):
            if i != j:
                np.testing.assert_allclose(np.trace(m_j @ dm), 0.0, atol=1e-6)


def test_unambiguous_rank_deficient_mixed_states():
    """Rank-deficient mixed states with orthogonal kernel support yield matching primal/dual."""
    b0, b1, b2 = standard_basis(3)
    plus_02 = (b0 + b2) / np.sqrt(2)
    rho0 = 0.6 * (b0 @ b0.conj().T) + 0.4 * (b1 @ b1.conj().T)
    rho1 = 0.5 * (plus_02 @ plus_02.conj().T) + 0.5 * (b1 @ b1.conj().T)
    dms = [rho0, rho1]

    primal_val, measurements = state_distinguishability(dms, strategy="unambiguous", primal_dual="primal")
    dual_val, _ = state_distinguishability(dms, strategy="unambiguous", primal_dual="dual")

    assert primal_val > 0.1
    np.testing.assert_allclose(primal_val, dual_val, atol=1e-6)
    np.testing.assert_allclose(sum(measurements), np.eye(3), atol=1e-6)
    for m in measurements:
        assert np.all(np.linalg.eigvalsh(m) >= -1e-7)
    np.testing.assert_allclose(np.trace(measurements[0] @ rho1), 0.0, atol=1e-6)
    np.testing.assert_allclose(np.trace(measurements[1] @ rho0), 0.0, atol=1e-6)


# |00> and |01> differ only on the second qubit, so measuring it distinguishes them
# perfectly. The optimal POVM is a pair of product projectors, which is its own partial
# transpose, so the PPT constraint is not binding and the value is exactly 1.
_PPT_STATES = [np.kron(e_0, e_0), np.kron(e_0, e_1)]

# cvxopt does not meet its convergence tolerance on these PPT problems, and picos leaves
# `max_iterations` unset by default, which the cvxopt backend turns into `maxiters = 1e6`.
# Left to run that long the solver's scaling degrades until it fails inside LAPACK with
# `ArithmeticError: 7`, so the iteration count has to be capped for the solve to return.
# Whether the breakdown is reached at all depends on the cvxopt/LAPACK build, which is why
# this is required on Linux but not on macOS.
_PPT_MAX_ITERATIONS = 500


@pytest.mark.parametrize("primal_dual", primal_duals)
def test_state_distinguishability_ppt_forwards_solver_kwargs(primal_dual):
    """`kwargs` must reach picos on the PPT path, as they already do on the non-PPT paths.

    Regression test: `_ppt_primal`/`_ppt_dual` previously accepted no `**kwargs` and called
    `problem.solve(solver=solver)`, silently discarding the solver options the docstring
    promises to forward. picos rejects an unknown option, so the rejection itself is proof
    the option arrived; if the options are dropped again the solve simply succeeds and this
    test fails.
    """
    with pytest.raises(LookupError, match="Unknown option"):
        state_distinguishability(
            vectors=_PPT_STATES,
            probs=[1 / 2, 1 / 2],
            measurement="ppt",
            subsystems=[0],
            dimensions=[2, 2],
            primal_dual=primal_dual,
            definitely_not_a_real_solver_option=123,
        )


def test_state_distinguishability_ppt_unambiguous():
    """The unambiguous branch of the PPT primal returns the exact value and an inconclusive POVM element.

    `max_iterations` only reaches the solver because of the forwarding this change adds, so
    the solve breaking down again would mean the forwarding had regressed.
    """
    val, measurements = state_distinguishability(
        vectors=_PPT_STATES,
        probs=[1 / 2, 1 / 2],
        measurement="ppt",
        subsystems=[0],
        dimensions=[2, 2],
        primal_dual="primal",
        strategy="unambiguous",
        max_iterations=_PPT_MAX_ITERATIONS,
    )
    assert abs(val - 1) <= 1e-6
    # Unambiguous discrimination adds an inconclusive outcome, so there is one POVM
    # element per state plus one.
    assert len(measurements) == len(_PPT_STATES) + 1


@pytest.mark.parametrize(
    "measurement_kwargs",
    [
        {"measurement": "positive"},
        {"measurement": "ppt", "subsystems": [0], "dimensions": [2, 2], "max_iterations": _PPT_MAX_ITERATIONS},
    ],
    ids=["positive", "ppt"],
)
@pytest.mark.parametrize(
    "states, success_probability",
    [
        # |00> and |0+>.
        ([np.kron(e_0, e_0), np.kron(e_0, (e_0 + e_1) / np.sqrt(2))], 1 - 1 / np.sqrt(2)),
        # The same second qubits, with a maximally mixed first qubit.
        (
            [np.kron(np.eye(2) / 2, to_density_matrix(ket)) for ket in (e_0, (e_0 + e_1) / np.sqrt(2))],
            1 - 1 / np.sqrt(2),
        ),
        # Full-rank states can only give the inconclusive outcome.
        ([np.eye(4) / 4, np.diag([0.4, 0.3, 0.2, 0.1])], 0),
    ],
    ids=["pure", "mixed", "full_rank"],
)
def test_unambiguous_inconclusive_operator_is_last(states, success_probability, measurement_kwargs):
    """Operator `i` identifies state `i` and the inconclusive operator is last for every measurement type (#2171)."""
    _, measurements = state_distinguishability(
        states, strategy="unambiguous", primal_dual="primal", **measurement_kwargs
    )
    measurements = [np.array(getattr(meas, "value", meas)) for meas in measurements]
    outcomes = [[np.trace(meas @ to_density_matrix(state)).real for state in states] for meas in measurements]

    np.testing.assert_allclose(outcomes[:-1], success_probability * np.eye(2), atol=1e-4)
    np.testing.assert_allclose(outcomes[-1], [1 - success_probability] * 2, atol=1e-4)
    np.testing.assert_allclose(sum(measurements), np.eye(4), atol=1e-6)


def test_state_distinguishability_ppt_dual_rejects_unambiguous():
    """The PPT dual only implements the min-error problem and must say so."""
    with pytest.raises(ValueError, match="Only min_error strategy is supported for PPT dual."):
        state_distinguishability(
            vectors=_PPT_STATES,
            probs=[1 / 2, 1 / 2],
            measurement="ppt",
            subsystems=[0],
            dimensions=[2, 2],
            primal_dual="dual",
            strategy="unambiguous",
        )


def test_two_state_closed_form_matches_sdp_and_helstrom():
    """The n=2 fast path matches both the SDP and the Holevo-Helstrom formula, pure and mixed."""
    e_0, e_1 = standard_basis(2)
    cases = [
        ([e_0, (e_0 + e_1) / np.sqrt(2)], [0.5, 0.5]),
        ([e_0, (e_0 + e_1) / np.sqrt(2)], [0.7, 0.3]),
        ([to_density_matrix(e_0), to_density_matrix((e_0 + e_1) / np.sqrt(2))], [0.4, 0.6]),
    ]
    for vectors, probs in cases:
        dms = [to_density_matrix(v) for v in vectors]
        delta = probs[0] * dms[0] - probs[1] * dms[1]
        helstrom = 0.5 * (probs[0] + probs[1] + np.sum(np.abs(np.linalg.eigvalsh(delta))))
        val, measurements = state_distinguishability(vectors, probs=probs, strategy="min_error")
        assert abs(val - helstrom) <= 1e-8
        # A valid two-outcome POVM.
        assert np.allclose(sum(measurements), np.eye(2), atol=1e-9)
        for m in measurements:
            assert np.min(np.linalg.eigvalsh(m)) >= -1e-9


def test_two_state_closed_form_independent_of_primal_dual():
    """The closed form is returned for both primal and dual requests, with the same value."""
    e_0, e_1 = standard_basis(2)
    vectors = [e_0, (e_0 + e_1) / np.sqrt(2)]
    val_primal, _ = state_distinguishability(vectors, primal_dual="primal")
    val_dual, _ = state_distinguishability(vectors, primal_dual="dual")
    assert abs(val_primal - val_dual) <= 1e-9


def test_unambiguous_density_matrices_single_and_partial_kernel():
    """Cover single-state and partial-kernel density-matrix unambiguous discrimination."""
    rho_0 = to_density_matrix(e_0)
    val_single_p, meas_single = state_distinguishability([rho_0], strategy="unambiguous", primal_dual="primal")
    val_single_d, _ = state_distinguishability([rho_0], strategy="unambiguous", primal_dual="dual")
    np.testing.assert_allclose(val_single_p, 1.0, atol=1e-6)
    np.testing.assert_allclose(val_single_d, 1.0, atol=1e-6)
    np.testing.assert_allclose(np.trace(meas_single[0] @ rho_0), 1.0, atol=1e-6)
    np.testing.assert_allclose(sum(meas_single), np.eye(2), atol=1e-6)

    # State 0 has trivial common kernel (ker(I/2) = {0}), while state 1 has ker(|0><0|) = span(|1>).
    dms = [rho_0, np.eye(2, dtype=complex) / 2]
    val_p, meas_p = state_distinguishability(dms, strategy="unambiguous", primal_dual="primal")
    val_d, _ = state_distinguishability(dms, strategy="unambiguous", primal_dual="dual")
    np.testing.assert_allclose(val_p, 0.25, atol=1e-6)
    np.testing.assert_allclose(val_d, 0.25, atol=1e-6)
    np.testing.assert_allclose(meas_p[0], np.zeros((2, 2)), atol=1e-6)
    np.testing.assert_allclose(sum(meas_p), np.eye(2), atol=1e-6)


@pytest.mark.parametrize("primal_dual", primal_duals)
def test_min_error_operators_attain_value_for_complex_states(primal_dual):
    """The returned operators attain the reported value when the states are complex."""
    states = [np.array([[1], [0]]), np.array([[1], [1]]) / np.sqrt(2), np.array([[1], [1j]]) / np.sqrt(2)]
    value, measurements = state_distinguishability(states, primal_dual=primal_dual)
    attained = sum(np.trace(np.array(m) @ to_density_matrix(s)).real for m, s in zip(measurements, states)) / 3
    np.testing.assert_allclose(attained, value, atol=1e-5)


@pytest.mark.parametrize("primal_dual", primal_duals)
def test_ppt_operators_attain_value_for_complex_states(primal_dual):
    """The returned PPT operators attain the reported value when the states are complex."""
    states = [random_state_vector(4, seed=seed) for seed in range(3)]
    value, measurements = state_distinguishability(
        states,
        measurement="ppt",
        subsystems=[0],
        dimensions=[2, 2],
        primal_dual=primal_dual,
        max_iterations=_PPT_MAX_ITERATIONS,
    )
    attained = sum(np.trace(np.array(m) @ to_density_matrix(s)).real for m, s in zip(measurements, states)) / 3
    np.testing.assert_allclose(attained, value, atol=1e-5)


def test_trine_states_min_error_primal():
    """The primal SDP correctly solves the symmetric trine-state ensemble."""
    vectors = [
        np.array([[1.0], [0.0]]),
        np.array([[-0.5], [np.sqrt(3) / 2]]),
        np.array([[-0.5], [-np.sqrt(3) / 2]]),
    ]

    value, measurements = state_distinguishability(
        vectors,
        probs=[1 / 3, 1 / 3, 1 / 3],
        strategy="min_error",
        primal_dual="primal",
    )

    assert value == pytest.approx(2 / 3, abs=1e-6)
    assert np.allclose(sum(measurements), np.eye(2), atol=1e-6)
