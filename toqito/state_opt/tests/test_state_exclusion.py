"""Test state_exclusion."""

import cvxpy
import numpy as np
import pytest

from toqito.matrices import standard_basis
from toqito.matrix_ops import to_density_matrix
from toqito.perms import swap
from toqito.rand import random_state_vector
from toqito.state_opt import state_distinguishability, state_exclusion, symmetric_extension_hierarchy
from toqito.states import basis, bell

e_0, e_1 = standard_basis(2)

states_min_error = [
    # Bell states are perfectly distinguishable, so the probability of error should be nil
    ([bell(0), bell(1), bell(2), bell(3)], None, 0, {}),
    ([bell(0), bell(1), bell(2), bell(3)], [1 / 4, 1 / 4, 1 / 4, 1 / 4], 0, {}),
    ([to_density_matrix(bell(0)), to_density_matrix(bell(1))], None, 0, {"cvxopt_kktsolver": "ldl"}),
    ([to_density_matrix(bell(0)), to_density_matrix(bell(1))], [1 / 2, 1 / 2], 0, {"cvxopt_kktsolver": "ldl"}),
    # For |0> and |+>, this probability is 1/2 - 1/(2*sqrt(2))
    (
        [np.array([[1.0], [0.0]]), np.array([[1.0], [1.0]]) / np.sqrt(2)],
        None,
        0.14644660940672627,
        {"cvxopt_kktsolver": "ldl"},
    ),
    (
        [np.array([[1.0], [0.0]]), np.array([[1.0], [1.0]]) / np.sqrt(2)],
        [1 / 2, 1 / 2],
        0.14644660940672627,
        {"cvxopt_kktsolver": "ldl"},
    ),
]

states_unambiguous = [
    # Bell states are perfectly distinguishable, so the probability of error should be nil
    ([bell(0), bell(1), bell(2), bell(3)], None, 0, {}),
    ([bell(0), bell(1), bell(2), bell(3)], [1 / 4, 1 / 4, 1 / 4, 1 / 4], 0, {}),
    ([to_density_matrix(bell(0)), to_density_matrix(bell(1))], None, 0, {}),
    ([to_density_matrix(bell(0)), to_density_matrix(bell(1))], [1 / 2, 1 / 2], 0, {}),
    # For |0> and |+>, this probability is 1/sqrt(2)
    (
        [np.array([[1.0], [0.0]]), np.array([[1.0], [1.0]]) / np.sqrt(2)],
        None,
        0.707106781186547,
        {
            "abs_ipm_opt_tol": 1e-5,
        },
    ),
    (
        [np.array([[1.0], [0.0]]), np.array([[1.0], [1.0]]) / np.sqrt(2)],
        [1 / 2, 1 / 2],
        0.707106781186547,
        {
            "abs_ipm_opt_tol": 1e-5,
        },
    ),
]

solvers = ["cvxopt"]

primal_duals = ["primal", "dual"]


def _dm(vec):
    """Build a normalized density matrix from a vector."""
    vector = np.array(vec, dtype=complex).reshape(-1, 1)
    return vector @ vector.conj().T / float(np.linalg.norm(vector) ** 2)


def _gap_ensemble():
    """Return a two-qubit ensemble with a strict global/PPT exclusion gap."""
    return [_dm(vec) for vec in [(0, 1, 1, 1), (0, 0, 1, 1), (1, 0, 1, 1)]]


def _bell_resource_ensemble():
    """Return four Bell states tensored with a partially entangled resource state."""
    e_0, e_1 = basis(2, 0), basis(2, 1)
    e_00, e_11 = np.kron(e_0, e_0), np.kron(e_1, e_1)

    eps = 1 / 2
    resource_state = np.sqrt((1 + eps) / 2) * e_00 + np.sqrt((1 - eps) / 2) * e_11
    resource_dm = resource_state @ resource_state.conj().T

    states = [np.kron(bell(idx) @ bell(idx).conj().T, resource_dm) for idx in range(4)]
    return [swap(state, [2, 3], [2, 2, 2, 2]) for state in states]


@pytest.mark.parametrize("vectors, probs, expected_result, kwargs", states_min_error)
@pytest.mark.parametrize("solver", solvers)
@pytest.mark.parametrize("primal_dual", primal_duals)
def test_state_exclusion_min_error(vectors, probs, solver, primal_dual, expected_result, kwargs):
    """Test function works as expected for a valid input."""
    val, _ = state_exclusion(vectors=vectors, probs=probs, solver=solver, primal_dual=primal_dual, **kwargs)
    assert abs(val - expected_result) <= 1e-8


@pytest.mark.parametrize("vectors, probs, expected_result, kwargs", states_unambiguous)
@pytest.mark.parametrize("solver", solvers)
@pytest.mark.parametrize("primal_dual", primal_duals)
def test_state_exclusion_unambiguous(vectors, probs, solver, primal_dual, expected_result, kwargs):
    """Test function works as expected for a valid input."""
    val, _ = state_exclusion(
        vectors=vectors, probs=probs, solver=solver, primal_dual=primal_dual, strategy="unambiguous", **kwargs
    )
    # Accuracy is quite low because of primals=None
    assert abs(val - expected_result) <= 1e-3


def _random_complex_states(seed, num, dim):
    """Return ``num`` normalized complex column vectors of dimension ``dim``."""
    rng = np.random.default_rng(seed)
    vecs = rng.normal(size=(num, dim)) + 1j * rng.normal(size=(num, dim))
    return [(vec / np.linalg.norm(vec)).reshape(-1, 1) for vec in vecs]


def _random_product_states(seed, num):
    """Return ``num`` normalized complex product state vectors on two qubits."""
    rng = np.random.default_rng(seed)
    states = []
    for _ in range(num):
        a = rng.normal(size=2) + 1j * rng.normal(size=2)
        b = rng.normal(size=2) + 1j * rng.normal(size=2)
        states.append(np.kron(a / np.linalg.norm(a), b / np.linalg.norm(b)).reshape(-1, 1))
    return states


@pytest.mark.parametrize("primal_dual", primal_duals)
def test_state_exclusion_unambiguous_complex_states(primal_dual):
    """Complex states, whose density matrices are Hermitian only up to rounding, reach the optimal value."""
    # The optimum 0.25291 comes from an independent solve with each measurement restricted to the kernel of its state.
    val, _ = state_exclusion(
        vectors=_random_complex_states(0, 3, 2), strategy="unambiguous", primal_dual=primal_dual, abs_ipm_opt_tol=1e-5
    )
    assert abs(val - 0.25291) <= 1e-3


@pytest.mark.parametrize("primal_dual", primal_duals)
def test_state_exclusion_unambiguous_scales_with_the_weights(primal_dual):
    """Weights that sum to two double the value 1 / sqrt(2) reached for equal probabilities."""
    states = [e_0, (e_0 + e_1) / np.sqrt(2)]
    val, _ = state_exclusion(
        vectors=states, probs=[1, 1], strategy="unambiguous", primal_dual=primal_dual, abs_ipm_opt_tol=1e-5
    )
    assert abs(val - np.sqrt(2)) <= 1e-3


def _assert_unambiguous_dual_certificate(states, value, dual_variables):
    """Check that (N, a) is feasible for the dual in the docstring and attains `value`."""
    big_n, multipliers = dual_variables[0].np, np.ravel(dual_variables[1].np)
    weighted = [to_density_matrix(state) / len(states) for state in states]
    total = sum(weighted)
    assert np.linalg.eigvalsh(big_n)[0] >= -1e-8
    for multiplier, dm in zip(multipliers, weighted):
        assert np.linalg.eigvalsh(big_n + multiplier * dm - total)[0] >= -1e-7
    assert np.trace(total - big_n).real == pytest.approx(value, abs=1e-5)


def test_state_exclusion_unambiguous_default_call():
    """The default call uses the dual, and solves |0>, |+> without solver options (#2090)."""
    states = [np.array([1.0, 0.0]), np.array([1.0, 1.0]) / np.sqrt(2)]
    value, dual_variables = state_exclusion(states, strategy="unambiguous")
    assert value == pytest.approx(1 / np.sqrt(2), abs=1e-6)
    _assert_unambiguous_dual_certificate(states, value, dual_variables)


@pytest.mark.parametrize("num_states, dim", [(2, 2), (3, 2), (2, 3), (3, 3), (4, 4)])
def test_state_exclusion_unambiguous_dual_matches_primal(num_states, dim):
    """The dual attains the primal value for complex states, and its variables certify it."""
    states = _random_complex_states(1, num_states, dim)
    primal, _ = state_exclusion(states, strategy="unambiguous", primal_dual="primal")
    dual, dual_variables = state_exclusion(states, strategy="unambiguous", primal_dual="dual")
    assert dual == pytest.approx(primal, abs=1e-6)
    _assert_unambiguous_dual_certificate(states, dual, dual_variables)


@pytest.mark.parametrize("probs", [None, [1, 0]])
def test_state_exclusion_unambiguous_dual_mixed_states(probs):
    """A full-rank state, which has no kernel, and a state of weight zero are accepted."""
    states = [np.eye(2) / 2, np.array([1.0, 0.0])]
    primal, _ = state_exclusion(states, probs=probs, strategy="unambiguous", primal_dual="primal")
    dual, dual_variables = state_exclusion(states, probs=probs, strategy="unambiguous", primal_dual="dual")
    assert dual == pytest.approx(primal, abs=1e-6)
    assert np.isfinite(dual_variables[1].np).all()


def test_state_exclusion_ppt_unambiguous_dual_default_tolerance():
    """The PPT dual solves |00>, |++> with the default options, and its multipliers are finite."""
    plus = np.array([1.0, 1.0]) / np.sqrt(2)
    states = [np.array([1.0, 0.0, 0.0, 0.0]), np.kron(plus, plus)]
    kwargs = {"strategy": "unambiguous", "measurement": "ppt", "subsystems": [0], "dimensions": [2, 2]}
    primal, _ = state_exclusion(states, primal_dual="primal", **kwargs)
    dual, dual_variables = state_exclusion(states, primal_dual="dual", **kwargs)
    assert primal == pytest.approx(1 / 2, abs=1e-6)
    assert dual == pytest.approx(1 / 2, abs=1e-6)
    assert np.isfinite(dual_variables[1].np).all()


def test_state_exclusion_ppt_unambiguous_complex_states():
    """The PPT unambiguous primal accepts complex states and agrees with the dual."""
    vectors = _random_complex_states(5, 4, 4)
    kwargs = {"strategy": "unambiguous", "measurement": "ppt", "subsystems": [0], "dimensions": [2, 2]}
    primal, _ = state_exclusion(vectors=vectors, primal_dual="primal", abs_ipm_opt_tol=1e-5, **kwargs)
    dual, _ = state_exclusion(vectors=vectors, primal_dual="dual", abs_ipm_opt_tol=1e-5, **kwargs)
    assert abs(primal - dual) <= 1e-4


def _least_ppt_expectation(mat, dimensions):
    """Return the minimum of Tr(mat M) over the PPT operators M of trace one."""
    meas = cvxpy.Variable(mat.shape, hermitian=True)
    constraints = [meas >> 0, cvxpy.partial_transpose(meas, dimensions, 0) >> 0, cvxpy.trace(meas) == 1]
    objective = cvxpy.Minimize(cvxpy.real(cvxpy.trace(mat @ meas)))
    return cvxpy.Problem(objective, constraints).solve(solver=cvxpy.CLARABEL)


def _check_ppt_unambiguous(states, dimensions, expected):
    """Check the primal and dual values, and that the dual variables (Y, a) certify them."""
    kwargs = {"strategy": "unambiguous", "measurement": "ppt", "subsystems": [0], "dimensions": dimensions}
    primal, _ = state_exclusion(states, primal_dual="primal", **kwargs)
    dual, dual_variables = state_exclusion(states, primal_dual="dual", **kwargs)
    assert primal == pytest.approx(expected, abs=1e-5)
    assert dual == pytest.approx(expected, abs=1e-5)

    big_y, multipliers = dual_variables[0].np, np.ravel(dual_variables[1].np)
    assert np.trace(big_y).real == pytest.approx(expected, abs=1e-5)
    weighted = [to_density_matrix(state) / len(states) for state in states]
    slacks = [multiplier * dm - big_y for multiplier, dm in zip(multipliers, weighted)] + [sum(weighted) - big_y]
    for slack in slacks:
        assert _least_ppt_expectation(slack / max(1, np.linalg.norm(slack)), dimensions) >= -1e-6


def test_state_exclusion_ppt_unambiguous_product_states():
    """Complex product states, where the partial transpose of each operator also has a kernel."""
    # The optimum 0.117890 comes from an independent solve.
    _check_ppt_unambiguous(_random_product_states(1, 3), [2, 2], 0.117890)


def test_state_exclusion_ppt_unambiguous_entangled_and_product_state():
    """An entangled state listed before a product state. The optimum is the overlap of the two."""
    entangled = np.array([1, 1j, 2, 0, 1, 1]) / np.sqrt(8)
    product = np.kron([1, 1j], [1, 0, 0]) / np.sqrt(2)
    _check_ppt_unambiguous([entangled, product], [2, 3], 1 / 4)


def test_state_exclusion_ppt_unambiguous_mixed_states():
    """No PPT operator excludes a state when the state or its partial transpose has full rank."""
    # The product vectors span three dimensions and their partial conjugates span four, so the state has rank 3 and its
    # partial transpose has full rank.
    vectors = np.array([[1, -1, 0, 0], [-1, 0, 1, 0], [0, -1j, 0, 1], [0, 0, 1, 1j]])
    _check_ppt_unambiguous([np.eye(4) / 4, vectors.T @ vectors.conj() / 8], [2, 2], 1)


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
def test_state_exclusion_invalid_vectors(vectors, probs, solver, primal_dual, strategy):
    """Test function works as expected for an invalid input."""
    with pytest.raises(ValueError, match="Vectors for state exclusion must all have the same dimension."):
        state_exclusion(vectors=vectors, probs=probs, solver=solver, primal_dual=primal_dual, strategy=strategy)


@pytest.mark.parametrize("primal_dual", primal_duals)
@pytest.mark.parametrize("strategy", ["min_error", "unambiguous"])
def test_state_exclusion_ppt_four_bell_states(primal_dual, strategy):
    """PPT exclusion supports primal and dual SDPs for both exclusion strategies."""
    val, _ = state_exclusion(
        vectors=[bell(0), bell(1), bell(2), bell(3)],
        measurement="ppt",
        subsystems=[0],
        dimensions=[2, 2],
        strategy=strategy,
        primal_dual=primal_dual,
        cvxopt_kktsolver="ldl",
    )
    np.testing.assert_allclose(val, 0, atol=1e-6)


def test_state_exclusion_ppt_gap_ensemble_matches_symmetric_extension_level_one():
    """PPT exclusion agrees with level 1 of the symmetric-extension exclusion hierarchy."""
    states = _gap_ensemble()

    ppt_primal, _ = state_exclusion(
        states,
        measurement="ppt",
        subsystems=[0],
        dimensions=[2, 2],
        primal_dual="primal",
        cvxopt_kktsolver="ldl",
    )
    ppt_dual, _ = state_exclusion(
        states,
        measurement="ppt",
        subsystems=[0],
        dimensions=[2, 2],
        primal_dual="dual",
        cvxopt_kktsolver="ldl",
    )
    level_one = symmetric_extension_hierarchy(states=states, probs=None, level=1, objective="exclude")

    np.testing.assert_allclose(ppt_primal, ppt_dual, atol=1e-5)
    np.testing.assert_allclose(ppt_primal, level_one, atol=1e-4)


def test_state_exclusion_ppt_is_strictly_worse_than_global_for_gap_ensemble():
    """PPT exclusion is bounded below by global exclusion and can be strictly larger."""
    states = _gap_ensemble()

    global_val, _ = state_exclusion(states, primal_dual="primal", cvxopt_kktsolver="ldl")
    ppt_val, _ = state_exclusion(
        states,
        measurement="ppt",
        subsystems=[0],
        dimensions=[2, 2],
        primal_dual="primal",
        cvxopt_kktsolver="ldl",
    )

    np.testing.assert_equal(ppt_val >= global_val - 1e-5, True)
    np.testing.assert_equal(ppt_val > global_val + 1e-2, True)


def test_state_exclusion_ppt_bell_resource_matches_level_one_exclusion():
    """PPT exclusion of Bell states with a resource state matches the hierarchy reference value."""
    states = _bell_resource_ensemble()

    ppt_val, _ = state_exclusion(
        states,
        measurement="ppt",
        subsystems=[0, 2],
        dimensions=[2, 2, 2, 2],
        primal_dual="dual",
        cvxopt_kktsolver="ldl",
    )
    level_one = symmetric_extension_hierarchy(states=states, probs=None, level=1, objective="exclude")

    np.testing.assert_allclose(ppt_val, level_one, atol=1e-4)


def test_state_exclusion_ppt_requires_subsystems_and_dimensions():
    """Using `measurement='ppt'` without subsystem data should raise a clear ValueError."""
    with pytest.raises(ValueError, match="subsystems.*dimensions"):
        state_exclusion(vectors=[bell(0), bell(1)], measurement="ppt")


def test_state_exclusion_ppt_wrong_dimensions():
    """PPT dimensions must multiply to the state dimension."""
    with pytest.raises(ValueError, match="product of `dimensions`"):
        state_exclusion(
            vectors=[bell(0), bell(1)],
            measurement="ppt",
            subsystems=[0],
            dimensions=[2, 3],
        )


def test_state_exclusion_ppt_subsystems_out_of_range():
    """PPT subsystem indices must be valid for the provided dimensions."""
    with pytest.raises(ValueError, match="index into `dimensions`"):
        state_exclusion(
            vectors=[bell(0), bell(1)],
            measurement="ppt",
            subsystems=[5],
            dimensions=[2, 2],
        )


def test_state_exclusion_invalid_measurement():
    """Unsupported measurement types should raise a clear ValueError."""
    with pytest.raises(ValueError, match="measurement.*positive.*ppt"):
        state_exclusion(vectors=[bell(0), bell(1)], measurement="random_string")


@pytest.mark.parametrize(
    "kwargs, match",
    [
        ({"probs": [0.5]}, "must equal the number of states"),
        ({"probs": [-0.5, 1.5]}, "nonnegative"),
        ({"strategy": "bogus"}, "strategy must be either"),
        ({"primal_dual": "bogus"}, "primal_dual option"),
    ],
)
def test_state_exclusion_invalid_inputs(kwargs, match):
    """Invalid probs/strategy are rejected before the SDP is set up."""
    vectors = [bell(0), bell(1)]
    with pytest.raises(ValueError, match=match):
        state_exclusion(vectors, **kwargs)


def test_state_exclusion_identical_states_not_perfectly_excludable():
    """Linearly-dependent identical states |0>,|0> cannot be excluded (value != 0); see #1563."""
    states = [np.array([[1.0], [0.0]]), np.array([[1.0], [0.0]])]
    value, _ = state_exclusion(states, primal_dual="primal")
    assert value > 1e-6


def test_two_state_exclusion_closed_form_matches_sdp():
    """The n=2 min-error exclusion fast path matches the anti-Helstrom formula, pure and mixed."""
    e_0, e_1 = standard_basis(2)
    cases = [
        ([e_0, (e_0 + e_1) / np.sqrt(2)], [0.5, 0.5]),
        ([e_0, (e_0 + e_1) / np.sqrt(2)], [0.7, 0.3]),
        ([to_density_matrix(e_0), to_density_matrix((e_0 + e_1) / np.sqrt(2))], [0.4, 0.6]),
    ]
    for vectors, probs in cases:
        dms = [to_density_matrix(v) for v in vectors]
        delta = probs[0] * dms[0] - probs[1] * dms[1]
        anti_helstrom = 0.5 * (probs[0] + probs[1] - np.sum(np.abs(np.linalg.eigvalsh(delta))))
        val, measurements = state_exclusion(vectors, probs=probs, strategy="min_error")
        assert abs(val - anti_helstrom) <= 1e-8
        assert np.allclose(sum(measurements), np.eye(2), atol=1e-9)
        for m in measurements:
            assert np.min(np.linalg.eigvalsh(m)) >= -1e-9


def test_two_state_exclusion_closed_form_independent_of_primal_dual():
    """The closed form is returned for both primal and dual requests, with the same value."""
    e_0, e_1 = standard_basis(2)
    vectors = [e_0, (e_0 + e_1) / np.sqrt(2)]
    val_primal, _ = state_exclusion(vectors, primal_dual="primal")
    val_dual, _ = state_exclusion(vectors, primal_dual="dual")
    assert abs(val_primal - val_dual) <= 1e-9


def test_two_state_exclusion_orthogonal_is_perfect():
    """Orthogonal states can be excluded with zero error."""
    e_0, e_1 = standard_basis(2)
    val, _ = state_exclusion([e_0, e_1], probs=[0.5, 0.5], strategy="min_error")
    assert abs(val) <= 1e-9


def test_state_exclusion_unambiguous_primal_default_tolerance():
    """Unambiguous primal exclusion solves [|0>, |+>] with default cvxopt tolerance."""
    vectors = [np.array([[1.0], [0.0]]), np.array([[1.0], [1.0]]) / np.sqrt(2)]
    val, measurements = state_exclusion(vectors, strategy="unambiguous", primal_dual="primal")
    assert val == pytest.approx(1 / np.sqrt(2), abs=1e-6)
    assert len(measurements) == 3
    assert np.allclose(sum(measurements), np.eye(2), atol=1e-6)
    for meas, vec in zip(measurements[:2], vectors):
        assert np.allclose(np.asarray(meas) @ to_density_matrix(vec), 0, atol=1e-6)
    for meas in measurements:
        assert np.min(np.linalg.eigvalsh(np.asarray(meas))) >= -1e-7


def test_state_exclusion_unambiguous_primal_full_rank_states():
    """Full-rank states yield inconclusive POVM only and exclusion error 1."""
    states = [0.5 * np.eye(2), 0.5 * np.eye(2)]
    val, measurements = state_exclusion(states, strategy="unambiguous", primal_dual="primal")
    assert val == pytest.approx(1.0, abs=1e-6)
    assert len(measurements) == 3
    assert np.allclose(measurements[0], np.zeros((2, 2)), atol=1e-8)
    assert np.allclose(measurements[1], np.zeros((2, 2)), atol=1e-8)
    assert np.allclose(measurements[2], np.eye(2), atol=1e-8)


def test_state_exclusion_unambiguous_primal_kernel_dim_at_least_two():
    """Unambiguous primal exclusion handles kernel subspaces of dimension >= 2 and matches dual."""
    rng = np.random.default_rng(3)
    states = [v / np.linalg.norm(v) for v in rng.normal(size=(4, 3, 1))]
    primal_val, measurements = state_exclusion(states, strategy="unambiguous", primal_dual="primal")
    dual_val, _ = state_exclusion(states, strategy="unambiguous", primal_dual="dual")
    assert primal_val == pytest.approx(dual_val, abs=1e-5)
    assert len(measurements) == len(states) + 1
    assert hasattr(measurements[0], "value")
    assert hasattr(measurements[-1], "value")
    assert np.allclose(sum(measurements), np.eye(3), atol=1e-6)
    for meas, state in zip(measurements[:-1], states):
        assert np.allclose(np.asarray(meas) @ to_density_matrix(state), 0, atol=1e-6)
    for meas in measurements:
        assert np.min(np.linalg.eigvalsh(np.asarray(meas))) >= -1e-7


def test_state_exclusion_unambiguous_primal_mixed_full_rank_and_subspace():
    """Mix of full-rank state and rank-deficient state preserves picos expressions and orthogonality."""
    states = [0.5 * np.eye(2), to_density_matrix(np.array([[1.0], [0.0]]))]
    val, measurements = state_exclusion(states, strategy="unambiguous", primal_dual="primal")
    dual_val, _ = state_exclusion(states, strategy="unambiguous", primal_dual="dual")
    assert val == pytest.approx(dual_val, abs=1e-6)
    assert np.allclose(measurements[0], np.zeros((2, 2)), atol=1e-8)
    assert np.allclose(sum(measurements), np.eye(2), atol=1e-6)


@pytest.mark.parametrize("primal_dual", ["primal", "dual"])
@pytest.mark.parametrize("kwargs", [{}, {"measurement": "ppt", "subsystems": [0], "dimensions": [2, 2]}])
def test_min_error_operators_attain_value_for_complex_states(primal_dual, kwargs):
    """The returned operators attain the reported value when the states are complex."""
    states = [random_state_vector(4, seed=seed) for seed in range(5)]
    value, measurements = state_exclusion(states, primal_dual=primal_dual, **kwargs)
    attained = sum(np.trace(np.array(m) @ to_density_matrix(s)).real for m, s in zip(measurements, states)) / 5
    np.testing.assert_allclose(attained, value, atol=1e-5)


def test_single_state_min_error_primal():
    """A single state is excluded with probability equal to its prior weight."""
    state = np.array([[1.0], [0.0]])

    value, measurements = state_exclusion(
        [state],
        probs=[0.7],
        strategy="min_error",
        primal_dual="primal",
    )

    assert value == pytest.approx(0.7, abs=1e-7)
    assert len(measurements) == 1
    assert np.allclose(measurements[0], np.eye(2), atol=1e-7)


@pytest.mark.parametrize("function", [state_distinguishability, state_exclusion])
@pytest.mark.parametrize("kwargs", [{}, {"measurement": "ppt", "subsystems": [0], "dimensions": [2, 2]}])
def test_single_state_operator_is_array(function, kwargs):
    """A single state needs no solver, and its operator is a NumPy array."""
    _, measurements = function([bell(0)], primal_dual="primal", **kwargs)
    assert isinstance(measurements[0], np.ndarray)
    np.testing.assert_allclose(measurements[0], np.eye(4))


def test_unambiguous_full_rank_operators_are_arrays():
    """States without a kernel can only give the inconclusive outcome, which needs no solver."""
    value, measurements = state_exclusion([np.eye(2) / 2] * 2, strategy="unambiguous", primal_dual="primal")
    assert value == pytest.approx(1)
    assert all(isinstance(mat, np.ndarray) for mat in measurements)
    np.testing.assert_allclose(measurements, [np.zeros((2, 2))] * 2 + [np.eye(2)])


@pytest.mark.parametrize("dtype", [np.float32, np.complex64])
@pytest.mark.parametrize("primal_dual", ["primal", "dual"])
@pytest.mark.parametrize("strategy", ["min_error", "unambiguous"])
@pytest.mark.parametrize("func", [state_distinguishability, state_exclusion])
def test_single_precision_states(func, strategy, primal_dual, dtype):
    """Single-precision states give the same value as double-precision ones."""
    angles = [0.0, 0.7, 1.9]
    states = [np.array([1.0, np.cos(a), np.sin(a)]) / np.sqrt(2) for a in angles]
    expected, _ = func(states, strategy=strategy, primal_dual=primal_dual)
    value, _ = func([state.astype(dtype) for state in states], strategy=strategy, primal_dual=primal_dual)
    assert expected > 1e-3
    np.testing.assert_allclose(value, expected, atol=1e-5)
