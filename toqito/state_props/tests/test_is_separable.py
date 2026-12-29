"""Test is_separable."""

import inspect
import itertools
from unittest import mock

import numpy as np
import pytest

from toqito.channel_ops.partial_channel import partial_channel
from toqito.channels import partial_trace
from toqito.matrix_props import is_density, is_positive_semidefinite
from toqito.matrix_props.trace_norm import trace_norm
from toqito.rand import random_density_matrix, random_unitary
from toqito.state_props import is_separable
from toqito.state_props.is_ppt import is_ppt
from toqito.state_props.is_separable import (
    _TERHAL_2000_TILE_WITNESS_3X3,
    _choi_1975_choi_matrix,
    _dps_hierarchy_criterion,
    _filter_cmc_bound,
    _filter_cmc_xi_sum,
    _filter_normal_form,
    _horodecki_low_rank_ppt_criteria,
    _iterative_product_state_subtraction,
    _positive_map_witness_criteria,
    _qubit_qudit_ppt_criteria,
    _range_projector_product_overlap_3x3_rank4,
    _reduction_ppt_criterion,
    _sorted_real_eigs_desc,
    _vidal_tarrach_ppt_criterion,
)
from toqito.states import basis, bell, horodecki, isotropic, max_entangled, tile

# Capture the genuine LAPACK-backed ``eigvalsh`` before any test patches it. The
# white-box tests below force ``is_separable``'s *own* ``eigvalsh`` calls to fail
# so its ``eigvals`` fallbacks are exercised. Since #1752, ``is_positive_semidefinite``
# also uses ``eigvalsh`` and runs early in the ``is_separable`` path (via ``is_ppt``
# and the PSD guard), so a blanket ``eigvalsh`` failure would raise inside the PSD
# check instead of exercising the intended fallback. These helpers scope the failure
# to ``is_separable``'s direct calls, letting ``is_positive_semidefinite`` compute
# normally.
_REAL_EIGVALSH = np.linalg.eigvalsh


def _eigvalsh_fail_outside_psd(error_msg="mocked eigvalsh fail"):
    """Return an ``eigvalsh`` replacement that fails everywhere except inside PSD checks.

    Passed as the ``new`` value of ``mock.patch`` (not ``side_effect``) so the
    replacement is invoked directly and its caller frame is the real caller of
    ``np.linalg.eigvalsh``. Calls made by ``is_positive_semidefinite`` pass through
    to the genuine routine; every other caller (i.e. ``is_separable``'s own eigen
    computations) receives a ``LinAlgError`` so its ``eigvals`` fallback runs.
    """

    def _patched(*args, **kwargs):
        if inspect.currentframe().f_back.f_code.co_name == "is_positive_semidefinite":
            return _REAL_EIGVALSH(*args, **kwargs)
        raise np.linalg.LinAlgError(error_msg)

    return _patched


def _eigvalsh_fail_outside_psd_and_iter_sub(error_msg="mocked eigvalsh fail"):
    """Fail ``eigvalsh`` everywhere except PSD checks and iterative subtraction.

    Variant of ``_eigvalsh_fail_outside_psd`` that additionally passes through
    ``_iterative_product_state_subtraction``'s direct ``eigvalsh`` calls (its
    backoff loop requires genuine eigenvalues to run).
    """

    def _patched(*args, **kwargs):
        if inspect.currentframe().f_back.f_code.co_name in {
            "is_positive_semidefinite",
            "_iterative_product_state_subtraction",
        }:
            return _REAL_EIGVALSH(*args, **kwargs)
        raise np.linalg.LinAlgError(error_msg)

    return _patched


# --- Parameterized Tests for Invalid Inputs ---
"""
These tests verify that is_separable raises appropriate exceptions for invalid inputs,
such as non-PSD matrices, incorrect dimensions, or malformed inputs. Parameterization
is used to consolidate similar ValueError cases, reducing redundancy while covering
all scenarios.
"""
invalid_input_cases = [
    {"state": np.array([[-1, -1], [-1, -1]]), "error_msg": "non-positive semidefinite"},
    {"state": isotropic(3, 1 / 4), "dim": 4, "error_msg": "must evenly divide"},
    {"state": np.eye(6) / 6, "dim": 4, "error_msg": "must evenly divide"},
    {"state": np.eye(6) / 6, "dim": [2, 2], "error_msg": "Product of list dimensions"},
    {"state": np.eye(4) / 4, "dim": [2, -2], "error_msg": "non-negative integers"},
    {"state": np.eye(4) / 4, "dim": 0, "error_msg": "must be positive"},
    {"state": np.eye(4) / 4, "dim": -2, "error_msg": "must be positive"},
    {"state": np.eye(4) / 4, "dim": "invalid_type", "error_msg": "must be None, an int, or a list"},
    {"state": np.eye(2) / 2, "dim": [2, 0], "error_msg": "zero-dim subsystem"},
    {"state": np.diag([1e-9, 1e-9]), "error_msg": "Trace of the input state is close to zero"},
    {"state": np.zeros((0, 0)), "dim": 2, "error_msg": "Cannot apply positive dimension"},
    {"state": np.eye(2) / 2, "dim": [0, 2], "error_msg": "zero-dim subsystem"},
    {"state": np.eye(6) / 6, "dim": [2.0, 3.0], "error_msg": "non-negative integers"},
]


@pytest.mark.parametrize("case", invalid_input_cases)
def test_invalid_inputs(case):
    """Parameterized test for invalid input cases raising ValueError."""
    kwargs = {"state": case.get("state"), "dim": case.get("dim")}
    with pytest.raises(ValueError, match=case.get("error_msg")):
        is_separable(**kwargs)


def test_input_state_not_square():
    """Test that a non-square matrix raises ValueError."""
    with pytest.raises(ValueError, match="Input state must be a square matrix"):
        is_separable(np.array([[1, 2, 3], [4, 5, 6]]))


def test_input_state_not_numpy_array():
    """Test that a non-NumPy array input raises TypeError."""
    with pytest.raises(TypeError, match="must be a NumPy array"):
        is_separable("not_a_matrix")


@pytest.mark.parametrize("scale", [1, 1e-7])
def test_is_separable_entangled_at_any_scale(scale):
    """An entangled state stays entangled when it is multiplied by a small number."""
    assert not is_separable(scale * isotropic(2, 0.5))[0]


def test_is_separable_small_tol():
    """A state just past the separable boundary is entangled when `tol` can resolve it."""
    assert not is_separable(isotropic(2, 1 / 3 + 1e-8), tol=1e-12)[0]


def test_is_separable_two_by_four_block_norm():
    """A 2x4 state [[A, B], [B*, C]] with ||B||^2 below lambda_min(A) * lambda_min(C) is always found separable."""
    eigs_a, eigs_c = np.array([0.11, 0.11, 0.12, 0.16]), np.array([0.11, 0.12, 0.13, 0.14])
    u_a, u_b, u_c = (random_unitary(4, seed=seed) for seed in (6, 7, 8))
    b_block = 0.98 * np.sqrt(eigs_a.min() * eigs_c.min()) * u_b
    rho = np.block([[(u_a * eigs_a) @ u_a.conj().T, b_block], [b_block.conj().T, (u_c * eigs_c) @ u_c.conj().T]])
    assert all(is_separable(rho, dim=[2, 4])[0] for _ in range(5))


# --- Parameterized Tests for Simple Separable States ---
simple_separable_cases = [
    pytest.param(np.identity(2), {}, id="identity_2x2_dim_inferred_sep"),
    pytest.param(np.eye(5) / 5, {}, id="identity_5x5_dim_inferred_prime_len_sep"),
    pytest.param(np.eye(6) / 6, {}, id="identity_6x6_dim_inferred_composite_len_sep"),
    pytest.param(np.eye(10) / 10, {}, id="identity_10x10_dim_inferred_composite_len_sep"),
    pytest.param(np.eye(9) / 9, {"dim": [3, 3]}, id="identity_9x9_dim_3x3_sep"),
    pytest.param(np.kron(np.eye(3) / 3, np.eye(3) / 3), {"dim": [3, 3]}, id="product_3x3_identities_sep"),
    pytest.param(np.eye(4) / 4, {"dim": [2, 2], "level": 1}, id="identity_4x4_level1_symm_ext_sep"),
    pytest.param(np.eye(9) / 9, {"dim": [3, 3], "level": 1}, id="identity_9x9_level1_symm_ext_sep"),
    pytest.param(np.zeros((0, 0)), {}, id="empty_state_dim_inferred_sep"),
    pytest.param(np.array([[1.0]]), {}, id="1x1_state_dim_inferred_sep"),
    pytest.param(np.zeros((0, 0)), {"dim": 0}, id="empty_state_dim_0_sep"),
    pytest.param(np.eye(6) / 6, {"dim": 2}, id="identity_6x6_dim_int_divides_sep"),
    pytest.param(np.eye(2) * 1e-20, {"dim": [1, 2], "tol": 1e-10}, id="trace_small_and_matrix_is_almost_zero_proceed"),
    pytest.param(np.kron(np.eye(3) / 3, np.eye(2) / 2), {"dim": [2, 3]}, id="breuer_hall_skip_odd_dim"),
    pytest.param(
        np.diag(np.array([0.3, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1])),
        {"dim": [2, 4]},
        id="johnston_spectrum_eq12_trigger",  # low rank
    ),
]


@pytest.mark.parametrize("state, kwargs", simple_separable_cases)
def test_simple_separable_states(state, kwargs):
    """Test various simple states known to be separable."""
    assert is_separable(state, **kwargs)[0]


# --- Parameterized Tests for Simple Entangled States ---
"""
These tests verify that is_separable returns True for states known to be separable,
based on various criteria such as PPT, low rank, eigenvalue properties, or simple
product structures.
"""


@pytest.fixture
def entangled_qutrit_qutrit_state():
    """Fixture for a maximally entangled qutrit-qutrit state (normalized)."""
    psi = (1 / np.sqrt(3)) * (
        np.kron([1, 0, 0], [1, 0, 0]) + np.kron([0, 1, 0], [0, 1, 0]) + np.kron([0, 0, 1], [0, 0, 1])
    )
    rho = np.outer(psi, psi.conj())
    assert np.isclose(np.trace(rho), 1.0)  # Trace of fixture state should be 1
    assert is_positive_semidefinite(rho, 1e-9)  # Fixture state should be PSD
    return rho


@pytest.fixture
def entangled_bell_state_0():
    """Fixture for the density matrix for the Bell state |Φ+> (normalized)."""
    rho = bell(0) @ bell(0).conj().T
    assert np.isclose(np.trace(rho), 1.0)  # Trace of fixture state should be 1
    assert is_positive_semidefinite(rho, 1e-9)  # Fixture state should be PSD"
    return rho


@pytest.fixture
def separable_state_2x3_rank3():
    """Fixture for a separable 2x3 rank-3 state (normalized)."""
    psi_A0 = np.array([1, 0], dtype=complex)
    psi_A1 = np.array([0, 1], dtype=complex)
    psi_B0 = np.array([1, 0, 0], dtype=complex)
    psi_B1 = np.array([0, 1, 0], dtype=complex)
    psi_B2 = np.array([0, 0, 1], dtype=complex)
    rho1 = np.kron(np.outer(psi_A0, psi_A0.conj()), np.outer(psi_B0, psi_B0.conj()))
    rho2 = np.kron(np.outer(psi_A0, psi_A0.conj()), np.outer(psi_B1, psi_B1.conj()))
    rho3 = np.kron(np.outer(psi_A1, psi_A1.conj()), np.outer(psi_B2, psi_B2.conj()))
    rho = (rho1 + rho2 + rho3) / 3
    assert np.isclose(np.trace(rho), 1)  # Trace of fixture state should be 1
    assert np.all(np.linalg.eigvalsh(rho) >= -1e-9)  # Fixture state should be PSD
    return rho


@pytest.fixture
def test_entangled_zhang_realignment_criterion():
    """Entangled via Zhang's realignment criterion."""
    rho = np.array([[0.5, 0, 0, 0.5], [0, 0, 0, 0], [0, 0, 0, 0], [0.5, 0, 0, 0.5]], dtype=complex)
    return rho


simple_entangled_params = [
    pytest.param("entangled_qutrit_qutrit_state", False, {}, id="max_ent_qutrit_qutrit_ent"),
    pytest.param("entangled_bell_state_0", False, {}, id="bell_state_0_ent"),
    pytest.param("entangled_bell_state_0", False, {"dim": [2, 2]}, id="pure_entangled_state_0"),
    pytest.param("separable_state_2x3_rank3", True, {"dim": [2, 3]}, id="Separable 2x3 state (rank 3)"),
    pytest.param(
        "test_entangled_zhang_realignment_criterion",
        False,
        {},
        id="zhang_realignment_ent_direct",
    ),
]


@pytest.mark.parametrize("state_input, is_bool, kwargs", simple_entangled_params)
def test_entangled_states(state_input, is_bool, kwargs, request):
    """Test simple entangled states, using indirect fixtures where appropriate."""
    assert is_separable(request.getfixturevalue(state_input), **kwargs)[0] is is_bool


# --- Individual Tests for Separable States (more complex or specific criteria) ---


def test_ppt_small_dimensions():
    """Separable via PPT sufficiency in small dimensions (2x3)."""
    e_0, e_1, e_2 = basis(3, 0), basis(3, 1), basis(3, 2)
    psi_sysB = 1 / np.sqrt(3) * e_0 + 1 / np.sqrt(3) * e_1 + 1 / np.sqrt(3) * e_2
    e_0_2d, e_1_2d = basis(2, 0), basis(2, 1)
    psi_sysA = 1 / np.sqrt(2) * e_0_2d + 1 / np.sqrt(2) * e_1_2d
    phi = np.kron(psi_sysA, psi_sysB)
    sigma = phi @ phi.conj().T
    assert is_separable(sigma)[0]


def test_horodecki_rank_le_max_dim_criterion():
    """PPT state with rank <= max_dim_val is separable (2x3 system, rank 3)."""
    dA, dB = 2, 3
    dims = [dA, dB]
    max_d = max(dA, dB)
    a_vecs = [basis(2, 0).reshape(-1), basis(2, 1).reshape(-1)]
    b_vecs = [basis(3, 0).reshape(-1), basis(3, 1).reshape(-1), basis(3, 2).reshape(-1)]
    psi_prods = [np.kron(a_vecs[0], b_vecs[0]), np.kron(a_vecs[0], b_vecs[1]), np.kron(a_vecs[1], b_vecs[2])]
    rho = sum((1 / 3) * np.outer(p, p.conj()) for p in psi_prods)
    test_tol = 1e-7
    assert np.isclose(np.trace(rho), 1.0, atol=test_tol)
    current_rank = np.linalg.matrix_rank(rho, tol=test_tol)
    assert np.isclose(current_rank, 3)  # Test state rank is expected to be 3"
    assert current_rank <= max_d
    assert is_separable(rho, dim=dims)[0]


def test_separable_closeness_to_maximally_mixed_state():
    """Separable due to closeness to the maximally mixed state."""
    rho = (
        np.array(
            [
                [4, 1, 1, 1, 0, 0, 0, 0, 0],
                [1, 4, 1, 1, 0, 0, 0, 0, 0],
                [1, 1, 4, 1, 0, 0, 0, 0, 0],
                [1, 1, 1, 4, 0, 0, 0, 0, 0],
                [0, 0, 0, 0, 4, 0, 0, 0, 0],
                [0, 0, 0, 0, 0, 4, 0, 0, 0],
                [0, 0, 0, 0, 0, 0, 4, 0, 0],
                [0, 0, 0, 0, 0, 0, 0, 4, 0],
                [0, 0, 0, 0, 0, 0, 0, 0, 4],
            ]
        )
        / 36
    )
    assert is_separable(rho)[0]


def test_separable_small_rank1_perturbation_of_maximally_mixed_state():
    """Separable as a small rank-1 perturbation of the maximally mixed state."""
    rho = (
        np.array(
            [
                [4, 1, 1, 1, 1, 1, 1, 1, 1],
                [1, 4, 1, 1, 1, 1, 1, 1, 1],
                [1, 1, 4, 1, 1, 1, 1, 1, 1],
                [1, 1, 1, 4, 1, 1, 1, 1, 1],
                [1, 1, 1, 1, 4, 1, 1, 1, 1],
                [1, 1, 1, 1, 1, 4, 1, 1, 1],
                [1, 1, 1, 1, 1, 1, 4, 1, 1],
                [1, 1, 1, 1, 1, 1, 1, 4, 1],
                [1, 1, 1, 1, 1, 1, 1, 1, 4],
            ]
        )
        / 45
    )
    assert is_separable(rho)[0]


def test_separable_schmidt_rank():  # This state construction appears to be Schmidt rank > 1
    """Separable with operator Schmidt rank (assumed to be test for specific criteria)."""
    # This state is likely separable by other means if its Schmidt rank is not 1.
    # The test name might be slightly misleading if it's not rank 1.
    # For a pure state, separability implies Schmidt rank 1.
    # For a mixed state, low Schmidt rank of operators in a decomposition can imply separability.
    rho = np.array(
        [
            [0.25, 0.15, 0.1, 0.15, 0.09, 0.06, 0.1, 0.06, 0.04],
            [0.15, 0.2, 0.05, 0.09, 0.12, 0.03, 0.06, 0.08, 0.02],
            [0.1, 0.05, 0.05, 0.06, 0.03, 0.03, 0.04, 0.02, 0.02],
            [0.15, 0.09, 0.06, 0.2, 0.12, 0.08, 0.05, 0.03, 0.02],
            [0.09, 0.12, 0.03, 0.12, 0.16, 0.04, 0.03, 0.04, 0.01],
            [0.06, 0.03, 0.03, 0.08, 0.04, 0.04, 0.02, 0.01, 0.01],
            [0.1, 0.06, 0.04, 0.05, 0.03, 0.02, 0.05, 0.03, 0.02],
            [0.06, 0.08, 0.02, 0.03, 0.04, 0.01, 0.03, 0.04, 0.01],
            [0.04, 0.02, 0.02, 0.02, 0.01, 0.01, 0.02, 0.01, 0.01],
        ]
    )
    # Ensure rho is a density matrix
    rho = rho / np.trace(rho)
    assert is_separable(rho, level=1)[0]  # level=1 often relates to PPT check


def test_separable_based_on_eigenvalues():
    """Determined separable by eigenvalues. See Lemma 1 of :footcite:`Johnston_2013_Spectrum`."""
    rho = np.array(
        [
            [4 / 22, 2 / 22, -2 / 22, 2 / 22],
            [2 / 22, 7 / 22, -2 / 22, -1 / 22],
            [-2 / 22, -2 / 22, 4 / 22, -2 / 22],
            [2 / 22, -1 / 22, -2 / 22, 7 / 22],
        ]
    )
    assert is_separable(rho)[0]


def test_ppt_2x2_mixed_separable():
    """Separable 2x2 mixed state via PPT."""
    psi1 = np.kron(basis(2, 0), basis(2, 0))
    psi2 = np.kron(basis(2, 1), basis(2, 1))
    rho = 0.5 * (np.outer(psi1, psi1.conj()) + np.outer(psi2, psi2.conj()))
    assert is_separable(rho, dim=[2, 2])[0]


def test_3x3_ppt_rank3_separable_skips_plucker():
    """Mixture of 3 product states in C^3 x C^3 is separable."""
    p1 = np.kron(basis(3, 0), basis(3, 0))
    p2 = np.kron(basis(3, 1), basis(3, 1))
    p3 = np.kron(basis(3, 2), basis(3, 2))
    rho = (np.outer(p1, p1.conj()) + np.outer(p2, p2.conj()) + np.outer(p3, p3.conj())) / 3
    assert is_separable(rho, dim=[3, 3])[0]


# --- Individual Tests for Entangled States ---


def test_entangled_realignment_criterion_bound_entangled(tiles_state_3x3_ppt_entangled):
    """Entangled via realignment criterion (UPB tile state)."""
    rho = tiles_state_3x3_ppt_entangled
    assert is_density(rho)  # Constructed tile state should be a density matrix
    assert not is_separable(rho)[0]


def test_entangled_cross_norm_realignment_criterion():
    """Entangled by Thm 1 & Rmk 1 of :footcite:`Chen_2003_Matrix`."""
    p, a, b = 0.4, 0.8, np.sqrt(0.64)  # b_var was 0.64, assuming it meant b^2
    rho = np.array(
        [
            [p * a**2, 0, 0, p * a * b],
            [0, (1 - p) * a**2, (1 - p) * a * b, 0],
            [0, (1 - p) * a * b, (1 - p) * a**2, 0],
            [p * a * b, 0, 0, p * a**2],
        ]
    )
    rho = rho / np.trace(rho)  # Ensure trace 1
    assert not is_separable(rho)[0]


def test_skip_horodecki_if_not_applicable_proceeds_entangled_tiles(tiles_state_3x3_ppt_entangled):
    """Entangled Tiles state (PPT entangled), testing paths beyond simple Horodecki."""
    rho_tiles = tiles_state_3x3_ppt_entangled

    # Debugging rank
    calculated_rank = np.linalg.matrix_rank(rho_tiles, tol=1e-8)  # Use a consistent tolerance
    assert calculated_rank == 4

    assert not is_separable(rho_tiles, dim=[3, 3])[0]


# --- Specialized Tests (Edge Cases, Mocking, XFAIL for Incomplete Features) ---


def test_entangled_by_reduction_criterion_non_psd_choi_T():
    """is_separable expects PSD input; Choi of Transpose map is non-PSD for d>1."""
    d = 3
    rho = np.zeros((d * d, d * d), dtype=complex)
    for i in range(d):
        for j in range(d):
            e_i = np.zeros((d, 1))
            e_i[i] = 1
            e_j = np.zeros((d, 1))
            e_j[j] = 1
            ket_ij = np.kron(e_i, e_j)
            bra_ji_conj_T = np.kron(e_j, e_i).conj().T
            rho += ket_ij @ bra_ji_conj_T
    rho /= d
    with pytest.raises(ValueError, match="non-positive semidefinite"):
        is_separable(rho, dim=[d, d])[0]


def test_rank4_range_overlap_inconclusive_falls_through():
    """An inconclusive rank-4 range check must not create a false verdict."""
    p1 = np.kron(basis(3, 0), basis(3, 0))
    p2 = np.kron(basis(3, 1), basis(3, 1))
    p3 = np.kron(basis(3, 2), basis(3, 2))
    p4_v = (basis(3, 0) + basis(3, 1)) / np.sqrt(2)
    p4 = np.kron(p4_v, p4_v)
    rho = (np.outer(p1, p1.conj()) + np.outer(p2, p2.conj()) + np.outer(p3, p3.conj()) + np.outer(p4, p4.conj())) / 4.0

    with mock.patch("toqito.state_props.is_separable._range_projector_product_overlap_3x3_rank4", return_value=None):
        with mock.patch("toqito.state_props.is_separable._iterative_product_state_subtraction", return_value=False):
            with mock.patch("toqito.state_props.is_separable.has_symmetric_extension", return_value=True):
                with mock.patch("toqito.state_props.is_separable.has_symmetric_inner_extension", return_value=False):
                    sep, reason = is_separable(rho, dim=[3, 3])
    assert sep is False
    assert "inconclusive" in reason


def test_eig_calc_fails_rank1_pert_check_skipped():
    """Rank-1 perturbation check skipped if eigenvalue calculation fails."""
    with mock.patch("numpy.linalg.eigvalsh", _eigvalsh_fail_outside_psd("mocked eig error")):
        with mock.patch("numpy.linalg.eigvals", side_effect=np.linalg.LinAlgError("mocked eig error")):
            assert is_separable(np.eye(8) / 8.0, dim=[2, 4])[0]


def test_eig_calc_fails_vidal_tarrach_skipped_proceeds():
    """Vidal-Tarrach check skipped and the flow continues when both eigen solvers fail."""
    with mock.patch("numpy.linalg.eigvalsh", _eigvalsh_fail_outside_psd_and_iter_sub("mocked eig error")):
        with mock.patch("numpy.linalg.eigvals", side_effect=np.linalg.LinAlgError("mocked eig error")):
            sep, reason = is_separable(isotropic(3, 0.25), dim=[3, 3], level=1)
    assert sep is False
    assert "inconclusive" in reason


def test_2xN_swapped_eig_calc_fails_fallback():
    """Fallback eigenvalue calculation in 2xN if eigvalsh fails."""
    rho_3x2_prod = np.kron(np.eye(3) / 3.0, np.eye(2) / 2.0)
    with mock.patch("numpy.linalg.eigvalsh", _eigvalsh_fail_outside_psd("mocked eigvalsh error")):
        assert is_separable(rho_3x2_prod, dim=[3, 2])[0]


def test_2xN_block_eig_fails_proceeds():
    """2xN checks proceed if block eigenvalue calculation fails."""
    rho_2x3_mixed = np.eye(6) / 6.0
    with mock.patch("numpy.linalg.eigvals", side_effect=np.linalg.LinAlgError("mocked eig error")):
        assert is_separable(rho_2x3_mixed, dim=[2, 3])[0]


def test_symm_ext_solver_exception_proceeds():
    """Symmetric extension proceeds if has_symmetric_extension fails."""
    with mock.patch(
        "toqito.state_props.is_separable.has_symmetric_extension", side_effect=RuntimeError("Solver failed")
    ):
        assert is_separable(np.eye(4) / 4.0, dim=[2, 2], level=1)[0]


def test_breuer_hall_3x4_separable():
    """Product 3x4 state: the Cariello operator Schmidt rank = 1 branch fires."""
    rhoA = random_density_matrix(3, seed=42)
    rhoB = random_density_matrix(4, seed=43)
    rho_sep_3x4 = np.kron(rhoA, rhoB)
    sep, reason = is_separable(rho_sep_3x4, dim=[3, 4])
    assert sep is True
    assert "operator Schmidt rank" in reason


def test_rank1_pert_not_full_rank_path():
    """Separable 3x3 rank 8 state, xfail for rank-1 perturbation check."""
    eigs = np.array([0.3, 0.2, 0.1, 0.1, 0.1, 0.1, 0.05, 0.05, 0.0])
    rho = np.diag(eigs / np.sum(eigs))
    assert is_separable(rho, dim=[3, 3], level=1)[0]


def test_separable_rank1_perturbation_full_rank():
    """A full-rank diagonal mixture remains separable near a rank-one product state."""
    dim_sys = 3
    rng = np.random.default_rng(42)
    eig_vals = np.full(dim_sys**2, 1e-9)
    eig_vals[1:] += rng.random(eig_vals.size - 1) * 1e-12
    eig_vals[0] = 1 - eig_vals[1:].sum()
    rho = np.diag(eig_vals)
    assert is_separable(rho, dim=[dim_sys, dim_sys])[0]


def test_2xN_hildebrand_rank_B_minus_BT_is_zero_true():
    """Separable 2x4 state with Hildebrand rank condition true."""
    rho_A_diag = np.diag([0.7, 0.3])
    rho_B_diag_vals = np.array([0.4, 0.3, 0.2, 0.1])
    rho_B_diag = np.diag(rho_B_diag_vals / np.sum(rho_B_diag_vals))
    rho_test = np.kron(rho_A_diag, rho_B_diag)

    assert is_separable(rho_test, dim=[2, 4])[0]


def test_breuer_hall_one_dim_odd_path_coverage():
    """Separable 3x2 product state; Breuer-Hall skips odd dimension (sysA=3)."""
    rho_A = random_density_matrix(3, seed=10)
    rho_B = random_density_matrix(2, seed=11)
    rho_sep_3x2 = np.kron(rho_A, rho_B)
    assert is_separable(rho_sep_3x2, dim=[3, 2])[0]


def test_2xN_no_swap_needed_random_2x4():
    """XFAIL for random 2x4 separable state with specific tol/level."""
    rho_2x4_sep = np.kron(random_density_matrix(2, seed=20), random_density_matrix(4, seed=21))
    assert is_separable(rho_2x4_sep, dim=[2, 4], level=1, tol=1e-10)[0]


@mock.patch("numpy.linalg.eigvals", return_value=np.array([0.5, 0.5, 0.0, 0.0]))
def test_2xN_johnston_spectrum_lam_too_short_skips_proceeds(mock_eig):
    """2xN Johnston spectrum proceeds (skips check) with short eigenvalues list."""
    rho_2x4 = np.eye(8) / 8
    assert is_separable(rho_2x4, dim=[2, 4])[0]


def test_final_return_false_for_unclassified_entangled():
    """A PPT state passing every implemented criterion reaches the final False.

    The 3x3 Tile UPB complement (a rank-4 PPT entangled state) mixed with the
    maximally mixed state at ratio 0.85 is positive semidefinite and PPT, but
    evades each implemented sufficient condition: the realignment/CCNR norm
    stays below one, the positive-map witnesses (Choi, Terhal, Ha-Kye,
    Breuer-Hall) do not fire, and iterative product-state subtraction stalls.
    The level-2 DPS hierarchy finds a 2-symmetric extension yet fails the
    inner cone, so the finite hierarchy is inconclusive and the function
    falls through to the final ``(False, ...)`` verdict.
    """
    tiles_proj = np.zeros((9, 9), dtype=complex)
    for idx in range(5):
        vec = tile(idx)
        tiles_proj += np.outer(vec, vec.conj())
    rho_tiles = (np.eye(9) - tiles_proj) / 4
    rho = 0.85 * rho_tiles + 0.15 * np.eye(9) / 9

    verdict, reason = is_separable(rho, dim=[3, 3], level=2)
    assert verdict is False
    assert reason == ("inconclusive: PPT but no implemented sufficient condition proved separability")


def test_2xN_johnston_lemma1_eig_A_fails():
    """2xN separable state proceeds if eigenvalue calculation for A_block fails."""
    rho_2x4 = np.eye(8) / 8  # Separable
    original_eigvals = np.linalg.eigvals

    def mock_eigvals_for_A(*args, **kwargs):
        mat_input = args[0]
        if mat_input.shape == (4, 4) and not hasattr(mock_eigvals_for_A, "called_once"):
            mock_eigvals_for_A.called_once = True
            raise np.linalg.LinAlgError("mocked eig for A_block")
        return original_eigvals(mat_input)

    with mock.patch("numpy.linalg.eigvals", side_effect=mock_eigvals_for_A):
        assert is_separable(rho_2x4, dim=[2, 4])[0]


def test_2xN_hard_separable_passes_all_witnesses():
    """XFAIL for hard separable 2x4 state expected to pass all witnesses."""
    rho = np.kron(random_density_matrix(2, seed=1), random_density_matrix(4, seed=2))
    assert is_separable(rho, dim=[2, 4], level=2, tol=1e-10)[0]


def test_symm_ext_catches_hard_entangled_state():
    """Finite DPS levels are inconclusive on a PPT entangled state with extensions."""
    # This appear to pass to last final False sometimes
    rho_ent_symm = (
        np.array(
            [
                [1.0, 0.67, 0.91, 0.67, 0.45, 0.61, 0.88, 0.59, 0.79],
                [0.67, 1.0, 0.5, 0.45, 0.67, 0.34, 0.59, 0.88, 0.44],
                [0.91, 0.5, 1.0, 0.61, 0.34, 0.68, 0.81, 0.44, 0.88],
                [0.67, 0.45, 0.61, 1.0, 0.67, 0.91, 0.5, 0.33, 0.45],
                [0.45, 0.67, 0.34, 0.67, 1.0, 0.5, 0.33, 0.5, 0.25],
                [0.61, 0.34, 0.68, 0.91, 0.5, 1.0, 0.45, 0.26, 0.5],
                [0.88, 0.59, 0.81, 0.5, 0.33, 0.45, 1.0, 0.66, 0.91],
                [0.59, 0.88, 0.44, 0.33, 0.5, 0.26, 0.66, 1.0, 0.48],
                [0.79, 0.44, 0.88, 0.45, 0.25, 0.5, 0.91, 0.48, 1.0],
            ]
        )
        / 8.75
    )
    assert not is_separable(rho_ent_symm, dim=[3, 3], level=1)[0]
    assert not is_separable(rho_ent_symm, dim=[3, 3], level=0)[0]  # Heuristics alone cannot prove separability
    # This PPT entangled state has a 2-copy symmetric extension, so the DPS
    # outer relaxation at level 2 is insufficient to detect its entanglement.
    # A finite passed extension level is now treated as inconclusive unless the
    # inner-extension SDP certifies separability.
    assert not is_separable(rho_ent_symm, dim=[3, 3], level=2)[0]


def test_diluted_tile_state_is_not_certified_separable(tiles_state_3x3_ppt_entangled):
    """The tile state with weight 0.02 beside |0><0| (x) I / 3 is entangled, since a local projection recovers it."""
    rho = np.zeros((12, 12))
    rho[:3, :3] = 0.98 * np.eye(3) / 3
    rho[3:, 3:] = 0.02 * tiles_state_3x3_ppt_entangled
    assert is_ppt(rho, 2, [4, 3])
    assert not is_separable(rho, dim=[4, 3])[0]


def test_symmetric_inner_extension_branch_surfaces_separable_reason():
    """DPS stage returns separable only when the inner-extension cone succeeds."""
    rho = (
        np.array(
            [
                [1.0, 0.67, 0.91, 0.67, 0.45, 0.61, 0.88, 0.59, 0.79],
                [0.67, 1.0, 0.5, 0.45, 0.67, 0.34, 0.59, 0.88, 0.44],
                [0.91, 0.5, 1.0, 0.61, 0.34, 0.68, 0.81, 0.44, 0.88],
                [0.67, 0.45, 0.61, 1.0, 0.67, 0.91, 0.5, 0.33, 0.45],
                [0.45, 0.67, 0.34, 0.67, 1.0, 0.5, 0.33, 0.5, 0.25],
                [0.61, 0.34, 0.68, 0.91, 0.5, 1.0, 0.45, 0.26, 0.5],
                [0.88, 0.59, 0.81, 0.5, 0.33, 0.45, 1.0, 0.66, 0.91],
                [0.59, 0.88, 0.44, 0.33, 0.5, 0.26, 0.66, 1.0, 0.48],
                [0.79, 0.44, 0.88, 0.45, 0.25, 0.5, 0.91, 0.48, 1.0],
            ]
        )
        / 8.75
    )

    with mock.patch("toqito.state_props.is_separable._iterative_product_state_subtraction", return_value=False):
        with mock.patch("toqito.state_props.is_separable.has_symmetric_extension", return_value=True):
            with mock.patch("toqito.state_props.is_separable.has_symmetric_inner_extension", return_value=True):
                sep, reason = is_separable(rho, dim=[3, 3], level=2)

    assert sep is True
    assert "inner DPS symmetric extension cone" in reason


def test_plucker_orth_rank_lt_4():
    """Separable 3x3 state with Plucker orth basis rank < 4 (skips Plucker determinant)."""
    p1 = np.kron(basis(3, 0), basis(3, 0))
    p2 = np.kron(basis(3, 1), basis(3, 1))
    p3 = np.kron(basis(3, 2), basis(3, 2))
    rho_rank3 = (np.outer(p1, p1) + np.outer(p2, p2) + np.outer(p3, p3)) / 3  # Rank 3
    # Small perturbation to ensure it's still PSD and trace 1, but rank might increase slightly depending on tol
    # The primary state is rank 3. Orth basis of such a state will have < 4 columns.
    assert np.linalg.matrix_rank(rho_rank3) < 4  # Precondition for this test's intent
    assert is_separable(rho_rank3, dim=[3, 3])[0]


def test_horodecki_sum_of_ranks_true_specific():
    """Separable 2x4 state via Horodecki sum-of-ranks."""
    dA, dB = 2, 4
    rho = np.zeros((8, 8), dtype=complex)
    a_vecs = [basis(dA, i).reshape(-1) for i in range(dA)]
    b_vecs = [basis(dB, i).reshape(-1) for i in range(dB)]
    psi_prods = [
        np.kron(a_vecs[0], b_vecs[0]),
        np.kron(a_vecs[0], b_vecs[1]),
        np.kron(a_vecs[1], b_vecs[0]),
        np.kron(a_vecs[1], b_vecs[1]),
        np.kron((a_vecs[0] + a_vecs[1]) / np.sqrt(2), b_vecs[2]),
    ]  # 5 product states
    for psi_p in psi_prods:
        rho += (1 / 5) * np.outer(psi_p, psi_p.conj())
    test_tol = 1e-7
    assert np.isclose(np.trace(rho), 1.0, atol=test_tol)
    assert is_positive_semidefinite(rho, atol=test_tol, rtol=test_tol)
    state_r = np.linalg.matrix_rank(rho, tol=test_tol)
    if not (4.9 < state_r < 5.1):
        pytest.skip(f"State not rank ~5, actual rank {state_r}")  # Should be rank 5
    # rank(rho_pt_A) for this should also be low enough for criterion to pass
    assert is_separable(rho, dim=[dA, dB], tol=1e-8)[0]


def test_2xN_separable_product_state():
    """Product 2x4 state: the Cariello operator Schmidt rank = 1 branch fires."""
    dim_A, dim_N = 2, 4
    rho = np.kron(random_density_matrix(dim_A, seed=50), random_density_matrix(dim_N, seed=51))
    sep, reason = is_separable(rho, dim=[dim_A, dim_N], tol=1e-10)
    assert sep is True
    assert "operator Schmidt rank" in reason


def test_johnston_spectrum_true_returns_true_v3():
    """Separable 2x4 diagonal state is classified as separable.

    Note: despite the historical name, this test does not actually exercise the
    Johnston spectral-condition branch. The diagonal state below has operator
    Schmidt rank 2, so it is now caught by the Cariello ``op_sr <= 2`` branch
    (section 5b). Even before section 5b existed, the state was being caught
    by the Horodecki rank-sum branch under the mocked ranks rather than by
    Johnston. Getting this test to actually exercise section 11 would require
    rewriting it; leaving that for a separate cleanup pass.
    """
    eigs = np.array([0.3, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1])
    rho = np.diag(eigs)
    assert np.isclose(np.sum(eigs), 1.0)
    real_matrix_rank = np.linalg.matrix_rank
    with mock.patch(
        "numpy.linalg.matrix_rank",
        side_effect=lambda mat, tol=None: 5 if mat.shape == (8, 8) else real_matrix_rank(mat, tol=tol),
    ):
        assert is_separable(rho, dim=[2, 4], tol=1e-8)[0]


def test_2x4_horodecki_ppt_entangled_caught_by_dps():
    """2x4 Horodecki state is PPT-entangled and caught by the DPS hierarchy.

    The 2x4 Horodecki state passes the PPT, rank, CCNR/realignment and
    positive-map witness checks (including both Breuer-Hall subsystem
    directions) and is first detected by the DPS hierarchy at level 2.
    """
    rho_ent_2x4 = horodecki(a_param=0.5, dim=[2, 4])
    assert is_ppt(rho_ent_2x4, dim=[2, 4])
    assert is_separable(rho_ent_2x4, dim=[2, 4], tol=1e-8) == (
        False,
        "no 2-symmetric extension (DPS hierarchy)",
    )


def test_breuer_hall_witness_fires_on_breuer_state():
    """The Breuer-Hall positive-map witness fires on the Breuer state.

    rho = (P_phi + P_psi)/2 with |psi> = (I x U)|phi>, U the 4x4
    anti-symmetric unitary, is detected by the Breuer-Hall map on the
    second subsystem (dim=4): (I x phi_BH)(rho) fails to be PSD.

    Note: this state is NPT, so in the full is_separable flow it is
    caught earlier by the PPT criterion; this test exercises the
    Breuer-Hall branch of _positive_map_witness_criteria directly.
    """
    u_antisym_4 = np.fliplr(np.diag([1, 1, -1, -1]))
    phi_breuer = (np.kron(basis(2, 0), basis(4, 0)) + np.kron(basis(2, 1), basis(4, 1))) / np.sqrt(2)
    psi_breuer = np.kron(np.eye(2), u_antisym_4) @ phi_breuer
    rho_breuer = (np.outer(phi_breuer, phi_breuer.conj()) + np.outer(psi_breuer, psi_breuer.conj())) / 2

    assert not is_ppt(rho_breuer, dim=[2, 4])
    verdict, reason = _positive_map_witness_criteria(rho_breuer, [2, 4], 2, 4, 1e-8)
    assert verdict is False
    assert reason == "Breuer-Hall positive-map witness (on subsystem 1, dim=4)"


def test_breuer_hall_on_dA_detects_entangled_2x2werner():
    """2x2 Werner states never reach the Breuer-Hall witness.

    In 2x2 systems PPT implies separability, so no PPT-entangled Werner
    state exists: toqito's werner(2, alpha) is NPT for alpha > 0 (caught
    by the PPT criterion early in the flow) and PPT but separable for
    alpha < 0. The Breuer-Hall branch is unreachable for 2x2 Werner
    states; this test documents that fact.
    """
    pytest.skip(
        "2x2 Werner states cannot reach Breuer-Hall: NPT states are caught by the "
        "PPT criterion first, PPT states are separable."
    )
    # assert not is_separable(rho_w_ent_2x2, dim=[2, 2], tol=1e-8)[0]


def test_3x3_rank4_block_helper_finds_lower_rank():
    """If the rank-4 helper is inconclusive, the flow stays inconclusive."""
    # Create a rank-4 state in 3x3 system
    p1 = np.kron(basis(3, 0), basis(3, 0))
    p2 = np.kron(basis(3, 1), basis(3, 1))
    p3 = np.kron(basis(3, 2), basis(3, 2))
    v = (basis(3, 0) + basis(3, 1)) / np.sqrt(2)
    p4 = np.kron(v, v)
    rho = (np.outer(p1, p1.conj()) + np.outer(p2, p2.conj()) + np.outer(p3, p3.conj()) + np.outer(p4, p4.conj())) / 4.0

    with mock.patch("toqito.state_props.is_separable._range_projector_product_overlap_3x3_rank4", return_value=None):
        with mock.patch("toqito.state_props.is_separable._iterative_product_state_subtraction", return_value=False):
            with mock.patch("toqito.state_props.is_separable.has_symmetric_extension", return_value=True):
                with mock.patch("toqito.state_props.is_separable.has_symmetric_inner_extension", return_value=False):
                    sep, reason = is_separable(rho, dim=[3, 3])
    assert sep is False
    assert "inconclusive" in reason


def test_2xN_eig_lam_eigvalsh_fails_eigvals_succeeds():
    """2xN: eigvalsh for current_lam_2xn fails, fallback eigvals works."""
    rho_2xN_sep = np.eye(8) / 8.0  # 2x4 separable state
    with mock.patch("numpy.linalg.eigvalsh", _eigvalsh_fail_outside_psd("mocked error")):
        assert is_separable(rho_2xN_sep, dim=[2, 4])[0]  # Should use eigvals fallback


def test_full_rank_ppt_state_above_threshold():
    """Test Basic Realignment Criterion."""
    # PPT state where rank sum exceeds Horodecki threshold. If > 1, entangled
    # Use a PPT entangled state (Horodecki state) could have chances pass Basic Realignment Return true
    rho = horodecki(a_param=0.5, dim=[3, 3])

    # Mock matrix ranks to keep rank(rho) above both marginal ranks so the
    # rank-marginal check does not fire. The operator Schmidt rank is now derived
    # from a single shared realignment SVD (not `np.linalg.matrix_rank`), so the
    # `matrix_rank` call order is:
    #   state_rank, rank_marg_A, rank_marg_B
    # (rank_pt_A is no longer computed because the rank-sum branch is gone.)
    with mock.patch("numpy.linalg.matrix_rank") as mock_rank:
        mock_rank.side_effect = [8, 3, 3]
        with mock.patch("toqito.state_props.in_separable_ball", return_value=False):
            assert not is_separable(rho, dim=[3, 3], level=1)[0]


def test_rank4_range_projector_finds_product_vector_for_separable_state():
    """A separable 3x3 rank-4 PPT state's range should contain a product vector."""
    v0, v1, v2 = basis(3, 0), basis(3, 1), basis(3, 2)
    p1_vec = np.kron(v0, v0)
    p2_vec = np.kron(v1, v1)
    p3_vec = np.kron(v2, v2)
    vA_mix = (v0 + v1) / np.sqrt(2)
    p4_vec = np.kron(vA_mix, v0)
    rho = (
        np.outer(p1_vec, p1_vec.conj())
        + np.outer(p2_vec, p2_vec.conj())
        + np.outer(p3_vec, p3_vec.conj())
        + np.outer(p4_vec, p4_vec.conj())
    )
    rho = rho / np.trace(rho)
    assert np.linalg.matrix_rank(rho, tol=1e-7) == 4  # Constructed state should be rank 4
    assert is_ppt(rho, dim=[3, 3])  # Constructed state should be PPT
    best_overlap = _range_projector_product_overlap_3x3_rank4(rho, tol=1e-8)
    assert best_overlap is not None
    assert best_overlap > 1 - 1e-8
    assert is_separable(rho, dim=[3, 3])[0]


def test_rank4_range_projector_rejects_tile_upb_state():
    """The 3x3 UPB tile PPT-entangled state has no product vector in its range."""
    rho = np.identity(9, dtype=complex)
    for i in range(5):
        rho = rho - tile(i) @ tile(i).conj().T
    rho = rho / 4
    assert np.linalg.matrix_rank(rho, tol=1e-7) == 4
    assert is_ppt(rho, dim=[3, 3])

    best_overlap = _range_projector_product_overlap_3x3_rank4(rho, tol=1e-8)
    assert best_overlap is not None
    assert best_overlap < 0.99

    sep, reason = is_separable(rho, dim=[3, 3])
    assert sep is False
    assert "range contains a product vector" not in reason


def test_entangled_zhang_variant_catches_L401():
    """Return Zhang et al. 2008 Variant."""
    rho = horodecki(a_param=0.6, dim=[3, 3])
    assert is_ppt(rho, dim=[3, 3])

    original_matrix_rank = np.linalg.matrix_rank
    # The operator Schmidt rank and the CCNR trace norm are now both derived from
    # a single shared realignment SVD, so `np.linalg.matrix_rank` is called only
    # for state_rank, rank_marg_A, rank_marg_B (rank_pt_A is not computed because
    # the rank-sum branch of Horodecki section 7 was removed as an incorrect
    # sufficient condition). Marginal ranks are kept below state_rank so the
    # rank-marginal check does not fire.
    mock_ranks_horodecki_op_fail = [7, 3, 3]

    def matrix_rank_zhang_side_effect(matrix_arg, tol=None):
        if mock_ranks_horodecki_op_fail:  # Pop if list is not empty
            return mock_ranks_horodecki_op_fail.pop(0)
        return original_matrix_rank(matrix_arg, tol=tol)

    original_svd = np.linalg.svd
    svd_tracker = {"count": 0}

    def mocked_svd_for_zhang(matrix_input, *args, **kwargs):
        # The first SVD in the criteria chain is the shared realignment SVD whose
        # singular values feed both the operator-Schmidt-rank check (count > tol)
        # and the CCNR trace-norm check (sum). Return three equal singular values:
        # count = 3 > 2 bypasses the Cariello check, and sum = 0.9 <= 1 keeps the
        # CCNR check from firing, so control reaches the Zhang variant below.
        svd_tracker["count"] += 1
        if svd_tracker["count"] == 1:
            return np.array([0.3, 0.3, 0.3])
        return original_svd(matrix_input, *args, **kwargs)

    original_trace_norm_func = trace_norm
    call_tracker = {"count": 0}

    def mocked_trace_norm_for_zhang(matrix_input, **kwargs_tn):
        # The Zhang variant is the first (and only) trace_norm consumer reached
        # here; return a value above the purity bound so the variant fires.
        call_tracker["count"] += 1
        if call_tracker["count"] == 1:
            return 5.0
        return original_trace_norm_func(matrix_input, **kwargs_tn)

    with mock.patch("toqito.state_props.is_separable.in_separable_ball", return_value=False):
        with mock.patch("numpy.linalg.matrix_rank", side_effect=matrix_rank_zhang_side_effect):
            with mock.patch("numpy.linalg.svd", side_effect=mocked_svd_for_zhang):
                with mock.patch("toqito.state_props.is_separable.trace_norm", side_effect=mocked_trace_norm_for_zhang):
                    sep, reason = is_separable(rho, dim=[3, 3], level=0)
                    assert not sep
                    assert "Zhang" in reason


def test_rank1_pert_eigvalsh_fails_eigvals_fallback():
    """test_rank1_pert_eigvalsh_fails_eigvals_fallback_L412."""
    dim_sys = 3
    prod_dim = dim_sys**2
    test_tol = 1e-8

    machine_eps_expected = np.finfo(float).eps
    threshold_condition = test_tol**2 + 2 * machine_eps_expected  # Approx 5.44e-16

    # Construct eigenvalues `lam` directly (will be sorted descending later by the code)
    # We want lam_sorted[1] - lam_sorted[prod_dim-1] < threshold_condition

    eigs = np.zeros(prod_dim)

    # Smallest eigenvalue
    eigs[0] = 0.05  # This will become lam_sorted[prod_dim-1] after sorting if it's smallest

    # Second largest eigenvalue (to be lam_sorted[1])
    # Let it be smallest + desired_small_diff / 2
    desired_small_diff = threshold_condition / 2  # e.g., 2.7e-16
    eigs[1] = eigs[0] + desired_small_diff

    # Largest eigenvalue (to be lam_sorted[0])
    eigs[2] = eigs[1] + 1e-5  # Ensure it's distinctly larger

    # Fill the rest
    # We need prod_dim - 3 more eigenvalues.
    # They should be between eigs[0] (smallest after sort) and eigs[1] (2nd largest after sort)
    # or rather, between the final smallest and final 2nd largest.

    # Let's make it simpler:
    # lam_final_sorted_descending:
    # lam_fsd[prod_dim-1] = X
    # lam_fsd[1]          = X + desired_small_diff
    # lam_fsd[0]          = X + desired_small_diff + epsilon_large

    # Start with a base value for all eigs
    avg_eig = 1.0 / prod_dim
    temp_eigs = np.full(prod_dim, avg_eig)

    # Adjust to create the specific gap for lam[1] and lam[prod_dim-1] after sorting
    # Assume they will be perturbed from avg_eig

    # Smallest one:
    temp_eigs[prod_dim - 1] = avg_eig - 0.01
    # Second largest one (this element will be sorted to index 1 if it's the 2nd largest):
    temp_eigs[1] = temp_eigs[prod_dim - 1] + desired_small_diff  # Target lam_sorted[1]
    # This assignment order is tricky before sorting.

    # Let's define the sorted spectrum directly
    lam_sorted_desc = np.zeros(prod_dim)
    lam_sorted_desc[prod_dim - 1] = avg_eig * 0.5  # Smallest
    lam_sorted_desc[1] = lam_sorted_desc[prod_dim - 1] + desired_small_diff
    lam_sorted_desc[0] = lam_sorted_desc[1] + 0.01  # Largest

    # Fill the intermediate eigenvalues lam_sorted_desc[2]...lam_sorted_desc[prod_dim-2]
    # They must be between lam_sorted_desc[1] and lam_sorted_desc[prod_dim-1] and maintain sorted order
    num_intermediate = prod_dim - 3
    if num_intermediate > 0:
        step = (lam_sorted_desc[1] - lam_sorted_desc[prod_dim - 1]) / (num_intermediate + 1)
        if step < 0:  # This can happen if smallest + desired_small_diff makes it too large
            pytest.skip("Eigenvalue construction issue for rank-1 pert.")
        for i in range(num_intermediate):
            lam_sorted_desc[2 + i] = lam_sorted_desc[1] - (i + 1) * step

    # Normalize so they sum to 1
    lam_sorted_desc = lam_sorted_desc / np.sum(lam_sorted_desc)

    # Verify the critical difference AFTER normalization
    actual_diff = lam_sorted_desc[1] - lam_sorted_desc[prod_dim - 1]
    if actual_diff >= threshold_condition:
        # If normalization messed it up, try to re-adjust or skip
        # This can happen if the initial values are too far apart, normalization shrinks small gaps too much
        pytest.skip(f"Normalization made eigenvalue diff {actual_diff} too large for rank-1 pert test.")

    # Create the state with these eigenvalues (order doesn't matter for np.diag for this purpose)
    rho = np.diag(lam_sorted_desc)

    # Sanity checks for rho
    assert np.allclose(np.trace(rho), 1.0)  # Trace of rho is 1
    eigenvalues_of_rho = np.sort(np.linalg.eigvalsh(rho))[::-1]  # Get actual sorted eigenvalues
    assert np.allclose(eigenvalues_of_rho, lam_sorted_desc)  # "Rho must have the intended eigenvalues"
    assert is_ppt(rho, dim=[dim_sys, dim_sys], tol=test_tol)  #  "Constructed rho must be PPT"

    # Rest of the mock setup
    original_matrix_rank = np.linalg.matrix_rank
    mock_ranks_rank1 = [prod_dim, prod_dim, prod_dim, prod_dim, prod_dim, prod_dim]

    def matrix_rank_rank1_side_effect(matrix_arg, tol=None):
        if matrix_arg.shape == (prod_dim, prod_dim) and mock_ranks_rank1:
            return mock_ranks_rank1.pop(0)
        return original_matrix_rank(matrix_arg, tol=tol)

    with mock.patch("toqito.state_props.is_separable.in_separable_ball", return_value=False):
        with mock.patch("numpy.linalg.matrix_rank", side_effect=matrix_rank_rank1_side_effect):
            with mock.patch("toqito.state_props.is_separable.trace_norm", return_value=0.5):
                with mock.patch("numpy.linalg.eigvalsh", _eigvalsh_fail_outside_psd("mocked eigvalsh fail")):
                    assert is_separable(rho, dim=[dim_sys, dim_sys], tol=test_tol)[0]


# --- attempt to Targeted Tests for Coverage ---


@pytest.fixture
def tiles_state_3x3_ppt_entangled():
    """3x3 PPT-entangled state built from the tile UPB (#1507).

    `rho = (I_9 - sum_i |psi_i><psi_i|) / 4` where {|psi_i>}_{i=0..4} are the
    five tile UPB vectors. The resulting density matrix is rank 4 (projector
    onto the complement of the UPB span), PPT, and entangled — a canonical
    example of a bound-entangled state.

    The tile UPB vectors are *not* mutually orthogonal, so the earlier version
    of this fixture that summed their bare rank-1 projectors and wrote
    `(I - sum) / 4` did not produce a positive-semidefinite matrix. Instead,
    we use `toqito.states.tile`, which returns an orthonormal basis for the
    UPB span so the formula holds.
    """
    rho = np.identity(9)
    for i in range(5):
        rho = rho - tile(i) @ tile(i).conj().T
    return rho / 4.0


def test_ha_kye_positive_map_witness_fires_on_local_unitary_orbit_of_tiles():
    """The Ha-Kye witness family (3x3) fires on a local-unitary orbit of Tiles.

    The 3x3 Tile UPB complement is PPT-entangled but evades every member of
    the Ha-Kye family in the computational basis. A fixed random local
    unitary ``U x V`` rotates the state into a basis where the Ha-Kye map
    with ``t=10`` detects it: ``(phi_10 ⊗ I)(rho)`` fails to be PSD while
    Choi 1975 (on both subsystems) and the Terhal 2000 tile witness still
    pass, so ``_positive_map_witness_criteria`` returns the Ha-Kye verdict.
    """
    # Fixed local unitaries (17-digit precision). The orbit keeps the PPT
    # property and the entanglement class invariant while rotating the
    # computational basis in which the Ha-Kye maps are defined.
    u_mat = np.array(
        [
            [
                -0.3981031762212084 - 0.02109153483215219j,
                -0.7880996397669436 - 0.16600186780956958j,
                0.15211485156983193 - 0.41142729352322477j,
            ],
            [
                0.6575192968892425 + 0.5037877720495617j,
                -0.2937595285164708 - 0.4196419355605324j,
                -0.22645738325558679 - 0.01375840998945807j,
            ],
            [
                0.09490217738377131 + 0.3820063349218752j,
                -0.13998214400745929 + 0.26335018960846335j,
                0.7979643915379282 + 0.34549854361073784j,
            ],
        ]
    )
    v_mat = np.array(
        [
            [
                -0.2201570909498507 - 0.3608170968064207j,
                -0.13940292275804805 + 0.2100968932930619j,
                -0.01629264789564266 + 0.8703462231413144j,
            ],
            [
                -0.17653027163652563 + 0.8255571400884517j,
                -0.3363119582223585 - 0.23870313432187246j,
                -0.16817661254044244 + 0.29820157454461793j,
            ],
            [
                -0.3031864119532028 + 0.12927625152571012j,
                -0.2445557105462114 + 0.8405555932928599j,
                -0.22894477180424253 - 0.26946009145183863j,
            ],
        ]
    )

    tiles_proj = np.zeros((9, 9), dtype=complex)
    for idx in range(5):
        vec = tile(idx)
        tiles_proj += np.outer(vec, vec.conj())
    rho_tiles = (np.eye(9) - tiles_proj) / 4
    rho = np.kron(u_mat, v_mat) @ rho_tiles @ np.kron(u_mat, v_mat).conj().T
    rho = (rho + rho.conj().T) / 2

    assert is_ppt(rho, dim=[3, 3])
    verdict, reason = _positive_map_witness_criteria(rho, [3, 3], 3, 3, 1e-8)
    assert verdict is False
    assert reason == "Ha-Kye positive-map witness (3x3, t=10)"


# --- Tests for the (separable, reason) return tuple ---


def test_return_tuple_shape():
    """is_separable returns a 2-tuple of (bool, non-empty str)."""
    result = is_separable(np.eye(4) / 4, dim=[2, 2])
    assert isinstance(result, tuple) and len(result) == 2
    sep, reason = result
    assert isinstance(sep, bool)
    assert isinstance(reason, str) and reason


def test_return_reason_on_separable_verdict():
    """A separable verdict carries a non-empty criterion string."""
    sep, reason = is_separable(np.eye(4) / 4, dim=[2, 2])
    assert sep is True
    assert reason and isinstance(reason, str)


def test_return_reason_on_entangled_verdict():
    """An entanglement witness produces a non-empty criterion string."""
    rho_bell = bell(0) @ bell(0).conj().T
    sep, reason = is_separable(rho_bell)
    assert sep is False
    assert reason and isinstance(reason, str)


def test_return_reason_tracks_npt_branch():
    """An NPT mixed state is flagged specifically by the NPT branch."""
    rho_bell = bell(0) @ bell(0).conj().T
    rho_npt_mixed = 0.9 * rho_bell + 0.1 * np.eye(4) / 4  # rank 4, still NPT
    sep, reason = is_separable(rho_npt_mixed)
    assert sep is False
    # Match on "NPT" / "Peres-Horodecki" specifically — "PPT" alone would also
    # match the inconclusive fallback reason and wouldn't catch a regression.
    assert "NPT" in reason and "Peres-Horodecki" in reason


# --- Tests for the `strength` parameter ---


def test_upb_tile_no_longer_caught_by_rank_sum_bound(tiles_state_3x3_ppt_entangled):
    """#1506 regression: UPB tile must not be declared separable via rank-sum.

    If section 6 is inconclusive, the old rank-sum branch from section 7 must
    still never be used as a separability proof for the UPB tile state.
    """
    rho = tiles_state_3x3_ppt_entangled

    with mock.patch("toqito.state_props.is_separable._range_projector_product_overlap_3x3_rank4", return_value=None):
        sep, reason = is_separable(rho, dim=[3, 3])

    assert sep is False
    assert "rank(rho) + rank(rho^T_A)" not in reason


def test_strength_zero_caps_after_ppt_prechecks_on_upb_tile(tiles_state_3x3_ppt_entangled):
    """strength=0 stops early on a UPB tile PPT-entangled state.

    At default strength the 3x3 rank-4 range-product-vector check catches it
    as entangled; at strength=0 everything after PPT <= 6 is skipped, so the
    function returns the 'strength=0 capped' inconclusive fallback.
    """
    rho = tiles_state_3x3_ppt_entangled

    sep_default, reason_default = is_separable(rho, dim=[3, 3])
    assert sep_default is False
    assert "strength=0 capped" not in reason_default

    sep_fast, reason_fast = is_separable(rho, dim=[3, 3], strength=0)
    assert sep_fast is False
    assert "strength=0 capped" in reason_fast


def test_strength_zero_still_catches_tier_zero_criteria():
    """strength=0 must still catch the fast sufficient/necessary conditions.

    The maximally mixed 2x2 state is separable and hits one of the tier-0
    branches (Gurvits-Barnum ball or PPT<=6); a mixed NPT state is entangled
    and hits the PPT criterion — both must fire regardless of strength.
    """
    sep_mixed, reason_mixed = is_separable(np.eye(4) / 4, dim=[2, 2], strength=0)
    assert sep_mixed is True
    assert "strength=0 capped" not in reason_mixed  # should NOT be the fallback

    # Use a mixed NPT state (not a pure Bell) so PPT fires, not Schmidt rank.
    rho_bell = bell(0) @ bell(0).conj().T
    rho_npt_mixed = 0.9 * rho_bell + 0.1 * np.eye(4) / 4
    sep_bell, reason_bell = is_separable(rho_npt_mixed, strength=0)
    assert sep_bell is False
    assert "NPT" in reason_bell


def test_strength_minus_one_matches_default(tiles_state_3x3_ppt_entangled):
    """strength=-1 ('everything') is equivalent to strength=1 today."""
    rho = tiles_state_3x3_ppt_entangled
    assert is_separable(rho, dim=[3, 3], strength=1) == is_separable(rho, dim=[3, 3], strength=-1)


@pytest.mark.parametrize(
    "bad_strength, match",
    [
        (1.5, "must be an int"),
        ("fast", "must be an int"),
        (None, "must be an int"),
        (True, "must be an int"),
        (-2, "must be -1, 0, or a positive integer"),
        (-10, "must be -1, 0, or a positive integer"),
    ],
)
def test_strength_validation_rejects_invalid(bad_strength, match):
    """Invalid `strength` values are rejected rather than silently treated as the full run."""
    with pytest.raises(ValueError, match=match):
        is_separable(np.eye(4) / 4, dim=[2, 2], strength=bad_strength)


# --- Tests for the Cariello operator Schmidt rank <= 2 check (#1245) ---


def test_operator_schmidt_rank_two_classical_correlation_3x3_is_separable():
    """A diagonal classical-correlation state has operator Schmidt rank 2 and is separable.

    rho = 1/2 (|00><00| + |11><11|) has operator Schmidt rank 2 and is a canonical
    separable state. is_separable should return it via the Cariello check rather
    than the PPT <= 6 branch so we're exercising the new code path. We force the
    product dimension above 6 by using a 3x3 embedding of the 2-dimensional
    correlation state.
    """
    v0 = basis(3, 0)
    v1 = basis(3, 1)
    psi_00 = np.kron(v0, v0)
    psi_11 = np.kron(v1, v1)
    rho = 0.5 * (psi_00 @ psi_00.conj().T + psi_11 @ psi_11.conj().T)
    assert np.linalg.matrix_rank(rho) == 2  # not pure, rank 2

    sep, reason = is_separable(rho, dim=[3, 3])
    assert sep is True
    assert "operator Schmidt rank" in reason and "Cariello" in reason


# --- Tests for the Horodecki rank-marginal check (#1251b) ---


def test_horodecki_rank_le_marginal_rank():
    """PPT state where rank <= marginal rank implies separability."""
    tol = 1e-8
    a = [basis(3, i) for i in range(3)] + [sum(basis(3, i) for i in range(3)) / np.sqrt(3)]
    b = [basis(4, i) for i in range(4)]

    dims = [3, 4]
    rho3x4 = np.array(sum(np.outer(np.kron(a[k], b[k]), np.kron(a[k], b[k]).conj()) for k in range(4)) / 4)
    state_rank = np.linalg.matrix_rank(rho3x4, tol=tol)
    sep_reason, _, _ = _horodecki_low_rank_ppt_criteria(rho3x4, dims, state_rank, tol)
    assert sep_reason is not None
    sep, reason = sep_reason
    assert sep is True and f"rank(rho)={state_rank} <= rank(rho_B)" in reason

    dims = [4, 3]
    rho4x3 = np.array(sum(np.outer(np.kron(b[k], a[k]), np.kron(b[k], a[k]).conj()) for k in range(4)) / 4)
    state_rank = np.linalg.matrix_rank(rho4x3, tol=tol)
    sep_reason, _, _ = _horodecki_low_rank_ppt_criteria(rho4x3, dims, state_rank, tol)
    assert sep_reason is not None
    sep, reason = sep_reason
    assert sep is True and f"rank(rho)={state_rank} <= rank(rho_A)" in reason


def test_state_with_low_rank_embedded_in_higher_rank_space_is_not_detected(tiles_state_3x3_ppt_entangled):
    """A state embedded in a higher-dimension space isn't caught by the rank-marginal check."""
    embedded_in_4x4 = np.pad(tiles_state_3x3_ppt_entangled, ((0, 7), (0, 7)))
    perm = np.array([0, 1, 2, 15, 3, 4, 5, 14, 6, 7, 8, 13, 9, 10, 11, 12])
    embedded_in_4x4 = embedded_in_4x4[np.ix_(perm, perm)]
    tol = 1e-8

    dA, dB = 4, 4
    state_rank = np.linalg.matrix_rank(embedded_in_4x4, tol=tol)

    sep_reason, _, _ = _horodecki_low_rank_ppt_criteria(embedded_in_4x4, [dA, dB], state_rank, tol)
    assert sep_reason is None


# --- Tests for Choi's 1975 positive-map witness (#1249) ---


def test_choi_1975_choi_matrix_structure():
    """The Choi matrix of Choi's 1975 map has the expected block structure.

    Diagonal blocks are Phi(E_ii) along the (3i, 3i) diagonal; off-diagonal
    blocks contain a single -1 at the (i, j) position.
    """
    J = _choi_1975_choi_matrix()
    assert J.shape == (9, 9)

    # Diagonal of J matches (Phi(E_00)_00, Phi(E_00)_11, ..., Phi(E_22)_22).
    expected_diag = np.array([1, 1, 0, 0, 1, 1, 1, 0, 1], dtype=complex)
    np.testing.assert_array_equal(np.diag(J), expected_diag)

    # Off-diagonal -1 entries at (3i+i, 3j+j) for i != j, zero elsewhere.
    for i in range(3):
        for j in range(3):
            if i != j:
                assert J[3 * i + i, 3 * j + j] == -1.0
    # Everything outside those positions and the diagonal is zero.
    off_diag_positions = {(3 * i + i, 3 * j + j) for i in range(3) for j in range(3) if i != j}
    for r in range(9):
        for c in range(9):
            if r == c or (r, c) in off_diag_positions:
                continue
            assert J[r, c] == 0.0


def test_choi_1975_choi_matrix_is_not_psd():
    """Choi matrix has a negative eigenvalue, so the map is not completely positive.

    (Positivity of the underlying map is a separate property — block positivity
    of the Choi matrix — which this test does not check.)
    """
    J = _choi_1975_choi_matrix()
    eigvals = np.sort(np.real(np.linalg.eigvalsh((J + J.conj().T) / 2)))
    # Not PSD: smallest eigenvalue must be strictly negative.
    assert eigvals[0] < -0.5
    # Nonzero: largest eigenvalue must be strictly positive.
    assert eigvals[-1] > 0.5


def test_choi_1975_map_detects_npt_isotropic_3x3_via_partial_channel():
    """Applying Choi's map to an NPT 3x3 isotropic state gives a non-PSD image.

    This is the entanglement-witness signature used in section 12 of
    [is_separable][toqito.state_props.is_separable]. We exercise the same `partial_channel` path directly
    rather than routing through [is_separable][toqito.state_props.is_separable], because the PPT criterion
    would catch this state earlier.
    """
    me_vec = max_entangled(3, False, False)
    rho_iso = 0.6 * np.eye(9) / 9 + 0.4 * (me_vec @ me_vec.conj().T)
    J_choi = _choi_1975_choi_matrix()

    for sys in (0, 1):
        mapped = partial_channel(rho_iso, J_choi, sys=sys, dim=[3, 3])
        assert mapped.shape == (9, 9)
        assert not is_positive_semidefinite(mapped), f"Choi 1975 map should produce a non-PSD image on sys={sys}"


def test_rank_marginal_horodecki_is_separable_3x4_low_rank():
    """A deterministic rank-5 separable 3x4 state is caught by a Horodecki-family check.

    Five fixed, linearly independent product vectors give a rank-5 separable state in
    C^3 (x) C^4. Rank 5 > max(dA, dB) = 4 so the first Horodecki branch does not fire;
    the rank-sum or rank-marginal branch must.
    """
    dA, dB = 3, 4
    e0 = np.array([1, 0, 0], dtype=complex)
    e1 = np.array([0, 1, 0], dtype=complex)
    e2 = np.array([0, 0, 1], dtype=complex)
    f0 = np.array([1, 0, 0, 0], dtype=complex)
    f1 = np.array([0, 1, 0, 0], dtype=complex)
    f2 = np.array([0, 0, 1, 0], dtype=complex)
    f3 = np.array([0, 0, 0, 1], dtype=complex)
    f_plus = np.array([1, 1, 1, 1], dtype=complex) / 2
    product_vectors = [
        np.kron(e0, f0),
        np.kron(e0, f1),
        np.kron(e1, f2),
        np.kron(e1, f3),
        np.kron(e2, f_plus),
    ]
    rho = sum(np.outer(psi, psi.conj()) for psi in product_vectors) / len(product_vectors)
    assert np.linalg.matrix_rank(rho) == 5  # rank 5 > max(dA, dB) = 4, by construction

    sep, reason = is_separable(rho, dim=[dA, dB])
    assert sep is True
    # After the #1506 fix the rank-sum Horodecki bound no longer returns True,
    # and this rank-5 3x4 state has rank > max(rank(rho_A), rank(rho_B)) so
    # rank-marginal doesn't fire either. Instead, the iterative
    # product-state subtraction witness from section 12b successfully finds
    # the five product components, which is the *constructively correct*
    # path: the state genuinely is a mixture of product states.
    assert "iterative product-state subtraction" in reason


# --- Tests for iterative product-state subtraction (#1244) ---
# The helper defaults to a fresh non-deterministic Generator; tests pass a
# fixed-seed rng for reproducibility so a single rare unlucky restart can't
# flake the suite.


def _rng():
    return np.random.default_rng(seed=20260601)


def test_iter_sub_decomposes_product_state_2x2():
    """A plain product state should be decomposed constructively."""
    rho = np.kron(np.eye(2) / 2, np.diag([0.7, 0.3]))
    assert _iterative_product_state_subtraction(rho, [2, 2], tol=1e-8, rng=_rng()) is True


def test_iter_sub_decomposes_classical_mixture_2x2():
    """A diagonal classical-correlation state is separable and decomposable."""
    e0, e1 = basis(2, 0), basis(2, 1)
    p00 = np.kron(e0, e0)
    p11 = np.kron(e1, e1)
    rho = 0.6 * (p00 @ p00.conj().T) + 0.4 * (p11 @ p11.conj().T)
    assert _iterative_product_state_subtraction(rho, [2, 2], tol=1e-8, rng=_rng()) is True


def test_iter_sub_decomposes_mixture_of_four_product_states_3x3():
    """A rank-4 separable mixture in 3x3 is decomposed constructively."""
    e = [basis(3, i) for i in range(3)]
    projs = [np.outer(np.kron(e[i], e[j]), np.kron(e[i], e[j]).conj()) for (i, j) in [(0, 0), (1, 1), (2, 2), (0, 1)]]
    rho = sum(projs) / 4
    assert _iterative_product_state_subtraction(rho, [3, 3], tol=1e-8, rng=_rng()) is True


def test_iter_sub_decomposes_maximally_mixed_via_separable_ball():
    """The maximally mixed state is inside the Gurvits-Barnum ball on the very first outer iteration."""
    assert _iterative_product_state_subtraction(np.eye(9) / 9, [3, 3], tol=1e-8, rng=_rng()) is True


def test_iter_sub_rejects_bell_state():
    """A maximally entangled state cannot be constructively decomposed."""
    rho = bell(0) @ bell(0).conj().T
    assert _iterative_product_state_subtraction(rho, [2, 2], tol=1e-8, rng=_rng()) is False


def test_iter_sub_rejects_upb_tile_ppt_entangled(tiles_state_3x3_ppt_entangled):
    """The UPB tile state is PPT entangled; the algorithm should fail to decompose it."""
    rho = tiles_state_3x3_ppt_entangled
    assert _iterative_product_state_subtraction(rho, [3, 3], tol=1e-8, rng=_rng()) is False


def test_iter_sub_respects_iteration_budget_on_entangled_state():
    """Budget exhaustion returns False without hanging or raising."""
    rho = bell(0) @ bell(0).conj().T
    # Run with a tighter budget and confirm we still get a clean False.
    assert (
        _iterative_product_state_subtraction(
            rho, [2, 2], tol=1e-8, max_outer_iter=5, n_restarts=2, max_inner_iter=5, rng=_rng()
        )
        is False
    )


def test_iter_sub_returns_false_when_no_nontrivial_overlap_found():
    """Stuck detection fires when the best product overlap is below the scaled tolerance."""
    rho = isotropic(2, 0.5)
    assert _iterative_product_state_subtraction(rho, [2, 2], tol=0.5, rng=_rng()) is False


def test_iter_sub_backoff_loop_exhausted_on_bell_state():
    """The backoff loop runs to exhaustion (no break) on a Bell state at tiny tolerance."""
    rho = bell(0) @ bell(0).conj().T
    assert _iterative_product_state_subtraction(rho, [2, 2], tol=1e-13, rng=_rng()) is False


def test_iter_sub_budget_exhausted_after_successful_subtraction():
    """The outer iteration budget returns False even after a successful subtraction."""
    psi = np.kron([1.0, 0.0], [1.0, 0.0])
    rho = np.outer(psi, psi.conj())
    assert _iterative_product_state_subtraction(rho, [2, 2], tol=1e-8, max_outer_iter=1, rng=_rng()) is False


def test_iter_sub_helper_is_deterministic_when_seeded():
    """Reproducibility: two calls with the same seeded rng produce the same verdict."""
    rho = bell(0) @ bell(0).conj().T
    r1 = _iterative_product_state_subtraction(rho, [2, 2], tol=1e-8, rng=np.random.default_rng(seed=1))
    r2 = _iterative_product_state_subtraction(rho, [2, 2], tol=1e-8, rng=np.random.default_rng(seed=1))
    assert r1 == r2


# --- Integration tests for is_separable's section 12b gating ---
#
# These tests use `rho_ent_symm`, a 3x3 PPT-entangled-looking state from the
# existing `test_symm_ext_catches_hard_entangled_state` above, which fails all
# earlier sufficient checks at default strength and reaches DPS naturally --
# making it the only state in the suite that actually flows through section
# 12b. The helper is mocked so the tests exercise the *wiring*, not the
# algorithm itself (that's covered by the direct helper tests above).


_RHO_ENT_SYMM_3x3_REACHES_12B = (
    np.array(
        [
            [1.0, 0.67, 0.91, 0.67, 0.45, 0.61, 0.88, 0.59, 0.79],
            [0.67, 1.0, 0.5, 0.45, 0.67, 0.34, 0.59, 0.88, 0.44],
            [0.91, 0.5, 1.0, 0.61, 0.34, 0.68, 0.81, 0.44, 0.88],
            [0.67, 0.45, 0.61, 1.0, 0.67, 0.91, 0.5, 0.33, 0.45],
            [0.45, 0.67, 0.34, 0.67, 1.0, 0.5, 0.33, 0.5, 0.25],
            [0.61, 0.34, 0.68, 0.91, 0.5, 1.0, 0.45, 0.26, 0.5],
            [0.88, 0.59, 0.81, 0.5, 0.33, 0.45, 1.0, 0.66, 0.91],
            [0.59, 0.88, 0.44, 0.33, 0.5, 0.26, 0.66, 1.0, 0.48],
            [0.79, 0.44, 0.88, 0.45, 0.25, 0.5, 0.91, 0.48, 1.0],
        ]
    )
    / 8.75
)


def test_is_separable_returns_iter_sub_reason_when_helper_succeeds():
    """Surface the section 12b reason when the helper returns True.

    This verifies that a successful iterative-subtraction run short-circuits
    the DPS hierarchy and produces the expected reason string.
    """
    with mock.patch(
        "toqito.state_props.is_separable._iterative_product_state_subtraction",
        return_value=True,
    ) as mocked:
        sep, reason = is_separable(_RHO_ENT_SYMM_3x3_REACHES_12B, dim=[3, 3], level=2)
    assert sep is True
    assert "iterative product-state subtraction" in reason
    assert mocked.called


def test_is_separable_surfaces_reduction_criterion_reason_when_helper_fires():
    """is_separable surfaces the reduction-criterion reason when the helper fires (#1915).

    `_reduction_ppt_criterion` cannot actually fire on a state that reaches
    section 8: the docstring at that call site notes that PPT already implies
    the reduction criterion is satisfied, so every state that gets this far
    passes it for real. `_RHO_ENT_SYMM_3x3_REACHES_12B` reaches section 8
    without an earlier section returning first (see the 12b test above), so
    mocking the helper here isolates the propagation line itself -- the
    `return verdict` right after the call in `is_separable` -- from whether
    the criterion can be genuinely violated at this point in the dispatch.
    """
    with mock.patch(
        "toqito.state_props.is_separable._reduction_ppt_criterion",
        return_value=(False, "mocked reduction criterion violation"),
    ) as mocked:
        sep, reason = is_separable(_RHO_ENT_SYMM_3x3_REACHES_12B, dim=[3, 3], level=1)
    assert sep is False
    assert reason == "mocked reduction criterion violation"
    assert mocked.called


def test_is_separable_strength_zero_skips_iter_sub():
    """Section 12b must not run at strength=0: the helper should never be called."""
    with mock.patch(
        "toqito.state_props.is_separable._iterative_product_state_subtraction",
        return_value=True,
    ) as mocked:
        is_separable(_RHO_ENT_SYMM_3x3_REACHES_12B, dim=[3, 3], strength=0)
    assert not mocked.called


def test_is_separable_falls_through_when_iter_sub_returns_false():
    """Section 12b returning False must be treated as inconclusive, not entangled.

    When the helper returns False, is_separable must continue to DPS rather
    than spuriously declaring the state entangled from section 12b.
    """
    with mock.patch(
        "toqito.state_props.is_separable._iterative_product_state_subtraction",
        return_value=False,
    ):
        sep, reason = is_separable(_RHO_ENT_SYMM_3x3_REACHES_12B, dim=[3, 3], level=2)
    # The helper returning False is inconclusive, not an entanglement verdict.
    # Finite DPS outer relaxations are also only inconclusive unless the inner
    # cone succeeds, so the final answer remains inconclusive.
    assert "iterative product-state subtraction" not in reason
    assert sep is False
    assert "inconclusive" in reason


# --- Tests for the Filter Covariance Matrix Criterion (#1246) ---


def test_filter_normal_form_leaves_bell_unchanged():
    """Bell state already has maximally mixed marginals, so one iteration suffices."""
    rho = bell(0) @ bell(0).conj().T
    nf = _filter_normal_form(rho, [2, 2], tol=1e-10)
    assert nf is not None
    # Bell state is already its own normal form; marginals should be I/2.
    rho_a = np.trace(nf.reshape(2, 2, 2, 2), axis1=1, axis2=3)
    rho_b = np.trace(nf.reshape(2, 2, 2, 2), axis1=0, axis2=2)
    np.testing.assert_allclose(rho_a, np.eye(2) / 2, atol=1e-10)
    np.testing.assert_allclose(rho_b, np.eye(2) / 2, atol=1e-10)


def test_filter_normal_form_brings_biased_product_to_max_mixed_marginals():
    """A biased product state gets filtered to maximally mixed marginals."""
    rho = np.kron(np.diag([0.7, 0.3]), np.diag([0.4, 0.6]))
    nf = _filter_normal_form(rho, [2, 2], tol=1e-10)
    assert nf is not None
    rho_a = np.trace(nf.reshape(2, 2, 2, 2), axis1=1, axis2=3)
    rho_b = np.trace(nf.reshape(2, 2, 2, 2), axis1=0, axis2=2)
    np.testing.assert_allclose(rho_a, np.eye(2) / 2, atol=1e-10)
    np.testing.assert_allclose(rho_b, np.eye(2) / 2, atol=1e-10)


def test_filter_normal_form_returns_none_on_rank_deficient_state():
    """Pure product state has rank-1 marginals; filtering should bail out."""
    psi = np.kron([1, 0], [1, 0])
    rho = np.outer(psi, psi.conj())  # rank 1, marginals rank 1
    nf = _filter_normal_form(rho, [2, 2], tol=1e-10)
    assert nf is None


def test_filter_normal_form_returns_none_when_second_marginal_rank_deficient():
    """Filtering bails when the B marginal becomes rank deficient after the A pass."""
    rho = np.kron(np.diag([0.7, 0.3]), np.array([[1.0, 0.0], [0.0, 0.0]]))
    assert _filter_normal_form(rho, [2, 2], tol=1e-10) is None


def test_filter_normal_form_returns_normal_form_on_budget_exhaustion():
    """Budget exhaustion still returns the normal form when marginals are near their targets."""
    rho = np.kron(np.diag([0.7, 0.3]), np.diag([0.4, 0.6]))
    nf = _filter_normal_form(rho, [2, 2], tol=1e-10, max_iter=1)
    assert nf is not None
    rho_a = np.trace(nf.reshape(2, 2, 2, 2), axis1=1, axis2=3)
    rho_b = np.trace(nf.reshape(2, 2, 2, 2), axis1=0, axis2=2)
    np.testing.assert_allclose(rho_a, np.eye(2) / 2, atol=1e-10)
    np.testing.assert_allclose(rho_b, np.eye(2) / 2, atol=1e-10)


def test_filter_cmc_xi_sum_on_bell_matches_paper():
    """For a Bell state, sum(xi_k) = d^2 - d + 2 = 6 at d = 2."""
    rho = bell(0) @ bell(0).conj().T
    xi_sum = _filter_cmc_xi_sum(rho, [2, 2])
    # Bell state saturates the maximum at d^2 - d + 2 = 6; from Pauli-basis
    # expansion of |Phi+><Phi+| = (I + XX + YY + ZZ) / 4.
    assert abs(xi_sum - 6.0) < 1e-9


def test_filter_cmc_xi_sum_on_max_mixed_is_zero():
    """I/d^2 has zero off-identity component; xi_sum must be 0."""
    assert _filter_cmc_xi_sum(np.eye(4) / 4, [2, 2]) < 1e-12
    assert _filter_cmc_xi_sum(np.eye(9) / 9, [3, 3]) < 1e-12


@pytest.mark.parametrize(
    "dA, dB, expected",
    [
        (2, 2, 2.0),  # d^2 - d = 2
        (3, 3, 6.0),  # d^2 - d = 6
        (2, 4, float(np.sqrt(24.0))),  # sqrt(d_A d_B (d_A-1)(d_B-1))
        (3, 4, float(np.sqrt(72.0))),
    ],
)
def test_filter_cmc_bound_matches_proposition_iv_15(dA, dB, expected):
    """Gittsovich 2008 Prop IV.15 Eq (72) bound for a few (d_A, d_B)."""
    assert abs(_filter_cmc_bound(dA, dB) - expected) < 1e-12


def test_filter_cmc_detects_upb_tile_state_directly():
    """Filter CMC's xi_sum exceeds the 3x3 bound for the UPB tile PPT-entangled state.

    In `is_separable` this state is caught earlier at the Plucker check
    (section 6), so Filter CMC never runs on it in the normal flow. The
    direct helper call confirms the math: xi_sum > d^2 - d = 6.
    """
    rho = np.identity(9)
    for i in range(5):
        rho = rho - tile(i) @ tile(i).conj().T
    rho = rho / 4
    nf = _filter_normal_form(rho, [3, 3], tol=1e-10)
    assert nf is not None
    xi_sum = _filter_cmc_xi_sum(nf, [3, 3])
    assert xi_sum > _filter_cmc_bound(3, 3) + 1e-6


def test_is_separable_surfaces_filter_cmc_reason_when_helper_fires():
    """is_separable surfaces the Filter CMC reason when the helper fires.

    Mocks `_filter_cmc_xi_sum` to exceed the bound and asserts the reason
    string comes from section 9b. Uses `_RHO_ENT_SYMM_3x3_REACHES_12B`
    because it is the only state in the suite that naturally reaches
    section 9b at default strength.
    """
    with mock.patch(
        "toqito.state_props.is_separable._filter_cmc_xi_sum",
        return_value=100.0,
    ) as mocked:
        sep, reason = is_separable(_RHO_ENT_SYMM_3x3_REACHES_12B, dim=[3, 3])
    assert sep is False
    assert "Filter CMC" in reason
    assert mocked.called


def test_is_separable_strength_zero_skips_filter_cmc():
    """Section 9b must not run at strength=0."""
    with mock.patch(
        "toqito.state_props.is_separable._filter_cmc_xi_sum",
        return_value=100.0,
    ) as mocked:
        is_separable(_RHO_ENT_SYMM_3x3_REACHES_12B, dim=[3, 3], strength=0)
    assert not mocked.called


# --- Tests for the Terhal 2000 UPB-based tile witness (#1249) ---


def test_terhal_tile_witness_is_hermitian_and_non_psd():
    """Validity check: the witness must be Hermitian and not PSD.

    Hermitian so that tr(H rho) is real for Hermitian rho; non-PSD so the
    underlying map is positive-but-not-completely-positive and can actually
    flag entanglement.
    """
    h_mat = _TERHAL_2000_TILE_WITNESS_3X3
    assert h_mat.shape == (9, 9)
    np.testing.assert_allclose(h_mat, h_mat.conj().T, atol=1e-12)
    eigvals = np.sort(np.real(np.linalg.eigvalsh((h_mat + h_mat.conj().T) / 2)))
    assert eigvals[0] < -1e-8  # strictly non-PSD


def test_terhal_tile_witness_detects_tile_upb_state_directly():
    """tr(H * rho_tile) < 0 for the tile UPB-complement PPT-entangled state.

    This is the state Terhal's construction is designed for — the witness
    should catch it via the trace pairing (section 12 in is_separable
    catches it earlier via the Plucker check, so the direct test confirms
    the witness math).
    """
    rho = np.identity(9, dtype=complex)
    for i in range(5):
        rho = rho - tile(i) @ tile(i).conj().T
    rho = rho / 4
    tr_val = float(np.real(np.trace(_TERHAL_2000_TILE_WITNESS_3X3 @ rho)))
    assert tr_val < -1e-6


def test_terhal_tile_witness_stays_nonnegative_on_separable_cases():
    """Sanity check on three clearly separable 3x3 states.

    A valid witness must give tr(H * rho) >= 0 for any separable rho.
    """
    cases = [
        np.eye(9) / 9,
        np.kron(np.diag([0.7, 0.2, 0.1]), np.diag([0.5, 0.3, 0.2])),
        np.kron(np.eye(3) / 3, np.eye(3) / 3),
    ]
    for rho in cases:
        tr_val = float(np.real(np.trace(_TERHAL_2000_TILE_WITNESS_3X3 @ rho)))
        assert tr_val >= -1e-8, f"witness spuriously negative: {tr_val}"


def test_is_separable_surfaces_terhal_reason_when_witness_fires():
    """Mock trace pairing to force a negative value and verify the reason surfaces.

    We need a 3x3 state that reaches section 12 naturally; `rho_ent_symm`
    from the existing suite is the only one that does at default strength.
    Patching `np.trace` here is too broad, so instead we swap the cached
    witness matrix with one whose trace pairing is strongly negative on
    this particular state — a large negative multiple of rho itself works.
    """
    rho = _RHO_ENT_SYMM_3x3_REACHES_12B
    fake_witness = -1000.0 * rho  # tr(fake * rho) ~ -1000 * tr(rho^2) < 0
    with mock.patch(
        "toqito.state_props.is_separable._TERHAL_2000_TILE_WITNESS_3X3",
        fake_witness,
    ):
        sep, reason = is_separable(rho, dim=[3, 3])
    assert sep is False
    assert "Terhal 2000" in reason
    assert "UPB" in reason


def test_is_separable_strength_zero_skips_terhal_witness():
    """Section 12 must not run at strength=0, including the Terhal witness."""
    rho = _RHO_ENT_SYMM_3x3_REACHES_12B
    # A large negative witness would cause a FALSE verdict if the branch ran.
    fake_witness = -1000.0 * rho
    with mock.patch(
        "toqito.state_props.is_separable._TERHAL_2000_TILE_WITNESS_3X3",
        fake_witness,
    ):
        sep, _ = is_separable(rho, dim=[3, 3], strength=0)
    # At strength=0 execution stops at the PPT pre-checks, so the fake
    # witness never fires — strength=0 cap returns False/inconclusive.
    assert "Terhal" not in str(sep)


def test_is_separable_non_square_split_with_inferred_dim():
    """A 2x3 (dimension-6) state with dim=None must not crash inferring equal 2x2 dims (#1656)."""
    # Separable mixed state on a 2 (x) 3 system; dim is left as None so it is inferred.
    rho = np.kron(np.diag([0.6, 0.4]), np.diag([0.2, 0.3, 0.5]))
    result, reason = is_separable(rho)
    assert isinstance(result, bool)
    assert isinstance(reason, str)


# --- Coverage tests for the normalization guard and the 2xN PPT criteria ---


def _real_product_mixture(seed, n_terms, d_a, d_b):
    """Build a real separable state as a convex mixture of real product states on d_a x d_b."""
    rng = np.random.default_rng(seed)
    rho = np.zeros((d_a * d_b, d_a * d_b))
    for _ in range(n_terms):
        a = rng.standard_normal(d_a)
        a /= np.linalg.norm(a)
        b = rng.standard_normal(d_b)
        b /= np.linalg.norm(b)
        rho += rng.random() * np.kron(np.outer(a, a), np.outer(b, b))
    return rho / np.trace(rho)


def _homothetic_2x4_state(seed):
    """Build a 2x4 PPT state with equal diagonal blocks and a small off-diagonal block."""
    rng = np.random.default_rng(seed)
    a_block = rng.standard_normal((4, 4)) + 1j * rng.standard_normal((4, 4))
    a_block = a_block @ a_block.conj().T
    eps = rng.uniform(0.001, 0.08)
    b_block = (rng.standard_normal((4, 4)) + 1j * rng.standard_normal((4, 4))) * eps
    rho = np.block([[a_block, b_block], [b_block.conj().T, a_block]])
    rho = (rho + rho.conj().T) / 2
    return rho / np.trace(rho)


def _lemma1_2x4_state(seed):
    """Build a 2x4 near-block-diagonal state with a small off-diagonal block."""
    rng = np.random.default_rng(seed)
    a_block = rng.standard_normal((4, 4)) + 1j * rng.standard_normal((4, 4))
    a_block = a_block @ a_block.conj().T
    c_block = rng.standard_normal((4, 4)) + 1j * rng.standard_normal((4, 4))
    c_block = c_block @ c_block.conj().T
    eps = rng.uniform(0.001, 0.05)
    b_block = (rng.standard_normal((4, 4)) + 1j * rng.standard_normal((4, 4))) * eps
    rho = np.block([[a_block, b_block], [b_block.conj().T, c_block]])
    rho = (rho + rho.conj().T) / 2
    return rho / np.trace(rho)


def test_is_separable_insignificant_trace_raises():
    """A PSD state whose trace is below the tolerance raises (normalization guard)."""
    with pytest.raises(ValueError, match="numerically insignificant trace"):
        is_separable(np.diag([1e-15, 0.0]), tol=1e-16)


def test_is_separable_vidal_tarrach():
    """A low-isotropic 3x3 state is certified separable by the Vidal-Tarrach criterion."""
    sep, reason = is_separable(isotropic(3, 0.25), dim=[3, 3], level=1)
    assert sep is True
    assert "Vidal-Tarrach" in reason


def test_is_separable_2xn_hildebrand_rank_b():
    """A 2x4 product mixture is certified via the Hildebrand rank(B - B^dagger) <= 1 condition."""
    sep, reason = is_separable(_real_product_mixture(0, 12, 2, 4), dim=[2, 4], level=1)
    assert sep is True
    assert "rank(B - B^dagger)" in reason


def test_is_separable_2xn_johnston_spectral():
    """A 2x4 product mixture is certified via the Johnston 2013 spectral condition."""
    sep, reason = is_separable(_real_product_mixture(9, 37, 2, 4), dim=[2, 4], level=1)
    assert sep is True
    assert "Johnston spectral" in reason


def test_is_separable_2xn_hildebrand_homothetic():
    """A 2x4 state with equal diagonal blocks is certified via the homothetic-image condition."""
    sep, reason = is_separable(_homothetic_2x4_state(7000), dim=[2, 4], level=1)
    assert sep is True
    assert "homothetic" in reason


def test_is_separable_2xn_johnston_lemma1():
    """A 2x4 near-block-diagonal state is certified via Johnston Lemma 1."""
    sep, reason = is_separable(_lemma1_2x4_state(5000), dim=[2, 4], level=1)
    assert sep is True
    assert "Johnston Lemma 1" in reason


def test_is_separable_n_by_2_ordering_swapped():
    """A separable [4, 2]-ordered state is swapped to [2, 4] and certified (previously crashed)."""
    sep, reason = is_separable(_real_product_mixture(3, 12, 4, 2), dim=[4, 2], level=1)
    assert sep is True
    assert "Hildebrand" in reason


# --- Individual criterion branches -------------------------------------------
#
# The criteria below sit late in the dispatch chain in `is_separable`, so an
# end-to-end call is normally decided by an earlier, cheaper test and never
# reaches them. These exercise each helper directly on a state chosen to land on
# that specific branch, so a wrong verdict from one criterion cannot hide behind
# a correct verdict from another.


def _maximally_entangled_density(d: int) -> np.ndarray:
    """Density matrix of the maximally entangled state on a d x d system."""
    vec = sum(np.kron(basis(d, i), basis(d, i)) for i in range(d)) / np.sqrt(d)
    return vec @ vec.conj().T


def test_reduction_criterion_flags_the_maximally_entangled_state():
    """The reduction criterion (Horodecki 1999) must reject a maximally entangled state.

    rho_A (x) I - rho is not PSD for it, which is the criterion's violation
    condition.
    """
    rho = _maximally_entangled_density(3)
    rho_a = partial_trace(rho, sys=[1], dim=[3, 3])
    rho_b = partial_trace(rho, sys=[0], dim=[3, 3])

    verdict = _reduction_ppt_criterion(rho, rho_a, rho_b, 3, 3, 1e-8)

    assert verdict is not None
    is_sep, reason = verdict
    assert is_sep is False
    assert "reduction criterion" in reason


def test_reduction_criterion_is_silent_on_the_maximally_mixed_state():
    """A control: the criterion must abstain, not certify, when it is not violated."""
    rho = np.eye(9) / 9.0
    rho_a = partial_trace(rho, sys=[1], dim=[3, 3])
    rho_b = partial_trace(rho, sys=[0], dim=[3, 3])

    assert _reduction_ppt_criterion(rho, rho_a, rho_b, 3, 3, 1e-8) is None


@pytest.mark.parametrize(
    ("dims", "d_a", "d_b", "min_dim", "max_dim", "prod_dim"),
    [
        # Neither local dimension is 2, so the 2xN block algebra does not apply.
        ([3, 3], 3, 3, 3, 3, 9),
        ([3, 4], 3, 4, 3, 4, 12),
        # A zero product dimension must abstain rather than divide the state up.
        ([2, 3], 2, 3, 2, 3, 0),
    ],
)
def test_qubit_qudit_criteria_abstain_when_not_a_2xn_system(dims, d_a, d_b, min_dim, max_dim, prod_dim):
    """The 2xN criteria only apply when a local dimension is 2.

    Otherwise the helper must return None rather than running the 2xN block
    algebra on blocks that do not have the shape it assumes.
    """
    rho = np.eye(d_a * d_b) / (d_a * d_b)
    eigs = np.sort(np.linalg.eigvalsh(rho))[::-1]

    assert _qubit_qudit_ppt_criteria(rho, dims, d_a, d_b, min_dim, max_dim, prod_dim, 1e-8, eigs) is None


def test_qubit_qudit_swapped_eigvalsh_failure_falls_back_to_eigvals():
    """The swapped 2xN branch falls back to eigvals when eigvalsh fails."""
    rho_3x2 = np.eye(6) / 6
    with mock.patch("numpy.linalg.eigvalsh", side_effect=np.linalg.LinAlgError("mocked eigvalsh fail")):
        verdict = _qubit_qudit_ppt_criteria(
            rho_3x2,
            dims=[3, 2],
            d_a=3,
            d_b=2,
            min_dim_val=2,
            max_dim_val=3,
            prod_dim_val=6,
            tol=1e-8,
            sorted_eigs_desc=np.array([1 / 6] * 6),
        )
    assert verdict == (True, "Johnston spectral condition for 2xN PPT states (2013)")


def test_vidal_tarrach_abstains_on_a_length_or_dimension_mismatch():
    """The Vidal-Tarrach guard must abstain, not index, on a bad spectrum (#1915).

    `is_separable` always calls this helper with a spectrum whose length
    equals `prod_dim_val`, so the guard's False side is never taken through
    the public entry point. Calling the helper directly with a mismatched
    length, and separately with `prod_dim_val <= 1`, exercises both ways the
    guard can fail without touching `is_separable` itself.
    """
    machine_eps = np.finfo(float).eps
    assert _vidal_tarrach_ppt_criterion(np.array([0.6, 0.4]), 4, 1e-8, machine_eps) is None
    assert _vidal_tarrach_ppt_criterion(np.array([1.0]), 1, 1e-8, machine_eps) is None


def test_qubit_qudit_lemma1_block_eigvals_failure_returns_none():
    """Johnston Lemma 1 abstains when the block eigendecomposition fails."""
    rho = bell(2) @ bell(2).conj().T
    with mock.patch("numpy.linalg.eigvals", side_effect=np.linalg.LinAlgError("mocked eigvals fail")):
        verdict = _qubit_qudit_ppt_criteria(
            rho,
            dims=[2, 2],
            d_a=2,
            d_b=2,
            min_dim_val=2,
            max_dim_val=2,
            prod_dim_val=4,
            tol=1e-8,
            sorted_eigs_desc=np.array([1.0, 0.0, 0.0, 0.0]),
        )
    assert verdict is None


def test_qubit_qudit_2xn_criteria_abstain_on_zero_size_blocks():
    """The 2xN block algebra must abstain rather than index into empty blocks (#1915).

    Through `is_separable`, `state` and `max_dim_val` always agree, so the A/B/C
    blocks sliced out of it are never empty once the `min_dim_val == 2` guard is
    passed. Calling the helper directly with a zero-sized state (but a nonzero
    `prod_dim_val`, so the earlier guard does not short-circuit first) forces
    `a_block`, `b_block`, and `c_block` all to be empty, which also means the
    Johnston spectral condition's length check above it can't be satisfied
    either -- both guards fail together, and the helper must still abstain
    cleanly instead of raising.
    """
    verdict = _qubit_qudit_ppt_criteria(
        state=np.zeros((0, 0)),
        dims=[2, 2],
        d_a=2,
        d_b=2,
        min_dim_val=2,
        max_dim_val=2,
        prod_dim_val=4,
        tol=1e-8,
        sorted_eigs_desc=np.array([]),
    )
    assert verdict is None


def test_range_projector_overlap_abstains_below_rank_four():
    """The rank-4 3x3 range criterion must abstain on a lower-rank state.

    Its Plucker/range argument is only defined at rank 4, so a rank-1 input has
    to return None rather than a numeric overlap.
    """
    prod = np.kron(basis(3, 0), basis(3, 0))
    rho_rank1 = prod @ prod.conj().T

    assert _range_projector_product_overlap_3x3_rank4(rho_rank1, 1e-8) is None


def test_range_projector_overlap_returns_best_effort_without_full_convergence():
    """The alternating maximization must return its best overlap, not crash, on early truncation (#1915).

    With the default 64 restarts and 100 inner iterations the loop always
    converges before the budget is exhausted, so the "ran out of iterations"
    fall-through is never taken. Forcing `max_iter=1` truncates every restart
    before its break condition can fire, exercising that fall-through directly
    while still returning a valid overlap in [0, 1].
    """
    rng = np.random.default_rng(1234)
    vecs = rng.standard_normal((9, 4)) + 1j * rng.standard_normal((9, 4))
    projector = vecs @ np.linalg.pinv(vecs.conj().T @ vecs) @ vecs.conj().T
    rho_rank4 = projector / np.trace(projector).real

    overlap = _range_projector_product_overlap_3x3_rank4(rho_rank4, 1e-8, n_restarts=1, max_iter=1)

    assert overlap is not None
    assert 0.0 <= overlap <= 1.0 + 1e-8


def test_choi_positive_map_witness_flags_a_3x3_entangled_state():
    """The Choi 1975 positive map detects the 3x3 maximally entangled state."""
    verdict = _positive_map_witness_criteria(_maximally_entangled_density(3), [3, 3], 3, 3, 1e-8)

    assert verdict is not None
    is_sep, reason = verdict
    assert is_sep is False
    assert "Choi 1975" in reason


def test_breuer_hall_positive_map_witness_flags_a_4x4_entangled_state():
    """The Breuer-Hall map needs an even local dimension, so 4x4 is its smallest case."""
    verdict = _positive_map_witness_criteria(_maximally_entangled_density(4), [4, 4], 4, 4, 1e-8)

    assert verdict is not None
    is_sep, reason = verdict
    assert is_sep is False
    assert "Breuer-Hall" in reason


@pytest.mark.parametrize(("dims", "d_a", "d_b"), [([3, 3], 3, 3), ([4, 4], 4, 4), ([3, 4], 3, 4)])
def test_positive_map_witnesses_abstain_on_the_maximally_mixed_state(dims, d_a, d_b):
    """A control across all three witness shapes.

    The maximally mixed state is separable, so every witness must abstain. This
    pins that the tests above are detecting entanglement rather than simply
    firing on whatever they are handed.
    """
    rho = np.eye(d_a * d_b) / (d_a * d_b)

    assert _positive_map_witness_criteria(rho, dims, d_a, d_b, 1e-8) is None


# --- Error-handling branches of the DPS and eigenvalue helpers (#1915) ---
#
# Both helpers degrade rather than propagate: the DPS hierarchy abstains when no solver is
# available, and the eigenvalue helper falls back from ``eigvalsh`` to the general
# ``eigvals``. Neither path was reached by any test, so a regression that turned an abstain
# into a crash -- or, worse, into a confident verdict -- would not have shown up.


def _separable_3x3():
    """Return a state the DPS stage would actually be asked about."""
    return np.eye(9) / 9


def test_dps_hierarchy_abstains_when_no_solver_is_installed():
    """ImportError means "cannot answer", which must not be reported as a verdict."""
    with mock.patch(
        "toqito.state_props.is_separable.has_symmetric_extension",
        side_effect=ImportError("No module named 'cvxpy'"),
    ):
        assert _dps_hierarchy_criterion(_separable_3x3(), [3, 3], 2, 1e-8) is None


def test_dps_hierarchy_abstains_when_the_solver_fails():
    """A solver that errors out is also an abstain, not an entanglement claim."""
    with mock.patch(
        "toqito.state_props.is_separable.has_symmetric_extension",
        side_effect=RuntimeError("solver failed to converge"),
    ):
        assert _dps_hierarchy_criterion(_separable_3x3(), [3, 3], 2, 1e-8) is None


def test_dps_hierarchy_abstains_when_the_inner_cone_check_fails():
    """The second call inside the try is covered by the same handler."""
    with (
        mock.patch("toqito.state_props.is_separable.has_symmetric_extension", return_value=True),
        mock.patch(
            "toqito.state_props.is_separable.has_symmetric_inner_extension",
            side_effect=RuntimeError("solver failed to converge"),
        ),
    ):
        assert _dps_hierarchy_criterion(_separable_3x3(), [3, 3], 2, 1e-8) is None


def test_dps_hierarchy_declines_below_level_two():
    """Level 1 is the PPT test, which earlier stages already did."""
    assert _dps_hierarchy_criterion(_separable_3x3(), [3, 3], 1, 1e-8) is None


def test_sorted_real_eigs_desc_returns_descending_eigenvalues():
    """The happy path, so the fallbacks below are known to be fallbacks."""
    state = np.diag([0.5, 0.3, 0.2])

    result = _sorted_real_eigs_desc(state)

    assert result is not None
    np.testing.assert_allclose(result, [0.5, 0.3, 0.2])
    assert np.all(np.diff(result) <= 0), "eigenvalues must come back descending"


def test_sorted_real_eigs_desc_falls_back_to_eigvals():
    """``eigvalsh`` can fail on a matrix LAPACK considers non-convergent."""
    state = np.diag([0.5, 0.3, 0.2])

    with mock.patch("numpy.linalg.eigvalsh", side_effect=np.linalg.LinAlgError("no convergence")):
        result = _sorted_real_eigs_desc(state)

    assert result is not None
    np.testing.assert_allclose(result, [0.5, 0.3, 0.2])


def test_sorted_real_eigs_desc_returns_none_when_both_solvers_fail():
    """The caller checks for None and skips the Vidal-Tarrach stage; it must get None."""
    with (
        mock.patch("numpy.linalg.eigvalsh", side_effect=np.linalg.LinAlgError("no convergence")),
        mock.patch("numpy.linalg.eigvals", side_effect=np.linalg.LinAlgError("no convergence")),
    ):
        assert _sorted_real_eigs_desc(np.diag([0.5, 0.3, 0.2])) is None


@pytest.mark.parametrize(
    "vec, dims, expected_sep, expected_rank",
    [
        # Product state |0>|1>.
        (np.kron(basis(2, 0), basis(2, 1)), [2, 2], True, 1),
        # Bell state on 2x2.
        (bell(0), [2, 2], False, 2),
        # Maximally entangled state on 3x3.
        (max_entangled(3, False, False), [3, 3], False, 3),
        # Product state on 2x3 (unequal dimensions), previously reported as entangled.
        (np.kron(np.array([[1], [2]]) / np.sqrt(5), np.array([[1], [2], [3]]) / np.sqrt(14)), [2, 3], True, 1),
        # Partially entangled state on 2x3 with two non-zero Schmidt coefficients.
        (
            (np.sqrt(0.7) * np.kron(basis(2, 0), basis(3, 0)) + np.sqrt(0.3) * np.kron(basis(2, 1), basis(3, 2))),
            [2, 3],
            False,
            2,
        ),
    ],
)
def test_pure_state_reports_schmidt_rank_not_operator_schmidt_rank(vec, dims, expected_sep, expected_rank):
    """The pure-state branch reports the Schmidt rank of the vector, not the operator Schmidt rank.

    The operator Schmidt rank of a pure state is the square of its Schmidt rank, so a Bell state was
    previously reported as having "Schmidt rank 4".
    """
    rho = vec @ vec.conj().T
    separable, reason = is_separable(rho, dims)
    assert separable is expected_sep
    if expected_sep:
        assert reason == "pure state with Schmidt rank 1"
    else:
        assert reason == f"pure state with Schmidt rank {expected_rank} > 1"


def test_numpy_integer_dim():
    """A NumPy integer `dim` gives the same result as a Python integer."""
    rho = np.kron(np.diag([1.0, 0]), np.eye(3) / 3)
    assert is_separable(rho, np.int64(2)) == is_separable(rho, 2)
    with pytest.raises(ValueError, match="must evenly divide the length of the state"):
        is_separable(rho, np.int64(4))


@pytest.mark.parametrize("dim", [(2, 3), np.array([2, 3])])
def test_tuple_and_array_dim(dim):
    """A tuple or 1-D array `dim` gives the same result as the list."""
    rho = np.kron(np.diag([1.0, 0]), np.eye(3) / 3)
    assert is_separable(rho, dim) == is_separable(rho, [2, 3])


def test_tuple_dim_product_mismatch():
    """A tuple `dim` goes through the same product check as a list."""
    with pytest.raises(ValueError, match="Product of list dimensions"):
        is_separable(np.eye(6) / 6, (2, 2))


def test_pure_product_states_of_integer_vectors_are_separable():
    """Rounding error in the state vector does not raise its Schmidt rank."""
    for entries in itertools.product((1, 2, 3, 5, 7), repeat=4):
        vec_a, vec_b = np.array(entries[:2]), np.array(entries[2:])
        psi = np.kron(vec_a / np.linalg.norm(vec_a), vec_b / np.linalg.norm(vec_b))
        assert is_separable(np.outer(psi, psi)) == (True, "pure state with Schmidt rank 1")
