"""Tests for Bell inequality maximization (General and Qubits)."""

import importlib  # For reliable module loading
import itertools
from unittest.mock import MagicMock, patch

import cvxpy
import numpy as np
import pytest

from toqito.state_opt.npa_hierarchy import bell_npa_constraints

# Load the module object to avoid shadowing by the function
bim = importlib.import_module("toqito.state_opt.bell_inequality_max")


@pytest.fixture(name="chsh_fc")
def chsh_fc_fixture():
    """Provide the CHSH inequality coefficients in FC notation."""
    return np.array([[0, 0, 0], [0, 1, 1], [0, 1, -1]])


@pytest.fixture(name="chsh_cg")
def chsh_cg_fixture():
    """Provide the CHSH inequality coefficients in CG notation."""
    return np.array([[0, -1, 0], [-1, 1, 1], [0, 1, -1]])


@pytest.fixture(name="chsh_game_fp")
def chsh_game_fp_fixture():
    """Provide the coefficients for the CHSH *game* winning probability in FP notation."""
    chsh_fp = np.zeros((2, 2, 2, 2))
    chsh_fp[0, 0, 0, 0] = 0.25
    chsh_fp[1, 1, 0, 0] = 0.25
    chsh_fp[0, 0, 0, 1] = 0.25
    chsh_fp[1, 1, 0, 1] = 0.25
    chsh_fp[0, 0, 1, 0] = 0.25
    chsh_fp[1, 1, 1, 0] = 0.25
    chsh_fp[0, 1, 1, 1] = 0.25
    chsh_fp[1, 0, 1, 1] = 0.25
    return chsh_fp


@pytest.fixture(name="i3322_cg")
def i3322_cg_fixture():
    """Provide the coefficients for the I3322 Bell inequality in CG notation."""
    return np.array([[0, 1, 0, 0], [1, -1, -1, -1], [0, -1, -1, 1], [0, -1, 1, 0]])


@pytest.fixture(name="desc_chsh")
def desc_chsh_fixture():
    """Provide the scenario description list for the CHSH inequality/game."""
    return [2, 2, 2, 2]


@pytest.fixture(name="desc_i3322")
def desc_i3322_fixture():
    """Provide the scenario description list for the I3322 inequality."""
    return [2, 2, 3, 3]


RTOL = 1e-4
ATOL = 1e-4

# --- General Solver Tests ---


def test_chsh_fc_classical(chsh_fc, desc_chsh):
    """Test classical maximum for CHSH inequality in FC notation."""
    assert bim.bell_inequality_max(chsh_fc, desc_chsh, "fc", "classical") == pytest.approx(2.0, abs=ATOL)


@pytest.mark.skipif(cvxpy.CLARABEL not in cvxpy.installed_solvers(), reason="SCS solver not installed.")
def test_chsh_fc_quantum(chsh_fc, desc_chsh):
    """Test quantum maximum (Tsirelson bound) for CHSH inequality in FC notation."""
    expected = 2 * np.sqrt(2)
    assert bim.bell_inequality_max(chsh_fc, desc_chsh, "fc", "quantum", tol=1e-7) == pytest.approx(
        expected, rel=RTOL, abs=ATOL
    )


@pytest.mark.skipif(cvxpy.CLARABEL not in cvxpy.installed_solvers(), reason="SCS solver not installed.")
def test_chsh_fc_nosignal(chsh_fc, desc_chsh):
    """Test no-signalling maximum for CHSH inequality in FC notation."""
    assert bim.bell_inequality_max(chsh_fc, desc_chsh, "fc", "nosignal", tol=1e-9) == pytest.approx(4.0, abs=5e-5)


def test_chsh_cg_classical(chsh_cg, desc_chsh):
    """Test classical maximum for CHSH inequality in CG notation."""
    assert bim.bell_inequality_max(chsh_cg, desc_chsh, "cg", "classical") == pytest.approx(0.0, abs=ATOL)


@pytest.mark.skipif(cvxpy.CLARABEL not in cvxpy.installed_solvers(), reason="SCS solver not installed.")
def test_chsh_cg_quantum(chsh_cg, desc_chsh):
    """Test quantum maximum for CHSH inequality in CG notation."""
    expected = 1 / np.sqrt(2) - 0.5
    assert bim.bell_inequality_max(chsh_cg, desc_chsh, "cg", "quantum", tol=1e-7) == pytest.approx(
        expected, rel=RTOL, abs=ATOL
    )


@pytest.mark.skipif(cvxpy.CLARABEL not in cvxpy.installed_solvers(), reason="SCS solver not installed.")
def test_chsh_cg_nosignal(chsh_cg, desc_chsh):
    """Test no-signalling maximum for CHSH inequality in CG notation."""
    assert bim.bell_inequality_max(chsh_cg, desc_chsh, "cg", "nosignal", tol=1e-9) == pytest.approx(0.5, abs=ATOL)


def test_chsh_game_fp_classical(chsh_game_fp, desc_chsh):
    """Test classical maximum for CHSH game winning probability in FP notation."""
    assert bim.bell_inequality_max(chsh_game_fp, desc_chsh, "fp", "classical") == pytest.approx(0.75, abs=ATOL)


@pytest.mark.skipif(cvxpy.CLARABEL not in cvxpy.installed_solvers(), reason="SCS solver not installed.")
def test_chsh_game_fp_quantum(chsh_game_fp, desc_chsh):
    """Test quantum maximum for CHSH game winning probability in FP notation."""
    expected = (1 + 1 / np.sqrt(2)) / 2
    assert bim.bell_inequality_max(chsh_game_fp, desc_chsh, "fp", "quantum", k="1+ab", tol=1e-7) == pytest.approx(
        expected, rel=RTOL, abs=ATOL
    )


@pytest.mark.skipif(cvxpy.CLARABEL not in cvxpy.installed_solvers(), reason="SCS solver not installed.")
def test_chsh_game_fp_nosignal(chsh_game_fp, desc_chsh):
    """Test no-signalling maximum for CHSH game winning probability in FP notation."""
    assert bim.bell_inequality_max(chsh_game_fp, desc_chsh, "fp", "nosignal", tol=1e-9) == pytest.approx(1.0, abs=ATOL)


def test_i3322_cg_classical(i3322_cg, desc_i3322):
    """Test classical maximum for I3322 inequality in CG notation."""
    assert bim.bell_inequality_max(i3322_cg, desc_i3322, "cg", "classical") == pytest.approx(1.0, abs=ATOL)


@pytest.mark.skipif(cvxpy.CLARABEL not in cvxpy.installed_solvers(), reason="SCS solver not installed.")
@pytest.mark.parametrize(
    "k_level, expected_val",
    [
        (1, 1.3660254),
        ("1+ab", 1.2514709),
        (2, 1.2509397),
    ],
)
def test_i3322_cg_quantum(i3322_cg, desc_i3322, k_level, expected_val):
    """Quantum upper bounds for I3322 at NPA levels 1, 1+AB and 2 match the values reported by NPA."""
    sdp_tol = 1e-7
    assert bim.bell_inequality_max(i3322_cg, desc_i3322, "cg", "quantum", k=k_level, tol=sdp_tol) == pytest.approx(
        expected_val, rel=RTOL, abs=ATOL
    )


@pytest.mark.skipif(cvxpy.CLARABEL not in cvxpy.installed_solvers(), reason="SCS solver not installed.")
def test_i3322_cg_nosignal(i3322_cg, desc_i3322):
    """Test no-signalling maximum for I3322 inequality in CG notation."""
    assert bim.bell_inequality_max(i3322_cg, desc_i3322, "cg", "nosignal", tol=1e-9) == pytest.approx(2.0, abs=ATOL)


@pytest.mark.skipif(cvxpy.CLARABEL not in cvxpy.installed_solvers(), reason="SCS solver not installed.")
@pytest.mark.parametrize("k_level", [1, "1+ab"])
def test_quantum_forbids_negative_probability(k_level):
    """Maximizing -p(1,1|0,0) gives 0: every full probability is non-negative at any NPA level."""
    coefficients = np.zeros((2, 2, 2, 2))
    coefficients[1, 1, 0, 0] = -1
    assert bim.bell_inequality_max(coefficients, [2, 2, 2, 2], "fp", "quantum", k=k_level) == pytest.approx(
        0.0, abs=ATOL
    )


@pytest.mark.skipif(cvxpy.CLARABEL not in cvxpy.installed_solvers(), reason="SCS solver not installed.")
def test_quantum_level_one_bounded_by_nosignal():
    """The level 1 quantum bound never exceeds the no-signalling value."""
    coefficients = np.random.default_rng(0).normal(size=(2, 2, 2, 2))
    quantum = bim.bell_inequality_max(coefficients, [2, 2, 2, 2], "fp", "quantum", k=1)
    nosignal = bim.bell_inequality_max(coefficients, [2, 2, 2, 2], "fp", "nosignal")
    assert quantum <= nosignal + ATOL


def test_classical_swap_fc():
    """Test classical max is invariant under swapping Alice/Bob roles (FC notation)."""
    desc_32 = [2, 2, 3, 2]
    dummy_fc_32 = np.array([[0, 0, 0], [0, 1, 1], [0, 1, -1], [0, -1, 1]])
    val_no_swap = bim.bell_inequality_max(dummy_fc_32, desc_32, "fc", "classical")

    desc_23 = [2, 2, 2, 3]
    dummy_fc_23 = dummy_fc_32.T
    val_swap = bim.bell_inequality_max(dummy_fc_23, desc_23, "fc", "classical")

    assert val_swap == pytest.approx(val_no_swap, abs=ATOL)


def test_classical_swap_fp():
    """Test classical max is invariant under swapping Alice/Bob roles (FP notation, non-binary)."""
    desc_swap = [2, 3, 2, 1]
    dummy_fp_swap = np.random.rand(2, 3, 2, 1)
    sum_ab = np.sum(dummy_fp_swap, axis=(0, 1), keepdims=True)
    sum_ab[sum_ab == 0] = 1
    dummy_fp_swap /= sum_ab

    val_swap = bim.bell_inequality_max(dummy_fp_swap, desc_swap, "fp", "classical")

    desc_noswap = [3, 2, 1, 2]
    dummy_fp_noswap = np.transpose(dummy_fp_swap, (1, 0, 3, 2))
    val_noswap = bim.bell_inequality_max(dummy_fp_noswap, desc_noswap, "fp", "classical")

    assert val_swap == pytest.approx(val_noswap, abs=ATOL)


def test_invalid_notation(chsh_fc, desc_chsh):
    """Test ValueError is raised for invalid notation string."""
    with pytest.raises(ValueError, match="Invalid notation"):
        bim.bell_inequality_max(chsh_fc, desc_chsh, "invalid", "classical")


def test_invalid_mtype(chsh_fc, desc_chsh):
    """Test ValueError is raised for invalid mtype string."""
    with pytest.raises(ValueError, match="Invalid mtype"):
        bim.bell_inequality_max(chsh_fc, desc_chsh, "fc", "invalid_type")


@pytest.mark.skipif(cvxpy.CLARABEL not in cvxpy.installed_solvers(), reason="SCS solver not installed.")
def test_quantum_infeasible_setup_via_call():
    """Test solver detects infeasibility when manually added constraints make it so."""
    desc = [2, 2, 1, 1]
    coeffs_cg = np.array([[0, 0], [0, 1]])

    cg_dim = ((desc[0] - 1) * desc[2] + 1, (desc[1] - 1) * desc[3] + 1)
    p_var = cvxpy.Variable(cg_dim, name="p_infeas_test")
    objective = cvxpy.Maximize(cvxpy.sum(cvxpy.multiply(coeffs_cg, p_var)))

    constraints = [p_var[0, 0] == 1, p_var[1, 1] >= 1.1]
    try:
        constraints += bell_npa_constraints(p_var, desc, k=1)
    except ValueError:
        pytest.fail("NPA constraint generation failed unexpectedly.")

    problem = cvxpy.Problem(objective, constraints)
    problem.solve(solver=cvxpy.CLARABEL)

    assert problem.status in [cvxpy.INFEASIBLE, cvxpy.INFEASIBLE_INACCURATE]


def test_classical_nonbinary_fc_input_error():
    """Test ValueError for classical calculation with FC notation and non-binary outputs."""
    desc = [3, 2, 2, 2]
    dummy_fc = np.array([[0, 0, 0], [0, 1, 1], [0, 1, -1]])
    with pytest.raises(ValueError, match="Notation conversion failed for non-binary scenario"):
        bim.bell_inequality_max(dummy_fc, desc, "fc", "classical")


def test_classical_no_bob_inputs():
    """Test classical calculation when Bob has zero inputs (mb=0)."""
    desc_2x2_mb0 = [2, 2, 2, 0]
    coeffs_fc = np.array([[0], [1], [-1]])
    val_fc = bim.bell_inequality_max(coeffs_fc, desc_2x2_mb0, "fc", "classical")
    expected_fc = coeffs_fc[0, 0] + np.sum(np.abs(coeffs_fc[1:, 0]))
    assert val_fc == pytest.approx(expected_fc, abs=ATOL)

    desc_gen_mb0 = [3, 2, 2, 0]
    coeffs_fp_gen = np.zeros((3, 2, 2, 0))
    val_fp = bim.bell_inequality_max(coeffs_fp_gen, desc_gen_mb0, "fp", "classical")
    assert val_fp == pytest.approx(0.0, abs=ATOL)


def test_classical_no_alice_inputs():
    """Test classical calculation when Alice has zero inputs (ma=0)."""
    desc_2x2_ma0 = [2, 2, 0, 2]
    coeffs_fc = np.array([[0, 1, -1]])
    val_fc = bim.bell_inequality_max(coeffs_fc, desc_2x2_ma0, "fc", "classical")
    expected_fc = coeffs_fc[0, 0] + np.sum(np.abs(coeffs_fc[0, 1:]))
    assert val_fc == pytest.approx(expected_fc, abs=ATOL)

    desc_gen_ma0 = [2, 3, 0, 2]
    coeffs_fp_gen = np.zeros((2, 3, 0, 2))
    val_fp = bim.bell_inequality_max(coeffs_fp_gen, desc_gen_ma0, "fp", "classical")
    assert val_fp == pytest.approx(0.0, abs=ATOL)


def test_classical_binary_ma0_fp():
    """Test classical calculation with ma=0 using FP notation for a specific case."""
    desc_ma0 = [2, 2, 0, 2]
    coeffs_fp = np.zeros((2, 2, 0, 2))
    coeffs_fp[0, 0, :, 0] = 0.5  # p(00|_, 0) = 0.5
    coeffs_fp[1, 1, :, 0] = 0.5  # p(11|_, 0) = 0.5
    coeffs_fp[0, 1, :, 1] = 0.5  # p(01|_, 1) = 0.5
    coeffs_fp[1, 0, :, 1] = 0.5  # p(10|_, 1) = 0.5
    assert bim.bell_inequality_max(coeffs_fp, desc_ma0, "fp", "classical") == pytest.approx(0.0, abs=ATOL)


def test_classical_binary_mb0_cg():
    """Test classical calculation with mb=0 using CG notation."""
    desc_mb0 = [2, 2, 2, 0]
    coeffs_cg = np.array([[0], [-1], [1]])  # pA(0|0)=-1, pA(0|1)=1
    assert bim.bell_inequality_max(coeffs_cg, desc_mb0, "cg", "classical") == pytest.approx(1.0, abs=ATOL)


@pytest.mark.parametrize("desc", [[2, 2, 2, 2], [3, 2, 2, 3], [1, 3, 2, 2], [4, 3, 3, 1]])
def test_cg_to_fp_map_matches_behavior_conversion(desc):
    """The per-party maps reproduce every full probability of a Collins-Gisin behavior."""
    oa, ob, ma, mb = desc
    behavior = np.random.default_rng(3).normal(size=((oa - 1) * ma + 1, (ob - 1) * mb + 1))
    expected = bim._cg_to_fp(behavior, desc, behavior=True)  # Axes (a, b, x, y).
    full = bim._cg_to_fp_map(oa, ma) @ behavior @ bim._cg_to_fp_map(ob, mb).T  # Rows (x, a), columns (y, b).
    np.testing.assert_allclose(full, expected.transpose(2, 0, 3, 1).reshape(ma * oa, mb * ob), atol=1e-12)


@pytest.mark.skipif(cvxpy.CLARABEL not in cvxpy.installed_solvers(), reason="SCS solver not installed.")
def test_nosignal_oa1():
    """Test no-signalling calculation when Alice has only one output (oa=1)."""
    desc = [1, 2, 2, 2]
    coeffs_cg = np.array([[1, 0.5, 0.5]])
    assert bim.bell_inequality_max(coeffs_cg, desc, "cg", "nosignal", tol=1e-9) == pytest.approx(2.0, abs=ATOL)


@pytest.mark.skipif(cvxpy.CLARABEL not in cvxpy.installed_solvers(), reason="SCS solver not installed.")
def test_nosignal_ob1():
    """Test no-signalling calculation when Bob has only one output (ob=1)."""
    desc = [2, 1, 2, 2]
    coeffs_cg = np.array([[1], [0.5], [0.5]])
    assert bim.bell_inequality_max(coeffs_cg, desc, "cg", "nosignal", tol=1e-9) == pytest.approx(2.0, abs=ATOL)


@pytest.mark.skipif(cvxpy.CLARABEL not in cvxpy.installed_solvers(), reason="SCS solver not installed.")
def test_nosignal_fc_nonbinary_error():
    """Test ValueError for no-signalling calculation with FC notation and non-binary outputs."""
    desc = [3, 2, 2, 2]
    dummy_fc = np.array([[0, 0, 0], [0, 1, 1], [0, 1, -1]])
    with pytest.raises(ValueError, match="Notation conversion failed: 'fc' notation is only supported"):
        bim.bell_inequality_max(dummy_fc, desc, "fc", "nosignal")


@pytest.mark.skipif(cvxpy.CLARABEL not in cvxpy.installed_solvers(), reason="SCS solver not installed.")
def test_quantum_fc_nonbinary_error():
    """Test ValueError for quantum calculation with FC notation and non-binary outputs."""
    desc = [3, 2, 2, 2]
    dummy_fc = np.array([[0, 0, 0], [0, 1, 1], [0, 1, -1]])
    with pytest.raises(ValueError, match="Notation conversion failed: 'fc' notation is only supported"):
        bim.bell_inequality_max(dummy_fc, desc, "fc", "quantum")


@pytest.mark.skipif(cvxpy.CLARABEL not in cvxpy.installed_solvers(), reason="SCS solver not installed.")
def test_quantum_invalid_k_error(chsh_cg, desc_chsh):
    """Test ValueError is raised for invalid NPA level 'k' inputs."""
    with pytest.raises(ValueError, match="Invalid NPA level k=-1"):
        bim.bell_inequality_max(chsh_cg, desc_chsh, "cg", "quantum", k=-1)
    with pytest.raises(ValueError, match=r"Invalid NPA level k='invalid_level'"):
        bim.bell_inequality_max(chsh_cg, desc_chsh, "cg", "quantum", k="invalid_level")
    with pytest.raises(ValueError, match=r"Invalid NPA level k='1\+abc'"):
        bim.bell_inequality_max(chsh_cg, desc_chsh, "cg", "quantum", k="1+abc")


def test_classical_cg_conversion_error(desc_chsh):
    """Test ValueError for classical calculation if CG coefficients have wrong shape (binary)."""
    invalid_coeffs_cg = np.zeros((3, 4))  # Correct shape is (3, 3)
    with pytest.raises(ValueError, match="Notation conversion failed for binary scenario: CG coefficient shape"):
        bim.bell_inequality_max(invalid_coeffs_cg, desc_chsh, "cg", "classical")


def test_classical_nonbinary_cg_conversion_error():
    """Test ValueError for classical calculation if CG coefficients have wrong shape (non-binary)."""
    desc_nonbin = [3, 2, 2, 2]
    invalid_coeffs_cg = np.zeros((5, 4))  # Correct shape is (5, 3)
    with pytest.raises(ValueError, match="Notation conversion failed for non-binary scenario: CG coefficient shape"):
        bim.bell_inequality_max(invalid_coeffs_cg, desc_nonbin, "cg", "classical")


def test_classical_binary_fp_conversion_error(desc_chsh):
    """Test ValueError for classical calculation if FP coefficients have wrong shape (binary)."""
    invalid_coeffs_fp = np.zeros((2, 2, 3, 2))  # Correct shape is (2, 2, 2, 2)
    with pytest.raises(ValueError, match="Notation conversion failed for binary scenario: FP coefficient shape"):
        bim.bell_inequality_max(invalid_coeffs_fp, desc_chsh, "fp", "classical")


def test_classical_nonbinary_ob1():
    """Test classical calculation with non-binary Alice and ob=1 using FP."""
    desc = [2, 1, 2, 2]
    coeffs_fp = np.zeros((2, 1, 2, 2))
    coeffs_fp[0, 0, 0, 0] = 1
    coeffs_fp[0, 0, 1, 1] = 1
    assert bim.bell_inequality_max(coeffs_fp, desc, "fp", "classical") == pytest.approx(2.0, abs=ATOL)

    coeffs_fp_2 = np.zeros((2, 1, 2, 2))
    coeffs_fp_2[0, 0, 0, 0] = 0.8
    coeffs_fp_2[1, 0, 0, 0] = 0.2
    coeffs_fp_2[0, 0, 1, 1] = 1.0
    assert bim.bell_inequality_max(coeffs_fp_2, desc, "fp", "classical") == pytest.approx(1.8, abs=ATOL)


def test_classical_empty_fp():
    """Test classical calculation returns 0.0 if FP tensor is empty (ma=0 or mb=0)."""
    desc_ma0 = [2, 3, 0, 2]
    coeffs_fp_ma0 = np.zeros((2, 3, 0, 2))
    assert bim.bell_inequality_max(coeffs_fp_ma0, desc_ma0, "fp", "classical") == pytest.approx(0.0, abs=ATOL)

    desc_mb0 = [3, 2, 2, 0]
    coeffs_fp_mb0 = np.zeros((3, 2, 2, 0))
    assert bim.bell_inequality_max(coeffs_fp_mb0, desc_mb0, "fp", "classical") == pytest.approx(0.0, abs=ATOL)


def test_classical_nonbinary_fp_dense():
    """Test classical calculation runs with dense, random, non-binary FP coefficients."""
    desc_nonbin = [3, 2, 2, 2]
    coeffs_fp = np.random.rand(3, 2, 2, 2)
    sum_ab = np.sum(coeffs_fp, axis=(0, 1), keepdims=True)
    sum_ab[sum_ab == 0] = 1
    coeffs_fp /= sum_ab
    result = bim.bell_inequality_max(coeffs_fp, desc_nonbin, "fp", "classical")
    assert isinstance(result, float)
    assert result >= 0


@pytest.mark.skipif(cvxpy.CLARABEL not in cvxpy.installed_solvers(), reason="SCS solver not installed.")
def test_nosignal_cg_shape_error(desc_chsh):
    """Test ValueError for no-signalling calculation if CG coefficients have wrong shape."""
    invalid_coeffs_cg = np.zeros((3, 4))  # Correct shape is (3, 3)
    with pytest.raises(ValueError, match="Coefficient shape"):
        bim.bell_inequality_max(invalid_coeffs_cg, desc_chsh, "cg", "nosignal")


@pytest.mark.skipif(cvxpy.CLARABEL not in cvxpy.installed_solvers(), reason="SCS solver not installed.")
def test_quantum_cg_shape_error(desc_chsh):
    """Test ValueError for quantum calculation if CG coefficients have wrong shape."""
    invalid_coeffs_cg = np.zeros((3, 4))  # Correct shape is (3, 3)
    with pytest.raises(ValueError, match="Coefficient shape"):
        bim.bell_inequality_max(invalid_coeffs_cg, desc_chsh, "cg", "quantum")


def test_classical_fc_shape_error(desc_chsh):
    """Test ValueError for classical calculation if FC coefficients have wrong shape."""
    invalid_coeffs_fc = np.zeros((3, 4))  # Correct shape is (3, 3)
    with pytest.raises(ValueError, match="Notation conversion failed for binary scenario: FC coefficient shape"):
        bim.bell_inequality_max(invalid_coeffs_fc, desc_chsh, "fc", "classical")


def test_classical_nonbinary_fp_shape_error():
    """Test ValueError for classical calculation if non-binary FP coefficients have wrong shape."""
    desc_nonbin = [3, 2, 2, 2]
    invalid_coeffs_fp = np.zeros((3, 2, 3, 2))  # Correct shape is (3, 2, 2, 2)
    with pytest.raises(ValueError, match="Notation conversion failed for non-binary scenario: FP coefficient shape"):
        bim.bell_inequality_max(invalid_coeffs_fp, desc_nonbin, "fp", "classical")


def test_classical_nonbinary_swap_triggered():
    """Test classical non-binary calculation executes when party swap is triggered."""
    desc = [2, 3, 1, 2]
    coeffs_fp = np.random.rand(2, 3, 1, 2)
    sum_ab = np.sum(coeffs_fp, axis=(0, 1), keepdims=True)
    sum_ab[sum_ab == 0] = 1
    coeffs_fp /= sum_ab
    result = bim.bell_inequality_max(coeffs_fp, desc, "fp", "classical")
    assert isinstance(result, float)


# --- MOCKED TESTS---


@pytest.mark.parametrize(
    "mtype, status",
    [
        ("nosignal", cvxpy.INFEASIBLE),
        ("nosignal", cvxpy.UNBOUNDED),
        ("quantum", cvxpy.INFEASIBLE_INACCURATE),
        ("quantum", cvxpy.UNBOUNDED_INACCURATE),
    ],
)
def test_non_optimal_solver_status_raises(chsh_cg, desc_chsh, mtype, status):
    """A solve that ends infeasible or unbounded is reported as an error (mocked solver)."""
    mock_problem = MagicMock(spec=cvxpy.Problem)
    mock_problem.solve.return_value = None
    mock_problem.status = status

    with patch("cvxpy.Problem", return_value=mock_problem):
        with pytest.raises(ValueError, match=f"did not solve successfully \\(status: {status}\\)"):
            bim.bell_inequality_max(chsh_cg, desc_chsh, "cg", mtype)


@pytest.mark.skipif(cvxpy.CLARABEL not in cvxpy.installed_solvers(), reason="SCS solver not installed.")
def test_quantum_npa_error(chsh_cg, desc_chsh):
    """Test ValueError is raised if bell_npa_constraints fails."""
    # PATCH THE MODULE ALIAS
    with patch.object(bim, "bell_npa_constraints", side_effect=ValueError("Mock NPA Error")):
        with pytest.raises(ValueError, match="Error generating NPA constraints: Mock NPA Error"):
            bim.bell_inequality_max(chsh_cg, desc_chsh, "cg", "quantum", k=1)


@pytest.mark.parametrize("mtype", ["quantum", "nosignal"])
def test_solver_error_raises(chsh_cg, desc_chsh, mtype):
    """A solver error is reported rather than mapped to an infinite value (mocked solver)."""
    mock_problem = MagicMock(spec=cvxpy.Problem)
    mock_problem.solve.return_value = None
    mock_problem.status = cvxpy.SOLVER_ERROR

    with patch("cvxpy.Problem", return_value=mock_problem):
        with pytest.raises(ValueError, match="did not solve successfully"):
            bim.bell_inequality_max(chsh_cg, desc_chsh, "cg", mtype)


@pytest.mark.skipif(cvxpy.CLARABEL not in cvxpy.installed_solvers(), reason="SCS solver not installed.")
def test_nosignal_fp_conversion_internal_error(desc_chsh):
    """Test catching internal ValueError from fp_to_cg in nosignal path."""
    dummy_fp_coeffs = np.zeros((2, 2, 2, 2))
    # PATCH THE MODULE ALIAS
    with patch.object(bim, "_fp_to_cg", side_effect=ValueError("Internal fp_to_cg error")):
        with pytest.raises(ValueError, match="Notation conversion failed: Internal fp_to_cg error"):
            bim.bell_inequality_max(dummy_fp_coeffs, desc_chsh, "fp", "nosignal")


@pytest.mark.skipif(cvxpy.CLARABEL not in cvxpy.installed_solvers(), reason="SCS solver not installed.")
def test_quantum_fc_conversion_internal_error(chsh_fc, desc_chsh):
    """Test catching internal ValueError from fc_to_cg in quantum path."""
    # PATCH THE MODULE ALIAS
    with patch.object(bim, "_fc_to_cg", side_effect=ValueError("Internal fc_to_cg error")):
        with pytest.raises(ValueError, match="Notation conversion failed: Internal fc_to_cg error"):
            bim.bell_inequality_max(chsh_fc, desc_chsh, "fc", "quantum")


def _deterministic_cg_behavior(alice_outputs, bob_outputs, desc):
    """Return the Collins-Gisin behavior of the deterministic strategy with the given answers."""
    oa, ob, ma, mb = desc
    alice = np.array([[alice_outputs[x] == a for a in range(oa - 1)] for x in range(ma)], dtype=float).reshape(-1)
    bob = np.array([[bob_outputs[y] == b for b in range(ob - 1)] for y in range(mb)], dtype=float).reshape(-1)
    return np.outer(np.concatenate([[1.0], alice]), np.concatenate([[1.0], bob]))


def _brute_force_classical(coefficients, desc, notation):
    """Maximize the functional over every deterministic strategy, one strategy at a time."""
    oa, ob, ma, mb = desc
    values = []
    for alice_outputs in itertools.product(range(oa), repeat=ma):
        for bob_outputs in itertools.product(range(ob), repeat=mb):
            if notation == "fp":
                values.append(
                    sum(coefficients[alice_outputs[x], bob_outputs[y], x, y] for x in range(ma) for y in range(mb))
                )
            else:
                values.append(np.sum(coefficients * _deterministic_cg_behavior(alice_outputs, bob_outputs, desc)))
    return max(values)


@pytest.mark.parametrize("desc", [[3, 3, 2, 2], [3, 2, 2, 3], [2, 3, 3, 2], [4, 3, 2, 2], [3, 3, 3, 3], [2, 2, 3, 2]])
@pytest.mark.parametrize("notation", ["fp", "cg"])
def test_classical_matches_brute_force(desc, notation):
    """The classical value equals the best deterministic strategy, including for more than two outputs."""
    oa, ob, ma, mb = desc
    rng = np.random.default_rng(2045)
    shape = tuple(desc) if notation == "fp" else ((oa - 1) * ma + 1, (ob - 1) * mb + 1)
    for _ in range(3):
        coefficients = rng.normal(size=shape)
        assert bim.bell_inequality_max(coefficients, desc, notation, "classical") == pytest.approx(
            _brute_force_classical(coefficients, desc, notation), abs=1e-12
        )


def test_classical_nonbinary_cg_marginals_without_bob_inputs():
    """Alice's marginal terms count when Bob has no inputs, in a scenario with three outputs."""
    desc = [3, 3, 2, 0]
    # Rows: constant, then outputs 0 and 1 for question 0, then outputs 0 and 1 for question 1. Output 2 scores zero.
    coeffs_cg = np.array([[0.5], [-1.0], [2.0], [-3.0], [-4.0]])
    assert bim.bell_inequality_max(coeffs_cg, desc, "cg", "classical") == pytest.approx(2.5, abs=ATOL)


# --- Qubit Solver Tests ---


@pytest.mark.slow
def test_bell_inequality_max_qubits_i3322():
    """Test bell_inequality_max_qubits with I3322 inequality (slow SDP)."""
    result = bim.bell_inequality_max_qubits(
        np.array([[1, 1, -1], [1, 1, 1], [-1, 1, 0]]),
        np.array([0, -1, 0]),
        np.array([-1, -2, 0]),
        np.array([0, 1]),
        np.array([0, 1]),
    )
    assert pytest.approx(result, 0.01) == 0.250


def test_bell_inequality_max_qubits_chsh():
    """Test bell_inequality_max_qubits with CHSH inequality."""
    result = bim.bell_inequality_max_qubits(
        np.array([[1, 1], [1, -1]]),
        np.array([0, 0]),
        np.array([0, 0]),
        np.array([1, -1]),
        np.array([1, -1]),
    )
    assert pytest.approx(result, 0.01) == 2 * np.sqrt(2)


@pytest.mark.parametrize(
    "joint_coe, a_coe, b_coe, a_val, b_val",
    [
        (
            np.array([[1, 1, -1], [1, 1, 1], [-1, 1, 0]]),
            np.array([0, -1, 0]),
            np.array([-1, -2, 0]),
            np.array([0, 1, 0]),
            np.array([0, 1, 0]),
        )
    ],
)
def test_bell_inequality_max_qubits_invalid(joint_coe, a_coe, b_coe, a_val, b_val):
    """Test bell_inequality_max_qubits raises ValueError when the measurement outcome arrays do not have length 2.

    This test ensures that the function correctly raises the ValueError.
    """
    with pytest.raises(ValueError):
        bim.bell_inequality_max_qubits(joint_coe, a_coe, b_coe, a_val, b_val)


@pytest.mark.parametrize(
    "joint_coe, a_coe, b_coe, a_val, b_val, expected",
    [(np.zeros((1, 1)), np.zeros(1), np.zeros(1), np.array([0, 1]), np.array([0, 1]), 0.0)],
)
def test_bell_inequality_max_qubits_degenerate(joint_coe, a_coe, b_coe, a_val, b_val, expected):
    """Test bell_inequality_max_qubits for the degenerate case where all coefficient values are zero.

    In this case, the objective matrix is zero and the SDP should yield 0.
    """
    result = bim.bell_inequality_max_qubits(joint_coe, a_coe, b_coe, a_val, b_val)
    assert pytest.approx(result, 0.01) == expected


# Edge case: minimal measurement settings (m = 1) with nonzero joint coefficient.
minimal_joint_coe = np.array([[1]])
minimal_a_coe = np.array([0])
minimal_b_coe = np.array([0])


@pytest.mark.parametrize(
    "joint_coe, a_coe, b_coe, a_val, b_val",
    [(minimal_joint_coe, minimal_a_coe, minimal_b_coe, np.array([0, 1]), np.array([0, 1]))],
)
def test_bell_inequality_max_qubits_minimal(joint_coe, a_coe, b_coe, a_val, b_val):
    """Test bell_inequality_max_qubits on a minimal measurement settings (m = 1) case with nonzero joint coefficient.

    Since the exact optimal value is non-trivial to calculate by hand,
    this test ensures the function returns a finite, non-negative float.
    """
    result = bim.bell_inequality_max_qubits(joint_coe, a_coe, b_coe, a_val, b_val)
    assert isinstance(result, float)
    assert result >= 0


@pytest.mark.parametrize("shape", [(2, 3), (3, 2)])
def test_bell_inequality_max_qubits_rectangular_coefficients(shape):
    """The equal-settings implementation must reject rectangular joint coefficients."""
    with pytest.raises(ValueError, match="square"):
        bim.bell_inequality_max_qubits(
            np.ones(shape), np.zeros(shape[0]), np.zeros(shape[1]), np.array([1, -1]), np.array([1, -1])
        )
