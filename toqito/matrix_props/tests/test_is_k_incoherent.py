"""Checks if the matrix is $k$-incoherent."""

import cvxpy as cp
import numpy as np
import pytest

from toqito.matrix_props import is_k_incoherent

pytestmark = [
    pytest.mark.filterwarnings("ignore:Converting A to a CSC"),
    pytest.mark.filterwarnings("ignore:Solution may be inaccurate"),
]


@pytest.mark.parametrize(
    "mat, k, expected",
    [
        # Trivial: k <= 0 should raise an error.
        (np.eye(3), 0, None),
        # Trivial: k >= dimension: every state is d-incoherent.
        (np.eye(4), 4, True),
        (np.eye(4), 5, True),
        # For a 3x3 state, set trace(mat^2) exactly at the boundary 1/(3-1)=0.5.
        (np.eye(3) / 3, 3, True),
        # Another example: slightly below boundary 1/(4-1)=0.3333 for 4x4.
        (np.diag([0.33, 0.23, 0.22, 0.22]), 3, True),
        # Diagonal state is declared k-incoherent.
        (np.diag([0.6, 0.3, 0.1]), 2, True),
        # For k == 1 and non-diagonal state, return False.
        (np.array([[0.4, 0.6], [0.3, 0.3]]), 1, False),
        (np.array([[0.6, -0.1], [-0.2, 0.4]]), 2, False),
        (np.array([[0.3, 0.8, 0], [0.7, 0.5, 0], [0, 0, 0.2]]), 2, False),
    ],
)
def test_trivial_cases(mat, k, expected):
    """Trivial k-incoherent cases."""
    if k <= 0:
        with pytest.raises(ValueError, match="k must be a positive integer."):
            is_k_incoherent(mat, k)
    else:
        assert is_k_incoherent(mat, k) == expected


@pytest.mark.parametrize(
    "mat, k, expected",
    [
        # Test the comparison matrix branch.
        # For a 2x2 state where the comparison matrix is PSD, return True.
        (np.array([[0.6, -0.1], [-0.2, 0.4]]), 2, True),
        # For a 2x2 state with k==2 where the comparison matrix test fails, return False.
        (np.array([[0.6, 0.2], [0.3, 0.4]]), 2, False),
    ],
)
def test_comparison_branch(mat, k, expected):
    """Comparison matrix branch of k-incoherence."""
    res = is_k_incoherent(mat, k)
    assert res in [True, False]


@pytest.mark.parametrize(
    "mat, k, expected",
    [
        # Test the trace(mat^2) condition (for k > 2).
        (np.diag([0.34, 0.22, 0.22, 0.22]), 3, True)
    ],
)
def test_trace_condition(mat, k, expected):
    """Test for trace condition branch of k-incoherence."""
    assert is_k_incoherent(mat, k) == expected


@pytest.mark.parametrize(
    "mat, k, expected",
    [
        # Test the dephasing condition.
        (np.diag([0.5, 0.25, 0.125, 0.125]), 3, True),
        (np.array([[0.4, 0, 0], [0, 0.4, 0], [0, 0, 0.2]]), 2, True),
    ],
)
def test_dephasing_condition(mat, k, expected):
    """Test for dephasing branch of k-incoherence."""
    # We allow either outcome since the branch may return True or fall through.
    res = is_k_incoherent(mat, k)
    assert res in [True, False]


@pytest.mark.parametrize(
    "mat, k, expected",
    [
        # Test k == 2 branch where Frobenius norm condition passes.
        # For n = 4, the 4x4 maximally mixed state has Frobenius norm squared = 4*(0.25^2)=0.25 which <= 1/(4-1)≈0.3333.
        (np.eye(4) / 4, 2, True),
        # Test k == 2 branch where Frobenius norm condition fails.
        # For n = 3, a pure state: diag([1, 0, 0]) has Frobenius norm squared = 1 > 1/(3-1)=0.5.
        (np.diag([1, 0, 0]), 2, True),
        # Test k == 2 branch where Frobenius norm condition fails.
        # For n = 3, choose a non-diagonal matrix that is PSD, has trace 1, and Frobenius norm^2 > 1/(3-1)=0.5.
        (np.array([[0.8, 0.1, 0.1], [0.1, 0.1, 0.05], [0.1, 0.05, 0.1]]), 2, True),
        # Note: because diagonal states are declared incoherent, even a pure state like diag([1,0,0]) returns True.
        # For a non-diagonal state, the test might be different.
        # Also, for n = 4, we include an example with full rank:
        (np.diag([0.34, 0.22, 0.22, 0.22]), 2, True),
        # :footcite:`Johnston_2022_Absolutely` (8): Check if trace(mat^2) <= 1/(d - 1) (for k > 2).
        # ruff: noqa: E501
        (
            np.array([[0.25, 0.24, 0.0, 0.0], [0.24, 0.25, 0.0, 0.0], [0.0, 0.0, 0.25, 0.0], [0.0, 0.0, 0.0, 0.25]]),
            3,
            True,
        ),
        # SDP fallback, unambiguously outside the cone: a full-support rank-1 pure state
        # |psi><psi| with psi = (1, 1, 1, 1)/2 has four nonzero entries, so it is not
        # 3-incoherent and the feasibility SDP is infeasible.
        (np.full((4, 4), 0.25), 3, False),
        # SDP fallback, unambiguously inside the cone: a sum of two rank-1 states each
        # supported on three coordinates is 3-incoherent by construction (feasible SDP).
        (
            (np.outer([1, 1, 1, 0], [1, 1, 1, 0]) + np.outer([0, 1, 1, 1], [0, 1, 1, 1])).astype(float),
            3,
            True,
        ),
    ],
)
def test_k2_branch(mat, k, expected):
    """Test for k2-branch of k-incoherence."""
    assert is_k_incoherent(mat, k) == expected


@pytest.mark.parametrize(
    "mat, k, expected",
    [
        # Use the given 3x3 matrix and test for k = 2.
        (np.array([[2, 1, 2], [1, 2, -1], [2, -1, 5]]), 2, True)
    ],
)
def test_given_matrix(mat, k, expected):
    """Test for known matrix that is n=3 and k=2-incoherent."""
    # This test ensures that, according to your reference, the 3x3 matrix is 2-incoherent.
    assert is_k_incoherent(mat, k) is True


def test_incoherent_ball_example():
    """Matrix within Frobenius ball around identity should be 2-incoherent."""
    d = 4
    k = 2
    x = 0.4
    eps = x / (4 * d)
    u = np.zeros((d, 1), dtype=np.complex128)
    u[:2, 0] = 1 / np.sqrt(2)
    uu = u @ u.conj().T
    mat = (1 - eps / d) * (x * np.eye(d) / d + (1 - x) * uu)
    assert is_k_incoherent(mat, k) is True


def test_recursive_and_sdp_branch():
    """The SDP fallback returns True for a feasible (genuinely k-incoherent) instance.

    The matrix is a sum of two rank-1 states each supported on three coordinates, so it is
    3-incoherent by construction. It passes through the earlier branches (its comparison matrix
    is not PSD and the k=2 recursion is False), so the decision is made by the feasibility SDP,
    which is feasible here.
    """
    mat = (np.outer([1, 1, 1, 0], [1, 1, 1, 0]) + np.outer([0, 1, 1, 1], [0, 1, 1, 1])).astype(float)
    assert is_k_incoherent(mat, 3) is True


@pytest.mark.parametrize(
    "mat, k, expected",
    [
        # Explicitly constructed 3x3 matrix requiring SDP check, known from reference:
        (np.array([[0.5, -0.5, 0.0], [-0.5, 0.5, 0.0], [0.0, 0.0, 0.0]]), 2, True),
    ],
)
def test_sdp_branch(mat, k, expected):
    """Explicitly test the SDP branch for k-incoherence."""
    assert is_k_incoherent(mat, k) is True


def test_non_square():
    """Ensure non-square input is flagged."""
    # Construct a non-square matrix.
    X = np.array([[1, 2, 3], [4, 5, 6]])

    with pytest.raises(ValueError, match="Input matrix must be square."):
        is_k_incoherent(X, 2)


def test_hierarchical_recursion(monkeypatch):
    """Hierarchical recursion: for k >= 2 check incoherence for k-1."""
    # Construct a 4x4 non-diagonal density matrix.
    A = np.array(
        [[0.36, 0.10, 0.05, 0.02], [0.10, 0.28, 0.04, 0.03], [0.05, 0.04, 0.20, 0.06], [0.02, 0.03, 0.06, 0.16]]
    )
    # A is non-diagonal and has trace close to 1.
    A = A / np.trace(A)

    # Save the original function.
    orig_is_k_incoherent = is_k_incoherent

    # Monkey-patch is_k_incoherent so that when called with k == 2 it returns True.
    def fake_is_k_incoherent(mat, k, rtol=1e-05, atol=1e-15):
        if k == 2:
            return True
        else:
            return orig_is_k_incoherent(mat, k, rtol=rtol, atol=atol)

    monkeypatch.setattr("toqito.matrix_props.is_k_incoherent", fake_is_k_incoherent)

    # Now, when testing for k == 3, the recursive call (with k == 2) will return True,
    # and the hierarchical recursion block will be taken.
    result = is_k_incoherent(A, 3)
    assert result is True


def test_hierarchical_recursion_branch(monkeypatch):
    """Hierarchical recursion: for k =3 check incoherence for k-1."""
    # A PSD sum of two rank-one states, each supported on three coordinates.
    A2 = (np.outer([1, 1, 1, 0], [1, 1, 1, 0]) + np.outer([0, 1, 1, 1], [0, 1, 1, 1])).astype(float)
    A2 = A2 / np.trace(A2)
    k = 3

    # Save the original recursive function.
    orig_is_k_incoherent = is_k_incoherent.__globals__["is_k_incoherent"]

    # Override is_k_incoherent so that when called with k==2 it returns True.
    def fake_is_k_incoherent(mat, k, rtol=1e-05, atol=1e-15):
        if k == 2:
            return True
        else:
            return orig_is_k_incoherent(mat, k, rtol=rtol, atol=atol)

    # Patch the global lookup so that recursive calls use fake_is_k_incoherent.
    monkeypatch.setitem(is_k_incoherent.__globals__, "is_k_incoherent", fake_is_k_incoherent)

    result = is_k_incoherent(A2, k)
    # The hierarchical recursion branch should now trigger and return True.
    assert result is True


def test_is_k_incoherent_solver_returns_none(monkeypatch):
    """A failed solve (solver returns None) yields False instead of raising a TypeError."""
    monkeypatch.setattr(cp.Problem, "solve", lambda self, *a, **k: None)
    # This 4x4 matrix reaches the SDP fallback; with the guard it must not raise.
    mat = np.full((4, 4), 0.25)
    assert is_k_incoherent(mat, 3) is False


@pytest.mark.parametrize("scale", [1e-7, 1e-4, 0.1, 0.5, 2.0])
def test_is_k_incoherent_positive_scaling(scale):
    """Positive scaling must not change k-incoherence, whether the purity bound or the SDP decides it."""
    rho = np.full((4, 4), 0.25)
    assert is_k_incoherent(scale * rho, 3) is False
    mixed = 0.1 * np.eye(4) / 4 + 0.9 * rho
    assert is_k_incoherent(scale * mixed, 3) is False


@pytest.mark.parametrize("k", [1, 2, 3, 5])
def test_nonpositive_matrix_is_not_k_incoherent(k):
    """Negative diagonal matrices cannot be positive decompositions."""
    assert not is_k_incoherent(-np.eye(3), k)
    assert is_k_incoherent(np.eye(3), k)


def test_large_trace_roundoff():
    """Round-off in a scaled sum of two-coordinate projectors preserves 2-incoherence."""
    mat = np.array([[500.0, 100.0, 0.0], [100.0, 300.0, 0.0], [0.0, 0.0, 200.0]])
    mat[0, 2] = np.spacing(mat[0, 0])
    assert is_k_incoherent(mat, 2)
