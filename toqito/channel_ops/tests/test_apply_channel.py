"""Tests for apply_channel."""

import numpy as np
import pytest

from toqito.channel_ops import apply_channel, choi_to_kraus, kraus_to_choi, partial_channel
from toqito.matrices import pauli
from toqito.perms import swap, swap_operator

kraus_1 = np.array([[1, 5], [1, 0], [0, 2]])
kraus_2 = np.array([[0, 1], [2, 3], [4, 5]])
kraus_3 = np.array([[-1, 0], [0, 0], [0, -1]])
kraus_4 = np.array([[0, 0], [1, 1], [0, 0]])


@pytest.mark.parametrize(
    "input_mat, expected_result, apply_channel_arg2",
    [
        # The swap operator is the Choi matrix of the transpose map.
        # The following test is a (non-ideal, but illustrative) way of computing the transpose of a matrix.
        (np.array([[1, 4, 7], [2, 5, 8], [3, 6, 9]]), np.array([[1, 2, 3], [4, 5, 6], [7, 8, 9]]), swap_operator(3)),
        # The swap operator is the Choi matrix of the transpose map.
        # The following test is a (non-ideal, but illustrative) way of computing the transpose of a non-square matrix.
        (np.array([[0, 1], [2, 3], [4, 5]]), np.array([[0, 2, 4], [1, 3, 5]]), swap_operator([2, 3])),
        # Apply Kraus map.
        # The following test computes PHI(X) where X = [[1, 2], [3, 4]] and where PHI is the superoperator defined by:
        # Phi(X) = [[1,5],[1,0],[0,2]] X [[0,1][2,3][4,5]].conj().T -[[1,0],[0,0],[0,1]] X [[0,0][1,1],[0,0]].conj().T
        (
            np.array([[1, 2], [3, 4]]),
            np.array([[22, 95, 174], [2, 8, 14], [8, 29, 64]]),
            [[kraus_1, kraus_2], [kraus_3, kraus_4]],
        ),
    ],
)
def test_apply_channel(input_mat, expected_result, apply_channel_arg2):
    """Test function works as expected for valid inputs."""
    calculated_result = apply_channel(input_mat, apply_channel_arg2)
    assert (calculated_result == expected_result).all()


@pytest.mark.parametrize("nested", [1, 2, 3])
def test_apply_channel_cpt_kraus(nested):
    """Apply Kraus map of single qubit depolarizing channel."""
    test_input_mat = np.array([[1, 0], [0, 0]])

    expected_res = np.array([[0.5, 0], [0, 0.5]])

    kraus = [0.5 * pauli(ind) for ind in range(4)]
    if nested == 2:
        kraus = [kraus]
    elif nested == 3:
        kraus = [[mat] for mat in kraus]

    res = apply_channel(test_input_mat, kraus)
    assert (res == expected_res).all()


def test_apply_channel_invalid_input():
    """Invalid input for apply map."""
    with pytest.raises(ValueError):
        apply_channel(np.array([[1, 2], [3, 4]]), 2)


@pytest.mark.parametrize("empty_kraus", [[], [[]], [[], []]])
def test_apply_channel_empty_kraus_raises(empty_kraus):
    """Empty or empty-nested Kraus lists raise ValueError."""
    with pytest.raises(ValueError, match="cannot be empty"):
        apply_channel(np.eye(2), empty_kraus)


@pytest.mark.parametrize(
    "bad_mat",
    [
        np.ones((2, 5)),
        np.ones((3, 3)),
        np.ones((5, 3)),
        np.ones((3,)),
        np.ones((1, 3, 5)),
    ],
)
def test_apply_channel_incompatible_shape_raises(bad_mat):
    """Row, column, transposed, and non-2D shape mismatches raise ValueError."""
    a_op = np.ones((2, 3))
    b_op = np.ones((4, 5))
    with pytest.raises(ValueError, match=r"incompatible.*\(3, 5\)"):
        apply_channel(bad_mat, [[a_op, b_op]])


def test_apply_channel_malformed_kraus_arrays_raise():
    """Ragged Kraus shapes and non-2D Kraus arrays raise ValueError."""
    with pytest.raises(ValueError):
        apply_channel(np.eye(2), [np.ones((2, 2)), np.ones((2, 3))])
    with pytest.raises(ValueError, match="2D matrices"):
        apply_channel(np.eye(2), [np.array([1.0, 2.0])])


def test_apply_channel_array_like_list_input():
    """Nested Python list `mat` remains accepted on the Kraus path."""
    res = apply_channel([[1.0, 2.0], [3.0, 4.0]], [np.eye(2)])
    np.testing.assert_allclose(res, np.array([[1.0, 2.0], [3.0, 4.0]]), rtol=1e-12, atol=1e-12)


def test_apply_channel_rectangular_kraus_transpose_parity():
    """Paired Kraus representation of rectangular transpose matches Choi application."""
    x_mat = np.array([[0, 1], [2, 3], [4, 5]], dtype=float)
    choi_t = swap_operator([2, 3])
    kraus_t = choi_to_kraus(choi_t, dim=[[3, 2], [2, 3]])

    res_kraus = apply_channel(x_mat, kraus_t)
    res_choi = apply_channel(x_mat, choi_t)

    assert res_kraus.shape == (2, 3)
    np.testing.assert_allclose(res_kraus, x_mat.T, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(res_kraus, res_choi, rtol=1e-12, atol=1e-12)


def test_apply_channel_rectangular_complex_asymmetric_kraus():
    """Complex paired Kraus map with distinct dimensions matches explicit sum and Choi parity."""
    rng = np.random.default_rng(42)
    x_mat = rng.normal(size=(3, 5)) + 1j * rng.normal(size=(3, 5))
    kraus_pairs = [
        [
            rng.normal(size=(2, 3)) + 1j * rng.normal(size=(2, 3)),
            rng.normal(size=(4, 5)) + 1j * rng.normal(size=(4, 5)),
        ]
        for _ in range(6)
    ]

    expected = sum(a_op @ x_mat @ b_op.conj().T for a_op, b_op in kraus_pairs)
    result = apply_channel(x_mat, kraus_pairs)
    choi_sys1 = kraus_to_choi(kraus_pairs, sys=1)
    result_choi = apply_channel(x_mat, choi_sys1)

    assert result.shape == (2, 4)
    np.testing.assert_allclose(result, expected, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(result, result_choi, rtol=1e-12, atol=1e-12)

    choi_sys0 = kraus_to_choi(kraus_pairs, sys=0)
    expected_sys0 = swap(choi_sys1, dim=[[3, 2], [5, 4]])
    assert choi_sys0.shape == (6, 20)
    np.testing.assert_allclose(choi_sys0, expected_sys0, rtol=1e-12, atol=1e-12)


def test_apply_channel_single_pair_and_rectangular_cp_kraus():
    """Single asymmetric pair (including singleton dim) and rectangular CP Kraus maps match oracle."""
    rng = np.random.default_rng(7)
    a_op = rng.normal(size=(1, 3)) + 1j * rng.normal(size=(1, 3))
    b_op = rng.normal(size=(2, 4)) + 1j * rng.normal(size=(2, 4))
    x_mat = rng.normal(size=(3, 4)) + 1j * rng.normal(size=(3, 4))

    res_single = apply_channel(x_mat, [[a_op, b_op]])
    assert res_single.shape == (1, 2)
    np.testing.assert_allclose(res_single, a_op @ x_mat @ b_op.conj().T, rtol=1e-12, atol=1e-12)

    v_op = np.array([[1.0, 0.0], [0.0, 1.0], [0.0, 0.0]])
    rho = np.array([[0.7, 0.2j], [-0.2j, 0.3]])
    expected_cp = v_op @ rho @ v_op.conj().T
    for wrapped in ([v_op], [[v_op]]):
        res_cp = apply_channel(rho, wrapped)
        assert res_cp.shape == (3, 3)
        np.testing.assert_allclose(res_cp, expected_cp, rtol=1e-12, atol=1e-12)


def test_apply_channel_rectangular_kraus_partial_channel_and_kraus_to_choi_sys0():
    """Downstream partial_channel (sys=0 and sys=1) and kraus_to_choi(sys=0) work on rectangular Kraus."""
    choi_t = swap_operator([2, 3])
    kraus_t = choi_to_kraus(choi_t, dim=[[3, 2], [2, 3]])

    x_mat = np.array([[0, 1], [2, 3], [4, 5]], dtype=float)
    rho_sys1 = np.kron(np.eye(2), x_mat)
    res_partial_1 = partial_channel(rho_sys1, kraus_t, sys=1, dim=[[2, 3], [2, 2]])
    expected_partial_1 = partial_channel(rho_sys1, choi_t, sys=1, dim=[[2, 3], [2, 2]])
    assert res_partial_1.shape == (4, 6)
    np.testing.assert_allclose(res_partial_1, expected_partial_1, rtol=1e-12, atol=1e-12)

    rho_sys0 = np.kron(x_mat, np.eye(2))
    res_partial_0 = partial_channel(rho_sys0, kraus_t, sys=0, dim=[[3, 2], [2, 2]])
    expected_partial_0 = partial_channel(rho_sys0, choi_t, sys=0, dim=[[3, 2], [2, 2]])
    assert res_partial_0.shape == (4, 6)
    np.testing.assert_allclose(res_partial_0, expected_partial_0, rtol=1e-12, atol=1e-12)

    choi_sys0 = kraus_to_choi(kraus_t, sys=0)
    choi_sys1 = kraus_to_choi(kraus_t, sys=1)
    expected_sys0 = swap(choi_sys1, dim=[[3, 2], [2, 3]])
    assert choi_sys0.shape == (6, 6)
    np.testing.assert_allclose(choi_sys0, expected_sys0, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("d_in, d_out", [((2, 1), (2, 1)), ((1, 3), (2, 2)), ((2, 3), (4, 5))])
def test_apply_channel_choi_matches_kraus(d_in, d_out):
    """The Choi matrix and the Kraus operators of a map give the same output, also for single rows and columns."""
    rng = np.random.default_rng(0)
    kraus_ops = [
        [
            rng.normal(size=(d_out[side], d_in[side])) + 1j * rng.normal(size=(d_out[side], d_in[side]))
            for side in (0, 1)
        ]
        for _ in range(2)
    ]
    mat = rng.normal(size=d_in) + 1j * rng.normal(size=d_in)
    expected = sum(left @ mat @ right.conj().T for left, right in kraus_ops)
    np.testing.assert_allclose(apply_channel(mat, kraus_ops), expected)
    np.testing.assert_allclose(apply_channel(mat, kraus_to_choi(kraus_ops)), expected)
