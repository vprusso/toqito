"""Tests for is_positive."""

import numpy as np
import pytest

from toqito.channel_ops import kraus_to_choi
from toqito.channel_props import is_completely_positive, is_positive
from toqito.channels import depolarizing
from toqito.perms import swap_operator


def test_is_positive_kraus_false():
    """A map that sends the PSD state |0><0| to an indefinite operator is not positive."""
    unitary_mat = np.array([[1, 1], [-1, -1]]) / np.sqrt(2)
    kraus_ops = [[np.identity(2), np.identity(2)], [unitary_mat, -unitary_mat]]

    np.testing.assert_equal(is_positive(kraus_ops), False)


def test_is_positive_choi_true():
    """Verify that the Choi matrix of the depolarizing map is positive."""
    np.testing.assert_equal(is_positive(depolarizing(4)), True)


def test_is_positive_transpose_not_completely_positive():
    """The transpose map (Choi = swap operator) is positive but not completely positive."""
    transpose_choi = swap_operator(2)
    np.testing.assert_equal(is_positive(transpose_choi), True)
    np.testing.assert_equal(is_completely_positive(transpose_choi), False)


def test_is_positive_non_hermitian_choi_false():
    """A non-Hermitian Choi matrix cannot come from a positive (Hermiticity-preserving) map."""
    non_hermitian = np.array([[1, 2, 3, 4], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]], dtype=complex)
    np.testing.assert_equal(is_positive(non_hermitian), False)


def _transpose_then(mat: np.ndarray, scale: float = 0.0) -> list[list[np.ndarray]]:
    """Kraus pairs of X -> mat X^T mat^dagger - scale * mat X mat^dagger."""
    d_in = mat.shape[1]
    pairs = []
    for i in range(d_in):
        for j in range(d_in):
            e_ij = np.zeros((d_in, d_in))
            e_ij[i, j] = 1
            pairs.append([mat @ e_ij, mat @ e_ij.T])
    if scale:
        pairs.append([mat, -scale * mat])
    return pairs


@pytest.mark.parametrize("d_in, d_out", [(2, 3), (3, 2), (2, 4), (4, 3)])
def test_is_positive_rectangular(d_in, d_out):
    """Positive maps between spaces of different dimension, given as Kraus operators or a Choi matrix."""
    rng = np.random.default_rng(d_in * 10 + d_out)
    mat = rng.normal(size=(d_out, d_in)) + 1j * rng.normal(size=(d_out, d_in))

    # X -> mat X^T mat^dagger is positive but not completely positive.
    pos_map = _transpose_then(mat)
    assert is_positive(pos_map)
    assert is_positive(kraus_to_choi(pos_map), dim=[d_in, d_out])
    assert not is_completely_positive(pos_map)

    # Subtracting twice the plain conjugation sends a real |v><v| to -mat|v><v|mat^dagger.
    not_pos_map = _transpose_then(mat, scale=2.0)
    assert not is_positive(not_pos_map)
    assert not is_positive(kraus_to_choi(not_pos_map), dim=[d_in, d_out])


def test_is_positive_empty_kraus_list():
    """An empty list of Kraus operators raises ValueError instead of IndexError."""
    with pytest.raises(ValueError, match="cannot be empty"):
        is_positive([])
