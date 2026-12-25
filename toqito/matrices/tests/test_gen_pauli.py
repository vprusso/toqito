"""Test gen_pauli."""

import numpy as np
import pytest

from toqito.matrices import gen_pauli


def test_gen_pauli_1_0_2():
    """Generalized Pauli operator for k_1 = 1, k_2 = 0, and dim = 2."""
    dim = 2
    k_1 = 1
    k_2 = 0

    # Pauli-X operator.
    expected_res = np.array([[0, 1], [1, 0]])
    res = gen_pauli(k_1, k_2, dim)

    bool_mat = np.isclose(res, expected_res)
    np.testing.assert_equal(np.all(bool_mat), True)


def test_gen_pauli_0_1_2():
    """Generalized Pauli operator for k_1 = 0, k_2 = 1, and dim = 2."""
    dim = 2
    k_1 = 0
    k_2 = 1

    # Pauli-Z operator.
    expected_res = np.array([[1, 0], [0, -1]])
    res = gen_pauli(k_1, k_2, dim)

    bool_mat = np.isclose(res, expected_res)
    np.testing.assert_equal(np.all(bool_mat), True)


def test_gen_pauli_1_1_2():
    """Generalized Pauli operator for k_1 = 1, k_2 = 1, and dim = 2."""
    dim = 2
    k_1 = 1
    k_2 = 1

    # Pauli-Y operator.
    expected_res = np.array([[0, -1], [1, 0]])
    res = gen_pauli(k_1, k_2, dim)

    bool_mat = np.isclose(res, expected_res)
    np.testing.assert_equal(np.all(bool_mat), True)


@pytest.mark.parametrize("dim", [-1, 0])
def test_gen_pauli_nonpositive_dim(dim):
    """A dimension below 1 raises ValueError instead of an empty matrix or a division by zero."""
    with pytest.raises(ValueError, match="positive integer"):
        gen_pauli(0, 0, dim)
