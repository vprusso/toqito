"""Test gen_gell_mann."""

import numpy as np
import pytest

from toqito.matrices import gen_gell_mann


def test_gell_mann_identity():
    """Generalized Gell-Mann operator identity."""
    expected_res = np.array([[1, 0], [0, 1]])
    res = gen_gell_mann(0, 0, 2)

    bool_mat = np.isclose(expected_res, res)
    np.testing.assert_equal(np.all(bool_mat), True)


def test_gell_mann_pauli_x():
    """Generalized Gell-Mann operator Pauli-X."""
    expected_res = np.array([[0, 1], [1, 0]])
    res = gen_gell_mann(0, 1, 2)

    bool_mat = np.isclose(expected_res, res)
    np.testing.assert_equal(np.all(bool_mat), True)


def test_gell_mann_pauli_y():
    """Generalized Gell-Mann operator Pauli-Y."""
    expected_res = np.array([[0, -1j], [1j, 0]])
    res = gen_gell_mann(1, 0, 2)

    bool_mat = np.isclose(expected_res, res)
    np.testing.assert_equal(np.all(bool_mat), True)


def test_gell_mann_pauli_z():
    """Generalized Gell-Mann operator Pauli-Z."""
    expected_res = np.array([[1, 0], [0, -1]])
    res = gen_gell_mann(1, 1, 2)

    bool_mat = np.isclose(expected_res, res)
    np.testing.assert_equal(np.all(bool_mat), True)


def test_gell_mann_dim_3_1():
    """Generalized Gell-Mann operator 3-dimensional."""
    expected_res = np.array([[0, 1, 0], [1, 0, 0], [0, 0, 0]])
    res = gen_gell_mann(0, 1, 3)

    bool_mat = np.isclose(expected_res, res)
    np.testing.assert_equal(np.all(bool_mat), True)


def test_gell_mann_dim_3_2():
    """Generalized Gell-Mann operator 3-dimensional."""
    expected_res = np.array([[0, 0, 1], [0, 0, 0], [1, 0, 0]])
    res = gen_gell_mann(0, 2, 3)

    bool_mat = np.isclose(expected_res, res)
    np.testing.assert_equal(np.all(bool_mat), True)


def test_gell_mann_dim_3_3():
    """Generalized Gell-Mann operator 3-dimensional."""
    expected_res = np.array(
        [
            [1 / np.sqrt(3), 0, 0],
            [0, 1 / np.sqrt(3), 0],
            [0, 0, -2 * 1 / np.sqrt(3)],
        ]
    )
    res = gen_gell_mann(2, 2, 3)

    bool_mat = np.isclose(expected_res, res)
    np.testing.assert_equal(np.all(bool_mat), True)


def test_gell_mann_dim_4_1():
    """Generalized Gell-Mann operator 4-dimensional."""
    expected_res = np.array([[0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 1], [0, 0, 1, 0]])
    res = gen_gell_mann(2, 3, 4)

    bool_mat = np.isclose(expected_res, res)
    np.testing.assert_equal(np.all(bool_mat), True)


def test_gell_mann_2():
    """Generalized Gell-Mann operator."""
    res = gen_gell_mann(205, 34, 500)

    assert res[34, 205] == -1j
    assert res[205, 34] == 1j


@pytest.mark.parametrize("ind_1, ind_2", [(-1, 0), (0, -1), (-1, -1), (3, 0), (0, 3), (3, 3)])
def test_gen_gell_mann_index_out_of_range(ind_1, ind_2):
    """Indices outside 0 to dim - 1 raise ValueError instead of wrapping around or failing deep inside."""
    with pytest.raises(ValueError, match="between 0 and dim - 1"):
        gen_gell_mann(ind_1, ind_2, 3)
