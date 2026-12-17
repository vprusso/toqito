"""Test is_unextendible_product_basis."""

import numpy as np
import pytest

from toqito.matrix_ops import tensor
from toqito.state_props import is_product, is_unextendible_product_basis
from toqito.states import basis, bell, gen_tiles2, tile

e_0, e_1 = basis(2, 0), basis(2, 1)
e_p, e_m = (e_0 + e_1) / np.sqrt(2), (e_0 - e_1) / np.sqrt(2)


@pytest.mark.parametrize(
    "states, dims",
    [
        # Check if exception raised if non-product state is passed.
        ([bell(0), bell(1), bell(2), bell(3)], [2, 2]),
        # Check if exception raised if size of a vector does not match product of dims.
        ([bell(0), bell(1), bell(2), bell(3)], [2, 3]),
    ],
)
def test_unextendible_product_basis_invalid(states, dims):
    """Test that invalid input for unextendible product basis is handled."""
    with np.testing.assert_raises(ValueError):
        is_unextendible_product_basis(states, dims)


@pytest.mark.parametrize(
    "states, dims, expected_result",
    [
        # Check if correct answer returned when there are too few vectors.
        ([tensor([e_0, e_1, e_p]), tensor([e_m, e_m, e_m])], [2, 2, 2], False),
        # Check if Tiles[0, 1, 2, 3, 4] is correctly identified as UPB.
        ([tile(0), tile(1), tile(2), tile(3), tile(4)], [3, 3], True),
        # Check if Tiles[0, 1, 2, 3] is correctly identified as non-UPB.
        ([tile(0), tile(1), tile(2), tile(3)], [3, 3], False),
        # Check if Shifts is correctly identified as UPB.
        (
            [tensor([e_0, e_1, e_p]), tensor([e_1, e_p, e_0]), tensor([e_p, e_0, e_1]), tensor([e_m, e_m, e_m])],
            [2, 2, 2],
            True,
        ),
    ],
)
def test_unextendible_product_basis(states, dims, expected_result):
    """Test UPB works as expected for a valid input."""
    res = is_unextendible_product_basis(states, dims)
    np.testing.assert_equal(res[0], expected_result)


@pytest.mark.parametrize("dim_m, dim_n", [(3, 4), (3, 5), (4, 5)])
def test_unextendible_product_basis_unequal_dims(dim_m, dim_n):
    """GenTiles2 is a UPB for unequal local dimensions; without the stopper it is not."""
    upb = gen_tiles2(dim_m, dim_n)
    assert is_unextendible_product_basis(upb, [dim_m, dim_n]) == (True, None)

    res, witness = is_unextendible_product_basis(upb[:-1], [dim_m, dim_n])
    assert res is False
    assert is_product(witness, [dim_m, dim_n])[0]
    for vec in upb[:-1]:
        np.testing.assert_allclose(np.vdot(vec, witness), 0, atol=1e-10)


def test_unextendible_product_basis_unequal_dims_basis_vectors():
    """Five of the six product basis vectors of C^2 x C^3 leave the last one as the witness."""
    vecs = [np.kron(basis(2, i), basis(3, j)) for i in range(2) for j in range(3)]
    res, witness = is_unextendible_product_basis(vecs[:-1], [2, 3])
    assert res is False
    np.testing.assert_allclose(np.abs(np.ravel(witness)), np.ravel(vecs[-1]), atol=1e-10)
