"""Tests for hilbert_schmidt."""

import numpy as np
import pytest
from scipy import sparse

from toqito.matrices.hadamard import hadamard
from toqito.matrices.pauli import pauli
from toqito.rand.random_unitary import random_unitary
from toqito.state_metrics import hilbert_schmidt_inner_product


def test_hilbert_schmidt_inner_product_hadamard_hadamard():
    r"""Test Hilbert-Schmidt inner product between an unitary and itself.

    Output should return the dimension of the space the operator acts on
    """
    hadamard_mat = hadamard(1)
    hs_ip = hilbert_schmidt_inner_product(hadamard_mat, hadamard_mat)
    np.testing.assert_equal(np.isclose(hs_ip, 2), True)


def test_hilbert_schmidt_inner_product_is_conjugate_symmetric():
    r"""Test Hilbert-Schmidt inner product is conjugate symmetric for two matrices."""
    random_mat_1 = random_unitary(2)
    random_mat_2 = random_unitary(2)
    hs_ip_1_2 = hilbert_schmidt_inner_product(random_mat_1, random_mat_2)
    hs_ip_2_1 = hilbert_schmidt_inner_product(random_mat_2, random_mat_1)
    np.testing.assert_equal(np.isclose(hs_ip_1_2, np.conj(hs_ip_2_1)), True)


def test_hilbert_schmidt_inner_product_linearity():
    r"""Test Hilbert-Schmidt inner product acts linearly."""
    rand_unitary = random_unitary(2)
    random_hermitian_operator = rand_unitary + np.conj(rand_unitary.T)
    b_mat_1 = pauli("I")
    b_mat_2 = 2 * b_mat_1
    beta_1 = 0.3
    beta_2 = 0.8
    lhs = beta_1 * hilbert_schmidt_inner_product(
        random_hermitian_operator, b_mat_1
    ) + beta_2 * hilbert_schmidt_inner_product(random_hermitian_operator, b_mat_2)
    rhs = hilbert_schmidt_inner_product(random_hermitian_operator, beta_1 * b_mat_1 + beta_2 * b_mat_2)
    np.testing.assert_equal(np.isclose(lhs, rhs), True)


def test_hilbert_schmidt_inner_product_rectangular_complex():
    """The product conjugates the first matrix and supports rectangular operators."""
    a = np.array([[1 + 1j, 2, 3], [4, 5j, 6]])
    b = np.array([[2, 3j, 4], [5, 6, 7j]])
    assert np.isclose(hilbert_schmidt_inner_product(a, b), np.trace(a.conj().T @ b))


def test_hilbert_schmidt_inner_product_integer_accumulation():
    """Preserve the widened trace accumulator for small integer dtypes."""
    a = np.full((2, 10), 10, dtype=np.int8)
    b = np.ones_like(a)
    assert hilbert_schmidt_inner_product(a, b) == 200


def test_hilbert_schmidt_inner_product_sparse_pauli():
    """A sparse Pauli operator against a dense state gives its expectation value."""
    rho = np.diag([0.75, 0.25])
    assert np.isclose(hilbert_schmidt_inner_product(pauli("Z", is_sparse=True), rho), 0.5)


@pytest.mark.parametrize(("a_mat", "b_mat"), [(np.ones((2, 3)), np.identity(2)), (np.ones((3, 2)), np.ones((3, 1)))])
def test_hilbert_schmidt_inner_product_shape_mismatch(a_mat, b_mat):
    """Matrices of different shapes raise instead of tracing a non-square product."""
    with pytest.raises(ValueError, match="same shape"):
        hilbert_schmidt_inner_product(a_mat, b_mat)


@pytest.mark.parametrize("to_sparse", [sparse.csr_array, sparse.csr_matrix])
def test_hilbert_schmidt_inner_product_sparse(to_sparse):
    """Sparse inputs give the same value as dense ones."""
    a_mat = np.array([[1, 2j], [0, 3]])
    b_mat = np.array([[2, 1], [1j, -1]])
    expected = np.trace(a_mat.conj().T @ b_mat)
    np.testing.assert_allclose(hilbert_schmidt_inner_product(to_sparse(a_mat), to_sparse(b_mat)), expected)
    np.testing.assert_allclose(hilbert_schmidt_inner_product(to_sparse(a_mat), b_mat), expected)
