"""Tests for the _psd_factor helper."""

import numpy as np
import pytest

from toqito.matrix_ops._psd_factor import _psd_factor
from toqito.rand import random_unitary


def _psd_from_eigenvalues(eigvals):
    """Return a positive semidefinite matrix with the given eigenvalues in a random basis."""
    u_mat = random_unitary(len(eigvals), seed=7)
    return (u_mat * np.array(eigvals)) @ u_mat.conj().T


@pytest.mark.parametrize(
    "eigvals",
    [
        # Full rank.
        [0.4, 0.3, 0.2, 0.1],
        # Rank deficient.
        [0.5, 0.5, 0.0, 0.0],
        # Pure state.
        [1.0, 0.0, 0.0, 0.0],
    ],
)
def test_psd_factor_reproduces_matrix(eigvals):
    """The factor times its conjugate transpose gives the matrix back."""
    mat = _psd_from_eigenvalues(eigvals)
    factor = _psd_factor(mat)
    np.testing.assert_allclose(factor @ factor.conj().T, mat, atol=1e-14)


@pytest.mark.parametrize("scale", [1e-20, 1.0, 1e20])
@pytest.mark.parametrize(
    "eigvals, rank",
    [
        ([0.4, 0.3, 0.2, 0.1], 4),
        ([0.5, 0.5, 0.0, 0.0], 2),
        ([1.0, 0.0, 0.0, 0.0], 1),
    ],
)
def test_psd_factor_has_one_column_per_nonzero_eigenvalue(eigvals, rank, scale):
    """Eigenvalues that are only rounding noise are dropped, whatever the scale of the matrix."""
    factor = _psd_factor(scale * _psd_from_eigenvalues(eigvals))
    assert factor.shape == (4, rank)


def test_psd_factor_keeps_small_eigenvalues_above_rounding_noise():
    """An eigenvalue that is small but far above rounding noise is kept."""
    factor = _psd_factor(_psd_from_eigenvalues([1.0, 1e-10, 0.0, 0.0]))
    assert factor.shape == (4, 2)


def test_psd_factor_real_input_gives_real_factor():
    """A real symmetric matrix has a real factor."""
    factor = _psd_factor(np.array([[2.0, 1.0], [1.0, 2.0]]))
    assert np.isrealobj(factor)
    np.testing.assert_allclose(factor @ factor.T, [[2.0, 1.0], [1.0, 2.0]], atol=1e-14)
