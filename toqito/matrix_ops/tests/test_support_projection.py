"""Tests for support_projection."""

import numpy as np
import pytest

from toqito.matrix_ops import support_projection


def test_support_projection_of_zero_matrix_is_zero():
    """support_projection on an all-zero PSD matrix returns the zero matrix."""
    result = support_projection(np.zeros((3, 3)))
    np.testing.assert_allclose(result, np.zeros((3, 3)))


def test_support_projection_drops_subtol_eigvals():
    """Eigenvalues below tol times the largest one do not belong to the support."""
    result = support_projection(np.diag([1.0, 1e-14]), tol=1e-12)
    np.testing.assert_allclose(result, np.diag([1.0, 0.0]))


@pytest.mark.parametrize("scale", [1e-13, 1.0, 1e8])
def test_support_projection_does_not_depend_on_scale(scale):
    """Rescaling a rank-one projector leaves its support projector unchanged."""
    vec = np.arange(1.0, 7.0)
    rho = np.outer(vec, vec) / (vec @ vec)
    np.testing.assert_allclose(support_projection(scale * rho), rho, atol=1e-12)


def test_support_projection_of_negative_matrix_is_zero():
    """Without a positive eigenvalue the support projector is the zero matrix."""
    np.testing.assert_allclose(support_projection(-np.eye(2)), np.zeros((2, 2)))


def test_support_projection_rank_one():
    """The support projector of a rank-one PSD matrix projects onto its range."""
    mat = np.diag([3.0, 0.0])
    np.testing.assert_allclose(support_projection(mat), np.diag([1.0, 0.0]))


def test_support_projection_full_rank_is_identity():
    """The support projector of a full-rank PSD matrix is the identity."""
    mat = np.diag([2.0, 5.0])
    np.testing.assert_allclose(support_projection(mat), np.eye(2))
