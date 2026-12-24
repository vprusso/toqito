"""Test the symmetric-subspace helpers used by the symmetric extension SDPs."""

from itertools import combinations

import cvxpy
import numpy as np
import pytest

from toqito.matrix_ops import partial_trace, partial_transpose
from toqito.matrix_ops._symmetric_extension import (
    SymmetricExtension,
    _symmetric_isometry,
    symmetric_extension_sdp,
)
from toqito.perms import symmetric_projection
from toqito.states import bell


@pytest.mark.parametrize("dim, level", [(2, 1), (2, 2), (2, 4), (3, 2), (3, 3), (4, 2)])
def test_symmetric_isometry(dim, level):
    """The isometry has orthonormal columns spanning the symmetric subspace."""
    iso = _symmetric_isometry(dim, level).toarray()
    np.testing.assert_allclose(iso.T @ iso, np.identity(iso.shape[1]), atol=1e-12)
    np.testing.assert_allclose(iso @ iso.T, symmetric_projection(dim, level), atol=1e-12)


@pytest.mark.parametrize("dim_x, dim_y, level", [(2, 2, 2), (2, 3, 2), (3, 2, 3)])
def test_symmetric_extension_maps_match_dense_extension(dim_x, dim_y, level):
    """Partial traces and transposes of the extension agree with the dense operator it embeds."""
    extension = SymmetricExtension(dim_x, dim_y, level)
    rng = np.random.default_rng(5)
    n = extension.variable.shape[0]
    mat = rng.normal(size=(n, n)) + 1j * rng.normal(size=(n, n))
    extension.variable.value = mat + mat.conj().T
    embed = np.kron(np.identity(dim_x), _symmetric_isometry(dim_y, level).toarray())
    sigma = embed @ extension.variable.value @ embed.T
    dims = [dim_x] + [dim_y] * level

    for sys in ([1], list(range(2, level + 1)), list(range(1, level + 1))):
        np.testing.assert_allclose(extension.partial_trace(sys).value, partial_trace(sigma, sys, dims), atol=1e-12)

    # Partial transposes are returned compressed onto a space that contains their support, so only the nonzero
    # spectrum has to agree.
    def nonzero_spectrum(operator):
        spectrum = np.linalg.eigvalsh(operator)
        return np.sort(spectrum[np.abs(spectrum) > 1e-9])

    copies = [list(range(1, count + 1)) for count in range(level + 1)]
    for sys in copies[1:] + [[0, *first] for first in copies]:
        np.testing.assert_allclose(
            nonzero_spectrum(extension.partial_transpose(sys).value),
            nonzero_spectrum(partial_transpose(sigma, sys, dims)),
            atol=1e-9,
        )


@pytest.mark.parametrize("level", [1, 2, 3])
@pytest.mark.parametrize("ppt", [True, False])
def test_symmetric_extension_sdp_shapes(level, ppt):
    """The reduced variable lives on X ⊗ Sym(Y) and the marginal on X ⊗ Y."""
    marginal, constraints = symmetric_extension_sdp(2, 3, level, ppt)
    (z_var,) = marginal.variables()
    sym_dim = symmetric_projection(3, level, partial=True).shape[1]
    assert z_var.shape == (2 * sym_dim, 2 * sym_dim)
    assert marginal.shape == (6, 6)
    assert len(constraints) == 1 + ppt * level


@pytest.mark.parametrize("dim_x, dim_y, level", [(2, 2, 2), (2, 2, 3), (3, 2, 3), (2, 2, 4)])
def test_symmetric_extension_sdp_covers_every_partial_transpose(dim_x, dim_y, level):
    """The constraints have the same smallest eigenvalue as all partial transposes of the extension together."""
    marginal, constraints = symmetric_extension_sdp(dim_x, dim_y, level)
    (z_var,) = marginal.variables()
    embed = np.kron(np.identity(dim_x), _symmetric_isometry(dim_y, level).toarray())
    dims = [dim_x] + [dim_y] * level
    subsets = [list(sys) for size in range(1, level + 2) for sys in combinations(range(level + 1), size)]
    rng = np.random.default_rng(7)
    for _ in range(10):
        factor = rng.normal(size=(z_var.shape[0], 2)) + 1j * rng.normal(size=(z_var.shape[0], 2))
        z_var.value = factor @ factor.conj().T
        sigma = embed @ z_var.value @ embed.T
        smallest = min(np.linalg.eigvalsh(partial_transpose(sigma, sys, dims))[0] for sys in subsets)
        constrained = min(np.linalg.eigvalsh(constraint.args[0].value)[0] for constraint in constraints)
        assert constrained == pytest.approx(smallest, abs=1e-9)


def test_symmetric_extension_sdp_marginal():
    """Lifting a reduced operator through the isometry reproduces the marginal expression."""
    dim_x, dim_y, level = 2, 2, 3
    marginal, _ = symmetric_extension_sdp(dim_x, dim_y, level)
    (z_var,) = marginal.variables()
    rng = np.random.default_rng(2)
    n = z_var.shape[0]
    mat = rng.normal(size=(n, n)) + 1j * rng.normal(size=(n, n))
    z_var.value = mat + mat.conj().T
    embed = np.kron(np.identity(dim_x), _symmetric_isometry(dim_y, level).toarray())
    sigma = embed @ z_var.value @ embed.T
    np.testing.assert_allclose(marginal.value, partial_trace(sigma, [2, 3], [dim_x] + [dim_y] * level), atol=1e-12)


def test_symmetric_extension_sdp_entangled_infeasible():
    """A Bell state has no PPT symmetric extension, but a mixed state does."""
    for rho, expected in [(bell(0) @ bell(0).conj().T, "infeasible"), (np.identity(4) / 4, "optimal")]:
        marginal, constraints = symmetric_extension_sdp(2, 2, 2)
        problem = cvxpy.Problem(cvxpy.Minimize(0), constraints + [marginal == rho])
        problem.solve()
        assert problem.status.startswith(expected)
