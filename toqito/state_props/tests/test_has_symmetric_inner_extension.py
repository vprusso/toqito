"""Test has_symmetric_inner_extension."""

import numpy as np
import pytest

from toqito.state_props import has_symmetric_inner_extension, is_ppt
from toqito.state_props.has_symmetric_inner_extension import _ppt_inner_eta
from toqito.states import max_entangled, max_mixed


def test_has_symmetric_inner_extension_qetlab_example():
    """QETLAB example: a specific 3x3 PPT inner extension certifies separability."""
    rho = np.array(
        [
            [11, 4, -1, -1, -1, -1, -1, -1, -1],
            [4, 11, -1, -1, -1, -1, -1, -1, -1],
            [-1, -1, 11, -1, -1, 4, -1, -1, -1],
            [-1, -1, -1, 11, -1, -1, 4, -1, -1],
            [-1, -1, -1, -1, 16, -1, -1, -1, -1],
            [-1, -1, 4, -1, -1, 11, -1, -1, -1],
            [-1, -1, -1, 4, -1, -1, 11, -1, -1],
            [-1, -1, -1, -1, -1, -1, -1, 11, 4],
            [-1, -1, -1, -1, -1, -1, -1, 4, 11],
        ],
        dtype=float,
    )

    assert has_symmetric_inner_extension(rho, level=2, dim=[3, 3], ppt=True)


def test_has_symmetric_inner_extension_rejects_maximally_entangled_qutrit():
    """A maximally entangled qutrit state is not certified by the inner cone."""
    psi = max_entangled(3)
    rho = psi @ psi.conj().T

    assert not has_symmetric_inner_extension(rho, level=2, dim=[3, 3], ppt=True)


def test_has_symmetric_inner_extension_level_must_be_at_least_two():
    """`level` below 2 is rejected with a clear error."""
    rho = np.eye(4) / 4
    with pytest.raises(ValueError, match="level"):
        has_symmetric_inner_extension(rho, level=1)


def test_has_symmetric_inner_extension_default_dim_inferred():
    """With `dim=None` the function infers a balanced bipartite split."""
    rho = max_mixed(4, is_sparse=False)
    assert has_symmetric_inner_extension(rho)


def test_has_symmetric_inner_extension_scalar_dim():
    """A scalar integer `dim` should be accepted when it evenly divides the matrix size."""
    rho = max_mixed(4, is_sparse=False)
    assert has_symmetric_inner_extension(rho, level=2, dim=2, ppt=True)


def test_has_symmetric_inner_extension_scalar_dim_must_divide():
    """A scalar `dim` that does not evenly divide the matrix size is rejected."""
    rho = np.eye(4) / 4
    with pytest.raises(ValueError, match="evenly divide"):
        has_symmetric_inner_extension(rho, level=2, dim=3)


def test_has_symmetric_inner_extension_trivial_subsystem_shortcut():
    """When one subsystem has dimension 1, the problem reduces to positive semidefiniteness."""
    rho_pos = np.eye(4) / 4
    assert has_symmetric_inner_extension(rho_pos, level=2, dim=[1, 4])

    rho_not_psd = np.array([[1.0, 0.0], [0.0, -1.0]])
    assert not has_symmetric_inner_extension(rho_not_psd, level=2, dim=[1, 2])


def test_has_symmetric_inner_extension_two_qubit_ppt():
    """For two qubits the PPT variant accepts more than ``rho_A (x) I / 2``.

    With ``eta = 1 - 1/sqrt(3)`` the isotropic state with ``p = 0.1`` lies in the cone, since
    ``0.1 <= (1 - eta) / 3``. With the old ``eta = 1`` only ``rho_A (x) I / 2`` was accepted.
    """
    psi = max_entangled(2)
    rho = 0.1 * psi @ psi.conj().T + 0.9 * np.eye(4) / 4
    assert has_symmetric_inner_extension(rho, level=2, dim=[2, 2], ppt=True)


@pytest.mark.parametrize(
    "dim_y, level, expected",
    [
        (2, 2, 1 - 1 / np.sqrt(3)),
        (2, 3, 0.310102),
        (3, 2, 0.532577),
        (3, 4, 0.318511),
        (4, 2, 0.607798),
        (5, 2, 0.662322),
        (8, 2, 16 / 21),
    ],
)
def test_ppt_inner_eta_matches_nop(dim_y, level, expected):
    """The PPT weight uses the Jacobi polynomial of degree floor(level/2)+1, alpha = dim_y - 2, beta = level mod 2."""
    assert _ppt_inner_eta(dim_y, level) == pytest.approx(expected, abs=1e-6)


def test_has_symmetric_inner_extension_non_ppt_variant():
    """The `ppt=False` path exercises the non-PPT affine image and skips the PT constraint."""
    rho = max_mixed(4, is_sparse=False)
    assert has_symmetric_inner_extension(rho, level=2, dim=[2, 2], ppt=False)


def test_has_symmetric_inner_extension_numpy_integer_dim():
    """A NumPy integer `dim` gives the same result as a Python integer."""
    for rho in (max_mixed(4, is_sparse=False), max_entangled(2) @ max_entangled(2).T / 2):
        expected = has_symmetric_inner_extension(rho, level=2, dim=2)
        assert has_symmetric_inner_extension(rho, level=2, dim=np.int64(2)) == expected


@pytest.mark.parametrize("scale", [1, 1e-4])
def test_has_symmetric_inner_extension_scale_invariant(scale):
    """Rescaling a maximally entangled qutrit state does not change the answer."""
    psi = max_entangled(3)

    assert not has_symmetric_inner_extension(scale * psi @ psi.conj().T)


@pytest.mark.parametrize("level, ppt, weight", [(3, False, 0.05), (2, True, 0.02)])
def test_has_symmetric_inner_extension_rejects_entangled_state_near_boundary(level, ppt, weight):
    """An entangled two-qubit state near |0><0| (x) I / 2, a boundary point of the cone, is not certified."""
    psi = max_entangled(2)
    rho = (1 - weight) * np.kron(np.diag([1, 0]), np.eye(2) / 2) + weight * psi @ psi.conj().T
    assert not is_ppt(rho, 2, [2, 2])
    assert not has_symmetric_inner_extension(rho, level=level, dim=[2, 2], ppt=ppt)
