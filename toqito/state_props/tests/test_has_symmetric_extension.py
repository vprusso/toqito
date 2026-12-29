"""Test has_symmetric_extension."""

import numpy as np
import pytest

from toqito.state_props import has_symmetric_extension
from toqito.states import bell, horodecki, isotropic, max_entangled

# Maximally entangled qutrit state (3x3 system, reaches SDP path since dim > 6).
_psi_qutrit = max_entangled(3)
_rho_qutrit_ent = _psi_qutrit @ _psi_qutrit.conj().T


@pytest.mark.parametrize(
    "rho, level, dim, ppt, expected_result",
    [
        # Check whether 2-qubit state has a symmetric extension.
        (
            np.array([[1, 0, 0, -1], [0, 1, 1 / 2, 0], [0, 1 / 2, 1, 0], [-1, 0, 0, 1]]),
            2,
            None,
            True,
            True,
        ),
        # Check whether state has level-1 symmetric extension."""
        (np.identity(4), 1, None, False, True),
        # Entangled state should not have symmetric extension for some level."""
        (bell(0) @ bell(0).conj().T, 1, None, True, False),
        # Entangled state should not have symmetric extension for some level (level-2).
        (bell(0) @ bell(0).conj().T, 2, None, True, False),
        # Provide dimension of system as list.
        (bell(0) @ bell(0).conj().T, 2, [2, 2], True, False),
        # Entangled state should not have non-PPT-symmetric extension for some level (level-2).
        (bell(0) @ bell(0).conj().T, 2, 2, False, False),
        # Entangled state should not have PPT-symmetric extension for some level (level-2)."""
        (bell(0) @ bell(0).conj().T, 2, 2, True, False),
        # Maximally entangled qutrit (3x3, reaches SDP path) should not have symmetric extension.
        (_rho_qutrit_ent, 2, None, True, False),
        # Maximally mixed qutrit state (3x3, reaches SDP path) should have symmetric extension.
        (np.identity(9) / 9, 2, None, True, True),
        # Entangled qutrit (3x3, SDP path) without PPT constraint should not have symmetric extension.
        (_rho_qutrit_ent, 2, None, False, False),
        # Entangled isotropic qutrit state is not PPT-2-extendible.
        (isotropic(3, 0.3), 2, None, True, False),
        # Isotropic qutrit state with a non-PPT 3-copy extension.
        (isotropic(3, 0.3), 3, None, False, True),
        # Bound entangled (PPT) Horodecki state is detected at level 3.
        (horodecki(0.5), 3, None, True, False),
        # Unequal subsystem dimensions (3x2) at level 3.
        (np.identity(6) / 6, 3, 3, False, True),
    ],
)
def test_has_symmetric_extension(rho, level, dim, ppt, expected_result):
    """Test function works as expected for a valid input."""
    np.testing.assert_equal(has_symmetric_extension(rho=rho, level=level, dim=dim, ppt=ppt), expected_result)


@pytest.mark.parametrize(
    "rho, level, dim, ppt",
    [
        # Check whether 2-qubit state has a symmetric extension.
        (np.identity(6), 1, 4, True),
    ],
)
def test_has_symmetric_extension_invalid_dim(rho, level, dim, ppt):
    """Tests for invalid dimension inputs."""
    with np.testing.assert_raises(ValueError):
        rho = np.identity(6)
        has_symmetric_extension(rho=rho, level=level, dim=dim, ppt=ppt)


@pytest.mark.parametrize("rho", [np.identity(4) / 4, bell(0) @ bell(0).conj().T])
def test_has_symmetric_extension_numpy_integer_dim(rho):
    """A NumPy integer `dim` gives the same result as a Python integer."""
    assert has_symmetric_extension(rho, 2, np.int64(2)) == has_symmetric_extension(rho, 2, 2)


def test_has_symmetric_extension_two_qubit_closed_form_accepts_product_states():
    """Rounding error must not make the two-qubit closed form reject a product state."""
    rng = np.random.default_rng(7)
    for _ in range(50):
        psi = np.kron(*(rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))))
        rho = np.outer(psi, psi.conj()) / np.linalg.norm(psi) ** 2
        assert has_symmetric_extension(rho, level=2, ppt=False)


def test_has_symmetric_extension_two_qubit_closed_form_rejects_non_psd():
    """The two-qubit closed form must not report an extension for an operator that is not positive semidefinite."""
    assert not has_symmetric_extension(-np.identity(4) / 4, level=2, ppt=False)


@pytest.mark.parametrize("scale", [1, 1e-6])
def test_has_symmetric_extension_scale_invariant(scale):
    """Rescaling an entangled state does not change the answer."""
    assert not has_symmetric_extension(scale * _rho_qutrit_ent)


@pytest.mark.parametrize("dim, level", [(2, 3), (3, 2)])
@pytest.mark.parametrize("offset", [-0.01, 0.01])
def test_has_symmetric_extension_isotropic_threshold(dim, level, offset):
    """Isotropic states have a `level`-copy extension exactly when alpha <= (level + dim) / (level * (dim + 1))."""
    alpha = (level + dim) / (level * (dim + 1)) + offset
    assert has_symmetric_extension(isotropic(dim, alpha), level=level, dim=dim, ppt=False) == (offset < 0)
