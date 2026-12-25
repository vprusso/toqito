"""Tests for State Fidelity of Separability."""

from unittest.mock import patch

import numpy as np
import picos
import pytest

from toqito.matrix_ops import tensor
from toqito.state_metrics import fidelity_of_separability
from toqito.states import bell

# test mixed rho
mixed_rho = 1 / 2 * bell(0) @ bell(0).conj().T + 1 / 2 * bell(3) @ bell(3).conj().T

# test pure entangled rho
u = bell(0)
entangled_rho = u @ u.conj().T

# test bad density matrix
bad_rho = 1 / 2 * np.array([[1, 2], [3, 1]])

# test pure separable rho
sep_rho = np.kron(np.array([[1, 0], [0, 0]]), np.array([[0, 0], [0, 1]]))

purification_state = tensor(
    # System B:
    np.array([[1, 0], [0, 0]]),
    # System A:
    np.array([[1, 0], [0, 0]]),
    # System R:
    np.array([[0, 0], [0, 1]]),
)


def test_errors_state_SDP():
    """Tests for raised errors in state SDP function."""
    with pytest.raises(ValueError, match="Provided input state is not a density matrix."):
        fidelity_of_separability(bad_rho, [2, 2])
    with pytest.raises(AssertionError, match="For State SDP: require bipartite state dims."):
        fidelity_of_separability(sep_rho, [2, 2, 2])
    with pytest.raises(ValueError, match="Provided input state is entangled."):
        fidelity_of_separability(entangled_rho, [2, 2])
    with pytest.raises(ValueError, match="This function only works for pure states."):
        fidelity_of_separability(mixed_rho, [2, 2])


def test_sdp_output():
    """Test expected output of the state SDP function."""
    state_output_value = fidelity_of_separability(sep_rho, [2, 2], 2)
    assert np.isclose(1, state_output_value)


def test_sdp_ppt_constraints():
    """Test that PPT constraints are added for all k extensions."""
    with patch("picos.partial_transpose", wraps=picos.partial_transpose) as mock_pt:
        fidelity_of_separability(sep_rho, [2, 2], 1)
        assert [call.args[1] for call in mock_pt.call_args_list] == [[1]]

    with patch("picos.partial_transpose", wraps=picos.partial_transpose) as mock_pt:
        fidelity_of_separability(sep_rho, [2, 2], 2)
        assert [call.args[1] for call in mock_pt.call_args_list] == [[1], [1, 2]]


def test_sdp_unequal_dimensions():
    """A product state of a qutrit and a qubit is recognized with the dimensions that were given."""
    product = np.kron(np.array([1, 2, 3]) / np.sqrt(14), np.array([1, 1j]) / np.sqrt(2))
    assert fidelity_of_separability(np.outer(product, product.conj()), [3, 2]) == pytest.approx(1, abs=1e-4)


@pytest.mark.parametrize("k", [0, -1])
def test_state_sdp_nonpositive_k(k):
    """A k below 1 raises a clear error instead of one about `p_val` from symmetric_projection."""
    with pytest.raises(ValueError, match="`k` must be a positive integer"):
        fidelity_of_separability(sep_rho, [2, 2], k)
