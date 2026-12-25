"""Tests for renyi_entropy."""

import numpy as np
import pytest

from toqito.state_props import purity, renyi_entropy, von_neumann_entropy
from toqito.states import bell, max_mixed

RHO_TEST = np.array([[0.8, 0.0], [0.0, 0.2]])


@pytest.mark.parametrize(
    "rho, alpha, expected_result",
    [
        # Entangled state Rényi entropy should be zero.
        (bell(0) @ bell(0).conj().T, 3 / 2, 0),
        # Rényi entropy of the maximally mixed state should be one.
        (max_mixed(2, is_sparse=False), 5 / 2, 1),
        # For alpha=0, log of the number of outcomes
        (RHO_TEST, 0.0, 1.0),
        # For alpha=1, recovers von Neumann entropy
        (RHO_TEST, 1.0, von_neumann_entropy(RHO_TEST)),
        # For alpha=2, collision entropy
        (RHO_TEST, 2.0, -np.log2(purity(RHO_TEST))),
        # For alpha=+inf, min-entropy
        (RHO_TEST, float("inf"), -np.log2(0.8)),
    ],
)
def test_renyi_entropy(rho, alpha, expected_result):
    """Test function works as expected for a valid input."""
    np.testing.assert_allclose(renyi_entropy(rho, alpha), expected_result, atol=1e-5)


@pytest.mark.parametrize(
    "rho, alpha",
    [
        # Test Rényi entropy on non-density matrix.
        (np.array([[1, 2], [3, 4]]), 3 / 2),
        # Test Rényi entropy on non-positive order.
        (RHO_TEST, -1.0),
        # Test Rényi entropy on a Hermitian matrix with unit trace and a negative eigenvalue.
        (np.diag([1.5, -0.5]), 2.0),
    ],
)
def test_renyi_invalid_input(rho, alpha):
    """Test function works as expected for an invalid input."""
    with np.testing.assert_raises(ValueError):
        renyi_entropy(rho, alpha)


@pytest.mark.parametrize("alpha", [0.0, 1.0, 2.0, float("inf")])
def test_renyi_entropy_computes_spectrum_once(monkeypatch, alpha):
    """Test each entropy order reuses one spectral decomposition."""
    original_eigvalsh = np.linalg.eigvalsh
    calls = 0

    def count_eigvalsh(matrix):
        nonlocal calls
        calls += 1
        return original_eigvalsh(matrix)

    monkeypatch.setattr(np.linalg, "eigvalsh", count_eigvalsh)

    renyi_entropy(RHO_TEST, alpha)

    assert calls == 1


@pytest.mark.parametrize("alpha", [100.0, 1000.0, 10000.0, 1e100])
@pytest.mark.parametrize("rank", [2, 4])
def test_renyi_entropy_large_order_uniform_spectrum(alpha, rank):
    """A uniform state has log2(rank) entropy at every order, including large ones."""
    rho = np.diag([1 / rank] * rank + [0.0])
    with np.errstate(divide="raise", invalid="raise"):
        np.testing.assert_allclose(renyi_entropy(rho, alpha), np.log2(rank))


def test_renyi_entropy_large_order_nonuniform_spectrum():
    """Large finite orders approach min-entropy without underflowing the spectrum."""
    alpha = 10000
    expected = alpha / (1 - alpha) * np.log2(0.8)
    with np.errstate(divide="raise", invalid="raise"):
        np.testing.assert_allclose(renyi_entropy(RHO_TEST, alpha), expected)
