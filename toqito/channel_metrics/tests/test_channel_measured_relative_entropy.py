"""Tests for channel measured relative entropy."""

import numpy as np
import pytest

from toqito.channel_metrics.channel_measured_relative_entropy import channel_measured_relative_entropy
from toqito.channel_ops import kraus_to_choi, partial_channel
from toqito.channels import depolarizing, partial_trace
from toqito.perms import swap_operator
from toqito.rand import random_density_matrix, random_povm


def _classical_relative_entropy(p: np.ndarray, q: np.ndarray) -> float:
    """Classical KL divergence D(p||q). Convention: if exists i with p_i > 0 and q_i == 0, return +inf."""
    p = np.asarray(p, dtype=float).reshape(-1)
    q = np.asarray(q, dtype=float).reshape(-1)

    if np.any((p > 0) & (q == 0)):
        return float("inf")

    mask = p > 0
    return float(np.sum(p[mask] * (np.log(p[mask]) - np.log(q[mask]))))


def _monto_carlo_lower_bound(
    channel_1: np.ndarray,
    channel_2: np.ndarray,
    in_dim: int,
    out_dim: int,
    hamiltonian: np.ndarray,
    energy: float,
    seed: int,
    n_inputs: int = 40,
    n_povms: int = 80,
    povm_num_outputs: int | None = None,
) -> float:
    """Monte Carlo lower bound on the energy-constrained measured relative entropy of channels.

    We sample feasible input states rho_RA satisfying Tr[H rho_A] <= E and for each
    we sample POVMs on RB to get classical distributions and compute classical KL.
    """
    rng = np.random.default_rng(seed)

    # Make Hamiltonian Hermitian
    hamiltonian = np.asarray(hamiltonian, dtype=complex)
    hamiltonian = (hamiltonian + hamiltonian.conj().T) / 2

    dR = in_dim
    dim_RA = dR * in_dim
    dim_RB = dR * out_dim

    if povm_num_outputs is None:
        povm_num_outputs = dim_RB

    best = -np.inf

    for _ in range(n_inputs):
        # Sample a random state on RA
        rho_RA = random_density_matrix(dim_RA, distance_metric="haar")

        # Compute reduced state on A
        rho_A = partial_trace(rho_RA, sys=[0], dim=[dR, in_dim])

        exp_energy = float(np.real(np.trace(hamiltonian @ rho_A)))
        if exp_energy > energy + 1e-10:
            continue

        # Apply channels
        rho_RB_1 = partial_channel(rho_RA, channel_1)
        rho_RB_2 = partial_channel(rho_RA, channel_2)

        # Normalize outputs so they are valid density matrices
        rho_RB_1 /= np.trace(rho_RB_1)
        rho_RB_2 /= np.trace(rho_RB_2)

        best_for_rho = -np.inf

        for _ in range(n_povms):
            povms = random_povm(
                dim_RB,
                num_inputs=1,
                num_outputs=povm_num_outputs,
                seed=rng.integers(2**32 - 1),
            )
            # random_povm returns shape (d, d, num_inputs, num_outputs); the POVM elements are the (d, d) slices over
            # the last axis (list(povms[0]) was extracting rows, not operators).
            povm = [povms[:, :, 0, k] for k in range(povm_num_outputs)]

            # Born-rule outcome probabilities for the POVM: p_i = Tr(M_i rho). (measure() treats a list as Kraus
            # operators and would both compute Tr(M rho M^dagger) and require sum M^dagger M = I, neither of which is
            # the POVM semantics needed here.)
            p = np.array([np.real(np.trace(m @ rho_RB_1)) for m in povm], dtype=float)
            q = np.array([np.real(np.trace(m @ rho_RB_2)) for m in povm], dtype=float)

            # Numerical cleanup
            p = np.maximum(p, 0.0)
            q = np.maximum(q, 0.0)
            if p.sum() <= 0 or q.sum() <= 0:
                continue
            p /= p.sum()
            q /= q.sum()

            kl = _classical_relative_entropy(p, q)
            if np.isfinite(kl):
                best_for_rho = max(best_for_rho, kl)

        best = max(best, best_for_rho)

    return best


def test_sdp_lower_bound():
    """Test that the SDP result is greater than the Monte Carlo lower bound."""
    in_dim = 2
    out_dim = 2

    channel_1 = np.eye(in_dim * out_dim, dtype=complex) / out_dim
    channel_2 = depolarizing(in_dim, 0.25)

    hamiltonian = np.zeros((in_dim, in_dim), dtype=complex)
    energy = 1e6

    sdp = channel_measured_relative_entropy(
        channel_1,
        channel_2,
        in_dim=in_dim,
        m=6,
        k=6,
        hamiltonian=hamiltonian,
        energy=energy,
    )

    lb = _monto_carlo_lower_bound(
        channel_1,
        channel_2,
        in_dim=in_dim,
        out_dim=out_dim,
        hamiltonian=hamiltonian,
        energy=energy,
        seed=123,
        n_inputs=35,
        n_povms=60,
    )

    assert np.isfinite(sdp)
    assert np.real(sdp) + 5e-2 >= lb


def test_energy_constraint():
    """Test for energy constraint."""
    in_dim = 2
    out_dim = 2

    channel_1 = np.eye(in_dim * out_dim, dtype=complex) / out_dim
    channel_2 = depolarizing(in_dim, 0.35)

    hamiltonian = np.diag([0.0, 1.0]).astype(complex)
    energy = 0.0

    sdp = channel_measured_relative_entropy(
        channel_1,
        channel_2,
        in_dim=in_dim,
        m=6,
        k=6,
        hamiltonian=hamiltonian,
        energy=energy,
    )

    lb = _monto_carlo_lower_bound(
        channel_1,
        channel_2,
        in_dim=in_dim,
        out_dim=out_dim,
        hamiltonian=hamiltonian,
        energy=energy,
        seed=2020,
        n_inputs=60,
        n_povms=80,
    )

    assert np.isfinite(sdp)
    assert np.real(sdp) + 8e-2 >= lb


def test_convergence():
    """Test that SDP result converges as m and k increase, but always stays above Monte Carlo result."""
    in_dim = 2
    out_dim = 2

    channel_1 = np.eye(in_dim * out_dim, dtype=complex) / out_dim
    channel_2 = depolarizing(in_dim, 0.2)

    hamiltonian = np.zeros((in_dim, in_dim), dtype=complex)
    energy = 1e6

    lb = _monto_carlo_lower_bound(
        channel_1,
        channel_2,
        in_dim=in_dim,
        out_dim=out_dim,
        hamiltonian=hamiltonian,
        energy=energy,
        seed=7,
        n_inputs=30,
        n_povms=60,
    )

    v_small = channel_measured_relative_entropy(channel_1, channel_2, in_dim, 2, 2, hamiltonian, energy)
    v_big = channel_measured_relative_entropy(channel_1, channel_2, in_dim, 6, 6, hamiltonian, energy)

    assert np.isfinite(v_small)
    assert np.isfinite(v_big)
    assert np.real(v_small) + 8e-2 >= lb
    assert np.real(v_big) + 5e-2 >= lb
    assert np.real(v_big) + 1e-3 >= np.real(v_small)


def test_equal():
    """Test that measured relative entropy is zero when channels are identical."""
    in_dim = 2
    hamiltonian = np.zeros((in_dim, in_dim), dtype=complex)
    energy = 123.0

    channel_1 = np.eye(in_dim * in_dim, dtype=complex) / in_dim

    assert (
        channel_measured_relative_entropy(
            channel_1,
            channel_1,
            in_dim=in_dim,
            m=2,
            k=2,
            hamiltonian=hamiltonian,
            energy=energy,
        )
        == 0
    )


def test_channel_1_must_be_quantum_channel():
    """A non-quantum-channel first argument should raise a clear ValueError."""
    in_dim = 2
    hamiltonian = np.zeros((in_dim, in_dim), dtype=complex)
    bad_channel = np.array([[1.0, 2.0, 3.0, 4.0]] * 4, dtype=complex)
    good_channel = np.eye(in_dim * in_dim, dtype=complex) / in_dim

    with pytest.raises(ValueError, match="channel_1 is a quantum channel"):
        channel_measured_relative_entropy(
            bad_channel, good_channel, in_dim, m=2, k=2, hamiltonian=hamiltonian, energy=1.0
        )


def test_channel_2_must_be_completely_positive():
    """A non-CP second argument should raise a clear ValueError."""
    in_dim = 2
    hamiltonian = np.zeros((in_dim, in_dim), dtype=complex)
    good_channel = np.eye(in_dim * in_dim, dtype=complex) / in_dim
    # The swap operator is the Choi matrix of the transpose map, which is not completely positive.
    non_cp_channel = swap_operator(in_dim).astype(complex)

    with pytest.raises(ValueError, match="channel_2 is a completely positive map"):
        channel_measured_relative_entropy(
            good_channel, non_cp_channel, in_dim, m=2, k=2, hamiltonian=hamiltonian, energy=1.0
        )


@pytest.mark.parametrize("p", [0.25, 0.5])
def test_completely_depolarizing_against_depolarizing_closed_form(p):
    """With no energy constraint the value is the relative entropy at the maximally entangled input.

    There the two outputs are I/4 and p Phi + (1 - p) I/4, which commute, so the measured and the Umegaki
    relative entropies coincide at (1/4) ln(1 / (1 + 3p)) + (3/4) ln(1 / (1 - p)).
    """
    channel_1 = np.eye(4, dtype=complex) / 2
    channel_2 = depolarizing(2, p)
    expected = np.log(1 / (1 + 3 * p)) / 4 + 3 * np.log(1 / (1 - p)) / 4
    value = channel_measured_relative_entropy(channel_1, channel_2, 2, 6, 6, np.zeros((2, 2)), np.inf)
    assert value == pytest.approx(expected, abs=1e-4)


def test_energy_constraint_closed_form():
    """A zero energy budget against H = diag(0, 1) forces the input to |0><0|, whose value is in closed form."""
    p = 0.35
    channel_1 = np.eye(4, dtype=complex) / 2
    channel_2 = depolarizing(2, p)
    sigma = np.array([p + (1 - p) / 2, (1 - p) / 2])
    expected = float(np.sum(0.5 * np.log(0.5 / sigma)))
    value = channel_measured_relative_entropy(channel_1, channel_2, 2, 6, 6, np.diag([0.0, 1.0]), 0.0)
    assert value == pytest.approx(expected, abs=1e-4)


@pytest.mark.parametrize("energy", [1e6, 100.0, 1.0])
def test_non_binding_energy_matches_unconstrained(energy):
    """An energy budget at or above the largest eigenvalue of H cannot bind, so the value is unchanged.

    Passing such a budget to the solver as a constraint used to make SCS stall at a value an order of
    magnitude too large.
    """
    channel_1 = np.eye(4, dtype=complex) / 2
    channel_2 = depolarizing(2, 0.25)
    unconstrained = channel_measured_relative_entropy(channel_1, channel_2, 2, 6, 6, np.zeros((2, 2)), np.inf)
    value = channel_measured_relative_entropy(channel_1, channel_2, 2, 6, 6, np.zeros((2, 2)), energy)
    assert value == pytest.approx(unconstrained, abs=1e-6)


def test_complex_hamiltonian_is_transposed():
    """Complex Hamiltonians must be transposed for the Choi-picture input state."""
    y_p = np.array([1, 1j]) / np.sqrt(2)
    y_m = np.array([1, -1j]) / np.sqrt(2)
    states = [y_p, y_m]
    transitions = [[0.9, 0.2], [0.1, 0.8]]
    dephase = kraus_to_choi([np.outer(y, y.conj()) for y in states])
    classical = kraus_to_choi(
        [np.sqrt(transitions[j][i]) * np.outer(states[j], states[i].conj()) for i in range(2) for j in range(2)]
    )
    eps = 0.25
    depolarizing_choi = np.eye(4) / 2
    channel_1 = (1 - eps) * dephase + eps * depolarizing_choi
    channel_2 = (1 - eps) * classical + eps * depolarizing_choi
    hamiltonian = np.outer(y_p, y_p.conj())
    p = (1 - eps) * np.array([0.0, 1.0]) + eps * np.array([0.5, 0.5])
    q = (1 - eps) * np.array([0.2, 0.8]) + eps * np.array([0.5, 0.5])
    expected = float(np.sum(p * np.log(p / q)))
    value = channel_measured_relative_entropy(channel_1, channel_2, 2, 3, 3, hamiltonian, 0.0)
    assert value == pytest.approx(expected, abs=1e-3)
