"""Tests for channel_fidelity."""

import numpy as np
import pytest
from scipy.stats import unitary_group

from toqito.channel_metrics import channel_fidelity
from toqito.channel_ops import kraus_to_choi
from toqito.channels import dephasing, depolarizing

dephasing_channel = dephasing(4)
depolarizing_channel = depolarizing(4)


@pytest.mark.parametrize(
    "input1, input2, expected_value",
    [
        # Fidelity of identical channels.
        (dephasing_channel, dephasing_channel, 1),
        # Fidelity of different channels.
        (dephasing_channel, depolarizing_channel, 1 / 2),
    ],
)
def test_channel_fidelity(input1, input2, expected_value):
    """Test function works as expected for valid inputs."""
    assert channel_fidelity(input1, input2) == pytest.approx(expected_value, abs=1e-6)


@pytest.mark.parametrize(
    "input1, input2, expected_msg",
    [
        # Inconsistent dimensions between Choi matrices.
        (depolarizing_channel, depolarizing(2), "The Choi matrices provided should be of equal dimension."),
        # Non-square inputs for channel fidelity.
        (
            np.array([[1, 2, 3], [4, 5, 6]]),
            np.array([[1, 2, 3], [4, 5, 6]]),
            "The Choi matrix provided must be square.",
        ),
    ],
)
def test_channel_fidelity_raises_error(input1, input2, expected_msg):
    """Test function works as expected for valid inputs."""
    with pytest.raises(ValueError, match=expected_msg):
        channel_fidelity(input1, input2)


@pytest.mark.parametrize(
    "dim",
    [
        # Qutrit channels (a non-power-of-2 dimension).
        3,
        # Dimension-6 channels (a non-power-of-2, non-prime dimension).
        6,
    ],
)
def test_channel_fidelity_qudit(dim):
    """Qudit dimensions such as 3 and 6 are handled correctly (issue #1596).

    The channel fidelity of a channel with itself is 1 and the root channel fidelity between the
    dephasing and (completely) depolarizing channels is 1/sqrt(dim).
    """
    dephasing_choi = dephasing(dim)
    depolarizing_choi = depolarizing(dim)
    assert channel_fidelity(dephasing_choi, dephasing_choi) == pytest.approx(1, abs=1e-6)
    assert channel_fidelity(dephasing_choi, depolarizing_choi) == pytest.approx(1 / np.sqrt(dim), abs=1e-6)


@pytest.mark.parametrize("dim", [2, 3, 4])
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_channel_fidelity_unitary_channels(dim, seed):
    """Unitary channels have a closed form that exercises a non-diagonal reduced operator.

    For unitary channels the root channel fidelity is the distance from the origin to the convex hull of the
    eigenvalues of the relative unitary. When the eigenphases lie within an arc shorter than pi, that is the
    cosine of half the angular spread. The operator inequality is needed here: its elementwise counterpart
    returns a value near zero.
    """
    rng = np.random.default_rng(seed)
    phases = rng.uniform(0, 2.5, size=dim)
    basis = unitary_group.rvs(dim, random_state=rng)
    relative = basis @ np.diag(np.exp(1j * phases)) @ basis.conj().T
    unitary = unitary_group.rvs(dim, random_state=rng)
    choi_1 = kraus_to_choi([[unitary]])
    choi_2 = kraus_to_choi([[unitary @ relative]])
    expected = np.cos((phases.max() - phases.min()) / 2)
    assert channel_fidelity(choi_1, choi_2) == pytest.approx(expected, abs=1e-6)


def test_channel_fidelity_non_perfect_square_dim_raises():
    """A Choi matrix whose dimension is not a perfect square is rejected before the SDP."""
    mat = np.eye(6, dtype=complex)
    with pytest.raises(ValueError, match="perfect square"):
        channel_fidelity(mat, mat)


def test_channel_fidelity_unequal_dimensions():
    """With `dim` given, a channel between spaces of different dimension has fidelity 1 with itself."""
    encode = kraus_to_choi([np.eye(8)[:, [0, 7]]])
    discard = kraus_to_choi([np.kron(np.eye(2), np.eye(4)[[j]]) for j in range(4)])
    assert channel_fidelity(encode, encode, dim=[2, 8]) == pytest.approx(1, abs=1e-5)
    assert channel_fidelity(discard, discard, dim=[8, 2]) == pytest.approx(1, abs=1e-5)
    with pytest.raises(ValueError, match="must agree with phi"):
        channel_fidelity(encode, encode, dim=[2, 4])
