"""Tests for is_unitary."""

import numpy as np
import pytest

from toqito.channel_props import is_unitary
from toqito.channels import amplitude_damping, bitflip, depolarizing
from toqito.perms import swap_operator


def test_is_unitary_identity_channel_true():
    """Verify that the identity channel is a unitary channel."""
    kraus_ops = [[np.identity(2), np.identity(2)]]

    np.testing.assert_equal(is_unitary(kraus_ops), True)


def test_is_unitary_depolarizing_false():
    """Verify that the Choi matrix of the depolarizing map is not a unitary channel."""
    np.testing.assert_equal(is_unitary(depolarizing(2)), False)


def test_is_unitary_isometry_false():
    """Verify that an isometry is not a unitary channel."""
    kraus_ops = [np.array([[1, 0, 0], [0, 1, 0]])]
    np.testing.assert_equal(is_unitary(kraus_ops), False)


def test_is_unitary_cp_channel_false():
    """Verify that a CP channel with two kraus ops is not a unitary channel."""
    kraus_ops = [np.identity(2), np.array([[0, 1], [1, 0]])]
    np.testing.assert_equal(is_unitary(kraus_ops), False)


@pytest.mark.parametrize(
    "kraus_ops",
    [
        bitflip(1, return_kraus_ops=True),
        amplitude_damping(0, return_kraus_ops=True),
        [np.sqrt(0.5) * np.identity(2), np.sqrt(0.5) * np.identity(2)],
        [[np.sqrt(0.5) * np.identity(2), np.sqrt(0.5) * np.identity(2)]] * 2,
    ],
)
def test_is_unitary_non_minimal_kraus_true(kraus_ops):
    """Verify that zero and repeated Kraus operators do not change the result."""
    np.testing.assert_equal(is_unitary(kraus_ops), True)


def test_is_unitary_false():
    """Verify that a channel with one left and right kraus ops is not a unitary channel."""
    kraus_ops = [[np.identity(2), np.array([[0, 1], [1, 0]])]]
    np.testing.assert_equal(is_unitary(kraus_ops), False)


def test_is_unitary_transpose_map_false():
    """Verify that the channel that transposes 3x2 matrices is not unitary."""
    np.testing.assert_equal(is_unitary(swap_operator([2, 3])), False)


@pytest.mark.parametrize("kraus_ops", [[[np.identity(2)]], [[np.identity(2), np.identity(2) + 1e-12]]])
def test_is_unitary_nested_kraus_true(kraus_ops):
    """Verify a nested list with one operator, and one with a pair that agrees up to rounding."""
    np.testing.assert_equal(is_unitary(kraus_ops), True)


def test_is_unitary_single_kraus_true():
    """Verify that a single unitary Kraus operator defines a unitary channel."""
    kraus_ops = [np.identity(2)]
    np.testing.assert_equal(is_unitary(kraus_ops), True)


@pytest.mark.parametrize(
    "kraus_ops",
    [
        # Rescaled left/right pair: (2X) rho (0.5X)* = X rho X*.
        [[2 * np.array([[0, 1], [1, 0]]), 0.5 * np.array([[0, 1], [1, 0]])]],
        # Two pairs summing to the identity channel: 0.5(I+X) rho I* + 0.5(I-X) rho I* = rho.
        [
            [0.5 * (np.identity(2) + np.array([[0, 1], [1, 0]])), np.identity(2)],
            [0.5 * (np.identity(2) - np.array([[0, 1], [1, 0]])), np.identity(2)],
        ],
        # Repeated unitary pair with rounding noise between left and right operators.
        [
            [
                np.sqrt(0.5) * np.identity(2),
                np.sqrt(0.5) * (np.identity(2) + 1e-12),
            ]
        ]
        * 2,
        # Left and right operators that differ by rounding noise of about 1e-9.
        [[np.identity(2), np.identity(2) + 1e-9 * np.array([[2j, 3], [-3, 1j]])]],
        # Extra cancelling terms leaving the identity channel.
        [
            [np.identity(2), np.identity(2)],
            [np.array([[0, 1], [1, 0]]), np.array([[0, 1], [1, 0]])],
            [np.array([[0, 1], [1, 0]]), -np.array([[0, 1], [1, 0]])],
        ],
    ],
)
def test_is_unitary_equivalent_paired_kraus_true(kraus_ops):
    """Verify paired Kraus representations of unitary channels match the Choi result."""
    np.testing.assert_equal(is_unitary(kraus_ops), True)


@pytest.mark.parametrize(
    "kraus_ops",
    [
        # Non-Hermitian-preserving scalar phase: Phi(rho) = -i rho.
        [[np.identity(2), 1j * np.identity(2)]],
        # Negative identity map: Phi(rho) = -rho.
        [[np.identity(2), -np.identity(2)]],
        # Cancelling zero map: Phi(rho) = 0.
        [[np.identity(2), np.identity(2)], [np.identity(2), -np.identity(2)]],
        # Rectangular paired Kraus operators.
        [[np.array([[1, 0], [0, 1], [0, 0]]), np.array([[1, 0], [0, 1], [0, 0]]) * 2]],
        # Mismatched left/right operator shapes.
        [[np.identity(2), np.identity(3)]],
    ],
)
def test_is_unitary_paired_kraus_false(kraus_ops):
    """Verify non-unitary paired Kraus representations return False."""
    np.testing.assert_equal(is_unitary(kraus_ops), False)


def test_is_unitary_no_kraus_operators_false():
    """Verify that an empty list of Kraus operators is not a unitary channel."""
    np.testing.assert_equal(is_unitary([]), False)
