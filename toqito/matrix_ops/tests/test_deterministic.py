"""Tests for the maximization over deterministic two-player strategies."""

import itertools
from unittest import mock

import numpy as np
import pytest

from toqito.matrix_ops._deterministic import deterministic_strategies, max_deterministic_value


def _strategy_value(weights, alice_outputs, bob_outputs):
    """Return the sum of the coefficients picked out by a deterministic strategy."""
    _, _, alice_in, bob_in = weights.shape
    return sum(weights[alice_outputs[x], bob_outputs[y], x, y] for x in range(alice_in) for y in range(bob_in))


def _brute_force(weights):
    """Return the largest value over every pair of answer functions."""
    alice_out, bob_out, alice_in, bob_in = weights.shape
    return max(
        _strategy_value(weights, alice_outputs, bob_outputs)
        for alice_outputs in itertools.product(range(alice_out), repeat=alice_in)
        for bob_outputs in itertools.product(range(bob_out), repeat=bob_in)
    )


@pytest.mark.parametrize(
    "shape",
    [
        (2, 2, 1, 1),
        (2, 2, 3, 4),
        (3, 2, 2, 3),
        (2, 3, 3, 2),
        (4, 2, 2, 3),
        (2, 4, 3, 1),
        (2, 2, 5, 1),
        (3, 3, 1, 3),
        (2, 2, 0, 2),
        (2, 3, 2, 0),
    ],
)
def test_matches_brute_force(shape):
    """The maximum equals the brute-force maximum and the returned strategy attains it."""
    rng = np.random.default_rng(7)
    for _ in range(3):
        weights = rng.normal(size=shape)
        value, alice_outputs, bob_outputs = max_deterministic_value(weights)
        assert value == pytest.approx(_brute_force(weights), abs=1e-12)
        assert alice_outputs.shape == (shape[2],)
        assert bob_outputs.shape == (shape[3],)
        assert _strategy_value(weights, alice_outputs, bob_outputs) == pytest.approx(value, abs=1e-12)


@pytest.mark.parametrize("budget", [1, 300, 2000])
def test_blocked_enumeration_matches(budget):
    """Memory budgets that split the enumeration into single entries, column blocks or row blocks agree."""
    weights = np.random.default_rng(11).normal(size=(2, 2, 6, 6))
    expected_value, expected_alice, expected_bob = max_deterministic_value(weights)
    with mock.patch("toqito.matrix_ops._deterministic.STRATEGY_CHUNK_BYTES", budget):
        value, alice_outputs, bob_outputs = max_deterministic_value(weights)
    assert value == pytest.approx(expected_value, abs=1e-12)
    np.testing.assert_array_equal(alice_outputs, expected_alice)
    np.testing.assert_array_equal(bob_outputs, expected_bob)


def test_deterministic_strategies_are_numbered_lexicographically():
    """Strategy ``s`` is the ``s``-th answer tuple in lexicographic order, as `itertools.product` lists them."""
    expected = np.array(list(itertools.product(range(3), repeat=4)))
    np.testing.assert_array_equal(deterministic_strategies(3, 4, 0, 81), expected)
    np.testing.assert_array_equal(deterministic_strategies(3, 4, 10, 25), expected[10:25])
