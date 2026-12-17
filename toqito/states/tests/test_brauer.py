"""Test brauer."""

import numpy as np
import pytest

from toqito.states import brauer

brauer_2_2 = np.array(
    [
        [1, 1, 1],
        [0, 0, 0],
        [0, 0, 0],
        [1, 0, 0],
        [0, 0, 0],
        [0, 1, 0],
        [0, 0, 1],
        [0, 0, 0],
        [0, 0, 0],
        [0, 0, 1],
        [0, 1, 0],
        [0, 0, 0],
        [1, 0, 0],
        [0, 0, 0],
        [0, 0, 0],
        [1, 1, 1],
    ]
)


@pytest.mark.parametrize(
    "dim, p_val, expected_result",
    [
        # Generate Brauer states on 4 qubits.
        (2, 2, brauer_2_2),
        # One pair: the unnormalized maximally entangled state on 2 qubits.
        (2, 1, np.array([[1], [0], [0], [1]])),
        # One pair: the unnormalized maximally entangled state on 2 qutrits.
        (3, 1, np.array([[1], [0], [0], [0], [1], [0], [0], [0], [1]])),
    ],
)
def test_brauer(dim, p_val, expected_result):
    """Test function works as expected for a valid input."""
    np.testing.assert_array_equal(brauer(dim, p_val), expected_result)
