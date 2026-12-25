"""Test is_mutually_unbiased_basis."""

import numpy as np
import pytest

from toqito.state_props import is_mutually_unbiased_basis
from toqito.states import basis, bb84

MUB_2 = [
    np.array([[1], [0]]),
    np.array([[0], [1]]),
    1 / np.sqrt(2) * (np.array([[1], [0]]) + np.array([[0], [1]])),
    1 / np.sqrt(2) * (np.array([[1], [0]]) - np.array([[0], [1]])),
    1 / np.sqrt(2) * (np.array([[1], [0]]) + 1j * np.array([[0], [1]])),
    1 / np.sqrt(2) * (np.array([[1], [0]]) - 1j * np.array([[0], [1]])),
]

MUB_4 = [
    np.array([[1], [0], [0], [0]]),
    np.array([[0], [1], [0], [0]]),
    np.array([[0], [0], [1], [0]]),
    np.array([[0], [0], [0], [1]]),
    1 / 2 * np.array([[1], [1], [1], [1]]),
    1 / 2 * np.array([[1], [1], [-1], [-1]]),
    1 / 2 * np.array([[1], [-1], [-1], [1]]),
    1 / 2 * np.array([[1], [-1], [1], [-1]]),
    1 / 2 * np.array([[1], [-1], [-1j], [-1j]]),
    1 / 2 * np.array([[1], [-1], [1j], [1j]]),
    1 / 2 * np.array([[1], [1], [1j], [-1j]]),
    1 / 2 * np.array([[1], [1], [-1j], [1j]]),
    1 / 2 * np.array([[1], [-1j], [-1j], [-1]]),
    1 / 2 * np.array([[1], [-1j], [1j], [1]]),
    1 / 2 * np.array([[1], [1j], [1j], [-1]]),
    1 / 2 * np.array([[1], [1j], [-1j], [1]]),
    1 / 2 * np.array([[1], [-1j], [-1], [-1j]]),
    1 / 2 * np.array([[1], [-1j], [1], [1j]]),
    1 / 2 * np.array([[1], [1j], [-1], [1j]]),
    1 / 2 * np.array([[1], [1j], [1], [-1j]]),
]

e_0, e_1 = basis(2, 0), basis(2, 1)


@pytest.mark.parametrize(
    "states, expected_result",
    [
        # Return True for MUB of dimension 2.
        (MUB_2, True),
        # Return True for MUB of dimension 4.
        (MUB_4, True),
        # Return False for non-MUB of dimension 2.
        (
            [
                e_0,
                e_1,
                1 / np.sqrt(2) * (e_0 + e_1),
                e_1,
                1 / np.sqrt(2) * (e_0 + 1j * e_1),
                e_0,
            ],
            False,
        ),
        # Return False for any vectors such that the number of vectors % dim != 0:
        (
            [
                np.array([1, 0]),
                np.array([1, 0]),
                np.array([1, 0]),
            ],
            False,
        ),
        # Return False for any vectors such that the number of vectors % dim != 0:
        (
            [
                np.array([1, 0]),
            ],
            False,
        ),
    ],
)
def test_is_mutually_unbiased(states, expected_result):
    """Test function works as expected for a valid input."""
    np.testing.assert_equal(is_mutually_unbiased_basis(states), expected_result)


def test_non_orthonormal_basis():
    """Test that non-orthonormal vector sets are rejected."""
    e0, e1 = basis(2, 0), basis(2, 1)

    v = 1 / np.sqrt(2) * (e0 + e1)

    np.testing.assert_equal(
        is_mutually_unbiased_basis([e0, e1, v, v]),
        False,
    )


@pytest.mark.parametrize("shape", [(-1, 1), (1, -1), (-1,)])
@pytest.mark.parametrize(
    "states, expected_result",
    [
        # MUB of dimension 2.
        (MUB_2, True),
        # MUB of dimension 4.
        (MUB_4, True),
        # Non-MUB of dimension 2.
        ([e_0, e_1, 1 / np.sqrt(2) * (e_0 + e_1), e_1], False),
    ],
)
def test_is_mutually_unbiased_column_row_and_flat_vectors(states, expected_result, shape):
    """Test column, row and 1-D vectors give the same result."""
    reshaped_states = [state.reshape(shape) for state in states]
    np.testing.assert_equal(is_mutually_unbiased_basis(reshaped_states), expected_result)


@pytest.mark.parametrize(
    "bases, expected_result",
    [
        # The nested list of bases returned by `bb84`.
        (bb84(), True),
        # Bases given as tuples of 1-D vectors.
        ((tuple(MUB_2[0:2]), tuple(MUB_2[2:4]), tuple(MUB_2[4:6])), True),
        # The second basis is not orthonormal.
        ([[e_0, e_1], [1 / np.sqrt(2) * (e_0 + e_1), e_1]], False),
        # A lone basis of the wrong size.
        ([[e_0]], False),
    ],
)
def test_is_mutually_unbiased_list_of_bases(bases, expected_result):
    """Test a list of bases is read as the bases concatenated in order."""
    np.testing.assert_equal(is_mutually_unbiased_basis(bases), expected_result)


def test_is_mutually_unbiased_vectors_as_lists_of_numbers():
    """Test vectors given as lists of numbers are not mistaken for bases."""
    s = 1 / np.sqrt(2)
    np.testing.assert_equal(is_mutually_unbiased_basis([[1, 0], [0, 1], [s, s], [s, -s]]), True)
    # Column vectors written as nested lists.
    np.testing.assert_equal(is_mutually_unbiased_basis([[[1], [0]], [[0], [1]], [[s], [s]], [[s], [-s]]]), True)


def test_is_mutually_unbiased_empty():
    """An empty list raises ValueError instead of IndexError."""
    with pytest.raises(ValueError, match="At least one vector"):
        is_mutually_unbiased_basis([])
