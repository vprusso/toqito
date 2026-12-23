"""Test the shared helpers for functions that take a list of vectors."""

import numpy as np
import pytest

from toqito.matrix_ops._vectors import _to_flat_vectors


@pytest.mark.parametrize("shape", [(-1, 1), (1, -1), (-1,)])
def test_to_flat_vectors_shapes(shape):
    """Column, row and 1-D vectors all come back as the same 1-D arrays."""
    vectors = [np.array([1, 2j, 3]), np.array([4, 5, 6])]
    flat_vectors = _to_flat_vectors([vector.reshape(shape) for vector in vectors])
    assert len(flat_vectors) == len(vectors)
    for flat_vector, vector in zip(flat_vectors, vectors):
        assert flat_vector.shape == (3,)
        np.testing.assert_array_equal(flat_vector, vector)


def test_to_flat_vectors_plain_sequences():
    """Vectors given as plain sequences of numbers are converted to 1-D arrays."""
    flat_vectors = _to_flat_vectors([[1, 0], (0, 1)])
    np.testing.assert_array_equal(flat_vectors[0], np.array([1, 0]))
    np.testing.assert_array_equal(flat_vectors[1], np.array([0, 1]))
