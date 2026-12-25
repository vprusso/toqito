"""Test majorizes."""

import numpy as np
import pytest

from toqito.matrix_ops import partial_trace
from toqito.matrix_props import majorizes
from toqito.states import max_entangled


def test_majorizes_simple_example():
    """Test that simple example of vectors returns True."""
    np.testing.assert_equal(majorizes([3, 0, 0], [1, 1, 1]), True)


def test_majorizes_max_entangled():
    """Test that max entangled partial trace returns False."""
    v_vec = max_entangled(3)
    rho = v_vec @ v_vec.conj().T
    np.testing.assert_equal(majorizes(partial_trace(rho, [1], [3, 3]), rho), False)


def test_majorizes_max_entangled_flip():
    """Test that max entangled partial trace returns True (flipped args)."""
    v_vec = max_entangled(3)
    rho = v_vec @ v_vec.conj().T
    np.testing.assert_equal(majorizes(rho, partial_trace(rho, [1], [3, 3])), True)


@pytest.mark.parametrize("shape", [(-1, 1), (1, -1), (-1,)])
def test_majorizes_reads_columns_and_rows_as_vectors(shape):
    """Neither vector majorizes the other, whatever shape they have."""
    p_vec, q_vec = np.array([0.5, 0.25, 0.25]), np.array([0.4, 0.4, 0.2])
    assert not majorizes(p_vec.reshape(shape), q_vec.reshape(shape))
    assert not majorizes(q_vec.reshape(shape), p_vec.reshape(shape))
    assert majorizes(np.array([1, 0, 0]).reshape(shape), q_vec)
