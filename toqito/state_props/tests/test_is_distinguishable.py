"""Test is_distinguishable."""

import numpy as np
import pytest

from toqito.state_props import is_distinguishable
from toqito.states import basis, bell, trine


@pytest.mark.parametrize(
    "states, probs, is_dist",
    [
        # The Bell states are known to be distinguishable.
        ([bell(0), bell(1), bell(2), bell(3)], [1 / 4, 1 / 4, 1 / 4, 1 / 4], True),
        # The trine states are known to not be distinguishable.
        ([trine()[0], trine()[1], trine()[2]], [1 / 3, 1 / 3, 1 / 3], False),
    ],
)
def test_is_distinguishable(states, probs, is_dist):
    """Test function works as expected for a valid input."""
    assert is_distinguishable(states, probs) == is_dist


@pytest.mark.parametrize("probs", [[1, 1], [0.5, 0.25], [3, 5]])
def test_is_distinguishable_weights_need_not_sum_to_one(probs):
    """Orthogonal states are distinguishable and identical states are not, whatever the weights add up to."""
    e_0, e_1 = basis(2, 0), basis(2, 1)
    assert is_distinguishable([e_0, e_1], probs)
    assert not is_distinguishable([e_0, e_0], probs)


def test_is_distinguishable_small_weights():
    """Orthogonal states stay distinguishable when their weights are tiny."""
    assert is_distinguishable([basis(3, i) for i in range(3)], [1e-6, 2e-6, 3e-6])


def test_is_distinguishable_rejects_a_small_overlap():
    """Two states with overlap 5e-3 are close to orthogonal but not perfectly distinguishable."""
    overlap = 5e-3
    state = overlap * basis(2, 0) + np.sqrt(1 - overlap**2) * basis(2, 1)
    assert not is_distinguishable([basis(2, 0), state])
