"""Shared internal helpers for functions that take a list of vectors."""

from collections.abc import Iterable

import numpy as np
from numpy.typing import ArrayLike


def _to_flat_vectors(vectors: Iterable[ArrayLike]) -> list[np.ndarray]:
    r"""Return every vector in `vectors` as a 1-D array.

    A vector of dimension \(n\) may be given as a column of shape `(n, 1)`, as a row of shape `(1, n)`, as a 1-D
    array of shape `(n,)`, or as a plain sequence of numbers. Flattening each one first lets the caller stack the
    vectors as columns and read the dimension from `size` without misreading a row as \(n\) vectors of dimension 1.
    """
    return [np.ravel(vector) for vector in vectors]
