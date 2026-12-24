"""Compute the set of pretty bad measurements from an ensemble."""

import numpy as np

from toqito.measurements import pretty_good_measurement


def pretty_bad_measurement(
    states: list[np.ndarray], probs: list[float] | None = None, tol: float | None = None
) -> list[np.ndarray]:
    r"""Return the set of pretty bad measurements from a set of vectors and corresponding probabilities.

    This computes the "pretty bad measurement" (PBM) as defined in
    [@mcirvin2024pretty]. The PBM is an analogue to the "pretty
    good measurement" defined in [@belavkin1975optimal;@hughston1993complete]
    and is useful for approximating the optimal measurement
    for state exclusion.

    The PBM is defined in terms of the pretty good measurement (PGM).
    Given the PGM operators \((G_1, \ldots, G_n)\), the corresponding PBM
    is the set of POVMs \((B_1, \ldots, B_n)\) where

    \[
        B_i = \frac{1}{n - 1} \left(\mathbb{I} - G_i\right).
    \]

    !!! See Also
        [pretty_good_measurement()][toqito.measurements.pretty_good_measurement.pretty_good_measurement]

    Args:
        states: A collection of states provided as either vectors or density matrices.
        probs: A set of fixed probabilities for each quantum state. If not provided, a uniform distribution is assumed.
        tol: Eigenvalue cutoff passed on to `pretty_good_measurement`. If not provided, the cutoff is relative to the
            largest eigenvalue of the average state.

    Returns:
        A list of POVM operators for the PBM.

    Raises:
        ValueError: If number of states does not match number of probabilities.
        ValueError: If probabilities do not sum to 1.

    Examples:
        Consider the collection of trine states.

        \[
            u_0 = |0\rangle, \quad
            u_1 = -\frac{1}{2}\left(|0\rangle + \sqrt{3}|1\rangle\right), \quad \text{and} \quad
            u_2 = -\frac{1}{2}\left(|0\rangle - \sqrt{3}|1\rangle\right).
        \]

        ```python exec="1" source="above" result="text"
        from toqito.states import trine
        from toqito.measurements import pretty_bad_measurement

        states = trine()
        probs = [1 / 3, 1 / 3, 1 / 3]
        pbm = pretty_bad_measurement(states, probs)
        print(pbm)
        ```

    """
    n = len(states)

    if n < 2:
        raise ValueError("The pretty bad measurement is undefined for fewer than two states (it divides by n - 1).")

    # If probabilities are not explicitly given, assume a uniform distribution.
    if probs is None:
        probs = n * [1 / n]

    if len(states) != len(probs):
        raise ValueError(f"Number of states {len(states)} must be equal to number of probabilities {len(probs)}")

    if not np.isclose(sum(probs), 1):
        raise ValueError("Probability vector should sum to 1.")

    if any(p < 0 for p in probs):
        raise ValueError("Probability vector must be nonnegative.")

    pbm = pretty_good_measurement(states, probs, tol=tol)
    dim = pbm[0].shape[0]

    return [1 / (n - 1) * (np.identity(dim) - pbm[i]) for i in range(n)]
