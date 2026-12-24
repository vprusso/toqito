"""Compute the set of pretty good measurements from an ensemble."""

import numpy as np

from toqito.matrix_ops import to_density_matrix


def pretty_good_measurement(
    states: list[np.ndarray], probs: list[float] | None = None, tol: float | None = None
) -> list[np.ndarray]:
    r"""Return the set of pretty good measurements from a set of vectors and corresponding probabilities.

    This computes the "pretty good measurement" (PGM), also known as the
    square-root measurement, which is a widely used measurement for quantum
    state discrimination [@belavkin1975optimal;@hughston1993complete].

    The PGM is the set of POVMs \((G_1, \ldots, G_n)\) such that

    \[
        G_i = P^{-1/2} \left(p_i \rho_i\right) P^{-1/2} \quad \text{where} \quad
        P = \sum_{i=1}^n p_i \rho_i.
    \]

    If the states do not span the space, \(P^{-1/2}\) is taken on the support of \(P\) and the projector onto the
    kernel of \(P\) is split equally among the operators, so that they always sum to the identity.

    !!! See Also
        [pretty_bad_measurement()][toqito.measurements.pretty_bad_measurement.pretty_bad_measurement]

    Args:
        states: A collection of states provided as either vectors or density matrices.
        probs: A set of fixed probabilities for each quantum state. If not provided, a uniform distribution is assumed.
        tol: Eigenvalues of \(P\) that are at most `tol` are treated as zero. If not provided, the cutoff is relative to
            the largest eigenvalue of \(P\).

    Returns:
        A list of POVM operators for the PGM.

    Raises:
        ValueError: If number of vectors does not match number of probabilities.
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
        from toqito.measurements import pretty_good_measurement

        states = trine()
        probs = [1 / 3, 1 / 3, 1 / 3]
        pgm = pretty_good_measurement(states, probs)
        print(pgm)
        ```

    """
    n = len(states)

    if n == 0:
        raise ValueError("The list of states must contain at least one state.")

    # If probabilities are not explicitly given, assume a uniform distribution.
    if probs is None:
        probs = n * [1 / n]

    if len(states) != len(probs):
        raise ValueError(f"Number of states {len(states)} must be equal to number of probabilities {len(probs)}")

    if not np.isclose(sum(probs), 1):
        raise ValueError("Probability vector should sum to 1.")

    if any(p < 0 for p in probs):
        raise ValueError("Probability vector must be nonnegative.")

    states = [to_density_matrix(state) for state in states]

    # 1. Assemble the average state.
    p_var = sum(probs[i] * states[i] for i in range(n))

    # 2. Diagonalize.
    vals, vecs = np.linalg.eigh(p_var)

    # 3. Invert only the non‑zero eigenvalues.
    if tol is None:
        tol = len(vals) * np.finfo(vals.dtype).eps * vals[-1]
    support = vals > tol
    inv_sqrt_vals = np.array([1 / np.sqrt(v) if s else 0.0 for v, s in zip(vals, support)])

    # 4. Reconstruct P^{-1/2}.
    P_inv_sqrt = vecs @ np.diag(inv_sqrt_vals) @ vecs.conj().T

    # 5. Projector onto the kernel of the average state, which none of the states reach.
    kernel = vecs[:, ~support] @ vecs[:, ~support].conj().T

    # 6. Build PGM measurements.
    return [P_inv_sqrt @ (probs[i] * states[i]) @ P_inv_sqrt + kernel / n for i in range(n)]
