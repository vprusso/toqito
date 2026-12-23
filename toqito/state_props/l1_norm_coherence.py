"""Computes the l1-norm of coherence of a quantum state."""

import numpy as np

from toqito.matrix_ops import to_density_matrix


def l1_norm_coherence(rho: np.ndarray) -> float:
    r"""Compute the l1-norm of coherence of a quantum state [@rana2017logarithmic].

    The \(\ell_1\)-norm of coherence of a quantum state \(\rho\) is
    defined as

    \[
        C_{\ell_1}(\rho) = \sum_{i \not= j} \left|\rho_{i,j}\right|,
    \]

    where \(\rho_{i,j}\) is the \((i,j)^{th}\)-entry of \(\rho\)
    in the standard basis.

    The \(\ell_1\)-norm of coherence is the sum of the absolute values of
    the off-diagonal entries of the density matrix `rho` in the standard basis.

    This function was adapted from QETLAB [@qetlablink].

    Args:
        rho: A matrix or vector.

    Returns:
        The l1-norm coherence of `rho`.

    Examples:
        The largest possible value of the \(\ell_1\)-norm of coherence on
        \(d\)-dimensional states is \(d-1\), and is attained exactly by
        the "maximally coherent states": pure states whose entries all have the
        same absolute value.

        ```python exec="1" source="above" result="text"
        from toqito.state_props import l1_norm_coherence
        import numpy as np
        # Maximally coherent state.
        v = np.ones((3,1))/np.sqrt(3)
        print(l1_norm_coherence(v))
        ```

    """
    rho = to_density_matrix(rho)
    # Zero the diagonal before summing. Subtracting the diagonal's sum from the sum of all entries instead leaves a
    # rounding error of either sign, so an incoherent state could come out slightly negative.
    return float(np.sum(np.abs(rho - np.diag(np.diag(rho)))))
