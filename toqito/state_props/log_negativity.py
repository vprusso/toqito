"""Calculates the logarithmic negativity property of a quantum state."""

import numpy as np

from toqito.state_props.negativity import _partial_transpose_trace_norm


def log_negativity(rho: np.ndarray, dim: list[int] | int | None = None) -> float:
    r"""Compute the log-negativity of a bipartite quantum state [@wikipedianegativity].

    The log-negativity of a subsystem can be defined in terms of a density matrix \(\rho\):

    \[
        E_\mathcal{N}(\rho) \equiv \text{log}_2\left( ||\rho^{\Gamma_A}||_1 \right).
    \]

    Calculate the log-negativity of the quantum state \(\rho\), assuming that the two subsystems
    on which \(\rho\) acts are of equal dimension (if the local dimensions are unequal, specify
    them in the optional `dim` argument).

    Args:
        rho: A density matrix of a pure state vector.
        dim: The default has both subsystems of equal dimension.

    Returns:
        A positive value that corresponds to the logarithmic negativity of \(\rho\).

    Raises:
        ValueError: If the input matrix is not a density matrix.
        ValueError: If `dim` contains a dimension less than 1.

    Examples:
        Example of the log-negativity of density matrix of Bell state.

        ```python exec="1" source="above" result="text"
        from toqito.states import bell
        from toqito.state_props import log_negativity
        rho = bell(0) @ bell(0).conj().T
        print(log_negativity(rho))
        ```

        !!!See Also
            [negativity()][toqito.state_props.negativity.negativity]

    """
    return np.log2(_partial_transpose_trace_norm(rho, dim))
