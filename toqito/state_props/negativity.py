"""Calculates the negativity property of a quantum state."""

import numpy as np

from toqito.matrix_ops import partial_transpose, to_density_matrix


def negativity(rho: np.ndarray, dim: list[int] | int | None = None) -> float | np.floating:
    r"""Compute the negativity of a bipartite quantum state [@wikipedianegativity].

    The negativity of a subsystem can be defined in terms of a density matrix \(\rho\):

    \[
        \mathcal{N}(\rho) \equiv \frac{||\rho^{\Gamma_A}||_1-1}{2}.
    \]

    Calculate the negativity of the quantum state \(\rho\), assuming that the two subsystems on
    which \(\rho\) acts are of equal dimension (if the local dimensions are unequal, specify
    them in the optional `dim` argument). The negativity of \(\rho\) is the sum of the
    absolute value of the negative eigenvalues of the partial transpose of \(\rho\).

    Args:
        rho: A density matrix of a pure state vector.
        dim: The default has both subsystems of equal dimension.

    Returns:
        A value between 0 and 1 that corresponds to the negativity of \(\rho\).

    Raises:
        ValueError: If dimension of matrix is invalid, or `dim` contains a dimension less than 1.

    Examples:
        Example of the negativity of density matrix of Bell state.

        ```python exec="1" source="above" result="text"
        from toqito.states import bell
        from toqito.state_props import negativity
        rho = bell(0) @ bell(0).conj().T
        print(negativity(rho))
        ```

        !!!See Also
            [log_negativity()][toqito.state_props.log_negativity.log_negativity]

    """
    return (_partial_transpose_trace_norm(rho, dim) - 1) / 2


def _partial_transpose_trace_norm(rho: np.ndarray, dim: list[int] | int | None) -> float:
    """Compute the trace norm shared by negativity and log-negativity."""
    # Allow the user to input either a pure state vector or a density matrix.
    rho = np.asarray(rho)
    vector = rho.ndim == 1 or (rho.ndim == 2 and 1 in rho.shape)
    if not vector:
        rho = to_density_matrix(rho)
    rho_dims = (rho.size, rho.size) if vector else rho.shape
    round_dim = np.round(np.sqrt(rho_dims))

    if dim is None:
        dim = np.array([round_dim])
        dim = dim.T
    if isinstance(dim, list):
        dim = np.array(dim)

    if np.any(np.asarray(dim) < 1):
        raise ValueError(f"InvalidDim: the dimensions in `dim` must be positive; got {np.asarray(dim).tolist()}.")

    # Allow the user to enter a single number for dim.
    if isinstance(dim, (int, np.integer)):
        dim = np.array([dim, rho_dims[0] / dim])
        if abs(dim[1] - np.round(dim[1])) >= 2 * rho_dims[0] * np.finfo(float).eps:
            raise ValueError(
                "InvalidDim: If `dim` is a scalar, `rho` must be "
                "square and `dim` must evenly divide `len(rho)`. "
                "Please provide the `dim` array containing the "
                "dimensions of the subsystems."
            )
        dim[1] = np.round(dim[1])

    if np.prod(dim) != rho_dims[0]:
        raise ValueError(
            "InvalidDim: Please provide local dimensions in the argument `dim` that match the size of `rho`."
        )

    dim = [int(x.item()) for x in dim]

    if vector:
        # The trace norm is the squared sum of the Schmidt coefficients between the second subsystem and the others. The
        # extra axis stands in for the second subsystem when `dim` lists only one.
        amplitudes = np.moveaxis(rho.reshape(*dim, 1), 1, 0)
        return np.linalg.svd(amplitudes.reshape(len(amplitudes), -1), compute_uv=False).sum() ** 2
    return np.linalg.norm(partial_transpose(rho, [1], dim), ord="nuc")
