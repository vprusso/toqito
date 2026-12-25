"""Compute the S(k)-norm of a vector."""

import numpy as np

from toqito.state_ops import schmidt_decomposition


def sk_vector_norm(rho: np.ndarray, k: int = 1, dim: int | list[int] | None = None) -> float | np.floating:
    r"""Compute the S(k)-norm of a vector [@johnston2010family].

    The \(S(k)\)-norm of a vector \(|v \rangle\) is
    defined as:

    \[
        \big|\big| |v\rangle \big|\big|_{s(k)} := \text{sup}_{|w\rangle} \Big\{
            |\langle w | v \rangle| : \text{Schmidt-rank}(|w\rangle) \leq k
        \Big\}
    \]

    It's also equal to the Euclidean norm of the vector of \(|v\rangle\)'s
    k largest Schmidt coefficients.

    This function was adapted from QETLAB [@qetlablink].

    Args:
        rho: A vector (1-D, row or column).
        k: An int.
        dim: The dimension of the two sub-systems. By default it's assumed to be equal.

    Returns:
        The S(k)-norm of `rho`.

    Raises:
        ValueError: If `dim` does not split `rho` into two subsystems of positive dimension.

    Examples:
        The smallest possible value of the \(S(k)\)-norm of a pure state is
        \(\sqrt{\frac{k}{n}}\), and is attained exactly by the "maximally entangled
        states".

        ```python exec="1" source="above" result="text"
        from toqito.states import max_entangled
        from toqito.state_props import sk_vector_norm
        import numpy as np
        # Maximally entangled state.
        v = max_entangled(4)
        print(sk_vector_norm(v))
        ```

    """
    # Work with a column vector so that 1-D and row vectors are handled the same way; the length of a
    # row vector is not `rho.shape[0]`.
    rho = np.reshape(rho, (-1, 1))
    dim_xy = rho.shape[0]

    # Set default dimension if none was provided.
    if dim is None:
        dim_val = int(np.round(np.sqrt(dim_xy)))
    elif isinstance(dim, (int, np.integer)):
        dim_val = dim
    elif np.size(dim) == 1:
        # A one-entry list gives the first dimension, like an integer.
        dim_val = int(np.ravel(dim)[0])
    else:
        dim_val = None

    if dim is None and dim_xy % dim_val != 0:
        raise ValueError(f"Cannot split a vector of length {dim_xy} into two subsystems; please provide `dim`.")
    if dim_val is not None and (dim_val < 1 or dim_xy % dim_val != 0):
        raise ValueError(f"`dim` must be a positive divisor of the vector length {dim_xy}; got {dim_val}.")
    # Allow the user to enter in a single integer for dimension.
    if dim_val is not None:
        dim_arr = np.array([dim_val, dim_xy / dim_val])
        dim_arr[1] = int(np.round(dim_arr[1]))
    else:
        dim_arr = np.array(dim)
    if dim_arr.size != 2 or np.any(dim_arr < 1) or int(np.prod(dim_arr)) != dim_xy:
        raise ValueError(f"`dim` must give two positive dimensions whose product is {dim_xy}; got {dim_arr.tolist()}.")

    # It's faster to just compute the norm of `rho` directly if that will give
    # the correct answer.
    if k >= min(dim_arr):
        nrm = np.linalg.norm(rho, 2)
    else:
        coef, _, _ = schmidt_decomposition(rho, dim_arr, k)
        nrm = np.linalg.norm(coef)

    return nrm
