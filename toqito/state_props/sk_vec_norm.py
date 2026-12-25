"""Compute the S(k)-norm of a vector."""

import numpy as np

from toqito.matrix_ops.validate_bipartite_dim import validate_bipartite_dim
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
        k: A positive integer.
        dim: The dimension of the two sub-systems. By default it's assumed to be equal.

    Returns:
        The S(k)-norm of `rho`.

    Raises:
        ValueError: If `k` is not a positive integer.
        ValueError: If `dim` does not split `rho` into two subsystems.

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
    if k < 1:
        raise ValueError(f"`k` must be a positive integer; got {k}.")

    # Work with a column vector so that 1-D and row vectors are handled the same way; the length of a
    # row vector is not `rho.shape[0]`.
    rho = np.reshape(rho, (-1, 1))

    # Without `dim`, use the split closest to two equal dimensions.
    if dim is None:
        dim = int(np.round(np.sqrt(rho.shape[0])))
    dims = validate_bipartite_dim(rho, dim)

    # It's faster to just compute the norm of `rho` directly if that will give
    # the correct answer.
    if k >= min(dims):
        nrm = np.linalg.norm(rho, 2)
    else:
        coef, _, _ = schmidt_decomposition(rho, dims, k)
        nrm = np.linalg.norm(coef)

    return nrm
