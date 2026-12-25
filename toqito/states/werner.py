"""Werner states.

Werner states are mixtures of projectors onto the symmetric and permutation operator that exchanges the two subsystems.
"""

import itertools
import math
import numbers

import numpy as np

from toqito.perms import permutation_operator, swap_operator


def werner(dim: int, alpha: float | list[float]) -> np.ndarray:
    r"""Produce a Werner state [@werner1989quantum].

    A Werner state is a state of the following form

    \[
        \begin{equation}
            \rho_{\alpha} = \frac{1}{d^2 - d\alpha} \left(\mathbb{I} \otimes
            \mathbb{I} - \alpha S \right) \in \mathbb{C}^d \otimes \mathbb{C}^d.
        \end{equation}
    \]

    Yields a Werner state with parameter `alpha` acting on `(dim * dim)`- dimensional space. More
    specifically, \(\rho\) is the density operator defined by \((\mathbb{I} - \)alpha` S)` (normalized to have
    trace 1), where \(\mathbb{I}\) is the density operator and \(S\) is the operator that swaps two copies of
    `dim`-dimensional space (see swap and swap_operator for example).

    If `alpha` is a vector with \(p!-1\) entries, for some integer \(p > 1\), then a multipartite Werner
    state is returned. This multipartite Werner state is the normalization of I - `alpha(1)*P(2)` - ... -
    `alpha(p!-1)*P(p!)`, where P(i) is the operator that permutes p subsystems according to the i-th permutation when
    they are written in lexicographical order (for example, the lexicographical ordering when p = 3 is: `[1, 2, 3], [1,
    3, 2], [2, 1,3], [2, 3, 1], [3, 1, 2], [3, 2, 1],` so P(4) in this case equals permutation_operator(dim, [2, 3, 1]).

    The adjoint of P(i) is the operator of the inverse permutation, so the state is Hermitian only when each permutation
    and its inverse have equal weights in `alpha`. When p = 3 this means that `alpha(3)` and `alpha(4)`, the weights of
    the two 3-cycles, must be equal. The weights must also give a positive semidefinite matrix. When p = 2 this means
    that `alpha(1)` is in the interval \([-1, 1]\), as for a scalar `alpha`.

    Args:
        dim: The dimension of the Werner state.
        alpha: Parameter to specify Werner state.

    Returns:
        A Werner state of dimension `dim`.

    Raises:
        ValueError: If `alpha` is a vector whose length is not \(p!-1\) for some integer \(p > 1\), if it gives a
            permutation and its inverse different weights, if its weights do not give a positive semidefinite matrix,
            if a scalar `alpha` is outside \([-1, 1]\), or if `alpha` is neither a real number nor a list.
        ValueError: If `dim` is not a positive integer, or if `dim = 1` and `alpha = 1` (the antisymmetric subspace is
            empty, so there is no state to normalize).

    Examples:
        Computing the qutrit Werner state with \(\alpha = 1/2\) can be done in `|toqito⟩` as

        ```python exec="1" source="above" result="text"
        from toqito.states import werner
        print(werner(3, 1 / 2))
        ```


        We may also compute multipartite Werner states in `|toqito⟩` as well.

        ```python exec="1" source="above" result="text"
        from toqito.states import werner
        print(werner(2, [0.01, 0.02, 0.03, 0.03, 0.05]))
        ```

    """
    if dim < 1:
        raise ValueError(f"The dimension must be a positive integer; got {dim}.")
    # Multipartite Werner state.
    if isinstance(alpha, list):
        n_fac = len(alpha) + 1
        # Compute the number of parties p from `len(alpha) = p! - 1`.
        n_var = 2
        while math.factorial(n_var) < n_fac:
            n_var += 1
        if math.factorial(n_var) != n_fac:
            raise ValueError("InvalidAlpha: The `alpha` vector must contain p!-1 entries for some integer p > 1.")

        # itertools.permutations yields the permutations in lexicographic order, identity first.
        perms = list(itertools.permutations(range(n_var)))

        # The adjoint of a permutation operator is the operator of the inverse permutation, so the state is Hermitian
        # only when each permutation has the same weight as its inverse.
        weights = dict(zip(perms[1:], alpha))
        for perm, weight in weights.items():
            inverse = tuple(perm.index(i) for i in range(n_var))
            if not np.isclose(weight, weights[inverse]):
                raise ValueError("InvalidAlpha: A permutation and its inverse must have equal weights in `alpha`.")

        rho = np.identity(dim**n_var)
        for i in range(1, n_fac):
            rho -= alpha[i - 1] * permutation_operator(dim, perms[i])
        trace = np.trace(rho)
        # A matrix with trace zero cannot be normalized, and it has a negative eigenvalue unless it is zero.
        if not np.isclose(trace, 0):
            rho = rho / trace
            evals = np.linalg.eigvalsh(rho)
            # Weights on the boundary give a zero eigenvalue, which rounding can make slightly negative.
            if evals[0] >= -1e-8 * evals[-1]:
                return rho
        raise ValueError("InvalidAlpha: The weights in `alpha` must give a positive semidefinite matrix.")

    # Bipartite Werner state (any real scalar alpha, e.g. werner(d, 1) for the antisymmetric projector). bool is
    # excluded because it is a subclass of int.
    if isinstance(alpha, numbers.Real) and not isinstance(alpha, bool):
        if not -1 <= alpha <= 1:
            raise ValueError("InvalidAlpha: For a bipartite Werner state, `alpha` must be in the interval [-1, 1].")
        n_fac = 2
        if np.isclose(dim, alpha):
            raise ValueError(
                "InvalidAlpha: `alpha = 1` needs `dim >= 2`; the antisymmetric subspace of 1 x 1 is empty."
            )
        return (np.identity(dim**2) - alpha * swap_operator(dim)) / (dim * (dim - alpha))

    raise ValueError("Alpha must be either a real number or a list of floats.")
