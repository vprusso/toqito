"""Check if a set of states form an unextendible product basis."""

from functools import cache
from itertools import combinations

import numpy as np
from scipy.linalg import null_space

from toqito.matrix_ops import tensor
from toqito.state_props import is_product


def is_unextendible_product_basis(vecs: list[np.ndarray], dims: list[int]) -> tuple[bool, np.ndarray | None]:
    r"""Check if a set of vectors form an unextendible product basis (UPB) [@bennett1999unextendible].

    Consider a multipartite quantum system \(\mathcal{H} = \bigotimes_{i=1}^{m} \mathcal{H}_{i}\) with \(m\)
    parties with respective dimensions \(d_i, i = 1, 2, ..., m\). An (incomplete orthogonal) product basis (PB) is a
    set \(S\) of pure orthogonal product states spanning a proper subspace \(\mathcal{H}_S\) of
    \(\mathcal{H}\).  An unextendible product basis (UPB) is a PB whose complementary subspace
    \(\mathcal{H}_S-\mathcal{H}\) contains no product state.  This function is inspired from `IsUPB` in
    [@qetlablink].

    Args:
        vecs: The list of states.
        dims: The list of dimensions.

    Returns:
        Returns a tuple. The first element is `True` if input is a UPB and `False` otherwise. The second element is a
        witness (a product state orthogonal to all the input vectors) if the input is a PB and `None` otherwise.

    Raises:
        ValueError: If no vectors are given.
        ValueError: If product of dimensions does not match the size of a vector.
        ValueError: If at least one vector is not a product state.

    Examples:
        See [tile()][toqito.states.tile.tile]. All the states together form a UPB:

        ```python exec="1" source="above" result="text"
        import numpy as np
        from toqito.states import tile
        from toqito.state_props import is_unextendible_product_basis
        upb_tiles = np.array([tile(i) for i in range(5)])
        dims = np.array([3, 3])
        print(is_unextendible_product_basis(upb_tiles, dims))
        ```

        However, the first 4 do not:

        ```python exec="1" source="above" result="text"
        import numpy as np
        from toqito.states import tile
        from toqito.state_props import is_unextendible_product_basis
        non_upb_tiles = np.array([tile(i) for i in range(4)])
        dims = np.array([3, 3])
        print(is_unextendible_product_basis(non_upb_tiles, dims))
        ```

        The orthogonal state is given by

        \[
            \frac{1}{\sqrt{2}} |2\rangle \left( |1\rangle + |2\rangle \right)
        \]

    """
    if len(vecs) == 0:
        raise ValueError("At least one vector must be provided.")

    vecs = np.array(vecs)
    dims = np.array(dims)

    if np.prod(dims) != vecs.shape[1]:
        raise ValueError("Product of dimensions does not equal the size of each vector")

    factors = []
    for vec in vecs:
        product, local = is_product(vec, dims)
        if not product:
            raise ValueError("At least one vector is not a product state")
        factors.append([np.ravel(factor) for factor in local])

    # The rows are bras, so a local witness is in their right kernel.
    local_rows = [np.stack(rows).conj() for rows in zip(*factors, strict=True)]
    row_norms = [np.linalg.norm(rows, axis=1) for rows in local_rows]

    @cache
    def search(party: int, remaining: tuple[int, ...]) -> tuple[np.ndarray, ...] | None:
        """Find local witnesses for the vectors still uncovered by earlier parties."""
        if not remaining:
            return tuple(np.eye(1, size).ravel() for size in dims[party:])

        active = local_rows[party][list(remaining)]
        dim = active.shape[1]
        kernel = null_space(active)
        if kernel.shape[1]:
            # One local vector covers every remaining input.
            return (kernel[:, 0], *search(party + 1, ()))
        if party == len(dims) - 1:
            return None

        # Any proper span of assigned factors can be enlarged to a hyperplane
        # using other active rows because those rows span this local space.
        cutoff = max(active.shape) * np.finfo(active.real.dtype).eps * row_norms[party][list(remaining)]
        for indices in combinations(range(len(remaining)), dim - 1):
            kernel = null_space(active[list(indices)])
            if kernel.shape[1] != 1:
                continue
            witness = kernel[:, 0]
            overlaps = np.abs(active @ witness)
            uncovered = tuple(index for index, keep in zip(remaining, overlaps > cutoff, strict=True) if keep)
            tail = search(party + 1, uncovered)
            if tail is not None:
                return (witness, *tail)
        return None

    witness = search(0, tuple(range(len(vecs))))
    if witness is None:
        return True, None
    return False, tensor(list(witness))
