"""Check if a set of states form an unextendible product basis."""

from itertools import permutations

import numpy as np
from more_itertools import set_partitions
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
    vecs = np.array(vecs)
    dims = np.array(dims)

    if np.prod(dims) != vecs.shape[1]:
        raise ValueError("Product of dimensions does not equal the size of each vector")

    if not all(is_product(vec, dims)[0] for vec in vecs):
        raise ValueError("At least one vector is not a product state")

    # Number of parties (m).
    num_parties = dims.shape[0]

    # Number of vectors (n).
    num_vecs = vecs.shape[0]

    # If n < m vectors are provided, then we cannot generate set partitions, so it is not a UPB. We will extend the set
    # with m-n null vectors and run the same algorithm.
    if (num_vecs := vecs.shape[0]) < num_parties:
        vecs = np.append(vecs, np.zeros(shape=(num_parties - num_vecs, *vecs.shape[1:])), axis=0)
        num_vecs = vecs.shape[0]

    # Split products. Keep a list per vector: the local factors have different lengths when the
    # dimensions differ, so they can't be stacked into one array.
    vecs_split = [[np.ravel(factor) for factor in is_product(vec, dims)[1]] for vec in vecs]

    # Acquire generator to m-partitions of [0, n-1].
    parts_unordered = set_partitions(list(range(num_vecs)), num_parties)

    # Memoize null-space SVDs. For a fixed party ``i`` the null space depends only
    # on the *set* of columns in the block (row order does not change the null
    # space), so each distinct ``(frozenset(block), i)`` pair is computed once per
    # partition rather than once for every one of the ``m!`` orderings.
    null_space_cache: dict[tuple[frozenset, int], np.ndarray] = {}

    for part_unordered in parts_unordered:
        for part_ordered in permutations(part_unordered):
            # Witness vectors.
            wit = []
            witness_found = True
            for i in range(num_parties):
                # Find the basis of the null space (memoized on the block/party).
                cache_key = (frozenset(part_ordered[i]), i)
                null_basis = null_space_cache.get(cache_key)
                if null_basis is None:
                    # For the i-th party, acquire the matrix.
                    mat = np.stack([vecs_split[col][i] for col in part_ordered[i]])
                    # `null_space(mat)` solves sum_k v_k x_k = 0, which is orthogonality to the conjugate
                    # of each factor v. Conjugate first so that <v|x> = 0 for complex factors too.
                    null_basis = null_space(mat.conj())
                    null_space_cache[cache_key] = null_basis
                # If null space is empty then break.
                if null_basis.shape[1] == 0:
                    witness_found = False
                    break
                # If null space is non-empty, add a basis vector of null space to witness.
                wit.append(null_basis[:, 0])
            # If witness was found, then it is not a UPB, return tensor product of witness vectors.
            if witness_found:
                # If wit is empty, tensor returns None.
                return False, tensor(wit)

    # If no witness was found, it is a UPB.
    return True, None
