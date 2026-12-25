"""Generates the partial transpose of a matrix."""

import cvxpy
import numpy as np
from cvxpy.expressions.expression import Expression
from cvxpy.expressions.variable import Variable
from scipy import sparse

from toqito.matrix_ops._vec_maps import _vec_partial_transpose_perm
from toqito.matrix_ops.expr_as_np_array import expr_as_np_array
from toqito.matrix_ops.np_array_as_expr import np_array_as_expr
from toqito.perms import permute_systems


def partial_transpose(
    rho: np.ndarray | Expression | Variable,
    sys: list[int] | tuple[int, ...] | np.ndarray | int | None = None,
    dim: int | list[int] | np.ndarray | None = None,
) -> np.ndarray | Expression:
    r"""Compute the partial transpose of a matrix [@wikipediapereshorodecki].

    The *partial transpose* is defined as

    \[
        \left( \text{T} \otimes \mathbb{I}_{\mathcal{Y}} \right)
        \left(X\right)
    \]

    where \(X \in \text{L}(\mathcal{X})\) is a linear operator over the complex Euclidean
    space \(\mathcal{X}\) and where \(\text{T}\) is the transpose mapping
    \(\text{T} \in \text{T}(\mathcal{X})\) defined as

    \[
        \text{T}(X) = X^{\text{T}}
    \]

    for all \(X \in \text{L}(\mathcal{X})\).

    By default, the returned matrix is the partial transpose of the matrix `rho`, where it
    is assumed that the number of rows and columns of `rho` are both perfect squares and
    both subsystems have equal dimension. The transpose is applied to the second subsystem.

    In the case where `sys` amd `dim` are specified, this function gives the partial
    transpose of the matrix `rho` where the dimensions of the (possibly more than 2)
    subsystems are given by the vector `dim` and the subsystems to take the partial
    transpose are given by the scalar or vector `sys`. If `rho` is non-square,
    different row and column dimensions can be specified by putting the row dimensions in the
    first row of `dim` and the column dimensions in the second row of `dim`.

    Args:
        rho: A matrix.
        sys: The subsystem(s) to transpose, indexed starting from 0 (zero-based); defaults to `[1]`
            (the second subsystem). Note that `swap` indexes subsystems starting from 1 (one-based).
        dim: Dimension of the subsystems. If `None`, all dimensions are assumed to be equal.

    Returns:
        The partial transpose of matrix `rho`.

    Raises:
        ValueError: If matrix dimensions are not square.
        ValueError: If an index in `sys` is out of range or repeated.

    Examples:
        Consider the following matrix

        \[
            X = \begin{pmatrix}
                    1 & 2 & 3 & 4 \\
                    5 & 6 & 7 & 8 \\
                    9 & 10 & 11 & 12 \\
                    13 & 14 & 15 & 16
                \end{pmatrix}.
        \]

        Performing the partial transpose on the matrix \(X\) over the second
        subsystem yields the following matrix

        \[
            X_{pt, 2} = \begin{pmatrix}
                        1 & 5 & 3 & 7 \\
                        2 & 6 & 4 & 8 \\
                        9 & 13 & 11 & 15 \\
                        10 & 14 & 12 & 16
                     \end{pmatrix}.
        \]

        By default, in `|toqito⟩`, the partial transpose function performs the transposition on
        the second subsystem as follows.
        ```python exec="1" source="above" result="text"
        import numpy as np
        from toqito.matrix_ops import partial_transpose

        test_input_mat = np.arange(1, 17).reshape(4, 4)

        print(partial_transpose(test_input_mat))
        ```

        By specifying the `sys = 1` argument, we can perform the partial transpose over the
        first subsystem (instead of the default second subsystem as done above). Performing the
        partial transpose over the first subsystem yields the following matrix

        \[
            X_{pt, 1} = \begin{pmatrix}
                            1 & 2 & 9 & 10 \\
                            5 & 6 & 13 & 14 \\
                            3 & 4 & 11 & 12 \\
                            7 & 8 & 15 & 16
                        \end{pmatrix}.
        \]
        ```python exec="1" source="above" result="text"
        import numpy as np
        from toqito.matrix_ops import partial_transpose

        test_input_mat = np.arange(1, 17).reshape(4, 4)

        print(partial_transpose(test_input_mat, 1))
        ```

    """
    if not isinstance(sys, (int, np.integer)):
        if sys is None:
            sys = [1]

    sqrt_rho_dims = np.round(np.sqrt(list(rho.shape)))

    if dim is None:
        dim = np.array([[sqrt_rho_dims[0], sqrt_rho_dims[0]], [sqrt_rho_dims[1], sqrt_rho_dims[1]]])
    # Copy `dim`, since its entries are swapped below, and treat a scalar as a one-entry vector.
    dim = np.array(dim, ndmin=1)
    if isinstance(sys, (list, tuple)):
        sys = np.array(sys)
    if isinstance(sys, (int, np.integer)):
        sys = np.array([sys])

    # Allow the user to enter a single number for dim.
    if (num_sys := max(dim.shape)) == 1:
        dim = np.array([dim, list(rho.shape)[0] / dim])
        if np.abs(dim[1] - np.round(dim[1]))[0] >= 2 * list(rho.shape)[0] * np.finfo(float).eps:
            raise ValueError(
                "InvalidDim: If `dim` is a scalar, `rho` must be "
                "square and `dim` must evenly divide `len(rho)`; "
                "please provide the `dim` array containing the "
                "dimensions of the subsystems."
            )
        dim[1] = np.round(dim[1])
        num_sys = 2

    # Allow the user to enter a vector for dim if X is square.
    if min(dim.shape) == 1 or len(dim.shape) == 1:
        # Force dim to be a row vector.
        dim = dim.T.flatten()
        dim = np.array([dim, dim])

    if any(not 0 <= s < num_sys for s in sys) or len(set(sys)) != len(sys):
        raise ValueError(f"Each index in `sys` must appear once and be in [0, {num_sys}); got {[int(s) for s in sys]}.")

    square_subsystems = np.array_equal(dim[0, :], dim[1, :])

    # A cvxpy expression on equal row and column subsystem dimensions is
    # transposed by permuting its row-major vectorization, which canonicalizes
    # orders of magnitude faster than rebuilding the result from scalar
    # entries. The genuine non-square case still goes through the entrywise
    # object array.
    if isinstance(rho, Expression):
        if not square_subsystems:
            return np_array_as_expr(partial_transpose(expr_as_np_array(rho), sys, dim))
        perm = _vec_partial_transpose_perm([int(d) for d in dim[0, :]], [int(s) for s in sys])
        return cvxpy.reshape(cvxpy.vec(rho, order="C")[perm], rho.shape, order="C")

    # Fast path: square / equal-dimension subsystems with a numeric input. Here
    # the row and column subsystem dimensions coincide, so the partial
    # transpose is a pure index swap on a `(dim + dim)` tensor: reshape `rho`
    # into a rank-`2 * num_sys` tensor, swap each traced subsystem's row axis
    # `s` with its column axis `s + num_sys`, then reshape back. This avoids
    # the gathered full copy that `permute_systems` materializes. The genuine
    # non-square case (a 2-row `dim` with differing row/column dimensions) and
    # object inputs fall through to the `permute_systems` implementation below.
    # SciPy's `*_matrix` classes are always 2-D, so they cannot be reshaped into the tensor below. A sparse array can,
    # and gives the same `coo_array` result.
    if isinstance(rho, sparse.spmatrix):
        rho = sparse.coo_array(rho)
    if np.issubdtype(rho.dtype, np.number) and square_subsystems:
        sub_dims = dim[0, :].astype(int)
        axes = list(range(2 * num_sys))
        for s in sys:
            axes[s], axes[s + num_sys] = axes[s + num_sys], axes[s]
        mat_dim = int(np.prod(sub_dims))
        return rho.reshape(np.concatenate([sub_dims, sub_dims])).transpose(axes).reshape(mat_dim, mat_dim)

    prod_dim_r = int(np.prod(dim[0, :]))
    prod_dim_c = int(np.prod(dim[1, :]))

    sub_prod_r = np.prod(dim[0, sys])
    sub_prod_c = np.prod(dim[1, sys])

    sub_sys_vec_r = prod_dim_r * np.ones(int(sub_prod_r)) / sub_prod_r
    sub_sys_vec_c = prod_dim_c * np.ones(int(sub_prod_c)) / sub_prod_c

    set_diff = list(set(list(range(num_sys))) - set(sys))
    perm = (sys).tolist()[:]
    perm.extend(set_diff)

    # Permute the subsystems so that we just have to do the partial transpose
    # on the first (potentially larger) subsystem.
    # The reshapes below need a dense array, while `permute_systems` keeps a sparse matrix sparse.
    if sparse.issparse(rho):
        rho = rho.toarray()
    rho_permuted = permute_systems(rho, perm, dim)

    x_tmp = np.reshape(
        rho_permuted,
        [
            int(sub_sys_vec_r[0]),
            int(sub_prod_r),
            int(sub_sys_vec_c[0]),
            int(sub_prod_c),
        ],
        order="F",
    )
    y_tmp = np.transpose(x_tmp, [0, 3, 2, 1])
    z_tmp = np.reshape(
        y_tmp,
        [
            int(sub_sys_vec_r[0]) * int(sub_prod_c),
            int(sub_sys_vec_c[0]) * int(sub_prod_r),
        ],
        order="F",
    )

    # Return the subsystems back to their original positions.
    dim[:, sys] = np.flipud(dim[:, sys])

    dim = dim[:, (np.array(perm)).tolist()]

    return permute_systems(z_tmp, perm, dim, False, True)
