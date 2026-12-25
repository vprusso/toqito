"""Generates the partial trace of a matrix."""

import numpy as np
from cvxpy.expressions.expression import Expression
from cvxpy.expressions.variable import Variable

from toqito.matrix_ops._vec_maps import _apply_vec_map, _vec_partial_trace
from toqito.perms import permute_systems


def partial_trace(
    input_mat: np.ndarray | Expression | Variable,
    sys: int | list[int] | tuple | None = None,
    dim: int | list[int] | tuple | np.ndarray | None = None,
) -> np.ndarray | Expression:
    r"""Compute the partial trace of a matrix [@wikipediapartialtrace].

    The *partial trace* is defined as

    \[
        \left( \text{Tr} \otimes \mathbb{I}_{\mathcal{Y}} \right)
        \left(X \otimes Y \right) = \text{Tr}(X)Y
    \]

    where \(X \in \text{L}(\mathcal{X})\) and \(Y \in \text{L}(\mathcal{Y})\) are linear
    operators over complex Euclidean spaces \(\mathcal{X}\) and \(\mathcal{Y}\).

    Gives the partial trace of the matrix X, where the dimensions of the (possibly more than 2)
    subsystems are given by the vector `dim` and the subsystems to take the trace on are
    given by the scalar or vector `sys`.

    Args:
        input_mat: A square matrix.
        sys: The subsystem(s) to trace out, indexed starting from 0 (zero-based); defaults to `[1]`
            (the second subsystem). Note that `swap` indexes subsystems starting from 1 (one-based).
        dim: Dimension of the subsystems. If `None`, all dimensions are assumed to be equal.
            Accepted types are `int`, `list`, `tuple`, or `numpy.ndarray`.

    Returns:
        The partial trace of matrix `input_mat`.

    Raises:
        ValueError: If `input_mat` is not a 2D square matrix.
        ValueError: If `dim` is not an `int`, `list`, `tuple`, or `numpy.ndarray` of ints.
        ValueError: If `dim` contains a dimension less than 1.
        ValueError: If `dim` is a scalar that does not evenly divide the matrix dimension.
        ValueError: If the product of `dim` does not match the matrix dimension.
        ValueError: If any index in `sys` is negative or out of bounds, or appears more than once.
        ValueError: If `sys` is not an `int`, `list`, `tuple`, or `numpy.ndarray` of ints.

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

        Taking the partial trace over the second subsystem of \(X\) yields the following matrix

        \[
            X_{pt, 2} = \begin{pmatrix}
                        7 & 11 \\
                        23 & 27
                     \end{pmatrix}.
        \]

        By default, the partial trace function in `|toqito⟩` takes the trace of the second
        subsystem.
        ```python exec="1" source="above" result="text"
        import numpy as np
        from toqito.matrix_ops import partial_trace

        test_input_mat = np.arange(1, 17).reshape(4, 4)

        print(partial_trace(test_input_mat))
        ```

        By specifying the `sys = [0]` argument, we can perform the partial trace over the first
        subsystem (instead of the default second subsystem as done above). Performing the partial
        trace over the first subsystem yields the following matrix

        \[
            X_{pt, 1} = \begin{pmatrix}
                            12 & 14 \\
                            20 & 22
                        \end{pmatrix}
        \]
        ```python exec="1" source="above" result="text"
        import numpy as np
        from toqito.matrix_ops import partial_trace

        test_input_mat = np.arange(1, 17).reshape(4, 4)

        print(partial_trace(test_input_mat, [0]))
        ```

        We can also specify both dimension and system size as `list` arguments. Consider the
        following \(16\)-by-\(16\) matrix.
        ```python exec="1" source="above" result="text"
        import numpy as np
        from toqito.matrix_ops import partial_trace

        test_input_mat = np.arange(1, 257).reshape(16, 16)
        print(test_input_mat)
        ```

        We can take the partial trace on the first and third subsystems and assume that the size of
        each of the 4 systems is of dimension 2.
        ```python exec="1" source="above" result="text"
        import numpy as np
        from toqito.matrix_ops import partial_trace
        test_input_mat = np.arange(1, 257).reshape(16, 16)

        print(partial_trace(test_input_mat, [0, 2], [2, 2, 2, 2]))
        ```

    """
    if not isinstance(sys, (int, np.integer)):
        if sys is None:
            sys = [1]

    # Ensure input_mat is square.
    if input_mat.ndim != 2 or input_mat.shape[0] != input_mat.shape[1]:
        raise ValueError("input_mat must be a 2D square matrix.")
    n = input_mat.shape[0]

    if dim is None:
        d = int(round(np.sqrt(n)))
        if d * d != n:
            raise ValueError("Cannot infer subsystem dimensions directly. Please provide `dim`.")
        dim = np.array([d, d])
    elif isinstance(dim, (int, np.integer)):
        if dim < 1:
            raise ValueError(f"Invalid: `dim` must be a positive integer; got {dim}.")
        if n % dim != 0:
            raise ValueError("Invalid: If `dim` is a scalar, it must evenly divide matrix dimension.")
        dim = np.array([dim, n // dim])
    elif isinstance(dim, (list, tuple, np.ndarray)):
        dim = np.asarray(dim)
        if dim.ndim != 1:
            raise ValueError("Invalid: `dim` must be a 1D array-like of ints.")
        if np.any(dim < 1):
            raise ValueError(f"Invalid: the dimensions in `dim` must be positive; got {dim.tolist()}.")
        if len(dim) == 1:
            d = dim[0]
            if n % d != 0:
                raise ValueError("Invalid: If `dim` is a scalar, it must evenly divide matrix dimension.")
            dim = np.array([d, n // d])
    else:
        raise ValueError("Invalid: `dim` must be int or array-like of ints.")

    num_sys = len(dim)
    prod_dim = np.prod(dim)
    # Ensure product of dim matches matrix dimension.
    if prod_dim != n:
        raise ValueError("Product of `dim` must match the dimension of input_mat.")

    # Validate sys indices and compute subsystem product.
    if isinstance(sys, (int, np.integer)):
        if sys < 0 or sys >= num_sys:
            raise ValueError(f"Subsystem index {sys} is out of bounds; must be in [0, {num_sys}).")
        prod_dim_sys = dim[sys]
        sys = np.array([sys])

    elif isinstance(sys, (list, tuple, np.ndarray)):
        for s in sys:
            if s < 0 or s >= num_sys:
                raise ValueError(f"Subsystem index {s} is out of bounds; must be in [0, {num_sys}).")
        if len(set(int(s) for s in sys)) != len(sys):
            raise ValueError(f"Each subsystem in `sys` must appear only once; got {list(sys)}.")
        prod_dim_sys = int(np.prod([dim[i] for i in sys]))
        sys = np.array(sys)

    else:
        raise ValueError("Invalid: The variable `sys` must either be of type int or of a list of ints.")

    sub_prod = prod_dim // prod_dim_sys
    sub_sys_size = prod_dim_sys

    # A cvxpy expression is traced by one sparse linear map on its row-major
    # vectorization, which canonicalizes orders of magnitude faster than
    # rebuilding the result from scalar entries.
    if isinstance(input_mat, Expression):
        vec_map = _vec_partial_trace([int(d) for d in dim], [int(s) for s in sys])
        return _apply_vec_map(vec_map, input_mat, int(sub_prod))

    # Fast path: numeric input. `input_mat` is square with equal row and column
    # subsystem dimensions, so the partial trace is a direct tensor
    # contraction: reshape into a `(dim + dim)` tensor and contract each traced
    # subsystem's row index against its matching column index via `np.einsum`.
    # This avoids the gathered full copy that `permute_systems` materializes.
    # Object-dtype inputs fall through to the `permute_systems` implementation
    # below.
    if np.issubdtype(input_mat.dtype, np.number):
        sub_dims = dim.astype(int)
        tensor = input_mat.reshape(np.concatenate([sub_dims, sub_dims]))
        sys_set = {int(s) for s in sys}
        row_sub = list(range(num_sys))
        col_sub = [i if i in sys_set else i + num_sys for i in range(num_sys)]
        keep = [i for i in range(num_sys) if i not in sys_set]
        out_sub = keep + [i + num_sys for i in keep]
        result = np.einsum(tensor, row_sub + col_sub, out_sub, optimize=True)
        return result.reshape(sub_prod, sub_prod)

    remaining_sys = np.setdiff1d(np.arange(num_sys), sys, assume_unique=True)
    perm = np.concatenate([remaining_sys, sys]).astype(np.int32)

    a_mat = permute_systems(input_mat, perm, dim)

    ret_mat = np.reshape(
        a_mat,
        [sub_sys_size, sub_prod, sub_sys_size, sub_prod],
        order="F",
    )
    permuted_mat = ret_mat.transpose((1, 3, 0, 2))

    permuted_reshaped_mat = np.reshape(
        permuted_mat,
        [sub_prod, sub_prod, sub_sys_size**2],
        order="F",
    )

    diag_idx = np.arange(sub_sys_size) * (sub_sys_size + 1)
    pt_mat = permuted_reshaped_mat[:, :, diag_idx]
    pt_mat = np.sum(pt_mat, axis=2)

    return pt_mat
