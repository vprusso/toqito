"""Generates the realignment channel of a matrix."""

import cvxpy
import numpy as np
from cvxpy.expressions.expression import Expression
from scipy import sparse


def realignment(
    input_mat: np.ndarray | Expression, dim: int | list[int] | np.ndarray | None = None
) -> np.ndarray | Expression:
    r"""Compute the realignment of a bipartite operator [@lupo2008bipartite].

    Gives the realignment of the matrix `input_mat`. By default, the number of rows and
    columns of `input_mat` are assumed to be perfect squares, so that both subsystems have
    equal dimension. The realignment is defined by mapping the operator \(|ij \rangle
    \langle kl |\) to \(|ik \rangle \langle jl |\) and extending linearly.

    If `input_mat` is non-square, different row and column dimensions can be specified by
    putting the row dimensions in the first row of `dim` and the column dimensions in the
    second row of `dim`.

    Args:
        input_mat: The input matrix, as a numpy array or a cvxpy expression.
        dim: Default has all equal dimensions.

    Returns:
        The realignment map matrix.

    Raises:
        ValueError: If dimension of matrix is invalid, or `dim` has an entry below 1.

    Examples:
        The standard realignment map

        Using `|toqito⟩`, we can generate the standard realignment map as follows. When viewed as a
        map on block matrices, the realignment map takes each block of the original matrix and makes
        its vectorization the rows of the realignment matrix. This is illustrated by the following
        small example:

        ```python exec="1" source="above" result="text"
        import numpy as np
        from toqito.channels import realignment

        test_input_mat = np.arange(1, 17).reshape(4, 4)

        print(realignment(test_input_mat))
        ```

    """
    # Realigning only moves entries, so realign the row-major positions and index the expression with them.
    if isinstance(input_mat, Expression):
        positions = realignment(np.arange(input_mat.size).reshape(input_mat.shape), dim)
        return cvxpy.vec(input_mat, order="C")[positions]
    if sparse.issparse(input_mat):
        input_mat = input_mat.toarray()

    dim_mat = input_mat.shape
    if dim is not None and np.any(np.asarray(dim) < 1):
        raise ValueError(f"InvalidDim: the dimensions in `dim` must be positive; got {np.asarray(dim).tolist()}.")
    round_dim = np.round(np.sqrt(dim_mat))
    if dim is None:
        # One row per matrix side: both row subsystems, then both column subsystems.
        dim_arr = np.array([round_dim, round_dim]).T
    elif isinstance(dim, list):
        dim_arr = np.array(dim)
    elif isinstance(dim, (int, np.integer)):
        dim_arr = np.array([int(dim), int(dim_mat[0] / dim)])
        dim_arr[1] = np.round(dim_arr[1])
    else:
        dim_arr = dim

    # Dimension if row vector.
    if len(dim_arr.shape) == 1:
        dim_arr = dim_arr[:].T
        dim_arr = np.array([dim_arr, dim_arr])

    # Dimension is column vector.
    if min(dim_arr.shape) == 1:
        dim_arr = dim_arr[:].T[0]
        dim_arr = np.array([dim_arr, dim_arr])

    dim_arr = np.asarray(dim_arr).astype(int)
    if np.any(np.prod(dim_arr, axis=1) != dim_mat):
        raise ValueError("InvalidDim: The dimensions specified in dim do not agree with the size of input_mat.")
    (row_a, row_b), (col_a, col_b) = dim_arr

    return input_mat.reshape(row_a, row_b, col_a, col_b).transpose(0, 2, 1, 3).reshape(row_a * col_a, row_b * col_b)
