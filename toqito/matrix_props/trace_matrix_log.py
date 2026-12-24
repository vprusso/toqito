r"""Computes \(\operatorname{tr}(C \log A)\) for positive semidefinite matrices \(A\) and \(C\)."""

# Adapted from CVXQUAD (https://github.com/hfawzi/cvxquad), BSD-2-Clause.
# Original implementation by Fawzi, Saunderson, et al.

import cvxpy
import numpy as np

from toqito.cones._utils import _reject_nonconstant_cvxpy, _require_square_2d
from toqito.matrix_props import is_positive_semidefinite


def trace_matrix_log(
    mat_x: np.ndarray | cvxpy.Expression,
    mat_c: np.ndarray | None = None,
) -> float:
    r"""Return \(\operatorname{tr}(C \log A)\) for positive semidefinite matrices \(A\) and \(C\).

    If `mat_c` is not provided, it is set to the identity matrix.

    Assuming that `mat_c` is a fixed positive semidefinite matrix, the function
    is concave in `mat_x` [@fawzi2017matrixlogarithm].

    This function evaluates the formula numerically. Constant CVXPY expressions
    with a concrete ``.value`` are routed through the numeric path. Affine or
    variable CVXPY inputs are not supported; use
    [trace_matrix_log_hypo_cone][toqito.cones.trace_matrix_log_hypo_cone] for composition in a
    parent SDP (with quadrature parameters ``m``, ``k``, ``apx``).

    When `mat_x` is singular, the logarithm is \(-\infty\) on the kernel of `mat_x`.
    The function then returns `-np.inf` if `mat_c` is nonzero on that kernel, which is
    always the case for the default identity `mat_c`. If `mat_c` vanishes on the kernel,
    the kernel does not contribute (the convention \(0 \log 0 = 0\)) and the value is
    computed on the support of `mat_x`. An eigenvalue of `mat_x` counts as zero when it
    is at most \(n \varepsilon \lambda_{\max}\), where \(n\) is the dimension,
    \(\varepsilon\) the machine epsilon of the input's precision, and
    \(\lambda_{\max}\) the largest eigenvalue.

    Args:
        mat_x: A numpy array or constant CVXPY expression representing a positive
            semidefinite matrix.
        mat_c: A numpy array representing a positive semidefinite matrix.

    Raises:
        ValueError: If mat_x is not a square 2D matrix.
        ValueError: If mat_c is not a square 2D matrix.
        ValueError: If mat_x is not a numpy array or a cvxpy expression.
        ValueError: If mat_x is not a positive semidefinite matrix.
        ValueError: If mat_c is not a numpy array.
        ValueError: If mat_c is not a positive semidefinite matrix.
        ValueError: If mat_x and mat_c do not have the same shape.
        ValueError: If a constant CVXPY expression has no numeric ``.value``.
        ValueError: If affine or variable CVXPY inputs are passed.

    Returns:
        A float representing the value of the trace of the matrix logarithm. This is
        `-np.inf` when `mat_x` is singular and `mat_c` is nonzero on its kernel.

    Examples:
        For a diagonal matrix the trace of the matrix logarithm is the sum of the logarithms of
        the eigenvalues, so this returns log(1) + log(2) = log(2).

        ```python exec="1" source="above" result="text"
        import numpy as np

        from toqito.matrix_props import trace_matrix_log

        print(f"{trace_matrix_log(np.diag([1.0, 2.0])):.4f}")
        ```

        A singular matrix has a zero eigenvalue, so the trace of its logarithm is
        \(-\infty\). With a weight matrix that vanishes on the kernel, only the support
        contributes.

        ```python exec="1" source="above" result="text"
        import numpy as np

        from toqito.matrix_props import trace_matrix_log

        mat_x = np.diag([2.0, 0.0])
        print(trace_matrix_log(mat_x))
        print(f"{trace_matrix_log(mat_x, np.diag([1.0, 0.0])):.4f}")
        ```

    """
    if not isinstance(mat_x, (np.ndarray, cvxpy.Expression)):
        raise ValueError("mat_x must be a numpy array or a cvxpy expression")
    _require_square_2d(mat_x, "mat_x")
    if mat_c is None:
        mat_c = np.eye(mat_x.shape[0])
    else:
        if not isinstance(mat_c, np.ndarray):
            raise ValueError("mat_c must be a numpy array")
        _require_square_2d(mat_c, "mat_c")
        if not is_positive_semidefinite(mat_c):
            raise ValueError("mat_c must be a positive semidefinite matrix")
    if mat_x.shape != mat_c.shape:
        raise ValueError("mat_x and mat_c must have the same shape")

    if isinstance(mat_x, np.ndarray):
        if not is_positive_semidefinite(mat_x):
            raise ValueError("mat_x must be a positive semidefinite matrix")
        return _trace_matrix_log_numeric(mat_x, mat_c)

    if isinstance(mat_x, cvxpy.Expression) and mat_x.is_constant():
        x_val = mat_x.value
        if x_val is None:
            raise ValueError(
                "Constant CVXPY expression has no numeric value; set parameter `.value` "
                "or pass mat_x as a numpy.ndarray."
            )
        return trace_matrix_log(np.asarray(x_val), mat_c)

    _reject_nonconstant_cvxpy(mat_x)


def _trace_matrix_log_numeric(mat_x: np.ndarray, mat_c: np.ndarray) -> float:
    r"""Evaluate \(\operatorname{tr}(C \log X)\) from the eigendecomposition of \(X\).

    Writing \(X = \sum_i \lambda_i |v_i\rangle\langle v_i|\), the value is
    \(\sum_i \log(\lambda_i) \langle v_i| C |v_i\rangle\). Eigenvalues that are zero to
    within rounding error span the kernel of \(X\), where the logarithm is \(-\infty\).
    """
    dim = mat_x.shape[0]
    if dim == 0:
        return 0.0
    evals, evecs = np.linalg.eigh(mat_x)
    weights = np.real(np.einsum("ji,jk,ki->i", evecs.conj(), mat_c, evecs))

    # Rounding error at the working precision of each input.
    eps_x = np.finfo(evals.dtype).eps
    eps_c = np.finfo(mat_c.dtype).eps if np.issubdtype(mat_c.dtype, np.inexact) else eps_x
    eval_max = np.abs(evals).max()

    in_kernel = evals <= dim * eps_x * eval_max
    support = ~in_kernel
    if np.any(in_kernel):
        # `mat_c` is positive semidefinite, so it vanishes on the kernel exactly
        # when its total weight there is zero. Two sources of rounding error can
        # make that weight slightly nonzero: the entries of `mat_c` itself, and
        # the computed kernel, which is only known up to an angle of about
        # `eps * eval_max / gap`, where `gap` is the smallest eigenvalue on the
        # support. The second error enters the weight quadratically.
        norm_c = np.linalg.norm(mat_c, 2)
        tol = dim * max(eps_x, eps_c) * norm_c
        if np.any(support):
            tol += norm_c * (dim * eps_x * eval_max / evals[support].min()) ** 2
        if np.sum(weights[in_kernel]) > tol:
            return float(-np.inf)
    return float(np.sum(np.log(evals[support]) * weights[support]))
