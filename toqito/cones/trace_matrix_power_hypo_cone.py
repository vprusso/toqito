"""CVXPY constraints for the hypograph of the matrix-power trace."""

# Adapted from CVXQUAD (https://github.com/hfawzi/cvxquad), BSD-2-Clause.
# Original implementation by Fawzi, Saunderson, et al.

import cvxpy
import numpy as np

from toqito.cones._utils import (
    _constant_value,
    _infer_hermitian,
    _is_psd_matrix,
    _require_square_2d,
    _symmetric_like_variable,
)
from toqito.cones.geometric_mean_hypo_cone import geometric_mean_hypo_cone


def trace_matrix_power_hypo_cone(
    mat_a: cvxpy.Expression,
    t: cvxpy.Expression,
    power: float,
    mat_c: np.ndarray | None = None,
    *,
    hermitian: bool = False,
) -> list[cvxpy.Constraint]:
    r"""Return CVXPY constraints for the hypograph of \(\operatorname{tr}(C A^{p})\).

    For ``power`` \(p \in [0, 1]\) the map \(A \mapsto \operatorname{tr}(C A^{p})\)
    is concave in \(A\) (with fixed PSD weight \(C\)). The constraints enforce

    \[
        t \leqslant \operatorname{tr}(C A^{p})
    \]

    approximately via the matrix geometric mean identity
    \(A^{p} = G_{p}(I, A)\). An auxiliary matrix ``T`` is introduced internally with

    \[
        G_{p}(I, A) \succeq T,
        \qquad
        t \leqslant \operatorname{tr}(C\, T)
    \]

    using the restricted hypograph (`fullhyp=False`) [@fawzi2015matrixgeometric].

    If ``mat_c`` is omitted, it defaults to the identity. A constant ``mat_a`` is
    evaluated with ``trace_matrix_power``, because the constraints above are inexact
    when it is singular. At ``power == 0`` this gives the projector onto the support
    of ``mat_a``, while a variable ``mat_a`` gives the identity. For a
    parameter expression at power zero, the support is evaluated each time
    the problem is solved. This support calculation does not propagate
    derivatives through the parameter.

    Args:
        mat_a: A CVXPY expression for a positive semidefinite matrix.
        t: A CVXPY scalar (or ``1 x 1``) hypograph variable.
        power: The matrix power \(p \in [0, 1]\).
        mat_c: A fixed positive semidefinite weight matrix (default: identity).
        hermitian: Whether to use Hermitian variables instead of symmetric ones. Always on when an input is complex.

    Raises:
        ValueError: If ``mat_a`` is not a square 2D expression, or is a constant that is not positive semidefinite.
        ValueError: If ``mat_c`` is not a square PSD numpy array of matching shape.
        ValueError: If ``power`` is not in ``[0, 1]``.

    Returns:
        A list of CVXPY constraints.

    Examples:
        ```python exec="1" source="above" result="text"
        import cvxpy
        import numpy as np
        from toqito.cones import trace_matrix_power_hypo_cone

        n = 2
        mat_a = np.array([[2.0, 1.0], [1.0, 2.0]])
        a_c = cvxpy.Constant(mat_a)
        t = cvxpy.Variable()
        cons = trace_matrix_power_hypo_cone(a_c, t, 0.5)
        prob = cvxpy.Problem(cvxpy.Maximize(t), cons)
        print(f"{prob.solve(solver=cvxpy.CLARABEL, verbose=False):.4f}")
        ```

    """
    _require_square_2d(mat_a, "mat_a")
    if power < 0 or power > 1:
        raise ValueError("power must be in the range [0, 1]")
    n = int(mat_a.shape[0])
    if mat_c is None:
        mat_c = np.eye(n)
    else:
        if not isinstance(mat_c, np.ndarray):
            raise ValueError("mat_c must be a numpy array")
        _require_square_2d(mat_c, "mat_c")
        if not _is_psd_matrix(mat_c):
            raise ValueError("mat_c must be a positive semidefinite matrix")
    if mat_a.shape != mat_c.shape:
        raise ValueError("mat_a and mat_c must have the same shape")

    hermitian = _infer_hermitian(hermitian, mat_a, mat_c)
    value = _constant_value(mat_a)
    if value is not None:
        from toqito.matrix_props import trace_matrix_power  # noqa: PLC0415

        return [t <= trace_matrix_power(value, power, mat_c)]
    if power == 0 and mat_a.is_constant() and mat_a.parameters():
        from toqito.matrix_props import trace_matrix_power  # noqa: PLC0415

        def evaluate_support_trace() -> float:
            value = mat_a.value
            if value is None:
                raise ValueError("Set the values of the parameters in mat_a before solving.")
            if hasattr(value, "toarray"):
                value = value.toarray()
            return trace_matrix_power(np.asarray(value), power, mat_c)

        # Recompute the support when parameter values change between solves.
        support_trace = cvxpy.CallbackParam(callback=evaluate_support_trace)
        return [mat_a >> 0, t <= support_trace]
    tau = _symmetric_like_variable(n, hermitian=hermitian)
    eye_n = cvxpy.Constant(np.eye(n))
    constraints = geometric_mean_hypo_cone(
        eye_n,
        mat_a,
        tau,
        power,
        fullhyp=False,
        hermitian=hermitian,
    )
    weighted_trace = cvxpy.trace(cvxpy.Constant(mat_c) @ tau)
    if hermitian:
        weighted_trace = cvxpy.real(weighted_trace)
    constraints.append(t <= weighted_trace)
    return constraints
