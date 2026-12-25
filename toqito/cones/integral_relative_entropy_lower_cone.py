"""CVXPY constraints for the integral lower approximation of quantum relative entropy."""

import cvxpy
import numpy as np

from toqito.cones._integral_relative_entropy_helpers import (
    _integral_correction,
    _make_grid,
    _numeric_pair_for_sandwich,
    _require_valid_sandwich,
    _sandwich_parameters,
)
from toqito.cones._utils import _infer_hermitian, _require_square_2d, _symmetric_like_variable


def integral_relative_entropy_lower_cone(
    mat_x: cvxpy.Expression,
    mat_y: cvxpy.Expression,
    t: cvxpy.Expression,
    *,
    epsilon_dec: float = 1e-2,
    mu: float | None = None,
    lam: float | None = None,
    hermitian: bool = False,
) -> list[cvxpy.Constraint]:
    r"""Return CVXPY constraints for the integral lower approximation of \(D(X\|Y)\).

    Discretizes the integral representation of quantum relative entropy
    [@kossmann2024optimisingrelativeentropy] and enforces

    \[
        t \geqslant L_{\varepsilon}(X, Y),
    \]

    where \(L_{\varepsilon}\) is the lower SDP bound (with \(n \times n\) auxiliaries,
    not the \(n^2\) Kronecker lift of ``quantum_relative_entropy_epi_cone``).

    Sandwich endpoints \(\mu, \lambda\) are taken from ``mu`` / ``lam`` when provided;
    otherwise they are computed from ``mat_x.value`` and ``mat_y.value``.

    Args:
        mat_x: A CVXPY expression for an ``n x n`` PSD matrix \(X\).
        mat_y: A CVXPY expression for an ``n x n`` PSD matrix \(Y\).
        t: A CVXPY scalar (or ``1 x 1``) epigraph variable.
        epsilon_dec: Grid refinement parameter \(\varepsilon\).
        mu: Optional sandwich lower endpoint.
        lam: Optional sandwich upper endpoint.
        hermitian: Whether to use Hermitian variables instead of symmetric ones. Always on when an input is complex.

    Raises:
        ValueError: If ``mat_x`` or ``mat_y`` is not square 2D.
        ValueError: If shapes differ, sandwich is degenerate, or numeric values
            are missing when ``mu`` / ``lam`` are omitted.
        ValueError: If ``mu`` / ``lam`` are omitted and the support of \(X\) is not
            contained in the support of \(Y\).

    Returns:
        A list of CVXPY constraints.

    Examples:
        The constraints form an epigraph, so minimizing the scalar bounds the relative entropy
        from below. For these commuting states the exact value is 0.1308 nats.

        ```python exec="1" source="above" result="text"
        import cvxpy
        import numpy as np

        from toqito.cones import integral_relative_entropy_lower_cone

        mat_x = cvxpy.Constant(np.diag([0.75, 0.25]))
        mat_y = cvxpy.Constant(np.diag([0.5, 0.5]))
        bound = cvxpy.Variable()
        constraints = integral_relative_entropy_lower_cone(mat_x, mat_y, bound)
        problem = cvxpy.Problem(cvxpy.Minimize(bound), constraints)
        problem.solve(solver="SCS")

        print(f"{float(np.asarray(bound.value).item()):.4f}")
        ```


    """
    _require_square_2d(mat_x, "mat_x")
    _require_square_2d(mat_y, "mat_y")
    if mat_x.shape != mat_y.shape:
        raise ValueError("mat_x and mat_y must have the same shape")

    if mu is None or lam is None:
        if mu is not None or lam is not None:
            raise ValueError("mu and lam must both be provided or both omitted")
        x_val, y_val = _numeric_pair_for_sandwich(mat_x, mat_y)
        mu, lam = _sandwich_parameters(x_val, y_val, epsilon_dec)
    _require_valid_sandwich(mu, lam)

    grid = _make_grid(mu, lam, epsilon_dec)
    r = len(grid)
    alpha = [float(np.log(grid[k] / grid[k + 1])) for k in range(r - 1)]
    beta = [float(grid[k + 1] - grid[k]) for k in range(r - 1)]

    n = int(mat_x.shape[0])
    hermitian = _infer_hermitian(hermitian, mat_x, mat_y)
    mu_vars = [_symmetric_like_variable(n, hermitian=hermitian) for _ in range(r - 1)]
    constraints: list[cvxpy.Constraint] = [mu_vars[k] >> 0 for k in range(r - 1)]
    constraints.extend(mu_vars[k] - alpha[k] * mat_x - beta[k] * mat_y >> 0 for k in range(r - 1))
    bound = cvxpy.sum([cvxpy.trace(mu_vars[k]) for k in range(r - 1)]) + _integral_correction(mat_x, mat_y, lam)
    if hermitian:
        bound = cvxpy.real(bound)
    constraints.append(t >= bound)
    return constraints
