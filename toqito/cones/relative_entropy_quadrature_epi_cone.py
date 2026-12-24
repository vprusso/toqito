"""CVXPY constraints for the epigraph of element-wise relative entropy."""

# Adapted from CVXQUAD (https://github.com/hfawzi/cvxquad), BSD-2-Clause.
# Original implementation by Fawzi, Saunderson, et al.

import cvxpy
import numpy as np

from toqito.cones.operator_relative_entropy_epi_cone import _quadrature_nodes


def _expr_size(expr: cvxpy.Expression) -> int:
    if not expr.shape:
        return 1
    return int(np.prod(expr.shape))


def _broadcast_expressions(
    vec_x: cvxpy.Expression,
    vec_y: cvxpy.Expression,
) -> tuple[cvxpy.Expression, cvxpy.Expression, tuple[int, ...]]:
    """Broadcast ``vec_x`` and ``vec_y`` like CVXQUAD ``rel_entr_quad.m``."""
    x_size = _expr_size(vec_x)
    y_size = _expr_size(vec_y)

    if x_size == 1:
        sz = tuple(int(d) for d in vec_y.shape)
        if sz and x_size != y_size:
            vec_x = cvxpy.multiply(vec_x, np.ones(sz))
    elif y_size == 1:
        sz = tuple(int(d) for d in vec_x.shape)
        # ``x_size != 1`` here, so ``sz`` is nonempty for ordinary CVXPY shapes.
        vec_y = cvxpy.multiply(vec_y, np.ones(sz))
    elif vec_x.shape == vec_y.shape:
        sz = tuple(int(d) for d in vec_x.shape)
    else:
        raise ValueError("The dimensions of vec_x and vec_y are not compatible.")

    return vec_x, vec_y, sz


def _elementwise_psd_blocks(a: cvxpy.Expression, b: cvxpy.Expression, c: cvxpy.Expression) -> cvxpy.Constraint:
    r"""Require \([[a_i, b_i], [b_i, c_i]] \succeq 0\) for every entry i, as one second-order cone constraint."""
    return cvxpy.SOC(a + c, cvxpy.vstack([2 * b, a - c]), axis=0)


def relative_entropy_quadrature_epi_cone(
    vec_x: cvxpy.Expression,
    vec_y: cvxpy.Expression,
    z: cvxpy.Expression,
    *,
    m: int = 3,
    k: int = 3,
    apx: int = 0,
) -> list[cvxpy.Constraint]:
    r"""Return CVXPY constraints for the epigraph of element-wise relative entropy.

    For positive vectors (or arrays) \(x\) and \(y\), the map

    \[
        (x, y) \mapsto x \odot \log(x \oslash y)
    \]

    is jointly convex. The constraints enforce

    \[
        z \geqslant x \odot \log(x \oslash y)
    \]

    element-wise with the approximation of ``operator_relative_entropy_epi_cone``
    for ``1 x 1`` blocks, matching CVXQUAD ``rel_entr_quad.m``
    [@fawzi2015matrixgeometric]. Each second-order cone constraint covers all
    entries, so their number depends on ``m`` and ``k`` but not on the length of
    the vectors.

    Args:
        vec_x: A CVXPY expression for a positive vector / array.
        vec_y: A CVXPY expression for a positive vector / array, broadcastable
            with ``vec_x``.
        z: A CVXPY expression for the epigraph variable, with the broadcast
            shape of ``vec_x`` and ``vec_y``.
        m: The number of quadrature nodes to use.
        k: The number of square-roots to take.
        apx: Approximation mode passed to
            ``operator_relative_entropy_epi_cone``: ``-1`` / ``0`` / ``1``.

    Raises:
        ValueError: If ``vec_x`` and ``vec_y`` have incompatible shapes.
        ValueError: If ``z`` does not match the broadcast shape.
        ValueError: If ``m`` or ``k`` is less than 1.
        ValueError: If ``apx`` is not ``-1``, ``0``, or ``1``.

    Returns:
        A list of CVXPY constraints.

    Examples:
        ```python exec="1" source="above" result="text"
        import cvxpy
        import numpy as np
        from toqito.cones import relative_entropy_quadrature_epi_cone

        vec_x = np.array([0.3, 0.7])
        vec_y = np.array([0.5, 0.5])
        z = cvxpy.Variable(2)
        cons = relative_entropy_quadrature_epi_cone(
            cvxpy.Constant(vec_x),
            cvxpy.Constant(vec_y),
            z,
        )
        prob = cvxpy.Problem(cvxpy.Minimize(cvxpy.sum(z)), cons)
        print(f"{prob.solve(solver=cvxpy.CLARABEL, verbose=False):.4f}")
        ```

    """
    if m < 1:
        raise ValueError("m must be at least 1")
    if k < 1:
        raise ValueError("k must be at least 1")
    if apx not in (-1, 0, 1):
        raise ValueError("apx must be -1, 0, or 1")

    vec_x, vec_y, sz = _broadcast_expressions(vec_x, vec_y)
    z_shape = tuple(int(d) for d in z.shape)
    if z_shape != sz:
        raise ValueError("z must have the broadcast shape of vec_x and vec_y")

    n = int(np.prod(sz)) if sz else 1
    if n == 0:
        return []

    x_flat = cvxpy.reshape(vec_x, (n,), order="F")
    y_flat = cvxpy.reshape(vec_y, (n,), order="F")
    z_flat = cvxpy.reshape(z, (n,), order="F")

    constraints: list[cvxpy.Constraint] = []

    # After k steps, mean is at most the weighted geometric mean x^(1 - 2^-k) y^(2^-k).
    mean = y_flat
    for _ in range(k):
        next_mean = cvxpy.Variable(n)
        constraints.append(_elementwise_psd_blocks(x_flat, next_mean, mean))
        mean = next_mean

    # The scalar case of the quadrature blocks in operator_relative_entropy_epi_cone.
    slices = [cvxpy.Variable(n) for _ in range(m)]
    for node, weight, t_j in zip(*_quadrature_nodes(m, apx), slices, strict=True):
        if node < 1e-6:
            constraints.append(mean - x_flat >= t_j / weight)
        else:
            constraints.append(
                _elementwise_psd_blocks(x_flat - (node / weight) * t_j, x_flat, (1 - node) * x_flat + node * mean)
            )

    constraints.append(2.0**k * sum(slices) + z_flat >= 0)
    return constraints
