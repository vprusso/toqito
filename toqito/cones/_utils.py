"""Shared internal helpers for matrix geometric-mean cone constraints."""

from fractions import Fraction
from typing import Any

import cvxpy
import numpy as np
import scipy.sparse

_AFFINE_VARIABLE_USE_CONE = (
    "This function evaluates numerically only; for affine or variable CVXPY "
    "inputs, use the matching hypo/epi cone in toqito.cones."
)


def _reject_nonconstant_cvxpy(*exprs: np.ndarray | cvxpy.Expression) -> None:
    """Raise if any CVXPY expression is not constant (numeric evaluation only)."""
    for expr in exprs:
        if isinstance(expr, cvxpy.Expression) and not expr.is_constant():
            raise ValueError(_AFFINE_VARIABLE_USE_CONE)


def _constant_value(mat: Any) -> np.ndarray | None:
    """Return the value of a constant CVXPY expression as a dense array, or `None` for any other input."""
    # A parameter also counts as constant, but its value can change before the problem is solved.
    if not isinstance(mat, cvxpy.Expression) or not mat.is_constant() or mat.parameters():
        return None
    return mat.value.toarray() if scipy.sparse.issparse(mat.value) else np.asarray(mat.value)


def _require_2d(mat: Any, name: str) -> None:
    r"""Raise ``ValueError`` unless ``mat`` is two-dimensional (``ndim == 2``)."""
    if mat.ndim != 2:
        raise ValueError(f"{name} must be 2D.")


def _require_square_2d(mat: Any, name: str) -> None:
    r"""Raise ``ValueError`` unless ``mat`` is a square two-dimensional matrix."""
    _require_2d(mat, name)
    if mat.shape[0] != mat.shape[1]:
        raise ValueError(f"{name} must be square.")


def _is_psd_matrix(mat: np.ndarray, *, atol: float = 1e-8) -> bool:
    r"""Local PSD check.

    Args:
        mat: Matrix to check.
        atol: Absolute tolerance on the smallest Hermitian eigenvalue.

    Returns:
        ``True`` if ``mat`` is positive semidefinite within ``atol``.

    """
    herm = (mat + mat.conj().T) / 2
    return bool(np.linalg.eigvalsh(herm).min() >= -atol)


def _is_power_of_two(n: int) -> bool:
    r"""Check if an integer is a power of two.

    Args:
        n: The integer to check.

    Returns:
        True if ``n`` is a power of two, and ``False`` otherwise.

    """
    if n <= 0:
        return False
    return (n & (n - 1)) == 0


def _reduced_fraction_pq(t: float) -> tuple[int, int]:
    r"""Return coprime ``(p, q)`` with ``t`` close to ``p/q``.

    Args:
        t: Weight represented as a float.

    Returns:
        Numerator ``p`` and denominator ``q`` of the reduced approximation to ``t``.

    """
    # Repeated square roots give dyadic weights, which stay exact. The denominator of a float is always a power of two,
    # and a decimal such as 0.3 has one far above 2**40, so it gets a short fraction instead.
    exact = Fraction(t)
    if exact.numerator == 1 or exact.denominator <= 2**40:
        return exact.numerator, exact.denominator
    r = exact.limit_denominator()
    return r.numerator, r.denominator


def _infer_hermitian(hermitian: bool, *mats: cvxpy.Expression | np.ndarray) -> bool:
    """Return ``True`` if ``hermitian`` is set or any of the matrices is complex."""
    return hermitian or any(
        mat.is_complex() if isinstance(mat, cvxpy.Expression) else np.iscomplexobj(mat) for mat in mats
    )


def _symmetric_like_variable(dim: int, *, hermitian: bool) -> cvxpy.Variable:
    r"""Create a symmetric or Hermitian CVXPY variable of shape ``(dim, dim)``.

    Args:
        dim: The matrix dimension.
        hermitian: Whether to create a Hermitian (otherwise symmetric) variable.

    Returns:
        A CVXPY matrix variable with matching symmetry type.

    """
    if hermitian:
        return cvxpy.Variable((dim, dim), hermitian=True)
    return cvxpy.Variable((dim, dim), symmetric=True)
