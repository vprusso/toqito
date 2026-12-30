"""Determine whether there exists a symmetric extension for a given quantum state."""

import cvxpy
import numpy as np

from toqito.matrix_ops import partial_trace
from toqito.matrix_ops._symmetric_extension import symmetric_extension_sdp
from toqito.matrix_props import is_positive_semidefinite
from toqito.state_props.is_ppt import is_ppt


def has_symmetric_extension(
    rho: np.ndarray,
    level: int = 2,
    dim: np.ndarray | int | None = None,
    ppt: bool = True,
    tol: float = 1e-4,
) -> bool:
    r"""Determine whether there exists a symmetric extension for a given quantum state.

    For more information, see [@doherty2002distinguishing].

    Determining whether an operator possesses a symmetric extension at some level `level`
    can be used as a check to determine if the operator is entangled or not.

    This function was adapted from QETLAB [@qetlablink].

    Args:
        rho: A matrix or vector.
        level: Level of the hierarchy to compute.
        dim: The default has both subsystems of equal dimension.
        ppt: If `True`, this enforces that the symmetric extension must be PPT.
        tol: Tolerance when determining whether a symmetric extension exists.

    Returns:
        `True` if `mat` has a symmetric extension; `False` otherwise.

    Raises:
        ValueError: If dimension does not evenly divide matrix length.

    Examples:
        2-qubit symmetric extension:

        In [@chen2014symmetric], it was shown that a 2-qubit state \(\rho_{AB}\) has a
        symmetric extension if and only if

        \[
            \text{Tr}(\rho_B^2) \geq \text{Tr}(\rho_{AB}^2) - 4 \sqrt{\text{det}(\rho_{AB})}.
        \]

        This closed-form equation is much quicker to check than running the semidefinite program.

        ```python exec="1" source="above" result="text" session="has_symmetric_example"
        import numpy as np
        from toqito.state_props import has_symmetric_extension
        from toqito.matrix_ops import partial_trace
        rho = np.array([[1, 0, 0, -1], [0, 1, 1/2, 0], [0, 1/2, 1, 0], [-1, 0, 0, 1]])
        # Show the closed-form equation holds
        print(
        np.trace(np.linalg.matrix_power(partial_trace(rho, 1), 2))
        >= np.trace(np.linalg.matrix_power(rho, 2)) - 4 * np.sqrt(np.linalg.det(rho)))
        ```

        ```python exec="1" source="above" result="text" session="has_symmetric_example"
        # Now show that the `has_symmetric_extension` function recognizes this case.
        print(has_symmetric_extension(rho))
        ```

        Higher qubit systems:

        Consider a density operator corresponding to one of the Bell states.

        \[
            \rho = \frac{1}{2} \begin{pmatrix}
                                1 & 0 & 0 & 1 \\
                                0 & 0 & 0 & 0 \\
                                0 & 0 & 0 & 0 \\
                                1 & 0 & 0 & 1
                               \end{pmatrix}
        \]

        To make this state over more than just two qubits, let's construct the following state

        \[
            \sigma = \rho \otimes \rho.
        \]

        As the state \(\sigma\) is entangled, there should not exist a symmetric extension at some
        level. We see this being the case for a relatively low level of the hierarchy.

        ```python exec="1" source="above" result="text"
        import numpy as np
        from toqito.states import bell
        from toqito.state_props import has_symmetric_extension
        rho = bell(0) @ bell(0).conj().T
        sigma = np.kron(rho, rho)
        print(has_symmetric_extension(sigma))
        ```

    """
    len_mat = rho.shape[1]

    # Set default dimension if none was provided.
    if dim is None:
        dim_val = int(np.round(np.sqrt(len_mat)))
    elif isinstance(dim, (int, np.integer)):
        dim_val = dim
    else:
        dim_val = None

    # Allow the user to enter in a single integer for dimension.
    if dim_val is not None:
        dim_arr = np.array([dim_val, len_mat / dim_val])
        if np.abs(dim_arr[1] - np.round(dim_arr[1])) >= 2 * len_mat * np.finfo(float).eps:
            raise ValueError("If `dim` is a scalar, it must evenly divide the length of the matrix.")
        dim_arr[1] = int(np.round(dim_arr[1]))
    else:
        dim_arr = np.array(dim)

    dim_arr = dim_arr.astype(int)

    dim_x, dim_y = int(dim_arr[0]), int(dim_arr[1])
    # Whether an extension exists does not depend on the scale of a positive semidefinite `rho`, so the SDP and
    # the closed form below use the unit-trace operator.
    trace = float(np.real(np.trace(rho)))
    if trace > 0:
        rho = rho / trace

    # In certain situations, we don't need semidefinite programming.
    if level == 1 or len_mat <= 6 and ppt:
        if not ppt:
            # In some cases, the problem is *really* trivial.
            return is_positive_semidefinite(rho)

        # In this case, all they asked for is a 1-copy PPT symmetric extension
        # (i.e., they're asking if the state is PPT).
        return is_ppt(rho, 2, dim_arr) and is_positive_semidefinite(rho)

    # In the 2-qubit case, an analytic formula is known for whether or not a state has a
    # (2-copy, non-PPT) symmetric extension that is much faster to use than semidefinite
    # programming [CJKLZB14]_.
    if level == 2 and not ppt and dim_x == 2 and dim_y == 2:
        if not is_positive_semidefinite(rho):
            return False
        # The determinant of a rank-deficient state can be slightly negative numerically.
        sqrt_det = np.sqrt(max(float(np.real(np.linalg.det(rho))), 0.0))
        purity_b = np.real(np.trace(np.linalg.matrix_power(partial_trace(rho, [0], [dim_x, dim_y]), 2)))
        purity_ab = np.real(np.trace(np.linalg.matrix_power(rho, 2)))
        return bool(purity_b >= purity_ab - 4 * sqrt_det - 1e-8)

    # Otherwise, use semidefinite programming to find a symmetric extension.
    # We solve a feasibility SDP: find sigma on X ⊗ Y^⊗level such that
    # tr_{Y_2,...,Y_level}(sigma) = rho, sigma >= 0, sigma is symmetric
    # under permutations of Y copies, and (optionally) PPT constraints hold.
    # The extension is parameterized directly on X ⊗ Sym^level(Y), which enforces
    # the symmetry and keeps every PSD cone on the reduced space.
    marginal, constraints = symmetric_extension_sdp(dim_x, dim_y, level, ppt)
    constraints.append(marginal == rho)

    # The constraints fix the trace, so this only asks whether they can be met. With a constant objective, SCS's scale
    # can run to its limit near the boundary, and then the result is "optimal_inaccurate" whether or not they can.
    problem = cvxpy.Problem(cvxpy.Minimize(cvxpy.real(cvxpy.trace(marginal))), constraints)
    problem.solve()

    return problem.status in {"optimal", "optimal_inaccurate"}
