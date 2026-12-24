"""Checks if the matrix is $k$-incoherent."""

from itertools import combinations

import cvxpy as cp
import numpy as np

from toqito.matrices import comparison
from toqito.matrix_props import is_positive_semidefinite, is_square


def is_k_incoherent(mat: np.ndarray, k: int, rtol: float = 1e-05, atol: float = 1e-15) -> bool:
    r"""Determine whether a quantum state is k-incoherent [@johnston2022absolutely].

    For a positive integers, \(k\) and \(n\), the matrix \(X \in \text{Pos}(\mathbb{C}^n)\) is called
    \(k\)-incoherent if there exists a positive integer \(m\), a set  \(S = \{|\psi_0\rangle,
    |\psi_1\rangle,\ldots, |\psi_{m-1}\rangle\} \subset \mathbb{C}^n\) with the property that each \(|\psi_i\rangle\)
    has at most \(k\) non-zero entries, and real scalars \(c_0, c_1, \ldots, c_{m-1} \geq 0\) for which

    \[
        X = \sum_{j=0}^{m-1} c_j |\psi_j\rangle \langle \psi_j|.
    \]

    This function checks if the provided density matrix `mat` is k-incoherent. It returns True if `mat` is
    k-incoherent and False if `mat` is not.

    The function first handles trivial cases. Then it computes the comparison matrix (via
    [`comparison()`][toqito.matrices.comparison.comparison]) and performs further tests based on the trace of \(mat^2\)
    and a dephasing channel. If no decision is reached, the function recurses by checking incoherence for k-1.  Finally,
    if still indeterminate, an SDP is formulated to decide incoherence.

    Args:
        mat: Density matrix to test.
        k: The positive integer coherence level.
        rtol: Relative tolerance for the diagonal comparison (default 1e-05).
        atol: Absolute tolerance for the diagonal comparison (default 1e-15).

    Returns:
        True if `mat` is positive semidefinite and k-incoherent, False otherwise.

    Raises:
        ValueError: If \(k \leq 0\) or if `mat` is not square.

    Examples:
        If \(n = 3\) and \(k = 2\), then the following matrix is \(2\)-incoherent:

        ```python exec="1" source="above" result="text"
        import numpy as np
        from toqito.matrix_props import is_k_incoherent
        mat = np.array([[2, 1, 2],
                [1, 2, -1],
                [2, -1, 5]])
        print(is_k_incoherent(mat, 2))
        ```

        !!! See
            [is_antidistinguishable()][toqito.state_props.is_antidistinguishable.is_antidistinguishable],
            [is_absolutely_k_incoherent()][toqito.matrix_props.is_absolutely_k_incoherent.is_absolutely_k_incoherent]

    """
    if k <= 0:
        raise ValueError("k must be a positive integer.")
    if not is_square(mat):
        raise ValueError("Input matrix must be square.")
    if not is_positive_semidefinite(mat):
        return False
    d = mat.shape[0]

    # Trivial: every state is d-incoherent.
    if k >= d:
        return True

    # If `mat` is diagonal, it is declared k-incoherent.
    if np.allclose(mat, np.diag(np.diag(mat)), rtol=rtol, atol=atol):
        return True

    # For k == 1, only diagonal states are 1-incoherent.
    if k == 1:
        return False

    # [1] Theorem 1: Use the comparison matrix.
    M = comparison(mat)
    if is_positive_semidefinite(M):
        return True
    elif k == 2:
        return False

    # [@johnston2022absolutely] (8): Check if the normalized purity trace(mat mat^dagger) <= trace(mat)^2 / (d - 1)
    # (for k > 2). Scaling by trace(mat)^2 preserves invariance under positive scaling of unnormalized PSD inputs;
    # using the conjugate transpose keeps it correct (and real) for complex inputs.
    trace_val = np.real(np.trace(mat))
    if k > 2 and trace_val > 0 and np.real(np.trace(mat @ mat.conj().T)) <= (trace_val**2) / (d - 1):
        return True

    # Hierarchical recursion: for k >= 2 check incoherence for k-1.
    rec = is_k_incoherent(mat, k - 1, rtol=rtol, atol=atol)
    if rec is not None and rec is not False:
        return rec

    # Fallback: use an SDP to decide incoherence.
    # We follow the MATLAB method via projections onto k-element subsets.
    n = d  # for clarity, n == d.
    idx_sets = list(combinations(range(n), k))
    s = len(idx_sets)
    A_vars = [cp.Variable((k, k), hermitian=True) for _ in range(s)]
    constraints = []
    P_expr = 0
    for idx, A_j in zip(idx_sets, A_vars):
        # Build the projection matrix (constant, shape (k, n)).
        proj = np.zeros((k, n))
        for i, j in enumerate(idx):
            proj[i, j] = 1.0
        constraints.append(A_j >> 0)
        P_expr = P_expr + proj.T @ A_j @ proj
    scaled_mat = mat / trace_val if trace_val > 0 else mat
    constraints.append(scaled_mat == P_expr)
    prob = cp.Problem(cp.Minimize(1), constraints)
    prob.solve(solver=cp.SCS, verbose=False)

    # `mat` is k-incoherent exactly when this feasibility SDP has a solution: a feasible point is a
    # decomposition of `mat` into PSD operators supported on k-element subsets. So the answer is
    # whether the SDP is feasible, not the (constant) objective value. The previous
    # `1 - min(opt_val, 1)` was always 0 for a feasible solve (opt_val == 1) and so always returned
    # False. OPTIMAL_INACCURATE is treated as feasible; near the boundary of the cone the solver
    # cannot resolve feasibility exactly, so a definitive answer there is solver-limited.
    return prob.status in (cp.OPTIMAL, cp.OPTIMAL_INACCURATE)
