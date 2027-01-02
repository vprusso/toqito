"""Calculates the probability of optimally distinguishing quantum states."""

from typing import Any

import numpy as np
import picos

from toqito.matrix_ops import calculate_vector_matrix_dimension, to_density_matrix, vectors_to_gram_matrix
from toqito.matrix_props import has_same_dimension


def state_distinguishability(
    vectors: list[np.ndarray],
    probs: list[float] | None = None,
    strategy: str = "min_error",
    measurement: str = "positive",
    subsystems: list[int] | None = None,
    dimensions: list[int] | None = None,
    solver: str = "cvxopt",
    primal_dual: str = "dual",
    **kwargs: Any,
) -> tuple[float, list[picos.HermitianVariable] | list[np.ndarray] | tuple[picos.HermitianVariable]]:
    r"""Compute probability of state distinguishability [@eldar2003semidefinite].

    The "quantum state distinguishability" problem involves a collection of \(n\) quantum states

    \[
        \rho = \{ \rho_1, \ldots, \rho_n \},
    \]

    as well as a list of corresponding probabilities

    \[
        p = \{ p_1, \ldots, p_n \}.
    \]

    Alice chooses \(i\) with probability \(p_i\) and creates the state \(\rho_i\). Bob
    wants to guess which state he was given from the collection of states.

    For `strategy = "min_error"`, this is the default method that yields the minimal
    probability of error for Bob.

    In that case, this function implements the following semidefinite program that provides the
    optimal probability with which Bob can conduct quantum state distinguishability.

    \[
        \begin{align*}
            \text{maximize:} \quad & \sum_{i=1}^n p_i \langle M_i, \rho_i \rangle \\
            \text{subject to:} \quad & M_1 + \ldots + M_n = \mathbb{I},\\
                                     & M_1, \ldots, M_n \geq 0.
        \end{align*}
    \]

    For `strategy = "unambiguous"`, Bob never provides an incorrect answer, although it is
    possible that his answer is inconclusive.

    In that case, this function implements the following semidefinite program that provides the
    optimal probability with which Bob can conduct unambiguous quantum state distinguishability.

    \[
        \begin{align*}
            \text{maximize:} \quad & \mathbf{p} \cdot \mathbf{q} \\
            \text{subject to:} \quad & \Gamma - Q \geq 0,\\
                                     & \mathbf{q} \geq 0
        \end{align*}
    \]

    \[
        \begin{align*}
            \text{minimize:} \quad & \text{Tr}(\Gamma Z) \\
            \text{subject to:} \quad & Z_{ii} \geq p_i \quad (i = 1, \ldots, n),\\
                                     & Z \geq 0.
        \end{align*}
    \]

    where \(\mathbf{p}\) is the vector whose \(i\)-th coordinate contains the probability
    that the state is prepared in state \(\left|\psi_i\right\rangle\) and \(\Gamma\) is
    the Gram matrix of \(\left|\psi_1\right\rangle,\cdots,\left|\psi_n\right\rangle\).

    !!! Note
        For unambiguous discrimination, this function supports both pure states (vectors) and mixed states
        (density matrices). For pure states, the states should be linearly independent. For mixed states,
        each operator is restricted to the common kernel of the other states. If they cannot be
        unambiguously distinguished, the optimal probability will be low or zero.

    **Closed-form solutions.** Two structural facts make it possible to obtain or verify optimal
    values analytically rather than only numerically.

    For \(n = 2\) minimum-error discrimination the optimum is the Holevo-Helstrom bound

    \[
        \frac{1}{2}\left(p_1 \operatorname{Tr}(\rho_1) + p_2 \operatorname{Tr}(\rho_2)
            + \| p_1 \rho_1 - p_2 \rho_2 \|_1 \right),
    \]

    attained by the projective measurement onto the positive and negative eigenspaces of the
    Helstrom operator \(p_1 \rho_1 - p_2 \rho_2\). For two states this function returns that closed
    form directly and does not invoke a solver.

    For any \(n\), the dual variable \(Y\) is the Holevo operator \(Y = \sum_i p_i \rho_i M_i\), and a
    candidate measurement \(\{M_i\}\) is optimal if and only if it satisfies the Yuen-Kennedy-Lax
    conditions

    \[
        Y - p_i \rho_i \geq 0 \quad \text{and} \quad (Y - p_i \rho_i) M_i = 0
        \qquad (i = 1, \ldots, n).
    \]

    The optimal value equals \(\operatorname{Tr}(Y)\). Given the measurement this function returns,
    \(Y\) is recovered as \(\sum_i p_i \rho_i M_i\); rounding it to an exact matrix is the usual
    route to proving a conjectured closed-form optimum.

    Args:
        vectors: A list of states provided as vectors (for pure states) or density matrices (for mixed states).
        probs: Respective list of probabilities each state is selected. If no probabilities are provided, a uniform
            probability distribution is assumed.
        strategy: Whether to perform unambiguous or minimal error discrimination task. Possible values are "min_error"
            and "unambiguous". Default option is `strategy="min_error"`. Both strategies support pure and mixed states.
        measurement: The type of measurement to use. Possible values are "positive" (default) for standard positive
            measurements and "ppt" for PPT (positive partial transpose) measurements.
        subsystems: A list of integers specifying which subsystems to transpose for PPT measurements. Required when
            `measurement="ppt"`.
        dimensions: A list of integers specifying the dimensions of each subsystem. Required when `measurement="ppt"`.
        solver: Optimization option for `picos` solver. Default option is `solver="cvxopt"`.
        primal_dual: Option for the optimization problem. Default option is `"dual"`.
        kwargs: Additional arguments to pass to picos' solve method.

    Returns:
        The optimal probability with which Bob can guess the state he was given from `states` along with the optimal
        set of measurements. For `strategy="unambiguous"` with `primal_dual="primal"`, the operator at index `i`
        identifies `vectors[i]` and the inconclusive operator comes last, for both values of `measurement`.

    Raises:
        ValueError: If `measurement` is not 'positive' or 'ppt', `primal_dual` is not 'primal' or 'dual',
            `strategy` is not 'min_error' or 'unambiguous', the vectors do not all have the same dimension,
            the number of probabilities does not equal the number of states, or any probability is negative.

    Examples:
        Minimal-error state distinguishability for the Bell states (which are perfectly distinguishable).

        ```python exec="1" source="above" result="text"
        import numpy as np
        from toqito.states import bell
        from toqito.state_opt import state_distinguishability

        states = [bell(0), bell(1), bell(2), bell(3)]
        probs = [1 / 4, 1 / 4, 1 / 4, 1 / 4]

        res, _ = state_distinguishability(vectors=states, probs=probs, primal_dual="dual")

        print(np.around(res, decimals=2))
        ```

        Note that if we are just interested in obtaining the optimal value, it is computationally less intensive
        to compute
        the dual problem over the primal problem. However, the primal problem does allow us to extract the explicit
        measurement operators which may be of interest to us.

        ```python exec="1" source="above" result="text"
        import numpy as np
        from toqito.states import bell
        from toqito.state_opt import state_distinguishability

        states = [bell(0), bell(1), bell(2), bell(3)]
        probs = [1 / 4, 1 / 4, 1 / 4, 1 / 4]

        res, measurements = state_distinguishability(vectors=states, probs=probs, primal_dual="primal")

        print(np.around(measurements[0], decimals=5))
        ```

        Unambiguous state distinguishability for unbiased pure states.

        ```python exec="1" source="above" result="text"
        import numpy as np
        from toqito.state_opt import state_distinguishability

        states = [np.array([[1.], [0.]]), np.array([[1.],[1.]]) / np.sqrt(2)]
        probs = [1 / 2, 1 / 2]

        res, _ = state_distinguishability(vectors=states, probs=probs, primal_dual="primal", strategy="unambiguous")

        print(np.around(res, decimals=2))
        ```

        Unambiguous state distinguishability for mixed states.

        ```python exec="1" source="above" result="text"
        import numpy as np
        from toqito.state_opt import state_distinguishability

        # Two mixed states (Werner-like states)
        rho1 = 0.7 * np.array([[1., 0.], [0., 0.]]) + 0.3 * np.eye(2) / 2
        rho2 = 0.7 * np.array([[0., 0.], [0., 1.]]) + 0.3 * np.eye(2) / 2
        states = [rho1, rho2]
        probs = [1 / 2, 1 / 2]

        res, _ = state_distinguishability(vectors=states, probs=probs, primal_dual="primal", strategy="unambiguous")

        print(np.around(res, decimals=2))
        ```

        PPT-constrained minimum-error state distinguishability.

        ```python
        import numpy as np
        from toqito.state_opt import state_distinguishability
        from toqito.states import bell

        states = [bell(0), bell(1), bell(2)]

        res, _ = state_distinguishability(
            states,
            measurement="ppt",
            subsystems=[0],
            dimensions=[2, 2],
            primal_dual="primal",
            cvxopt_kktsolver="ldl",
        )

        print(np.around(res, decimals=2))
        ```

        !!! Note
            If the Cholesky factorization in cvxopt's default KKT solver fails with an `ArithmeticError`, the problem
            is retried once with `cvxopt_kktsolver="ldl"`. A supplied `cvxopt_kktsolver` is never overridden. If you
            encounter a `ZeroDivisionError`, or the retry also fails, you might want to set the `abs_ipm_opt_tol`
            option to a lower value (the default being `1e-8`).

            See https://gitlab.com/picos-api/picos/-/issues/341

    """
    if measurement not in {"positive", "ppt"}:
        raise ValueError("Argument `measurement` must be either 'positive' or 'ppt'.")

    if primal_dual not in {"primal", "dual"}:
        raise ValueError("The primal_dual option must be either 'primal' or 'dual'.")

    if not has_same_dimension(vectors):
        raise ValueError("Vectors for state distinguishability must all have the same dimension.")

    # Assumes a uniform probabilities distribution among the states if one is not explicitly provided.
    n = len(vectors)
    probs = [1 / n] * n if probs is None else probs
    dim = calculate_vector_matrix_dimension(vectors[0])
    # PICOS rejects single-precision arrays.
    vectors = [vector.astype(np.result_type(vector, float)) for vector in vectors]

    if len(probs) != n:
        raise ValueError(f"The number of probabilities ({len(probs)}) must equal the number of states ({n}).")
    # `probs` are weights, not necessarily a normalized distribution (e.g. antidistinguishability passes [1]*n), so we
    # do not require them to sum to 1.
    if any(p < 0 for p in probs):
        raise ValueError("Probability vector must be nonnegative.")
    if strategy not in ("min_error", "unambiguous"):
        raise ValueError("strategy must be either 'min_error' or 'unambiguous'.")

    if measurement == "ppt":
        _validate_ppt_params(dim=dim, subsystems=subsystems, dimensions=dimensions)
        if primal_dual == "primal":
            return _ppt_primal(
                vectors=vectors,
                subsystems=subsystems,
                dimensions=dimensions,
                probs=probs,
                solver=solver,
                strategy=strategy,
                **kwargs,
            )
        return _ppt_dual(
            vectors=vectors,
            subsystems=subsystems,
            dimensions=dimensions,
            probs=probs,
            solver=solver,
            strategy=strategy,
            **kwargs,
        )

    if strategy == "min_error":
        if n == 2:
            # Two-state minimum error has the closed-form Holevo-Helstrom solution, so skip the SDP.
            dms = [to_density_matrix(vector) for vector in vectors]
            return _min_error_two_state_closed_form(dms, probs, dim)
        if primal_dual == "primal":
            return _min_error_primal(vectors=vectors, dim=dim, probs=probs, solver=solver, **kwargs)
        return _min_error_dual(vectors=vectors, dim=dim, probs=probs, solver=solver, **kwargs)

    if primal_dual == "primal":
        return _unambiguous_primal(vectors=vectors, dim=dim, probs=probs, solver=solver, **kwargs)

    return _unambiguous_dual(vectors=vectors, probs=probs, solver=solver, **kwargs)


def _solve_problem(problem: picos.Problem, solver: str, **kwargs: Any) -> picos.Solution:
    """Retry cvxopt's default KKT factorization with LDL after a factorization failure."""
    try:
        return problem.solve(solver=solver, **kwargs)
    except ArithmeticError as error:
        # PICOS retries a ValueError with LDL, but cvxopt reports a failed Cholesky factorization of the KKT system
        # as an ArithmeticError. A ZeroDivisionError comes from the interior-point step instead: LDL does not fix it,
        # and on some inputs the LDL solve runs for many minutes before returning an inaccurate value.
        if isinstance(error, ZeroDivisionError) or solver != "cvxopt" or "cvxopt_kktsolver" in kwargs:
            raise
        return problem.solve(solver=solver, cvxopt_kktsolver="ldl", **kwargs)


def _validate_ppt_params(dim: int, subsystems: list[int] | None, dimensions: list[int] | None) -> None:
    """Validate subsystem information for PPT-constrained measurements."""
    if subsystems is None or dimensions is None:
        raise ValueError("The 'subsystems' and 'dimensions' parameters are required for PPT measurements.")

    if np.prod(dimensions) != dim:
        raise ValueError("The product of `dimensions` must equal the dimension of the states.")

    if any(sys < 0 or sys >= len(dimensions) for sys in subsystems):
        raise ValueError("Entries of `subsystems` must index into `dimensions`.")


def _is_pure_state(vector: np.ndarray) -> bool:
    """Check if input is a pure state (vector) or mixed state (density matrix).

    Args:
        vector: Quantum state as vector or density matrix.

    Returns:
        True if pure state (vector), False if mixed state (density matrix).

    """
    return vector.ndim == 1 or (vector.ndim == 2 and vector.shape[1] == 1)


def _min_error_two_state_closed_form(
    dms: list[np.ndarray], probs: list[float], dim: int, sense: str = "max"
) -> tuple[float, list[np.ndarray]]:
    """Return the closed-form two-state minimum-error discrimination or exclusion solution.

    The optimal measurement is projective on the sign of the Helstrom operator
    ``delta = probs[0] * dms[0] - probs[1] * dms[1]``. For ``sense == "max"`` (minimum-error
    distinguishability) the first outcome is the projector onto the positive eigenspace of ``delta``
    and the optimal success probability is ``(probs[0] tr(dms[0]) + probs[1] tr(dms[1]) + ||delta||_1) / 2``.
    For ``sense == "min"`` (minimum-error exclusion) it is the projector onto the negative eigenspace
    and the optimal error probability is the same expression with ``||delta||_1`` subtracted.

    Args:
        dms: The two states as density matrices.
        probs: The two prior weights.
        dim: The dimension of the states.
        sense: ``"max"`` for distinguishability (default) or ``"min"`` for exclusion.

    Returns:
        The optimal value and the two-outcome POVM ``[M_0, M_1]`` as arrays.

    """
    delta = probs[0] * dms[0] - probs[1] * dms[1]
    eigenvalues, eigenvectors = np.linalg.eigh(delta)

    # Distinguishability assigns the first state to delta's positive part; exclusion to its negative part.
    selected = eigenvalues > 0 if sense == "max" else eigenvalues < 0
    if selected.any():
        basis_selected = eigenvectors[:, selected]
        m_0 = basis_selected @ basis_selected.conj().T
    else:
        m_0 = np.zeros((dim, dim), dtype=np.complex128)
    m_1 = np.eye(dim, dtype=np.complex128) - m_0
    measurements = [0.5 * (m + m.conj().T) for m in (m_0, m_1)]

    trace_weight = probs[0] * np.real(np.trace(dms[0])) + probs[1] * np.real(np.trace(dms[1]))
    trace_norm = np.sum(np.abs(eigenvalues))
    value = float(0.5 * (trace_weight + (trace_norm if sense == "max" else -trace_norm)))
    return value, measurements


def _min_error_primal(
    vectors: list[np.ndarray],
    dim: int,
    probs: list[float] | None = None,
    sense: str = "max",
    solver: str = "cvxopt",
    **kwargs,
) -> tuple[float, list[picos.HermitianVariable] | list[np.ndarray]]:
    """Find the primal problem for the minimum-error quantum state discrimination SDP.

    The ``sense`` argument selects the objective sense: ``"max"`` for minimum-error
    state distinguishability and ``"min"`` for minimum-error state exclusion.
    """
    n = len(vectors)
    dms = [to_density_matrix(vector) for vector in vectors]

    if n == 1:
        return float(probs[0] * np.real(np.trace(dms[0]))), [np.eye(dim)]

    problem = picos.Problem()
    measurements = [picos.HermitianVariable(f"M[{i}]", (dim, dim)) for i in range(n - 1)]
    measurements.append(picos.I(dim) - picos.sum(measurements))

    problem.add_list_of_constraints([meas >> 0 for meas in measurements])

    problem.set_objective(sense, np.real(picos.sum([(probs[i] * dms[i] | measurements[i]) for i in range(n)])))

    solution = _solve_problem(problem, solver, **kwargs)
    return solution.value, measurements


def _min_error_dual(
    vectors: list[np.ndarray],
    dim: int,
    probs: list[float] | None = None,
    sense: str = "max",
    solver: str = "cvxopt",
    **kwargs,
) -> tuple[float, list[np.ndarray]]:
    """Find the dual problem for the minimum-error quantum state discrimination SDP.

    The ``sense`` argument selects the objective sense: ``"max"`` for minimum-error
    state distinguishability and ``"min"`` for minimum-error state exclusion. The
    constraint direction and objective sense flip together so the dual remains the
    dual of the requested primal sense.
    """
    n = len(vectors)
    problem = picos.Problem()

    # Set up variables and constraints for SDP:
    y_var = picos.HermitianVariable("Y", (dim, dim))
    if sense == "max":
        problem.add_list_of_constraints(
            [y_var >> probs[i] * to_density_matrix(vector) for i, vector in enumerate(vectors)]
        )
        problem.set_objective("min", picos.trace(y_var))
    else:
        problem.add_list_of_constraints(
            [y_var << probs[i] * to_density_matrix(vector) for i, vector in enumerate(vectors)]
        )
        problem.set_objective("max", picos.trace(y_var))
    solution = _solve_problem(problem, solver, primals=None, **kwargs)

    # picos returns the dual of a complex constraint as the conjugate of the measurement operator.
    measurements = [np.array(problem.get_constraint(k).dual).conj() for k in range(n)]

    return solution.value, measurements


def _reconstruct_povm_pure(vectors: list[np.ndarray], q: np.ndarray, dim: int) -> list[np.ndarray]:
    """Reconstruct POVM for unambiguous discrimination of pure states.

    Uses reciprocal/dual states construction: M_i = q_i |ψ̃ᵢ⟩⟨ψ̃ᵢ| where ψ̃ᵢ are dual states.

    Args:
        vectors: List of pure state vectors.
        q: Success probabilities for each state.
        dim: Dimension of the Hilbert space.

    Returns:
        List of POVM elements [M_1, ..., M_n, M_inconclusive].

    """
    n = len(vectors)

    # Stack states into Psi = [psi_1 ... psi_n]. Reshape first so 1-D vectors become columns.
    psi = np.hstack([np.reshape(vector, (-1, 1)) for vector in vectors])  # shape (dim, n)

    # Gram matrix and its (pseudo-)inverse for numerical stability.
    gram_np = psi.conj().T @ psi
    gram_inv = np.linalg.pinv(gram_np)

    # Dual (reciprocal) states: Psi_tilde = Psi * Gamma^{-1}.
    psi_tilde = psi @ gram_inv  # shape (dim, n)

    measurements: list[np.ndarray] = []

    # Conclusive POVM elements: M_i = q_i |psi_tilde_i><psi_tilde_i|.
    for i in range(n):
        phi_i = psi_tilde[:, [i]]  # column (dim, 1)
        m_i = q[i] * (phi_i @ phi_i.conj().T)
        # Symmetrize numerically.
        m_i = 0.5 * (m_i + m_i.conj().T)
        measurements.append(m_i)

    # Inconclusive operator: M_inconclusive = I - sum_i M_i
    m_inconclusive = np.eye(dim, dtype=np.complex128) - sum(measurements)
    m_inconclusive = 0.5 * (m_inconclusive + m_inconclusive.conj().T)
    measurements.append(m_inconclusive)

    return measurements


def _common_kernel_basis(dms: list[np.ndarray], exclude_idx: int, tol: float = 1e-10) -> np.ndarray:
    """Return an orthonormal basis for the common kernel of all density matrices except ``exclude_idx``."""
    dim = dms[0].shape[0]
    if len(dms) <= 1:
        return np.eye(dim, dtype=np.complex128)
    other_sum = sum(dm for idx, dm in enumerate(dms) if idx != exclude_idx)
    other_sum = 0.5 * (other_sum + other_sum.conj().T)
    eigvals, eigvecs = np.linalg.eigh(other_sum)
    scale = max(1.0, float(np.max(np.abs(eigvals))))
    return np.asarray(eigvecs[:, eigvals <= tol * scale], dtype=np.complex128)


def _unambiguous_mixed_primal(
    dms: list[np.ndarray],
    dim: int,
    probs: list[float],
    solver: str = "cvxopt",
    **kwargs,
) -> tuple[float, list[np.ndarray]]:
    """Solve the primal unambiguous discrimination SDP for density-matrix inputs.

    Parameterizes each POVM element ``M_i = P_i X_i P_i^†`` on the common kernel ``P_i`` of
    ``{rho_j : j != i}`` so the zero-error constraints ``Tr(M_i rho_j) = 0`` are satisfied
    identically without degenerate equality constraints.
    """
    n = len(dms)
    bases = [_common_kernel_basis(dms, i) for i in range(n)]
    active = [(i, basis) for i, basis in enumerate(bases) if basis.shape[1] > 0]

    if not active:
        zeros = [np.zeros((dim, dim), dtype=np.complex128) for _ in range(n)]
        return 0.0, [*zeros, np.eye(dim, dtype=np.complex128)]

    problem = picos.Problem()
    x_vars = {i: picos.HermitianVariable(f"X[{i}]", (basis.shape[1], basis.shape[1])) for i, basis in active}
    problem.add_list_of_constraints([x_var >> 0 for x_var in x_vars.values()])

    embedded = [picos.Constant(basis) * x_vars[i] * picos.Constant(basis.conj().T) for i, basis in active]
    problem.add_constraint(picos.sum(embedded) << picos.I(dim))

    obj_terms = []
    for i, basis in active:
        projected_rho = basis.conj().T @ dms[i] @ basis
        projected_rho = 0.5 * (projected_rho + projected_rho.conj().T)
        obj_terms.append(probs[i] * picos.trace(picos.Constant(projected_rho) * x_vars[i]).real)

    problem.set_objective("max", picos.sum(obj_terms))
    solution = _solve_problem(problem, solver, **kwargs)
    value = float(solution.value)

    measurements: list[np.ndarray] = []
    for i in range(n):
        if i in x_vars:
            x_val = np.array(x_vars[i].value, dtype=np.complex128).reshape(bases[i].shape[1], bases[i].shape[1])
            m_i = bases[i] @ x_val @ bases[i].conj().T
            m_i = 0.5 * (m_i + m_i.conj().T)
        else:
            m_i = np.zeros((dim, dim), dtype=np.complex128)
        measurements.append(m_i)

    m_inconclusive = np.eye(dim, dtype=np.complex128) - sum(measurements)
    m_inconclusive = 0.5 * (m_inconclusive + m_inconclusive.conj().T)
    measurements.append(m_inconclusive)

    return value, measurements


def _unambiguous_mixed_dual(
    dms: list[np.ndarray],
    probs: list[float],
    solver: str = "cvxopt",
    **kwargs,
) -> tuple[float, tuple[picos.HermitianVariable]]:
    """Solve the dual unambiguous discrimination SDP for density-matrix inputs."""
    n = len(dms)
    dim = dms[0].shape[0]
    bases = [_common_kernel_basis(dms, i) for i in range(n)]
    active = [(i, basis) for i, basis in enumerate(bases) if basis.shape[1] > 0]

    y_var = picos.HermitianVariable("Y", (dim, dim))
    if not active:
        return 0.0, (y_var,)

    problem = picos.Problem()
    problem.add_constraint(y_var >> 0)
    for i, basis in active:
        projected_rho = basis.conj().T @ dms[i] @ basis
        projected_rho = 0.5 * (projected_rho + projected_rho.conj().T)
        basis_const = picos.Constant(basis)
        problem.add_constraint(basis_const.H * y_var * basis_const >> probs[i] * picos.Constant(projected_rho))

    problem.set_objective("min", picos.trace(y_var).real)
    _solve_problem(problem, solver, **kwargs)

    return float(problem.value), (y_var,)


def _unambiguous_primal(
    vectors: list[np.ndarray],
    dim: int,
    probs: list[float] | None = None,
    solver: str = "cvxopt",
    **kwargs,
) -> tuple[float, list[np.ndarray]]:
    """Solve the primal problem for unambiguous quantum state distinguishability SDP.

    Implemented according to Equation (5) of [@gupta2024unambiguous]:.
    Supports both pure states (vectors) and mixed states (density matrices).

    """
    n = len(vectors)
    probs = [1 / n] * n if probs is None else probs

    if not all(_is_pure_state(v) for v in vectors):
        dms = [to_density_matrix(v) for v in vectors]
        return _unambiguous_mixed_primal(dms=dms, dim=dim, probs=probs, solver=solver, **kwargs)

    problem = picos.Problem()

    gram = vectors_to_gram_matrix(vectors)
    success_probabilities = picos.RealVariable("success_probabilities", n, lower=0)

    problem.add_constraint(gram - picos.diag(success_probabilities) >> 0)
    problem.set_objective("max", np.array(probs) | success_probabilities)

    solution = _solve_problem(problem, solver, **kwargs)
    value = float(solution.value)

    # Extract numeric q_i.
    q = np.array(success_probabilities.value, dtype=np.complex128).reshape(n)

    measurements = _reconstruct_povm_pure(vectors, q, dim)

    return value, measurements


def _unambiguous_dual(
    vectors: list[np.ndarray],
    probs: list[float] | None = None,
    solver: str = "cvxopt",
    **kwargs,
) -> tuple[float, tuple[picos.HermitianVariable]]:
    """Solve the dual problem for unambiguous quantum state distinguishability SDP.

    Implemented according to Equation (5) of [@gupta2024unambiguous].
    Supports both pure states (vectors) and mixed states (density matrices).

    """
    n = len(vectors)
    probs = [1 / n] * n if probs is None else probs

    if not all(_is_pure_state(v) for v in vectors):
        dms = [to_density_matrix(v) for v in vectors]
        return _unambiguous_mixed_dual(dms=dms, probs=probs, solver=solver, **kwargs)

    problem = picos.Problem()

    gram = vectors_to_gram_matrix(vectors)
    # Z is Hermitian, not merely real symmetric: for complex states the Gram matrix is complex
    # Hermitian, and a real symmetric Z gives the wrong dual value (a large primal-dual gap).
    lagrangian_variable_big_z = picos.HermitianVariable("Z", (n, n))

    problem.add_constraint(lagrangian_variable_big_z >> 0)
    problem.add_list_of_constraints(lagrangian_variable_big_z[i, i] >= probs[i] for i in range(n))

    problem.set_objective("min", picos.trace(gram * lagrangian_variable_big_z).real)

    _solve_problem(problem, solver, **kwargs)

    return float(problem.value), (lagrangian_variable_big_z,)


def _ppt_primal(
    vectors: list[np.ndarray],
    subsystems: list[int],
    dimensions: list[int],
    probs: list[float],
    solver: str = "cvxopt",
    strategy: str = "min_error",
    **kwargs,
):
    """Primal problem for the SDP with PPT constraints."""
    n = len(vectors)
    d = calculate_vector_matrix_dimension(vectors[0])
    dms = [to_density_matrix(vector) for vector in vectors]

    if strategy == "min_error":
        if n == 1:
            return float(probs[0] * np.real(np.trace(dms[0]))), [np.eye(d)]

        problem = picos.Problem()
        measurements = [picos.HermitianVariable(f"M[{i}]", (d, d)) for i in range(n - 1)]
        measurements.append(picos.I(d) - picos.sum(measurements))
        psd_operators = measurements
    else:
        # The conditions <rho_j, M_i> = 0 for j != i put M_i on the common kernel of the other states. Optimizing over
        # that kernel satisfies them exactly, where equality constraints would leave no strictly feasible point.
        weighted_dms = [prob * dm for prob, dm in zip(probs, dms)]
        bases = [_common_kernel_basis(weighted_dms, i) for i in range(n)]
        active = [i for i, basis in enumerate(bases) if basis.shape[1] > 0]
        conclusive: list[Any] = [np.zeros((d, d))] * n
        if not active:
            return 0.0, [*conclusive, np.eye(d)]

        problem = picos.Problem()
        kernel_variables = [picos.HermitianVariable(f"X[{i}]", (bases[i].shape[1], bases[i].shape[1])) for i in active]
        measurements = [
            picos.Constant(bases[i]) * x * picos.Constant(bases[i]).H for i, x in zip(active, kernel_variables)
        ]
        for i, meas in zip(active, measurements):
            conclusive[i] = meas
        measurements.append(picos.I(d) - picos.sum(measurements))
        psd_operators = [*kernel_variables, measurements[-1]]

    problem.add_list_of_constraints([operator >> 0 for operator in psd_operators])

    # Add PPT constraint.
    problem.add_list_of_constraints(
        [
            picos.partial_transpose(
                meas,
                subsystems=subsystems,
                dimensions=dimensions,
            )
            >> 0
            for meas in measurements
        ]
    )

    if strategy == "unambiguous":
        objective = picos.sum([probs[i] * (dms[i] | conclusive[i]) for i in active])
        measurements = [*conclusive, measurements[-1]]
    else:
        objective = picos.sum([probs[i] * (dms[i] | measurements[i]) for i in range(n)])
    problem.set_objective("max", np.real(objective))
    solution = _solve_problem(problem, solver, **kwargs)

    return solution.value, measurements


def _ppt_dual(
    vectors: list[np.ndarray],
    subsystems: list[int],
    dimensions: list[int],
    probs: list[float],
    solver: str = "cvxopt",
    strategy: str = "min_error",
    **kwargs,
):
    """Semidefinite program with PPT constraints (dual problem)."""
    d = calculate_vector_matrix_dimension(vectors[0])

    if strategy != "min_error":
        raise ValueError("Only min_error strategy is supported for PPT dual.")

    problem = picos.Problem()
    q_vars = [picos.HermitianVariable(f"Q[{i}]", (d, d)) for i in range(len(vectors))]

    y_var = picos.HermitianVariable("Y", (d, d))
    problem.add_list_of_constraints(
        [
            y_var - probs[i] * to_density_matrix(vectors[i])
            >> picos.partial_transpose(
                q_var,
                subsystems=subsystems,
                dimensions=dimensions,
            )
            for i, q_var in enumerate(q_vars)
        ]
    )
    problem.add_list_of_constraints([q_var >> 0 for q_var in q_vars])

    problem.set_objective("min", picos.trace(y_var))
    solution = _solve_problem(problem, solver, **kwargs)

    # picos returns the dual of a complex constraint as the conjugate of the measurement operator.
    measurements = [np.array(problem.get_constraint(k).dual).conj() for k in range(len(vectors))]
    return solution.value, measurements
