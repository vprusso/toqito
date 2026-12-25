"""Calculates the probability of error of single state conclusive state exclusion."""

from typing import Any

import cvxpy
import numpy as np
import picos

from toqito.matrix_ops import calculate_vector_matrix_dimension, partial_trace, partial_transpose, to_density_matrix
from toqito.matrix_props import has_same_dimension
from toqito.rand import random_povm
from toqito.state_opt.state_distinguishability import (
    _min_error_dual,
    _min_error_primal,
    _min_error_two_state_closed_form,
    _solve_problem,
    _validate_ppt_params,
)

# Shift that turns a solution of an unambiguous dual on the kernels into one with finite multipliers a_i.
_DUAL_SHIFT = 1e-7


def state_exclusion(
    vectors: list[np.ndarray],
    probs: list[float] | None = None,
    strategy: str = "min_error",
    measurement: str = "positive",
    subsystems: list[int] | None = None,
    dimensions: list[int] | None = None,
    solver: str = "cvxopt",
    primal_dual: str = "dual",
    reps: int = 5,
    tol: float = 1e-7,
    max_iters: int = 100,
    num_alice_outcomes: int | None = None,
    seed: int | None = None,
    **kwargs: Any,
) -> tuple[
    float, list[picos.HermitianVariable] | list[np.ndarray] | tuple[picos.HermitianVariable, picos.RealVariable]
]:
    r"""Compute probability of error of single state conclusive state exclusion.

    The *quantum state exclusion* problem involves a collection of \(n\) quantum states

    \[
        \rho = \{ \rho_0, \ldots, \rho_n \},
    \]

    as well as a list of corresponding probabilities

    \[
        p = \{ p_1, \ldots, p_n \}.
    \]

    Alice chooses \(i\) with probability \(p_i\) and creates the state \(\rho_i\).

    Bob wants to guess which state he was *not* given from the collection of states. State exclusion implies that
    ability to discard at least one out of the "n" possible quantum states by applying a measurement.

    For `strategy = "min_error"`, this is the default method that yields the minimal probability of error for Bob.

    In that case, this function implements the following semidefinite program that provides the optimal probability
    with which Bob can conduct quantum state exclusion.

    \[
        \begin{equation}
            \begin{aligned}
                \text{minimize:} \quad & \sum_{i=1}^n p_i \langle M_i, \rho_i \rangle \\
                \text{subject to:} \quad & \sum_{i=1}^n M_i = \mathbb{I}_{\mathcal{X}}, \\
                                            & M_1, \ldots, M_n \in \text{Pos}(\mathcal{X}).
            \end{aligned}
        \end{equation}
    \]

    \[
        \begin{equation}
            \begin{aligned}
                \text{maximize:} \quad & \text{Tr}(Y) \\
                \text{subject to:} \quad & Y \preceq p_1\rho_1, \\
                                            & Y \preceq p_2\rho_2, \\
                                            & \vdots \\
                                            & Y \preceq p_n\rho_n, \\
                                            & Y \in\text{Herm}(\mathcal{X}).
            \end{aligned}
        \end{equation}
    \]

    If `measurement = "ppt"`, the measurement operators are also constrained to be positive under partial transpose on
    the requested subsystem(s). In the primal minimum-error problem, this adds the constraints

    \[
        \Gamma_j(M_i) \succeq 0
    \]

    for every measurement operator \(M_i\) and for the subsystem(s) \(j\) listed in `subsystems`, where \(\Gamma_j\)
    is the partial transpose map with subsystem dimensions `dimensions`. The corresponding dual uses the dual PPT cone,
    \(\text{Pos} + \Gamma_j(\text{Pos})\), so the constraints become

    \[
        p_i\rho_i - Y \in \text{Pos} + \Gamma_j(\text{Pos}).
    \]

    If `measurement = "locc"`, the measurement is restricted to one-way local operations and classical communication on
    a bipartite system with subsystem dimensions `dimensions = [dim_A, dim_B]`. Alice measures her subsystem with a POVM
    \(\{A_a\}\), sends the outcome to Bob, who applies a conditional POVM \(\{B^a_k\}\); the induced global operator for
    guessing \(k\) is \(M_k = \sum_a A_a \otimes B^a_k\). Minimizing the error over \(\{A_a\}\) and \(\{B^a_k\}\) is
    bilinear, so it is solved by a see-saw (alternating semidefinite programs), restarted from `reps` random POVMs with
    the smallest value returned. The result is an upper bound on the optimal one-way LOCC exclusion error (and at least
    the global error). Only `strategy = "min_error"` is supported for this measurement.

    For `strategy = "unambiguous"`, Bob never provides an incorrect answer, although it is
    possible that his answer is inconclusive. This function then yields the probability of an inconclusive outcome.

    In that case, this function implements the following semidefinite program that provides the
    optimal probability with which Bob can conduct unambiguous quantum state exclusion.

    \[
        \begin{align*}
            \text{minimize:} \quad & \text{Tr}\left(
                \left(\sum_{i=1}^n p_i\rho_i\right)\left(\mathbb{I}-\sum_{i=1}^nM_i\right)
                \right) \\
            \text{subject to:} \quad & \sum_{i=1}^nM_i \preceq \mathbb{I},\\
                                     & M_1, \ldots, M_n \succeq 0, \\
                                     & \langle M_1, \rho_1 \rangle, \ldots, \langle M_n, \rho_n \rangle =0
        \end{align*}
    \]

    \[
        \begin{align*}
            \text{maximize:} \quad & \sum_{i=1}^n p_i\text{Tr}(\rho_i) - \text{Tr}(N) \\
            \text{subject to:} \quad & a_1p_1\rho_1, \ldots, a_np_n\rho_n \succeq \sum_{i=1}^np_i\rho_i - N,\\
                                     & N \succeq 0,\\
                                     & a_1, \ldots, a_n \in\mathbb{R}
        \end{align*}
    \]


    !!! Note
        This function supports both pure states (vectors) and mixed states (density matrices).
        Linear dependence does not imply perfect exclusion: the identical pair \(|0\rangle, |0\rangle\)
        is linearly dependent yet cannot be excluded (Bob can never rule out \(|0\rangle\)). A
        sufficient condition for perfect exclusion (a value of 0) is that the states span a strict
        subspace of the full space, since then a measurement along a complementary direction excludes
        with certainty.

    The conclusive state exclusion SDP is written explicitly in [@bandyopadhyay2014conclusive]. The problem
    of conclusive state exclusion was also thought about under a different guise in [@pusey2012reality].

    Args:
        vectors: A list of states provided as vectors (for pure states) or density matrices (for mixed states).
        probs: Respective list of probabilities each state is selected. If no probabilities are provided, a uniform
            probability distribution is assumed.
        strategy: Whether to perform minimal error or unambiguous discrimination task. Possible values are "min_error"
            and "unambiguous". Both strategies support pure and mixed states.
        measurement: The type of measurement to use. Possible values are "positive" (default) for standard positive
            measurements, "ppt" for PPT (positive partial transpose) measurements, and "locc" for one-way LOCC
            measurements (solved by a see-saw, see below).
        subsystems: A list of integers specifying which subsystems to transpose for PPT measurements. Required when
            `measurement="ppt"`.
        dimensions: A list of integers specifying the dimensions of each subsystem. Required when `measurement="ppt"`,
            and required as the two subsystem dimensions `[dim_A, dim_B]` when `measurement="locc"`.
        solver: Optimization option for `picos` solver. Default option is `solver_option="cvxopt"`.
        primal_dual: Option for the optimization problem.
        reps: Number of random see-saw restarts for `measurement="locc"`. The smallest value found is returned.
        tol: Convergence tolerance on the see-saw error decrease for `measurement="locc"`.
        max_iters: Maximum number of see-saw iterations per restart for `measurement="locc"`.
        num_alice_outcomes: Number of outcomes available to Alice for `measurement="locc"`. Defaults to the number of
            states; allowing more outcomes can only lower the value.
        seed: Base seed for the random initial POVMs when `measurement="locc"` (restart `r` uses `seed + r`).
        kwargs: Additional arguments to pass to picos' solve method.

    Returns:
        The optimal probability with which Bob can guess the state he was not given from `states` along with the optimal
        set of measurements.

    Raises:
        ValueError: If `measurement` is not 'positive', 'ppt', or 'locc', `primal_dual` is not 'primal' or
            'dual', `strategy` is not 'min_error' or 'unambiguous', the vectors do not all have the same
            dimension, the number of probabilities does not equal the number of states, any probability is
            negative, or `measurement` is 'locc' without `strategy='min_error'` and a length-two `dimensions`.

    Examples:
        Consider the following two Bell states

        \[
            \begin{equation}
                \begin{aligned}
                    u_0 &= \frac{1}{\sqrt{2}} \left( |00 \rangle + |11 \rangle \right), \\
                    u_1 &= \frac{1}{\sqrt{2}} \left( |00 \rangle - |11 \rangle \right).
                \end{aligned}
            \end{equation}
        \]

        It is not possible to conclusively exclude either of the two states. We can see that the result of the
        function in
        `|toqito⟩` yields a value of \(0\) as the probability for this to occur.

        ```python exec="1" source="above" result="text"
        import numpy as np
        from toqito.states import bell
        from toqito.state_opt import state_exclusion

        vectors = [bell(0), bell(1)]
        probs = [1/2, 1/2]

        print(np.around(state_exclusion(vectors, probs)[0], decimals=2))
        ```

        Unambiguous state exclusion for unbiased pure states.

        ```python exec="1" source="above" result="text"
        import numpy as np
        from toqito.state_opt import state_exclusion

        states = [np.array([[1.], [0.]]), np.array([[1.],[1.]]) / np.sqrt(2)]

        res, _ = state_exclusion(states, primal_dual="primal", strategy="unambiguous", abs_ipm_opt_tol=1e-7)

        print(np.around(res, decimals=2))
        ```

        State exclusion for mixed states.

        ```python exec="1" source="above" result="text"
        import numpy as np
        from toqito.state_opt import state_exclusion

        # Two mixed states
        rho1 = 0.7 * np.array([[1., 0.], [0., 0.]]) + 0.3 * np.eye(2) / 2
        rho2 = 0.7 * np.array([[0., 0.], [0., 1.]]) + 0.3 * np.eye(2) / 2
        states = [rho1, rho2]

        res, _ = state_exclusion(states, primal_dual="dual")

        print(np.around(res, decimals=2))
        ```

        PPT-constrained minimum-error state exclusion.

        ```python
        import numpy as np
        from toqito.state_opt import state_exclusion
        from toqito.states import bell

        states = [bell(0), bell(1), bell(2)]

        res, _ = state_exclusion(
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
    if measurement not in {"positive", "ppt", "locc"}:
        raise ValueError("Argument `measurement` must be 'positive', 'ppt', or 'locc'.")

    if not has_same_dimension(vectors):
        raise ValueError("Vectors for state exclusion must all have the same dimension.")

    # Assumes a uniform probabilities distribution among the states if one is not explicitly provided.
    n = len(vectors)
    probs = [1 / n] * n if probs is None else probs
    dim = calculate_vector_matrix_dimension(vectors[0])

    if len(probs) != n:
        raise ValueError(f"The number of probabilities ({len(probs)}) must equal the number of states ({n}).")
    # `probs` are weights, not necessarily a normalized distribution (e.g. antidistinguishability passes [1]*n), so we
    # do not require them to sum to 1.
    if any(p < 0 for p in probs):
        raise ValueError("Probability vector must be nonnegative.")
    if strategy not in ("min_error", "unambiguous"):
        raise ValueError("strategy must be either 'min_error' or 'unambiguous'.")

    if primal_dual not in {"primal", "dual"}:
        raise ValueError("The primal_dual option must be either 'primal' or 'dual'.")

    if measurement == "locc":
        if strategy != "min_error":
            raise ValueError("The 'locc' measurement supports only strategy='min_error'.")
        if dimensions is None or len(dimensions) != 2:
            raise ValueError("Argument `dimensions` must be `[dim_A, dim_B]` when measurement='locc'.")
        return _locc_min_error(
            vectors=vectors,
            probs=probs,
            dimensions=dimensions,
            num_alice_outcomes=num_alice_outcomes,
            reps=reps,
            tol=tol,
            max_iters=max_iters,
            seed=seed,
        )

    if measurement == "ppt":
        _validate_ppt_params(dim=dim, subsystems=subsystems, dimensions=dimensions)
        if strategy == "min_error":
            if primal_dual == "primal":
                return _ppt_min_error_primal(
                    vectors=vectors,
                    dim=dim,
                    subsystems=subsystems,
                    dimensions=dimensions,
                    probs=probs,
                    solver=solver,
                    **kwargs,
                )
            return _ppt_min_error_dual(
                vectors=vectors,
                dim=dim,
                subsystems=subsystems,
                dimensions=dimensions,
                probs=probs,
                solver=solver,
                **kwargs,
            )
        if primal_dual == "primal":
            return _ppt_unambiguous_primal(
                vectors=vectors,
                dim=dim,
                subsystems=subsystems,
                dimensions=dimensions,
                probs=probs,
                solver=solver,
                **kwargs,
            )
        return _ppt_unambiguous_dual(
            vectors=vectors,
            dim=dim,
            subsystems=subsystems,
            dimensions=dimensions,
            probs=probs,
            solver=solver,
            **kwargs,
        )

    if strategy == "min_error":
        if n == 2:
            # Two-state minimum-error exclusion has the closed-form anti-Helstrom solution, so skip the SDP.
            dms = [to_density_matrix(vector) for vector in vectors]
            return _min_error_two_state_closed_form(dms, probs, dim, sense="min")
        if primal_dual == "primal":
            return _min_error_primal(vectors=vectors, dim=dim, probs=probs, sense="min", solver=solver, **kwargs)
        return _min_error_dual(vectors=vectors, dim=dim, probs=probs, sense="min", solver=solver, **kwargs)

    if primal_dual == "primal":
        return _unambiguous_primal(vectors=vectors, dim=dim, probs=probs, solver=solver, **kwargs)

    return _unambiguous_dual(vectors=vectors, dim=dim, probs=probs, solver=solver, **kwargs)


def _ppt_dual_cone_constraint(
    problem: picos.Problem,
    expr: picos.expressions.ComplexAffineExpression,
    name: str,
    subsystems: list[int],
    dimensions: list[int],
) -> Any:
    r"""Constrain `expr` to lie in the dual PPT cone.

    The PPT cone is \(\{M : M \succeq 0, \Gamma(M) \succeq 0\}\). Its dual cone is
    \(\text{Pos} + \Gamma(\text{Pos})\). We model this as `expr - partial_transpose(Q) >> 0`
    for an auxiliary positive semidefinite variable `Q`.

    """
    dim = expr.shape[0]
    q_var = picos.HermitianVariable(name, (dim, dim))
    problem.add_constraint(q_var >> 0)
    return problem.add_constraint(
        expr - picos.partial_transpose(q_var, subsystems=subsystems, dimensions=dimensions) >> 0
    )


def _ppt_min_error_primal(
    vectors: list[np.ndarray],
    dim: int,
    subsystems: list[int],
    dimensions: list[int],
    probs: list[float] | None = None,
    solver: str = "cvxopt",
    **kwargs,
) -> tuple[float, list[picos.HermitianVariable] | list[np.ndarray]]:
    """Find the primal problem for minimum-error quantum state exclusion SDP with PPT constraints."""
    n = len(vectors)
    dms = [to_density_matrix(vector) for vector in vectors]

    if n == 1:
        return float(probs[0] * np.real(np.trace(dms[0]))), [np.eye(dim)]

    problem = picos.Problem()
    measurements = [picos.HermitianVariable(f"M[{i}]", (dim, dim)) for i in range(n - 1)]
    measurements.append(picos.I(dim) - picos.sum(measurements))

    problem.add_list_of_constraints([meas >> 0 for meas in measurements])
    problem.add_list_of_constraints(
        [picos.partial_transpose(meas, subsystems=subsystems, dimensions=dimensions) >> 0 for meas in measurements]
    )

    problem.set_objective("min", np.real(picos.sum([(probs[i] * dms[i] | measurements[i]) for i in range(n)])))
    solution = _solve_problem(problem, solver, **kwargs)
    return solution.value, measurements


def _ppt_min_error_dual(
    vectors: list[np.ndarray],
    dim: int,
    subsystems: list[int],
    dimensions: list[int],
    probs: list[float] | None = None,
    solver: str = "cvxopt",
    **kwargs,
) -> tuple[float, list[np.ndarray]]:
    """Find the dual problem for minimum-error quantum state exclusion SDP with PPT constraints."""
    problem = picos.Problem()
    y_var = picos.HermitianVariable("Y", (dim, dim))
    dual_cone_constraints = []

    for i, vector in enumerate(vectors):
        dual_cone_constraints.append(
            _ppt_dual_cone_constraint(
                problem=problem,
                expr=probs[i] * to_density_matrix(vector) - y_var,
                name=f"Q[{i}]",
                subsystems=subsystems,
                dimensions=dimensions,
            )
        )

    problem.set_objective("max", picos.trace(y_var))
    solution = _solve_problem(problem, solver, primals=None, **kwargs)
    # picos returns the dual of a complex constraint as the conjugate of the measurement operator.
    measurements = [np.array(constraint.dual).conj() for constraint in dual_cone_constraints]

    return solution.value, measurements


def _kernel_basis(matrix: np.ndarray, tol: float = 1e-10) -> np.ndarray:
    """Return an orthonormal basis for the null space of a Hermitian matrix."""
    dm = np.asarray(matrix, dtype=np.complex128)
    herm = 0.5 * (dm + dm.conj().T)
    eigvals, eigvecs = np.linalg.eigh(herm)
    max_eig = float(np.max(np.abs(eigvals)))
    if max_eig == 0.0:
        return np.asarray(eigvecs, dtype=np.complex128)
    return np.asarray(eigvecs[:, eigvals <= tol * max_eig], dtype=np.complex128)


def _ppt_face_basis(
    dm: np.ndarray,
    subsystems: list[int],
    dimensions: list[int],
) -> np.ndarray | None:
    """Return a basis for the kernel of `partial_transpose(dm)` when `dm` is PPT, else `None`.

    A PPT measurement `M >= 0` with `Tr(dm M) = 0` has `partial_transpose(M)` supported on this kernel.
    """
    pt_dm = np.asarray(partial_transpose(dm, sys=subsystems, dim=dimensions), dtype=np.complex128)
    pt_dm = 0.5 * (pt_dm + pt_dm.conj().T)
    eigvals, eigvecs = np.linalg.eigh(pt_dm)
    max_eig = float(np.max(np.abs(eigvals)))
    tol = 1e-10 * max_eig
    if eigvals[0] < -tol:
        return None
    return np.asarray(eigvecs[:, eigvals <= tol], dtype=np.complex128)


def _hermitian_value(expr: picos.expressions.ComplexAffineExpression) -> np.ndarray:
    """Return the value of a square picos expression as a Hermitian array."""
    value = np.reshape(expr.np, expr.shape)
    return 0.5 * (value + value.conj().T)


def _kernel_multiplier(operator: np.ndarray, state: np.ndarray) -> float:
    r"""Return the smallest \(a\) such that `operator + a * state` is positive semidefinite.

    `operator` must be positive definite on the kernel of `state`. The Schur complement with respect to that kernel then
    reduces the condition to an eigenvalue problem on the support of `state`.
    """
    eigvals, eigvecs = np.linalg.eigh(state)
    in_support = eigvals > 1e-10 * max(eigvals[-1], 0.0)
    if not in_support.any():
        return 0.0
    support = eigvecs[:, in_support] / np.sqrt(eigvals[in_support])
    kernel = eigvecs[:, ~in_support]
    cross = kernel.conj().T @ operator @ support
    schur = cross.conj().T @ np.linalg.solve(kernel.conj().T @ operator @ kernel, cross)
    return float(np.linalg.eigvalsh(schur - support.conj().T @ operator @ support)[-1])


def _solve_unambiguous_primal(
    vectors: list[np.ndarray],
    dim: int,
    probs: list[float],
    solver: str = "cvxopt",
    subsystems: list[int] | None = None,
    dimensions: list[int] | None = None,
    **kwargs: Any,
) -> tuple[float, list[Any]]:
    """Solve unambiguous state exclusion primal SDP on per-state kernel subspaces."""
    n = len(vectors)
    unnormalized_dms = [p * to_density_matrix(vector) for (p, vector) in zip(probs, vectors)]
    sum_dms = sum(unnormalized_dms, np.zeros((dim, dim), dtype=np.complex128))
    sum_dms = 0.5 * (sum_dms + sum_dms.conj().T)

    problem = picos.Problem()
    embedded: dict[int, Any] = {}
    bases = [_kernel_basis(dm) for dm in unnormalized_dms]
    for i, basis in enumerate(bases):
        if basis.shape[1] == 0:
            continue
        face = None
        if subsystems is not None and dimensions is not None:
            face = _ppt_face_basis(unnormalized_dms[i], subsystems, dimensions)
            if face is not None and face.shape[1] == 0:
                continue
        x_var = picos.HermitianVariable(f"X[{i}]", (basis.shape[1], basis.shape[1]))
        problem.add_constraint(x_var >> 0)
        meas = picos.Constant(basis) * x_var * picos.Constant(basis.conj().T)
        if subsystems is not None and dimensions is not None:
            pt_meas = picos.partial_transpose(meas, subsystems=subsystems, dimensions=dimensions)
            if face is None:
                problem.add_constraint(pt_meas >> 0)
            else:
                y_var = picos.HermitianVariable(f"Y[{i}]", (face.shape[1], face.shape[1]))
                problem.add_constraint(y_var >> 0)
                problem.add_constraint(pt_meas == picos.Constant(face) * y_var * picos.Constant(face.conj().T))
        embedded[i] = meas

    if not embedded:
        return float(np.real(np.trace(sum_dms))), [np.zeros((dim, dim))] * n + [np.eye(dim)]

    inconclusive = picos.I(dim) - picos.sum(list(embedded.values()))
    problem.add_constraint(inconclusive >> 0)
    if subsystems is not None and dimensions is not None:
        pt_inc = picos.partial_transpose(inconclusive, subsystems=subsystems, dimensions=dimensions)
        problem.add_constraint(pt_inc >> 0)

    problem.set_objective("min", picos.trace(picos.Constant(sum_dms) * inconclusive).real)
    solution = _solve_problem(problem, solver, **kwargs)

    zero_expr = picos.Constant(np.zeros((dim, dim), dtype=np.complex128))
    conclusive_measurements = [embedded.get(i, zero_expr) for i in range(n)]
    return float(np.real(solution.value)), conclusive_measurements + [inconclusive]


def _unambiguous_primal(
    vectors: list[np.ndarray],
    dim: int,
    probs: list[float] | None = None,
    solver: str = "cvxopt",
    **kwargs,
) -> tuple[float, list[Any]]:
    """Solve the primal problem for unambiguous quantum state exclusion SDP.

    Implemented according to Equation (33) of [@bandyopadhyay2014conclusive].

    """
    if probs is None:
        probs = [1 / len(vectors)] * len(vectors)
    return _solve_unambiguous_primal(vectors=vectors, dim=dim, probs=probs, solver=solver, **kwargs)


def _ppt_unambiguous_primal(
    vectors: list[np.ndarray],
    dim: int,
    subsystems: list[int],
    dimensions: list[int],
    probs: list[float] | None = None,
    solver: str = "cvxopt",
    **kwargs,
) -> tuple[float, list[Any]]:
    """Solve the primal problem for unambiguous quantum state exclusion SDP with PPT constraints."""
    if probs is None:
        probs = [1 / len(vectors)] * len(vectors)
    return _solve_unambiguous_primal(
        vectors=vectors,
        dim=dim,
        probs=probs,
        solver=solver,
        subsystems=subsystems,
        dimensions=dimensions,
        **kwargs,
    )


def _unambiguous_dual(
    vectors: list[np.ndarray],
    dim: int,
    probs: list[float] | None = None,
    solver: str = "cvxopt",
    **kwargs,
) -> tuple[float, tuple[picos.HermitianVariable, picos.RealVariable]]:
    """Solve the dual problem for unambiguous quantum state exclusion SDP.

    Implemented according to Equation (35) of [@bandyopadhyay2014conclusive].

    """
    problem = picos.Problem()
    lagrangian_variable_big_n = picos.HermitianVariable("N", (dim, dim))
    lagrangian_variables_a = picos.RealVariable("a", len(vectors))

    problem.add_constraint(lagrangian_variable_big_n >> 0)

    unnormalized_dms = [p * to_density_matrix(vector) for (p, vector) in zip(probs, vectors)]
    sum_of_unnormalized_dms = sum(unnormalized_dms)

    # The supremum over a_i is often reached only as a_i grows without bound, which breaks the solver down. In that
    # limit the constraint on N is its restriction to the kernel of the state, so a_i can be left out here.
    for dm in unnormalized_dms:
        basis = _kernel_basis(dm)
        if basis.shape[1] > 0:
            basis = picos.Constant(basis)
            restricted = basis.H * (lagrangian_variable_big_n - sum_of_unnormalized_dms) * basis
            problem.add_constraint(restricted.hermitianized >> 0)

    # The weights need not sum to one, so the constant term is the total weight of the states.
    total_weight = float(np.real(np.trace(sum_of_unnormalized_dms)))
    problem.set_objective("max", total_weight - picos.trace(lagrangian_variable_big_n))
    solution = _solve_problem(problem, solver, primals=None, **kwargs)

    # A small shift of N makes every a_i finite.
    lagrangian_variable_big_n.value = _hermitian_value(lagrangian_variable_big_n) + _DUAL_SHIFT * np.eye(dim)
    slack = _hermitian_value(lagrangian_variable_big_n) - sum_of_unnormalized_dms
    lagrangian_variables_a.value = [_kernel_multiplier(slack, dm) for dm in unnormalized_dms]

    return solution.value, (lagrangian_variable_big_n, lagrangian_variables_a)


def _ppt_unambiguous_dual(
    vectors: list[np.ndarray],
    dim: int,
    subsystems: list[int],
    dimensions: list[int],
    probs: list[float] | None = None,
    solver: str = "cvxopt",
    **kwargs,
) -> tuple[float, tuple[picos.HermitianVariable, picos.RealVariable]]:
    """Solve the dual problem for unambiguous quantum state exclusion SDP with PPT constraints."""
    problem = picos.Problem()
    y_var = picos.HermitianVariable("Y", (dim, dim))
    lagrangian_variables_a = picos.RealVariable("a", len(vectors))

    unnormalized_dms = [p * to_density_matrix(vector) for (p, vector) in zip(probs, vectors)]
    sum_of_unnormalized_dms = picos.sum(unnormalized_dms)

    _ppt_dual_cone_constraint(
        problem=problem,
        expr=sum_of_unnormalized_dms - y_var,
        name="Q[inconclusive]",
        subsystems=subsystems,
        dimensions=dimensions,
    )
    transposed_q_vars: list[Any] = []
    for i, dm in enumerate(unnormalized_dms):
        basis = _kernel_basis(dm)
        if basis.shape[1] == 0:
            transposed_q_vars.append(None)
            continue
        face = _ppt_face_basis(dm, subsystems, dimensions)
        if face is not None and face.shape[1] == 0:
            transposed_q_vars.append(None)
            continue
        q_var = picos.HermitianVariable(f"Q[{i}]", (dim, dim))
        if face is None:
            problem.add_constraint(q_var >> 0)
        else:
            face_const = picos.Constant(face)
            problem.add_constraint((face_const.H * q_var * face_const).hermitianized >> 0)
        transposed_q = picos.partial_transpose(q_var, subsystems=subsystems, dimensions=dimensions)
        transposed_q_vars.append(transposed_q)
        basis_const = picos.Constant(basis)
        restricted = basis_const.H * (-y_var - transposed_q) * basis_const
        problem.add_constraint(restricted.hermitianized >> 0)

    problem.set_objective("max", picos.trace(y_var))
    solution = _solve_problem(problem, solver, primals=None, **kwargs)

    y_var.value = _hermitian_value(y_var) - _DUAL_SHIFT * np.eye(dim)
    lagrangian_variables_a.value = [
        _kernel_multiplier(-_hermitian_value(y_var) - _hermitian_value(transposed_q), dm)
        if transposed_q is not None
        else 0.0
        for transposed_q, dm in zip(transposed_q_vars, unnormalized_dms)
    ]
    return solution.value, (y_var, lagrangian_variables_a)


def _locc_min_error(
    vectors: list[np.ndarray],
    probs: list[float],
    dimensions: list[int],
    num_alice_outcomes: int | None,
    reps: int,
    tol: float,
    max_iters: int,
    seed: int | None,
) -> tuple[float, list[np.ndarray]]:
    """Minimize the one-way LOCC exclusion error by see-saw, returning the best value and operators.

    Alice measures with a POVM, sends her outcome to Bob, who applies a conditional POVM. The induced
    global operators are ``M_k = sum_a A_a kron B^a_k``. Minimizing over both POVMs is bilinear, so it
    is solved by alternating SDPs restarted from ``reps`` random POVMs.
    """
    states = [to_density_matrix(vec) for vec in vectors]
    dim_a, dim_b = int(dimensions[0]), int(dimensions[1])
    if states[0].shape[0] != dim_a * dim_b:
        raise ValueError("The product of `dimensions` must equal the dimension of the states.")

    num_states = len(states)
    num_a = num_states if num_alice_outcomes is None else num_alice_outcomes

    # Both alternating SDPs have identical variables and constraints on every see-saw step and restart; only the fixed
    # opponent operators (constants in the objective) change. Build each `cvxpy.Problem` once with those operators
    # exposed as `cvxpy.Parameter`s, then re-solve after assigning `.value` each step. This avoids re-canonicalizing
    # (which dominates the runtime of these small SDPs) on every iteration.
    bob_problem, bob_vars, bob_params = _locc_build_bob(probs, num_a, num_states, dim_b)
    alice_problem, alice_vars, alice_params = _locc_build_alice(num_a, dim_a)

    best = float("inf")
    best_strategy: tuple[list[np.ndarray], dict, int] | None = None
    for rep in range(reps):
        rep_seed = None if seed is None else seed + rep
        povm = random_povm(dim_a, 1, num_a, seed=rep_seed)
        alice = [povm[:, :, 0, a] for a in range(num_a)]

        prev = float("inf")
        current = float("inf")
        for _ in range(max_iters):
            bob = _locc_optimize_bob(bob_problem, bob_vars, bob_params, states, dim_a, dim_b, alice)
            alice = _locc_optimize_alice(alice_problem, alice_vars, alice_params, states, probs, dim_a, dim_b, bob)
            current = _locc_error(states, probs, alice, bob, num_a)
            if abs(prev - current) < tol:
                break
            prev = current

        if current < best:
            best = current
            best_strategy = (alice, bob, num_a)

    alice, bob, num_a = best_strategy
    measurements = [sum(np.kron(alice[a], bob[a, k]) for a in range(num_a)) for k in range(num_states)]
    return best, measurements


def _locc_build_bob(probs, num_a, num_states, dim_b):
    """Build Bob's exclusion SDP once, exposing Alice's fixed conditional states as parameters.

    Returns the problem together with Bob's POVM variables and the per-``(a, k)`` conditional-state parameters
    (``partial_trace`` of Alice's outcome ``a`` on state ``k``) whose ``.value`` is refreshed each see-saw step.
    """
    bob = {(a, k): cvxpy.Variable((dim_b, dim_b), hermitian=True) for a in range(num_a) for k in range(num_states)}
    conditionals = {
        (a, k): cvxpy.Parameter((dim_b, dim_b), complex=True) for a in range(num_a) for k in range(num_states)
    }

    constraints = []
    error = 0
    for a in range(num_a):
        for k in range(num_states):
            constraints.append(bob[a, k] >> 0)
            error += probs[k] * cvxpy.trace(bob[a, k] @ conditionals[a, k])
        constraints.append(sum(bob[a, k] for k in range(num_states)) == np.identity(dim_b))

    problem = cvxpy.Problem(cvxpy.Minimize(cvxpy.real(error)), constraints)
    return problem, bob, conditionals


def _locc_optimize_bob(problem, bob_vars, conditionals, states, dim_a, dim_b, alice):
    """Fix Alice's POVM and optimize Bob's conditional exclusion POVMs by re-solving the prebuilt SDP."""
    num_a, num_states = len(alice), len(states)
    for a in range(num_a):
        for k in range(num_states):
            conditionals[a, k].value = partial_trace(
                np.kron(alice[a], np.identity(dim_b)) @ states[k], [0], [dim_a, dim_b]
            )

    problem.solve()
    return {key: np.array(var.value) for key, var in bob_vars.items()}


def _locc_build_alice(num_a, dim_a):
    """Build Alice's exclusion SDP once, exposing Bob's fixed operators as per-outcome ``tau`` parameters.

    Returns the problem together with Alice's POVM variables and the per-outcome ``tau`` parameters (the
    probability-weighted partial traces induced by Bob's conditional POVMs) whose ``.value`` is refreshed each step.
    """
    alice = [cvxpy.Variable((dim_a, dim_a), hermitian=True) for _ in range(num_a)]
    taus = [cvxpy.Parameter((dim_a, dim_a), complex=True) for _ in range(num_a)]

    constraints = [a >> 0 for a in alice]
    constraints.append(sum(alice) == np.identity(dim_a))

    error = 0
    for a in range(num_a):
        error += cvxpy.trace(alice[a] @ taus[a])

    problem = cvxpy.Problem(cvxpy.Minimize(cvxpy.real(error)), constraints)
    return problem, alice, taus


def _locc_optimize_alice(problem, alice_vars, taus, states, probs, dim_a, dim_b, bob):
    """Fix Bob's conditional POVMs and optimize Alice's POVM by re-solving the prebuilt SDP."""
    num_a, num_states = len(alice_vars), len(states)
    for a in range(num_a):
        taus[a].value = sum(
            probs[k] * partial_trace(np.kron(np.identity(dim_a), bob[a, k]) @ states[k], [1], [dim_a, dim_b])
            for k in range(num_states)
        )

    problem.solve()
    return [np.array(a.value) for a in alice_vars]


def _locc_error(states, probs, alice, bob, num_a):
    """Evaluate the exclusion error of a concrete one-way LOCC strategy."""
    num_states = len(states)
    total = 0.0
    for k in range(num_states):
        guess_k = sum(np.kron(alice[a], bob[a, k]) for a in range(num_a))
        total += probs[k] * np.real(np.trace(guess_k @ states[k]))
    return float(total)
