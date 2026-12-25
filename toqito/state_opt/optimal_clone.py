"""Calculates success probability of approximately cloning a quantum state."""

import cvxpy
import numpy as np

from toqito.matrix_ops import partial_trace, tensor, to_density_matrix
from toqito.perms import permutation_operator


def optimal_clone(
    states: list[np.ndarray],
    probs: list[float],
    num_reps: int = 1,
    strategy: bool = False,
) -> float | np.ndarray:
    r"""Compute probability of counterfeiting quantum money [@molina2012optimal].

    The primal problem for the \(n\)-fold parallel repetition is given as follows:

    \[
        \begin{equation}
            \begin{aligned}
                \text{maximize:} \quad &
                \langle W_{\pi} \left(Q^{\otimes n} \right) W_{\pi}^*, X \rangle \\
                \text{subject to:} \quad & \text{Tr}_{\mathcal{Y}^{\otimes n}
                                           \otimes \mathcal{Z}^{\otimes n}}(X)
                                           = \mathbb{I}_{\mathcal{X}^{\otimes
                                           n}},\\
                                           & X \in \text{Pos}(
                                           \mathcal{Y}^{\otimes n}
                                           \otimes \mathcal{Z}^{\otimes n}
                                           \otimes \mathcal{X}^{\otimes n}).
            \end{aligned}
        \end{equation}
    \]

    The dual problem for the \(n\)-fold parallel repetition is given as follows:

    \[
        \begin{equation}
            \begin{aligned}
                \text{minimize:} \quad & \text{Tr}(Y) \\
                \text{subject to:} \quad & \mathbb{I}_{\mathcal{Y}^{\otimes n}
                \otimes \mathcal{Z}^{\otimes n}} \otimes Y \geq W_{\pi}
                \left( Q^{\otimes n} \right) W_{\pi}^*, \\
                & Y \in \text{Herm} \left(\mathcal{X}^{\otimes n} \right).
            \end{aligned}
        \end{equation}
    \]

    Args:
        states: A list of states provided as either matrices or vectors.
        probs: Respective list of probabilities each state is selected.
        num_reps: Number of parallel repetitions to perform.
        strategy: If True, solve the primal problem. If False, solve the dual problem. Only the value is returned.

    Returns:
        The optimal probability of counterfeiting quantum money.

    Raises:
        ValueError: If `probs` does not have one nonnegative entry per state summing to 1, or `num_reps` is less than 1.

    Examples:
        Wiesner's original quantum money scheme [@wiesner1983conjugate] was shown in
        [@molina2012optimal] to have an optimal probability of 3/4 for succeeding a counterfeiting attack.

        Specifically, in the single-qubit case, Wiesner's quantum money scheme corresponds to the
        following ensemble:

        \[
            \left\{
                \left( \frac{1}{4}, |0\rangle \right),
                \left( \frac{1}{4}, |1\rangle \right),
                \left( \frac{1}{4}, |+\rangle \right),
                \left( \frac{1}{4}, |-\rangle \right)
            \right\},
        \]

        which yields the operator

        \[
            \begin{equation}
                Q = \frac{1}{4} \left(|000 \rangle \langle 000| + |111 \rangle \langle 111| +
                                      |+++ \rangle + \langle +++| + |--- \rangle \langle ---| \right).
            \end{equation}
        \]

        We can see that the optimal value we obtain in solving the SDP is 3/4.

        ```python exec="1" source="above" result="text"
        import numpy as np
        from toqito.states import basis
        from toqito.state_opt import optimal_clone

        e_0, e_1 = basis(2, 0), basis(2, 1)
        e_p = (e_0 + e_1) / np.sqrt(2)
        e_m = (e_0 - e_1) / np.sqrt(2)

        states = [e_0, e_1, e_p, e_m]
        probs = [1 / 4, 1 / 4, 1 / 4, 1 / 4]

        print(np.around(optimal_clone(states, probs), decimals=2))
        ```

    """
    if len(probs) != len(states):
        raise ValueError(f"The number of probabilities ({len(probs)}) must equal the number of states ({len(states)}).")
    if any(p < 0 for p in probs) or not np.isclose(sum(probs), 1):
        raise ValueError("`probs` must be nonnegative and sum to 1.")
    if num_reps < 1:
        raise ValueError(f"`num_reps` must be a positive integer; got {num_reps}.")
    states = [to_density_matrix(state) for state in states]
    dim = len(states[0]) ** 3

    # Construct the following operator:
    #                                ___               ___
    # Q = ∑_{k=1}^N p_k |ψ_k ⊗ ψ_k ⊗ ψ_k> <ψ_k ⊗ ψ_k ⊗ ψ_k|
    q_a = np.zeros((dim, dim), dtype=complex)
    for k, state in enumerate(states):
        q_a += probs[k] * tensor(state, state, state.conj())

    # The system is over:
    # Y_1 ⊗ Z_1 ⊗ X_1, ... , Y_n ⊗ Z_n ⊗ X_n.
    num_spaces = 3

    # In the event of more than a single repetition, one needs to apply a
    # permutation operator to the variables in the SDP to properly align
    # the spaces.
    if num_reps == 1:
        pperm = np.array([1])
    else:
        # The permutation vector `perm` contains elements of the
        # sequence from: https://oeis.org/A023123
        q_a = tensor(q_a, num_reps)
        perm = []
        for i in range(num_spaces):
            perm.append(i)
            var = i
            for j in range(1, num_reps):
                perm.append(var + num_spaces * j)
        pperm = permutation_operator(len(states[0]), perm)

    if strategy:
        return primal_problem(q_a, pperm, num_reps)
    return dual_problem(q_a, pperm, num_reps)


def primal_problem(q_a: np.ndarray, pperm: np.ndarray, num_reps: int) -> float:
    r"""Primal problem for counterfeit attack.

    As the primal problem takes longer to solve than the dual problem (as
    the variables are of larger dimension), the primal problem is only here
    for reference.

    Returns:
        The optimal value of performing a counterfeit attack.

    Examples:
        `optimal_clone` builds `q_a` and calls this for you; calling it directly means
        constructing \(Q = \sum_k p_k |\psi_k \otimes \psi_k \otimes \overline{\psi_k}
        \rangle \langle \cdot |\) yourself. For the four BB84 states the optimal
        counterfeiting probability is \(3/4\).

        ```python exec="1" source="above" result="text"
        import numpy as np
        from toqito.matrix_ops import tensor
        from toqito.states import basis
        from toqito.state_opt.optimal_clone import primal_problem

        e_0, e_1 = basis(2, 0), basis(2, 1)
        e_p, e_m = (e_0 + e_1) / np.sqrt(2), (e_0 - e_1) / np.sqrt(2)
        states, probs = [e_0, e_1, e_p, e_m], [1 / 4] * 4

        q_a = np.zeros((len(states[0]) ** 3,) * 2, dtype=complex)
        for prob, state in zip(probs, states):
            ket = tensor(state, state, state.conj())
            q_a += prob * ket @ ket.conj().T

        print(round(primal_problem(q_a, np.array([1]), 1), 4))
        ```

    """
    num_spaces = 3
    local_dim = _local_dim(q_a, num_reps)

    sys = list(range(1, num_spaces * num_reps))
    sys = [elem for elem in sys if elem % num_spaces != 0]
    sys = [elem - 1 for elem in sys]

    dim = [local_dim] * (num_spaces * num_reps)

    x_var = cvxpy.Variable(q_a.shape, hermitian=True)
    if num_reps == 1:
        objective = cvxpy.Maximize(cvxpy.trace(cvxpy.real(q_a.conj().T @ x_var)))
    else:
        objective = cvxpy.Maximize(cvxpy.trace(cvxpy.real(pperm @ q_a.conj().T @ pperm.conj().T @ x_var)))
    constraints = [
        partial_trace(x_var, sys, dim) == np.identity(local_dim**num_reps),
        x_var >> 0,
    ]
    problem = cvxpy.Problem(objective, constraints)

    optimal_value = problem.solve(verbose=False)
    if problem.status not in (cvxpy.OPTIMAL, cvxpy.OPTIMAL_INACCURATE):
        raise ValueError(f"optimal_clone SDP did not solve to optimality (status: {problem.status}).")
    return optimal_value


def dual_problem(q_a: np.ndarray, pperm: np.ndarray, num_reps: int) -> float:
    r"""Dual problem for counterfeit attack.

    Returns:
        The optimal value of performing a counterfeit attack.

    Examples:
        The dual is what `optimal_clone` solves by default, since its variable is
        \(d^n \times d^n\) rather than \(d^{3n} \times d^{3n}\) for states of dimension \(d\).
        It agrees with the primal at \(3/4\) for the four BB84 states, as strong duality requires.

        ```python exec="1" source="above" result="text"
        import numpy as np
        from toqito.matrix_ops import tensor
        from toqito.states import basis
        from toqito.state_opt.optimal_clone import dual_problem

        e_0, e_1 = basis(2, 0), basis(2, 1)
        e_p, e_m = (e_0 + e_1) / np.sqrt(2), (e_0 - e_1) / np.sqrt(2)
        states, probs = [e_0, e_1, e_p, e_m], [1 / 4] * 4

        q_a = np.zeros((len(states[0]) ** 3,) * 2, dtype=complex)
        for prob, state in zip(probs, states):
            ket = tensor(state, state, state.conj())
            q_a += prob * ket @ ket.conj().T

        print(round(dual_problem(q_a, np.array([1]), 1), 4))
        ```

    """
    rep_dim = _local_dim(q_a, num_reps) ** num_reps
    y_var = cvxpy.Variable((rep_dim, rep_dim), hermitian=True)
    objective = cvxpy.Minimize(cvxpy.trace(cvxpy.real(y_var)))

    kron_var = cvxpy.kron(cvxpy.kron(np.eye(rep_dim), np.eye(rep_dim)), y_var)

    if num_reps == 1:
        constraints = [kron_var >> q_a]
    else:
        constraints = [kron_var >> pperm @ q_a @ pperm.conj().T]
    problem = cvxpy.Problem(objective, constraints)

    optimal_value = problem.solve(verbose=False)
    if problem.status not in (cvxpy.OPTIMAL, cvxpy.OPTIMAL_INACCURATE):
        raise ValueError(f"optimal_clone SDP did not solve to optimality (status: {problem.status}).")
    return optimal_value


def _local_dim(q_a: np.ndarray, num_reps: int) -> int:
    """Return the dimension of one copy of the state, given that `q_a` acts on `3 * num_reps` copies."""
    return round(q_a.shape[0] ** (1 / (3 * num_reps)))
