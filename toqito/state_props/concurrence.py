"""Concurrence property calculates the concurrence of a bipartite state.

The concurrence property is an entanglement measure defined for the product states of two qubits.
"""

import numpy as np

from toqito.matrices import pauli
from toqito.matrix_ops._psd_factor import _psd_factor


def concurrence(rho: np.ndarray) -> float:
    r"""Calculate the concurrence of a bipartite state [@wikipediaconcurrence].

    The concurrence of a bipartite state \(\rho\) is defined as

    \[
        \max(0, \lambda_1 - \lambda_2 - \lambda_3 - \lambda_4),
    \]

    where \(\lambda_1, \ldots, \lambda_4\) are the square roots of the
    eigenvalues in decreasing order of the matrix

    \[
        \rho\tilde{\rho} = \rho \sigma_y \otimes \sigma_y \rho^* \sigma_y \otimes \sigma_y.
    \]

    Concurrence can serve as a measure of entanglement.

    Args:
        rho: The bipartite system specified as a matrix.

    Returns:
        The concurrence of the bipartite state \(\rho\).

    Raises:
        ValueError: If system is not bipartite.

    Examples:
        Consider the following Bell state:

        \[
            u = \frac{1}{\sqrt{2}} \left( |00 \rangle + |11 \rangle \right).
        \]

        The concurrence of the density matrix \(\rho = u u^*\) defined by the vector \(u\) is
        given as

        \[
            \mathcal{C}(\rho) \approx 1.
        \]

        The following example calculates this quantity using the `|toqito⟩` package.

        ```python exec="1" source="above" result="text"
        import numpy as np
        from toqito.matrices import standard_basis
        from toqito.state_props import concurrence
        e_0, e_1 = standard_basis(2)
        e_00, e_11 = np.kron(e_0, e_0), np.kron(e_1, e_1)
        u_vec = 1 / np.sqrt(2) * (e_00 + e_11)
        rho = u_vec @ u_vec.conj().T
        print(concurrence(rho))
        ```

        Consider the concurrence of the following product state

        \[
            v = |0\rangle \otimes |1 \rangle.
        \]

        As this state has no entanglement, the concurrence is zero.

        ```python exec="1" source="above" result="text"
        import numpy as np
        from toqito.states import basis
        from toqito.state_props import concurrence
        e_0, e_1 = basis(2, 0), basis(2, 1)
        v_vec = np.kron(e_0, e_1)
        sigma = v_vec @ v_vec.conj().T
        print(concurrence(sigma))
        ```

    """
    if rho.shape != (4, 4):
        raise ValueError("InvalidDim: Concurrence is only defined for bipartite systems.")

    sigma_y = pauli("Y", False)
    sigma_y_y = np.kron(sigma_y, sigma_y)

    # Write `rho = a @ a^*` and let `m = a^T @ sigma_y_y @ a`, a complex symmetric matrix. Then
    # `rho @ rho_tilde = a @ conj(m) @ a^T @ sigma_y_y`, whose nonzero eigenvalues are those of
    # `conj(m) @ a^T @ sigma_y_y @ a = conj(m) @ m`. Since `m` is symmetric, `conj(m)` is its conjugate transpose,
    # so the square roots of these eigenvalues are the singular values of `m`.
    #
    # The singular values are computed directly on purpose. Taking the square roots of the eigenvalues of
    # `rho @ rho_tilde` turns each eigenvalue that should be zero into the square root of rounding noise, about
    # 1e-8, and a pure or other rank-deficient state has such eigenvalues.
    #
    # `m` has one row and column per nonzero eigenvalue of `rho`, so a state of rank below 4 leaves the remaining
    # `lambdas` at zero.
    factor = _psd_factor(rho)
    lambdas = np.zeros(4)
    lambdas[: factor.shape[1]] = np.linalg.svd(factor.T @ sigma_y_y @ factor, compute_uv=False)
    return float(max(0.0, lambdas[0] - lambdas[1:].sum()))
