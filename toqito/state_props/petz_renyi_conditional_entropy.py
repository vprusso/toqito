"""Compute the Petz conditional Rényi entropy of a bipartite quantum state."""

import numpy as np

from toqito.matrix_ops.partial_trace import partial_trace
from toqito.matrix_ops.validate_bipartite_dim import validate_bipartite_dim
from toqito.matrix_props import is_density
from toqito.matrix_props.is_support_subset import is_support_subset
from toqito.matrix_props.support_overlap import support_overlap
from toqito.state_props.von_neumann_entropy import von_neumann_entropy


def petz_renyi_conditional_entropy(
    rho: np.ndarray,
    alpha: float,
    dim: int | list[int] | tuple | np.ndarray | None = None,
    variant: str = "downarrow",
) -> float:
    r"""Compute the Petz conditional Rényi entropy of a bipartite state.

    For a bipartite density operator \(\rho_{AB}\), the downarrow Petz conditional Rényi
    entropy is defined by

    \[
        \overline{H}^{\downarrow}_{\alpha}(A|B)_{\rho}
        =
        -\overline{D}_{\alpha}\left(\rho_{AB}\parallel I_A \otimes \rho_B\right),
    \]

    while the uparrow version is

    \[
        \overline{H}^{\uparrow}_{\alpha}(A|B)_{\rho}
        =
        \sup_{\sigma_B \succeq 0,\; \mathrm{Tr}(\sigma_B)=1}
        -\overline{D}_{\alpha}\left(\rho_{AB}\parallel I_A \otimes \sigma_B\right).
    \]

    The uparrow case admits the closed-form expression

    \[
        \overline{H}^{\uparrow}_{\alpha}(A|B)_{\rho}
        =
        \frac{\alpha}{1-\alpha}
        \log_2\left(
            \mathrm{Tr}\left[\left(\mathrm{Tr}_A\left[\rho_{AB}^{\alpha}\right]\right)^{1/\alpha}\right]
        \right).
    \]

    For `alpha=1`, both variants recover the conditional von Neumann entropy
    `H(AB) - H(B)`.

    Args:
        rho: Bipartite density operator.
        alpha: Rényi order. This function supports positive orders and handles `alpha=1`
            via the conditional von Neumann entropy.
        dim: Dimensions of the two subsystems. If `None`, both subsystems are assumed to
            have the same dimension.
        variant: Either `"downarrow"` or `"uparrow"`.

    Returns:
        The Petz conditional Rényi entropy of `rho`.

    Raises:
        ValueError: If `rho` is not a density matrix, if `alpha <= 0`, if `variant` is
            invalid, or if `dim` does not describe a bipartite decomposition of `rho`.

    Examples:
        Compute the downarrow variant for a Bell state using a scalar subsystem
        dimension:

        ```python exec="1" source="above" result="text"
        import numpy as np
        from toqito.state_props import petz_renyi_conditional_entropy

        psi = np.array([1, 0, 0, 1]) / np.sqrt(2)
        rho = np.outer(psi, psi.conj())
        print(petz_renyi_conditional_entropy(rho, alpha=2, dim=2, variant="downarrow"))
        ```

        Compute the uparrow variant for the same state using a 2-element list for
        `dim`:

        ```python exec="1" source="above" result="text"
        import numpy as np
        from toqito.state_props import petz_renyi_conditional_entropy

        psi = np.array([1, 0, 0, 1]) / np.sqrt(2)
        rho = np.outer(psi, psi.conj())
        print(petz_renyi_conditional_entropy(rho, alpha=2, dim=[2, 2], variant="uparrow"))
        ```

        For a product state, the conditional entropy matches the entropy of the
        first subsystem:

        ```python exec="1" source="above" result="text"
        import numpy as np
        from toqito.state_props import petz_renyi_conditional_entropy

        rho = np.diag([1 / 2, 1 / 2, 0, 0])
        print(petz_renyi_conditional_entropy(rho, alpha=2, dim=2, variant="downarrow"))
        ```

    """
    if not is_density(rho):
        raise ValueError("Petz conditional Rényi entropy is only defined for density operators.")
    if not np.isfinite(alpha) or alpha <= 0:
        raise ValueError("Petz conditional Rényi entropy is only defined for finite positive orders.")
    if variant not in {"downarrow", "uparrow"}:
        raise ValueError("`variant` must be either 'downarrow' or 'uparrow'.")

    dims = validate_bipartite_dim(rho, dim)
    rho_b = partial_trace(rho, [0], dims)

    if alpha == 1:
        return von_neumann_entropy(rho) - von_neumann_entropy(rho_b)
    if variant == "uparrow":
        return _petz_renyi_conditional_entropy_uparrow(rho, rho_b, alpha, dims)
    return _petz_renyi_conditional_entropy_downarrow(rho, rho_b, alpha, dims[0])


def _petz_renyi_conditional_entropy_downarrow(rho: np.ndarray, rho_b: np.ndarray, alpha: float, dim_a: int) -> float:
    """Compute the downarrow Petz conditional Rényi entropy."""
    sigma = np.kron(np.eye(dim_a), rho_b)

    if alpha < 1 and support_overlap(rho, sigma) <= 0:
        return float("-inf")
    if alpha > 1 and not is_support_subset(rho, sigma):
        return float("-inf")

    # Compute on the input supports with max-eigenvalue scaling so extreme alpha
    # values do not drop genuine eigenvalues under a fixed post-power cutoff.
    eig_r, vec_r = np.linalg.eigh((rho + rho.conj().T) / 2)
    pos_r = eig_r > 1e-12 * max(eig_r[-1], 0.0)
    r_vals = eig_r[pos_r]
    r_vecs = vec_r[:, pos_r]
    r_max = float(r_vals[-1])

    eig_b, vec_b = np.linalg.eigh((rho_b + rho_b.conj().T) / 2)
    pos_b = eig_b > 1e-12 * max(eig_b[-1], 0.0)
    b_vals = eig_b[pos_b]
    b_vecs = vec_b[:, pos_b]
    b_max = float(b_vals[-1])

    r_scaled = r_vals / r_max
    b_scaled = b_vals / b_max
    rho_alpha_scaled = (r_vecs * np.exp(alpha * np.log(r_scaled))) @ r_vecs.conj().T
    rho_b_pow_scaled = (b_vecs * np.exp((1 - alpha) * np.log(b_scaled))) @ b_vecs.conj().T
    trace_scaled = float(np.real(np.trace(rho_alpha_scaled @ np.kron(np.eye(dim_a), rho_b_pow_scaled))))
    if trace_scaled <= 0:
        return float("-inf")
    log_trace = alpha * np.log(r_max) + (1 - alpha) * np.log(b_max) + np.log(trace_scaled)
    return float(-log_trace / (np.log(2.0) * (alpha - 1)))


def _petz_renyi_conditional_entropy_uparrow(
    rho: np.ndarray, rho_b: np.ndarray, alpha: float, dims: np.ndarray
) -> float:
    """Compute the uparrow Petz conditional Rényi entropy via the closed-form formula."""
    eig_r, vec_r = np.linalg.eigh((rho + rho.conj().T) / 2)
    pos_r = eig_r > 1e-12 * max(eig_r[-1], 0.0)
    r_vals = eig_r[pos_r]
    r_vecs = vec_r[:, pos_r]
    r_max = float(r_vals[-1])

    # supp(Tr_A[rho^alpha]) == supp(rho_B), so projecting onto rho_B's support
    # removes numerical kernel noise without dropping genuine small eigenvalues.
    eig_b, vec_b = np.linalg.eigh((rho_b + rho_b.conj().T) / 2)
    pos_b = eig_b > 1e-12 * max(eig_b[-1], 0.0)
    u_b = vec_b[:, pos_b]

    rho_alpha_scaled = (r_vecs * np.exp(alpha * np.log(r_vals / r_max))) @ r_vecs.conj().T
    traced = partial_trace(rho_alpha_scaled, [0], dims)
    traced_supp = u_b.conj().T @ traced @ u_b
    traced_vals = np.linalg.eigvalsh((traced_supp + traced_supp.conj().T) / 2)
    pos_t = traced_vals[traced_vals > 0]
    log_t = np.log(pos_t) / alpha
    log_t_max = float(np.max(log_t))
    log_trace = np.log(r_max) + log_t_max + np.log(np.sum(np.exp(log_t - log_t_max)))
    return float(alpha * log_trace / (np.log(2.0) * (1 - alpha)))
