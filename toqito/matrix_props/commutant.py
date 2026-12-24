"""Module for computing the commutant of a set of matrices."""

import numpy as np
from scipy.linalg import svd
from scipy.sparse import eye as sparse_eye
from scipy.sparse import kron as sparse_kron
from scipy.sparse import vstack as sparse_vstack


def commutant(A: np.ndarray | list[np.ndarray]) -> list[np.ndarray]:
    r"""Compute an orthonormal basis for the commutant algebra [@planetmathcommutant].

    Given a matrix \(A\) or a set of matrices \(\mathcal{A} = \{A_1, A_2, \dots\}\),
    this function determines an orthonormal basis (with respect to the Hilbert-Schmidt inner product)
    for the algebra of matrices that commute with every matrix in \(\mathcal{A}\).

    The commutant of a single matrix \(A \in \mathbb{C}^{n \times n}\) consists of all matrices
    \(X \in \mathbb{C}^{n \times n}\) satisfying:

    \[
        A X = X A.
    \]

    More generally, for a set of matrices \(\mathcal{A} = \{A_1, A_2, \dots\}\), the commutant
    consists of all matrices \(X\) satisfying:

    \[
        A_i X = X A_i \quad \forall A_i \in \mathcal{A}.
    \]

    This condition can be rewritten in vectorized form as:

    \[
        (A_i \otimes I - I \otimes A_i^T) \text{vec}(X) = 0, \quad \forall A_i \in \mathcal{A}.
    \]

    where \(\text{vec}(X)\) denotes the column-wise vectorization of \(X\).
    The null space of this equation provides a basis for the commutant.

    This implementation is based on [@qetlablink].

    Args:
        A: A single matrix of the form np.ndarray or a list of square matrices of the same dimension.

    Returns:
        A list of matrices forming an orthonormal basis for the commutant.

    Note:
        The commutant conditions are assembled as the \(\text{dim}^2 \times \text{dim}^2\) operators
        \(A_i \otimes I - I \otimes A_i^T\). These are built as sparse matrices to keep construction
        memory low, but the null space is obtained from a dense SVD, so the overall cost is
        \(O(\text{num\_ops} \cdot \text{dim}^6)\) time and \(O(\text{num\_ops} \cdot \text{dim}^4)\)
        memory for the dense system that is factorized. This is the dominant cost for moderate
        ``dim``.

    Examples:
        Consider the following set of matrices:

        \[
            A_1 = \begin{pmatrix}
                    1 & 0 \\
                    0 & -1
                \end{pmatrix}, \quad
            A_2 = \begin{pmatrix}
                    0 & 1 \\
                    1 & 0
                \end{pmatrix}
        \]

        The commutant consists of matrices that commute with both \(A_1\) and \(A_2\).
        ```python exec="1" source="above" result="text"
        import numpy as np
        from toqito.matrix_props import commutant

        A1 = np.array([[1, 0], [0, -1]])
        A2 = np.array([[0, 1], [1, 0]])

        basis = commutant([A1, A2])

        print(basis)
        ```

        Now, consider a single matrix:

        \[
            A = \begin{pmatrix}
                    1 & 1 \\
                    0 & 1
                \end{pmatrix}
        \]
        ```python exec="1" source="above" result="text"
        import numpy as np
        from toqito.matrix_props import commutant

        A = np.array([[1, 1], [0, 1]])

        basis = commutant(A)

        for i, basis_ in enumerate(basis):
           print(f"basis{ i} :\n{basis_} \n")
        ```

    """
    # Handle list of matrices.
    if isinstance(A, list):
        # Convert to 3D array.
        A = np.stack(A, axis=0)
    else:
        # Ensure it's a 3D array.
        A = np.expand_dims(A, axis=0)
    # Extract number of operators and dimension.
    num_ops, dim, _ = A.shape

    # Construct the commutant condition (A ⊗ I - I ⊗ A^T) vec(X) = 0. The Kronecker operators are
    # highly structured, so build them sparsely to avoid materializing num_ops dense dim^2 x dim^2
    # blocks before stacking.
    identity = sparse_eye(dim, format="csr", dtype=A.dtype)
    comm_matrices = [sparse_kron(A[i], identity) - sparse_kron(identity, A[i].T) for i in range(num_ops)]

    # Stack into a single 2D matrix and densify once for the SVD-based null space.
    comm_matrix = sparse_vstack(comm_matrices, format="csr")

    # The stacked system is tall or square, so the economy SVD keeps its whole right singular basis.
    dense = comm_matrix.toarray()
    _, singular_values, vh = svd(dense, full_matrices=False)
    threshold = np.amax(singular_values, initial=0.0) * np.finfo(singular_values.dtype).eps * max(dense.shape)
    rank = np.sum(singular_values > threshold, dtype=int)
    null_basis = vh[rank:].conj().T

    # Reshape each basis vector into a matrix of size (dim x dim).
    return [null_basis[:, i].reshape((dim, dim)) for i in range(null_basis.shape[1])]
