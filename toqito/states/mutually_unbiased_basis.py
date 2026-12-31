"""Mutually unbiased basis states.

If a system prepared in an eigenstate of one of the bases gives an equal probability of (1/d) when measured with respect
to the other bases, mutually unbiased basis states are orthonormal bases in the Hilbert space Cᵈ.
"""

import itertools
import math

import numpy as np

from toqito.matrices import gen_pauli


def mutually_unbiased_basis(dim: int) -> list[np.ndarray]:
    r"""Generate list of MUBs for a given dimension [@wikipediamub].

    This function supports the dimensions for which a complete set of `dim + 1` bases is known to exist, which are the
    prime powers [@wootters1989optimal].

    Args:
        dim: The dimension of the mutually unbiased bases to produce.

    Returns:
        The set of mutually unbiased bases of dimension `dim`.

    Raises:
        ValueError: If `dim` is not a prime power.

    Examples:
        For the case of dimension 2, the three mutually unbiased bases are provided by:

        \[
            M_0 = \left\{|0\rangle, |1\rangle \right\}, \\
            M_1 = \left\{\frac{|0\rangle + |1\rangle}{\sqrt{2}}, \frac{|0\rangle - |1\rangle}{\sqrt{2}}\right\}
            M_2 = \left\{\frac{|0\rangle + i|1\rangle}{\sqrt{2}}, \frac{|0\rangle - i|1\rangle}{\sqrt{2}}\right\}
        \]

        The six vectors above are obtained accordingly:

        ```python exec="1" source="above" result="text" session="mubs"
        from toqito.states import mutually_unbiased_basis
        mubs = mutually_unbiased_basis(2)
        print(len(mubs))
        ```

        ```python exec="1" source="above" result="text" session="mubs"
        lst =[vec.shape for vec in mubs]
        print(lst)
        ```

        Two qubits have dimension \(4 = 2^2\), which gives five bases of four vectors each:

        ```python exec="1" source="above" result="text" session="mubs"
        print(len(mutually_unbiased_basis(4)))
        ```

    """
    # The first basis will always be the standard basis:
    mats = [np.eye(dim)]

    pauli_x = gen_pauli(1, 0, dim)
    if _is_prime(dim):
        pauli_z = gen_pauli(0, 1, dim)

        for j in range(dim, 0, -1):
            _, eigen_vec = np.linalg.eig(pauli_x @ pauli_z ** (j))
            mats.append(eigen_vec)
    elif _is_prime_power(dim):
        mats.extend(_prime_power_bases(dim))
    else:
        raise ValueError(f"No general construction of MUBs is known for dimension: {dim}.")

    mubs: list[np.ndarray] = []
    for mat in mats:
        nrows, ncols = mat.shape[0], mat.shape[1]
        for row in range(nrows):
            mub: list[np.ndarray] = []
            for col in range(ncols):
                mub.append(mat[col][row])
            mubs.append(np.array(mub))
    return mubs


def _prime_power_bases(dim: int) -> list[np.ndarray]:
    r"""Return the `dim` bases that are unbiased to the standard basis and to each other, for `dim` \(= p^n\).

    Label the standard basis by the vectors \(x \in \mathbb{F}_p^n\). Every symmetric matrix \(A\) over \(\mathbb{F}_p\)
    then gives an orthonormal basis indexed by \(b\),

    \[
        \frac{1}{\sqrt{p^n}} \sum_x \phi^{x^T A x} \omega^{b \cdot x} |x\rangle, \quad \omega = e^{2 \pi i / p},
    \]

    where \(\phi = \omega\) for odd \(p\) and \(\phi = i\) for \(p = 2\). The bases of \(A\) and \(B\) are mutually
    unbiased if \(A - B\) is invertible, so we need \(p^n\) symmetric matrices whose differences are all invertible.

    Args:
        dim: The dimension, a prime power.

    Returns:
        The bases as matrices whose columns are the basis vectors.

    """
    p = next(i for i in range(2, dim + 1) if dim % i == 0)
    n = round(math.log(dim, p))
    points = np.array(list(itertools.product(range(p), repeat=n)))

    # The Hankel matrices of a maximal period sequence span such a set. Up to a fixed invertible factor, they multiply
    # by the elements of the field of size p^n.
    seq = _maximal_period_sequence(p, n)
    hankel = np.array([[[seq[i + j + k] for k in range(n)] for j in range(n)] for i in range(n)])

    order = 4 if p == 2 else p
    characters = np.exp(2j * np.pi / p * (points @ points.T % p)) / np.sqrt(dim)
    bases = []
    for coeffs in points:
        form = np.tensordot(coeffs, hankel, axes=1) % p
        exponents = np.einsum("xj,jk,xk->x", points, form, points) % order
        bases.append(np.exp(2j * np.pi / order * exponents)[:, np.newaxis] * characters)
    return bases


def _maximal_period_sequence(p: int, n: int) -> list[int]:
    """Return a sequence mod p that satisfies a linear recurrence of length n and has period p^n - 1."""
    period = p**n - 1
    # A nonzero first coefficient makes the recurrence reversible, so the state never becomes zero.
    for taps in itertools.product(range(1, p), *[range(p)] * (n - 1)):
        seq = [0] * (n - 1) + [1]
        while len(seq) < period + 2 * n:
            seq.append(sum(tap * term for tap, term in zip(taps, seq[-n:])) % p)
        if len({tuple(seq[i : i + n]) for i in range(period)}) == period:
            break
    return seq


def _is_prime(n: int) -> bool:
    """Check if n is a prime number."""
    return n >= 2 and all(n % i != 0 for i in range(2, math.isqrt(n) + 1))


def _is_prime_power(n: int) -> bool:
    """Determine if a number is a prime power.

    A number is a prime power if it can be written as p^k, where p is a prime number and k is an integer greater than 0.

    Args:
        n: An integer to check for being a prime power.

    Returns:
        True if n is a prime power, False otherwise.

    """
    if n < 2:
        return False
    for p in range(2, math.isqrt(n) + 1):
        if n % p == 0:
            # The smallest divisor of an integer is always prime, so p is prime here.
            while n % p == 0:
                n //= p
            return n == 1
    return True
