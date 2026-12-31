"""Generates the NPA constraints."""

from collections import namedtuple
from itertools import product

import cvxpy
import numpy as np
import scipy.linalg
import scipy.sparse

Symbol = namedtuple("Symbol", ["player", "question", "answer"], defaults=["", None, None])
IDENTITY_SYMBOL = Symbol()  # Identity symbol: the namedtuple defaults ("", None, None).
PLAYERS = ("Alice", "Bob")


def npa_constraints(
    assemblage: dict[tuple[int, int], cvxpy.Variable],
    k: int | str = 1,
    referee_dim: int = 1,
    no_signaling: bool = True,
    normalize: bool = True,
    zero_events: list[tuple[int, int, int, int]] | None = None,
) -> list[cvxpy.constraints.constraint.Constraint]:
    r"""Generate the constraints specified by the NPA hierarchy up to a finite level.

    [@navascues2008convergent]

    You can determine the level of the hierarchy by a positive integer or a string
    of a form like "1+ab+aab", which indicates that an intermediate level of the hierarchy
    should be used, where this example uses all products of 1 measurement, all products of
    one Alice and one Bob measurement, and all products of two Alice and one Bob measurement.

    The commuting measurement assemblage operator must be given as a dictionary. The keys are
    tuples of Alice and Bob questions \(x, y\) and the values are cvxpy Variables which
    are matrices with entries:

    \[
        K_{xy}\Big(i + a \cdot dim_R, j + b \cdot dim_R \Big) =
        \langle i| \text{Tr}_{\mathcal{H}} \Big( \big(
            I_R \otimes A_a^x B_b^y \big) \sigma \Big) |j \rangle
    \]

    The moment matrix is parametrised by one free block per distinct operator product, so entries that must agree
    share a variable rather than being tied together by equality constraints, and the only constraints returned are
    positivity of the moment matrix, the identification of its low-order blocks with the assemblage, and the
    assemblage's own positivity, normalisation and (optionally) no-signaling conditions.

    Examples:
        The constraints returned here are meant to be handed straight to a cvxpy problem.
        Maximising the CHSH winning probability over the level-1 relaxation recovers the
        Tsirelson bound \(\cos^2(\pi/8) \approx 0.8536\), which is strictly above the
        classical value of \(0.75\).

        The CHSH game asks Alice and Bob a binary question each and accepts their binary
        answers when \(a \oplus b = x \land y\):

        ```python exec="1" source="above" result="text"
        import cvxpy

        from toqito.state_opt.npa_hierarchy import npa_constraints

        assemblage = {(x, y): cvxpy.Variable((2, 2), name=f"K({x},{y})") for x in range(2) for y in range(2)}

        p_win = 0
        for x in range(2):
            for y in range(2):
                for a in range(2):
                    for b in range(2):
                        if a ^ b == x * y:
                            p_win += 0.25 * assemblage[x, y][a, b]

        problem = cvxpy.Problem(cvxpy.Maximize(p_win), npa_constraints(assemblage, k=1))
        print(f"{problem.solve():.4f}")
        ```

    Args:
        assemblage: The commuting measurement assemblage operator.
        k: The level of the NPA hierarchy to use (default=1).
        referee_dim: The dimension of the referee's quantum system (default=1).
        no_signaling: Whether to impose the no-signaling conditions on the assemblage (default=True).
        normalize: Whether to fix the trace of the referee's state to one (default=True). Without it the constraints
            describe the cone of unnormalized assemblages, which is what a ratio of two linear functionals of the
            assemblage is maximized over.
        zero_events: Answer events ``(a, b, x, y)`` whose probability is required to vanish, as in Hardy-type
            arguments. Such an event annihilates the state, so every moment of a word whose last Alice and Bob
            operators (or first ones) form the event is zero, and the words that are themselves annihilated drop out
            of the moment matrix. This restricts the relaxation to the face the constraints select, which keeps it
            strictly feasible, where fixing the probabilities to zero by equality constraints would not.

    Returns:
        A list of cvxpy constraints.

    """
    return _npa_constraints(assemblage, k, referee_dim, no_signaling, normalize, zero_events)


def _npa_constraints(assemblage, k, referee_dim, no_signaling, normalize=True, zero_events=None, imag_assemblage=None):
    """Build the hierarchy, optionally with separate real and imaginary assemblage expressions."""
    a_out, a_in, b_out, b_in = _get_nonlocal_game_params(assemblage, referee_dim)

    words = _gen_words(k, a_out, a_in, b_out, b_in)
    if len(words) == 0:
        raise ValueError("Generated word list is empty. Check _gen_words logic.")
    zero_pairs = frozenset()
    if zero_events:
        if referee_dim != 1:
            raise ValueError("`zero_events` is only supported without a referee system (referee_dim=1).")
        for a, b, x, y in zero_events:
            if not (0 <= a < a_out and 0 <= b < b_out and 0 <= x < a_in and 0 <= y < b_in):
                raise ValueError(f"Zero event (a={a}, b={b}, x={x}, y={y}) is out of range.")
        # The last outcome of each measurement has no symbol of its own; its events are imposed as constraints below.
        zero_pairs = frozenset(
            (Symbol("Alice", x, a), Symbol("Bob", y, b))
            for a, b, x, y in zero_events
            if a < a_out - 1 and b < b_out - 1
        )
        words = [word for word in words if not _annihilates(word, zero_pairs)]

    # Moment matrix (Gamma matrix in [@navascues2008convergent]) with one `referee_dim`-dimensional block per pair of
    # words, generalised to referee systems as in extended nonlocal games [@speelman2016position].
    # Sums of blocks over one player's answers are matrix products: `sum_a @ K_xy` is the row of blocks
    # sum_a K_xy(a, b) and `K_xy @ sum_b.T` the column of blocks sum_b K_xy(a, b).
    sum_a = np.kron(np.ones((1, a_out)), np.eye(referee_dim))
    sum_b = np.kron(np.ones((1, b_out)), np.eye(referee_dim))

    if imag_assemblage:
        matrix, imag, first_position, constraints = _moment_matrix_parts(words, referee_dim, complex_entries=True)
        constraints.append(_real_embedding(matrix, imag) >> 0)
        constraints += _moment_equalities(
            imag_assemblage, imag, first_position, referee_dim, sum_a, sum_b, normalize=False
        )
    else:
        null_vectors = _zero_event_null_vectors(words, zero_events, zero_pairs, a_out, b_out) if zero_events else None
        complex_entries = referee_dim > 1 and any(expr.is_complex() for expr in assemblage.values())
        matrix, first_position, constraints = _moment_matrix(
            words, referee_dim, complex_entries=complex_entries, zero_pairs=zero_pairs, null_vectors=null_vectors
        )
    constraints += _moment_equalities(assemblage, matrix, first_position, referee_dim, sum_a, sum_b, normalize)
    constraints += _assemblage_constraints(assemblage, imag_assemblage, referee_dim, sum_a, sum_b, no_signaling)
    for a, b, x, y in zero_events or []:
        constraints.append(assemblage[x, y][a, b] == 0)
    return constraints


def _moment_equalities(assemblage, moment_matrix, first_position, referee_dim, sum_a, sum_b, normalize):
    """Match moments to one component of the assemblage, including the referee state."""

    def block(i: int, j: int) -> cvxpy.Expression:
        return moment_matrix[i * referee_dim : (i + 1) * referee_dim, j * referee_dim : (j + 1) * referee_dim]

    def assemblage_block(x: int, y: int, a: int, b: int) -> cvxpy.Expression:
        return assemblage[x, y][a * referee_dim : (a + 1) * referee_dim, b * referee_dim : (b + 1) * referee_dim]

    # The referee's effective state is the block of the identity word.
    rho_referee = block(*first_position[(IDENTITY_SYMBOL,)])
    constraints = []
    if normalize:
        constraints.append(cvxpy.trace(rho_referee) == 1)

    # Identify the blocks of low-order words with the assemblage. Marginals of a single player are read off at the
    # other player's first question, which is immaterial under no-signaling.
    for word, (i, j) in first_position.items():
        if _is_meas(word):
            alice, bob = word
            target = assemblage_block(alice.question, bob.question, alice.answer, bob.answer)
        elif _is_meas_on_one_player(word):
            symbol = word[0]
            rows = slice(symbol.answer * referee_dim, (symbol.answer + 1) * referee_dim)
            if symbol.player == "Alice":
                target = (assemblage[symbol.question, 0] @ sum_b.T)[rows, :]
            else:
                target = (sum_a @ assemblage[0, symbol.question])[:, rows]
        else:
            continue
        constraints.append(block(i, j) == target)

    for matrix in assemblage.values():
        constraints.append(sum_a @ matrix @ sum_b.T == rho_referee)
    return constraints


def _real_embedding(real: cvxpy.Expression, imag: cvxpy.Expression) -> cvxpy.Expression:
    """Return a real matrix that is positive semidefinite exactly when real + i imag is."""
    return cvxpy.bmat([[real, -imag], [imag, real]])


def _assemblage_constraints(assemblage, imag_assemblage, dim, sum_a, sum_b, no_signaling):
    """Impose block positivity and, when requested, equality of each component's marginals."""
    a_out, a_in, b_out, b_in = _get_nonlocal_game_params(assemblage, dim)
    constraints = []
    for key, matrix in assemblage.items():
        if dim == 1:
            constraints.append(matrix >= 0)
            continue
        for a, b in product(range(a_out), range(b_out)):
            index = (slice(a * dim, (a + 1) * dim), slice(b * dim, (b + 1) * dim))
            block = matrix[index]
            if imag_assemblage:
                block = _real_embedding(block, imag_assemblage[key][index])
            constraints.append(block >> 0)
    if no_signaling:
        for part in (assemblage, imag_assemblage) if imag_assemblage else (assemblage,):
            for y in range(b_in):
                reference = sum_a @ part[0, y]
                constraints += [sum_a @ part[x, y] == reference for x in range(1, a_in)]
            for x in range(a_in):
                reference = part[x, 0] @ sum_b.T
                constraints += [part[x, y] @ sum_b.T == reference for y in range(1, b_in)]
    return constraints


def bell_npa_constraints(
    p_var: cvxpy.Variable,
    desc: list[int],
    k: int | str = 1,
) -> list[cvxpy.constraints.constraint.Constraint]:
    r"""Generate NPA hierarchy constraints for Bell inequalities [@navascues2008convergent].

    The constraints are based on the positivity of a moment matrix constructed from measurement
    operators. This function generates constraints for a CVXPY variable representing probabilities
    or correlations in the Collins-Gisin notation. [@collins2004relevant]

    The level of the hierarchy ``k`` can be an integer (standard NPA level) or a string specifying
    intermediate levels (e.g., "1+ab", "2+aab").

    The input ``p_var`` is a CVXPY variable representing the probabilities in the Collins-Gisin (CG)
    notation. It should have dimensions \(((oa-1) \times ma+1, (ob-1) \times mb+1)\),
    where \(oa, ob\) are the number of outputs and \(ma, mb\) are the number of inputs for Alice
    and Bob, respectively, as specified in ``desc`` = [\(oa\), \(ob\), \(ma\), \(mb\)].
    The entries of ``p_var`` correspond to:
    - ``p_var[0, 0]``: The overall probability (should be 1).
    - ``p_var[i, 0]`` (for \(i > 0\)): Marginal probabilities/correlations for Alice.
    - ``p_var[0, j]`` (for \(j > 0\)): Marginal probabilities/correlations for Bob.
    - ``p_var[i, j]`` (for \(i > 0, j > 0\)): Joint probabilities/correlations for Alice and Bob.

    The mapping from indices \((i, j)\) to specific operators depends on the ordering defined by ``desc``.
    Specifically, if \(i = (oa-1) \times x + a + 1\) and \(j = (ob-1) \times y + b + 1\)

    - ``p_var[i, 0]`` corresponds to the expectation of Alice's operator
                      \(A_{a|x}\) (using \(0\) to \(oa-2\) for \(a\)).
    - ``p_var[0, j]`` corresponds to the expectation of Bob's operator
                      \(B_{b|y}\) (using \(0\) to \(ob-2\) for \(b\)).
    - ``p_var[i, j]`` corresponds to the expectation of the product \(A_{a|x} B_{b|y}\).

    The moment matrix is real and symmetric, parametrised by one free entry per distinct operator product, and the
    returned constraints are its positivity and a single vector equality identifying the low-order moments with the
    entries of ``p_var``.

    Args:
        p_var: A CVXPY Variable representing probabilities/correlations in Collins-Gisin notation.
                  Shape: \(((oa-1) \times ma+1, (ob-1) \times mb+1)\).
        desc: A list [\(oa\), \(ob\), \(ma\), \(mb\)]
                    specifying outputs and inputs for Alice and Bob.
        k: The level of the NPA hierarchy (integer or string like "1+ab"). Default is 1.


    Returns:
        A list of CVXPY constraints.

    Examples:
        Consider the CHSH inequality scenario with ``desc = [2, 2, 2, 2]``. We want to generate the NPA level 1
        constraints.

        ```python exec="1" source="above" result="text" session="npa_example"
        import cvxpy
        import numpy as np
        from toqito.state_opt.npa_hierarchy import bell_npa_constraints
        desc = [2, 2, 2, 2]
        oa, ob, ma, mb = desc
        p_var_dim = ((oa - 1) * ma + 1, (ob - 1) * mb + 1)
        p_var = cvxpy.Variable(p_var_dim, name="p_cg")
        constraints = bell_npa_constraints(p_var, desc, k=1)
        print(len(constraints))
        print(constraints[0].args[0].shape)
        ```

        We can also use intermediate levels, like "1+ab":

        ```python exec="1" source="above" result="text" session="npa_example"
        constraints_1ab = bell_npa_constraints(p_var, desc, k="1+ab")
        print(constraints_1ab[0].args[0].shape)
        ```

        For the CGLMP inequality with ``dim=3``, ``desc = [3, 3, 2, 2]``, level 1:

        ```python exec="1" source="above" result="text"
        import cvxpy
        import numpy as np
        from toqito.state_opt.npa_hierarchy import bell_npa_constraints
        desc_cglmp = [3, 3, 2, 2]
        oa_c, ob_c, ma_c, mb_c = desc_cglmp
        p_var_dim_c = ((oa_c - 1) * ma_c + 1, (ob_c - 1) * mb_c + 1)
        p_var_c = cvxpy.Variable(p_var_dim_c, name="p_cglmp")
        constraints_c = bell_npa_constraints(p_var_c, desc_cglmp, k=1)
        print(constraints_c[0].args[0].shape)
        ```


    """
    oa, ob, ma, mb = desc
    words = _gen_words(k, oa, ma, ob, mb)
    moment_matrix, first_position, moment_constraints = _moment_matrix(words, referee_dim=1, complex_entries=False)

    # Every word with a Collins-Gisin entry is identified with it in one vector equality.
    moment_entries, cg_indices = [], []
    for word, (i, j) in first_position.items():
        cg_index = _word_to_p_cg_index(() if _is_identity(word) else word, oa, ob, ma, mb)
        if cg_index is not None:
            moment_entries.append(moment_matrix[i, j])
            cg_indices.append(cg_index)
    p_flat = p_var.flatten(order="F")
    return [*moment_constraints, cvxpy.hstack(moment_entries) == p_flat[cg_indices]]


def _word_key(word: tuple[Symbol, ...]) -> tuple:
    """Return a sortable key for a word, used to order words and to pick class representatives."""
    return (len(word), tuple(repr(symbol) for symbol in word))


def _zero_event_null_vectors(
    words: list[tuple[Symbol, ...]],
    zero_events: list[tuple[int, int, int, int]],
    zero_pairs: frozenset[tuple[Symbol, Symbol]],
    a_out: int,
    b_out: int,
) -> np.ndarray | None:
    r"""Return vectors on which the moment matrix vanishes because of zero events involving a last outcome.

    The last outcome of a measurement has no symbol: it is the identity minus the other outcomes. For a zero event
    \((a, b | x, y)\) in which, say, \(b\) is Bob's last outcome, the operator
    \(A_a^x (\mathbb{1} - \sum_{b'} B_{b'}^y)\) annihilates the state, and so does \(W\) times it for every word
    \(W\). Whenever the reduced words \(W A_a^x\) and all \(W A_a^x B_{b'}^y\) index rows of the moment matrix, the
    corresponding signed indicator vector is in its kernel.
    Events in which both outcomes have symbols are handled by dropping the annihilated words instead.
    """
    index = {word: i for i, word in enumerate(words)}
    vectors = []
    for a, b, x, y in zero_events:
        alice_last, bob_last = a == a_out - 1, b == b_out - 1
        if not (alice_last or bob_last):
            continue
        alice_terms = (
            [(Symbol("Alice", x, a),)]
            if not alice_last
            else [()] + [(Symbol("Alice", x, a2),) for a2 in range(a_out - 1)]
        )
        alice_signs = [1.0] if not alice_last else [1.0] + [-1.0] * (a_out - 1)
        bob_terms = (
            [(Symbol("Bob", y, b),)] if not bob_last else [()] + [(Symbol("Bob", y, b2),) for b2 in range(b_out - 1)]
        )
        bob_signs = [1.0] if not bob_last else [1.0] + [-1.0] * (b_out - 1)
        for prefix in words:
            vector = np.zeros(len(words))
            complete = True
            for alice_term, alice_sign in zip(alice_terms, alice_signs):
                for bob_term, bob_sign in zip(bob_terms, bob_signs):
                    word = _reduce(prefix + alice_term + bob_term)
                    # Terms that vanish identically, or whose word annihilates the state, drop out of the relation.
                    if _is_zero(word) or _annihilates(word, zero_pairs):
                        continue
                    if word not in index:
                        complete = False
                        break
                    vector[index[word]] += alice_sign * bob_sign
                if not complete:
                    break
            if complete and np.any(vector):
                vectors.append(vector)
    if not vectors:
        return None
    # Keep an independent set of directions, as the signed indicator vectors themselves so that the equations they
    # produce have small integer coefficients.
    return _independent_rows(scipy.sparse.csr_matrix(np.array(vectors))).toarray().T


def _annihilates(word: tuple[Symbol, ...], zero_pairs: frozenset[tuple[Symbol, Symbol]]) -> bool:
    """Return whether a reduced word annihilates the state because its last Alice and Bob operators form a zero event.

    A reduced word is Alice's operators followed by Bob's; the last of each act first on the state, and their product
    annihilates it when the event they form has zero probability.
    """
    if not zero_pairs or _is_zero(word) or _is_identity(word):
        return False
    alice = [symbol for symbol in word if symbol.player == "Alice"]
    bob = [symbol for symbol in word if symbol.player == "Bob"]
    return bool(alice) and bool(bob) and (alice[-1], bob[-1]) in zero_pairs


def _merge_reduced_player(
    left: tuple[int, ...], right: tuple[int, ...], sym_question: tuple[int, ...]
) -> tuple[int, ...] | None:
    """Concatenate two already-reduced single-player integer words, returning ``None`` on orthogonality."""
    if not left:
        return right
    if not right:
        return left
    if left[-1] == right[0]:
        return left + right[1:]
    if sym_question[left[-1]] == sym_question[right[0]]:
        return None
    return left + right


def _moment_matrix(
    words: list[tuple[Symbol, ...]],
    referee_dim: int,
    complex_entries: bool,
    zero_pairs: frozenset[tuple[Symbol, Symbol]] = frozenset(),
    null_vectors: np.ndarray | None = None,
) -> tuple[cvxpy.Expression, dict[tuple[Symbol, ...], tuple[int, int]], list[cvxpy.constraints.constraint.Constraint]]:
    r"""Build the moment matrix of a word list as a linear image of free variables.

    Block ``(i, j)`` of the moment matrix is the moment of the product \(S_i^\dagger S_j\). Products that reduce to
    the same word, or to adjoint words, share one ``referee_dim``-dimensional block variable, with the adjoint word
    carrying the block's conjugate transpose, so the matrix is Hermitian (symmetric in the real case) by
    construction. Products that reduce to zero are fixed to zero.

    With ``null_vectors`` (columns on which the matrix must vanish, from zero-probability events), the equations
    ``moment_matrix @ null_vectors == 0`` are imposed on the free variables and positivity is placed on a principal
    submatrix: the rows and columns left after deleting one coordinate per null direction. A Hermitian matrix that
    vanishes on the null directions is positive semidefinite exactly when that submatrix is, and the submatrix has an
    interior point where the full matrix has none. Both pieces are sparse in the free variables, which keeps the
    problem well scaled for interior-point solvers.

    Returns the matrix expression, for every reduced word the first ``(i, j)`` block at which it appears, and the
    list of constraints to impose.
    """
    matrix, imaginary, first_position, constraints = _moment_matrix_parts(
        words, referee_dim, complex_entries, zero_pairs, null_vectors
    )
    if imaginary is not None:
        matrix = matrix + 1j * imaginary
    if null_vectors is None:
        constraints.append(matrix >> 0)
    return matrix, first_position, constraints


def _moment_matrix_parts(words, referee_dim, complex_entries, zero_pairs=frozenset(), null_vectors=None):
    """Build the two sparse components before choosing a PSD representation, reducing null directions if given."""
    n = len(words)
    dim = referee_dim

    # Map each non-identity Symbol to a small integer ordered by repr(symbol) so integer-tuple keys
    # preserve the exact ordering of `_word_key` without per-pair repr() or Symbol object hashing.
    reduced_words = [_reduce(w) for w in words]
    unique_syms = sorted(
        {s for w in reduced_words for s in w if s != IDENTITY_SYMBOL} | {s for pair in zero_pairs for s in pair},
        key=repr,
    )
    sym_to_id = {sym: idx + 1 for idx, sym in enumerate(unique_syms)}
    id_to_sym = (IDENTITY_SYMBOL, *unique_syms)
    # Encode (player, question) into an integer per symbol ID for O(1) orthogonality checks.
    question_map: dict[tuple[str, int], int] = {}
    sym_question_list = [0]
    for sym in unique_syms:
        q_key = (sym.player, sym.question)
        q_id = question_map.setdefault(q_key, len(question_map) + 1)
        sym_question_list.append(q_id)
    sym_question = tuple(sym_question_list)

    zero_int_pairs = frozenset((sym_to_id[a], sym_to_id[b]) for a, b in zero_pairs)

    alice_fwd: list[tuple[int, ...]] = []
    bob_fwd: list[tuple[int, ...]] = []
    alice_rev: list[tuple[int, ...]] = []
    bob_rev: list[tuple[int, ...]] = []
    for w in reduced_words:
        if not w or w == (IDENTITY_SYMBOL,):
            af: tuple[int, ...] = ()
            bf: tuple[int, ...] = ()
        else:
            af = tuple(sym_to_id[s] for s in w if s.player == "Alice")
            bf = tuple(sym_to_id[s] for s in w if s.player == "Bob")
        alice_fwd.append(af)
        bob_fwd.append(bf)
        alice_rev.append(af[::-1])
        bob_rev.append(bf[::-1])

    # Represent each non-zero reduced word as (a_part, b_part); identity is ((), ()).
    # Sort key (len(a_part) + len(b_part), a_part + b_part) matches `_word_key` exactly:
    # identity has length 0 (note `(IDENTITY_SYMBOL,)` in Symbol form had length 1, while all non-identity
    # words have length >= 1 and Alice IDs sort before or after Bob IDs consistently via `repr`).
    # Using `(0, ())` for identity and `(len(a_part) + len(b_part), a_part + b_part)` for others.
    rep_to_id: dict[tuple[tuple[int, ...], tuple[int, ...]], int] = {}
    class_keys: list[tuple[int, tuple[int, ...]]] = []
    class_self_adjoint: list[bool] = []
    first_pos_int: dict[tuple[tuple[int, ...], tuple[int, ...]], tuple[int, int]] = {}

    place_i: list[int] = []
    place_j: list[int] = []
    place_rep: list[int] = []
    place_adj: list[bool] = []

    for i in range(n):
        ar_i = alice_rev[i]
        br_i = bob_rev[i]
        for j in range(n):
            a_part = _merge_reduced_player(ar_i, alice_fwd[j], sym_question)
            if a_part is None:
                continue
            b_part = _merge_reduced_player(br_i, bob_fwd[j], sym_question)
            if b_part is None:
                continue
            if zero_int_pairs and a_part and b_part:
                if (a_part[-1], b_part[-1]) in zero_int_pairs or (a_part[0], b_part[0]) in zero_int_pairs:
                    continue

            word_pair = (a_part, b_part)
            if word_pair not in first_pos_int:
                first_pos_int[word_pair] = (i, j)

            a_adj = a_part[::-1]
            b_adj = b_part[::-1]
            adj_pair = (a_adj, b_adj)

            w_flat = a_part + b_part
            adj_flat = a_adj + b_adj
            if w_flat <= adj_flat:
                rep_pair = word_pair
                rep_flat = w_flat
                is_adj = False
            else:
                rep_pair = adj_pair
                rep_flat = adj_flat
                is_adj = True

            c_id = rep_to_id.get(rep_pair)
            if c_id is None:
                c_id = len(class_keys)
                rep_to_id[rep_pair] = c_id
                class_keys.append((len(rep_flat), rep_flat))
                class_self_adjoint.append(w_flat == adj_flat)

            place_i.append(i)
            place_j.append(j)
            place_rep.append(c_id)
            place_adj.append(is_adj)

    # Reconstruct Symbol-tuple keys only for the distinct reduced words in `first_position`.
    first_position: dict[tuple[Symbol, ...], tuple[int, int]] = {}
    for (a_part, b_part), pos in first_pos_int.items():
        if not a_part and not b_part:
            first_position[(IDENTITY_SYMBOL,)] = pos
        else:
            first_position[tuple(id_to_sym[sid] for sid in (a_part + b_part))] = pos

    # Order classes canonically to match `sorted(..., key=_word_key)` and assign variable offsets.
    order = sorted(range(len(class_keys)), key=lambda idx: class_keys[idx])
    inv_order = [0] * len(order)
    for new_idx, old_idx in enumerate(order):
        inv_order[old_idx] = new_idx

    num_classes = len(order)
    real_offsets = np.empty(num_classes, dtype=np.int64)
    imag_offsets = np.empty(num_classes, dtype=np.int64)
    is_sa_sorted = np.empty(num_classes, dtype=bool)
    re_total = 0
    im_total = 0
    sa_re_count = dim * (dim + 1) // 2
    sa_im_count = dim * (dim - 1) // 2
    gen_count = dim * dim

    for new_idx, old_idx in enumerate(order):
        sa = class_self_adjoint[old_idx]
        is_sa_sorted[new_idx] = sa
        real_offsets[new_idx] = re_total
        imag_offsets[new_idx] = im_total
        re_total += sa_re_count if sa else gen_count
        if complex_entries:
            im_total += sa_im_count if sa else gen_count

    # Vectorized construction of the sparse placement maps over all placements x (dim, dim).
    p_count = len(place_i)
    pi_arr = np.asarray(place_i, dtype=np.int64)
    pj_arr = np.asarray(place_j, dtype=np.int64)
    pc_arr = np.asarray([inv_order[c] for c in place_rep], dtype=np.int64)
    padj_arr = np.asarray(place_adj, dtype=bool)
    psa_arr = is_sa_sorted[pc_arr]

    size = n * dim
    if dim == 1:
        rows = pi_arr * size + pj_arr
        real_cols = real_offsets[pc_arr]
        if im_total:
            non_sa = ~psa_arr
            imag_rows = rows[non_sa]
            imag_cols = imag_offsets[pc_arr[non_sa]]
            imag_signs = np.where(padj_arr[non_sa], -1.0, 1.0)
    else:
        rr, ss = np.meshgrid(np.arange(dim, dtype=np.int64), np.arange(dim, dtype=np.int64), indexing="ij")
        # Build (dim, dim) local variable-index tables for general and self-adjoint blocks.
        gen_re = (rr * dim + ss).ravel()
        sa_re = np.zeros((dim, dim), dtype=np.int64)
        tri_r, tri_c = np.triu_indices(dim)
        sa_re[tri_r, tri_c] = np.arange(sa_re_count, dtype=np.int64)
        sa_re = sa_re + sa_re.T - np.diag(np.diag(sa_re))
        sa_re_flat = sa_re.ravel()

        # Effective (r, s) flat index is swapped for adjoint placements.
        rr_b = np.where(padj_arr[:, None], ss.ravel()[None, :], rr.ravel()[None, :])
        ss_b = np.where(padj_arr[:, None], rr.ravel()[None, :], ss.ravel()[None, :])
        flat_rs = rr_b * dim + ss_b

        rows = (
            (pi_arr[:, None] * dim + rr.ravel()[None, :]) * size + (pj_arr[:, None] * dim + ss.ravel()[None, :])
        ).ravel()
        local_re = np.where(psa_arr[:, None], sa_re_flat[flat_rs], gen_re[flat_rs])
        real_cols = (real_offsets[pc_arr][:, None] + local_re).ravel()

        if im_total:
            sa_im = np.full((dim, dim), -1, dtype=np.int64)
            s_tri_r, s_tri_c = np.triu_indices(dim, k=1)
            s_idx = np.arange(sa_im_count, dtype=np.int64)
            sa_im[s_tri_r, s_tri_c] = s_idx
            sa_im[s_tri_c, s_tri_r] = s_idx
            sa_im_sign = np.zeros((dim, dim), dtype=np.float64)
            sa_im_sign[s_tri_r, s_tri_c] = 1.0
            sa_im_sign[s_tri_c, s_tri_r] = -1.0

            sa_im_flat = sa_im.ravel()
            sa_sign_flat = sa_im_sign.ravel()

            local_im = np.where(psa_arr[:, None], sa_im_flat[flat_rs], gen_re[flat_rs])
            local_sign = np.where(psa_arr[:, None], sa_sign_flat[flat_rs], 1.0)
            local_sign = np.where(padj_arr[:, None], -local_sign, local_sign)

            mask = local_im >= 0
            imag_rows = rows.reshape(p_count, gen_count)[mask]
            imag_cols = (imag_offsets[pc_arr][:, None] + local_im)[mask]
            imag_signs = local_sign[mask]

    real_map = scipy.sparse.csc_matrix((np.ones(len(rows)), (rows, real_cols)), shape=(size * size, re_total))
    real_part = cvxpy.Variable(re_total, name="moments")
    moment_matrix = cvxpy.reshape(real_map @ real_part, (size, size), order="C")
    constraints = []
    imaginary = None
    if im_total:
        imag_map = scipy.sparse.csc_matrix((imag_signs, (imag_rows, imag_cols)), shape=(size * size, im_total))
        imag_part = cvxpy.Variable(im_total, name="moments_imag")
        imaginary = cvxpy.reshape(imag_map @ imag_part, (size, size), order="C")
    if null_vectors is None:
        return moment_matrix, imaginary, first_position, constraints
    # Delete one coordinate per null direction, chosen so that the deleted rows of `null_vectors` are independent;
    # the remaining coordinates together with the null directions then span the whole space. The principal submatrix
    # is assembled from the rows of the sparse maps directly rather than by multiplying the matrix expression.
    _, _, pivots = scipy.linalg.qr(null_vectors.T, mode="economic", pivoting=True)
    kept = np.setdiff1d(np.arange(size), pivots[: null_vectors.shape[1]])
    entries = (kept[:, None] * size + kept[None, :]).ravel()
    submatrix = cvxpy.reshape(real_map[entries] @ real_part, (len(kept), len(kept)), order="C")
    if im_total:
        submatrix = submatrix + 1j * cvxpy.reshape(imag_map[entries] @ imag_part, (len(kept), len(kept)), order="C")
    constraints.append(submatrix >> 0)
    # Entry (i, c) of `moment_matrix @ null_vectors` is a sparse linear form in the free variables; in row-major order
    # of the matrix it is row i * k + c of `kron(I, null_vectors.T) @ real_map`.
    annihilator = scipy.sparse.kron(scipy.sparse.identity(size), scipy.sparse.csr_matrix(null_vectors.T))
    constraints.append(_independent_rows(scipy.sparse.csr_matrix(annihilator @ real_map)) @ real_part == 0)
    if im_total:
        constraints.append(_independent_rows(scipy.sparse.csr_matrix(annihilator @ imag_map)) @ imag_part == 0)
    return moment_matrix, imaginary, first_position, constraints


def _independent_rows(matrix: scipy.sparse.csr_matrix, tol: float = 1e-9) -> scipy.sparse.csr_matrix:
    """Return a maximal linearly independent subset of the rows of a sparse matrix, in their original form.

    Rows are brought into echelon form one at a time: a row is reduced by the stored pivot rows until its leading
    column is not yet a pivot, in which case it is independent and becomes the pivot row for that column. The
    selected rows themselves are returned unreduced, so their sparsity and integer coefficients are kept.
    """
    matrix = scipy.sparse.csr_matrix(matrix)
    matrix.sum_duplicates()
    matrix.eliminate_zeros()
    pivot_rows: dict[int, dict[int, float]] = {}
    keep = []
    for i in range(matrix.shape[0]):
        start, stop = matrix.indptr[i], matrix.indptr[i + 1]
        row = dict(zip(matrix.indices[start:stop].tolist(), matrix.data[start:stop].tolist()))
        scale = max((abs(v) for v in row.values()), default=0.0)
        while row:
            lead = min(row)
            if lead not in pivot_rows:
                break
            factor = row[lead]
            for col, value in pivot_rows[lead].items():
                updated = row.get(col, 0.0) - factor * value
                if abs(updated) <= tol * scale:
                    row.pop(col, None)
                else:
                    row[col] = updated
        if row:
            lead = min(row)
            pivot_rows[lead] = {col: value / row[lead] for col, value in row.items()}
            keep.append(i)
    return matrix[keep]


def _reduce(word: tuple[Symbol, ...]) -> tuple[Symbol, ...]:
    """Reduce an operator word to its canonical form using NPA rules.

    Identity: I*S = S*I = S, I*I = I
    Commutation: Alice operators commute with Bob operators. Canonical form: A...AB...B
    Orthogonality: P_x,a P_x,b = 0 if a != b (for same player x)
    Idempotence: P_x,a P_x,a = P_x,a (for same player x)

    The empty tuple represents the zero operator and ``(IDENTITY_SYMBOL,)`` the identity.

    """
    if not word:
        return ()
    symbols = [symbol for symbol in word if symbol != IDENTITY_SYMBOL]
    if not symbols:
        return (IDENTITY_SYMBOL,)

    reduced: list[Symbol] = []
    # Alice's operators commute with Bob's, so the canonical order is all of Alice's followed by all of Bob's.
    for symbol in [s for s in symbols if s.player == "Alice"] + [s for s in symbols if s.player == "Bob"]:
        if reduced and reduced[-1] == symbol:
            continue  # Idempotence.
        if reduced and reduced[-1].player == symbol.player and reduced[-1].question == symbol.question:
            return ()  # Orthogonal projectors of one measurement.
        reduced.append(symbol)
    return tuple(reduced)


def _parse(k_str: str) -> tuple[int, set[tuple[int, int]]]:
    """Parse a level string such as ``"1+ab+aab"`` into the base level and the extra (Alice, Bob) length pairs."""
    if not k_str:
        raise ValueError("Input string k_str cannot be empty.")
    parts = k_str.split("+")
    if not parts[0]:
        raise ValueError("Base level k must be specified, e.g., '1+ab'")
    try:
        base_k = int(parts[0])
    except ValueError as e:
        raise ValueError(f"Base level k '{parts[0]}' is not a valid integer: {e}") from e

    configurations = set()
    for component in parts[1:]:
        if not component:
            continue
        for char in component:
            if char not in ("a", "b"):
                raise ValueError(
                    f"Invalid character '{char}' in k string component '{component}'. "
                    "Only 'a' or 'b' allowed after base k."
                )
        configurations.add((component.count("a"), component.count("b")))
    return base_k, configurations


def _gen_words(k: int | str, a_out: int, a_in: int, b_out: int, b_in: int) -> list[tuple[Symbol, ...]]:
    """Generate the reduced words indexing the moment matrix at level ``k``, with the identity first."""
    # Symbols for non-identity measurements (the last outcome of each measurement is dependent).
    alice_symbols = [Symbol("Alice", x, a) for x in range(a_in) for a in range(a_out - 1)]
    bob_symbols = [Symbol("Bob", y, b) for y in range(b_in) for b in range(b_out - 1)]

    base_k, configurations = _parse(k) if isinstance(k, str) else (k, set())
    # Every (Alice length, Bob length) pair up to the base level, plus the extra configurations.
    length_pairs = {(alice_len, length - alice_len) for length in range(base_k + 1) for alice_len in range(length + 1)}
    length_pairs |= configurations

    words = {(IDENTITY_SYMBOL,)}
    for alice_len, bob_len in length_pairs:
        for alice_word in product(alice_symbols, repeat=alice_len):
            reduced_alice = _reduce(alice_word)
            if _is_zero(reduced_alice) and alice_len > 0:
                continue
            for bob_word in product(bob_symbols, repeat=bob_len):
                reduced_bob = _reduce(bob_word)
                if _is_zero(reduced_bob) and bob_len > 0:
                    continue
                words.add(_reduce(reduced_alice + reduced_bob))

    words.discard(())
    words.discard((IDENTITY_SYMBOL,))
    return [(IDENTITY_SYMBOL,)] + sorted(words, key=_word_key)


def _is_zero(word: tuple[Symbol, ...]) -> bool:
    # An empty tuple after reduction means the operator product is zero.
    return len(word) == 0


def _is_identity(word: tuple[Symbol, ...]) -> bool:
    return word == (IDENTITY_SYMBOL,)


def _is_meas(word: tuple[Symbol, ...]) -> bool:
    # Expects a reduced word: (Alice_Symbol, Bob_Symbol)
    if len(word) == 2:
        s_a, s_b = word
        return s_a.player == "Alice" and s_b.player == "Bob"
    return False


def _is_meas_on_one_player(word: tuple[Symbol, ...]) -> bool:
    # Expects a reduced word: (Alice_Symbol,) or (Bob_Symbol,)
    if len(word) == 1:
        s = word[0]
        return s.player in PLAYERS  # Excludes IDENTITY_SYMBOL
    return False


def _get_nonlocal_game_params(
    assemblage: dict[tuple[int, int], cvxpy.Variable], referee_dim: int = 1
) -> tuple[int, int, int, int]:
    a_in, b_in = max(assemblage.keys())
    a_in += 1
    b_in += 1
    operator = next(iter(assemblage.values()))
    a_out = operator.shape[0] // referee_dim
    b_out = operator.shape[1] // referee_dim
    return a_out, a_in, b_out, b_in


def _word_to_p_cg_index(word: tuple[Symbol, ...], oa: int, ob: int, ma: int, mb: int) -> int | None:
    """Map an operator word to its corresponding index in the flattened CG vector."""
    dim_a = (oa - 1) * ma
    dim_b = (ob - 1) * mb
    row_dim = dim_a + 1
    col_dim = dim_b + 1
    order = "F"
    if not word:
        return 0
    if len(word) == 1:
        s = word[0]
        if s.player == "Alice":
            row_idx = (oa - 1) * s.question + s.answer + 1
            return np.ravel_multi_index((row_idx, 0), (row_dim, col_dim), order=order)
        if s.player == "Bob":
            col_idx = (ob - 1) * s.question + s.answer + 1
            return np.ravel_multi_index((0, col_idx), (row_dim, col_dim), order=order)
    if len(word) == 2:
        s_a, s_b = word
        if s_a.player == "Alice" and s_b.player == "Bob":
            row_idx = (oa - 1) * s_a.question + s_a.answer + 1
            col_idx = (ob - 1) * s_b.question + s_b.answer + 1
            return np.ravel_multi_index((row_idx, col_idx), (row_dim, col_dim), order=order)
    return None
