r"""Maximize a sum of coefficients over the deterministic strategies of two players.

A deterministic strategy answers each question \(x\) of Alice with an output \(f(x)\) and each question \(y\) of Bob
with an output \(g(y)\). For coefficients \(W\) the value \(\sum_{x, y} W(f(x), g(y), x, y)\) is the winning
probability of a nonlocal game when \(W\) is the predicate weighted by the question distribution, and it is the value
of a Bell functional written in full-probability notation when \(W\) holds its coefficients.
"""

import numpy as np

# Strategies are processed in blocks whose intermediate arrays occupy at most this many bytes, so the peak memory does
# not grow with the number of strategies.
STRATEGY_CHUNK_BYTES = 2**24


def deterministic_strategies(num_out: int, num_in: int, start: int, stop: int) -> np.ndarray:
    """Return strategies ``start`` to ``stop - 1`` as rows, numbered in lexicographic order of their answer tuples."""
    index = np.arange(start, stop)[:, np.newaxis]
    return (index // num_out ** np.arange(num_in - 1, -1, -1)) % num_out


def _partial_sums(weights: np.ndarray, questions: range) -> np.ndarray:
    r"""Tabulate the contribution of a range of Bob's questions for every answer function on that range.

    Here ``weights`` has axes ``(alice_out, alice_in, bob_out, bob_in)``. Entry ``[s, a, x]`` of the result is
    \(\sum_{y} W(a, s(y), x, y)\), the sum running over the given questions \(y\), where \(s\) is the ``s``-th answer
    function on those questions in lexicographic order.
    """
    alice_out, alice_in, bob_out, _ = weights.shape
    strategies = deterministic_strategies(bob_out, len(questions), 0, bob_out ** len(questions))
    sums = np.zeros((alice_out, alice_in, len(strategies)), dtype=weights.dtype)
    for k, y in enumerate(questions):
        sums += weights[:, :, strategies[:, k], y]
    return sums.transpose(2, 0, 1)


def max_deterministic_value(weights: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:
    r"""Maximize \(\sum_{x, y} W(f(x), g(y), x, y)\) over all answer functions \(f\) of Alice and \(g\) of Bob.

    Once Bob's answer function \(g\) is fixed, Alice answers each question with her best answer, so the value is
    \(\sum_x \max_a S_g(a, x)\) with \(S_g(a, x) = \sum_y W(a, g(y), x, y)\). Split Bob's questions into two halves and
    tabulate the contribution of each half for every answer function on it. Each \(S_g\) is then the sum of one entry
    of each table, so no sum over Bob's questions is repeated for each \(g\). The player whose answer functions are
    cheaper to enumerate takes the role of Bob.

    Args:
        weights: The coefficients \(W\) as an array of shape ``(alice_out, bob_out, alice_in, bob_in)``.

    Returns:
        The maximum, followed by Alice's answer to each of her questions and Bob's answer to each of his questions in
        a strategy that attains it.

    """
    alice_out, bob_out, alice_in, bob_in = weights.shape
    swapped = bob_out**bob_in * alice_out * alice_in > alice_out**alice_in * bob_out * bob_in
    if swapped:
        weights = weights.transpose(1, 0, 3, 2)
        alice_out, bob_out, alice_in, bob_in = weights.shape

    # Reorder axes to (alice_out, alice_in, bob_out, bob_in).
    weights = weights.transpose(0, 2, 1, 3)
    first, second = range(bob_in // 2), range(bob_in // 2, bob_in)
    first_sums, second_sums = _partial_sums(weights, first), _partial_sums(weights, second)
    num_second = len(second_sums)

    # Bob's answer functions are visited in lexicographic order, the answers on the first half being the leading
    # digits. Several rows of the first table are combined with the whole second table at once when that fits the
    # budget, and otherwise one row is combined with blocks of the second table.
    entry_bytes = max(1, first_sums.itemsize * alice_out * alice_in)
    rows_per_block = max(1, STRATEGY_CHUNK_BYTES // (entry_bytes * num_second))
    cols_per_block = num_second if rows_per_block > 1 else max(1, min(num_second, STRATEGY_CHUNK_BYTES // entry_bytes))
    value, best = float("-inf"), (0, 0)
    for row in range(0, len(first_sums), rows_per_block):
        rows = first_sums[row : row + rows_per_block, np.newaxis]
        for col in range(0, num_second, cols_per_block):
            per_strategy = (rows + second_sums[np.newaxis, col : col + cols_per_block]).max(axis=2).sum(axis=2)
            i, j = np.unravel_index(int(per_strategy.argmax()), per_strategy.shape)
            if per_strategy[i, j] > value:
                value, best = float(per_strategy[i, j]), (row + int(i), col + int(j))

    bob_outputs = np.concatenate(
        [
            deterministic_strategies(bob_out, len(first), best[0], best[0] + 1)[0],
            deterministic_strategies(bob_out, len(second), best[1], best[1] + 1)[0],
        ]
    )
    alice_outputs = (first_sums[best[0]] + second_sums[best[1]]).argmax(axis=0)
    if swapped:
        alice_outputs, bob_outputs = bob_outputs, alice_outputs
    return value, alice_outputs, bob_outputs
