"""Benchmark: compare new PSD rank implementation against known results.

Run from the repository root:

    py benchmark_psd_rank.py
"""

from __future__ import annotations

import time

import numpy as np

from toqito.matrix_props import positive_semidefinite_rank

# (name, matrix, expected PSD rank)
CASES = [
    ("I3", np.eye(3), 3),
    ("2*I3 (scale)", 2 * np.eye(3), 3),
    ("0.1*I3 (scale)", 0.1 * np.eye(3), 3),
    ("J3 all-ones (rank-1)", np.ones((3, 3)), 1),
    ("permuted I3", np.eye(3)[[1, 2, 0]], 3),
    (
        "Heinosaari",
        0.5 * np.array([[0, 1, 1], [1, 0, 1], [1, 1, 0]]),
        2,
    ),
    ("I4", np.eye(4), 4),
]


def main():
    """Run the PSD-rank benchmark cases."""
    print(f"{'Case':<28} {'Expected':<10} {'Got':<8} {'Correct':<9} {'Time(s)':<9}", flush=True)
    print("-" * 72, flush=True)

    all_correct = True
    total_time = 0.0

    for name, mat, expected in CASES:
        t0 = time.time()
        result = positive_semidefinite_rank(mat)
        dt = time.time() - t0
        total_time += dt
        correct = result == expected
        all_correct = all_correct and correct
        print(
            f"{name:<28} {expected:<10} {str(result):<8} "
            f"{str(correct):<9} {dt:<9.2f}", flush=True
        )

    print("-" * 72, flush=True)
    print(f"All correct: {all_correct}", flush=True)
    print(f"Total time: {total_time:.2f}s", flush=True)

    # Scaling invariance check
    print("\nScaling invariance:", flush=True)
    heinosaari = 0.5 * np.array([[0, 1, 1], [1, 0, 1], [1, 1, 0]])
    base = positive_semidefinite_rank(heinosaari)
    for scale in (0.5, 2.0, 10.0):
        scaled = positive_semidefinite_rank(scale * heinosaari)
        print(f"  scale={scale}: rank={scaled} (base={base}) match={scaled == base}", flush=True)

    # Zero matrix
    print(f"\nZero matrix rank: {positive_semidefinite_rank(np.zeros((3, 3)))}", flush=True)

    # Insufficient max_rank
    print(f"I3 with max_rank=2: {positive_semidefinite_rank(np.eye(3), max_rank=2)}", flush=True)


if __name__ == "__main__":
    main()
