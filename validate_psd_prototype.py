"""Validate the PSD-rank factorization prototype against known ranks.

Compares projected gradient ("pg") and full nonlinear least_squares ("ls").

Run from the repository root:

    py validate_psd_prototype.py

Does not modify the public API; only exercises the prototype.
"""

from __future__ import annotations

import importlib.util
import time
from pathlib import Path

import numpy as np

_PROTO_PATH = Path(__file__).resolve().parent / "toqito" / "matrix_props" / "_psd_rank_prototype.py"
_spec = importlib.util.spec_from_file_location("_psd_rank_prototype", _PROTO_PATH)
_proto = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_proto)

_psd_rank_lower_bound = _proto._psd_rank_lower_bound
find_psd_factorization = _proto.find_psd_factorization

# (name, matrix, expected PSD rank)
TESTS = [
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
]

TOL = 1e-6
N_RESTARTS = 6
SEED = 42

METHODS = ["pg", "ls"]


def validate_lower_bound():
    """Verify the corrected theoretical lower bound never exceeds actual rank."""
    heinosaari = 0.5 * np.array([[0, 1, 1], [1, 0, 1], [1, 1, 0]])
    cases = [
        ("Identity", np.eye(3), 3),
        ("Scaled identity", 2 * np.eye(3), 3),
        ("Small identity", 0.1 * np.eye(3), 3),
        ("All ones", np.ones((3, 3)), 1),
        ("Permuted identity", np.eye(3)[[1, 2, 0]], 3),
        ("Heinosaari", heinosaari, 2),
    ]

    print("--- Lower-bound validation ---", flush=True)
    for name, mat, expected in cases:
        bound = _psd_rank_lower_bound(mat)
        status = "OK" if bound <= expected else "VIOLATED"
        print(
            f"  {name}: matrix_rank={np.linalg.matrix_rank(mat)}, "
            f"lower_bound={bound}, expected_rank={expected} [{status}]",
            flush=True,
        )
        assert bound <= expected, f"Invalid lower bound for {name}: {bound} > {expected}"
    print("--- All lower-bound checks passed ---", flush=True)


def run_case(name, mat, expected):
    """Validate PSD-rank methods for one matrix."""
    print(f"=== {name}  (expected PSD rank = {expected}) ===", flush=True)
    lb = _psd_rank_lower_bound(mat)
    print(f"  theoretical PSD-rank lower bound: {lb}", flush=True)
    found_at = {}
    for method in METHODS:
        best_k = None
        best_err = np.inf
        extra = (
            {"max_iter": 800} if method == "pg" else {"max_nfev": 3000}
        )
        # Start the search at the corrected lower bound (never below 1).
        start_k = max(1, lb)
        for k in range(start_k, 5):
            t0 = time.time()
            A, B, err = find_psd_factorization(
                mat, k, method=method, tol=TOL, n_restarts=N_RESTARTS,
                seed=SEED, **extra,
            )
            dt = time.time() - t0
            ok = A is not None and err < TOL
            best_err = min(best_err, err)
            status = "OK " if ok else "FAIL"
            print(
                f"  {method:4s} k={k}: err={err:8.2e} {status} "
                f"({dt:5.2f}s)", flush=True
            )
            if ok:
                best_k = k
                break
        found_at[method] = best_k
    print(f"  -> smallest k with err < {TOL}: {found_at}  (expected {expected})",
          flush=True)
    print(flush=True)


def main():
    """Validate the PSD-rank prototype against known cases."""
    validate_lower_bound()
    print()
    for name, mat, expected in TESTS:
        run_case(name, mat, expected)


if __name__ == "__main__":
    main()
