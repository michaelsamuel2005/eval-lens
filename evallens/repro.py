"""
repro.py — make a run reproduce on a machine that is not this one.

A number that differs between a laptop and a CI runner is not a measurement,
and this module exists because that happened here. The reward-model study
pinned `length_matched.accuracy` at 0.5939; GitHub Actions computed 0.5983 and
the drift test — correctly — failed the build.

The cause was not a code change. `LogisticRegression`'s lbfgs solver stops at
`tol=1e-4` by default, which on a 30,000-feature sparse problem leaves the
solution loose enough that a different BLAS thread count lands on marginally
different coefficients. Two of 458 held-out pairs flipped, and 2/458 = 0.0044,
which is exactly the discrepancy. Measured directly:

    threads=1  tol=1e-4   length_matched = 0.598253   <- the CI value
    threads=2  tol=1e-4   length_matched = 0.593886   <- the local value
    threads=1  tol=1e-8   length_matched = 0.598253
    threads=2  tol=1e-8   length_matched = 0.598253   <- identical

Converging deeper removed the dependence entirely. The tempting alternative —
widening the pin tolerance until CI went green — would have hidden a real
reproducibility defect behind a looser test, and every other number in the
repository would have inherited the doubt.

`pin_threads()` is the belt-and-braces half: it fixes the BLAS thread count so
solvers that remain even slightly order-sensitive behave the same everywhere.
It must run **before numpy is imported**, so studies import this module first.

Where the fixing stops
----------------------
A second machine — macOS, Apple Accelerate rather than OpenBLAS — then reported
0.5961 with `tol=1e-8` already in place. One pair of 458, not two. That single
observation has not been reproduced (see OBSERVED_SPREAD), so it motivates the
question rather than answering it; the three measurements below were all made
here, and they are what the response actually rests on:

  * tol=1e-10 and tol=1e-12 are **bit-identical** to tol=1e-8 (same 1,129
    iterations, same coefficients). lbfgs is already stopping on its internal
    machine-precision line-search limit, so there is no convergence left to
    buy. `SOLVER_TOL` is at the floor, not merely small.
  * Permuting the 83,388 training rows — which changes only the summation order
    inside the gradient, the same way a different BLAS does — moves the fitted
    weights by at most 1.8e-05 and moves `length_matched.accuracy` by exactly
    zero.
  * The smallest held-out margin is 7.4e-04 and the next smallest is 2.8e-03.
    So a single pair is genuinely undecided by the model, and the perturbation
    needed to flip it (~7e-04) is ~40x larger than reordering noise. If a
    second machine does decide it differently, that is a slightly different
    point in a flat valley -- a different scipy L-BFGS-B build, say -- and not
    a miscomputation of this one.

That leaves a measurement whose last representable digit is one pair wide. The
response is not to widen the pin until it passes; it is to stop pinning a
counting statistic below its own resolution — 1/458 = 0.00218 — and to publish
the size of the boundary population so a reader can see the claim's precision.
`Pin.over_items` in `harness/assertions.py` states the slack in items, and
`indifference()` in `alignment/reward_model.py` reports how many decisions sit
near the boundary. The first case was a defect and was fixed at source; this
one is the metric's granularity, and it is disclosed rather than concealed.
"""

from __future__ import annotations

import os

THREAD_VARS = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
               "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS")

# Deep enough that lbfgs lands on the same point regardless of summation order,
# and deep enough that tightening further changes nothing: 1e-10 and 1e-12 give
# bit-identical coefficients in the same iteration count. Verified above.
SOLVER_TOL = 1e-8

# The spread of `length_matched.accuracy` across environments, at SOLVER_TOL.
# Kept here as data, not prose, so the README table and the pin slack have one
# source -- and split by what this repository can actually vouch for.
OBSERVED_SPREAD = {
    "metric": "reward_model.confound.length_matched.accuracy",
    "n_items": 458,
    # Re-measured here, by probe(), any time you like.
    "verified": {
        "linux-x86_64 / OpenBLAS / 1 thread": 0.598253,
        "linux-x86_64 / OpenBLAS / 2 threads": 0.598253,
    },
    # Reported once, on a machine I do not have, and NOT yet reproduced. It is
    # 0.598253 - 1/458 to four decimal places, which is what a single flipped
    # boundary pair looks like and is unlikely to arise any other way -- but
    # "consistent with" is not "measured", and this row stays labelled until
    # someone runs `python -m evallens.repro` on that machine and posts the
    # output. Nothing below depends on it: the pin's slack comes from 1/n and
    # the boundary population, both measured here.
    "reported_not_reproduced": {
        "macOS / Accelerate (python 3.13, conda)": 0.5961,
    },
    "spread_in_items": 1,
}


def pin_threads(n: int = 1) -> dict:
    """Fix BLAS threading. Call before importing numpy, or it is a no-op."""
    import sys
    already = "numpy" in sys.modules
    for v in THREAD_VARS:
        os.environ[v] = str(n)
    return {"threads": n, "numpy_already_imported": already,
            "effective": not already}


def environment() -> dict:
    """Everything a reader needs to reproduce a number, recorded beside it."""
    import platform
    import numpy, scipy, sklearn
    return {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "numpy": numpy.__version__,
        "scipy": scipy.__version__,
        "scikit_learn": sklearn.__version__,
        "threads": {v: os.environ.get(v) for v in THREAD_VARS},
        "solver_tol": SOLVER_TOL,
    }


# --------------------------------------------------------------------- probe

def probe(tolerances=(1e-8, 1e-10, 1e-12), n_permutations: int = 2) -> dict:
    """Re-measure the two claims in this module's docstring, on this machine.

    Claim 1: `SOLVER_TOL` is at the floor — tightening it changes nothing.
    Claim 2: summation order is not what moves the metric — permuting the
             training rows leaves the accuracy identical.

    Takes a few minutes (one full fit per setting), which is why it is a
    command and not a test. Run it on any machine that disagrees with the
    published number and the output says which of the two claims broke.

        PYTHONPATH=. python -m evallens.repro
    """
    pin_threads(1)
    import numpy as np
    from scipy import sparse
    from sklearn.linear_model import LogisticRegression

    from .alignment.preferences import load
    from .alignment.reward_model import RewardModel, length_matched

    seed = 20260823
    train, test = load("train"), load("test")
    matched = length_matched(test, 5)

    # Build the design matrix once so every setting solves the same problem.
    scaffold = RewardModel(seed=seed)
    scaffold._fit_encoders([p.chosen for p in train], [p.rejected for p in train])
    Xc = scaffold._encode([p.chosen for p in train])
    Xr = scaffold._encode([p.rejected for p in train])
    D = sparse.vstack([Xc - Xr, Xr - Xc], format="csr")
    y = np.concatenate([np.ones(len(train)), np.zeros(len(train))])
    Tc = scaffold._encode([p.chosen for p in matched])
    Tr = scaffold._encode([p.rejected for p in matched])

    def solve(tol, perm=None):
        Dm, ym = (D, y) if perm is None else (D[perm], y[perm])
        clf = LogisticRegression(C=1.0, max_iter=20000, tol=tol,
                                 fit_intercept=False, random_state=seed).fit(Dm, ym)
        w = clf.coef_[0]
        m = np.asarray(Tc @ w).ravel() - np.asarray(Tr @ w).ravel()
        return w, m, int(clf.n_iter_[0])

    rng = np.random.default_rng(7)
    perms = [rng.permutation(D.shape[0]) for _ in range(n_permutations)]
    out = {"environment": environment(), "n_matched": len(matched), "runs": []}

    ref_w = None
    for tol in tolerances:
        for j, perm in enumerate([None] + perms):
            w, m, iters = solve(tol, perm)
            if ref_w is None:
                ref_w = w
            out["runs"].append({
                "tol": tol,
                "row_order": "original" if perm is None else f"permuted {j}",
                "iterations": iters,
                "accuracy": float(np.mean(m > 0)),
                "min_abs_margin": float(np.abs(m).min()),
                "max_weight_delta_vs_reference": float(np.abs(w - ref_w).max()),
            })
            r = out["runs"][-1]
            print(f"  tol={tol:.0e} {r['row_order']:<12s} iters={iters:5d} "
                  f"acc={r['accuracy']:.6f} min|margin|={r['min_abs_margin']:.3e} "
                  f"max|dw|={r['max_weight_delta_vs_reference']:.3e}")

    accs = {round(r["accuracy"], 6) for r in out["runs"]}
    out["accuracy_invariant"] = len(accs) == 1
    out["distinct_accuracies"] = sorted(accs)
    print(f"\naccuracy invariant across every setting: {out['accuracy_invariant']} "
          f"{out['distinct_accuracies']}")
    return out


if __name__ == "__main__":  # pragma: no cover - a few minutes of fitting
    import json
    print("probing solver reproducibility on this machine...")
    print(json.dumps({k: v for k, v in probe().items() if k != "runs"}, indent=2))
