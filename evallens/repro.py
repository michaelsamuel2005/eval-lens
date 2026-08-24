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
"""

from __future__ import annotations

import os

THREAD_VARS = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
               "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS")

# Deep enough that lbfgs lands on the same point regardless of summation order.
# Verified above; costs a few seconds on this problem size.
SOLVER_TOL = 1e-8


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
