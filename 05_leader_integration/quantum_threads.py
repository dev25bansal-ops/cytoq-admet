"""Pin BLAS/OpenMP thread counts before numpy is imported by any battery.

WHY THIS EXISTS
---------------
The provenance audit (2026-11-28) found that re-running a battery with identical
code and identical seeds still produced different numbers: up to 0.11 AUC drift
in `quantum_rydberg_and_mp2_nonlinear.py`. The cause is floating-point reduction
order. Multi-threaded BLAS sums in whatever order the threads finish, which
changes the low bits of `np.linalg.eigh`, which shifts a decision boundary, which
flips a handful of predictions near the cut.

Measured directly: multi-threaded and single-threaded runs of the same code
differed in 46 leaves of the Rydberg artifact.

A battery whose numbers depend on how many cores happen to be free is not
reproducible. Pinning to one thread costs wall-clock time (the Rydberg battery is
~9 min either way, since it is dominated by Python-level loops rather than BLAS)
and buys exactness.

USAGE
-----
Import this FIRST, before numpy, in any script that runs an eigendecomposition
or a large matrix product on results that feed a committed artifact:

    import quantum_threads  # noqa: F401  (must precede numpy)

The module sets the environment variables at import time. Setting them after
numpy is loaded has no effect, which is why this is a module rather than a
function call.
"""
from __future__ import annotations

import os

# These must be set before numpy/BLAS initialise their thread pools.
for _var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS",
             "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS",
             "VECLIB_MAXIMUM_THREADS"):
    os.environ[_var] = "1"
