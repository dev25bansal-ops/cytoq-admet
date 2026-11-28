# Index-consistency audit: the label-mismatch bug class

**Run:** 2026-11-28, after `quantum_tuned_admet.py` scored at chance because the
model trained on the wrong labels.

## The bug

In `quantum_tuned_admet.py` (battery 34, first run), the tuned helper was called as:

```python
tuned_q(np.vstack([Qtr, Qte]), y, np.arange(len(tr)),
        np.arange(len(tr), len(tr) + len(te)))
```

and internally did `Xs[tr]` and `y[tr]`. The `tr` it received was
`np.arange(len(tr))` — indices **0 to k-1** — not the actual scaffold-fold
membership. So `y[tr]` selected the first k labels of the full array, which have
no positional relationship to the first k rows of the stacked feature matrix.

Because Bemis–Murcko scaffold folds are scattered across the dataset, features and
labels were unrelated. Every endpoint scored **0.47–0.53** (chance).

Confirmed in isolation before fixing:

```
true train labels    : [1 0 1 0]
labels actually used : [1 1 0 0]
```

## How it was caught

The number was **implausible**, not merely disappointing. The same PQK12 family had
already reached 0.75–0.83 on these endpoints; a tuning pass cannot make a model
five points *worse*. That implausibility is what sent me to the plumbing.

**The heuristic worth keeping: tuning should not make a model dramatically worse.
When it does, suspect the indexing before the science.**

## The audit

Every `quantum_*.py` battery (34 files) was scanned for the bug shape — a call
passing an index array into a function that re-indexes internally.

| Pattern | Sites | Verdict |
| --- | ---: | --- |
| `np.arange()` used to index | 37 | all consistent |
| `y[tr]` with `tr` from the same split | 30 | all correct |
| `arange(len(tr))` (the bug) | **1** | `quantum_tuned_admet.py`, fixed |

Two sites needed manual reading:

- **`quantum_atom_som.py:189`** — `gi = np.arange(len(y[tr]))` then
  `Xtr_full[gi], y[tr][gi]`. Both sides index the *same* training slice, so they
  stay aligned. Correct.
- **`quantum_cliff_and_qrc_nonlinear.py:296`** — `Ftr` is built from `F[tr]` and
  labels are `y[tr]` from the identical split. Correct.

## The guard

`check_doc_claims.py` guard 12 now scans for a call site passing
`np.arange(len(...))` as a bare positional argument into a function in the same
file, which is the shape that produced this bug. Verified to fire on a
reintroduction.

## What this does not catch

The guard is syntactic. A semantically equivalent mistake —
`y[idx]` where `idx` comes from a *different* array of the same length — would
pass. Detecting that requires a runtime assertion that the label distribution
under the selected indices matches the full training fold, which no battery does.

The durable fix is the shape now used in `quantum_tuned_admet.py`: pass explicit
`(Xtr, ytr, Xte, yte)` arrays so there is no index to get wrong.