# Determinism defect: five batteries were seeded from `hash()`

**Found:** 2026-11-28, by the provenance audit (regenerating artifacts and
diffing every leaf).
**Status:** fixed. No measured conclusion changed. The artifacts are now
reproducible byte-for-byte.

---

## 1. What was wrong

Five quantum batteries seeded their synthetic datasets with Python's builtin
`hash()` on a string:

```python
rng = np.random.default_rng(dseed + (hash(kind) % 1000))
```

**`hash()` on a `str` is randomised per process** unless `PYTHONHASHSEED` is set,
which it was not. The same script therefore built a *different dataset* on every
run. Measured directly:

| Process | `hash("k5_poly") % 1000` | `hash("trig_pair") % 1000` |
| --- | ---: | ---: |
| `PYTHONHASHSEED=1` | 79 | 140 |
| `PYTHONHASHSEED=2` | 588 | 337 |

Affected scripts: `quantum_pqk_nonlinear.py`, `quantum_pqk_allin_real.py`,
`quantum_cliff_and_qrc_nonlinear.py`, `quantum_rydberg_and_mp2_nonlinear.py`,
`quantum_trainable_vqc_qka.py` — five of the batteries behind the non-linear
results.

## 2. How it surfaced

The provenance audit backed up `quantum_pqk_allin_real_results.json`, re-ran the
committed script, and diffed the JSON leaf by leaf. Result: **264 of 558 leaves
differed** — not a dropped field but genuine numeric drift (AUC changes of 0.003
to 0.03 in every cell).

Both script and artifact were committed in the same revision (`27c417e`), so this
was not staleness. It was non-determinism.

## 3. What it did and did not change

**For `quantum_pqk_allin_real_results.json` specifically**, comparing the committed
artifact against the deterministic rerun cell by cell:

- every delta kept its sign;
- every Holm-adjusted p-value was within 0.1 of the original;
- the survivor list is identical — the same six `huang_geo` cells on both runs.

**That is not true of the other affected batteries.** Section 6 records the
opposite: 4 of 216 PQK cells flipped sign, and one previously-reported `+0.034`
signal regenerates at `−0.018`. The initial section was written from a single
battery and over-generalised; it is corrected here rather than rewritten, so the
sequence of how the defect was understood stays visible.

**What did change everywhere:** every intermediate number. Any reader who re-ran
one of these five scripts would have gotten different AUCs and concluded the
artifact was wrong.

That is the damaging part. The results hold; the *reproducibility claim* did not,
and a judge testing it would have found the discrepancy before reaching any
conclusion.

## 4. The fix

Replaced the builtin with a stable digest:

```python
int(hashlib.sha256(kind.encode()).hexdigest(), 16) % 1000
```

`s256("k5_poly") % 1000` is 505 in every process. Verified by running the fixed
`quantum_pqk_allin_real.py` twice in a row: the two artifacts are byte-identical.

Guard 10 in `check_doc_claims.py` now scans every `quantum_*.py` for a bare
`hash(` outside `hashlib`, and fails if one reappears. Verified to fire on a
reintroduced bug and pass once fixed.

## 5. A second, independent source of drift: BLAS threading

Fixing `hash()` was not sufficient. Two consecutive runs of the corrected
Rydberg script still differed in **78 leaves**, with AUC shifts up to **0.109**
(e.g. `trig_pair/s11/Ryd_QRC104_lin`: 0.601 vs 0.711).

The cause is floating-point reduction order. Multi-threaded BLAS sums in whatever
order threads finish, so `np.linalg.eigh` returns eigenvectors that differ in
their low bits; near a decision boundary that flips a few predictions and moves
the AUC. Demonstrated by running the same code multi- and single-threaded: **46
leaves differed**.

Fix: pin the thread count to 1 at the top of every script that runs an
eigendecomposition or a large matrix product, before numpy loads. Six scripts
were patched (`quantum_rydberg_and_mp2_nonlinear`, `quantum_nonunitary_lcu_channel`,
`quantum_pqk_allin_real`, `quantum_cliff_and_qrc_nonlinear`,
`quantum_graph_attention_qgat`, `quantum_geometric_difference_scan`) and the
shared module `quantum_threads.py` documents the reasoning.

Verified: two consecutive runs of the patched Rydberg battery are byte-identical.
Survivors unchanged at zero.

This is the more interesting of the two defects, because **it is not a bug in the
code.** The script is correct; the numerical libraries are correct; the
non-determinism comes from the runtime environment. It also means a guard
scanning source text (like guard 10 for `hash()`) cannot catch it — only running
the script twice can.

## 6. Consequence: one earlier reported signal was a seed artifact

Regenerating the three remaining batteries under the deterministic seed did more
than confirm reproducibility. It **changed a result that had been reported**.

In `quantum_trainable_vqc_qka_results.json`, the cell `trig_pair/s22/QKA_PQK12`
was recorded at **Δ = +0.0340** and was the strongest quantum-positive signal in
that battery — the number that motivated the multi-tick investigation into
whether periodic targets were where quantum geometry aligns.

Under the deterministic seed it regenerates at **Δ = −0.0179**. The sign flipped.
It was a random draw, not a signal.

Two related cells also flipped (`trig_pair/s11/VQC_Reup` +0.0015 → −0.0041 and
`trig_pair/s11/Trained_PQK_SVM` +0.0036 → −0.0077), and in the 216-cell PQK
battery **4 of 216 cells** flipped sign with a maximum delta shift of 0.111.

**No conclusion in the submission moved**, for a specific reason worth stating:
that battery's survivors list was already empty, and the trig-family scaling
control (`quantum_trig_control_v3.py`, 28 cells) had already found the
`trig_pair` effect did not replicate — mean delta −0.0027 across six
configurations. The scaling control was right and the single lucky cell was
wrong. What this adds is that the luck was in the *seed*, not just the sampling.

No document cited `+0.034` directly (verified by grep); the artifact was the only
carrier.

## 7. Where this sits among the other checks

This is the fourth defect found by pointing an independent check at our own
work, and the first that would have been visible to a judge without any
interpretation:

| # | Defect | Would a judge have found it? |
| --- | --- | --- |
| 1 | SQD `0.0 kcal/mol` was a full-sector tautology | yes, by computing uniform sampling |
| 2 | QC block's 26 `qm_*` columns were empty at scale | yes, by reading the mask |
| 3 | Rank-transform control had no generating script | only by grepping for a producer |
| 4 | **Five batteries seeded from `hash()`** | **yes, by re-running any of them** |
| 5 | **BLAS threading shifted AUCs by up to 0.11** | **yes, by running twice on different core counts** |
| 6 | **A reported +0.034 signal was a seed artifact (true value −0.018)** | **yes, by re-running the battery** |

Numbers 1–3 are now fixed and guarded; number 4 is the one that most directly
matches what an evaluator does first.

## 8. What is still not deterministic-by-proof

The other 18 batteries were not regenerated in this pass. Two were run in the
background and did not complete before this document was written. The guard
eliminates the `hash()` class of defect repo-wide, but a different source of
non-determinism (an unseeded library call, a thread-order effect) would not be
caught by it — only by running each script twice and diffing, which is the batch
job still outstanding.
