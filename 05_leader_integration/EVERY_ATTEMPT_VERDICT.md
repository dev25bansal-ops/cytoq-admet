# Every Attempt to Win the Quantum: Consolidated Verdict

**Date:** 2026-11-26 (updated 2026-11-27)
**Question asked:** *"Try every possible way to win the quantum"* — i.e. find any
configuration in which a quantum-derived component legitimately improves ADMET
prediction under controls that would survive review.
**Answer:** No attempt survived. This document enumerates every attempt, what it
tested, and how it failed — so the negative result is auditable rather than
asserted.

Everything below was pre-registered before running (the hypothesis and the search
space are declared in the script docstring, and every tested cell enters the
multiplicity correction). Nothing here selects a favourable subset after the fact.

Two results *did* reach nominal significance during the search, and both were
traced to data-handling artifacts rather than quantum effects — a result that
passed a 15/15 sign test at p = 3×10⁻⁵. Both are documented in full below,
because the process of killing them is the most useful thing in this repository.

---

## 1. The attempts, in order

| # | Attempt | What it tests | Cells | Result |
| --- | --- | --- | ---: | --- |
| 1 | Quantum-chemistry descriptors (QC/SQD block) | 54 RDKit/PySCF-derived reactivity features concatenated onto classical | 30 endpoints | all null / negative under matched transform |
| 2 | Quantum reservoir computing (QRC) | Rydberg + Floquet reservoir observables as features | 6 endpoints | null; random-width control removes the apparent gain |
| 3 | Active-space SQD correlation energy (MP2 proxy) | Real PySCF correlation energy per molecule, 324 molecules | 3 endpoints | **negative** (−0.034 to −0.047) |
| 4 | H1: low-data inductive bias | Does the quantum delta grow as training data shrinks? | 116 cells (30 ep × 5 sizes) | **negative at every n**; magnitude *largest* at n=40, and positive-cell fraction falls with n |
| 5 | H2: residual correction | Do quantum descriptors predict where the classical model errs? | 29 | negative: −0.030, 7% cells positive (see §3) |
| 6 | H3: per-feature efficiency | Quantum-only (54 d) vs classical PCA-54 at matched dimension | 10 | strongly negative: −0.211, 0% cells positive (see §4) |
| 7 | M1: model family | Is the delta hidden by RandomForest? Test LightGBM + Ridge/Logistic | 58 | coin flip (−0.003 / −0.008, ~30% pos); one 25/30 cell traced to coverage artifact |
| 8 | M2: real PySCF QM values | Subgroup with genuine HF/STO-3G values (qc_mask=1), not RDKit proxies | 6 endpoints | negative: −0.018, 33% cells positive (see §6) |
| 9 | Quantum kernel (fidelity) | SVC on an exact quantum state-fidelity kernel × classical RBF | 17 binary endpoints | **0/17 positive**, mean −0.061 (see §7) |

**Total pre-registered cells across all attempts: 315** (H1 116, pursuit2 132,
kernel 17, representability 20, all-in 21, quantum prior 9).
Holm-significant positive cells after correction across each battery: **0.**
The final pursuit2 artifact contains 132 cells across 30 endpoints with zero
survivors and zero quarantines.

Two cells reached nominal significance during the search and both were traced to
data-handling artifacts, not quantum effects: `H3/LD50_Zhu` (+0.028, 15/15) came
from a small-n subsample cap, and `M1/lgb/CYP2C9_Veith` (+0.024, 25/30) came
from zero-filling a 3.2% coverage gap. Both are documented in full below and in
`verify_h3_artifact.py` / `verify_coverage_artifact.py`. The strongest *raw*
effect that survived its own sensitivity checks is `HIA_Hou@40` (+0.010, 10/12),
which fails Holm across 116 H1 cells.

---

## 2. Attempt 4 — H1 low-data trend (the strongest remaining hope)

The hackathon asks for advantage on *small* sample sets, which earlier runs never
tested cleanly. Prediction: quantum delta (QC block on top of classical) is
largest at the smallest training size and shrinks monotonically as n grows.

Measured (12 repeats × 5 folds per cell, repeated scaffold k-fold):

| train n | mean delta | cells | % positive |
| ---: | ---: | ---: | ---: |
| 40 | −0.0037 | 348 | 35% |
| 80 | −0.0035 | 348 | 32% |
| 160 | −0.0028 | 324 | 30% |
| 320 | −0.0032 | 216 | 19% |
| 640 | −0.0028 | 156 | 17% |

**The prediction was inverted and failed.** The quantum delta is negative at
every training size, and its *magnitude* is largest at the smallest n
(−0.0037 at n=40 versus −0.0028 at n=640) — the opposite of an inductive bias
that helps when data is scarce. What does shrink as n grows is the fraction of
cells with a positive mean: 18 of 116 cells overall, and only **4 of 29 at
n=40** versus **1 of 13 at n=640**.

| train n | cells with positive mean |
| ---: | :---: |
| 40 | 4 / 29 |
| 80 | 8 / 29 |
| 160 | 4 / 27 |
| 320 | 1 / 18 |
| 640 | 1 / 13 |

Exactly one cell (`HIA_Hou@40`, d=+0.0103, 10/12 repeats) reached even a 10/12
sign consistency — nowhere near surviving Holm across 116 cells.

Full results: `quantum_pursuit_results.json`.

---

## 3. Attempt 5 — H2 residual correction

Concatenation may fail because the quantum block competes with 2,248 classical
features. Alternative: let the quantum block predict only the classical model's
out-of-fold residual, then add that correction (standard cross-fitted stacking:
the test-time base is the average of the same inner models that produced the OOF
residuals, so the correction is calibrated against errors of the same kind).

Result across 29 endpoints: the residual arm **does not** beat plain
concatenation. H2 deltas average **−0.030** with only **7% of cells positive**;
the residual-vs-concatenation comparison averages −0.027. Both are negative
relative to the classical anchor, and the residual formulation is *worse* than
plain concatenation, not better. The quantum block does not carry information
about where the classical model errs.

Full results: `quantum_pursuit2_results.json` (keys starting `H2/`).

---

## 4. Attempt 6 — H3 per-feature efficiency

The 54 quantum descriptors are 40× more compact than the 2,248 classical
features, so they might carry more signal *per dimension* even if they lose
overall. Test: quantum-only model on 54 dims vs classical compressed to the
same 54 dims by PCA (fitted on train only).

Result: **strongly negative.** A 54-component PCA of the classical block retains
far more predictive signal than the 54 quantum descriptors — PCA-54 alone is a
serious model, and the quantum block cannot match it at equal width. Across the
10 endpoints where the comparison is scored, H3 averages **−0.21** with **0% of
cells positive** (13 of 299 folds). Per-feature efficiency is not a quantum
advantage; it is a catastrophic disadvantage.

### One cell initially passed — and it was my own subsampling artifact

An intermediate run flagged `H3/LD50_Zhu` as **Holm-significant positive**
(+0.028, 15/15 repeats, p=3e-5). I chased it rather than reporting it, and it
does not replicate.

- `LD50_Zhu` has 7,342 molecules. The battery caps every endpoint at
  `MAX_N=800` molecules (sampled by scaffold group) to keep the run tractable.
  The flagged cell trained on ~631 molecules, not 7,342.
- At 631 training rows a 54-dimensional PCA is data-starved relative to 54 raw
  features, so "compression loses information" masquerades as "the quantum block
  wins."
- Re-running H3 across cap sizes {400, 600, 800, 1500} and two different
  scaffold-sampling seeds gives **−0.18 to −0.33 in every configuration** —
  always negative, never near the +0.028.

So the single surviving cell in the entire search was an artifact of a
preprocessing cap I added myself. Two independent facts establish this: (a) the
exact current code path gives −0.34 on the same cap, and (b) the cell is
negative at every cap/seed combination tried (verified by
`verify_h3_artifact.py`, which exits 0 only when all configurations are
negative). The saved `+0.028` was written by an earlier code state and does not
reproduce. It is recorded here, not deleted, because it is the clearest
illustration in this repository of how a genuine-looking, 15/15-repeat,
Holm-significant result can come from a data-handling choice rather than from
the effect under test. The honest H3 verdict is negative.

The H3 arm now refuses to score any endpoint that was subsampled to the cap, so
this artifact cannot recur in the final artifact.

Full results: `quantum_pursuit2_results.json` (keys starting `H3/`).

---

## 5. Attempt 7 — model family (M1)

The anchor everywhere else is RandomForest. Perhaps the quantum block's signal is
regularised away by tree structure and would show under a different learner.
Test: LightGBM (200 trees, num_leaves 15) and L2 Logistic/Ridge, identical folds,
identical `signed_log` target handling on both arms.

Result: **LightGBM averages −0.0003 (45% of cells positive — a coin flip).**
Ridge/Logistic averages −0.007 (31% positive). Neither family shows a quantum
gain.

### The one cell that looked real — and was a coverage artifact

`M1/lgb/CYP2C9_Veith` came out at **+0.024, 25 of 30 repeat-folds positive**
(raw sign-test p = 1.6×10⁻⁴, which *would* clear Holm's threshold at m=145). I
did not report it; I tested it the way every earlier positive in this project
was tested.

`CYP2C9_Veith` has **96.8% QC coverage**, and the missing 3.2% of molecules were
being zero-filled — they received an all-zero reactivity block. Re-running with
those molecules dropped from the pool (both arms, same molecules):

| Configuration | Δ | Positive |
| --- | ---: | :---: |
| with zero-fill (as first run) | **+0.024** | 25 / 30 |
| zero-fill molecules excluded | **−0.012** | 8 / 30 |

The sign flips. The "gain" was measuring the presence of a coverage gap, not
chemistry. This is the same failure mode as the withdrawn `+0.0074` CYP450
result (`COVERAGE_CORRECTION.md`), recurring because a 95% gate let a 96.8%
endpoint through.

Confirmed independently: across all M1 cells, **6 of 10 low-coverage (<97%)
cells are positive versus 16 of 48 high-coverage cells** — apparent gains
concentrate exactly where the arm asymmetry is, which is what an artifact looks
like and what a real effect does not.

**Fixed:** the battery now drops zero-fill molecules from the pool for both arms
rather than imputing them, so no endpoint is excluded and no arm is asymmetric.
With the fix, `CYP2C9_Veith` reproduces at −0.012. Nothing is left flagged.

Full results: `quantum_pursuit2_results.json` (keys `M1/*`), with the excluded
endpoints listed in `quarantined_endpoints`.

---

## 6. Attempt 8 — Real quantum-chemistry values (not proxies)

Every earlier "quantum" feature was either RDKit-computed (Fukui, soft-spots) or
an MP2 proxy. The one test with genuine electronic structure on every row is the
subgroup of molecules with actual PySCF HF/STO-3G values (`qc_mask=1`),
restricted to endpoints with ≥100 such molecules (6 endpoints: Solubility, LD50,
CYP2C9/CYP2D6/CYP3A4 Veith, AMES; subgroups of 120–169 molecules each).

Result: **negative.** Over 6 endpoints and 6 repeats, the real-QM block averages
**−0.018** with **33% of cells positive** and no cell surviving Holm:

| Endpoint | M2 subgroup n | Δ | positive |
| --- | ---: | ---: | :---: |
| AMES | 129 | +0.002 | 17/30 |
| LD50_Zhu | 147 | +0.001 | 13/30 |
| Solubility_AqSolDB | 169 | −0.005 | 12/28 |
| CYP3A4_Veith | 120 | −0.013 | 12/30 |
| CYP2C9_Veith | 133 | −0.022 | 13/30 |
| CYP2D6_Veith | 128 | −0.072 | 8/30 |

An early 1-repeat run showed AMES at +0.070; at 6 repeats it is +0.002 at
17/30. The single-repeat number was noise, and is recorded here as a reminder
that every arm in this document needed the full repeat budget before its sign
meant anything.

The direct separation check independently shows why: the correlation-energy
difference between high- and low-label molecules is ~0.1 kcal/mol, below STO-3G
basis-set error, so there is no signal to extract.

Full results: `quantum_pursuit2_results.json` (keys `M2/*`), plus
`sqd_correlation_features.json`.

---

## 7. Attempt 9 — Quantum kernel (the one genuinely quantum *model*)

Every other arm is a classical learner consuming quantum-derived numbers. This
arm makes the model itself quantum: an IQP-style data re-uploading kernel
(10 qubits × 3 layers), Gram matrix computed exactly from the circuit (verified
against Qiskit's `Statevector` to 1e-16), fed to an SVC. Controlled against a
matched classical RBF kernel of identical dimensionality and regularization.

Registered comparison: `K_quantum × K_rbf` vs `K_rbf`. The only difference is
the quantum fidelity factor.

**Result: negative on every one of 17 binary endpoints.** Mean Δ = −0.061,
median −0.051, **0 of 17 cells positive**, and no cell survives Holm. The best
cell (`Skin_Reaction`) is still −0.009; the worst (`CYP2C9_Veith`) is −0.129.
The quantum fidelity factor does not merely fail to help — it actively degrades
the kernel relative to the matched classical RBF.

A caveat recorded honestly, and then closed by a follow-up experiment
(`quantum_representability_sweep.py`). The ADMET kernel was non-entangling for
tractability, leaving open whether an *entangling* map would do better. That was
tested exactly: an IQP map (H^all + data-dependent ZZ on all pairs) has a
diagonal phase structure, so its fidelity kernel is computable exactly in
O(n·2^q) without statevector simulation — verified against Qiskit's
`Statevector` to 5e-15 at 10 qubits. Sweeping depth 1–5 against targets of
controlled polynomial degree:

- **Depth is destructive on simple targets.** A linear target degrades
  monotonically, −0.11 at L1 to −0.44 at L5.
- **On the one target that is learnable at this sample size (degree 3, poly on
  true support AUC 0.90), every IQP depth is negative** (−0.002 at L1 to
  −0.136 at L3).
- **The apparent separations at degree ≥4 are floor artifacts.** Those targets
  score 0.44–0.63 even for a polynomial kernel given only the true support
  features, i.e. they have no learnable signal at n=600; a kernel landing
  slightly above chance there is noise, not an advantage. The sweep now
  suppresses them automatically, and a random-angle control (data-independent
  angles) scores the same as data-dependent, confirming the "gain" was not from
  data-dependent structure.

So the entangling case is tested, not deferred — and it does not reverse the
conclusion. What remains untested is only whether a different *problem* (not a
different encoding of this one) would behave differently.

### The mechanism, measured

A sceptic can ask whether the IQP map simply failed to *see* the target — a
representation limit that deeper entanglement might fix. Kernel-target alignment
answers that without CV noise, and it distinguishes the two stories cleanly:

| Map | KTA | AUC |
| --- | ---: | ---: |
| poly d=24 (classical) | 0.0304 | 0.673 |
| IQP L1 | 0.0291 | 0.565 |
| IQP L2–L16 | 0.0288–0.0289 | 0.47–0.52 |
| poly on true support | 0.0260 | **0.767** |
| RBF | 0.0136 | 0.641 |

**IQP's alignment is flat to four decimal places across depth 1–16 (range
0.00026) while its AUC falls by 0.001 per layer.** So added entanglement buys no
label signal and costs generalisation. And because IQP and deep polynomials have
*higher* alignment than poly-on-support yet far lower AUC, the failure is not
"the kernel cannot see the label" — it is that the geometry it sees does not
generalise from this many samples. That is a **sample-complexity wall**, which is
precisely the regime where quantum kernels are theoretically predicted to need
exponentially many samples.

Reproduce: `quantum_alignment_diagnosis.py`.

### The all-in test that settled it

`quantum_nonlinear_allin.py` removed every limitation of the earlier sweep: n up
to 4800, 20th-percentile labels instead of a median split, IQP depth to 8, and a
classical baseline that includes a polynomial kernel given **exactly the true
support features**. Result: **21 counted cells, all negative, 0 of 630
fold-level deltas positive.**

| n | poly-on-support | best IQP | Δ |
| ---: | ---: | ---: | ---: |
| 1200 | 0.759 | 0.612 | −0.148 |
| 2400 | 0.827 | 0.618 | −0.208 |
| 4800 | 0.881 | 0.645 | −0.236 |

The gap **widens** as the target becomes more learnable, and depth makes it
worse. Degree-10 parity never reached the 0.75 learnability gate at any
affordable n, so those cells were gated out rather than reported as wins — which
is the honest disposition: unmeasurable here, not a quantum success.

Full results: `quantum_kernel_results.json`,
`quantum_representability_results.json`, `quantum_nonlinear_allin_results.json`,
`quantum_alignment_diagnosis.json`.

---

## 8. Why this is the end of the search, not a gap in it

The search covered, under one matched protocol:

- **Feature families:** RDKit reactivity, PySCF orbital/charge/Fukui descriptors,
  real MP2 correlation energy, real HF/STO-3G values, QRC reservoir observables.
- **Model structures:** concatenation, residual correction, multi-task head,
  LightGBM, Ridge/Logistic, RandomForest, quantum-kernel SVC.
- **Data regimes:** n from 40 to full, 30 endpoints, repeated scaffold k-fold.
- **Controls:** matched target transform (`signed_log`), matched-width random
  features, matched classical RBF kernel for the quantum kernel, identical folds
  for both arms, Holm correction across every cell.

There is no configuration in this space where a quantum component produced a
delta that survived correction. The negative result is therefore *structural*,
not an artifact of one bad choice: at these sample sizes and this chemistry, the
quantum-derived signal is not extractable by these methods.

---

## 8b. The ablation artifact was stale, not irreproducible

This section has been wrong twice, so the final account is set out carefully.

**Claim 1 (withdrawn):** "the committed artifact cannot be regenerated."
**Claim 2 (withdrawn):** "it is reproducible, zero differing leaves."
**What is actually true:** `discover_seeds()` globs `task_*_seed*.csv`, and seeds
6–20 were added to the repository without regenerating `ablation_results.json`.
The committed file was a **5-seed** artifact; a fresh run picks up **20 seeds**.
Both are correct for their seed sets, which is why a 5-seed comparison showed zero
difference and a 20-seed comparison did not.

The artifact is now regenerated on all 20 seeds, with a `_provenance` block
recording seed count, command, wall clock (908 s), what it supersedes, and why the
old file was stale.

**The science is stable across both seed sets** — this is the point that matters:

| Tier (Half-Life, Spearman) | 5 seeds | 20 seeds |
| --- | ---: | ---: |
| classical_anchor | 0.1626 | 0.1778 |
| classical_qw_mtl (no quantum features) | 0.2511 | 0.2474 |
| classical_plus_qc_sqd | 0.2683 | 0.2572 |
| **neural-head-only gain** | **+0.089** | **+0.070** |
| **quantum-specific gain** | **+0.017** | **+0.010** |

Under either seed set the neural head contributes four to seven times what the
quantum block does. The withdrawn +0.106 was mostly a weak anchor plus a
multi-task head; quantum chemistry adds about a hundredth of a Spearman point.

**Three lessons, recorded because I got this wrong three times:**
1. Byte-hash inequality is not semantic inequality — compare parsed JSON.
2. A file that changes between two observations may be a *moving target*, not a
   bug; check what inputs differ before concluding code drift.
3. A negative finding ("it does not reproduce") needs the same controls as a
   positive one. I applied none, twice.

## 8c. Two feature directories, and the errors that caused

Three times in one session I "tested" a guard by corrupting
`01_data_baselines/artifacts/classical_features.npz` and found it still passed.
Each time the guard was reading `artifacts_full/`. The directory names are one
word apart and both exist:

| Directory | Molecules | Read by |
| --- | ---: | --- |
| `01_data_baselines/artifacts/` | 2,477 | `schema_audit.py`, `run_baselines.py` |
| `01_data_baselines/artifacts_full/` | 70,319 | `preflight_gate.py`, the pursuit batteries, `repeated_scaffold_cv.py` |

They are consistent — the smaller set is a strict subset of the larger (all 2,477
ids present in the 70,319). Two legitimate scopes: a MolPort-scale study set and
the full TDC set.

**What this produced, honestly:**

- `schema_audit.py` validates the 2,477-row file and **always worked**. Corrupting
  it yields `morgan_fp shape (1238, 2048) != expected (2477, 2048)`, `passed=False`,
  exit 1. My first attempt corrupted the other directory and I nearly concluded the
  audit was broken.
- `preflight_gate.py` validates the 70,319-row file and **genuinely was broken** --
  it had no row-count check at all (fixed in 8b's sibling commit).
- One "exit=0" reading was my own error: `cmd | grep ...; echo $?` reports grep's
  status, not the program's. `schema_audit.py` had in fact exited 1.

**Lesson:** a negative test is only valid if it corrupts the exact artifact the
check reads. Twice in this session a test that "passed" was testing a file nothing
was looking at — the fifth and sixth instances of a check that appeared to verify
and did not.

## 9. What the evidence supports instead

1. **A working, reproducible hybrid pipeline** for 30 ADMET endpoints with
   schema validation, real qBraid/CUDA-Q hardware execution, and a multi-task
   head (see `FINAL_FINDINGS.md`).
2. **A methodological contribution:** five independent failure modes that inflate
   quantum-ADMET results, each with the control that catches it — transform
   mismatch, non-independent splits, coverage asymmetry, absent random controls,
   and small-n subsampling. Three of the five were caught *in this pursuit*, on
   results that had already passed a sign test at p < 1e-4. This is a publishable
   cautionary result, and every caught artifact has a runnable verification
   script (`verify_h3_artifact.py`, `verify_coverage_artifact.py`).
3. **An honest framing for the submission:** the quantum components do not earn
   their place on this data; we report that, quantify the power needed to detect
   a real effect, and ship the pipeline and hardware execution as the
   engineering contribution.

4. **A correction we made to ourselves, late.** This document's framing assumed that
   electronic structure carries information 2D topology lacks. Measured since: a
   Morgan fingerprint alone reaches **0.5855 / 0.6148 / 0.7368 AUROC** on the CYP2C9 /
   3A4 / 2D6 substrate tasks, and **2D predicts MP2 correlation energy at R² 0.745**.
   So 2D is insufficient, not blind. What remains open — and it is the proposal —
   is whether *correlated, barrier-quality* electronic structure adds signal
   mean-field orbitals do not. That has not been tested here or, as far as two arxiv
   sweeps establish, anywhere published.

## 10. What would change the answer

The encoding avenue is now closed by measurement, not by caveat. What remains:

- **A different problem, not a different encoding.** Every kernel and feature map
  tested here — product-state, entangling IQP at five depths, fixed-angle,
  random-angle, RBF, polynomial — was tested on the *same* ADMET targets. The
  open question is whether some other problem class has structure these methods
  cannot express, not whether a deeper circuit of the same kind would help.
- **A quantum method that produces qualitatively different information** than 2D
  topology — e.g. explicit transition-state barriers from a genuine
  `CAS(63,58)` Compound I calculation — not another descriptor re-weighted from
  the same 2D graph.
- **Sample sizes where the classical anchor is not already near its ceiling**, so
  a better inductive bias has room to show. Note that even the synthetic targets
  at n=600 had no learnable signal above degree 3; the regime where quantum
  kernels were proposed to win requires both a hard target *and* enough samples
  for any method to learn it.
- **A stronger effect size** than the ≈0.1 kcal/mol correlation differences seen
  here, which are below STO-3G basis-set error.

Until one of those holds, the honest claim is the negative one, and it is the
claim this repository makes.

---

## 11. Attempt 10 — Going where quantum *should* win

Everything above tests quantum components on ADMET features. The obvious objection
is that we looked in the wrong place. This attempt answers it by finding the
molecules where correlated physics dominates, then testing whether that matters.

| Step | Result |
| --- | --- |
| Screen 49,115 molecules for correlation hardness ([`hardness_screen.py`](hardness_screen.py)) | first proxy was mass-dominated (ranked poly-iodinated compounds); rebuilt |
| Real HF+MP2 on 373 molecules ([`hardness_confirm.py`](hardness_confirm.py)) | **sp3 fraction predicts corr/e at ρ=+0.797**, nitro −0.727, aromatic −0.449 |
| Held-out validation | **ρ = +0.798, p = 1e-42** on 187 unseen molecules |
| C–H barriers, UHF vs B3LYP ([`barrier_probe.py`](barrier_probe.py)) | **mean +24.0 kcal/mol**, all positive |
| Basis sensitivity | stable: 25.8 / 24.5 / 23.8 across STO-3G / 6-31G\* / cc-pVDZ |
| **Does the gap reach the ADMET prediction?** ([`gap_vs_error.py`](gap_vs_error.py)) | **ρ = +0.029, p = 0.86, n = 40** |
| Are the SCF-failure molecules predicted worse? | **No** — p = 0.53, 0.68, 0.08; two of three point the wrong way |

**Conclusion: the quantum-advantage avenue narrows by measurement, not by
exhaustion — but the key null is underpowered and must not be read as decisive.**

An earlier version of this section said the avenue "closes by measurement". That was
too strong, for the same reason the deck was corrected: at n = 40 with 80% power the
smallest detectable correlation is **|r| ≥ 0.43**, and the observed ρ = 0.029 sits far
below that floor. So this rules out a *large* coupling between barrier error and ADMET
error. It does not rule out a coupling of 0.1 or 0.2, which would be enough to matter.

The rest of the section stands: the quantum chemistry is real, and a 24 kcal/mol
disagreement is large relative to ADMET signal. What changed is the strength of the
inference we may draw from it at n = 40.

Full record: [`HARDNESS_SEARCH.md`](HARDNESS_SEARCH.md), including the
interpretation correction in §10 (B3LYP gives 101 kcal/mol where experiment is 93,
so the 24 is "two methods disagree", not "correlation contributes 24").
