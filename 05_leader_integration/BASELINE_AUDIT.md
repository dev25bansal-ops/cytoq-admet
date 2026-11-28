# Baseline audit: does every battery compare against a full classical learner?

**Run:** 2026-11-28, after the same weak-baseline error appeared twice in
consecutive ticks (batteries 30 and 31).

## Why this audit exists

In battery 31, a "quantum leads" verdict was produced by comparing `PQK12` only
against a degree-matched Fourier basis. In battery 30, a "classically
reproducible" verdict was produced the same way. Both failed the moment a real
classical learner entered the comparison.

The error class is specific:

> A surrogate chosen to **match the circuit's structure** tests *expressiveness* —
> does a same-complexity classical model span what the circuit computes?
> It does **not** test *advantage* — is the circuit better than the best
> classical model available?

Conflating them manufactured an apparent 0.11–0.17 quantum lead in battery 31
that vanished on the first real baseline.

## What was checked

Every `quantum_*results.json` artifact (31 of them) was inspected for whether it
compares the quantum arm against a genuine classical learner, either by naming
one (LGBM / RBF / Poly / MLP / Morgan) or through a field whose semantics encode
the comparison (`delta_vs_best_cl`, `Q_minus_C`, `ham_delta_vs_base`).

| Result | Batteries |
| --- | ---: |
| Compare against a full classical learner | 29 |
| Had the weak-baseline defect | **2** (batteries 30, 31 — both corrected) |

## The four that needed manual inspection

Automated scanning flagged these as "no LGBM reference"; all four turned out to
be sound:

| Artifact | Why it is fine |
| --- | --- |
| `quantum_prior_results.json` | Field `Q_minus_C` is *quantum minus classical* by construction; the model name just is not in the JSON. |
| `quantum_selective_triage_results.json` | Compares abstention gating vs point ranking. No quantum-vs-classical claim is made, so no classical baseline is required. |
| `quantum_geometric_difference_results.json` | Arms include RBF and polynomial kernels — full classical learners. |
| `quantum_mi_hamiltonian_features_results.json` | `mkl_base` is the Morgan+RBF classical kernel; `ham_delta_vs_base` is measured against it. |

## The guard that now prevents recurrence

`verify_headline_numbers.py` check 16 requires **both** conditions for the
dequantization claim:

1. a matched-complexity classical basis spans the circuit (expressiveness), **and**
2. full classical learners beat it outright (advantage).

A future edit that drops the full-classical control fails the check rather than
silently passing. That is the same shape as the fix for the earlier
`post_hoc_diagnosis` defect: make the missing control a build failure, not a
review note.

## What this does not cover

The audit checks that a full classical arm **exists** in each battery. It does not
verify that the arm is *strong* — a deliberately weak RBF with a poor bandwidth
would pass. That is a judgement call per battery, and it is the reason battery 30's
Fourier basis passed my earlier review: the arm existed and was labelled
classical.

A stronger check would tune each classical arm's hyperparameters on the same folds
and assert that tuning does not close the gap. That is the natural next audit, and
it is not done.

---

## Follow-up: the strength gap is now closed for the dequantization claim

`quantum_baseline_strength.py` tunes every classical arm by inner 3-fold CV on the
same training folds and re-compares:

| Target | Quantum | Tuned LGBM | Tuned RBF | Tuned Fourier | Gap vs best |
| --- | ---: | ---: | ---: | ---: | ---: |
| `k5_poly` | 0.701 | **0.796** | 0.716 | 0.595 | **−0.094** |
| `trig_pair` | 0.597 | **0.899** | 0.786 | 0.631 | **−0.302** |

Tuning helped every classical arm that had room (LightGBM 0.787 → 0.796 and
0.889 → 0.899) and helped the Fourier basis **not at all** (0.688 → 0.595,
0.709 → 0.631): its inner-CV selection picked a configuration that was worse out of
fold than the fixed default. That is itself informative — the Fourier surrogate is
unstable, which is why it made a poor comparator.

**The dequantization conclusion survives a stronger baseline**, and the gap is
*larger* under tuning, not smaller. So battery 30's result was not a baseline
artifact; only its choice of comparator was weak.

`verify_headline_numbers.py` check 17 now requires this to hold, so a future edit
that weakens the classical arm fails the verifier rather than silently passing.

### Still not covered

The tuning sweep is finite (3 LGBM configs, 12 RBF configs, 4 ridge alphas). A
better classical model may exist outside it. That direction only makes the
quantum arm look worse, so it cannot rescue any positive claim — but it does mean
the *magnitude* of the gaps is a lower bound, not a measurement of the true gap.