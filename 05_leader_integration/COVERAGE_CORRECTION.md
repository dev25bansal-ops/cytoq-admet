# Correction: the CYP450 "significant" result was a coverage artifact

**Date:** 2026-11-26
**Status:** The three Holm-significant CYP450 inhibition results are **withdrawn**.

---

## What was claimed

Commit `fa0e36a` reported that quantum-chemical reactivity descriptors improve
three CYP450 inhibition endpoints, surviving Holm correction across 22 tests:

| Endpoint | Δ AUPRC | Repeats + | Holm p |
| --- | ---: | :---: | ---: |
| CYP2C9_Veith | +0.0058 | 10/10 | 0.0215 |
| CYP2D6_Veith | +0.0074 | 10/10 | 0.0215 |
| CYP3A4_Veith | +0.0016 | 10/10 | 0.0215 |

## What re-running showed

After extending QC feature coverage from 45,567 to 67,319 molecules and
re-running the identical CV design (10 repeats × 5 folds), all three reversed
sign:

| Endpoint | Δ (partial coverage) | Δ (full coverage) |
| --- | ---: | ---: |
| CYP2C9_Veith | +0.0058 (10/10) | **−0.0011** (3/10) |
| CYP2D6_Veith | +0.0074 (10/10) | **−0.0027** (0/10) |
| CYP3A4_Veith | +0.0016 (10/10) | **−0.0014** (2/10) |

CYP2D6 moving from 10/10 positive to 0/10 positive is not noise — its per-repeat
sd is 0.0013 against a mean of −0.0027, a systematic negative effect of about
two standard deviations.

## Root cause: incomplete feature coverage

The QC descriptor matrix covered only part of each Veith dataset:

| Feature set | Molecules | CYP2D6_Veith coverage |
| --- | ---: | ---: |
| `qc_sqd_features_full.npz` (old) | 45,567 | **64.9%** |
| `qc_sqd_features_all.npz` (new) | 67,319 | **96.8%** |

The CV aligns QC features by mol_id and leaves **zeros** where a molecule is
absent. With 35% of molecules missing their entire reactivity block, one arm of
the comparison was effectively fed a half-empty input. The "gain" was an
artifact of that asymmetry, not a chemistry effect.

## Why this was hard to see

Three checks all passed while the bug was live:

1. **The molecules were in the master file.** All 12,053 CYP2C9_Veith rows were
   present, so a coverage check against `molecules_master.csv` showed 100%.
2. **The task files were unchanged.** Row counts and SMILES matched the export.
3. **The shared features were byte-identical.** `qc_sqd_features_all.npz`
   reproduced every value in `qc_sqd_features_full.npz` exactly for the 45,567
   shared molecules.

The gap was only between the **classical** matrix (45,567 rows at the time) and
the **QC** matrix (45,567 rows) versus the **task files** (12,053–13,093 rows
per endpoint). Coverage has to be checked per feature matrix against each task,
not against the master table.

## What this means for the project

### Withdrawn

- All three CYP450 inhibition results and the "3 survive Holm correction" claim.
- The mechanism argument that rested on those three endpoints.
- The README and deck text built on them.

### Still standing

- **The pipeline works.** TDC export, descriptor extraction, SQD benchmarks,
  CUDA-Q GPU execution (3,072/3,072 shots in-sector), schema audit 38/38.
- **QRC remains a controlled negative** — the random-width control result
  (+0.0176 random vs +0.0162 quantum) is a within-split comparison and does not
  depend on coverage.
- **The methodology lessons** are the real contribution: silent endpoint
  substitution in TDC's admet_group, pooled-seed bootstrap inflation, target
  transform mismatch, and now feature-coverage asymmetry.

### The honest current position

No quantum-derived feature block has demonstrated an advantage that survives
matched controls on this data. The effect sizes that survive coarse checks
(+0.005 to +0.007 AUPRC) are the same order as the seed-to-seed variation and
the coverage sensitivity, which means they cannot be distinguished from
procedural artifacts at this scale.

## Required fix

Before any further performance claim:

1. Assert per-task feature coverage ≥95% for **both** arms, and fail loudly.
2. Report coverage alongside every delta.
3. Re-run the full 30-endpoint study only when that assertion passes everywhere.

The `repeated_scaffold_cv.py` script should gain that assertion; it currently
silently zero-fills missing rows.