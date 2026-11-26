# Large-Scale Study: 22 TDC ADMET Endpoints

> ## ⚠️ SUPERSEDED — RESULTS WITHDRAWN
>
> **The findings in this document are withdrawn.** The study ran at **64.9% QC
> descriptor coverage**, and the comparison silently zero-filled the missing
> third of each Veith dataset. When coverage was completed to 96.8%, all three
> "surviving" endpoints reversed sign:
>
> | Endpoint | This document (64.9%) | Corrected (96.8%) |
> | --- | ---: | ---: |
> | CYP2C9_Veith | +0.0058 (10/10) | **−0.0011** (3/10) |
> | CYP2D6_Veith | +0.0074 (10/10) | **−0.0027** (0/10) |
> | CYP3A4_Veith | +0.0016 (10/10) | **−0.0014** (2/10) |
>
> **Read instead:** [`COVERAGE_CORRECTION.md`](COVERAGE_CORRECTION.md) for the
> defect and reversal, and [`CONTROLLED_STUDY_RESULTS.md`](CONTROLLED_STUDY_RESULTS.md)
> for the current gate-verified findings.
>
> This file is retained unmodified below as the audit trail of what was believed
> at the time and why it was wrong.

**Date:** 2026-11-26
**Design:** repeated Bemis–Murcko scaffold k-fold CV (10 repeats × 5 folds), matched
preprocessing across arms, 45,567 molecules across all 22 ADMET Benchmark Group
endpoints.
**Artifact:** `05_leader_integration/repeated_cv_full.json`

---

## Why this study exists

The earlier 6-endpoint study used the TDC `admet_group` protocol, whose test set is
fixed across seeds — so "5 seeds" was one evaluation run five times. This study
replaces that entirely: scaffold k-fold redraws the partition per repeat, so every
repeat is a genuinely independent held-out set.

It also expands from 6 to 22 endpoints and from 2,477 to 45,567 molecules.

## Result

| Task | n | Δ | sd(Δ) | Repeats + | Sign p | Holm p |
| --- | ---: | ---: | ---: | :---: | ---: | ---: |
| **CYP2C9_Veith** | 12,053 | **+0.0058** | 0.0016 | **10/10** | 0.0010 | **0.0215** |
| **CYP2D6_Veith** | 13,093 | **+0.0074** | 0.0013 | **10/10** | 0.0010 | **0.0215** |
| **CYP3A4_Veith** | 12,300 | **+0.0016** | 0.0008 | **10/10** | 0.0010 | **0.0215** |
| CYP2C9_Substrate | 666 | +0.0113 | 0.0099 | 9/10 | 0.0107 | 0.204 |
| Clearance Hepatocyte | 1,020 | +0.0031 | 0.0039 | 8/10 | 0.0547 | 0.984 |
| Solubility AqSolDB | 9,582 | +0.0003 | 0.0012 | 8/10 | 0.0547 | 0.984 |
| Half-Life | 665 | +0.0041 | 0.0072 | 6/10 | 0.377 | 1.000 |
| *(15 others)* | — | ≈0 | — | ≤7/10 | >0.17 | 1.000 |
| DILI | 475 | −0.0037 | 0.0039 | 1/10 | 0.999 | 1.000 |

**Three endpoints survive Holm correction across 22 tests, all three the
CYP450 inhibition datasets (Veith).**

## What this does and does not establish

### Supported

> Adding quantum-chemical reactivity descriptors to a matched classical baseline
> improves CYP450 **inhibition** prediction on all three Veith endpoints
> (CYP2C9 +0.0058, CYP2D6 +0.0074, CYP3A4 +0.0016 AUPRC), positive in 10 of 10
> independent scaffold partitions, Holm-adjusted p = 0.0215 across 22 tests.

This is the first result in this project that survives multiple-testing correction
on a properly independent resampling design.

### The effect is small

+0.0016 to +0.0074 AUPRC. On CYP2D6 (base AUPRC ≈ 0.67) that is roughly a **1.1%
relative improvement**. It is statistically consistent, not practically large.

### The pattern is mechanistically sensible

The three survivors are exactly the endpoints where the descriptors measure the
biology being predicted: CYP450 inhibition depends on the electronic character and
soft-spot reactivity of the inhibitor, which is what condensed Fukui indices and
CYP450 SMARTS motifs capture. On solubility, lipophilicity, and half-life the same
features add nothing.

This coherence is the strongest argument that the effect is real rather than a
large-*n* artifact. Supporting evidence: the effect does **not** scale with sample
size (Solubility at 9,582 molecules shows +0.0003; CYP3A4_Veith at 12,300 shows
+0.0016; the largest deltas are not the largest tasks).

### Not supported

- No claim on the other 19 endpoints.
- No "quantum advantage" — these are quantum-chemical descriptors, not quantum
  computation, and the QRC block remains a documented negative.
- No practical-significance claim: 1% relative AUPRC is not a drug-discovery
  breakthrough.

## Caveats that must travel with the number

1. **RDKit descriptor path only.** These features are Gasteiger charges, 3D shape,
   and CYP450 SMARTS soft-spots (28 of 54 descriptor columns). The QM columns
   (HOMO–LUMO gap, Fukui indices from PySCF) are masked out because full-set PySCF
   would have taken 24 hours. So this tests *soft-spot chemistry*, not
   electronic-structure simulation.
2. **The multi-task head was not used.** This is single-task RandomForest per
   endpoint, chosen for speed and auditability. The QW-MTL head may behave
   differently.
3. **10 repeats, not 10 independent datasets.** Repeats share the molecule pool;
   only the partition changes.

## Reproduce

```bash
python 05_leader_integration/repeated_scaffold_cv.py --repeats 10 --folds 5 \
  --out 05_leader_integration/repeated_cv_full.json
```

Requires `01_data_baselines/artifacts_full/classical_features.npz` and
`02_quantum_chemistry_sqd/artifacts/qc_sqd_features_full.npz`.