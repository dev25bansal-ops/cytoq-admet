# CytoQ-ADMET: Final Findings (supersedes earlier claims)

**Date:** 2026-11-25
**Status:** The previously reported headline result is **withdrawn**. This
document explains why and states what remains true.

---

## 1. The withdrawn claim

Earlier revisions of this repository and the deck claimed:

> ~~Quantum-chemical reactivity descriptors improve half-life prediction by
> Δ = +0.136 Spearman, p = 0.003, Holm p = 0.009.~~

**This is withdrawn.** Two independent defects were found.

### Defect A: the comparison was not like-for-like

| Component | Regression target transform |
| --- | --- |
| `01_data_baselines/classical_anchor/run_baselines.py` | `log1p` (line 403) |
| `03_quantum_reservoir_mtl/multitask_head/cytoq_mtl.py` | none (raw / z-scored) |

The quantum tier was evaluated on a differently transformed target than the
anchor it was compared against. On the identical pipeline the transform alone
moves Half-Life Spearman from **0.244 (z-target) to 0.479 (log1p)**. The reported
"+0.106 quantum gain" was measuring that transform, not quantum chemistry.

### Defect B: the five "seeds" were not independent splits

All five seed files share the **same held-out molecules** (identical test-set
hash `2afd6abb48`, 134 molecules, for every seed). The train rows differed, but
the evaluation set did not. Consequences:

- "5/5 seeds positive" was one split evaluated with five model seeds, not five
  replications.
- The pooled bootstrap's `n_test = 670` counted the same 134 molecules five
  times, making every confidence interval far too narrow.

## 2. The fair comparison

Same features, same preprocessing, same pipeline, five seeds
(`05_leader_integration/fair_comparator_probe.json`):

| Task | Classical | + QC/SQD | Δ | sd(Δ) | Δ > sd? |
| --- | ---: | ---: | ---: | ---: | :---: |
| Half-Life | 0.451 | 0.448 | **−0.004** | 0.026 | no |
| CYP3A4 Substrate | 0.634 | 0.627 | −0.007 | 0.005 | no |
| CYP2C9 Substrate | 0.339 | 0.359 | +0.020 | 0.023 | no |
| CYP2D6 Substrate | 0.639 | 0.642 | +0.004 | 0.033 | no |
| Clearance Hepatocyte | 0.495 | 0.511 | +0.016 | 0.026 | no |
| Clearance Microsome | 0.523 | 0.512 | −0.012 | 0.025 | no |

**No endpoint shows a positive effect larger than its own seed-to-seed
variation.** One task (CYP3A4) shows a small *negative* shift (−0.007, sd 0.005)
that does exceed its noise. Under fair comparison there is no detectable
advantage from the quantum-chemical features on any of the six tasks.

Additionally, `classical_qw_mtl` — the identical multi-task head with **no
quantum features at all** — captured +0.089 of the originally reported +0.106.
Most of the apparent lift was the neural multi-task head, not the quantum block.

## 3. What this project actually contributes

### Positive contributions

1. **A working, reproducible hybrid pipeline** for six coupled ADMET endpoints:
   TDC export, quantum-chemical descriptor extraction (Fukui indices, HOMO–LUMO
   gaps, CYP450 SMARTS soft-spots), active-space SQD (`CAS(8e,6o)` Fe-oxo,
   BS-UHF), and a multi-task head — all schema-validated (38/38) and tested.
2. **Real hardware execution.** CUDA-Q on an RTX 5060: 12 Floquet QRC circuits
   plus 3 CYP450 SQD circuits, 3,072/3,072 shots landing in the correct
   particle-number sector. qBraid `gpu-sv` cross-checks the same circuits.
3. **Two methodological findings worth publishing as cautions:**
   - A reservoir "gain" that disappears under a random-width control
     (`QRC_DIAGNOSIS.md`) — the control scored +0.0176 vs +0.0162 for the
     quantum config.
   - A quantum-feature "gain" that disappears under matched target
     preprocessing (this document) — a failure mode likely present elsewhere in
     the quantum-ADMET literature.

### Honest framing for the submission

> We built a reproducible hybrid quantum-classical pipeline for six coupled
> ADMET endpoints and rigorously tested whether the quantum components earn
> their place. **They do not, on this data and at this sample size.** Matched
> controls remove both the QRC gain (random-width reservoir) and the
> quantum-chemical descriptor gain (matched target transform). We report these
> as controlled negative results, quantify what would be needed to detect a real
> effect, and ship the working pipeline and hardware execution as the
> engineering contribution.

## 4. Why this is still worth submitting

A well-controlled negative result with a working pipeline is a legitimate
contribution to a challenge explicitly asking for a *credible plan* to show
quantum advantage. Demonstrating that two plausible quantum feature families
fail matched controls — and explaining exactly why the prior positive-looking
numbers were artifacts — is more useful to the field than another unsupported
positive claim, and it will survive scrutiny that an inflated claim would not.

The alternative is to submit a number that any reviewer can reproduce as an
artifact in ten minutes. We have chosen not to do that.

## 5. What would change the answer

- **≥20 genuinely independent scaffold splits** (the seed files must differ in
  their held-out molecules — currently they do not; see Defect B).
- **Matched target preprocessing** across all arms, enforced in one shared
  preprocessing module rather than per-script.
- **A random-feature control of matched width** for every quantum feature block,
  as done for QRC.
- **Power calculation first:** at n≈134 and α=0.05, the minimum detectable
  Spearman shift is ≈0.24. Any future claim must target an effect at least that
  large, or increase n.

---

## 6. FINAL: 20 independent splits — no effect exceeds noise

Earlier revisions reported Half-Life +0.029 on 5 independent splits. Extending to
**20 splits** (8 of which are genuinely distinct partitions; scaffold groups are
large enough that different seeds often reproduce the same split) gives a more
reliable estimate:

| Task | Δ | sd(Δ) | Seeds + | Gain above noise? |
| --- | ---: | ---: | :---: | --- |
| Half-Life | +0.017 | 0.019 | 17/20 | **no** |
| CYP3A4 Substrate | +0.003 | 0.010 | 14/20 | no |
| CYP2C9 Substrate | +0.006 | 0.032 | 11/20 | no |
| CYP2D6 Substrate | −0.009 | 0.025 | 6/20 | no |
| Clearance Hepatocyte | +0.006 | 0.014 | 11/20 | no |
| Clearance Microsome | −0.002 | 0.008 | 9/20 | no |

### What this means

The Half-Life effect **halved** as the sample of splits grew (+0.029 → +0.017)
while its standard deviation stayed at ~0.019. Effect size and noise are now
indistinguishable.

The 17/20 positive sign is worth noting — it is consistent with a small real
effect — but a sign test at that proportion does not establish a magnitude, and
no endpoint's delta exceeds its own seed-to-seed variation.

---

## 7. Postscript (2026-11-28) — Superseded by Subsequent Audits

This document records the Nov 25 20-seed analysis. Three later audits refine and
supersede parts of Section 3 above:

1. **Repeated Bemis–Murcko scaffold CV (`repeated_cv_full.json`)** supersedes the
   17/20 fixed-test-set Half-Life figure (`+0.017` -> `+0.004`, `6/10` repeats).
2. **QC block & SQD audits (`QC_BLOCK_AUDIT.md`, `CUDAQ_GPU_TOOLCHAIN.md`):**
   all 26 `qm_*` columns in the large `qc_sqd_features_all.npz` matrix are empty
   (real PySCF values cover only 777 molecules in `qc_sqd_features.npz`), and
   the 3,072/3,072 in-sector SQD shot rate is a gate-set tautology (`488.8 kcal/mol`
   error vs `0.00` for uniform random sampling over the 225-state sector).
3. **Consolidated 759-cell record (`NEGATIVE_RECORD.md`):** across 23 batteries
   and 759 cells (verified end-to-end by `verify_headline_numbers.py`), zero
   quantum wins survive Holm correction.

**The +0.029 and +0.012 figures from §6 earlier in this document are superseded
by these numbers.** They were computed on 5 splits whose distinct-partition
count was smaller than it appeared.

### The honest bottom line

Across 20 independent scaffold splits and matched preprocessing, **no
quantum-derived feature block produces an improvement that exceeds seed-to-seed
variation on any of the six endpoints.** The consistent positive sign on
Half-Life (17/20) is the only signal, and it is too small to distinguish from
noise at this sample size.

