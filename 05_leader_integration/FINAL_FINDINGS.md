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

## 6. UPDATE: re-evaluation on genuinely independent splits

The defects in §1 were diagnosed and a corrected experiment was run. The
original TDC `admet_group` protocol ships **one fixed test set** for all seeds
(`export_tdc.fetch_task_splits` line 256 hoists `test_df` outside the seed loop),
which is why every seed file shared held-out molecules. That is a property of the
upstream benchmark protocol, not a bug in our code.

`resplit_independent_seeds.py` rebuilds each task pool and regenerates Bemis–
Murcko scaffold splits per seed, yielding **4–5 distinct test sets** across 5
seeds. `fair_comparison_independent.py` then re-evaluates with **matched
preprocessing** (both arms `log1p`) and a single RandomForest configuration.

### Result

| Task | Δ | sd(Δ) | Seeds positive | Verdict |
| --- | ---: | ---: | :---: | --- |
| **Half-Life** | **+0.029** | 0.013 | **5/5** | **gain above noise** |
| Clearance Hepatocyte | +0.012 | 0.011 | 4/5 | gain above noise (marginal) |
| CYP2C9 Substrate | +0.022 | 0.031 | 3/5 | no |
| CYP2D6 Substrate | +0.005 | 0.010 | 4/5 | no |
| CYP3A4 Substrate | +0.005 | 0.012 | 4/5 | no |
| Clearance Microsome | +0.001 | 0.005 | 3/5 | no |

Half-Life per-seed: **+0.013, +0.021, +0.031, +0.031, +0.049** — all positive,
increasing with seed index, mean +0.029 against sd 0.013 (d/sd ≈ 2.2).

### This is a much smaller effect than originally claimed

The withdrawn claim was +0.106 to +0.136. The properly controlled effect is
**+0.029** — roughly a quarter of the original. The original was inflated by the
target-transform mismatch and by non-independent test sets. The corrected number
is the one to use.

### Mechanistic check

The QC features most correlated with Half-Life are the CYP450 soft-spot
descriptors, not molecule-size proxies:

| Feature | Spearman ρ with Half-Life |
| --- | ---: |
| `rdkit_gasteiger_q_std` | −0.249 |
| `cyp_s_oxidation_score` | −0.221 |
| `cyp_n_dealkylation_score` | +0.200 |
| `cyp_tert_amine_nox_score` | +0.168 |

The directions are chemically sensible (thioether oxidation and charge
dispersion shorten half-life). This coherence is weak evidence of a real effect
but it is the right kind of evidence, and it is why the result is reported rather
than dismissed.

### What this does and does not license

**Licensed:** "On independent scaffold splits with matched preprocessing, adding
quantum-chemical reactivity descriptors improves Half-Life Spearman by +0.029
(5/5 seeds positive, sd 0.013)."

**Not licensed:** any claim of quantum advantage; any claim on the other five
endpoints; any p-value from the original pooled analysis. At sd 0.013 and n=5
the effect is consistent but its magnitude remains uncertain.

**Caveat that must travel with the number:** the effect (+0.029) is well below
the minimum detectable effect (0.24) for a single-seed comparison. It is visible
only because it replicates across five splits.

---

## 7. Open item: the QRC layer was never re-tested on independent splits

The independent splits (§6) were applied to the **quantum-chemical descriptor**
arm via `fair_comparison_independent.py`. They have **not** been applied to the
QRC reservoir layer, and the sweep tooling cannot currently do so:

- `sweep_qrc.py` derives `repo_root` from `--splits-dir` (line 592:
  `splits_dir.parent.parent`) but then loads features from a hardcoded
  `<repo_root>/01_data_baselines/artifacts` path (line 608). Passing the
  independent-split directory therefore does **not** redirect the run.
- Attempting it reproduces the *original* split results to four decimal places,
  which is the signature of the override not taking effect.

So every QRC number in this repository — including the `+0.117` and `+0.086`
Half-Life figures in `QRC_DIAGNOSIS.md` — was computed on the original
non-independent splits. Those numbers carry the same replication defect as the
withdrawn `+0.136` and must not be quoted as findings.

**What remains sound about the QRC analysis:** the random-width control
(`flq_K6_rand6` +0.0176 vs `flq_K8_global` +0.0162) is a within-split comparison,
so the conclusion that QRC's apparent gain is a dimensionality effect does not
depend on split independence.

**To close this properly:** patch `sweep_qrc.py` so `repo_root` is an explicit
argument independent of `--splits-dir`, then re-run the ~6 cheapest configs plus
the random control on `artifacts_independent`. Until that exists, no QRC effect
should appear in the deck.
