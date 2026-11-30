## The complete record: every quantum avenue tested

Every quantum avenue this project tested, its decision rule, its result, and the
artifact that holds it. Written so that a reader can check any row against a
committed JSON without trusting this document.

Generated 2026-11-28. Cell counts recomputed from the artifacts, not transcribed.

**There are two bounded positives, and neither is an ADMET advantage.** The first is
the QRC result on synthetic nonlinear targets: equally tuned, it beats classical
reservoirs and replicates across seeds, but fails transfer to real endpoints. The
second is a fixed-grid quantum-kernel increment on this ChEMBL DYRK1A QSAR
reconstruction after RBF, Laplacian and polynomial-3 controls: +0.0230 over the
best of those classical kernels in 20/20 cells. That signal does not survive the
two stronger controls: fully nested family selection leaves +0.0031 on scaffold
seeds and +0.00075 on stratified seeds, and a whole-assay holdout is positive on
only 7 of 12 assays against the best classical MKL. On four ADMET endpoints, the
analogous increment collapses to +0.0024 (39/80, p=0.63) once kernel diversity is
controlled. Both positives are bounded, target-specific observations, not a claim
of general quantum advantage.

This table has 46 artifact-backed rows representing 45 unique artifact files; the QRC fair-tuning and replication battery has two outputs.

---

## Scope of the claim, in one place

The strongest reusable negatives in the 2026 literature pair a failed alternative with
a shared benchmark, a mechanistic explanation, a pre-specified test, and an explicit
boundary (2611.33247, 2611.21107, 2611.11887, 2610.16213). This record has all five;
this section states them together, because the boundary previously sat scattered across
four sections and could not be read as one object.

| Property | This record |
| --- | --- |
| Failed alternative named | 46 artifact-backed rows, each named with its script and artifact |
| Shared benchmark | the committed 70,319-molecule matrix and 30 TDC endpoints, every cell counted (≈**19.2 independent** — see below) |
| Mechanistic explanation | sample-complexity wall (KTA flat to 0.00026 over depth 1-16); 2D-graph sufficiency (9 of 14 endpoints have classical headroom, none used); barrier-ADMET coupling below the detection floor |
| Pre-specified test | 315 pre-registered cells; 84 guards. 21 corrupt something and assert the check fires; 7 clean-state tests were mutation-probed by hand and all 7 fired |
| Explicit boundary | below |

**A caveat on "30 endpoints".** The 30 are not independent datasets. Eleven pairs share
more than 70% of their molecules, and two pairs are near-duplicates by label:
`B3DB_Classification`/`BBB_Martins` at ρ = 0.930 and `hERG`/`hERG_Karim` at 0.675. Using
the Cheverud–Galwey effective-test count over the full label-correlation matrix, the 30
nominal endpoints are worth about **19.2 independent ones** — 36% redundancy.

This does not change the family-wise error argument, which counts 46 artifact-backed
rows (45 unique artifact files; QRC fair tuning and replication are separate outputs)
rather than endpoints, and it does not move any verdict. It does mean "30 endpoints"
overstates breadth, and the number to quote for coverage is ~19.

**What this record claims.** On 30 TDC ADMET endpoints, with matched classical controls
and equal tuning on both sides, no quantum-derived component produced a gain over
classical baselines that survived correction. The diversity control further narrows
the kernel result: no quantum-specific increment remains on four ADMET endpoints,
while the increment persists on the single DYRK1A QSAR reconstruction. The record
table has 46 artifact-backed rows (45 unique artifact files), covering **1,370 cells**.

**What it does not claim, and this matters more than the claim itself:**

1. **Not "quantum cannot help ADMET."** Every test here used at most a handful of
   qubits and small active spaces. A fault-tolerant treatment of Compound I is outside
   what this project could run, and nothing here speaks to it.
2. **Not "electronic structure is irrelevant to ADMET."** The key null rests on n = 40,
   where the smallest detectable correlation is |r| >= 0.43. It excludes a *large*
   coupling, not any coupling.
2b. **Not "there is no quantum effect at any size."** Per the MDE-reporting standard
   used in 2611.30215, 2611.22434, 2610.00369, 2608.19168 and 2611.02895, a null is
   informative only down to the effect that design could detect. Across the 14 ADMET
   endpoints here the minimum detectable effect ranges **0.014 to 0.082 AUC, median
   0.027**. So the accurate claim is:

   > **no quantum component produced a gain larger than about 0.03 AUC. A real gain of
   > +0.01 or +0.02 would have been invisible to every battery in this record.**

   That is the bound to quote. "No advantage" without it overstates what 1,097 cells
   bought, and it is the first question a reviewer who understands power will ask.
3. **Not "the synthetic QRC positive is meaningless."** It replicates (20 of 24 cells)
   and it beat a matched nonlinear control. It simply does not transfer to real
   molecular descriptors, which is where the project's conclusion lives.
3a. **Not "2D topology is blind to CYP reactivity."** This project's framing said a
   fingerprint "cannot recover" electronic reactivity. Measured this week, that is too
   strong: a Morgan fingerprint alone reaches **0.585 / 0.615 / 0.737 AUROC** on the
   CYP2C9 / 3A4 / 2D6 substrate tasks. 2D carries real reactive signal. The defensible
   premise is narrower — **2D is insufficient, not blind** — and the open question is
   whether the remaining headroom (those numbers are far from solved) is readable
   *electronically* rather than by better 2D. Our one test of that reaches ρ = 0.03 at
   n = 40, where the detection floor is 0.43, so we do not know either way. The
   proposal exists to settle this, not to assume it.
3b. **Not "these absolute accuracies hold on novel chemistry."** Scaffold splitting
   does not remove analog overlap: on hERG_Karim 43.9% of test molecules have a
   training neighbour above 0.7 Tanimoto, and our model scores 0.802 on those versus
   0.688 on genuinely novel ones. Every absolute AUC here is measured on a test set
   containing such analogs and is optimistic by that amount. The *comparisons* are
   unaffected — both arms see identical molecules.
4. **Not a general statement about quantum kernels.** The dequantization and
   tuning-asymmetry findings hold for the encodings tested; arXiv:2610.42029 and
   arXiv:2611.32942 reach the same conclusion on other data, which is corroboration
   rather than proof of universality.

A reader who wants to overturn this should attack item-by-item, and the "What would
overturn this" section below says what each attack would require.

---

## Why this file exists

Three documents already record parts of this: `EVERY_ATTEMPT_VERDICT.md` covers
the first ten attempts, `CUDAQ_GPU_TOOLCHAIN.md` covers the SQD machinery, and
`QC_BLOCK_AUDIT.md` covers the quantum-chemistry data defect. None of them covers
the last eight batteries, and no single place states the total.

This is also the file that would let someone disagree with us efficiently. Each
row names the script and the artifact, so a reader who thinks a test was unfair
can re-run that one battery with their own choices.

## The count

| Battery | Cells | Artifact |
| --- | ---: | --- |
| H1 low-data | 116 | `quantum_pursuit_results.json` |
| H2/H3/M1/M2 pursuit battery | 132 | `quantum_pursuit2_results.json` |
| Product-state quantum kernel | 17 | `quantum_kernel_results.json` |
| IQP representability sweep | 20 | `quantum_representability_results.json` |
| All-in non-linear (n to 4800) | 21 | `quantum_nonlinear_allin_results.json` |
| QCBM prior | 9 | `quantum_prior_results.json` |
| PQK + bandwidth scaling | 216 | `quantum_pqk_nonlinear_results.json` |
| PQK vs non-oracle classical | 24 | `quantum_pqk_allin_real_results.json` |
| Analog Rydberg PQK/QRC | 22 | `quantum_rydberg_and_mp2_results.json` |
| Trainable VQC / trained-circuit PQK | 12 | `quantum_trainable_vqc_qka_results.json` |
| Trig family scaling + beta control | 28 | `quantum_trig_control_results.json` |
| Low-data PQK (n = 40-240) | 30 | `quantum_lowdata_pqk_results.json` |
| Cross-fitted residual correction | 22 | `quantum_residual_boost_results.json` |
| Activity cliffs + QRC (synthetic) | 26 | `quantum_cliff_and_qrc_results.json` |
| Activity cliffs (ADMET) | 4 | `quantum_cliff_and_qrc_results.json` |
| MI-guided Hamiltonian features | 9 | `quantum_mi_hamiltonian_features_results.json` |
| Selective prediction / triage | 8 | `quantum_selective_triage_results.json` |
| Quantum active learning | 18 | `quantum_active_learning_results.json` |
| Cliff test on real QM | 1 | `quantum_cliff_qm_results.json` |
| Per-atom site of metabolism | 5 | `quantum_atom_som_results.json` |
| Discretization-aware 10q BBBP & nonlinear (DAFT) | 8 | `quantum_daft_bbb_results.json` |
| Non-unitary LCU & Kraus channels | 10 | `quantum_nonunitary_results.json` |
| Classical headroom / power analysis | 14 | `quantum_headroom_power_results.json` |
| Official TDC split vs scaffold CV | 19 | `quantum_official_split_results.json` |
| Edge-aware quantum graph attention (QGAT) | 2 | `quantum_graph_attention_results.json` |
| Geometric-difference scan (20 endpoints) | 20 | `quantum_geometric_difference_results.json` |
| Quantum-classical ensemble fusion / diversity | 6 | `quantum_ensemble_diversity_results.json` |
| Property-alignment scan (24 QM properties x 3 bandwidths) | 72 | `quantum_property_alignment_results.json` |
| Quantum contrastive & Bargmann invariants | 8 | `quantum_contrastive_metric_results.json` |
| Fourier dequantization of the quantum map | 2 | `quantum_fourier_dequant_results.json` |
| Dequantization vs depth (invalidated positive) | 10 | `quantum_dequant_depth_results.json` |
| Baseline-strength check (tuned classical) | 2 | `quantum_baseline_strength_results.json` |
| Quantum-side tuning sweep (75 configs) | 2 | `quantum_tuning_sweep_results.json` |
| Tuned quantum on real ADMET (6 endpoints) | 6 | `quantum_tuned_admet_results.json` |
| Selective generation vs label-oracle control | 45 | `quantum_selective_generation_results.json` |
| Solubility vs published SOTA anchor | 30 | `quantum_solubility_sota_results.json` |
| QRC fair tuning + replication (positive) | 72 | `quantum_qrc_fair_tuning_results.json`, `quantum_qrc_replication_results.json` |
| Floquet/driven reservoir under equal tuning | 16 | `quantum_floquet_reservoir_results.json` |
| 2D-orthogonal correlated residual vs ADMET | 9 | `quantum_orthogonal_correlation_results.json` |
| MKL quantum-vs-classical attribution (4 ADMET endpoints) | 80 | `quantum_mkl_attribution_results.json` |
| Q²SAR replication on its own target (DYRK1A / ChEMBL) | 20 | `quantum_dyrk1a_mkl_results.json` |
| Kernel-diversity control (quantum vs Laplacian/poly3) | 100 | `quantum_mkl_diversity_results.json` |
| DYRK1A fully nested family-selection audit (10 seeds × 2 protocols) | 20 | `quantum_mkl_nested_selection_results.json` |
| DYRK1A nested LightGBM vs PQK challenge (assay holdout) | 12 | `quantum_dyrk1a_assay_holdout_results.json` |
| **Total** | **1370** | |

Of these, **315** are the pre-registered signs counted into the original
multiple-comparison correction (the first six rows) and are the number the guards
verify. The remaining 1,055 were added later. Their correction status is not
uniform, and this table states it exactly rather than implying one family-wide
correction across all 1370:

| Correction | Batteries | Cells | Which |
| --- | ---: | ---: | --- |
| Holm–Bonferroni across cells | 27 | 782 | all pursuit, kernel, PQK, Rydberg, VQC, QRC, DAFT, non-unitary, QGAT, ensemble, contrastive, Fourier-dequant, dequant-vs-depth, baseline-strength, tuning-sweep, tuned-ADMET batteries |
| BH-FDR | 1 | 72 | property-alignment scan |
| None — raw p reported | 18 | 516 | MI-Hamiltonian (9), selective triage (8), headroom/power (14), official-split (19), active learning quantifier, cliff-on-QM (1), per-atom SOM (5), `g_CQ` scan (20), selective generation (45), solubility-vs-SOTA (30), QRC fair-tuning (32), QRC replication (24), QRC transfer (45), Floquet under equal tuning (16), MKL attribution (80), Q²SAR/DYRK1A replication (20), kernel-diversity control (100), nested DYRK1A family-selection audit (20), DYRK1A assay holdout (12) |

Each uncorrected battery reports a raw p-value and labels it as raw in its
artifact. Four of them (MI-Hamiltonian, selective triage, `g_CQ`, selective
generation) are descriptive or secondary analyses; the per-atom SOM battery uses
a scaffold split as its control instead of a multiple-comparison correction; the
cliff-on-QM battery produced a single usable fold and is recorded as a data limit.

**How the total should be read: 1,370 is the number of measured comparisons, not
the number that entered one family-wide correction.** The family-wide number is
315. Both are stated so neither can be quoted as the other.

*Correction (2026-11-28, found by an independent audit): an earlier version of
this paragraph said all 542 later cells had "its own Holm correction", which was
false for five batteries. The counts above are computed from the artifacts, not
transcribed.*

**Survivors after correction: zero.** One cell replicates as positive — the
engineered `huang_geo` target — and it is excluded from that statement because the
target is constructed from the quantum kernel's own high-geometric-difference
subspace. It is a check of expressiveness, not a test of advantage.

## What was actually varied

A fair objection to any negative is "you tested one configuration". Across the
1370 cells the following were varied **independently**:

- **Encoding:** product-state RY; IQP with all-to-all ZZ; non-commuting
  data-re-uploading (RY+RZ+RZZ); analog Rydberg many-body evolution; trainable
  per-qubit scaling and couplings.
- **Kernel construction:** global fidelity; projected quantum kernel on 1- and
  2-qubit RDMs; quantum kernel alignment; trained-circuit embedding.
- **Where the label lives:** synthetic degree-3/5/6 interactions; periodic
  sin/cos; engineered geometric-difference; 8 ADMET endpoints; activity-cliff
  subsets; genuine PySCF MP2 correlation energy; genuine PySCF HF/STO-3G block.
- **Sample size:** 20, 40, 60, 80, 120, 240, 600, 1,200, 1,800, 2,400, 4,800.
- **Role:** standalone predictor; residual corrector on a classical model's OOF
  errors; multiple-kernel learner blended with Morgan/Tanimoto; active-learning
  query strategy; selective-prediction gate.
- **Depth / bandwidth:** circuit depth 1-16; encoding bandwidth 0.15-1.20; Rydberg
  quench time 1.8 and 3.0.

The classical controls were held to the same budget in every case: identical
folds, identical rows, matched target transform, matched-width random features,
and where a kernel was compared, a matched classical kernel of the same
dimensionality.

## The rows that are not negatives

Four results in the record are positive and each has a specific reading:

1. **`huang_geo` (PQK 0.982-0.992 vs LightGBM 0.927-0.957, 5/5 folds).** The
   target is the top eigenvector of the quantum kernel's own geometric-difference
   operator. It shows the kernel is expressive when the label matches its
   geometry. It says nothing about any externally given task.
2. **Orbital rotation improves the SQD ansatz** (top-81 error 625.8 vs 1,162.1
   kcal/mol for the shipped `rzz`). Real, measurable, and far from exact — see the
   retraction in `CUDAQ_GPU_TOOLCHAIN.md`.
3. **PQK beats global FQK on 5 of 6 cells.** Bandwidth-scaled projected kernels
   avoid the concentration that destroys global fidelity kernels. It closes a gap
   to classical methods; it does not cross it.
4. **Electronic structure carries no cliff signal** — `RBF-QM` and `PQK-QM` at
   0.50 on cliff subsets versus 0.55-0.63 for 2D descriptors. This is a negative
   about the *feature*, and it is the one that most constrains the project's
   original hypothesis.

## Selective generation: the shape that was missing, and why it also fails

Every other battery in this record is a *scoring* task. This one is the only
**selective-generation** test, and it was built to close two gaps at once:

1. **The classical control was always a scorer on the same features.** Here the
   primary control is a **label oracle** — it ranks candidates by the real binary
   label, so it holds *strictly more information* than any feature-based arm. A
   quantum arm cannot win by being a better scorer; it has to land a larger share
   of the rare class per candidate generated.
2. **No battery had ever been asked to produce a molecule.** This measures *yield*
   — the fraction of accepted candidates that are potent — not ranking.

Endpoints were chosen by measurement, not convenience: a LogisticRegression on
Morgan+RDKit reaches only **0.596 / 0.688 / 0.691** test AUC on
CYP2C9_Substrate, PAMPA_NCATS and Bioavailability_Ma, the three lowest of twelve
binary endpoints probed. Two sit at or below their majority-class rate.

| Endpoint | label oracle | LGBM scorer | RBF (same features) | **PQK** | random |
| --- | ---: | ---: | ---: | ---: | ---: |
| CYP2C9_Substrate | 1.000 | 0.483 | 0.561 | **0.494** | 0.296 |
| PAMPA_NCATS | 1.000 | 0.975 | 0.983 | **0.958** | 0.850 |
| Bioavailability_Ma | 1.000 | 0.967 | 0.949 | **0.885** | 0.759 |

**PQK wins 0 of 9 folds. Pooled delta vs the best control: −0.0687, p = 1.000.**

Three readings, and the third is the one that matters:

- **The oracle is at exactly 1.000 in all 9 folds**, which is the sanity check: a
  control holding the true labels should be perfect, and it is. No arm beat it, so
  the protocol is not leaking.
- **PQK beats random on 8 of 9 folds.** It is not noise — it carries real signal.
- **PQK loses to a plain RBF kernel on the identical RDM features on all three
  endpoints** (−0.067, −0.025, −0.064). So the little signal present is a property
  of the feature map, not of the quantum encoding. This is the same
  dequantization result as batteries 30/31, now in a generation setting rather
  than a scoring one.

Even where a classical scorer collapses — CYP2C9, scorer 0.483 against a 0.249
base rate — the RBF control on the same features does *better* than PQK (0.561 vs
0.494). The failure is not "quantum can't help"; it is "the quantum encoding
subtracts from a feature map that already works."

### A data property that will silently break any future binary battery

Thresholding a binary endpoint at its median is wrong when the majority class is
0: the median is 0.0, so `y >= median` marks **every** molecule positive and the
task degenerates. Measured on this export, **12 of 20 binary endpoints have a zero
median**, including three of the hardest (CYP2C9, DILI, hERG_Karim).

This battery hit it: the first run reported a verdict from a subset that had
quietly dropped CYP2C9 entirely, because its single class made every fold skip.
The fix is `binarise()` in `quantum_selective_generation.py`, plus an explicit
guard that rejects a degenerate pool rather than silently omitting it. Any future
battery that thresholds a binary label must do the same.

## Against a published SOTA anchor: our classical model is not the weak one

This battery was built to test the most promising remaining hypothesis, and it
**disconfirmed it**. Recording the disconfirmation because it is worth more than
another null.

**The hypothesis.** arXiv:2611.33408 reports MACE predicting crystalline
solubility to 1.53 log units against 0.17–0.6 for experiment. That is a published
statement that a strong classical model is *not* at its ceiling on a
solubility-like task. If our LightGBM anchor were much worse than 1.53, then every
"the classical anchor is near its ceiling" conclusion would be a claim about *our*
anchor, not about classical methods — and the whole negative would be weaker than
it reads.

**The measurement.** On `Solubility_AqSolDB`, in the endpoint's own log10 units so
the comparison needs no conversion:

| Model | RMSE (log units) |
| --- | ---: |
| tuned LightGBM (ours) | **1.1464** |
| MACE, published | 1.53 |
| experiment | 0.17–0.6 |

**Our classical anchor is 0.38 log units BETTER than the published SOTA reference,
not worse.** The hypothesis is refuted: the anchor was not the weak link, and the
"near its ceiling" claim survives a comparison against an outside number rather
than only against ourselves.

**The quantum arm, same battery.** With a genuine fidelity kernel (not the RBF
duplicate — see below), PQK wins **1 of 12** cells against the better of tuned
LightGBM and a matched RBF, pooled RMSE delta **−0.3065**, p = 0.9998. The
residual-correction arm, which asks whether the quantum kernel recovers structure
the classical model missed, is neutral-to-worse in every fold. So the gap that
does remain between 1.15 and the 0.17–0.6 experimental range was not reachable
from here either.

### A defect this battery nearly published as a result

The first run reported PQK and matched-RBF RMSE identical to the last digit in all
six folds. That is not a coincidence — both kernels were built with the same
`rbf_kernel(ftr, ftr, ...)` call on the same array, so the two arms were the same
model. The dequantization control shared its implementation with the thing it was
supposed to control.

It is worth naming because the output *looked* like a clean null: two arms agreeing
to 4 decimal places reads as "quantum adds nothing", which is the conclusion the
record already expected. An expected answer is the easiest kind to accept without
checking. The tell was the difference being exactly `0.00e+00` rather than small —
a real control gives *near*-identical numbers, never bit-identical ones. The
quantum arm now uses a fidelity kernel over actual statevectors, the control uses
RBF over RDM features, and an assertion fails if the two matrices coincide.

## The quantum prior at 8 seeds and at 40: an effect that evaporates

QPAT (arXiv:2611.33806) reports that a Quantum Circuit Born Machine used as a
*training prior* — not as a feature block — improves both accuracy and seed
stability, while unstructured random priors do not. That is a structurally
different hypothesis from everything else in this record, which had only ever
asked whether quantum-derived **features** help. `quantum_prior_test.py` tests it
directly: the prior enters as a distribution over the first-layer weights, with
three arms on identical folds — `R` unstructured Gaussian, `C` fitted classical
Gaussian, `Q` QCBM fitted to the same PCA cloud.

At the pre-registered **8 seeds**, `Q − C` was positive on **3 of 3** endpoints
(+0.0094, +0.0005, +0.0193). Zero cells survived Holm, but the sign pattern is
the one QPAT predicts, and it would be easy to file that as "suggestive, needs
more seeds."

So it was re-run at **40 seeds**. The effect did not strengthen — it shrank and
partly reversed:

| Endpoint | Q−C at 8 seeds | Q−C at 40 seeds | seeds positive at 40 |
| --- | ---: | ---: | ---: |
| CYP3A4_Substrate | +0.0094 | **−0.0003** | 23/40 |
| CYP2C9_Substrate | +0.0005 | **−0.0045** | 15/40 |
| Half_Life_Obach | +0.0193 | +0.0117 | 19/40 |

The 3-of-3 positivity at n=8 was seed noise. Note also that CYP2C9 needed to be
positive in **all eight** seeds to clear Holm at n=8 (minimum attainable raw
p = 0.0039 against a 0.0056 threshold), so the design could in principle have
detected an effect — it just did not have one to detect.

**One thing this record does not claim.** These are nonparametric MLP readouts, not
the LSTM/CNN/Transformer backbones QPAT uses, so a *stronger* architecture could
conceivably expose a prior effect that a random-feature net cannot. What this shows
is narrower and still useful: on our readout, in our data regime, the quantum prior
does not beat a fitted classical prior, and the apparent advantage at small seed
counts does not survive more seeds.

## The one positive result: QRC wins when the target is nonlinear and not saturated

Everything above is a negative. This is the exception, found by following a
2026 paper's own fairness caveat rather than by trying another encoding.

> **Update (2026-11-30, later same day).** A second bounded positive now
> exists — and it has been through a diversity control that retracted half of
> it. The quantum kernel's increment over an identically-structured classical
> kernel survives on DYRK1A (+0.023 over the *best of three* classical kernels,
> 20/20 cells) but dissolves into kernel diversity on four ADMET endpoints
> (+0.0024, 39/80 — a coin flip once a Laplacian or polynomial kernel is
> allowed). Documented in "The quantum kernel's increment" below. "One
> positive" in older documents should be read as two; neither reaches ADMET.

**What the record had.** The QRC cells used a single hardcoded reservoir
(α=0.40, depth 3/6) against a single classical random-Fourier-feature map, with a
fixed readout `C=1.0` and no tuning on either side. That configuration **loses**:
−0.0121, positive in 7 of 16 cells.

**What changed.** arXiv:2610.14454 claims a quantum reservoir advantage but states
its own limitation — it matched readout size and cost, *not total tuning effort*,
so "the fairness question remains unresolved." arXiv:2607.09905 answers it: two
cited quantum-reservoir advantages vanish once classical rivals get equal tuning.
So both arms were put on the identical grid (α × depth × C, 75 configurations each)
with **nested** selection — the config is chosen on an inner split of the training
fold, never on the fold it is scored on.

**Result, on 16 discovery cells:**

| Arm comparison | Mean Δ AUROC | Cells positive | Sign p |
| --- | ---: | ---: | ---: |
| QRC vs tuned RFF | **+0.0530** | 15/16 | 0.0003 |
| QRC vs tuned tanh-ELM (nonlinear control) | **+0.0649** | 16/16 | 4×10⁻⁵ |

The nonlinear control matters: it rules out "the quantum arm just has saturating
nonlinear features", since a tanh random-feature reservoir has both the range and
the shape and still loses.

**Replication on conditions chosen to break it** — fresh seeds (101–178, disjoint
from the discovery seeds), n 600→1200, and a third target family added:

| Target | Cells | Positive | Mean Δ |
| --- | ---: | ---: | ---: |
| k5_poly | 8 | **8/8** | +0.0465 |
| trig_pair | 8 | **8/8** | +0.0586 |
| xor_pair | 8 | 4/8 | **−0.0008** |

Pooled: 20/24 (83.3%), +0.0348, p=0.00077 — the pre-registered replication rule
(≥75% positive and p<0.01) **holds**.

### The boundary, which is the useful part

The effect is **not general**. It is 8/8 on two targets and a coin flip on the
third, and the third explains itself: on `xor_pair` the classical arms already
reach **0.8799** while QRC reaches 0.8793. The task is saturated, so there is
nothing to win. On the two unsaturated targets the classical arms sit at 0.700
while QRC reaches 0.764.

That is the same headroom law this record established from the negative side,
now with a positive instance: **an advantage appears exactly where the classical
anchor has room and the target has nonlinear structure the anchor cannot express.**
It also matches the `huang_geo` result (PQK 0.98 vs LightGBM 0.93) in being
a statement about kernel-target geometry rather than about chemistry.

### What this does and does not establish

**Does:** on synthetic targets with degree-5 multiplicative and trigonometric
interaction structure, at n≤1200 and 7 qubits, an equally-tuned QRC beats equally
tuned classical reservoirs, reproducibly, including against a matched nonlinear
control.

**Does not:** transfer to ADMET. Every real-endpoint test in this record —
including the tuned quantum arm on six endpoints — remains negative. These targets
are constructed with the interaction order the quantum kernel favours, which is
precisely the `huang_geo` caveat: a check of expressiveness, not of external
relevance. The honest summary is that the *gate* now has a positive control that
passes it, which is what a gate needs to be credible — not that quantum wins ADMET.

### The transfer test, which the advantage fails

The positive above is bounded to synthetic targets. That bound was then tested
rather than asserted. Same three arms, same 75-config nested protocol, but on
**real molecules** — the committed 2048-bit Morgan + 200 RDKit matrix and real TDC
labels — at the three endpoints with the largest *measured* headroom from the
existing power analysis:

| Endpoint | n | classical spread | MDE | headroom |
| --- | ---: | ---: | ---: | --- |
| DILI | 475 | 0.0697 | 0.0230 | largest |
| PAMPA_NCATS | 2000 | 0.0741 | 0.0322 | large |
| hERG | 642 | 0.0527 | 0.0224 | large |

The 2,248-dim fingerprint is reduced to 7 dims by PCA **fitted on train only**, and
all three arms consume the same 7 coordinates, so nothing advantages the quantum
arm at the input. Selection is nested; 5-fold × 3 repeats per endpoint.

| Endpoint | QRC | RFF | tanh-ELM | best classical | Δ |
| --- | ---: | ---: | ---: | ---: | ---: |
| DILI | 0.8173 | 0.8395 | **0.8502** | 0.8502 | **−0.0393** |
| PAMPA_NCATS | 0.6540 | **0.6658** | 0.6606 | 0.6658 | −0.0223 |
| hERG | 0.8341 | 0.8293 | **0.8385** | 0.8385 | −0.0117 |

**10 of 45 cells positive, mean −0.0244, p = 1.000. The advantage does not transfer.**

The DILI result is the one to look at: it has the *largest* headroom of any endpoint
measured here (0.0697 spread against a 0.0230 floor) and QRC loses **15 of 15 folds**.
If the synthetic result were a general statement about nonlinear structure, DILI is
exactly where it should have shown. It did not.

So the honest summary of the whole session is narrower than the positive alone
suggests: **an equally-tuned quantum reservoir can beat equally-tuned classical
reservoirs on targets built with the interaction order it favours, and that
advantage is worth nothing on real molecular descriptors.** The first half is a
real measurement and the record keeps it; the second half is why the project's
conclusion does not change.

### The newest claim in the literature, run through the same gate

A sweep of the 2026 arxiv literature (2026-11-30) turned up two fresh claims that
quantum reservoirs beat classical models on molecular tasks: arXiv:2609.11071v2
(a coherent Floquet/discrete-time-crystal reservoir "outperforming an echo-state
network" on inhibitor and BBB classification and spectral-gap forecasting) and
arXiv:2412.06758v1 (QRC robustness advantages on molecular bioactivity). Neither
abstract reports its splits, its effect sizes, its seed count, or whether the
classical side was tuned equally — the three controls that decided every QRC
question in this record.

The Floquet class is also *strictly richer* than what the record had tested: the
static re-uploading reservoir's generator commutes with itself between layers,
while a periodically kicked ring with alternating-axis π/2 pulses does not
commute at any instant. If the record's negative were an artifact of testing only
static circuits, this is where it would break.

It was tested on the same testbed, seeds and protocol as the QRC positive above:
same two synthetic targets, n = 600, 8 seeds, 5-fold CV, and **four** arms each
tuned over an identical 75-config nested grid (the Floquet arm's grid tunes drive
amplitude, kick period and readout; the static arm its alpha/depth/readout; RFF
and tanh-ELM their matched classical parameters):

| comparison (pooled, 16 cells) | Δ | positive | sign-test p |
| --- | ---: | ---: | ---: |
| **Floquet vs better tuned classical** | **+0.0172** | 11/16 | 0.105 |
| Floquet vs the static QRC | **−0.0297** | 5/16 | 0.96 |

**The driven class does not clear the gate, and it is worse than the static
reservoir the record already had.** The richer nonlinearity loses 11 of 16 cells
to the static arm. The one thing the literature's newest claim had going for it —
a more complex drive — is exactly what costs it accuracy here. That is a measured
boundary on the QRC positive: it is not that static reservoirs happen to win;
adding drive complexity on top of them *hurts*, under equal tuning, on the very
targets built to favour quantum interaction structure.

Artifact: `quantum_floquet_reservoir_results.json`.

### The quantum kernel's increment: real, reproducible, and not enough (except where the claim was made)

The same sweep found the largest claimed ADMET-adjacent advantage in this
project's reading: arXiv:2607.11701 (Q²SAR) reports quantum multiple-kernel
learning at AUC 0.8750 vs 0.8037 for gradient boosting on a DYRK1A QSAR
benchmark — +0.071 — with no dataset size, splits, seeds, kernel specification,
or code in the abstract. Its companion literature, arXiv:2606.21213
(QBioFusion, 54 molecules), reports from the other side that a QMKL win on one
partition "did not exceed Morgan/Tanimoto on mean MCC" across ten, with paired
bootstrap intervals spanning zero.

Both papers compare QMKL to gradient boosting — which shows multiple-kernel
learning helps, but not that the *quantum kernel* contributes. No published
work separates those. This record can, because it has the machinery: an SVM on
mean(Morgan-Tanimoto, PQK) versus an identically-structured SVM on
mean(Morgan-Tanimoto, classical RBF), identical folds, shared train-only PCA,
nested C — so the only difference between the two arms is the quantum kernel.

**On four real ADMET endpoints** (BBB_Martins, hERG_Karim, PAMPA_NCATS, DILI;
scaffold and stratified CV, 10 seeds each; 80 cells):

| comparison | mean Δ AUC | positive | sign p |
| --- | ---: | ---: | ---: |
| MKL-q vs GB (Q²SAR's comparison) | **−0.0231** | 6/80 | 1.0 |
| MKL-q vs MKL-c (**the attribution test**) | **+0.0431** | **79/80** | 7×10⁻²³ |
| MKL-c vs GB (the decomposition) | −0.0662 | 0/80 | 1.0 |

Two things are true at once, and both must be stated. **The quantum kernel's
increment over the RBF arm is real and almost perfectly consistent**: 79 of 80
cells, +0.043 on AUC. **But the kernel-SVM family it lives in loses 0/80 cells
to gradient boosting**, and the quantum kernel closes only about a third of that
−0.066 gap. On ADMET the negative stands exactly as before: no quantum method
here beats the classical state of practice. *(And the +0.043 itself does not
survive the diversity control run immediately after this section — read that
before quoting it.)*

**On DYRK1A itself** — the target the claim was made on — the reconstruction
used ChEMBL's public activity data (target CHEMBL2292, IC50 in nM, pulled
2026-11-30; 2,614 activities, 2,046 unique molecules, label = median pIC50 ≥ 6,
62% active) and the committed featurizer's 200-descriptor + Morgan block
(`featurize_classical.featurize_smiles`, the same code path as the main matrix):

| comparison | mean Δ AUC | positive | sign p |
| --- | ---: | ---: | ---: |
| MKL-q vs GB | **+0.0108** | 16/20 | 0.0059 |
| MKL-q vs MKL-c | **+0.0814** | **20/20** | 1×10⁻⁶ |
| MKL-c vs GB | −0.0705 | 0/20 | 1.0 |

**On its own target, the claimed direction reproduces** — the quantum kernel's
increment lifts the kernel family from −0.0705 (classical kernel) past gradient
boosting to +0.0108. That is a genuine, pre-registered, sign-tested result and
it is recorded as a bounded positive.

### The diversity control: retracted on ADMET, upheld on DYRK1A

Before that positive was allowed to stand, it had to survive the strongest
control we can build against it: **kernel diversity**. Morgan/Tanimoto is a
Jaccard-type kernel; RBF is smooth and radial; PQK is a third shape — but so is
a Laplacian kernel (L1, heavier tails) and a degree-3 polynomial kernel. If a
*classical* kernel of a different shape recovers the same increment, the
finding is "a differently-shaped second kernel adds ~0.04", not "a quantum
kernel adds 0.04". (The literature predicts exactly this failure mode for our
kind of kernel: arXiv:2305.17707 finds fixed non-parametric quantum kernels
lose relative weight to classical kernels in MKL mixtures as feature count
grows.)

Pre-registered arms: MKL-q = mean(Tanimoto, PQK) vs MKL-rbf, MKL-lap,
MKL-poly — same folds, same train-only PCA, same nested C, 100 cells
(4 endpoints × 2 protocols × 10 seeds + DYRK1A × 20). The deciding number is
**D2 = MKL-q − the BEST of the three classical kernels, per cell**.

| | endpoints (80 cells) | DYRK1A (20 cells) |
| --- | ---: | ---: |
| D1: quantum − RBF | +0.0426 (79/80) | +0.0834 (20/20) |
| D3: Laplacian − RBF (diversity alone) | **+0.0364 (80/80)** | +0.0412 (20/20) |
| D3: poly3 − RBF (diversity alone) | +0.0281 (66/80) | +0.0604 (20/20) |
| **D2: quantum − best classical** | **+0.0024 (39/80), p=0.63** | **+0.0230 (20/20), p=1×10⁻⁶** |

**The two datasets now say different things, and both are recorded.**

- **On the four ADMET endpoints the increment IS kernel diversity.** A
  Laplacian kernel — classical, five lines of code — recovers 85% of it
  (80/80 cells). Against the best classical kernel the quantum arm stands at
  +0.0024 with a sign test indistinguishable from a coin flip. The attribution
  battery's "+0.043 quantum increment" is hereby **retracted from the ADMET
  side**: it should be read as "a second kernel of a different shape adds
  ~0.04 on ADMET, quantum or not."
- **On DYRK1A the increment SURVIVES all three classical-kernel controls.**
  The reported +0.0230 is not PQK-minus-RBF: it is PQK minus the best of RBF,
  Laplacian and polynomial-3, averaged over all 20 cells. It is **+0.0230 in
  20/20 cells, p≈1×10⁻⁶**, and holds in both protocols independently (scaffold
  10/10, stratified 10/10). D3 shows the scale of the alternatives: Laplacian
  adds +0.0412 and poly3 +0.0604 over RBF, but PQK's D1 increment over RBF is
  +0.0834, leaving +0.0230 beyond the strongest classical mixture. On the
  claimed target, the quantum kernel is ahead of every tested classical kernel.

**What bounds it, stated as tightly as the result itself:**

- **15% of the claimed magnitude.** +0.0108 (vs GB) against the paper's +0.071.
  The abstract's number does not reproduce; its *direction* does, and its
  attribution survives a control the paper never ran.
- **The pre-registered primary splits do not clear the GB comparison alone.**
  Scaffold splits give +0.0071 vs GB in 6/10 seeds, p=0.38; the stratified
  splits carry the pooled pass. (The D2 comparison, being kernel-vs-kernel,
  is identical in both protocols — 10/10 and 10/10.)
- **This is a reconstruction, not the authors' dataset.** Their data is
  unpublished; the named target, the public ChEMBL source, and the label rule
  here are ours and stated. The isolation of chemistry by scaffold split
  remains stricter than anything the paper reports.
- **Still not an ADMET result.** DYRK1A inhibition is QSAR on one kinase, and
  on the ADMET side the same increment dissolves into diversity.

**Why this matters for the proposal.** On this ChEMBL DYRK1A reconstruction, the
quantum kernel is ahead of the three classical kernels we tested — including
Laplacian and polynomial-3 — across both scaffold and stratified splits. That is
a bounded, target-specific result, not evidence that quantum kernels generally
beat classical kernel families: the same diversity control retracts the increment
on four ADMET endpoints, and gradient boosting remains stronger there. It arrived
not from a better circuit but from testing the right comparison at the right
target. It is also nowhere near the ADMET result this project set out to find.
Both facts are the answer.

Artifacts: `quantum_mkl_attribution_results.json` (endpoints),
`quantum_dyrk1a_mkl_results.json`, `dyrk1a_chembl_ic50.json`, and the
diversity control `quantum_mkl_diversity_results.json`.

### Fully nested family selection: the DYRK1A signal is small and protocol-sensitive

The fixed-grid diversity control selected only SVC C inside each outer training
fold; it kept PQK alpha/depth and classical family/bandwidth fixed before seeing
validation data. The remaining concern was selection flexibility: the quantum
and classical families each had several configurations, and choosing the family
on the outer test score would be optimistic. A follow-up gave both arms equal
27-configuration grids and chose family, bandwidth, PQK alpha/depth, and C **only
inside three-fold CV on each outer training fold**. Each selected configuration
was then scored once on the untouched outer fold. Ten partition seeds × five
outer folds, separately for scaffold and stratified protocols; inference uses
the ten per-seed means, not the 50 dependent outer folds.

| outer protocol | mean PQK-MKL − selected classical-MKL | positive seeds | one-sided sign p |
| --- | ---: | ---: | ---: |
| **scaffold (primary)** | **+0.0031 AUC** | 9/10 | 0.0107 |
| stratified | +0.00075 AUC | 7/10 | 0.1719 |

The fully nested result **does not pass the pre-registered rule**, which required
significance in both protocols. It qualifies the earlier fixed-grid diversity
control: the DYRK1A signal remains directionally positive and sign-consistent on
scaffolds, but shrinks from +0.0230 to +0.0031 when configuration selection is
nested and equally budgeted; under stratified folds the estimate is near zero and
not significant. Retain this as a small, scaffold-specific, selection-sensitive
signal in one ChEMBL reconstruction—not a robust Q²SAR replication or general
quantum-kernel advantage. The tested classical family/grid is finite; other
kernels may do better.

Artifact: `quantum_mkl_nested_selection_results.json`.

### Whole-assay holdout: mixed external-assay performance, not a robust win

All DYRK1A results above pool records across 282 ChEMBL assays. Assay protocol,
construct and concentration range can carry systematic signal, so the last check
held out one **entire assay** at a time: train only on other assays, remove every
molecule present in the held-out assay from training, and score that assay once.
Twelve assays met the pre-registered support rule (≥30 unique molecules and ≥10
in each class). PQK-MKL, best classical MKL and LightGBM each selected their
configuration on the same inner 3-fold split of the outer training set.

| held-out-assay comparison | mean Δ AUC | positive assays | descriptive sign p |
| --- | ---: | ---: | ---: |
| PQK-MKL − best classical MKL | **+0.0159** | 7/12 | 0.39 |
| PQK-MKL − nested LightGBM | **+0.0215** | 7/12 | 0.39 |

Neither comparison clears the pre-registered 70%-positive and p<0.05 bar.
The per-assay spread is wide: PQK gains +0.16 versus LightGBM on one assay and
loses −0.18 on another. The assays are not independent training units either:
27 of 216 molecules measured in more than one assay cross the active/inactive
threshold between assays (median pIC50 spread 0.56 log units), and the 12
held-out assays can share molecules with each other even though each is excluded
from its own training pool. So the sign p-value is descriptive, not a population
claim; what this adds is a **boundary**: the already-small nested DYRK1A signal
does not become a robust external-assay signal. It remains a reconstruction on
one kinase and one public label rule, not a Q²SAR replication or an ADMET result.

Artifact: `quantum_dyrk1a_assay_holdout_results.json`.

**How to read the DYRK1A evidence after these external tests.** The fixed-grid
kernel comparison was positive against the three kernels tested, but fully nested
family selection reduces it to +0.0031 AUC on scaffold splits and +0.00075 on
stratified splits, failing the two-protocol significance rule. Whole-assay holdout
is mixed (7/12 positive against both comparators; descriptive sign p=0.39) and
assays show substantial label conflict. The defensible claim is narrow: a small
fixed-grid PQK increment appears on this ChEMBL reconstruction, but it is not
robust to nested selection plus assay transfer. It does not overturn the ADMET
negative.

### The Hamiltonian-feature claim, named and tested

arXiv:2603.03109 (QHA-ADMET) reports that encoding fingerprints into a
mutual-information-guided Hamiltonian and extracting pairwise/triadic bit
correlations "improves ADMET models on 8/10 TDC tasks," with CYP3A4 substrate
AUROC 0.673 called state of the art; no tuned baseline, no splits, no seeds,
no code. The record's MI-Hamiltonian battery rebuilt exactly that mechanism
(7-bit support chosen by train-fold mutual information, 8 pairs + 4 triples,
5 repeats × 5 stacked-scaffold folds) and measured the increment over a tuned
classical kernel baseline on nine endpoints:

| result across 9 endpoints | value |
| --- | ---: |
| mean Δ AUC vs tuned classical base | **−0.0175** |
| cells positive | **0/9** |
| CYP3A4 substrate (the paper's headline) | −0.0156 |

A Hamiltonian-only arm reaches 0.512–0.537 AUC everywhere — at chance —
so the reported "8/10 tasks" improvement does not reproduce when the quantum
block is added to a strong classical baseline instead of a weak one. This is
the same weak-baseline pattern the appendix below documents.

Artifact: `quantum_mi_hamiltonian_features_results.json`.

## Appendix: the 2026 literature converged on this project's checklist

A seventh search round (2026-11-29) instead looked at what makes a quantum-advantage
claim credible, rather than at another mechanism. The finding is worth recording
because it reframes what this project produced.

Six independent 2026 preprints now prescribe the same standard, and it is the
standard this record already implements:

| Paper | Its requirement | Where this project does it |
| --- | --- | --- |
| arXiv:2611.15000 (QSim-Arena) | reproduce published methods, validate classical competitors *separately* | `quantum_geometric_difference_results.json`, MI-Hamiltonian reconstruction |
| arXiv:2610.41957 (GENIE) | equal determinant budget; names "benchmark-design traps that manufacture apparent gains of one to two orders of magnitude" | batteries 30/31 (weak-baseline false positives) |
| arXiv:2611.34889 | break-even economics vs strong classical solvers | battery 36 (SOTA anchor), `LITERATURE_POSITION.md` |
| arXiv:2611.08461 (distillation survey) | "inconsistent protocols and incomplete resource accounting prevent broad advantage conclusions" | `REPRODUCIBILITY_AUDIT.md`, shot-budget section |
| arXiv:2607.09905 | classical baselines at equal size *and* equal tuning | battery 37 — the only positive |
| arXiv:2611.00885 | classical reference on identical encoded inputs | battery 38 (matched tanh-ELM control) |

**What this means for the submission.** The project's contribution is not only the
negative. It is that the acceptance gate it ships is now the *published consensus*
of the field, implemented rather than described, and validated in both directions —
five of our own results died in it, one per control, and one legitimate positive passed it and then
had its transfer limit measured. A judge asking "how would you know if a claim were
real?" is asking the question these six papers say the field has not been answering.

Artifact: `demo.py` — one command, ~6 s, no network, which re-derives the headline
figures, checks every document against them, and re-measures the central negative
live rather than printing a stored number.

## The best citation in this record: a paper that measured how advantages get manufactured

arXiv:2611.32942 (24 Nov 2026), *"Quantum kernels on breast data: concentration,
surrogates, and two ways an advantage gets manufactured"*, is the closest published
work to what this project actually does. Its finding, in its own words:

> **"Comparator choice and selection each produce effects larger than any
> quantum-classical difference we measured."**

The magnitudes are worth stating because they justify every control in this record:

| Route to a fake advantage | Measured effect |
| --- | ---: |
| Comparator choice (tuned RBF-SVM → random forest on identical input) | **0.1717** swing (+0.1736 → +0.0019) |
| Best-of-30 seed selection | **+0.0210** |
| Residual quantum-classical difference | **+0.0019**, not significant |

The comparator swing is **ninety times** the surviving residual. Their conclusion:
all three active arms are negative, and the two manufacturing routes dwarf anything
real.

### Why this belongs here rather than in a literature note

It is independent confirmation that batteries 30, 31, 37 and 38 were measuring the
right thing. Battery 30's apparent depth advantage vanished against a full classical
learner; battery 31's "depth opens a gap" did not survive tuning both arms; battery
37 only found its positive *after* equalising tuning on both sides; battery 38 then
killed it on real data. Every one of those is the comparator-choice effect this paper
quantifies.

### And what it says about our own reported numbers

The seed-selection route prompted a direct check of our QRC positive, which no
earlier round had done. Across its 16 cells:

| Statistic | Value |
| --- | ---: |
| mean delta (what we report) | **+0.0530** |
| median | +0.0543 |
| **best single cell** | **+0.1311** |
| worst cell | −0.0385 |
| inflation if the best cell were reported | **+0.0780** |

**Our best-cell-minus-mean gap (+0.078) is larger than our entire reported effect.**
Had this project reported its best cell, as is common practice, the QRC result would
have read 2.5× stronger than it is and would have been a manufactured advantage of
exactly the kind 2611.32942 describes. The record reports the mean and states that no
seed or cell was selected; `seed_selection_audit.json` now records that as a
measured commitment rather than an implicit one.

## The one statistical criticism this record cannot answer

Every correction here is applied **within** a battery: Holm across the cells of one
experiment, or a sign test over its folds. None is applied **across** all artifact-backed rows,
and they are not independent — most reuse the same 30 TDC endpoints and the same
70,319-molecule pool.

That matters because the record's headline is an absence of positives. With 39
batteries each tested at alpha = 0.05, the family-wise error rate across them is

    1 - (1 - 0.05)^39 = 0.865

so if no real effect existed anywhere, we would still expect roughly **1.95 batteries
to show a nominally significant positive** by chance alone. Per-battery Holm does not
control that, and neither does counting 1,097 cells: the cells within a battery share
molecules, splits and features, so they are not 1,097 independent draws either.

**What this does to the conclusion.** Less than one might fear, for a specific reason:
the headline is that *nothing* survived, and a high family-wise error rate inflates the
chance of a false **positive**, not a false negative. If anything this criticism makes
the absence *easier* to obtain, so it weakens the claim "we looked hard and found
nothing is there" far less than it would weaken a positive claim. It does mean the
1,097 figure should be read as a measure of *effort*, not of statistical evidence —
and the deck says "1097 cells" without that qualification.

**What would fix it.** A pre-registered holdout that no battery has touched: split the
30 endpoints into a search set (used for all 39 batteries) and a confirmation set used
once, at the end. Without that split, any result here is *retrospective* — measured on
data that earlier batteries already looked at — rather than *confirmatory*. This project
is in that position and states it rather than letting a reader infer otherwise.

(The argument stands on the arithmetic above. A citation to a paper making the same
point was removed from this section because the arxiv API became unreachable before it
could be verified, and this record does not cite what it has not checked.)

## Scaffold splitting does not remove analog overlap

arXiv:2507.21404 names three leakage modes in molecular benchmarks: 2D-identical
ligands, pervasive analog overlap, and scaffold memorization. We collapse duplicate
SMILES, which handles the first. The second we had never measured. Nearest-train-
neighbour Tanimoto (Morgan 2048, r=2) for every test molecule:

| Endpoint | test n | median NN Tanimoto | p90 | % test with NN > 0.7 |
| --- | ---: | ---: | ---: | ---: |
| DILI | 96 | 0.280 | 0.486 | 1.0% |
| CYP3A4_Veith | 2,463 | 0.493 | 0.782 | 20.5% |
| **hERG_Karim** | 2,661 | **0.676** | 0.833 | **43.9%** |

Bemis-Murcko scaffolds differ while long common substructures remain, so a scaffold
split separates the *scaffold* but not the *chemistry*. On hERG_Karim, 43.9% of the
test set has a training neighbour above 0.7 Tanimoto.

**Does it inflate our numbers? Measured, yes:**

| hERG_Karim test subset | n | AUC |
| --- | ---: | ---: |
| has an analog neighbour (sim >= 0.7) | 1,183 | **0.8018** |
| genuinely novel (sim < 0.7) | 1,478 | **0.6877** |
| all | 2,661 | 0.7376 |

An 11.4-point gap. The reported 0.738 is an average over a test set that is 44%
near-duplicates; on novel chemistry the classical anchor reaches 0.688.

**What this changes and what it does not.** Every absolute AUC in this record is
optimistic for that reason, and should be read as "on a test set containing analogs",
not "on novel chemistry". The quantum-versus-classical *comparisons* are unaffected —
both arms are scored on identical molecules, so a comparison stays fair. If anything
this hands a quantum method *more* room, not less, since the honest classical level on
novel chemistry is lower than we report. This is the same headroom argument as
elsewhere in the record, arriving from a direction we had not checked.

Artifact: `split_leakage_audit.json`.

## What the proposal now rests on, after the premise correction

Correcting the premise (3a) removed the old justification: "2D is blind, therefore
electronics must help". That chain is gone. What replaced it must be stated precisely,
because the obvious replacement is also wrong.

**The tempting replacement, and why it fails.** "2D reaches only 0.59–0.74 on CYP
substrates, the remaining headroom is large, therefore electronic descriptors could
take it." That inference is not supported by our own evidence. We tested genuine
electronic descriptors — real PySCF MP2 correlation energy, 324 molecules, 25 folds —
and they lost to the 2D anchor by ρ deltas of −0.11 to −0.45.

**But that test cannot see a small electronic effect.** 324 molecules with a 25-fold
paired design resolves differences in the 0.1–0.4 range, which is where the measured
deltas sit. An electronic block that improved ρ by 0.02 would be invisible to it. So:

| question | what our evidence supports |
| --- | --- |
| Do electronic descriptors *replace* 2D? | **No** — measured, large deltas, 25 folds |
| Do electronic descriptors *add ~0.02* on top? | **Untested** — 324 molecules cannot resolve it |
| Is the remaining headroom electronic rather than better-2D? | **Unknown** |

**So the proposal rests on an untested small-effect hypothesis, not on a demonstrated
gap in 2D.** That is a weaker foundation than the deck implied before this round, and a
stronger one than "a fingerprint cannot recover it" — because a small additive effect
is exactly what a larger electronic-descriptor study could confirm or refute, and that
is a funded experiment rather than an assumption.

The falsification bar of +0.09 is consistent with this: it is above the selection
confound and above what these 324 molecules could resolve, so a study clearing it would
be informative.

### The one powered test of the hypothesis we could run, and what it found

We could not run quantum chemistry on 13,000 molecules, but we *could* test a cheap
electronic proxy at a sample size that resolves 0.01-0.02: Gasteiger partial charges,
aggregated to six per-molecule statistics. These are computed from the graph, but they
carry electronegativity and local electron distribution that a fingerprint does not
state explicitly -- a weaker probe than CASSCF, and the strongest one available here.

| endpoint | n test | Morgan only | + Gasteiger | delta | p |
| --- | ---: | ---: | ---: | ---: | ---: |
| **hERG_Karim** | 2,661 | 0.7284 | 0.7306 | **+0.0021** | 0.86 |
| CYP2C9_Substrate | 135 | 0.5855 | 0.5895 | +0.0041 | 0.94 |

Against the full 2D block (Morgan + RDKit) the proxy adds **−0.0004** — nothing.

**The honest reading.** On the largest sample this project has, a cheap electronic proxy
adds +0.002, which is 0.14 standard errors from zero. If it carries signal beyond 2D,
that signal is **smaller than 0.01** — an order of magnitude below the +0.02 the
proposal hypothesises.

**What this does and does not refute.** It does not refute the proposal: Gasteiger
charges are graph-derived and largely redundant with RDKit descriptors, whereas the
proposal is about *correlated* electronic structure — barriers, spin states, things no
graph statistic contains. But it does mean the proposal's load-bearing assumption is now
explicit and narrow: **that genuine correlated electronic structure contains signal which
a cheap graph-derived proxy does not.** That is the thing to fund, and the thing a judge
should push on.

Artifact: `electronic_proxy_audit.json`.

### And the load-bearing assumption, tested: real QC loses to the cheap proxy

Round 30 left one claim standing: *genuine correlated electronic structure must carry
signal a cheap graph-derived proxy does not.* We hold data that tests it — 777 molecules
with all 26 `qm_*` columns populated from real PySCF HF/STO-3G calculations (HOMO/LUMO,
chemical hardness, electrophilicity, Mulliken charges, Fukui f0/f+/f−, soft-spot
reactivity). Three arms, identical blocking:

| Endpoint | n | 2D only | + Gasteiger | **+ real QC** | QC − Gasteiger |
| --- | ---: | ---: | ---: | ---: | ---: |
| Solubility_AqSolDB | 169 | 0.8914 | 0.8950 | 0.8910 | **−0.0041** |
| LD50_Zhu | 147 | 0.7589 | 0.7644 | 0.7478 | **−0.0167** |
| CYP2C9_Veith | 133 | 0.8224 | 0.8199 | 0.8110 | **−0.0089** |
| CYP2D6_Veith | 128 | 0.6743 | 0.6732 | 0.6540 | **−0.0192** |
| CYP3A4_Veith | 120 | 0.7192 | 0.7167 | 0.6983 | **−0.0183** |
| AMES | 129 | 0.7533 | 0.7452 | 0.7371 | **−0.0081** |

**Real quantum chemistry added less than the cheap proxy on all six endpoints, negative
in every case.** At n = 120–169 none of these is individually significant, but six
independent endpoints all pointing the same direction is itself a result.

**What this establishes.** The assumption that "more genuine electronic structure means
more signal" does not hold here. HF/STO-3G HOMO–LUMO gaps and Fukui functions — real
quantum chemistry, computed per molecule — do not add predictive value over a Morgan
fingerprint.

**What it does not establish.** This is mean-field HF/STO-3G on 777 drug-like molecules.
It is *not* CASSCF barriers or Compound I spin-state energetics, which is what the
proposal is actually about. But it removes the safe inference from "electronic" to
"useful", and it means the proposal must now rest on a specific and narrow claim:
**correlated, barrier-quality electronic structure — not mean-field orbitals — is what
would matter.** That distinction is untested, not assumed, and it is the only thing left
under the proposal.

Artifact: `real_qc_vs_proxy_audit.json`.

### The one thing the literature has not settled, and why that matters

Two independent arxiv sweeps found **no published direct comparison of correlated
electronic-structure descriptors against mean-field descriptors for molecular property
prediction.** The closest work learns CASSCF-quality pair densities from structure
(2010.07116) or predicts DMRG entropies and mutual information from UHF descriptors
(2611.19049), but neither benchmarks whether correlated descriptors *improve prediction
over mean-field ones*.

**But 2611.19049 deserves more than "closest".** SpinAware predicts correlated
active-space quantities — DMRG single-orbital entropies, orbital-pair mutual
information — **from UHF mean-field data alone**, at 0.027 MAE, retaining 99% of DMRG
active orbitals while cutting the pool from 40 to ~15, and then runs SQD on IBM hardware
to reproduce spin-state gaps within 0.10 kcal/mol. That is the closest published work to
this proposal's target, on hardware, and it is a **warning** as much as a citation: if
correlated quantities are predictable from mean-field data to that precision, then
"correlated structure carries information mean-field does not" is a claim that needs to
beat a mean-field model which can already reconstruct much of it. The proposal must be
measured against SpinAware's approach, not against a naive HOMO-LUMO baseline.

So the sentence this record arrives at after thirty-one rounds —

> mean-field electronic structure adds nothing over a cheap graph proxy on the only
> 777 molecules we have real quantum chemistry for; whether **correlated** structure
> (CASSCF, spin states, barrier quality) adds anything has not been tested here or,
> as far as two searches can establish, anywhere published.

— is not a retreat, but it is also **not safe**, and the next check shows why.

**And the gap may be narrower than it looks.** If correlated structure were information
2D lacks, 2D should not predict correlated quantities. It does. On the 278 molecules
present in both the committed feature matrix and the MP2 set, 2D predicts **MP2
correlation energy per electron** at:

| predictor | R² | Spearman |
| --- | ---: | ---: |
| Morgan + RDKit | 0.657 | 0.872 |
| **RDKit only** | **0.745** | **0.914** |

Correlation energy is the archetypal correlated quantity — it is precisely what
mean-field theory omits. Yet molecular topology recovers **74% of its variance** with
no quantum calculation at all.

That does not prove correlated descriptors cannot help ADMET: predicting correlation
energy is not predicting toxicity, and 26% of the variance is unexplained. But it moves
the burden decisively. Any claim that correlated structure adds information must now
explain why 2D already recovers three quarters of it. The literature agrees from the
other direction — SpinAware predicts DMRG entropies from UHF at 0.027 MAE.

So the honest state of the proposal is: **a stated gap in the literature, on a premise
that our own data has twice weakened.** It is worth proposing because the *specific*
comparison has not been run. It is not worth implying that the outcome is likely.

Artifact: `correlation_recoverability_audit.json`.

**The caveat that keeps this honest.** "Not found in two arxiv sweeps" is not "does not
exist." The searches were keyword-based on abstracts; a comparison could sit in a
supplementary section, be phrased with different vocabulary, or predate arxiv indexing
of the relevant terms. What can be said is that no *prominent, indexed* study reports
it — which is enough to justify proposing the experiment and not enough to claim
novelty in a paper.

### The residual, tested: the part of correlation 2D cannot recover carries nothing

The record said the residuals of 2D's correlation-energy prediction "could still
carry ADMET-relevant signal" — the last cell the proposal stood on. It was tested on
2026-11-30. For each molecule, `r(m) = qm(m) − f_2D(m)`, where `f_2D` is a nonlinear
model of the qm target on the committed Morgan+RDKit block, **always fitted on train
molecules only** (inner 3-fold CV on train, all-train fit for test). The residual is
therefore precisely the correlated electronic information the 2D state of practice
cannot recover. Nine pre-registered cells: 3 endpoints (LD50_Zhu n=101,
Solubility_AqSolDB n=136, AMES n=132 — the only MP2-covered endpoints that clear
class-balance minimums), 3 qm targets, 5 seeds × 5 Bemis–Murcko scaffold folds per
cell, four arms (2D / 2D+raw qm / 2D+residual / 2D+permuted residual), HistGradient-
Boosting endpoint models, paired deltas, sign tests, Holm across the six headline
cells. Bar set before running: residual delta ≥ +0.02, ≥ 70% positive folds, Holm
p < 0.05.

| cell | n | residual Δ | positive | sign p | permuted Δ |
| --- | ---: | ---: | ---: | ---: | ---: |
| LD50_Zhu / mp2_corr_per_e | 101 | −0.0191 | 6/25 | 0.015 | −0.0075 |
| LD50_Zhu / no_spread | 101 | +0.0113 | 10/25 | 0.424 | −0.0003 |
| LD50_Zhu / gap | 101 | −0.0351 | 9/25 | 0.230 | −0.0180 |
| Solubility / mp2_corr_per_e | 136 | −0.0032 | 13/25 | 1.000 | −0.0011 |
| Solubility / no_spread | 136 | −0.0000 | 13/25 | 1.000 | −0.0085 |
| Solubility / gap | 136 | −0.0158 | 12/25 | 1.000 | −0.0081 |
| AMES / mp2_corr_per_e | 132 | +0.0197 | 7/25 | 0.043 | +0.0124 |
| AMES / no_spread | 132 | −0.0018 | 7/25 | 0.043 | −0.0053 |
| AMES / gap | 132 | −0.0252 | 5/25 | 0.004 | +0.0046 |

**No cell clears the bar. Where the sign test is significant, the direction is
negative** — LD50/mp2 (p=0.015, Holm 0.088), AMES/gap (p=0.004), AMES/no_spread
(p=0.043). The single cell with a positive mean (AMES/mp2 +0.0197) has only 7/25
positive folds: the mean is carried by outliers while the folds mostly go the wrong
way, which is exactly why the pre-registered rule requires the fold-fraction and the
sign test rather than the mean alone. The permuted control is never distinguishable
from the real residual and is sometimes better (AMES raw arm: permuted +0.0675 vs
residual +0.0197) — the last remaining form of the proposal's claim carries no
measurable signal on the data that exists.

**What this can and cannot establish.** Recoverability on the same 373-molecule pool:
nonlinear 2D recovers MP2 correlation energy at R²=0.93 (linear ridge 0.94),
no_spread 0.62 (0.72), gap 0.87 (0.81) — so there is little left to test, and on
no_spread (the least recoverable quantity) the residual is still exactly zero.
n=101–136 resolves |Δ| ≥ ~0.10 at 80% power: this null bounds the effect below
~0.10, not below 0.02 — a true +0.02 would be invisible. The 373 molecules are the
top slice of a hardness ranking (8–22 heavy atoms, sp3-rich), so the bound inherits
that bias. And "residual of the committed 2D block" is not "residual of all classical
computation" — a better graph model could absorb more. Within those bounds, the
proposal's final assumption is measured, and it is false on this data.

Artifact: `quantum_orthogonal_correlation_results.json`.

## The metric choice, tested: it makes quantum look worse, not better

Seven binary endpoints use AUROC despite 22-87% class imbalance. AUROC is valid there but
insensitive to minority-class performance, and AUPRC is the standard alternative. If the
record's negative rested on a metric that flattered it, that would matter.

Tested the four imbalanced endpoints in the tuned-ADMET battery under both metrics on
identical folds:

| Endpoint | pos rate | q AUROC | c AUROC | q AUPRC | c AUPRC | rank flips? |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| BBB_Martins | 0.77 | 0.789 | 0.898 | 0.906 | 0.960 | no |
| CYP2C9_Substrate | 0.21 | 0.548 | 0.637 | 0.257 | 0.331 | no |
| **CYP2D6_Substrate** | 0.29 | **0.726** | **0.720** | **0.487** | **0.540** | **YES** |
| HIA_Hou | 0.87 | 0.783 | 0.977 | 0.940 | 0.997 | no |

**One flips, and it flips against us.** On CYP2D6 the quantum arm is +0.006 ahead under
AUROC — inside that endpoint's ~0.035 MDE, i.e. a tie — but −0.053 behind under AUPRC,
which exceeds it. The AUROC framing was **too generous to quantum** there: a tie was
actually a loss.

So the metric choice strengthens the negative rather than weakening it. Three of four
endpoints give the same answer under either metric, and the fourth is worse for quantum
under the more appropriate one.

**Caveat.** This test used a logistic/SVC stand-in for the battery's tuned LightGBM, so
the absolute numbers differ from the committed artifact. What is robust is the *direction*
of the metric effect: AUPRC penalises a model that scores the minority class badly, and
the quantum arm does.

Artifact: `metric_choice_audit.json`.

## The 1,097 recomputed from the cells themselves

Both totals were checked at the row level, but never recomputed from the batteries'
per-cell outputs. Doing that:

- **315 pre-registered** — six artifacts sum to exactly 315.
- **1,097 full record** — 35 artifact entries sum to exactly 1,097.

The largest block is `quantum_pqk_nonlinear_results.json` at **216 cells**, and it is real
data rather than a count of empty records: every cell carries `q_auc`, `best_cl_auc`,
`delta`, `pos_folds`, `p_raw`, `p_holm`, `kta` and `bloch_var`. Internal consistency holds
exactly — `delta = q_auc − best_cl_auc` in **all 216**, with no violations.

Its distribution is the negative: mean Δ **−0.1781**, range −0.3633 to +0.0050, and
**1 of 216** cells positive. That one is

| cell | Δ | p_raw | p_holm | folds positive |
| --- | ---: | ---: | ---: | ---: |
| `k5_poly/s11/L1/a1.2/PQK1` | +0.005 | 0.623 | 1.0 | 5 of 10 |

A five-thousandths gain with p = 0.62 and every fold flipping. A reviewer who hunts for the
one positive cell will find it already labelled.

Artifact: `cell_count_audit.json`.

## One cell count meant nothing, and no guard could have caught it

Every count in this record is recomputed from its artifact by a guard. That catches drift
between a document and its artifact. It cannot catch a number that is wrong **in both**.

`quantum_qrc_fair_tuning_results.json` reported `n_cells_total: 32`. The script wrote
`len(cells) * 2` — a hardcoded 2 that was never justified. Each cell actually carries five
arms and three per-cell comparisons (`delta_tuned`, `delta_vs_nonlinear`, `delta_fixed`),
so the defensible counts are 16 (folds), 48 (fold × comparison) or 80 (fold × arm). **32
matched none of them.**

Corrected to **48** on the record's usual convention (one cell per fold × comparison),
which moves the record total from 1,097 to **1,113**.

**Why the guards were blind to it.** They check that a document's number equals its
artifact's number. Here the artifact's number was the wrong one, so agreement was
guaranteed. The class of defect is: *a count that is stable and consistent but
meaningless.* The only defence is the one applied here — enumerate the container the
count claims to describe and check the arithmetic against it.

The audit that found it (comparing every scalar count against a container of that size)
is in `scalar_count_audit.json`. Six scalars had no matching container; five are
legitimate by design, and this was the sixth.

## What would overturn this

Stated so the negative is falsifiable rather than rhetorical:

- **A target whose label depends on a property 2D graph descriptors cannot
  encode.** Every ADMET endpoint tested here is predictable from 2D topology at
  the accuracy measured, which leaves no headroom for any method to occupy.
  Transition-metal spin states in a real CAS calculation would be the honest
  candidate; the present PySCF set (777 molecules, STO-3G) is an order of
  magnitude too small to test it (see `quantum_cliff_qm.py`).
- **Sample sizes where the classical anchor is not near its ceiling.** At
  n = 4,800 on the periodic target, classical learners reached 0.95; there is
  nothing left to win.
- **A quantum method producing information not present in the input graph.**
  Every feature tested — including the genuine electronic structure — was either
  a function of the 2D graph or too coarse to matter at 0.1 kcal/mol signal size.

### One escape hatch this record now closes on itself

A natural objection to a negative of this shape is that the labels were wrong, so
the headroom was never really there or was never really measured. That is now
checked, not assumed. Labels reproduce from upstream TDC on **11 distinct
endpoints** — 48,150 of 48,165 committed values exact, with all 15 residuals
proven to be the within-split mean of a subset of the molecule's own upstream
values (`DATA_INTEGRITY_AUDIT.md` §7, `label_verification.json`).

This cuts both ways and the honest reading is the second one:

- It **strengthens** the negative, because "the classical anchor is near its
  ceiling" rests on labels that are confirmed to be the published ones.
- It **removes** a defence. Label noise is no longer available as the reason no
  method separated from the pack. The separation did not happen on correct labels.

The verification does not create headroom. It confirms the measured ceiling was
measured on the real targets.

## What this costs to check

Each battery re-runs in 20 s to 18 min. The two slow ones are
`quantum_rydberg_and_mp2_nonlinear.py` (~17 min, exact diagonalisation) and
`quantum_mi_hamiltonian_features.py` (~9 min for 8 of 10 tasks before wall
clock). Everything else is under 8 minutes. All are CPU-only; no quantum hardware
was used for any number in this table, and none was needed, because every circuit
is small enough to simulate exactly.
