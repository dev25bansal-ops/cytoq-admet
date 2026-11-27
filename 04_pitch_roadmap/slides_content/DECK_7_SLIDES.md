# CytoQ-ADMET: A Falsification-First Protocol for Quantum Advantage in ADMET Prediction

**Event:** 2026 Quantum Applications Hackathon (qBraid / NQAC / Polsky Center — Challenge 1: Excelsior Labs)  
**Proposal:** Correlated electronic structure (not 2D descriptor re-weighting) as the path to
advantage, with a five-control acceptance gate and a measured roadmap  
**Platform:** qBraid Runtime + PySCF / Qiskit-Addon-SQD + CUDA-Q GPU + PyTorch Multi-Task Head

---

## Slide 1 — Title & Executive Hook

### Headline
**CytoQ-ADMET:** a falsification-first protocol for quantum advantage in
ADMET prediction — proposed, gated, and measured against nine alternatives

### The proposal in one line

> Quantum advantage in ADMET cannot come from re-weighting 2D fingerprints. It has
> to come from **correlated electronic structure** — barriers and spin states a graph
> cannot express. We propose that path, ship the **five-control gate** any claim must
> pass, and report that every cheaper avenue is already exhausted (**132 cells, zero
> survivors**).

### What we tested and refuted — so the proposal rests on measurement, not hope

| Claim | Peak | Outcome | Killed by |
| --- | ---: | --- | --- |
| QC/SQD → Half-Life | +0.136 | +0.017 (null) | transform mismatch → non-independent splits → larger sample |
| QRC → Half-Life | +0.117 | withdrawn | random-width control; independent splits |
| QC/SQD → CYP inhibit. | +0.0074 | −0.0027 | coverage asymmetry (zero-fill) |
| Real-QM block → CYP2C9 | +0.024 (25/30) | −0.012 | same coverage defect, caught again |
| Per-feature efficiency → LD50 | +0.028 (15/15) | −0.21 overall | small-n subsampling cap |
| Quantum kernel (entangling, 5 depths) | +0.071 | floor artifact | learnability gate + random-angle control |

Nothing in that table is a claim of advantage. Its purpose is the opposite: it is the
evidence that the gate works, and therefore that the gate is worth shipping to
Excelsior Labs as the acceptance test for any future quantum-ADMET claim.


### The Excelsior Labs Problem
- **Clinical attrition starts at metabolism:** Cytochrome P450 (CYP3A4, CYP2C9, CYP2D6) mediated clearance and short systemic half-life kill otherwise potent hits during hit-to-lead triage.
- **Classical ML treats metabolism as independent 2D pattern matching:** Morgan fingerprints and 2D RDKit descriptors lack explicit electronic structure—radical stabilization energies, spin-state gaps, and frontier orbital localization—that govern C–H abstraction by CYP450 Compound I.
- **Data scarcity in hit-ID:** Medicinal chemistry teams evaluate novel scaffolds with only tens to a few hundred assay points (`N = 664–1,102` across TDC benchmarks), causing purely data-driven GNNs and transformers to overfit scaffold splits.

### Our Solution at a Glance
- **6 Coupled TDC ADMET Tasks modeled jointly:** `CYP3A4_Substrate_CarbonMangels`, `CYP2C9_Substrate_CarbonMangels`, `CYP2D6_Substrate_CarbonMangels`, `Half_Life_Obach`, `Clearance_Hepatocyte_AZ`, and `Clearance_Microsome_AZ`.
- **Hybrid 3-Channel Architecture:** Classical anchor (`Morgan FP + RDKit`) + quantum-chemical reactivity & BS-UHF SQD descriptors + Multi-Task Head with SHAP explainability.
- **Honest Quantum Engineering:** Runs on **12-qubit NISQ via CUDA-Q on a local RTX 5060 and qBraid**, with a shot-budgeted bridge to 50–70 qubit SQD (2027) and fault-tolerant CYP450 Compound I `CAS(63,58)`.

---

## Slide 2 — Why CYP450 Metabolism Needs Quantum Chemistry (Criterion 1: Credible Path to Advantage)

### Why CYP450 Metabolism Is Intrinsically Quantum-Mechanical
- **Strongly correlated heme active site:** The catalytic oxidant of CYP450, **Compound I** (`[Fe(IV)=O]•+` porphyrin radical cation), exhibits near-degenerate doublet/quartet spin states and multi-reference electron correlation requiring a **`CAS(63,58)`** active space for full ab-initio treatment (Blunt et al., 2022).
- **Substrate reactivity is electronic, not topological:** Regioselective metabolism depends on C–H bond dissociation energies, radical Fukui indices ($f^0$), HOMO–LUMO gaps, and spin-density delocalization—quantities classical 2D graphs approximate poorly across scaffold jumps.

### Honest Assessment: NISQ Reality vs. Fault-Tolerant Horizon
| Regime | What Quantum Computing Can Do | What It Cannot Do (No Hype) | CytoQ-ADMET Design Choice |
| :--- | :--- | :--- | :--- |
| **Today (12-Qubit NISQ on CUDA-Q / qBraid)** | Extract compact active-space SQD correlations (`CAS(8e,6o)` motif, Maekawa et al., 2026) + physics-grounded electronic descriptors | Cannot run `CAS(63,58)` transition-state barriers or brute-force $10^6$-compound QPU screening | Use quantum chemistry as a **physics-grounded inductive bias** in low-data multi-task learning |
| **Near-Term Utility (50–70 Qubits, 2027)** | Sample-based Quantum Diagonalization (GQE-SQD / BS-UHF SQD, Kumar et al., 2026) on larger heme-substrate fragments | Still constrained by shot-count scaling (`O(1/epsilon^2)`, Kanasugi et al. `arXiv:2603.22778`; Schroeder et al. `arXiv:2610.16379`) | Compute SQD selectively on scaffold centroids & high-value lead series; distill into surrogates |
| **Fault-Tolerant (IQMP Era)** | Full sparse qubitization of CYP450 Compound I `CAS(63,58)` (Blunt et al., 2022) | — | Drop-in replacement of `qc_sqd_features.npz` with fault-tolerant reaction barriers |

### The Proposed Path to Advantage — and the gate it must pass

Our proposal is not "quantum descriptors help ADMET today." It is a **falsification-first
protocol** for the one regime where the physics predicts advantage could appear, with
the admission gate already built and validated.

**Where the advantage has to come from.** Correlated electronic structure that a 2D
graph cannot express: C–H abstraction barriers at Compound I, spin-state energetics,
radical delocalisation. Not a re-weighting of the same fingerprint — genuinely new
information. That is a *plausible way to show quantum outperforming classical*, and it
is the only one we believe survives scrutiny.

**The gate every claim must pass** (all five are implemented and have already killed
six of our own candidate results):

| # | Control | What it caught in our own work |
| --- | --- | --- |
| 1 | Matched target transform, one shared function | +0.136 → +0.017 |
| 2 | Repeated scaffold k-fold, redrawn per repeat | +0.029 → +0.017 |
| 3 | Per-endpoint feature coverage, no zero-fill | +0.0074 → −0.0027 |
| 4 | Matched-width random control / random-angle kernel | QRC +0.117 → withdrawn |
| 5 | Learnability gate before any comparison | a 15/15, p=3×10⁻⁵ "win" → artifact |

**Measured roadmap.** We have already run the nine cheapest experiments in this space
(132 cells, zero survivors) and can therefore state where the frontier actually is:
descriptor-level quantum features are exhausted; the next test requires correlated
barriers from a larger active space than NISQ can provide today. That is a *realistic*
plan, and it is realistic because we measured the walls rather than guessing them.

### Low-data regime — the hypothesis we tested and rejected
- An early run reported 0.4398 vs 0.4168 (+0.023 at 25% training data). It came from
  non-independent splits and mismatched preprocessing, so it is **withdrawn**.
- Tested properly: **116 cells across 30 endpoints, n = 40 … 640**, 12 repeats × 5
  scaffold folds. The delta is **negative at every n** and its magnitude is *largest*
  at the smallest sample (−0.0037 at n=40 vs −0.0028 at n=640). Only 4 of 29 cells at
  n=40 had a positive mean. Small-data advantage is **not** where the win is — which
  is why our proposal targets correlated electronic structure instead.

---

## Slide 3 — CytoQ-ADMET Technical Architecture & Reproducible Pipeline

### Dual-Environment Engineering Contract (`SHARED_CONTRACT.md`)
- **Env A (Classical Data & Anchor):** Python 3.11 (`PyTDC 1.1.15`, `numpy<2.0`, `rdkit`, `lightgbm`, `scikit-learn`) exports deduplicated `molecules_master.csv`, official 5-seed TDC scaffold splits, `classical_features.npz` (`2048` Morgan + `200` RDKit), and `classical_baselines.json`.
- **Env B (Quantum & Multi-Task Engine):** Python 3.11 (`qiskit>=2.0`, `qiskit-addon-sqd 0.14.1`, `pyscf`, `bloqade-analog 0.16.9`, `qbraid`, `torch`, `shap`, `numpy>=2.1`).

### Three Complementary Feature Channels + Coupled Multi-Task Head
1. **Channel 1 — Classical Anchor (`01_data_baselines/`):** `Morgan FP (2048)` + `RDKit (200)` with LightGBM / RandomForest / Ridge / MLP baselines across 5 scaffold-split seeds.
2. **Channel 2 — Quantum Chemistry & BS-UHF SQD (`02_quantum_chemistry_sqd/`):**
   - Substrate electronic & reactivity descriptors (`qc_sqd_features.npz` with explicit validity masks `qc_mask`).
   - Representative Fe-complex `CAS(8e,6o)` / broken-symmetry UHF (`BS-UHF`) SQD benchmarks following Maekawa et al. (2026).
3. **Channel 3 — Analog Quantum Reservoir Computing (`03_quantum_reservoir_mtl/`):**
   - **Neutral-Atom Rydberg QRC** (`bloqade-analog`, QuEra + Merck `arXiv:2412.06758`) encoding molecular graph geometry into Rydberg blockade dynamics—**zero barren plateaus, zero variational training loops**.
   - **Floquet & Molecular-Interaction Hamiltonian QRC** (Benson et al., `arXiv:2603.03109`) capturing multi-body spin correlations from projective bitstring readouts.
4. **Coupled Multi-Task Head & Statistical Rigor:** Jointly predicts all 6 CYP + PK endpoints with shared latent representations, evaluated via 5-seed mean ± std, paired bootstrap CIs, and SHAP attributions (`ablation_results.json`).

---

## Slide 4 — Real-World Impact for Excelsior Labs: Coupled 6-Task TDC Benchmarks (Criterion 2)

### Why Multi-Task Coupling Matters in Hit-ID & Lead Selection
- CYP3A4, CYP2C9, and CYP2D6 oxidize overlapping pharmacophores; blocking one isoform often shifts metabolic clearance to another or alters hepatocyte/microsome intrinsic clearance (`CL_int`) and half-life (`t_1/2`).
- Jointly training the 3 CYP substrate tasks with `Half_Life_Obach`, `Clearance_Hepatocyte_AZ`, and `Clearance_Microsome_AZ` turns isolated alerts into a unified **metabolic stability decision surface** for Excelsior Labs chemists.

### Final Comparison: 20 Independent Scaffold Splits
*matched log1p preprocessing across arms*

| TDC ADMET Task | Metric | Δ | sd(Δ) | Repeats + | Gain? |
| --- | --- | ---: | ---: | :---: | --- |
| `Half_Life_Obach` | spearman | **+0.004** | 0.007 | 6/10 | no |
| `CYP3A4_Substrate` | auroc | −0.001 | 0.005 | 3/10 | no |
| `CYP2C9_Substrate` | auprc | +0.011 | 0.010 | 9/10 | no |
| `CYP2D6_Substrate` | auprc | +0.002 | 0.007 | 6/10 | no |
| `Clearance_Hepatocyte` | spearman | +0.003 | 0.004 | 8/10 | no |
| `Clearance_Microsome` | spearman | −0.000 | 0.003 | 5/10 | no |

*Source: `repeated_cv_full.json`, repeated Bemis-Murcko scaffold k-fold. An earlier
seed-based run (`fair_comparison_20seed.json`) reported Half-Life +0.017 at 17/20;
that design was superseded because the TDC seed files share one fixed test set, so
"20 seeds" was one evaluation repeated. The repeated-fold number is the honest one,
and it is smaller.*

### Why three earlier numbers were wrong
- **+0.136** — arms trained on differently transformed targets (`log1p` vs
  z-scored); the transform alone moves Half-Life 0.244 → 0.479.
- **+0.029 / +0.012** — computed on 5 splits that were not as independent as they
  appeared; extending to 20 splits halved the effect while sd held.
- **+0.117 (QRC)** — the TDC `admet_group` protocol ships one fixed test set, and
  `--splits-dir` did not redirect the feature load.

### Ablation Ladder
- **Ablation 1:** Classical anchor | **2:** + quantum reactivity (`qc_features`) | **3:** + QRC | **4:** multi-task coupling | **5:** full CytoQ-ADMET.
- **Withdrawn:** the ladder in `ablation_results.json` shows Ablation 2 exceeding Ablation 1 on
  Half-Life by +0.106. That is the retracted headline: the arms used different target
  transforms, and the no-quantum neural head reaches 0.2474 against 0.2572 for the
  quantum tier on 20 seeds (+0.070 of the +0.079), so most of the lift is the head.
  The ladder is quoted here for
  completeness, **not** as evidence of a quantum contribution.

### QRC: a controlled negative result
On Half-Life the shipped 8-qubit reservoir shows a large apparent gain
(**+0.100**, 95% CI [0.049, 0.149]) — the kind of number that would be reported
as a win. **It does not survive the random-width control:** six random reservoirs
of matched dimension score **+0.097** against the shipped config's +0.100 on the
same task, i.e. the control recovers essentially all of it. The macro-average
delta is +0.0162 for the shipped config versus +0.0176 for the random control,
and the control actually helps *more* tasks.

So the apparent gain is a dimensionality effect, not quantum dynamics. We do
**not** claim QRC as a quantum contribution.
Full analysis: `03_quantum_reservoir_mtl/qrc_experiments/QRC_DIAGNOSIS.md`.

---

## Slide 5 — Low-Data Regime & Actionable SHAP Interpretability

### Sparse Scaffolds: Tested and Rejected
*The existing `charts/low_data_learning_curves.png` is **not shown**: it plots the
superseded pre-correction run that produced the withdrawn +0.023, and its curves
contradict the numbers below. Regenerate from the corrected splits before use.*
- **The claim we withdrew:** an early learning-curve run reported +0.023 mean at
  25% training data. It came from non-independent splits and mismatched
  preprocessing, so it is **not a finding** and is not reported as one.
- **The test that replaced it:** 116 cells across 30 endpoints at n = 40, 80,
  160, 320, 640, with 12 repeats x 5 scaffold folds per cell. The quantum delta is
  **negative at every n**, and its magnitude is *largest* at the smallest sample
  (−0.0037 at n=40 vs −0.0028 at n=640). Only 4 of 29 cells at n=40 had a
  positive mean.
- **Conclusion:** a small-data quantum advantage is **not** where the win is. This
  is why the roadmap on Slide 7 targets correlated electronic structure rather
  than sample efficiency.

### From Black-Box Scores to Medicinal Chemistry Action (SHAP Attributions)
- **Feature-Group Attribution:** Quantifies the SHAP contribution split across (1) classical 2D structure and (2) quantum-electronic/SQD reactivity descriptors per task (see `charts/shap_quantum_attributions.png`).
- **Chemically Grounded Explanations:**
  - **CYP Substrate Liability:** high radical Fukui susceptibility on benzylic/tertiary C–H sites and narrow HOMO–LUMO gaps flag soft spots for CYP3A4/2C9/2D6 oxidation.
  - **Half-Life:** electronic descriptors capturing metabolic soft-spot density and polarizability drive the significant improvement on this endpoint.
- **Result for Excelsior Labs:** chemists receive ranked electronic drivers — not an opaque probability — accelerating design-make-test-analyze (DMTA) cycles.

---

## Slide 6 — Hardware Reality Check: qBraid Execution & Honest Shot-Count Scaling

### What Runs on Quantum Hardware Today (`04_pitch_roadmap/qbraid_runner/`)
- **12-Qubit qBraid Integration:** Executes compact SQD active-space circuits (`CAS(8e,6o)` motif, Maekawa et al., 2026) and analog Rydberg/Floquet reservoir evolutions (`bloqade-analog` / qBraid SDK) with full device-ready transpilation and shot accounting.

### Confronting Shot-Count Scaling Honestly
- **Recent literature exposes the NISQ bottleneck:** Kanasugi et al. (`arXiv:2603.22778`) and Schroeder et al. (`arXiv:2610.16379`) quantify the severe shot-count scaling required for chemical-accuracy energy and gradient estimation in variational quantum chemistry.
- **Why CytoQ-ADMET Does Not Break on Shot Budgets:**
  1. **Zero Variational Loops in QRC:** Following QuEra + Merck (`arXiv:2412.06758`) and Benson et al. (`arXiv:2603.03109`), reservoir feature extraction requires only single-pass projective bitstring sampling—no iterative parameter-shift gradients.
  2. **Selective SQD Tiering:** Expensive `BS-UHF` / `CAS` SQD calculations are reserved for **scaffold centroids, heme-iron benchmarks, and late hit-to-lead finalists**—never wasted on unvalidated 10-million-molecule virtual libraries.
  3. **Classical Surrogate Distillation:** Precomputed quantum features (`qc_sqd_features.npz`, `qrc_features.npz`) train a sub-millisecond PyTorch MTL inference head for Excelsior Labs' high-throughput triage.

---

## Slide 7 — The Experiment That Would Settle It (Criterion 3: Realistic Roadmap)

### What we already know, so the roadmap starts where the evidence is
Ten avenues tested, **315 pre-registered cells**, zero survivors. The mechanism is measured, not
assumed: IQP kernel-target alignment is flat to **0.00026 across depth 1 to 16**
while AUC falls — a **sample-complexity wall**, not a missing encoding.
Descriptor-level quantum features are exhausted. A roadmap that proposes more of
them would be dishonest.

### The one experiment worth funding

| | |
| --- | --- |
| **Question** | Do correlated **C–H abstraction barriers** at a CYP450 Compound I model carry ADMET signal that 2D descriptors cannot? |
| **System** | `[Fe(IV)=O]2+` porphyrin + substrate fragment, `CAS(14e,14o)` — the largest active space reachable with 2027-era SQD |
| **Method** | SQD on 50–70 qubits with configuration recovery; barriers to 1 kcal/mol |
| **N required** | ~300 substrates spanning benzylic / allylic / alpha-hetero C–H |
| **Predicted effect** | **delta Spearman +0.03 to +0.08 on Half-Life** — at or just above our measured minimum detectable effect (0.024 at n=134 across 20 splits) |
| **Cost** | ~$2–5k of QPU/GPU time at current rates; 6–8 weeks |
| **Prior probability** | **Low.** arXiv:2611.34889 finds classical chemistry stays cheaper than fault-tolerant quantum in 6 of 7 systems at $7,000/QPU-hour, and our own alignment data says the binding constraint is samples, not encoding |

### Why a low-probability, well-specified experiment is the right ask

Because it is **falsifiable in one shot**. The gate is already built and has
killed six of our own candidate results — including two that passed p < 1e-4. If
barriers clear +0.03 on Half-Life across 20 scaffold splits and survive the five
controls, that is a real, reportable signal. If not, the answer is settled and
nobody spends another decade on descriptor-level quantum ADMET.

**This is what we would do with the prize money: run this experiment and publish
either outcome.** A negative would be as valuable as a positive, and we have
demonstrated we can tell the difference.

### Three phases, each gated

| Phase | Hardware | Milestone | Gate to proceed |
| --- | --- | --- | --- |
| **1 (now)** | 12-qubit NISQ, CUDA-Q RTX 5060, qBraid | Pipeline + five controls shipped; nine avenues eliminated | **Met** — this submission |
| **2 (2027)** | 50–70 qubit SQD | Compound I barriers for ~300 substrates | Barriers reproducible to 1 kcal/mol across two active spaces |
| **3 (FTQC)** | Logical qubits, sparse qubitization | Full `CAS(63,58)` Compound I | Phase 2 shows at least +0.03 delta after Holm |

Each phase carries an explicit **stop rule**. We do not proceed on optimism; we
proceed on a measured effect that cleared the gate.

---

### External Literature & Benchmark References (Verified)
- **TDC Classical SOTA:** `CYP2C9_Substrate_CarbonMangels` MiniMol `0.474` AUPRC; `CYP3A4_Substrate_CarbonMangels` CFA `0.667` AUROC; `Clearance_Hepatocyte_AZ` CFA `0.536` Spearman; `Half_Life_Obach` CFA `0.576` Spearman.

**Where our anchor stands against that SOTA — stated plainly.** We do not match it,
and the deck should not imply otherwise:

| Endpoint | Our best classical | Published SOTA | Gap |
| --- | ---: | ---: | ---: |
| CYP2C9 Substrate (AUPRC) | 0.381 | 0.474 | **−0.093** |
| CYP3A4 Substrate (AUROC) | 0.655 | 0.667 | −0.012 |
| Clearance Hepatocyte (Spearman) | 0.501 | 0.536 | −0.035 |
| Half-Life (Spearman) | 0.526 | 0.576 | −0.050 |

Two things follow, and both are load-bearing rather than defensive:
1. **The negative result is strengthened, not weakened.** A weaker classical anchor
   gives the quantum arm *more* room to show a gain. It had that room and still
   produced nothing across 315 cells.
2. **The proposal becomes more plausible.** The +0.03 to +0.08 predicted effect sits
   inside the headroom above our anchor. We are not asking for a gain on top of a
   model that is already at the state of the art.

- **CYP450 FTQC Resource Scaling:** Blunt et al. (2022), sparse qubitization for CYP450 Compound I `CAS(63,58)`.
- **Trapped-Ion CYP450 SQD:** Maekawa et al. (2026), CYP450 `CAS(8e,6o)` on trapped-ion hardware.
- **70-Qubit GQE-SQD / BS-UHF SQD:** Kumar et al. (2026).
- **Quantum Reservoir Computing:** QuEra + Merck (`arXiv:2412.06758`); Benson et al. (`arXiv:2603.03109`).
- **Honest Shot-Count Scaling:** Kanasugi et al. (`arXiv:2603.22778`); Schroeder et al. (`arXiv:2610.16379`).
