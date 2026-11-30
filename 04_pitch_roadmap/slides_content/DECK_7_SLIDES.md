# CytoQ-ADMET: A Falsification-First Protocol for Quantum Advantage in ADMET Prediction

**Event:** 2026 Quantum Applications Hackathon (qBraid / NQAC / Polsky Center — Challenge 1: Excelsior Labs)  
**Proposal:** Correlated electronic structure, gated by five controls, with a measured roadmap  
**Platform:** qBraid Runtime + PySCF / Qiskit-Addon-SQD + CUDA-Q GPU + PyTorch Multi-Task Head

---

## Slide 1 — Title & Executive Hook

### Headline
**CytoQ-ADMET:** a falsification-first protocol for quantum advantage in
ADMET prediction — proposed, gated, measured against ten alternatives

### The proposal in one line

> Quantum advantage in ADMET cannot come from re-weighting 2D fingerprints. It has
> to come from **correlated electronic structure** — barriers and spin states a graph
> cannot express. We propose that path, ship the **five-control gate** any claim must pass, and
> report **1370 cells** plus two bounded results: synthetic QRC that fails transfer,
> and a DYRK1A QSAR increment that does not survive fully nested selection across
> both protocols.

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

### This negative is not ours alone

Three independent 2025–2026 papers report the same **0.03–0.06 gap** across
fine-tuned, topology-aligned and projected-kernel architectures that share no
method, and where quantum does win it is against the **wrong baseline**:
contrastive pretraining beats a same-loss classical network in 3 of 4 benchmarks
(+0.137 max) but beats **LightGBM in 0 of 4**.

The map is also classically reproducible. Re-uploading expectation values are
trigonometric polynomials ([arXiv:2610.00841](https://arxiv.org/abs/2610.00841)),
so a 181-term Fourier basis should span them: it **matches** `PQK12` on one
target (0.688 vs 0.701) and **beats** it on the other (0.709 vs 0.597). Full
classical learners go further still — **LightGBM 0.754 and 0.899** against the
circuit's 0.701 and 0.597.
Detail: `LITERATURE_POSITION.md`.


## Slide 2 — The Proposed Path to Advantage (Criterion 1)

### What we propose
**We propose to predict metabolic liability from correlated electronic structure.** CYP450 oxidation runs through **Compound I**
(`[Fe(IV)=O]•+`), whose near-degenerate spin states need `CAS(63,58)` (Blunt et al.,
2022).

**A correction to our framing.** We wrote a fingerprint "cannot recover it". Too
strong: Morgan alone reaches **0.5855 / 0.6148 / 0.7368 AUROC** on CYP2C9 / 3A4 / 2D6 —
**2D is insufficient, not blind.**

**What we can rule out.** Real electronic descriptors lost twice: PySCF MP2 on 324
molecules by ρ −0.11 to −0.45; 26 quantum-chemical columns on 777 molecules added **less
than a cheap Gasteiger proxy on all six** (−0.004 to −0.019). And
2D predicts MP2 **correlation energy** — what mean-field theory omits — at **R² 0.745 /
ρ 0.914** (n = 278). Correlated information is largely *in* the graph. So the proposal
asks a narrower question: does barrier-quality structure add what topology cannot?

**Falsification bar: +0.09 AUROC on the 9 of 14 endpoints with headroom** — the
**+0.078** selection confound plus margin, a *threshold not a forecast*; nothing measured
reaches it.

### The five controls every claim must pass
Killed five of our own results, one per row.

| # | Control | Caught |
| --- | --- | --- |
| 1 | One shared target transform | +0.136 → +0.017 |
| 2 | Repeated scaffold k-fold | +0.029 → +0.017 |
| 3 | Coverage, no zero-fill | +0.0074 → −0.0027 |
| 4 | Matched-width random control | QRC +0.117 → withdrawn |
| 5 | Learnability gate | 15/15 → artifact |

**A sixth check: tune the quantum arm as hard as the classical.** Batteries used one
fixed config (α=0.35, depth 3), never swept; sweeping 75 gains **+0.036** and **+0.170**,
each fold picking differently. Tuned, it reaches 0.58–0.87 on six ADMET endpoints and
loses all six — changing the gap's size, not its existence.

### What this does *not* cover
A handful of qubits, so **nothing about fault-tolerant Compound I** (Slide 7); its one
electronic-structure null excludes only a *large* coupling.

**Measured basis:** 315 pre-registered cells, zero ADMET survivors across 46 artifact-backed rows and
1370 cells — effort, not independent evidence (within-battery corrections). **Two bounded results, neither an ADMET advantage:** an equally tuned 7-qubit reservoir beats classical reservoirs on synthetic targets (8/8 on two); on a ChEMBL DYRK1A reconstruction, fixed-grid PQK beats Laplacian/poly3/RBF by +0.023 AUC, but fully nested selection shrinks this to +0.0031 (scaffold, 9/10, p=0.011) and +0.00075 (stratified, 7/10, p=0.172); a 12-assay holdout is positive on only 7/12. On four ADMET endpoints, the earlier +0.043-vs-RBF increment is kernel diversity: quantum minus best classical +0.0024 (39/80, p=0.63).

---

## Slide 3 — CytoQ-ADMET Technical Architecture & Reproducible Pipeline

### Dual-Environment Engineering Contract (`SHARED_CONTRACT.md`)
- **Env A (Classical Data & Anchor):** Python 3.11 (`PyTDC 1.1.15`, `numpy<2.0`, `rdkit`, `lightgbm`, `scikit-learn`) exports deduplicated `molecules_master.csv`, official 5-seed TDC scaffold splits, `classical_features.npz` (`2048` Morgan + `200` RDKit), and `classical_baselines.json`.
- **Env B (Quantum & Multi-Task Engine):** Python 3.11 (`qiskit>=2.0`, `qiskit-addon-sqd 0.14.1`, `pyscf`, `bloqade-analog 0.16.9`, `qbraid`, `torch`, `shap`, `numpy>=2.1`).

### Three Complementary Feature Channels + Coupled Multi-Task Head
1. **Channel 1 — Classical Anchor (`01_data_baselines/`):** `Morgan FP (2048)` + `RDKit (200)` with LightGBM / RandomForest / Ridge / MLP baselines across 5 scaffold-split seeds.
2. **Channel 2 — Quantum Chemistry & BS-UHF SQD (`02_quantum_chemistry_sqd/`):**
   - Substrate reactivity block (`qc_sqd_features_all.npz`): its 26 `qm_*` columns
     are empty — audited, see `QC_BLOCK_AUDIT.md`. The genuine PySCF subgroup is
     the separate 777-molecule artifact used by the M2 arm.
   - Representative Fe-complex `CAS(8e,6o)` / broken-symmetry UHF (`BS-UHF`) SQD benchmarks following Maekawa et al. (2026).
3. **Channel 3 — Analog Quantum Reservoir Computing (`03_quantum_reservoir_mtl/`):**
   - **Neutral-Atom Rydberg QRC** (`bloqade-analog`, QuEra + Merck `arXiv:2412.06758`) encoding molecular graph geometry into Rydberg blockade dynamics—**zero barren plateaus, zero variational training loops**.
   - **Floquet & Molecular-Interaction Hamiltonian QRC:** follow-up of the MI-guided
     Hamiltonian construction from Benson et al. (`arXiv:2603.03109`); we **reconstructed
     and tested that paper's method directly** and it did not reproduce on our splits
     (Slide 6, "The one published claim we could replicate"). It is cited as the
     published baseline our reconstruction is measured against, not as evidence.
4. **Coupled Multi-Task Head & Statistical Rigor:** Jointly predicts all 6 CYP + PK
   endpoints with shared latent representations, evaluated via mean ± std across
   scaffold splits, paired bootstrap CIs, and SHAP attributions.

### Two study scales
`artifacts/` = **2,477 molecules** (ablation ladder, SHAP, QRC);
`artifacts_full/` = **70,319** (preflight gate, all 315 pursuit cells, each fit on
≤800 molecules). The small set is a strict subset.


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

### The ablation ladder — quoted, not claimed
Ablation 1 anchor → 2 +QC/SQD → 3 +QRC → 4 multi-task → 5 full.
The ladder shows Ablation 2 exceeding 1 on Half-Life by +0.106, but that is the
**retracted** headline: on 20 seeds the no-quantum neural head alone reaches 0.2474
against the quantum tier's 0.2572 (+0.070 of +0.079). Most of the lift is the head.

---

## Slide 5 — Low-Data Regime & Actionable SHAP Interpretability

### Sparse Scaffolds: Tested and Rejected
*The existing `charts/low_data_learning_curves.png` is **not shown**: it plots the
superseded pre-correction run that produced the withdrawn +0.023, and its curves
contradict the numbers below. Regenerate from the corrected splits before use.*
- **The claim we withdrew:** an early learning-curve run reported +0.023 mean at
  25% training data. It came from non-independent splits and mismatched
  preprocessing, so it is **not a finding** and is not reported as one.
- **The test that replaced it:** 116 cells across 29 endpoints at n = 40, 80,
  160, 320, 640, with 12 repeats x 5 scaffold folds per cell. The quantum delta is
  **negative at every n**, and its magnitude is *largest* at the smallest sample
  (−0.0037 at n=40 vs −0.0028 at n=640). Only 4 of 29 cells at n=40 had a
  positive mean.
- **Conclusion:** a small-data quantum advantage is **not** where the win is. This
  is why the roadmap on Slide 7 targets correlated electronic structure rather
  than sample efficiency.

### From Black-Box Scores to Medicinal Chemistry Action (SHAP Attributions)
- **Feature-group attribution** (`charts/shap_quantum_attributions.png`): classical 2D
  carries **62.6%** of SHAP importance on CYP substrates and **66.4%** on PK/clearance;
  QC/SQD **8.6%** / **5.5%**; QRC **28.9%** / **28.1%**. Note the 26 `qm_*` columns are
  empty in the large artifacts (`QC_BLOCK_AUDIT.md`), so this split is 2D-vs-2D-proxy.
- **An earlier draft said electronic descriptors "drive the improvement"** on Half-Life.
  The chart beneath that claim contradicted it, and so did the split above. Corrected
  here rather than deleted.
- **Result for Excelsior Labs:** ranked drivers with the split stated — most of the
  signal is 2D, the electronic share small but non-zero.

---

## Slide 6 — Hardware Reality Check: qBraid Execution & Honest Shot-Count Scaling

### What Runs on Quantum Hardware Today (`04_pitch_roadmap/qbraid_runner/`)
- **12-Qubit qBraid Integration:** Executes compact SQD active-space circuits (`CAS(8e,6o)` motif, Maekawa et al., 2026) and analog Rydberg/Floquet reservoir evolutions (`bloqade-analog` / qBraid SDK) with full device-ready transpilation and shot accounting.

### Confronting Shot-Count Scaling Honestly
- **Recent literature exposes the NISQ bottleneck:** Kanasugi et al. (`arXiv:2603.22778`) and Schroeder et al. (`arXiv:2610.16379`) quantify the severe shot-count scaling required for chemical-accuracy energy and gradient estimation in variational quantum chemistry.
- **Why CytoQ-ADMET Does Not Break on Shot Budgets:**
  1. **Zero Variational Loops in QRC:** Following QuEra + Merck (`arXiv:2412.06758`), reservoir feature extraction requires only single-pass projective bitstring sampling—no iterative parameter-shift gradients. The MI-Hamiltonian variant from Benson et al. (`arXiv:2603.03109`) was reconstructed and measured here; see Slide 6.
  2. **Selective SQD Tiering:** Expensive `BS-UHF` / `CAS` SQD calculations are reserved for **scaffold centroids, heme-iron benchmarks, and late hit-to-lead finalists**—never wasted on unvalidated 10-million-molecule virtual libraries.
  3. **Classical Surrogate Distillation:** Precomputed quantum features (`qc_sqd_features.npz`, `qrc_features.npz`) train a sub-millisecond PyTorch MTL inference head for Excelsior Labs' high-throughput triage.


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

### The one published claim we could replicate

Benson et al. (`arXiv:2603.03109`) report MI-guided Hamiltonian features beating
classical baselines on 8 of 10 TDC ADMET tasks. Rebuilt from that description on
5 repeats × 5 stacked scaffold folds against matched `Morgan + RBF`: **0 of 9
tasks improved, mean Δ = −0.0175**, including `CYP3A4` (ours `0.684` blended vs
classical `0.699`). A reconstruction, not the authors' code — but the one public
positive here does not transfer to a leakage-controlled split.
---

## Slide 7 — We Ran the Decisive Experiment (Criterion 3)

### The hypothesis, and how we tested it

Slide 6 closed the model question. Two remain: does a different *kind* of molecule behave
differently, and does the positive travel?

| Step | Result |
| --- | --- |
| Screen 49,115 molecules for correlation hardness | **succeeded** — sp3 predicts it at **ρ = 0.798** |
| Real HF+MP2 on top 373 | hardness is a **saturation** effect, not heteroatom |
| C–H barriers, mean-field vs DFT, 26 molecules | **24 kcal/mol disagreement**, stable across 3 bases |
| Does that disagreement reach the ADMET prediction? | **Not detectable — ρ = 0.03 at n = 40, floor \|r\| ≥ 0.43** |
| Does the synthetic QRC win transfer to real ADMET? | **No — 10/45 folds, 0/15 on DILI** |

### What this settles

The bottleneck is **not** the quantum chemistry: a property can be accurate and still
irrelevant. But n = 40 detects only **|r| ≥ 0.43** at 80% power; our ρ = 0.03 sits
below that floor — an **uninformative null, not evidence of no relationship**. It rules
out a large coupling, not any coupling.

### The shot budget, stated honestly

Two runs must not be conflated: the **qBraid `gpu-sv` benchmark** used **1,024 shots**; the
**CUDA-Q RTX 5060 run** used **3,072**, where the 488.8 kcal/mol error was measured. The
proposed `CAS(14e,14o)` space needs **10⁶–10⁸ shots**, so 1,024 covers **0.0004 of the
state vector** — **three to five orders of magnitude** short.

### Nearest prior art

**SpinAware** (2611.19049) predicts DMRG entropies from UHF at 0.027 MAE, SQD on IBM to
0.10 kcal/mol spin gaps. That is what we must beat — and read the other way, the strongest
argument against us.

### What we would do with the prize money

Not re-run this. The next honest experiment is **CCSD(T)/CBS on the same molecules** —
unreachable here (MP2 at 6-31G\* costs 800+ CPU-seconds, 3.3 GB per molecule). If the
reference sits between UHF and B3LYP, even the exact answer may not change the result.

**A stop rule.**

---

### External Literature & Benchmark References
- **TDC classical SOTA (quoted, not re-derived here):** `CYP2C9_Substrate_CarbonMangels` MiniMol `0.474` AUPRC; `CYP3A4_Substrate_CarbonMangels` CFA `0.667` AUROC; `Clearance_Hepatocyte_AZ` CFA `0.536` Spearman; `Half_Life_Obach` CFA `0.576` Spearman. **These are external leaderboard values transcribed by hand and are not verifiable against any artifact here**; guard 3d validates only the "our best" column. Every gap is negative, so a moved SOTA figure changes the size, not the conclusion.

**Where our anchor stands against that SOTA — stated plainly.** We do not match it,
and do not imply otherwise. These use the **2,477-molecule** set; on the full
set the four gaps move by −0.042, −0.037, +0.016 and −0.057 — neither systematically
flattering nor harsh:

| Endpoint | Our best classical | sd over 5 seeds | Published SOTA | Gap |
| --- | ---: | ---: | ---: | ---: |
| CYP2C9 Substrate (AUPRC) | 0.381 | 0.045 | 0.474 | **−0.093** |
| CYP3A4 Substrate (AUROC) | 0.655 | 0.019 | 0.667 | −0.012 |
| Clearance Hepatocyte (Spearman) | 0.501 | 0.015 | 0.536 | −0.035 |
| Half-Life (Spearman) | 0.526 | 0.009 | 0.576 | −0.050 |

The sd column matters: on CYP2C9 our anchor ranged 0.320–0.440 across seeds, so that
gap exceeds one seed's variance but not overwhelmingly: "below SOTA", not a precise
distance.

Two things follow, and both are load-bearing rather than defensive:
1. **The negative is strengthened, not weakened.** A weaker anchor gives the quantum arm
   *more* room. We measured it: five classical families span **0.046** AUC, over the noise
   floor on **9 of 14** endpoints. It had that room and produced nothing.
2. **The proposal states a bar, not a promise.** **+0.09** clears the minimum detectable
   effect (0.014–0.032) *and* the +0.078 selection confound (arXiv:2611.32942), so
   clearing it cannot come from tuning harder or luck. We do not forecast that it will.

- **CYP450 FTQC / SQD:** Blunt (2022) `CAS(63,58)`; Maekawa (2026) `CAS(8e,6o)`; Kumar (2026) 70q GQE-SQD.
- **QRC / shot scaling:** QuEra+Merck `2412.06758`, Benson `2603.03109`, Kanasugi `2603.22778`, Schroeder `2610.16379`.
