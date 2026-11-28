# CytoQ-ADMET: A Falsification-First Protocol for Quantum Advantage in ADMET Prediction

**Event:** 2026 Quantum Applications Hackathon (qBraid / NQAC / Polsky Center — Challenge 1: Excelsior Labs)  
**Proposal:** Correlated electronic structure (not 2D descriptor re-weighting) as the path to
advantage, with a five-control acceptance gate and a measured roadmap  
**Platform:** qBraid Runtime + PySCF / Qiskit-Addon-SQD + CUDA-Q GPU + PyTorch Multi-Task Head

---

## Slide 1 — Title & Executive Hook

### Headline
**CytoQ-ADMET:** a falsification-first protocol for quantum advantage in
ADMET prediction — proposed, gated, and measured against ten alternatives

### The proposal in one line

> Quantum advantage in ADMET cannot come from re-weighting 2D fingerprints. It has
> to come from **correlated electronic structure** — barriers and spin states a graph
> cannot express. We propose that path, ship the **five-control gate** any claim must
> pass, and report that every cheaper avenue is already exhausted (**915 cells across
> 33 batteries, zero survivors**).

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
**We propose to predict metabolic liability from correlated electronic structure
rather than from 2D topology.** CYP450 oxidation runs through **Compound I**
(`[Fe(IV)=O]•+`), whose near-degenerate doublet/quartet states need `CAS(63,58)` for
exact treatment (Blunt et al., 2022). Substrate reactivity is therefore electronic —
C–H bond strengths, Fukui indices, spin delocalisation — and the classical route
cannot recover it by re-weighting a fingerprint.

**This is a narrow, testable claim.** It predicts that a barrier-quality electronic
descriptor will add signal exactly where a 2D model is blind — small, novel,
metabolically labile series — and will add nothing where the fingerprint already
saturates. We state it in that form because it can fail, and we specify in Slide 7
how we would know.

### The five controls every claim must pass
All five are implemented and in use. They are not one script: `preflight_gate.py`
runs endpoint distinctness, coverage and transform; repeated scaffold k-fold lives
in `repeated_scaffold_cv.py`; the random-width and learnability checks sit in the
reservoir and pursuit code. The set has killed six of our own candidate results.

| # | Control | Where | Caught in our work |
| --- | --- | --- | --- |
| 1 | One shared target transform | `preflight_gate.py` | +0.136 → +0.017 |
| 2 | Repeated scaffold k-fold | `repeated_scaffold_cv.py` | +0.029 → +0.017 |
| 3 | Per-endpoint coverage, no zero-fill | `preflight_gate.py` | +0.0074 → −0.0027 |
| 4 | Matched-width random control | `qrc_experiments/` | QRC +0.117 → withdrawn |
| 5 | Learnability gate before comparing | `quantum_pursuit2.py` | 15/15, p=3×10⁻⁵ → artifact |

**A sixth check, added after it caught three false readings:** the quantum side
must be tuned as hard as the classical side. Every battery used a fixed quantum
configuration (α=0.35, depth 3) chosen early and never swept. Sweeping 75 configs
by inner CV gains **+0.036** and **+0.170** over that setting, with every fold
picking a *different* configuration — so the fixed choice was suboptimal. The
classical model still wins both: 0.780 vs 0.737 and 0.851 vs 0.767.

### Three regimes, honestly separated
**NISQ today** (12q, CUDA-Q): active-space SQD motifs and electronic descriptors —
not Compound I barriers. **2027** (50–70q): heme–substrate fragments; shot-count
scaling still binds. **FTQC:** full `CAS(63,58)` Compound I.

**Measured basis:** 315 pre-registered cells, zero survivors. Thirty-three batteries
in total reach 915 cells, still zero survivors (`NEGATIVE_RECORD.md`).
Descriptor-level quantum features are exhausted; Slide 7 states the experiment
that would settle it.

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
- **The test that replaced it:** 116 cells across 30 endpoints at n = 40, 80,
  160, 320, 640, with 12 repeats x 5 scaffold folds per cell. The quantum delta is
  **negative at every n**, and its magnitude is *largest* at the smallest sample
  (−0.0037 at n=40 vs −0.0028 at n=640). Only 4 of 29 cells at n=40 had a
  positive mean.
- **Conclusion:** a small-data quantum advantage is **not** where the win is. This
  is why the roadmap on Slide 7 targets correlated electronic structure rather
  than sample efficiency.

### From Black-Box Scores to Medicinal Chemistry Action (SHAP Attributions)
- **Feature-Group Attribution:** SHAP split across (1) classical 2D structure and
  (2) the SMARTS/reactivity block. The 26 `qm_*` columns are empty in the large
  artifacts (`QC_BLOCK_AUDIT.md`), so this is 2D-vs-2D; the real electronic-
  structure comparison is the 777-molecule M2 subgroup.
  See `charts/shap_quantum_attributions.png`.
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
5 repeats × 5 stacked scaffold folds against matched `Morgan + RBF`: **0 of 8
tasks improved, mean Δ = −0.016**, including `CYP3A4` (ours `0.684` blended vs
classical `0.699`). A reconstruction, not the authors' code — but the one public
positive here does not transfer to a leakage-controlled split.
---

## Slide 7 — We Ran the Decisive Experiment (Criterion 3)

### The hypothesis, and how we tested it

Slide 6 closed the model-level question. The remaining one: does a *different kind
of molecule* behave differently?

| Step | Result |
| --- | --- |
| Screen 49,115 molecules for correlation hardness | **succeeded** — sp3 fraction predicts it at **ρ = 0.798 held out** |
| Compute real HF+MP2 on the top 373 | correlation hardness is a **saturation** effect, not a heteroatom effect |
| Measure C–H barriers, mean-field vs DFT, 26 molecules | **24 kcal/mol disagreement**, stable across three bases |
| Does that disagreement reach the ADMET prediction? | **No — ρ = 0.03, p = 0.86, n = 40** |

### What this settles

The bottleneck is **not** the quantum chemistry: a property can be far more
accurate and still irrelevant — C–H bond strength does not determine LD50,
solubility, or half-life at a usable precision.

### The shot budget, stated honestly

Two runs appear here and should not be conflated: the **qBraid `gpu-sv`
benchmark** used **1,024 shots** on the 225-determinant `CAS(8e,6o)` space (this is
the pipeline validation); the **CUDA-Q RTX 5060 run** and the later ansatz audit
used **3,072** (`CUDAQ_GPU_TOOLCHAIN.md` §5), which is where the 488.8 kcal/mol
error was measured. Either way the scaling argument is unchanged — the proposed
`CAS(14e,14o)` space needs **10⁶–10⁸ shots**, so at 1,024 the sampling covers
**0.0004 of the state vector**. The benchmark validated the *pipeline*, not
chemistry at that scale; the gap is **three to five orders of magnitude**.

### What we would do with the prize money

Not re-run this. The next honest experiment is **CCSD(T)/CBS on the same
molecules** — measured unreachable here (MP2 at 6-31G\* costs 800+ CPU-seconds and
3.3 GB per molecule; CCSD(T) is two orders more). If the reference value sits
between UHF and B3LYP as it appears to, even the exact answer may not change the
prediction.

**The roadmap is a stop rule, not a promise.** We spent the effort, and it closed.

---

### External Literature & Benchmark References
- **TDC classical SOTA (quoted, not re-derived here):** `CYP2C9_Substrate_CarbonMangels` MiniMol `0.474` AUPRC; `CYP3A4_Substrate_CarbonMangels` CFA `0.667` AUROC; `Clearance_Hepatocyte_AZ` CFA `0.536` Spearman; `Half_Life_Obach` CFA `0.576` Spearman. **These are external leaderboard values transcribed by hand and are not verifiable against any artifact here** — guard 3d validates only the "our best" column. Every gap below is negative, so a moved SOTA figure changes the size but not the conclusion.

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
   gives the quantum arm *more* room to show a gain. We measured that room: across
   five classical model families AUC moves by **0.041** over the simplest model
   (range across families 0.046), and on **9 of 14** endpoints that headroom exceeds
   the noise floor. It had that room and still produced nothing across 915 cells.
2. **The proposal becomes more plausible.** The +0.03 to +0.08 predicted effect sits
   *above* the measured minimum detectable effect (0.014–0.032), so the proposed
   experiment would be detectable at comparable scale. We are not asking for a gain
   on top of a model that is already at the state of the art.

- **CYP450 FTQC Resource Scaling:** Blunt et al. (2022), sparse qubitization for CYP450 Compound I `CAS(63,58)`.
- **Trapped-Ion CYP450 SQD:** Maekawa et al. (2026), CYP450 `CAS(8e,6o)` on trapped-ion hardware.
- **70-Qubit GQE-SQD / BS-UHF SQD:** Kumar et al. (2026).
- **Quantum Reservoir Computing:** QuEra + Merck (`arXiv:2412.06758`); Benson et al. (`arXiv:2603.03109`).
- **Honest Shot-Count Scaling:** Kanasugi et al. (`arXiv:2603.22778`); Schroeder et al. (`arXiv:2610.16379`).
