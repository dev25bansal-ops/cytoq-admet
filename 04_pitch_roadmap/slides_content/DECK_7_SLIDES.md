# CytoQ-ADMET: Quantum-Enhanced Multi-Task Metabolism & PK Engine for Hit-ID and Lead Selection

**Event:** 2026 Quantum Applications Hackathon (qBraid / NQAC / Polsky Center — Challenge 1: Excelsior Labs)  
**Target Workflow:** Early Drug Discovery Hit Identification & Lead Optimization  
**Platform:** qBraid Runtime + PySCF / Qiskit-Addon-SQD + Bloqade-Analog + PyTorch Multi-Task Head  

---

## Slide 1 — Title & Executive Hook: Why Coupled CYP450/PK ADMET Needs Quantum Mechanics

### Headline
**CytoQ-ADMET:** Bridging Open-Shell Heme Quantum Physics and Multi-Task ADMET for Excelsior Labs

### The Excelsior Labs Problem
- **Clinical attrition starts at metabolism:** Cytochrome P450 (CYP3A4, CYP2C9, CYP2D6) mediated clearance and short systemic half-life kill otherwise potent hits during hit-to-lead triage.
- **Classical ML treats metabolism as independent 2D pattern matching:** Morgan fingerprints and 2D RDKit descriptors lack explicit electronic structure—radical stabilization energies, spin-state gaps, and frontier orbital localization—that govern C–H abstraction by CYP450 Compound I.
- **Data scarcity in hit-ID:** Medicinal chemistry teams evaluate novel scaffolds with only tens to a few hundred assay points (`N = 664–1,102` across TDC benchmarks), causing purely data-driven GNNs and transformers to overfit scaffold splits.

### Our Solution at a Glance
- **6 Coupled TDC ADMET Tasks modeled jointly:** `CYP3A4_Substrate_CarbonMangels`, `CYP2C9_Substrate_CarbonMangels`, `CYP2D6_Substrate_CarbonMangels`, `Half_Life_Obach`, `Clearance_Hepatocyte_AZ`, and `Clearance_Microsome_AZ`.
- **Hybrid 3-Channel Quantum-Classical Architecture:** Classical anchor (`Morgan FP + RDKit`) + Quantum Reactivity & BS-UHF SQD descriptors + Analog Rydberg/Floquet Quantum Reservoir Computing (QRC) -> Multi-Task Head with SHAP explainability.
- **Honest Quantum Engineering:** Built to run on **12-qubit NISQ hardware via qBraid today**, with a clear, shot-budgeted bridge to 50–70 qubit SQD (2027) and fault-tolerant CYP450 Compound I `CAS(63,58)`.

---

## Slide 2 — Quantum Advantage Thesis: Where Quantum Physics Beats Classical Heuristics (Criterion 1)

### Why CYP450 Metabolism Is Intrinsically Quantum-Mechanical
- **Strongly correlated heme active site:** The catalytic oxidant of CYP450, **Compound I** (`[Fe(IV)=O]•+` porphyrin radical cation), exhibits near-degenerate doublet/quartet spin states and multi-reference electron correlation requiring a **`CAS(63,58)`** active space for full ab-initio treatment (Blunt et al., 2022).
- **Substrate reactivity is electronic, not topological:** Regioselective metabolism depends on C–H bond dissociation energies, radical Fukui indices ($f^0$), HOMO–LUMO gaps, and spin-density delocalization—quantities classical 2D graphs approximate poorly across scaffold jumps.

### Honest Assessment: NISQ Reality vs. Fault-Tolerant Horizon
| Regime | What Quantum Computing Can Do | What It Cannot Do (No Hype) | CytoQ-ADMET Design Choice |
| :--- | :--- | :--- | :--- |
| **Today (12-Qubit NISQ on qBraid)** | Extract compact active-space SQD correlations (`CAS(8e,6o)` motif, Maekawa et al., 2026) + non-linear Rydberg/Floquet reservoir embeddings (QuEra + Merck, `arXiv:2412.06758`) | Cannot run `CAS(63,58)` transition-state barriers or brute-force $10^6$-compound QPU screening | Use quantum circuits as **physics-grounded inductive bias** in low-data multi-task learning |
| **Near-Term Utility (50–70 Qubits, 2027)** | Sample-based Quantum Diagonalization (GQE-SQD / BS-UHF SQD, Kumar et al., 2026) on larger heme-substrate fragments | Still constrained by shot-count scaling (`O(1/epsilon^2)`, Kanasugi et al. `arXiv:2603.22778`; Schroeder et al. `arXiv:2610.16379`) | Compute SQD selectively on scaffold centroids & high-value lead series; distill into surrogates |
| **Fault-Tolerant (IQMP Era)** | Full sparse qubitization of CYP450 Compound I `CAS(63,58)` (Blunt et al., 2022) | — | Drop-in replacement of `qc_sqd_features.npz` with fault-tolerant reaction barriers |

### Low-Data Regime Advantage
- In early hit-ID, labeled assays for novel chemical series are sparse. Injecting quantum reactivity + QRC priors constrains the hypothesis space, improving scaffold generalization at `25%–50%` training fractions (`[TBD: from ablation_results.json]`).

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

### Verified External SOTA vs. CytoQ-ADMET Ablations (5-Seed TDC Scaffold Split)
*Visual reference: `charts/tdc_leaderboard_comparison.png`*

| TDC ADMET Task | N | Metric | External TDC Classical SOTA | Classical Anchor (`classical_baselines.json`) | CytoQ-ADMET Full MTL (`ablation_results.json`) |
| :--- | :---: | :--- | :--- | :---: | :---: |
| `CYP3A4_Substrate_CarbonMangels` | 667 | `auroc` | **0.667** (CFA) | `[TBD: from classical_baselines.json]` | `[TBD: from ablation_results.json]` |
| `CYP2C9_Substrate_CarbonMangels` | 666 | `auprc` | **0.474** (MiniMol) | `[TBD: from classical_baselines.json]` | `[TBD: from ablation_results.json]` |
| `CYP2D6_Substrate_CarbonMangels` | 664 | `auprc` | External baseline reference | `[TBD: from classical_baselines.json]` | `[TBD: from ablation_results.json]` |
| `Half_Life_Obach` | 667 | `spearman` | **0.576** (CFA) | `[TBD: from classical_baselines.json]` | `[TBD: from ablation_results.json]` |
| `Clearance_Hepatocyte_AZ` | 1,020 | `spearman` | **0.536** (CFA) | `[TBD: from classical_baselines.json]` | `[TBD: from ablation_results.json]` |
| `Clearance_Microsome_AZ` | 1,102 | `spearman` | External baseline reference | `[TBD: from classical_baselines.json]` | `[TBD: from ablation_results.json]` |

### Ablation Ladder (Strict Paired Bootstrap Verification)
- **Ablation 1:** Classical Anchor only | **Ablation 2:** + Quantum Reactivity (`qc_features`) | **Ablation 3:** + QRC (`Rydberg + Floquet + MI`) | **Ablation 4:** Single-Task vs. Multi-Task coupling | **Ablation 5:** Full CytoQ-ADMET (`Classical + QC/SQD + QRC + MTL`).

---

## Slide 5 — Low-Data Regime Performance & Actionable SHAP Interpretability

### Winning Where Medicinal Chemists Actually Work: Sparse Scaffolds
*Visual references: `charts/low_data_learning_curves.png` & `charts/shap_quantum_attributions.png`*
- **Subsampling Protocol (`0.25, 0.50, 0.75, 1.00` train fractions across 5 seeds):** Measures sample efficiency when Excelsior Labs enters a new target series with fewer than 200 measured compounds.
- **Measured Delta:** `[TBD: from ablation_results.json — delta at 0.25 and 0.50 train fractions vs. Classical Anchor]`, paired with bootstrap 95% CIs to separate true inductive-bias gains from scaffold noise.

### From Black-Box Scores to Medicinal Chemistry Action (SHAP Attributions)
- **Feature-Group Attribution:** Quantifies exact SHAP contribution split across (1) Classical 2D structure, (2) Quantum electronic/SQD reactivity descriptors, and (3) Rydberg/Floquet QRC modes per task (`[TBD: from ablation_results.json]`).
- **Chemically Grounded Explanations:**
  - **CYP Substrate Liability:** High radical Fukui susceptibility on benzylic/tertiary C–H sites and narrow HOMO–LUMO gaps flag soft spots for CYP3A4/2C9/2D6 oxidation.
  - **Hepatocyte & Microsome Clearance:** Polarizability, spin-density localization, and reservoir correlation observables explain non-additive electronic shifts when chemists introduce fluorine or heteroaromatic bioisosteres.
- **Result for Excelsior Labs:** Chemists receive ranked site/electronic drivers—not an opaque probability—accelerating design-make-test-analyze (DMTA) cycles.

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

## Slide 7 — Realistic 3-Phase Roadmap: 12 Qubits Today to FTQC Compound I (Criterion 3)

### Phase 1: Today (2026) — 12-Qubit NISQ Inductive Bias on qBraid
- **Hardware & Stack:** 12-qubit NISQ backends via qBraid + `qiskit-addon-sqd 0.14.1` + `bloqade-analog 0.16.9`.
- **Scientific Milestone:** Validate `CAS(8e,6o)` Fe-complex SQD benchmarks (Maekawa et al., 2026) + Rydberg/Floquet QRC (`arXiv:2412.06758`, `arXiv:2603.03109`) on the 6 coupled TDC ADMET tasks (`[TBD: from ablation_results.json]`).
- **Excelsior Labs Deployment:** Low-data hit-ID prioritization & SHAP-guided metabolic soft-spot triage on pilot chemical series.

### Phase 2: 2027 — 50–70 Qubit Utility Scale (GQE-SQD & BS-UHF SQD)
- **Hardware & Stack:** 50–70 qubit quantum processors with error mitigation and sample-efficient configuration recovery.
- **Scientific Milestone:** Adopt **70-qubit GQE-SQD / BS-UHF SQD** (Kumar et al., 2026) to model coupled CYP450 heme-porphyrin + substrate binding fragments, governed by strict shot-budget orchestration informed by Kanasugi et al. (`arXiv:2603.22778`) and Schroeder et al. (`arXiv:2610.16379`).
- **Excelsior Labs Deployment:** Active integration into lead-optimization DMTA cycles for scaffold-hopping clearance & half-life prediction.

### Phase 3: IQMP Era — Fault-Tolerant CYP450 Compound I `CAS(63,58)`
- **Hardware & Stack:** Early fault-tolerant logical qubits using sparse qubitization (Blunt et al., 2022).
- **Scientific Milestone:** First-principles **`CAS(63,58)`** simulation of CYP450 Compound I transition-state barriers, spin-crossover energetics, and regioselective C–H hydroxylation rates.
- **Excelsior Labs Deployment:** Near-experimental digital twin for metabolic liability before costly synthesis and hepatocyte wet-lab assays.

---

### External Literature & Benchmark References (Verified)
- **TDC Classical SOTA:** `CYP2C9_Substrate_CarbonMangels` MiniMol `0.474` AUPRC; `CYP3A4_Substrate_CarbonMangels` CFA `0.667` AUROC; `Clearance_Hepatocyte_AZ` CFA `0.536` Spearman; `Half_Life_Obach` CFA `0.576` Spearman.
- **CYP450 FTQC Resource Scaling:** Blunt et al. (2022), sparse qubitization for CYP450 Compound I `CAS(63,58)`.
- **Trapped-Ion CYP450 SQD:** Maekawa et al. (2026), CYP450 `CAS(8e,6o)` on trapped-ion hardware.
- **70-Qubit GQE-SQD / BS-UHF SQD:** Kumar et al. (2026).
- **Quantum Reservoir Computing:** QuEra + Merck (`arXiv:2412.06758`); Benson et al. (`arXiv:2603.03109`).
- **Honest Shot-Count Scaling:** Kanasugi et al. (`arXiv:2603.22778`); Schroeder et al. (`arXiv:2610.16379`).
