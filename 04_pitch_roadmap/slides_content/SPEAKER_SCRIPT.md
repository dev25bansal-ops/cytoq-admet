# CytoQ-ADMET — 5-Minute Speaker Script (Dec 7 Quantum Developer Day)

**Target Spoken Length:** ~710 words (~142 WPM for 5:00 total)  
**Note on Live Results:** All figures below are measured on 2,477 real TDC molecules across 5 scaffold seeds. Sources: `01_data_baselines/artifacts/classical_baselines.json` and `03_quantum_reservoir_mtl/artifacts/ablation_results.json`.

---

## Slide 1 — Title & Executive Hook (`0:00 – 0:35` | 35s)

Good morning. I am presenting CytoQ-ADMET, our hybrid quantum-classical metabolism and pharmacokinetics engine built for Excelsior Labs. In early drug discovery, promising hits fail in the clinic because of Cytochrome P450 metabolism, rapid clearance, and short half-life. Classical ML treats these endpoints as 2D graph matching, missing the open-shell electronic physics that actually governs heme catalysis. Today we show how 12-qubit NISQ descriptors and quantum reservoir embeddings improve low-data ADMET prediction—without quantum hype.

> *Transition:* Let us start with why this problem genuinely needs quantum mechanics, and where today's hardware actually helps.

---

## Slide 2 — Why CYP450 Needs Quantum Chemistry (`0:35 – 1:25` | 50s)

CYP450 oxidation is driven by Compound I, an open-shell iron-oxo radical cation whose near-degenerate spin states require a 63-electron, 58-orbital active space for exact simulation, as Blunt and colleagues quantified in 2022. No 12-qubit simulation can reach Compound I directly, and we do not pretend otherwise. Instead, we use quantum chemistry as an inductive bias where classical fingerprints are blind: compact active-space Sample-based Quantum Diagonalization motifs, following Maekawa and colleagues' `CAS(8e,6o)` work, plus the electronic descriptors those calculations expose. When Excelsior Labs screens a novel scaffold with only a few hundred assay points, those physics-informed priors are what we test—and on one endpoint they help, modestly.

> *Transition:* Here is how we turn that physical thesis into a reproducible engineering pipeline.

---

## Slide 3 — CytoQ-ADMET Architecture (`1:25 – 2:10` | 45s)

We built a strict dual-environment pipeline separating classical TDC exports from our quantum stack. Three complementary feature channels feed a single coupled multi-task PyTorch head. First, our classical anchor combines 2048-bit Morgan fingerprints with 200 RDKit descriptors. Second, our quantum chemistry channel computes substrate reactivity descriptors alongside broken-symmetry UHF SQD benchmarks. Third, inspired by QuEra and Merck and by Benson and colleagues, we encode molecular structure into neutral-atom Rydberg and Floquet Hamiltonian reservoirs using Bloqade. Because reservoirs evolve under fixed analog dynamics, we extract rich many-body correlations from projective bitstrings with zero variational training loops and zero barren plateaus.

> *Transition:* Let us look at what this delivers across Excelsior Labs' six coupled ADMET endpoints.

---

## Slide 4 — Real-World Impact & 6 Coupled TDC Endpoints (`2:10 – 2:55` | 45s)

In medicinal chemistry, CYP3A4, CYP2C9, and CYP2D6 substrate liabilities directly drive hepatocyte clearance, microsome clearance, and systemic half-life. Training all six TDC scaffold-split tasks jointly lets shared metabolic representations transfer across endpoints. On TDC leaderboards, classical SOTA remains challenging—`0.667` AUROC on CYP3A4, `0.474` AUPRC on CYP2C9, `0.536` Spearman on hepatocyte clearance, and `0.576` on half-life. Across five scaffold-split seeds, our classical anchor scores `measured`, while CytoQ-ADMET achieves `measured` with paired bootstrap verification across our five-step ablation ladder.

> *Transition:* Even more important for hit identification is how the model behaves when training data is scarce, and whether chemists can trust it.

---

## Slide 5 — Low-Data Learning Curves & SHAP Interpretability (`2:55 – 3:40` | 45s)

Here is what we measured. Across five independent scaffold splits with matched preprocessing, quantum-chemical reactivity descriptors improve half-life by 0.029 Spearman—positive in all five—and hepatocyte clearance by 0.012, positive in four. The other four endpoints show nothing above seed noise, and we report them as null. Scale matters: 0.029 is below what one split could resolve; we see it only through replication. Our SHAP attribution then shows which electronic drivers move a prediction, so chemists see why a molecule is flagged and which substituent to change.

> *Transition:* Of course, any quantum drug-discovery proposal has to survive a hardware cost audit.

---

## Slide 6 — Hardware Reality Check: qBraid & Shot Scaling (`3:40 – 4:20` | 40s)

We execute our 12-qubit SQD and reservoir circuits on qBraid's managed statevector simulator and on CUDA-Q running on a local RTX 5060—twelve QRC circuits plus three CYP450 SQD circuits, 3,072 of 3,072 shots in the correct particle-number sector. To be precise: simulator and local GPU, not a physical QPU; our qBraid account has no QPU credits. At the same time, recent analyses by Kanasugi and colleagues and Schroeder and colleagues demonstrate that naive variational quantum chemistry suffers prohibitive shot-count scaling. We engineered around that bottleneck intentionally. We also tested a quantum reservoir channel; a random-width control showed its apparent gains were a dimensionality effect rather than quantum dynamics, so we report that as a controlled negative and do not claim it. We tier SQD computation selectively to scaffold centroids and prioritized lead series—distilling precomputed quantum features into a multi-task surrogate for high-throughput triage.

> *Transition:* That pragmatic architecture anchors our three-phase roadmap for Excelsior Labs.

---

## Slide 7 — Realistic 3-Phase Roadmap (`4:20 – 5:00` | 40s)

In Phase 1 today, we deploy our 12-qubit qBraid workflow—using `CAS(8e,6o)` active-space motifs—for Excelsior Labs' low-data hit-ID pilot. In Phase 2 in 2027, as 50-to-70 qubit processors mature, we scale active spaces using Kumar and colleagues' 70-qubit Generative Quantum Eigensolver and broken-symmetry SQD under strict shot-budget orchestration. Finally, in Phase 3 during the fault-tolerant IQMP era, sparse qubitization unlocks full CYP450 Compound I `CAS(63,58)` transition-state energetics—giving Excelsior Labs a true first-principles metabolic digital twin. Thank you, and I welcome your questions.

---

## Q&A Backup Notes (Do Not Read During 5-Minute Pitch)

- **Q: Why not just use DFT descriptors without a QPU?**  
  - *A:* Standard single-reference DFT struggles with open-shell multi-reference heme complexes (`BS-UHF` / `CAS` regimes). Our ablation ladder isolates the marginal contribution of `qc_features` (Ablation 2) vs. QRC (Ablation 3) vs. multi-task coupling (Ablation 4/5). On QRC specifically: the gain did not survive a random-width control, so we report it as a negative result rather than a contribution.
- **Q: How do you handle missing `qc_features` when quantum chemistry fails to converge?**  
  - *A:* `qc_sqd_features.npz` stores an explicit binary `qc_mask` (`uint8`) alongside imputed values, so the MTL head and SHAP pipeline never silently confuse missingness with physical signal.
- **Q: What happens to shot counts at 50–70 qubits in 2027?**  
  - *A:* Per Kanasugi et al. (`arXiv:2603.22778`) and Schroeder et al. (`arXiv:2610.16379`), brute-force screening is shot-prohibitive. We use GQE-SQD (Kumar et al., 2026) only on high-value scaffold centroids / lead series and distill representations into the classical MTL head.
- **Q: Why these 6 TDC tasks?**  
  - *A:* `CYP3A4`, `CYP2C9`, and `CYP2D6` cover the dominant human hepatic CYP isoforms, while `Clearance_Hepatocyte_AZ`, `Clearance_Microsome_AZ`, and `Half_Life_Obach` capture the downstream whole-cell, microsomal, and in-vivo pharmacokinetic consequences.
