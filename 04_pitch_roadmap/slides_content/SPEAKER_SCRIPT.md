# CytoQ-ADMET — 5-Minute Speaker Script (Dec 7 Quantum Developer Day)

**Submission deadline:** Dec 2, 2026, 11:59 PM CT · **Judging:** Dec 3 · **Winners notified:** Dec 4 · **This talk:** Dec 7, Quantum Developer Day  
**Target Spoken Length:** ~730 words (~145 WPM for 5:00 total)  
**Note on Live Results:** All figures below are verified against committed artifacts via `verify_headline_numbers.py` and `check_doc_claims.py`. Sources: `01_data_baselines/artifacts/classical_baselines.json`, `05_leader_integration/repeated_cv_full.json`, `05_leader_integration/NEGATIVE_RECORD.md`, and `05_leader_integration/HARDNESS_SEARCH.md`.

---

## Slide 1 — Title & Executive Hook (`0:00 – 0:35` | 35s)

Good morning. I am presenting CytoQ-ADMET, a falsification-first protocol for quantum advantage in ADMET prediction, built for Excelsior Labs. In early drug discovery, promising hits fail on Cytochrome P450 metabolism, rapid clearance, and short half-life. Classical ML treats these endpoints as 2D graph matching, missing the open-shell electronic physics that actually governs heme catalysis. Our proposal is that advantage, if it exists here, must come from correlated electronic structure — not from re-weighting the same fingerprint — and we bring the acceptance gate any such claim must pass, already validated across 315 pre-registered cells and 891 total cells across twenty-eight batteries with zero surviving quantum wins.

> *Transition:* Let me start with why this problem genuinely needs quantum mechanics, and what we measured about where the advantage can and cannot come from.

---

## Slide 2 — The Proposed Path to Advantage (`0:35 – 1:25` | 50s)

Our proposal is to predict metabolic liability from correlated electronic structure rather than from 2D topology. CYP450 oxidation is driven by Compound I, an open-shell iron-oxo radical cation whose near-degenerate spin states require a 63-electron, 58-orbital active space for exact simulation, as Blunt and colleagues quantified in 2022. No 12-qubit machine reaches Compound I directly, and we do not pretend otherwise. The claim is narrow and testable: a barrier-quality electronic descriptor should add signal where a 2D model is blind, and add nothing where the fingerprint already saturates. Alongside it we ship five controls any advantage claim must pass: transform, repeated scaffold folds, coverage, a matched-width random control, and a learnability check. Six of our own candidate results died there, one at fifteen of fifteen repeats.

> *Transition:* Here is how that proposal turns into a reproducible engineering pipeline.

---

## Slide 3 — CytoQ-ADMET Architecture (`1:25 – 2:10` | 45s)

We built a strict dual-environment pipeline separating classical TDC exports from the quantum stack. Three feature channels feed one coupled multi-task head: a classical anchor of Morgan fingerprints plus RDKit descriptors, a reactivity feature block with explicit `qc_mask` availability flags — where our audit confirmed the large 68,845-row matrix carries classical RDKit/SMARTS features while genuine PySCF values cover 777 molecules — plus SQD active-space benchmarks, and neutral-atom Rydberg and Floquet reservoirs built with Bloqade. We also directly reconstructed Benson et al.'s MI-Hamiltonian method from `arXiv:2603.03109`, and on our leakage-controlled scaffold folds it improved zero of eight tasks.

> *Transition:* Let us look at what this delivers across Excelsior Labs' six coupled ADMET endpoints.

---

## Slide 4 — Real-World Impact & 6 Coupled TDC Endpoints (`2:10 – 2:55` | 45s)

In medicinal chemistry, CYP3A4, CYP2C9, and CYP2D6 substrate liabilities directly drive hepatocyte clearance, microsome clearance, and systemic half-life. Training all six TDC scaffold-split tasks jointly lets shared metabolic representations transfer across endpoints. On TDC leaderboards, classical SOTA remains challenging — `0.667` AUROC on CYP3A4, `0.474` AUPRC on CYP2C9, `0.536` Spearman on hepatocyte clearance, and `0.576` on half-life. Across 20 independent Bemis–Murcko scaffold folds with matched log1p preprocessing, adding the reactivity block moves Half-Life by `+0.004` Spearman, CYP2C9 by `+0.011` AUPRC, and CYP3A4 by `−0.001` AUROC — zero tasks show a statistically reliable gain.

> *Transition:* Even more important for hit identification is how the model behaves when training data is scarce, and whether chemists can trust it.

---

## Slide 5 — Low-Data Regime & SHAP Interpretability (`2:55 – 3:40` | 45s)

Here is what we measured, and what we had to withdraw. We first saw descriptors improve half-life by `0.029` across five splits. That comparison had two defects — one arm was trained on a different target transform, and the five splits shared a single fixed test set. Corrected with repeated scaffold folds, the effect falls to `0.004` with six of ten repeats positive. We report that as a null. We also tested the low-data hypothesis directly across 116 cells (n = 40 to 640) and in a follow-up 30-cell projected-quantum-kernel sweep (n = 40 to 240): negative at every size. So a small-data quantum advantage is not where the win is. What we kept is the gate that refuses to run unless coverage, endpoint distinctness, and preprocessing are verified first.

> *Transition:* Of course, any quantum drug-discovery proposal has to survive a hardware cost audit.

---

## Slide 6 — Hardware Reality Check: qBraid & Shot Scaling (`3:40 – 4:20` | 40s)

We execute our 12-qubit circuits on qBraid's simulator and on CUDA-Q running on a local RTX 5060 — 3,072 of 3,072 shots in the target particle-number sector, confirming the gates reached hardware cleanly. Auditing the SQD subspace metric honestly: the shipped `rzz` ansatz has `1,162` to `1,367 kcal/mol` error; adding orbital rotation and within-block `XX+YY` improves top-81 concentration to `625.8 kcal/mol`, yet still carries `488.8 kcal/mol` error at 3,072 shots where uniform sampling over the 225-state sector hits `0.00`. Our earlier `0.0` exact-energy claim was a full-support tautology and is retracted. And the QRC gain matched a random-width control (`+0.0176` vs `+0.0162`), so both hardware-derived avenues are reported cleanly as negatives.

> *Transition:* That pragmatic audit brings us directly to the decisive experiment we ran and what comes next.

---

## Slide 7 — The Decisive Experiment & Prize Proposal (`4:20 – 5:00` | 40s)

Instead of guessing where quantum might win, we went looking for the hardest correlated molecules across 49,115 compounds. An `sp3`-fraction predictor tracks MP2 correlation energy at `ρ = 0.798` held out, and we measured real UHF-versus-B3LYP C–H bond barriers on 26 endpoint molecules: a `24.09 kcal/mol` disagreement, positive on every molecule. Yet when tested against actual ADMET prediction errors, that barrier gap correlates at `ρ = 0.029`, `p = 0.86`, `n = 40`. A property can be quantum-mechanically accurate and still irrelevant to the endpoint. So with prize compute, we propose the only remaining physical test: full `CAS(14e,14o)` Compound I substrate-heme barrier calculations on novel metabolically labile series, gated in advance by our five-control suite. Either barriers clear the bar or the question is closed permanently — and we have already proved we report whichever outcome the data gives. Thank you — I welcome your questions.

---

## Q&A Backup Notes (Do Not Read During 5-Minute Pitch)

- **Q: Why not just use DFT descriptors without a QPU?**  
  - *A:* For most of what we tested, you should — that is our finding. Single-reference DFT does struggle with open-shell multi-reference heme complexes (`BS-UHF` / `CAS` regimes), which is why the roadmap targets correlated barriers. At the descriptor level, genuine PySCF HF/STO-3G values (777 molecules) and MP2 correlation energies (324 molecules) both scored below the classical anchor (`−0.018` and `−0.034` to `−0.047`), while the large 68,845-row matrix held RDKit/SMARTS descriptors (`QC_BLOCK_AUDIT.md`). Do **not** cite the ablation ladder here — Ablation 2's apparent `+0.106` over Ablation 1 is the withdrawn result (on 20 seeds the no-quantum neural head reaches `0.2474` against `0.2572` for the quantum tier).
- **Q: Your classical baseline is below published TDC SOTA — doesn't that invalidate the comparison?**  
  - *A:* It strengthens it. Our best classical anchor trails SOTA by `0.012` to `0.093` across the four endpoints we cite (`CYP2C9` `0.381` vs `0.474`, `Half-Life` `0.526` vs `0.576`). A weaker anchor gives a quantum arm **more** room, not less — and it still produced nothing across `315` pre-registered cells and `891` total cells.
- **Q: So what *is* your claim, if nothing worked?**  
  - *A:* Two things, both verified end-to-end by `verify_headline_numbers.py`. First, a **measurement**: across `891` cells spanning 28 batteries (including PQK, Rydberg, QRC, trainable VQC/QKA, non-unitary LCU/Kraus channels, edge-aware QGAT, geometric-difference scans, ensemble-diversity fusion, low-data, active learning, residual boosting, MI-Hamiltonians, per-atom SOM, and 10-bit DAFT BBBP), zero quantum wins survive Holm correction, and the mechanisms are measured (sample-complexity wall; 2D graph sufficiency; `24 kcal/mol` barrier gaps uncoupled from ADMET at `ρ = 0.03`). Second, a **falsification gate** (`preflight_gate.py` + `check_doc_claims.py` + `verify_headline_numbers.py`) that caught six of our own false positives and three internal defects before submission.
- **Q: How do you handle missing `qc_features` when quantum chemistry fails to converge?**  
  - *A:* `qc_sqd_features.npz` stores an explicit binary `qc_mask` (`uint8`) alongside imputed values, and `QC_BLOCK_AUDIT.md` + guard 7 in `check_doc_claims.py` verify whether `qm_*` columns are actually populated (`777` real PySCF rows vs `0` in `_all.npz`).
- **Q: What happens to shot counts at 50–70 qubits in 2027?**  
  - *A:* Per Kanasugi et al. (`arXiv:2603.22778`) and Schroeder et al. (`arXiv:2610.16379`), brute-force screening is shot-prohibitive, and our `CAS(14e,14o)` calculation shows `11.8M` determinants require `10⁶–10⁸` shots. Any 2027 SQD run must target high-value Compound I substrate fragments and pass the five-control gate.
- **Q: Why these 6 TDC tasks?**  
  - *A:* `CYP3A4`, `CYP2C9`, and `CYP2D6` cover the dominant human hepatic CYP isoforms, while `Clearance_Hepatocyte_AZ`, `Clearance_Microsome_AZ`, and `Half_Life_Obach` capture the downstream whole-cell, microsomal, and in-vivo pharmacokinetic consequences.
