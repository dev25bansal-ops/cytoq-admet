# CytoQ-ADMET — 5-Minute Speaker Script (Dec 7 Quantum Developer Day)

**Submission deadline:** Dec 2, 2026, 11:59 PM CT · **Judging:** Dec 3 · **Winners notified:** Dec 4 · **This talk:** Dec 7, Quantum Developer Day  
**Target Spoken Length:** 700 words at 140 WPM = 5:00. Per-slide budgets sum to 700.  
**Note on Live Results:** All figures below are verified against committed artifacts via `verify_headline_numbers.py` and `check_doc_claims.py`.

---

## Slide 1 — Title & Executive Hook (`0:00 – 0:35` | 35s | 82w)

Good morning. CytoQ-ADMET is a falsification protocol for quantum advantage in ADMET prediction, built for Excelsior Labs. Promising hits fail on Cytochrome P450 metabolism, clearance, and half-life, and classical ML treats these as 2D graph matching — missing the open-shell electronic physics that governs heme catalysis. Our proposal is that advantage, if it exists, must come from that electronic structure, not from re-weighting the same fingerprint. We ship the acceptance gate any such claim must pass, validated across 1097 cells in 39 batteries with zero surviving wins.

> *Transition:* Let me start with what we measured, and why it is credible.

---

## Slide 2 — The Proposed Path to Advantage (`0:35 – 1:25` | 50s | 117w)

Our proposal is to predict metabolic liability from correlated electronic structure rather than 2D topology. CYP450 oxidation runs through Compound I, an open-shell iron-oxo radical cation whose near-degenerate spin states need a 63-electron, 58-orbital active space. No 12-qubit machine reaches that, and we do not pretend otherwise. The claim is narrow, testable, and carries a predicted size: a barrier-quality descriptor should clear the best classical anchor by five to ten AUROC points on the nine endpoints that have headroom, and move nothing on the other five. Both halves are falsifiable. We state it that way because it can fail.

The gate is five controls: one shared target transform, repeated scaffold folds, per-endpoint coverage, a matched-width random control, and a learnability check. Six of our own results died there.

> *Transition:* Here is how that turns into a reproducible pipeline.

---

## Slide 3 — Architecture (`1:25 – 2:10` | 45s | 105w)

We built a strict dual-environment pipeline separating classical TDC exports from the quantum stack. Three channels feed one coupled multi-task head: a classical anchor of Morgan fingerprints plus RDKit descriptors; a reactivity block with explicit availability masks — where our audit found the large 68,845-row matrix carries classical descriptors while genuine PySCF values cover 777 molecules; and neutral-atom Rydberg and Floquet reservoirs. We also reconstructed Benson's MI-Hamiltonian method and, on our folds, it improved zero of nine tasks.

> *Transition:* Let us look at what this delivers across six coupled endpoints.

---

## Slide 4 — Real-World Impact (`2:10 – 2:55` | 45s | 105w)

CYP3A4, CYP2C9 and CYP2D6 substrate liabilities drive hepatocyte clearance, microsome clearance and systemic half-life. Training all six TDC scaffold-split tasks jointly turns isolated alerts into one metabolic stability decision surface. On TDC leaderboards classical SOTA remains challenging — 0.667 AUROC on CYP3A4, 0.474 AUPRC on CYP2C9. Across 20 independent scaffold folds with matched preprocessing, adding the reactivity block moves half-life by 0.004 Spearman, CYP2C9 by 0.011 AUPRC, CYP3A4 by −0.001 AUROC. No task shows a reliable gain.

> *Transition:* Even more important is how the model behaves with scarce data.

---

## Slide 5 — Low Data & Interpretability (`2:55 – 3:40` | 45s | 105w)

Here is what we measured and what we withdrew. We first saw descriptors improve half-life by 0.029 across five splits. That comparison had two defects: one arm used a different target transform, and the five splits shared a single fixed test set. Corrected with repeated scaffold folds, the effect falls to 0.004 with six of ten repeats positive — we report that as null. We also tested the low-data hypothesis directly: 116 cells from forty to six-forty samples, negative at every size. A small-data quantum advantage is not where the win is.

> *Transition:* Any quantum proposal must survive a hardware cost audit.

---

## Slide 6 — Hardware Reality Check (`3:40 – 4:20` | 40s | 93w)

We execute twelve-qubit circuits on qBraid's simulator and on CUDA-Q over a local RTX 5060 — three thousand seventy-two of three thousand seventy-two shots in the target particle-number sector, which confirms the gates reached hardware cleanly. Auditing the SQD metric honestly: the shipped ansatz carries 488.8 kilocalorie error at that shot count, where uniform random sampling over the same 225-state sector hits zero. Our earlier "exact energy" claim was a full-support tautology and is retracted. Our reservoir gain matched its random-width control.

> *Transition:* That audit brings us to the decisive experiment.

---

## Slide 7 — The Decisive Experiment & Proposal (`4:20 – 5:00` | 40s | 93w)

Rather than guess, we searched for the hardest correlated molecules across 49,115 compounds. An sp3-fraction predictor tracks MP2 correlation energy at 0.798 held out, and real C–H barriers disagree by 24 kilocalories across 26 endpoint molecules — every one positive. Yet that gap correlates with ADMET prediction error at only 0.029, p equals 0.86, n equals 40. A property can be accurate and still irrelevant. We also measured whether there was room to win: across five classical families AUC moves by 0.041 over the simplest model, exceeding the noise floor on nine of fourteen endpoints. So saturation is not our explanation — and the proposal is testable: a predicted 0.03 to 0.08 effect sits above the measured minimum detectable effect of 0.014 to 0.032. With prize compute we would run full Compound I barrier calculations, gated by the same five controls. Either they clear the bar, or the question closes permanently. Thank you.

---

## Q&A Backup Notes (Do Not Read During 5-Minute Pitch)

- **Q: Why not just use DFT descriptors without a QPU?**  
  - *A:* For most of what we tested, you should — that is our finding. At the descriptor level, genuine PySCF HF/STO-3G values (777 molecules) and MP2 correlation energies (324 molecules) both scored below the classical anchor (`−0.018` and `−0.034` to `−0.047`), while the large matrix held RDKit/SMARTS descriptors (`QC_BLOCK_AUDIT.md`). Do not cite the ablation ladder: Ablation 2's apparent +0.106 is the withdrawn result.
- **Q: Your baseline is below published SOTA — doesn't that invalidate the comparison?**  
  - *A:* It strengthens it. A weaker anchor gives a quantum arm more room, and we measured that room at 0.046 AUC against a 0.032 noise floor. It had that room and still produced nothing across 1097 cells. The limitation to admit is that our absolute numbers are not competitive; the controlled comparison is what the negative rests on.
- **Q: So what is your claim, if nothing worked?**  
  - *A:* Two things. A measurement: across 1097 cells in 39 batteries no quantum component survived matched controls, and the mechanisms are named — sample-complexity wall, 2D graph sufficiency, and barriers uncorrelated with ADMET at 0.029. And a gate: five controls that caught six of our own false positives before submission.
- **Q: How do you handle missing features when quantum chemistry fails?**  
  - *A:* An explicit binary `qc_mask` alongside imputed values, and guard 7 in `check_doc_claims.py` verifies whether `qm_*` columns are actually populated — 777 real rows against zero in the large matrix.
- **Q: What happens to shot counts at 50–70 qubits?**  
  - *A:* Brute-force screening is shot-prohibitive: the proposed space needs 10⁶–10⁸ shots against 1,024 available. Any 2027 run must target high-value fragments and pass the gate.
- **Q: Why these six tasks?**  
  - *A:* CYP3A4, CYP2C9 and CYP2D6 cover the dominant hepatic isoforms; the three clearance and half-life tasks capture the downstream pharmacokinetic consequences.
