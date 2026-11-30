# CytoQ-ADMET — 5-Minute Speaker Script (Dec 7 Quantum Developer Day)

**Submission deadline:** Dec 2, 2026, 11:59 PM CT · **Judging:** Dec 3 · **Winners notified:** Dec 4 · **This talk:** Dec 7, Quantum Developer Day  
**Target Spoken Length:** 700 words at 140 WPM = 5:00. Per-slide budgets sum to 700.  
**Note on Live Results:** All figures below are verified against committed artifacts via `verify_headline_numbers.py` and `check_doc_claims.py`.

---

## Slide 1 — Title & Executive Hook (`0:00 – 0:36` | 36s | 88w)

Good morning. CytoQ-ADMET is a falsification protocol for quantum advantage in ADMET prediction, built for Excelsior Labs. Promising hits fail on Cytochrome P450 metabolism, clearance, and half-life. The obvious hypothesis is that quantum chemistry would predict this better than 2D structure — and across 1238 cells in 42 batteries, with matched controls on both sides, nothing survived. We ship the acceptance gate any such claim must pass, and we will show you where our own premise broke under it.

> *Transition:* Let me start with what we measured, and why it is credible.

---

## Slide 2 — The Proposed Path to Advantage (`0:36 – 1:27` | 51s | 124w)

Our proposal predicts metabolic liability from correlated electronic structure. CYP450 oxidation runs through Compound I, an open-shell iron-oxo radical cation whose near-degenerate spin states need a 63-electron, 58-orbital active space. No 12-qubit machine reaches that; we do not pretend otherwise. And we should correct our own framing here: a Morgan fingerprint alone already reaches 0.5855 to 0.7368 AUROC on the CYP substrate tasks, so 2D is insufficient, not blind. The claim is a bar, not a forecast — nine AUROC points over the best classical anchor, above the eight-point gap we measured for selection inflation. Every effect we measured sits below it, ours included.

The gate is five controls: one shared target transform, repeated scaffold folds, per-endpoint coverage, a matched-width random control, and a learnability check. Six of our own results died there.

> *Transition:* Here is how that turns into a reproducible pipeline.

---

## Slide 3 — Architecture (`1:27 – 1:54` | 27s | 65w)

We built a dual-environment pipeline separating classical TDC exports from the quantum stack. Three channels feed one multi-task head: a Morgan-plus-RDKit classical anchor; a reactivity block with explicit availability masks — our audit found the large matrix carries classical descriptors while genuine PySCF values cover 777 molecules; and Rydberg and Floquet reservoirs. We also reconstructed Benson's MI-Hamiltonian method: it improved zero of nine tasks.

> *Transition:* Let us look at what this delivers across six coupled endpoints.

---

## Slide 4 — Real-World Impact (`1:54 – 2:26` | 32s | 78w)

CYP3A4, CYP2C9 and CYP2D6 substrate liabilities drive hepatocyte clearance, microsome clearance and systemic half-life. Training all six TDC scaffold-split tasks jointly turns isolated alerts into one metabolic stability decision surface. On TDC leaderboards classical SOTA remains challenging — 0.667 AUROC on CYP3A4, 0.474 AUPRC on CYP2C9. Across 20 independent scaffold folds with matched preprocessing, adding the reactivity block moves half-life by 0.004 Spearman, CYP2C9 by 0.011 AUPRC, CYP3A4 by −0.001 AUROC. No task shows a reliable gain.

> *Transition:* Even more important is how the model behaves with scarce data.

---

## Slide 5 — Low Data & Interpretability (`2:26 – 3:00` | 33s | 80w)

Here is what we measured and withdrew. We first saw descriptors improve half-life by 0.029 across five splits — a comparison with two defects: one arm used a different target transform, and the splits shared one test set. Corrected with repeated scaffold folds the effect falls to 0.004, six of ten repeats positive: null. The low-data hypothesis, tested directly at 116 cells from forty to six-forty samples, is negative at every size.

> *Transition:* Any quantum proposal must survive a hardware cost audit.

---

## Slide 6 — Hardware Reality Check (`3:00 – 3:34` | 34s | 83w)

We execute twelve-qubit circuits on qBraid's simulator and on CUDA-Q over a local RTX 5060 — three thousand seventy-two of three thousand seventy-two shots in the target particle-number sector, which confirms the gates reached hardware cleanly. Auditing the SQD metric honestly: the shipped ansatz carries 488.8 kilocalorie error at that shot count, where uniform random sampling over the same 225-state sector hits zero. Our earlier "exact energy" claim was a full-support tautology and is retracted. Our reservoir gain matched its random-width control.

> *Transition:* That audit brings us to the decisive experiment.

---

## Slide 7 — The Decisive Experiment & Proposal (`3:34 – 4:26` | 52s | 125w)

Rather than guess where advantage could live, we measured. Across 49,115 compounds an sp3 predictor tracks MP2 at 0.798 held out, and real C-H barriers disagree by 24 kilocalories — yet that gap reaches ADMET error at only 0.029 — and at forty molecules we could only detect 0.43, so it excludes a large coupling, not any coupling. We then found our one positive: equally tuned, a seven-qubit reservoir beats tuned classical reservoirs on synthetic nonlinear targets, eight of eight on two targets. Then we tested transfer. On the three real endpoints with most headroom it wins ten of forty-five folds, zero of fifteen on DILI. It does not travel — the gate working. The proposal stands: Compound I barriers, same five controls, and either they clear the bar or the question closes. Thank you.

---

## Q&A Backup Notes (Do Not Read During 5-Minute Pitch)

- **Q: Why not just use DFT descriptors without a QPU?**  
  - *A:* For most of what we tested, you should — that is our finding. At the descriptor level, genuine PySCF HF/STO-3G values (777 molecules) and MP2 correlation energies (324 molecules) both scored below the classical anchor (`−0.018` and `−0.034` to `−0.047`), while the large matrix held RDKit/SMARTS descriptors (`QC_BLOCK_AUDIT.md`). Do not cite the ablation ladder: Ablation 2's apparent +0.106 is the withdrawn result.
- **Q: Your baseline is below published SOTA — doesn't that invalidate the comparison?**  
  - *A:* It strengthens it. A weaker anchor gives a quantum arm more room, and we measured that room at 0.046 AUC against a 0.032 noise floor. It had that room and still produced nothing across 1129 cells. The limitation to admit is that our absolute numbers are not competitive; the controlled comparison is what the negative rests on.
- **Q: So what is your claim, if nothing worked?**  
  - *A:* Two things. A measurement: across 1238 cells in 42 batteries no quantum component survived matched controls **on ADMET**, and the mechanisms are named — sample-complexity wall, 2D graph sufficiency, and barriers uncorrelated with ADMET at 0.029 — with the caveat that n = 40 detects only |r| ≥ 0.43, so that null rules out a large coupling, not any coupling. Two bounded positives exist off that ground, and we report both because a gate that has never passed anything is not a gate. First: equally tuned, a 7-qubit reservoir beats tuned classical reservoirs on synthetic nonlinear targets, replicates 20 of 24 on fresh seeds, then **fails when moved to real endpoints** — 10 of 45 folds, zero of 15 on DILI. Second, measured this week: the quantum kernel's increment over a matched classical kernel is real on real molecules — plus 0.043 AUC in 79 of 80 cells — and on DYRK1A, where the paper made its claim, that increment lifts the kernel family past gradient boosting at 15% of the claimed size, significant only under the less strict split. On ADMET the same kernel family loses 0 of 80 cells to gradient boosting, so neither positive travels. And second — the gate itself: five controls that each caught one of our own false results before submission.
- **Q: Could you have missed a real quantum effect?**  
  - *A:* Yes, and here is the bound. A null is only informative down to the effect the design could detect. Across our 14 ADMET endpoints the minimum detectable effect ranges from 0.014 to 0.082 AUC, median 0.027. So the accurate claim is that no quantum component produced a gain larger than about 0.03 AUC — a real effect of +0.01 or +0.02 would have been invisible to every battery we ran. We state that bound rather than saying "no advantage," because the second overstates what 1,097 cells bought.
- **Q: How do you handle missing features when quantum chemistry fails?**  
  - *A:* An explicit binary `qc_mask` alongside imputed values, and guard 7 in `check_doc_claims.py` verifies whether `qm_*` columns are actually populated — 777 real rows against zero in the large matrix.
- **Q: What happens to shot counts at 50–70 qubits?**  
  - *A:* Brute-force screening is shot-prohibitive: the proposed space needs 10⁶–10⁸ shots against 1,024 available. Any 2027 run must target high-value fragments and pass the gate.
- **Q: Why these six tasks?**  
  - *A:* CYP3A4, CYP2C9 and CYP2D6 cover the dominant hepatic isoforms; the three clearance and half-life tasks capture the downstream pharmacokinetic consequences.
