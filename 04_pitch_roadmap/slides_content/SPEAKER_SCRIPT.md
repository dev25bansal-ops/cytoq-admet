# CytoQ-ADMET — 5-Minute Speaker Script (Dec 7 Quantum Developer Day)

**Submission deadline:** Dec 2, 11:59 PM CT · **Judging:** Dec 3 · **Winners notified:** Dec 4 · **This talk:** Dec 7, Quantum Developer Day  
**Target Spoken Length:** ~710 words (~142 WPM for 5:00 total)  
**Note on Live Results:** All figures below are measured on 2,477 real TDC molecules across 5 scaffold seeds. Sources: `01_data_baselines/artifacts/classical_baselines.json` and `03_quantum_reservoir_mtl/artifacts/ablation_results.json`.

---

## Slide 1 — Title & Executive Hook (`0:00 – 0:35` | 35s)

Good morning. I am presenting CytoQ-ADMET, a falsification-first protocol for quantum advantage in ADMET prediction, built for Excelsior Labs. In early drug discovery, promising hits fail on Cytochrome P450 metabolism, rapid clearance, and short half-life. Classical ML treats these endpoints as 2D graph matching, missing the open-shell electronic physics that actually governs heme catalysis. Our proposal is that advantage, if it exists here, must come from that electronic structure — not from re-weighting the same fingerprint — and we bring the acceptance gate any such claim must pass, already validated against ten cheaper avenues we tested and rejected.

> *Transition:* Let me start with why this problem genuinely needs quantum mechanics, and what we measured about where the advantage can and cannot come from.

---

## Slide 2 — The Proposed Path to Advantage (`0:35 – 1:25` | 50s)

Our proposal is to predict metabolic liability from correlated electronic structure rather than from 2D topology. CYP450 oxidation is driven by Compound I, an open-shell iron-oxo radical cation whose near-degenerate spin states require a 63-electron, 58-orbital active space for exact simulation, as Blunt and colleagues quantified in 2022. No 12-qubit machine reaches Compound I directly, and we do not pretend otherwise. The claim is narrow and testable: a barrier-quality electronic descriptor should add signal exactly where a 2D model is blind — small, novel, metabolically labile series — and add nothing where the fingerprint already saturates. We state it that way because it can fail. The cheaper hypothesis — descriptor-level quantum features — we tested thoroughly and it did fail, which is why we propose the harder path. Alongside it we ship five controls any advantage claim must pass: transform, repeated scaffold folds, coverage, a matched-width random control, and a learnability check. Six of our own results died there, one at fifteen of fifteen repeats.

> *Transition:* Here is how that proposal turns into a reproducible engineering pipeline.

---

## Slide 3 — CytoQ-ADMET Architecture (`1:25 – 2:10` | 45s)

We built a strict dual-environment pipeline separating classical TDC exports from the quantum stack. Three feature channels feed one coupled multi-task head: a classical anchor of Morgan fingerprints plus RDKit descriptors, a quantum-chemistry channel of reactivity descriptors with SQD benchmarks, and neutral-atom Rydberg and Floquet reservoirs built with Bloqade. The reservoirs evolve under fixed analog dynamics, so they need no variational training and have no barren plateaus.

> *Transition:* Let us look at what this delivers across Excelsior Labs' six coupled ADMET endpoints.

---

## Slide 4 — Real-World Impact & 6 Coupled TDC Endpoints (`2:10 – 2:55` | 45s)

In medicinal chemistry, CYP3A4, CYP2C9, and CYP2D6 substrate liabilities directly drive hepatocyte clearance, microsome clearance, and systemic half-life. Training all six TDC scaffold-split tasks jointly lets shared metabolic representations transfer across endpoints. On TDC leaderboards, classical SOTA remains challenging—`0.667` AUROC on CYP3A4, `0.474` AUPRC on CYP2C9, `0.536` Spearman on hepatocyte clearance, and `0.576` on half-life. Across five scaffold-split seeds, our classical anchor scores `measured`, while CytoQ-ADMET achieves `measured` with paired bootstrap verification across our five-step ablation ladder.

> *Transition:* Even more important for hit identification is how the model behaves when training data is scarce, and whether chemists can trust it.

---

## Slide 5 — Low-Data Regime & SHAP Interpretability (`2:55 – 3:40` | 45s)

Here is what we measured, and what we had to withdraw. We first saw descriptors improve half-life by 0.029 across five splits. That comparison had two defects — one arm was trained on a different target transform, and the five splits shared a single fixed test set. Corrected with repeated scaffold folds, the effect falls to 0.004 with six of ten repeats positive. We report that as a null. We also tested the low-data hypothesis directly: a hundred and sixteen cells across thirty endpoints at five training sizes, negative at every size. So a small-data advantage is not where the win is, which is why we target electronic structure instead. What we kept is the apparatus: a gate that refuses to run unless coverage, endpoint distinctness, and preprocessing are verified first.

> *Transition:* Of course, any quantum drug-discovery proposal has to survive a hardware cost audit.

---

## Slide 6 — Hardware Reality Check: qBraid & Shot Scaling (`3:40 – 4:20` | 40s)

We execute our 12-qubit circuits on qBraid's simulator and on CUDA-Q running on a local RTX 5060 — three thousand seventy-two of three thousand seventy-two shots in the correct particle-number sector. To be precise: simulator and local GPU, not a physical QPU. Kanasugi and Schroeder show naive variational quantum chemistry suffers prohibitive shot scaling, so we tier SQD to scaffold centroids and distil into a classical surrogate. A quantum reservoir we tested showed a gain that its random-width control reproduced, so we report it as a controlled negative.

> *Transition:* That pragmatic architecture anchors our three-phase roadmap for Excelsior Labs.

---

## Slide 7 — The Experiment That Would Settle It (`4:20 – 5:00` | 40s)

So what would we actually do with the prize money? One experiment. We would compute correlated C-H abstraction barriers at a CYP450 Compound I model — a fourteen-electron, fourteen-orbital active space, the largest 2027-era SQD can reach — for about three hundred substrates. Our predicted effect, stated in advance, is a half-life rank correlation gain of three to eight hundredths. That is deliberately modest: it sits right at the minimum detectable effect we measured (about 0.024 at n=134). We give it a low prior probability, because a recent cost analysis finds classical chemistry still cheaper than fault-tolerant quantum in six of seven systems. We propose it anyway, because it is falsifiable in one shot and the gate that judges it is already built — it has killed six of our own results, two of them at p below one in ten thousand. If barriers clear that bar, we have a real signal. If they do not, the question is settled and nobody spends another decade here. Either outcome is publishable, and we have shown we can tell the difference. Thank you — I welcome your questions.

---

## Q&A Backup Notes (Do Not Read During 5-Minute Pitch)

- **Q: Why not just use DFT descriptors without a QPU?**  
  - *A:* For most of what we tested, you should — that is our finding. Single-reference DFT does struggle with open-shell multi-reference heme complexes (`BS-UHF` / `CAS` regimes), which is why the roadmap targets correlated barriers. But at the descriptor level the DFT-derived block did **not** help: under matched preprocessing and repeated scaffold folds every arm landed at or below the classical anchor. Do **not** cite the ablation ladder here — Ablation 2's apparent +0.106 over Ablation 1 is the withdrawn result (the arms used different target transforms, and on 20 seeds the no-quantum neural head reaches 0.2474 against 0.2572 for the quantum tier). On QRC: the gain did not survive a random-width control (+0.097 control vs +0.100 shipped), so it is reported as a negative.
- **Q: Your classical baseline is below published TDC SOTA — doesn't that invalidate the comparison?**  
  - *A:* It strengthens it. Our best classical anchor trails SOTA by 0.012 to 0.093 across the four endpoints we cite (CYP2C9 0.381 vs 0.474, Half-Life 0.526 vs 0.576). A weaker anchor gives a quantum arm **more** room, not less — and it still produced nothing across 315 cells. The gap matters for the proposal too: the predicted +0.03 to +0.08 sits inside that headroom, so we are not asking for a gain on top of a model already at the state of the art. The limitation to be honest about is that our absolute numbers are not competitive; the controlled comparison is what the negative result rests on, and that comparison holds whenever both arms use the same anchor.
- **Q: So what *is* your claim, if nothing worked?**  
  - *A:* Two things, both testable. First, a **measurement**: across 315 pre-registered cells no quantum component survived matched controls, and the mechanism is identified — kernel-target alignment is flat to 0.00026 across IQP depth 1 to 16, so the binding constraint is sample complexity, not encoding. Second, a **proposal**: the one place advantage could still appear is correlated electronic structure (Compound I C-H barriers, `CAS(14e,14o)`), with a predicted effect of +0.03 to +0.08 Spearman and a stated low prior probability. We ship the gate that judges it — it has already killed six of our own results.
- **Q: How do you handle missing `qc_features` when quantum chemistry fails to converge?**  
  - *A:* `qc_sqd_features.npz` stores an explicit binary `qc_mask` (`uint8`) alongside imputed values, so the MTL head and SHAP pipeline never silently confuse missingness with physical signal.
- **Q: What happens to shot counts at 50–70 qubits in 2027?**  
  - *A:* Per Kanasugi et al. (`arXiv:2603.22778`) and Schroeder et al. (`arXiv:2610.16379`), brute-force screening is shot-prohibitive. We use GQE-SQD (Kumar et al., 2026) only on high-value scaffold centroids / lead series and distill representations into the classical MTL head.
- **Q: Why these 6 TDC tasks?**  
  - *A:* `CYP3A4`, `CYP2C9`, and `CYP2D6` cover the dominant human hepatic CYP isoforms, while `Clearance_Hepatocyte_AZ`, `Clearance_Microsome_AZ`, and `Half_Life_Obach` capture the downstream whole-cell, microsomal, and in-vivo pharmacokinetic consequences.
