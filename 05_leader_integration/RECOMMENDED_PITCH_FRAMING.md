> # ⛔ SUPERSEDED — DO NOT USE
>
> **Every number in this document is withdrawn.** The headline it recommends
> (+0.106 Half-Life, 5/5 seeds, Holm p=0.012) is the retracted result: the arms
> were trained on differently transformed targets, so the gap measures the
> transform, not quantum chemistry. Corrected value under repeated scaffold
> k-fold: **+0.004 at 6/10 repeats** (`repeated_cv_full.json`).
>
> The document's own "Weakness" note already said most of the lift belongs to the
> neural head (`classical_qw_mtl` gets +0.089 of the +0.106), and its own opening
> constraint records that against the tuned baseline the QC/SQD gain is −0.004.
>
> **Current framing:** `04_pitch_roadmap/slides_content/DECK_7_SLIDES.md`,
> `EVERY_ATTEMPT_VERDICT.md` and `JUDGING_HANDOFF.md`. See those for the live wording;
> this file is history and its numbers are frozen at the date it was written.
>
> **Since this was written the framing changed twice more**, and both changes are
> recorded in `NEGATIVE_RECORD.md`:
> 1. The claim that a fingerprint "cannot recover" electronic reactivity was measured
>    false — Morgan alone reaches 0.5855 / 0.6148 / 0.7368 AUROC on the CYP2C9 / 3A4 /
>    2D6 substrate tasks, and 2D predicts MP2 correlation energy at R² 0.745. 2D is
>    insufficient, not blind.
> 2. The proposal narrowed accordingly: what remains untested is whether *correlated,
>    barrier-quality* electronic structure adds signal mean-field orbitals do not.
>
> Kept only as a record of the framing we considered and rejected.

---

# RECOMMENDED PITCH FRAMING — what you can actually say on slide 1

**Constraint this document answers:** given that (a) only Half-Life_Obach is significant, (b) the macro CI spans zero, (c) the shipped p-values are anti-conservative, (d) the ablation's classical anchor is 0.286 Spearman below the project's own tuned baseline on Half-Life, and (e) against that tuned baseline the QC/SQD gain on Half-Life is −0.004 — what is the most defensible headline?

---

## The single strongest defensible headline

> **"We built a reproducible hybrid quantum-classical pipeline for six coupled ADMET endpoints, and we found one place where it earns its keep: the hardest small-data PK endpoint, human half-life. On Half-Life_Obach our multi-task model improves Spearman rank correlation by 0.106 over a matched single-task anchor — 5 of 5 scaffold seeds positive — and that is the only endpoint where the quantum-informed tier beats its anchor. We report the other five as null."**

**Exact numbers it rests on:**
- Half-Life QC/SQD − classical anchor within the matched ablation pipeline: **Δ = +0.106 Spearman**, per-seed deltas 0.048 / 0.118 / 0.166 / 0.062 / 0.134 → **5/5 positive**, sd 0.049, d/sd = 2.14.
- Molecule-level paired bootstrap (n = 134 distinct held-out molecules, 2,000 resamples): **Δ = +0.136, 95% CI [+0.049, +0.234], p = 0.002 → Holm-adjusted p = 0.012** (survives across 6 tasks).
- Anchor Half-Life Spearman **0.163 → 0.268** with QC/SQD.

**What makes this defensible:** it claims only what the artifacts show, names the endpoint, gives the seed-level consistency, and volunteers the nulls. It does **not** claim uniform improvement, does not claim SOTA, and does not claim the effect is "because quantum" — it claims the quantum-informed tier wins on one endpoint.

**What it must concede out loud (one sentence, in the same breath):** *"The gain is measured against our matched ablation anchor; against our separately-tuned classical baseline the quantum block is neutral on this endpoint, so we present it as a pipeline result, not as evidence that quantum features are necessary."* Reviewers will find F2/F3 in the JSON anyway; saying it first is what makes the rest credible.

---

## Ranked alternatives

### Rank 1 (most defensible): "One hard endpoint, honestly reported"

> **"Quantum-informed multi-task learning improves the hardest small-data PK endpoint — human half-life — by +0.106 Spearman across 5/5 scaffold seeds, and we report the other five endpoints as null."**

- **Rests on:** Half-Life Δ +0.106 (5/5 seeds), molecule-level Holm p = 0.012.
- **Strength:** survives molecule-level multiplicity correction; seed-consistent; names a falsifiable endpoint.
- **Weakness:** does not survive seed-level Holm (0.052) or a fair tuned comparator (−0.004); a sharp reviewer will ask "compared to what?" — pre-empt with the concession above.
- **Verdict:** **use this.** It is the only framing where every number on slide 1 is in `rigor_report.json`.

### Rank 2: "Mechanistically-motivated features for the small-data PK endpoint"

> **"Electronic-structure and reservoir features act as a physics inductive bias where classical fingerprints are weakest: on Half-Life_Obach — our lowest-signal endpoint under a matched anchor — they lift Spearman from 0.163 to 0.268, a +0.106 gain consistent across all five scaffold seeds. The effect is endpoint-specific, and we say so."**

- **Rests on:** same +0.106 / 5-of-5, plus the mechanism story (Half-Life has the lowest classical baseline of the six, 0.163, so it is where an inductive bias has the most headroom).
- **Strength:** the "hardest endpoint" framing is real — Half-Life *is* the weakest classical endpoint in the ablation, so a gain there is the most interesting place to find one.
- **Weakness:** the mechanism is asserted, not ablated: `classical_qw_mtl` (neural head, no quantum features) already gets +0.089 of the +0.106, so most of the lift is the multi-task head, not the quantum physics. If you say "physics inductive bias" a reviewer can reply "no — it's the neural head."
- **Verdict:** usable **only** if the sentence "most of this comes from the multi-task head; the quantum block adds +0.017 ± 0.042" is on the same slide. Otherwise it overclaims.

### Rank 3 (least defensible — do not use): "Quantum advantage across ADMET"

> **"Quantum-enhanced ADMET improves prediction across six endpoints."**

- **Rests on:** nothing — the macro CI [−0.0188, +0.0651] spans zero, and 5 of 6 tasks are null or negative.
- **Why it fails:** a reviewer who opens `ablation_results.json` sees the macro CI spans zero and the "best tier" is below the anchor on CYP2D6, Half-Life (as printed) and Microsome. This framing converts a defensible single-endpoint result into an indefensible portfolio claim.
- **Verdict:** **delete any language resembling this.**

---

## Slide-1 wording, ready to paste

**Headline (Rank 1):**
> **CytoQ-ADMET: a reproducible hybrid quantum-classical engine for coupled ADMET — with one honest win on the hardest endpoint.**

**Three bullets that survive review:**

- **What we built:** a 3-channel pipeline (classical anchor + HF/STO-3G electronic descriptors + simulated Rydberg/Floquet reservoirs) feeding a coupled 6-task head, evaluated on 2,477 real TDC molecules across 5 scaffold seeds with a molecule-level paired bootstrap.
- **What we found:** the quantum-informed tier improves **Half-Life_Obach** by **+0.106 Spearman** (0.163 → 0.268), positive on **5/5 seeds**, Holm-significant at the molecule level (**p = 0.012**). The other five endpoints are null; we report them as null.
- **What we do not claim:** uniform improvement, SOTA, or that quantum features are necessary — against our separately-tuned classical baseline the quantum block is neutral on Half-Life. The value is a reproducible pipeline and an honest single-endpoint signal, not a quantum advantage.

---

## What each slide must say (one line each)

| Slide | Required change to stay defensible |
|---|---|
| 1 | Use the Rank-1 headline; replace "12-qubit NISQ hardware" with "12-qubit GPU statevector simulator". |
| 2 | Delete "QC/SQD carries the largest SHAP share on CYP substrates" (qc_sqd is 4th–6th of 6). Keep the "inductive bias where fingerprints are weakest" framing only with the +0.106 number attached. |
| 3 | Mark "zero barren plateaus, zero variational loops" as *by construction, not measured*; drop `bloqade-analog 0.16.9` (not installed); say the 54-dim QC block is HF/STO-3G (66.9% coverage), with SQD in separate validator benchmarks. |
| 4 | **Rebuild the table on one protocol.** Either all-Team-1 (log1p baselines) or all-Team-3 (ablation), never one column of each. Remove the "best tier" column where it is below the anchor (CYP2D6, Half-Life, Microsome). Show Half-Life as: baseline 0.527; matched anchor 0.163; QC/SQD 0.268; tuned + QC/SQD 0.448. |
| 5 | Delete "paired with bootstrap 95% CIs" at 25% (none exists); say the delta (+0.023) is smaller than the anchor's seed std (0.025). |
| 6 | "qBraid GPU statevector simulator + local CUDA-Q GPU"; delete "sub-millisecond"; say the Rydberg/Aquila analog program was specified but not run. |
| 7 | "48–70 qubit (2027)"; keep `CAS(63,58)` as a literature target; Phase-1 milestone is a **matched-anchor, single-endpoint** result, not "uniform improvement". |

---

## The one-sentence Q&A answer to keep in your pocket

> *"Half-Life is the only endpoint where our quantum-informed tier is consistently positive — 5 of 5 seeds, +0.106 Spearman, molecule-level Holm p = 0.012 — and it is measured against our own matched anchor; against our separately-tuned classical baseline the quantum block is neutral on that endpoint, which is exactly why we report one endpoint and five nulls rather than claiming a broad advantage."*

That sentence is true against every artifact in the repo. Nothing stronger is.
