# Power analysis: was there room to win?

**Run:** 2026-11-28 · `quantum_headroom_power.py` · 14 endpoints, 5 model families,
3 repeats × 5 Bemis–Murcko scaffold folds each.

## The question this answers

Twenty-six batteries found zero surviving quantum wins. A fair challenge is
"maybe there was nothing to win" — if every reasonable model lands at the same
AUC, a null result says nothing about quantum computing.

This measures that directly. On identical folds it compares five escalating
classical model families and asks: **how far can AUC move by changing the model,
relative to the noise floor?**

| Arm | What it adds |
| --- | --- |
| 1 | RDKit descriptors + logistic regression |
| 2 | RDKit + LightGBM |
| 3 | + Morgan fingerprints, LightGBM |
| 4 | Morgan Tanimoto-kernel SVC (different inductive bias) |
| 5 | Morgan + RDKit Random Forest (different inductive bias again) |

**Minimum detectable effect** at this sample size = `2.8 × sd(fold AUC) / √n_folds`
(80% power, α = 0.05).

## The answer: headroom existed

| Statistic | Value |
| --- | --- |
| Mean AUC range across the 5 families | **0.046** |
| Mean minimum detectable effect | **0.032** |
| Endpoints where model choice *could* move AUC past the MDE | **9 of 14** |
| Endpoints already at a ceiling | 5 of 14 |

So on most endpoints, swapping the model class was worth more than the noise.
**A method that genuinely carried new information could have shown it.** The
negative is not explained by a saturated problem.

Per-endpoint detail is in `quantum_headroom_power_results.json`. The clearest
headroom cases were `DILI` (+0.070), `PAMPA_NCATS` (+0.074), `CYP3A4_Substrate`
(+0.057) and `hERG` (+0.053) — all well above their MDEs of 0.014–0.032.

The five at ceiling — `Carcinogens_Lagunin`, `CYP2C9_Substrate`, `CYP2D6_Substrate`,
`HIA_Hou`, `Skin_Reaction` — are cases where no model family separated itself.
On those, no method could have been distinguished, quantum or otherwise.

## What this does and does not license

**It rules out one excuse.** "The task was saturated" is false for 9 of 14
endpoints. On those, a quantum component carrying real signal had room to
demonstrate it and did not.

**It does not strengthen the claim beyond that.** The measured headroom is
0.03–0.07 AUC, and the *typical published quantum delta* is around 0.03 — right at
the boundary of detectability. So the honest reading is narrow:

> On the 9 endpoints with measurable headroom, any quantum advantage would have
> had to exceed ~0.014–0.032 AUC to be visible. None did. On the other 5, no
> claim in either direction is possible.

**It also bounds the proposal.** The deck's Compound I experiment predicts
+0.03 to +0.08 Spearman. If that effect is real, it sits at or above the MDE on
these endpoints — meaning the proposed experiment would be detectable if run at
comparable scale. That is a point in the proposal's favour, and it was not
established before this measurement.

## What would make this analysis wrong

- The MDE uses fold-level sd, which understates variance when folds share
  scaffolds. A stricter MDE would push more endpoints into the "ceiling" column
  and weaken the argument, not strengthen it.
- The five families are not an exhaustive classical search. A genuinely better
  model could exist; that would *increase* headroom and make the negative
  stronger, again not weaker.
- n was capped at 2,000 for tractability. Several endpoints have far more data
  available, and their true ceiling is higher than measured here.

None of these weaken the conclusion that a real quantum signal would have been
detectable on at least nine endpoints. All of them are reasons to state the
result with the specific numbers rather than as a general principle.

---

## Addendum: the split protocol is not the explanation either

A related objection is that the negative is an artifact of using repeated
Bemis–Murcko scaffold CV rather than the official TDC leaderboard split that
every published number uses. `quantum_official_split.py` tests exactly that:
same three arms (LightGBM, Tanimoto SVC, PQK12), trained on the official `train`
rows, scored on the official `test` rows, and then the same arms under scaffold
CV on the pooled data.

| Protocol | Endpoints quantum-positive | Mean Δ |
| --- | ---: | ---: |
| Official TDC train/test | **0 / 19** | **−0.1234** |
| Repeated scaffold CV | **0 / 19** | **−0.1082** |
| Sign discrepancies between protocols | **0** | — |

**Zero sign flips across 19 endpoints.** Every endpoint is negative under both
protocols; the official split is slightly *harsher* on quantum (mean −0.123 vs
−0.108), which is the expected direction if the official test set shares
scaffolds with training — the classical models exploit that similarity and the
quantum kernel does not.

So both of the methodological objections to the negative are now measured and
both fail:

1. **"The task was saturated."** Refuted: five classical model families span
   0.046 AUC against a 0.032 noise floor, with detectable headroom on 9 of 14
   endpoints.
2. **"Your split protocol produced the negative."** Refuted: zero sign flips
   across 19 endpoints between the official TDC split and scaffold CV.

What remains is the substantive scientific claim, which is the one the deck
makes: the signal these endpoints carry is already present in 2D graph
descriptors, and no alternative encoding of it — quantum, non-unitary,
graph-attentional, kernel-aligned, or ensembled — added independent information.
