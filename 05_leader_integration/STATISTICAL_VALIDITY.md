# CytoQ-ADMET: Statistical Validity Assessment

**Date:** 2026-11-25
**Verdict:** the performance claims must be **descriptive**, not inferential.
The direction of the effect is consistent; the statistical power is not there.

---

## 1. A methodology bug was found and fixed

`evaluate_ablations.py` pooled the 5 scaffold splits into a single resample:

```python
# line 781-783, original
y_all = np.concatenate([heldout_preds[base_tier][s][spec.name][0] for s in seeds])
```

Half-Life's test set is **134 molecules per seed**, so pooling produced `n_test = 670`
and treated 5 correlated splits as one independent sample. This narrowed every
confidence interval.

**Fixed:** the evaluator now bootstraps *within* each seed and reports
`per_seed_bootstrap`, `per_seed_delta_median`, `n_seeds_with_positive_delta`, and
`robust_across_seeds`. The pooled fields are retained but carry an explicit
`pooling_note` warning. Output: `ablation_results_perseed.json`.

## 2. What the corrected numbers show (QC/SQD tier vs classical anchor)

| Task | Pooled Δ | Per-seed median | Seeds positive | Wilcoxon p | Holm adj. p |
| --- | ---: | ---: | :---: | ---: | ---: |
| Half-Life | +0.101 | **+0.122** | **5/5** | 0.031 | 0.188 |
| CYP2C9 Substrate | +0.043 | +0.068 | 4/5 | 0.063 | 0.250 |
| CYP3A4 Substrate | +0.026 | +0.009 | 4/5 | 0.094 | 0.281 |
| CYP2D6 Substrate | +0.002 | +0.007 | **5/5** | 0.031 | 0.188 |
| Clearance Hepatocyte | −0.016 | +0.008 | 3/5 | 0.688 | 1.000 |
| Clearance Microsome | −0.014 | −0.010 | 1/5 | 0.906 | 1.000 |

**Nothing survives Holm correction.** The minimum attainable Wilcoxon p-value
with n=5 signed ranks is 2⁻⁵ = 0.031, so the smallest Holm-adjusted value
possible across 6 tests is 0.031 × 6 = 0.188. **Five seeds cannot produce a
result that survives multiplicity correction, regardless of effect size.**

This is a power limitation, not a null result.

## 3. What is defensible

### Defensible as descriptive fact

1. The QC/SQD tier has the highest macro score of all five tiers
   (**0.5183** vs anchor **0.4862**, +0.032).
2. It improves **4 of 6** tasks; the anchor-to-QC/SQD direction is positive on
   every CYP substrate and on Half-Life.
3. The Half-Life effect is positive in **all 5 seeds independently**
   (range +0.047 to +0.166) and positive at **every training fraction**
   (+0.040, +0.062, +0.065, +0.106).
4. The earlier "QRC significantly harms clearance" finding **does not hold** under
   per-seed analysis (Hepatocyte: 2/5 seeds negative, p=0.688). That claim is
   withdrawn.

### NOT defensible — do not state

- ❌ "Quantum advantage" in any inferential sense.
- ❌ "Statistically significant improvement" on any task.
- ❌ "Outperforms classical baselines" as a general claim.
- ❌ Any p-value from the pooled bootstrap (all superseded).

## 4. The honest headline

> **Mechanistically-motivated quantum-chemical descriptors improve 4 of 6
> CYP450 metabolism and clearance endpoints, with the largest and most consistent
> gain on the hardest small-data endpoint (Half-Life, positive in 5/5
> independent scaffold splits). Effects do not survive multiple-testing
> correction at n=5 seeds — a power limitation we quantify and a clear target for
> the roadmap.**

## 5. Minimum detectable effect (for the roadmap)

With 134 test molecules per seed and 5 seeds, the smallest reliably detectable
Spearman shift is roughly **0.09–0.12** (Fisher-z, α=0.05, power 0.8). Half-Life's
+0.106 mean sits right at that boundary. CYP3A4 (+0.037) and CYP2D6 (+0.024) are
well below it — a real effect cannot be confirmed at this sample size.

**To make inferential claims, the study needs ≥20 seeds**, which reduces the
Wilcoxon p-floor from 0.031 to ~1e-6 and makes Holm correction achievable. That
is the single highest-value follow-up experiment.

## 6. Required corrections to the deck

| Location | Current | Required |
| --- | --- | --- |
| Slide 1 headline | implies quantum advantage | use §4 headline verbatim |
| Slide 3 table | "Best CytoQ-ADMET Tier" without caveat | add footnote: *descriptive means, 5 seeds; no result survives Holm correction* |
| Slide on ablation ladder | cites bootstrap CIs | cite per-seed medians + seed counts instead |
| Speaker script | any "significant" | replace with "consistent across seeds" |
| QRC claims | "quantum reservoir improves" | "QRC is neutral on 5/6 tasks; positive only on Half-Life" |