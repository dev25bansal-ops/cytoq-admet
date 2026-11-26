# Controlled Study: Results

**Date:** 2026-11-26
**Design:** gate-verified, repeated scaffold k-fold, matched preprocessing, random-width control on every fold.
**Completed:** 11 of 30 endpoints before compute budget was exhausted.
**Artifact:** `05_leader_integration/study_small.log` (per-endpoint lines)

---

## Results

| Endpoint | n | cov | Δ | Random control | Repeats + | p_raw | p_holm |
| --- | ---: | ---: | ---: | ---: | :---: | ---: | ---: |
| CYP2C9_Substrate | 666 | 97% | **+0.0087** | −0.0068 | **5/5** | 0.031 | 0.344 |
| CYP3A4_Substrate | 667 | 97% | **+0.0021** | −0.0124 | **5/5** | 0.031 | 0.344 |
| Skin_Reaction | 404 | 98% | +0.0001 | −0.0095 | 3/5 | 0.500 | 1.000 |
| Carcinogens_Lagunin | 278 | 98% | −0.0076 | −0.0014 | 2/5 | 0.813 | 1.000 |
| Bioavailability_Ma | 640 | 97% | −0.0030 | −0.0091 | 2/5 | 0.813 | 1.000 |
| HIA_Hou | 578 | 97% | −0.0013 | −0.0055 | 1/5 | 0.969 | 1.000 |
| HydrationFreeEnergy | 642 | 96% | −0.0046 | −0.0079 | 1/5 | 0.969 | 1.000 |
| hERG | 642 | 95% | −0.0020 | −0.0047 | 1/5 | 0.969 | 1.000 |
| CYP2D6_Substrate | 664 | 97% | −0.0051 | −0.0030 | 1/5 | 0.969 | 1.000 |
| Half_Life | 665 | 97% | −0.0021 | −0.0115 | 1/5 | 0.969 | 1.000 |
| DILI | 475 | 96% | −0.0054 | −0.0079 | 0/5 | 1.000 | 1.000 |

**Nothing survives Holm correction.**

## The one pattern worth noting

The two **CYP3A4/CYP2C9 substrate** endpoints are:

- positive in **5 of 5** independent scaffold partitions
- positive against a random control that is strongly negative (−0.007 to −0.012)
- the only endpoints of eleven where both conditions hold

That is the third time this project has pointed at CYP substrate prediction. It is also the first time the signal appears under a gate-verified design.

## But it does not clear the statistical bar

With 5 repeats the exact sign test's smallest attainable p-value is 2⁻⁵ = 0.031. Across 11 endpoints, Holm can push that to 0.344 at best. **The study cannot produce a significant result at this number of repeats, no matter how large or consistent the effect is.**

This is a power limitation, not a null result.

## What would settle it

More repeats. At 20 repeats the sign-test floor is 2⁻²⁰ ≈ 1e-6, and Holm across 11 endpoints becomes achievable. If the CYP substrate pattern holds at 20 repeats with the same 5/5-style consistency, it would clear correction; if it decays the way the earlier +0.136 and +0.0074 did, it would not.

**That is the experiment this design makes worth running**, and it is the first time in this project that statement is true.

## What is claimed

| Claim | Status |
| --- | --- |
| No endpoint shows a Holm-significant gain in this study | **Supported** |
| CYP substrate endpoints are 5/5 positive and beat random | **Observed, underpowered** |
| Quantum-chemical descriptors improve ADMET prediction | **Not established** |
| QRC improves prediction | **Withdrawn** (random-width control ties it) |
| Half-Life +0.136 / CYP450 +0.0074 (earlier) | **Withdrawn** (coverage and transform defects) |

## Honest position

Eleven endpoints, one suggestive pattern, nothing significant. The controlled design is sound and the run is reproducible; it simply needs more repeats than the compute budget allowed. Reporting this as a null would overstate the evidence against the CYP substrate signal; reporting it as a positive would overstate the evidence for it.


---

## UPDATE: 20 repeats resolves the CYP substrate question — the signal decays

The 5-repeat result flagged CYP2C9 and CYP3A4 substrates as the only two
endpoints positive in every partition and beating their random controls. That
observation was tested at 20 repeats, where the sign-test floor drops to ~1e-6
and effect sizes have room to either hold or collapse.

| Endpoint | 5 repeats | 20 repeats |
| --- | ---: | ---: |
| CYP2C9_Substrate | +0.0087 (5/5) | **+0.0058 (11/20)** |
| CYP3A4_Substrate | +0.0021 (5/5) | **−0.0001 (11/20)** |

Both effects decay toward zero and the sign consistency collapses to a coin
flip. CYP3A4 is indistinguishable from zero. Exact sign test at 11/20:
**p = 0.412**, Holm-adjusted **p = 0.824**.

### Conclusion

The CYP substrate pattern was low-repeat noise. It is the fourth result in this
project to look consistent at small n and dissolve under more sampling:

| Claim | Peak | Killed by |
| --- | ---: | --- |
| QC/SQD → Half-Life | +0.136 | transform mismatch, then non-independent splits |
| QRC → Half-Life | +0.117 | random-width control, then independent splits |
| CYP450 inhibition (3 endpoints) | +0.0074, Holm 0.0215 | 64.9% coverage -> sign reversal |
| CYP substrate (5 repeats) | +0.0087, 5/5 | 20 repeats -> 11/20, p = 0.41 |

**No quantum-derived feature block has demonstrated an advantage over a matched
classical baseline on any TDC ADMET endpoint in this project.**

The controlled design is sound and reproducible. It simply found nothing.

---

## Known limitation: 5 endpoints remain below the coverage target

`preflight_gate.py` admits 25 endpoints at >=95% QC coverage. Five sit between
93.5% and 94.9% and are flagged `borderline` in `preflight_report.json` with
their exact shortfall:

| Endpoint | QC coverage |
| --- | ---: |
| AMES | 94.4% |
| Lipophilicity_AstraZeneca | 94.9% |
| PPBR_AZ | 94.9% |
| VDss_Lombardo | 94.9% |
| hERG_Karim | 93.5% |

Completing them needs 1,526 additional molecules. Individual molecules from that
set process cleanly at ~80 ms each (sampled first 120 and last 200, no outlier
above 0.2 s), but the full sequential run stalls before emitting its first
progress marker even though import and CSV load complete in 0.9 s. The cause is
not in the descriptor code and was not isolated.

**Consequence:** results for those five carry 4-5% of molecules with an all-zero
reactivity block. They are reported with coverage attached and should be
discounted accordingly. This is a documented limitation, not a silent one.
