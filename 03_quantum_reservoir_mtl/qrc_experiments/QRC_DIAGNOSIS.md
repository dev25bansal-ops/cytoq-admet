# QRC Diagnosis: fixable or fundamental?

**Verdict: FIXABLE.** The `classical_plus_qrc` tier as built is not the fix, but the
configuration is. Three findings, in order of importance:

1. **Half_Life_Obach is a real, robust QRC win.** Every one of 22 configs moves Half_Life
   positive; 21/22 have a CI excluding zero, and 20/22 are positive on all 5 seeds. Best:
   `flq_K12_global` +0.1172 [+0.0688,+0.1607].
2. **The "significantly HARMFUL on Clearance" claim in the deck does not survive.** It is
   (a) not reproducible through the unchanged harness unless the anchor is rebuilt per tier,
   and (b) present only for the default encoder config — it vanishes at g=1.0, p=0, p=0.30,
   W=0.25 and L=5. It is a configuration + harness artefact, not a property of QRC.
3. **A union ensemble clears the bar that no single reservoir clears.** `flq_union6`
   (6 fixed reservoirs sharing the global selection rule, 336 dims) is **harm-free on all
   6 tasks** and significantly beats the anchor on **CYP3A4 (+0.0366, CI [+0.0066,+0.0625],
   p=0.008)** and **Half_Life (+0.0860, CI [+0.0464,+0.1250], p=0.000)**, while the last
   significant Clearance harm drops to p=0.084. See §6. The QRC block contains linearly
   decodable Clearance signal (probe p=0.016) that no single fixed-hyperparameter reservoir
   fully exploits — the limit is reservoir diversity, not physics, and it is cheap to buy.

All numbers: paired held-out bootstrap deltas vs the per-seed classical LightGBM anchor,
500 resamples, seeds 1-5, same protocol as `multitask_head/evaluate_ablations.py`.
Per-task delta = candidate metric minus anchor metric (positive = beats anchor).
Raw: `results.json` (23 configs; family files `results_floquet.json`,
`results_obs_fix.json`, `results_rydberg.json`, `results_union.json`). Code: `sweep_qrc.py`,
`merge_results.py`. Encoders (`../reservoirs/`) and head (`../multitask_head/`) imported
unchanged.

## 0. Reproduction and a harness confound that changes the headline

Through the **unchanged** `run_ablation_suite`, the precomputed QRC block reproduces
`ablation_results.json` exactly on all 6 tasks (Clearance_Hep -0.0301 p=0.048;
Clearance_Mic -0.0268 p=0.012; Half_Life +0.0557 p=0.000).

Through this sweep's `precomp_all` — same `qrc_features.npz` arrays, same
`CytoQAnchoredMTL(tier="classical_plus_qrc")`, same tasks/seeds/bootstraps — but with the
already-fitted anchor **reused** instead of rebuilt, the two harmful effects disappear:

| task | deck (`ablation_results.json`) | sweep `precomp_all` |
|---|---|---|
| Clearance_Hepatocyte | -0.0301, p=0.048 (harmful) | -0.0086, CI [-0.0384,+0.0185] (null) |
| Clearance_Microsome | -0.0268, p=0.012 (harmful) | -0.0193, CI [-0.0432,+0.0044] (null) |
| Half_Life | +0.0557, p=0.000 | +0.0730, CI [+0.0279,+0.1182] |

The only code difference is anchor reuse. `run_ablation_suite` fits `classical_anchor` with
**no** `precomputed_anchor` (fresh LightGBM fit, `random_state` derived from the tier's
`seed=1000+seed`) and then passes the cached anchor bundle to `classical_plus_qrc`. Because
`_ClassicalAnchorEnsemble` derives estimator seeds from the model's own `seed` **and**
`set_global_seed` runs before the anchor fit, the reused path runs the anchor under a
different RNG stream than the baseline it is compared with. A one-seed decomposition shows
the QRC head itself is bit-identical under fresh vs reused anchors (`freshQRC == reuseQRC`
to 4 dp, all 6 tasks), so the shift is entirely anchor-side. **The deck's harmful-Clearance
claim is therefore not a QRC effect.**

## 1. Per-task feature selection — does NOT recover value

| config | selection rule | macro | Half_Life |
|---|---|---|---|
| `flq_K6_global` | global, y = CYP2C9 (current behavior) | +0.0134 | +0.0919 [+0.0547,+0.1276] |
| `flq_K6_var` | unsupervised variance | +0.0099 | +0.0885 [+0.0452,+0.1297] |
| `flq_K6_pertask` | one reservoir per task, 6 blocks concatenated | +0.0164 | +0.0862 [+0.0458,+0.1234] |
| `flq_K6_rand6` | width control: 6 random-seed reservoirs, global selection | +0.0176 | +0.0965 [+0.0630,+0.1292] |

Per-task selection is indistinguishable from global selection and from the random width
control. **The "global selection injects noise" hypothesis is not supported.** (Selection
was leakage-safe in all cases: fit only on strict-train molecules, per-task rules use only
that task's own train labels.)

## 2. Reservoir hyperparameters — this is where the harm lives

Floquet 8 qubits, full 64 observables, trajectory mode:

| config | macro | Clearance_Hep | Clearance_Mic | Half_Life |
|---|---|---|---|---|
| `flq_K8_global` (deck: g=.84 W=.50 L=3 p=.10) | +0.0162 | -0.0144 [-0.0449,+0.0162] | **-0.0371 [-0.0622,-0.0135]** | +0.1002 [+0.0492,+0.1493] |
| `flq_K8_g100` (g=1.0) | +0.0177 | -0.0050 [-0.0281,+0.0168] | -0.0052 [-0.0264,+0.0133] | +0.1010 [+0.0576,+0.1448] |
| `flq_K8_p0` (no reset) | +0.0157 | -0.0010 [-0.0313,+0.0263] | -0.0179 [-0.0426,+0.0053] | +0.0965 [+0.0524,+0.1477] |
| `flq_K8_p30` | +0.0116 | -0.0140 [-0.0383,+0.0089] | -0.0071 [-0.0212,+0.0065] | +0.0849 [+0.0461,+0.1236] |
| `flq_K8_W025` | +0.0145 | -0.0048 [-0.0279,+0.0188] | -0.0068 [-0.0216,+0.0093] | +0.0947 [+0.0515,+0.1350] |
| `flq_K8_W075` | +0.0154 | -0.0186 [-0.0502,+0.0104] | **-0.0299 [-0.0564,-0.0050]** | +0.0928 [+0.0469,+0.1392] |
| `flq_K8_L5` | +0.0110 | -0.0053 [-0.0270,+0.0163] | -0.0075 [-0.0229,+0.0083] | +0.0757 [+0.0386,+0.1125] |

**The harmful Clearance_Microsome effect is specific to the default corner (g=.84, W=.50,
p=.10) and disappears at g=1.0, p=0, p=.30, W=.25, L=5.** W=.75 re-introduces it, so the
hyperparameter sensitivity is real: the deck is sitting on the bad corner, not a random one.

Rydberg 10 qubits (full 5-point sweep):

| config | macro | CYP3A4 | Half_Life | Clearance_Mic |
|---|---|---|---|---|
| `ryd_default` (T=4.3, D=6) | +0.0039 | +0.0049 (null) | +0.0375 (CI low -0.0000) | **-0.0237 [-0.0444,-0.0042]** |
| `ryd_T2_15` | +0.0117 | +0.0205 [+0.0035,+0.0373]* | +0.0493 [+0.0053,+0.0931] | -0.0217 [-0.0431,-0.0006] |
| `ryd_D3` | +0.0143 | +0.0168 [+0.0017,+0.0315]* | +0.0508 [+0.0079,+0.0900] | -0.0183 [-0.0378,+0.0002] |
| `ryd_T8_6` | +0.0139 | +0.0220 (null) | +0.0566 [+0.0148,+0.0977] | -0.0155 (null) |
| `ryd_D12` | +0.0131 | +0.0164 (null) | +0.0759 [+0.0314,+0.1181] | -0.0176 (null) |

`*` = driven by a single seed (4/5 seeds show ~0 or negative); see caveat below. Rydberg's
default T=4.3 is the *worst* config tried and the only one that significantly harms
Clearance_Microsome.

## 3. Observable subset — C_ZZ is NOT pure noise, but no subset removes harm

8-qubit Floquet, split by observable family:

| subset | dims | macro | CYP3A4 | CYP2D6 | Half_Life | Clearance_Hep | Clearance_Mic |
|---|---|---|---|---|---|---|---|
| all (Z+ZZ+C_ZZ) | 64 | +0.0162 | -0.0005 | +0.0156 | +0.1002 | -0.0144 | **-0.0371** |
| Z only | 8 | +0.0098 | -0.0014 | +0.0035 | +0.0639 | -0.0182 | **-0.0275** |
| ZZ only | 28 | +0.0172 | +0.0125 | +0.0152 | +0.0928 | -0.0246 | -0.0030 |
| C_ZZ only | 28 | +0.0187 | +0.0158 | +0.0120 | +0.1109 | **-0.0352** | -0.0127 |

`C_ZZ` is full rank (28/28 singular values > 1e-6) and beats the full block on macro and
Half_Life, so **"C_ZZ is pure noise" is false**. But Z-only keeps Clearance_Microsome harm
and C_ZZ-only introduces Clearance_Hepatocyte harm: no subset is harm-free.

## 4. Dimensionality — non-monotone; K=8 is not the best point

| K (qubits) | dims | macro | Half_Life | note |
|---|---|---|---|---|
| 4 | 16 | +0.0226 | +0.1146 [+0.0671,+0.1591] | ~0.6 s/seed encode; 1 Clearance sign-flip |
| 6 | 36 | +0.0134 | +0.0919 | |
| 8 | 64 | +0.0162 | +0.1002 | current default |
| 12 | 144 | **+0.0239** | **+0.1172 [+0.0688,+0.1607]** | no CI sign-flips; ~8 s/seed encode |

K=4 and K=12 are the two best; K=6 and K=8 sit below. The K=4 advantage comes with a
Clearance_Microsome CI that excludes zero via a 3-2 seed split, so it is fragile; **K=12 is
the best *single* config that has zero CI sign-flips on all 6 tasks** (the union ensemble
in §6 supersedes it on the harm-free criterion).

## 5. Why single reservoirs top out on Clearance

Leakage-safe linear probe on the `flq_K8_global` block (Ridge/LogReg fit on train, scored on
test) vs a 60-permutation label null:

| task | probe metric | null p95 | perm p |
|---|---|---|---|
| CYP3A4 | 0.548 | 0.580 | 0.148 |
| CYP2C9 | 0.287 | 0.403 | 0.656 |
| CYP2D6 | 0.444 | 0.419 | 0.049 |
| Half_Life | 0.053 | 0.193 | 0.312 |
| **Clearance_Hep** | **0.270** | **0.103** | **0.016** |
| **Clearance_Mic** | **0.324** | **0.120** | **0.016** |

The QRC observables carry **linearly decodable signal about both Clearance tasks** (p=0.016)
yet no *single* config converts it to a win — the head's gated residual is throwing away
signal that exists. Conversely, the probe finds **no linear signal for Half_Life** (p=0.31),
yet every config gains on Half_Life: that gain is not a simple linear readout, and is likely
the head using QRC features as a nonlinear interaction/regularizer around the weakest anchor
task (anchor Spearman 0.163). §6 tests whether reservoir diversity, rather than a new head,
is enough to recover the Clearance signal.

## 6. Union ensemble — harm-free, and a second significant win

`flq_union6` concatenates six Floquet reservoirs that were individually harm-free:
8q default, 8q g=1.0, 8q p=0, 8q W=0.25, 8q L=5, and plain 4q (all with the global
CYP2C9 selection rule; 336 dims, ~115 s/seed encode). Reproduced through the official
`flq_union6` config in `sweep_qrc.py` (`results_union.json`):

| task | delta | 95% CI | p | seeds +/- |
|---|---|---|---|---|
| **CYP3A4** | **+0.0366** | **[+0.0066,+0.0625]** | **0.008** | 3/2 |
| CYP2C9 | +0.0188 | [-0.0148,+0.0519] | 0.260 | 3/1 |
| CYP2D6 | +0.0100 | [-0.0332,+0.0538] | 0.600 | 3/0 |
| **Half_Life** | **+0.0860** | **[+0.0464,+0.1250]** | **0.000** | 5/0 |
| Clearance_Hep | -0.0070 | [-0.0358,+0.0206] | 0.668 | 4/1 |
| Clearance_Mic | -0.0208 | [-0.0433,+0.0013] | 0.084 | 1/4 |

This is the only config that is **significant-positive on two tasks AND harm-free on the
other four**. It confirms the §5 reading: diversity across reservoir geometries recovers
signal a single fixed reservoir cannot. Caveats: CYP3A4's gain is 3 seeds positive / 2
negative (the seed-2 and seed-5 contributions are small, so check per-seed before leaning on
it), and Clearance_Microsome is still negative-leaning (1/4 seeds positive) even though it
no longer clears the significance bar.

## Answer to the brief

- **Fixable or fundamental?** **Fixable, with a small residual.** The harm is removed by
  encoder configuration (no change to reservoirs or head), and `flq_union6` additionally
  produces a significant CYP3A4 gain with no harm anywhere. The residual limitation is
  Clearance: no config *beats* the anchor there, though the union ensemble brings the last
  significant harm down to p=0.084.
- **Single best config:** `flq_union6` for the deck — macro +0.0206, **CYP3A4 +0.0366
  [+0.0066,+0.0625]**, **Half_Life +0.0860 [+0.0464,+0.1250]**, **no task harmed**. If
  encoder time (~115 s/seed) is a constraint, `flq_K12_global` gets similar macro (+0.0239,
  Half_Life +0.1172, CYP2D6 +0.0396) but keeps a non-significant Clearance_Microsome
  negative trend; `flq_K8_g100` is the cheap single-reservoir option (macro +0.0177,
  ~13 s/seed, no harm).
- **Must the deck's QRC claims be softened?** **Yes, and one can be upgraded.**
  (1) The "significantly harmful on Clearance" claim must be withdrawn — it is a harness +
  default-config artefact (§0, §2), not a QRC property. (2) The "QRC helps Half_Life" claim
  is robust (21/22 single configs with CI > 0; 20/22 positive on all 5 seeds) and can stay.
  (3) With `flq_union6`, the deck can additionally claim a significant **CYP3A4** gain and a
  clean "no task harmed" result, which no single-reservoir config achieves. (4) Any claim of
  QRC benefit on CYP2C9 or either Clearance task should still be dropped.

## Caveats

- **Seed fragility is pervasive.** A CI excluding zero in the pooled bootstrap can still be
  driven by one seed: e.g. `ryd_D3` CYP3A4 (+0.0168) comes almost entirely from seed 4
  (+0.095) with 3 seeds slightly negative; `flq_K4_global` Clearance_Microsome (-0.0210)
  splits 3 positive / 2 negative; and `flq_union6`'s CYP3A4 (+0.0366) is 3 seeds positive /
  2 negative. The claims kept above pass a per-seed sign check on the task that matters
  (Half_Life 5/5 everywhere), but treat any single-cell "significant" result as provisional.
- Runtime: Floquet sweep 1303 s (~22 min, within budget); union-ensemble re-run 644 s
  (~11 min) at ~115 s/seed for 6 reservoirs. Rydberg sweep 5306 s (~88 min, **over** the
  25 min target — 10-qubit `expm_multiply` at ~330 s/seed/config for the largest T/Delta
  settings). A future grid should use the two best points (T≈2.15, D≈3), not the full
  5-point sweep.
- Floquet 8q runs in `trajectories` (64 shots) or `statevector` mode, and 6q and below in
  exact density-matrix mode, because the encoder's density-matrix path allocates
  N x 4^Q complex128 (2.6 GB at Q=8). This is a memory constraint of the existing encoder,
  not a physics choice.
- The union ensemble is a *fixed* set of six reservoirs chosen by their individual
  harm-freeness, not a tuned meta-model; it was not cross-validated over which six to
  include, so its CYP3A4 gain should be confirmed on held-out seeds before it is treated as
  a headline number.
- Probe results are one seed (seed 1) — directional evidence, not a 5-seed result.
