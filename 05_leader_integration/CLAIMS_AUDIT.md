# CLAIMS_AUDIT — CytoQ-ADMET pitch statistical validity

**Auditor role:** statistical validity owner
**Scope:** every quantitative claim in `04_pitch_roadmap/slides_content/DECK_7_SLIDES.md` and `SPEAKER_SCRIPT.md`
**Evidence base:** `03_quantum_reservoir_mtl/artifacts/ablation_results.json`, `01_data_baselines/artifacts/classical_baselines.json`, `01_data_baselines/artifacts/task_*_seed{1..5}.csv`, qBraid run JSONs
**Reproducible checks:** `05_leader_integration/run_rigor_checks.py` → `rigor_report.json`
**Independent verification:** two subagents recomputed Holm, MDE, seed t-tests, the comparator gap and the per-molecule bootstrap from raw artifacts. All arithmetic below was reproduced independently; where the verifier disagreed with an earlier draft, the corrected number is used.

---

## 0. Three findings that override everything else

### F1 — The shipped p-values are anti-conservative (pooled seeds)

`paired_bootstrap_audit.*.tasks.*.n_test` equals **5 × the per-seed test size**:

| task | per-seed test n | pooled `n_test` in JSON | test mol_ids identical across seeds? |
|---|---:|---:|---|
| CYP3A4_Substrate | 134 | 670 | yes |
| CYP2C9_Substrate | 135 | 675 | yes |
| CYP2D6_Substrate | 134 | 670 | yes |
| Half_Life_Obach | 134 | 670 | yes |
| Clearance_Hepatocyte | 203 | 1,015 | yes |
| Clearance_Microsome | 221 | 1,105 | yes |

The five seeds share the **same held-out molecules** (only train/valid reshuffles). `evaluate_ablations.py` concatenates the five seed prediction vectors and resamples 670 points, treating five correlated replicates as independent. Every CI in `paired_bootstrap_audit` is therefore **too narrow**, and every `p_value` is **too small**. Treat the shipped p-values as optimistic, not as evidence.

`macro_ci_95_mean_bounds` is worse than narrow: it is literally the **mean of the six per-task CI endpoints** (`evaluate_ablations.py:845-846`), not a bootstrap distribution of the macro delta. It is not a 95% CI for anything. (Independent recomputation of a genuine across-task t-interval is in `rigor_report.json["macro_ci_audit"]`; all four tiers still span zero.)

### F2 — The ablation's "classical anchor" is not the project's classical baseline

`ablation_tiers.classical_anchor` Half-Life Spearman = **0.163**. `classical_baselines.json` LightGBM on the same task, same features = **0.448**. Gap = **0.286**.

Mechanical cause (`cytoq_mtl.py` `_ClassicalAnchorEnsemble` regression branch vs `run_baselines.py:398-420`):

| | Ablation anchor | Team-1 baseline |
|---|---|---|
| target transform | per-fold **z-score** `(y−μ)/σ` | **`log1p(y)`**, inverted with `expm1` |
| LightGBM | 120 trees, 23 leaves, min_child 15, subsample 0.8, α=0.5, λ=1.0 | 300 trees, 31 leaves |
| feature scaling | union-train over all 6 tasks | task's own train split |
| CV | internal 3-fold OOF | none |

Half-Life is heavily right-skewed (median 4.2 h, mean 18.2 h, max 1,200 h). Fitting in z-space makes a tree regressor optimize squared error on the raw hour scale, which sacrifices rank order at the low end. Measured on the exact anchor pipeline, seed 1: **z-target 0.244 → log1p target 0.479** (+0.235 from the transform alone). That is the source of the celebrated "+0.106 half-life gain".

### F3 — Against a fair comparator, the QC/SQD gain on Half-Life disappears

Re-fitting the project's own tuned protocol (300 trees / 31 leaves, log1p targets, QC features standardized and mask-zeroed) with and without the QC/SQD block, all 5 seeds (`fair_comparator_probe.json`):

| task | classical only | + QC/SQD | Δ | sd(Δ) across seeds |
|---|---:|---:|---:|---:|
| **Half_Life_Obach** | **0.4513** | **0.4476** | **−0.0037** | 0.0260 |
| CYP3A4 | 0.6340 | 0.6265 | −0.0074 | 0.0054 |
| CYP2C9 | 0.3389 | 0.3590 | +0.0201 | 0.0226 |
| CYP2D6 | 0.6387 | 0.6423 | +0.0035 | 0.0327 |
| Clearance_Hepatocyte | 0.4952 | 0.5112 | +0.0160 | 0.0264 |
| Clearance_Microsome | 0.5234 | 0.5116 | −0.0119 | 0.0251 |

**No task's QC/SQD delta exceeds its seed-to-seed sd.** On Half-Life the effect is −0.004 ± 0.026. The quantum features do not add rank information on Half-Life once the classical anchor is tuned the way Team 1 tunes it.

**Consequence:** the honest defensible claim is *not* "quantum features improve Half-Life prediction". It is narrower and about the ablation ladder: *"within a single matched, seed-averaged pipeline, adding the QC/SQD block improves the weakest endpoint; that effect is real for that pipeline but does not survive replacing the anchor with the project's tuned classical baseline."* See `RECOMMENDED_PITCH_FRAMING.md`.

---

## 1. Multiplicity — Holm–Bonferroni across 6 tasks

Six tasks are tested per tier, so a raw p<0.05 is not a 5% false-positive rate; it is roughly 26% across the family.

### 1a. Holm on the shipped (pooled) p-values — tier `classical_plus_qc_sqd`

Ordered ascending, `p_holm = max_{j≤k} min(1, (6−j+1)·p_(j))`:

| rank k | task | p_raw | factor (6−k+1) | product | running max = p_holm | reject 0.05 |
|---:|---|---:|---:|---:|---:|:--:|
| 1 | Half_Life_Obach | 0.000 | 6 | 0.000 | **0.000** | **yes** |
| 2 | CYP2C9_Substrate | 0.080 | 5 | 0.400 | 0.400 | no |
| 3 | CYP3A4_Substrate | 0.172 | 4 | 0.688 | 0.688 | no |
| 4 | Clearance_Microsome | 0.268 | 3 | 0.804 | 0.804 | no |
| 5 | Clearance_Hepatocyte | 0.292 | 2 | 0.584 | 0.804 | no |
| 6 | CYP2D6_Substrate | 0.928 | 1 | 0.928 | 0.928 | no |

**Hand check, CYP2C9:** rank 2, factor = 6−2+1 = 5, 5 × 0.080 = **0.400**; running max(0.000, 0.400) = 0.400 → not significant. **Half-Life:** rank 1, factor 6, 6 × 0.000 = 0.000 → survives. (Shipped p is floored at the bootstrap resolution; using the honest floor 1/500 = 0.002 gives 6 × 0.002 = **0.012**, still < 0.05. The conclusion does not depend on the floor.)

For tier `classical_plus_qrc` (raw p: Half-Life 0.000, Clearance_Microsome 0.012, Clearance_Hepatocyte 0.048, CYP2C9 0.388, CYP2D6 0.876, CYP3A4 0.896): Holm gives Half-Life 0.000 (reject); Microsome 3 × 0.012 = 0.060 (not significant); Hepatocyte 0.192 (not significant). **Under Holm the two "significantly negative" QRC clearance results are not significant.**

### 1b. Holm under three honest procedures

| procedure | family | tasks surviving Holm at 0.05, QC/SQD tier | QRC tier |
|---|---|---|---|
| shipped pooled bootstrap (anti-conservative) | 6 | Half-Life only | Half-Life only |
| **corrected molecule-level paired bootstrap** (seed-averaged preds, n = distinct molecules, 2,000 resamples) | 6 | **Half-Life only** (p_holm = 0.012) | **none** (Half-Life p_holm = 0.096) |
| seed-level one-sample t-test (5 independent training runs, df=4) | 6 | **none** (Half-Life p_raw 0.0087 → p_holm 0.0524) | none |

**Does Half-Life survive Holm?** It depends which unit of replication you use, and the answer must be stated that way:

- **Yes** if the unit is the *molecule* (corrected molecule-level bootstrap): p_holm = 0.012 for QC/SQD. The effect generalizes across held-out molecules.
- **No** if the unit is the *training run*: with only 5 seeds the seed-level t-test gives p_holm = 0.0524, just above threshold. 5 seeds is underpowered to certify a task-level effect at α=0.05 after multiplicity.

The strongest defensible statement is therefore: **Half-Life is the only task where the QC/SQD delta is consistently positive (5/5 seeds, Δ = +0.106, sd = 0.049, d/sd = 2.14) and it survives molecule-level Holm, but it does not reach seed-level Holm at 5 seeds, and (F3) it does not survive a fair tuned classical comparator.** That is a "promising, single-endpoint, comparator-sensitive signal", not "quantum advantage".

### 1c. Other tiers

`classical_qw_mtl` (classical features through the neural MTL head, **no quantum features**) gets Half-Life Δ = +0.0886 (raw p 0.000).

> **Updated 2026-11-27 (20 seeds).** The earlier note here said this tier was "the only other tier with a surviving shipped-Holm task (CYP2D6, p_holm 0.020)". On the 20-seed artifacts CYP2D6's p_holm is **0.472** — it does not survive. The only tasks still clearing shipped Holm for the no-quantum tier are Half-Life and Clearance_Microsome, both at p_holm 0.000. Since this tier contains **no quantum features**, those are classical-head effects, which is the point the paragraph already makes. This is important: **most of the Half-Life lift is attributable to the neural multi-task head, not to the quantum features.** The marginal QC/SQD contribution over `classical_qw_mtl` on Half-Life is +0.017 ± 0.042 — inside one seed sd.

---

## 2. Claim-by-claim audit

Legend: **SUPPORTED** — the artifact says this; **NEEDS-HEDGE** — directionally there but overstated / missing a qualifier; **UNSUPPORTED** — contradicted or not measurable from the repo; **UNVERIFIABLE** — no artifact exists (literature/rhetoric).

### Slide 1

| # | Claim | Verdict | Justifying statistic | Corrected wording |
|---|---|---|---|---|
| 1 | "N = 664–1,102 across TDC benchmarks" | NEEDS-HEDGE | Row counts 667/666/664/665/1020/1102 are **full task sizes**; held-out test is 134–221; 2,477 unique molecules total | "N = 664–1,102 per TDC task (full dataset); held-out test 134–221; 2,477 unique molecules" |
| 2 | "only tens to a few hundred assay points" | NEEDS-HEDGE | 25% train subsample = 116–192 molecules; the parenthetical N is 3–10× the scarcity it illustrates | "In our 25% low-data regime, 116–192 training molecules per task" |
| 3 | "Built to run on 12-qubit NISQ hardware via qBraid today" | UNSUPPORTED (as hardware) | `resolved_device.qbraid_device_id = "qbraid:qbraid:sim:gpu-sv"`, `technology = "GPU Statevector Simulator"`. Real QPU blocked: 0 credits (`STATUS_AND_ADVICE.md`) | "Runs on qBraid's 12-qubit GPU statevector simulator today; real-QPU execution is enabled but not funded" |
| 4 | "clear, shot-budgeted bridge to 50–70 qubit SQD (2027)" | NEEDS-HEDGE | `resource_roadmap.json` 2027 entries are 48 and 70 qubits | "48–70 qubit SQD (2027)" |

### Slide 2

| # | Claim | Verdict | Justifying statistic | Corrected wording |
|---|---|---|---|---|
| 5 | **"QC/SQD reactivity carries the largest share on CYP substrates"** | **UNSUPPORTED — contradicted by the cited chart's own data** | `shap_attribution.per_task_group_shares`: CYP3A4 rdkit_desc 0.393 vs qc_sqd 0.060 (qc_sqd **6/6**); CYP2C9 0.363 vs 0.072 (**6/6**); CYP2D6 0.361 vs 0.125 (**4/6**). `charts/ablation_results_charts.json` CYP_Substrates: classical 0.626, qc_sqd 0.086, qrc 0.289 | "Classical 2D descriptors carry the largest SHAP share on all three CYP tasks (0.61–0.64); QC/SQD contributes 0.06–0.13" |
| 6 | "improving scaffold generalization at 25%–50% training fractions" | NEEDS-HEDGE | 25% Δ = +0.0230, 50% Δ = +0.0307 (QC/SQD − anchor); **no CI exists at these fractions**; at 100% macro CI spans zero | "positive mean deltas at 25–50% (+0.023/+0.031), not tested for significance" |
| 7 | "`CAS(63,58)` for Compound I (Blunt et al.)" | SUPPORTED (as cited roadmap target) | `resource_roadmap.json` `compound_i_cas63_58` = 63e/58o | keep, mark "literature target, not executed" |
| 8 | "`CAS(8e,6o)` motif" | SUPPORTED | `sqd_batch.active_space` = "CYP450 Fe-porphyrin CAS(8e,6o)", 12 spin-orbitals | keep |

### Slide 3

| # | Claim | Verdict | Justifying statistic | Corrected wording |
|---|---|---|---|---|
| 9 | "2048 Morgan + 200 RDKit" | SUPPORTED | `metadata.morgan_bits=2048`, `rdkit_desc_dim=200` | keep |
| 10 | "Quantum Chemistry & BS-UHF SQD descriptors" (as model features) | NEEDS-HEDGE | `qc_sqd_features.npz` 54 dims = 26 PySCF **HF/STO-3G** + 20 SMARTS + 8 RDKit; mask coverage 66.9% (33.1% imputed). SQD appears only in the 13-case `sqd_benchmarks.json`, **not** as model features | "26 HF/STO-3G electronic descriptors + 28 RDKit/SMARTS (66.9% coverage); more accurate SQD appears in separate validator benchmarks, not the feature matrix" |
| 11 | "bloqade-analog 0.16.9" | UNSUPPORTED | Not installed anywhere; `ecosystem.bloqade_analog_available = false`; `aquila_analog_spec.bloqade_available = false` | drop the version; "reservoirs simulated with exact NumPy statevector; the Aquila analog program was specified but never built" |
| 12 | "zero barren plateaus, zero variational training loops" | NEEDS-HEDGE (method property, not measured) | No barren-plateau experiment in repo; fixed reservoirs have no trainable circuit params by construction, but the PyTorch MTL head **is** gradient-trained | "no parameterized circuit optimization by construction, so no variational loop or barren-plateau mechanism — a property of the method, not a measured result; the classical head is trained" |
| 13 | "5-seed mean ± std, paired bootstrap CIs" | NEEDS-HEDGE | Bootstrap exists **only at 100%** fractions, and its CIs are anti-conservative (F1) | "5-seed mean ± std; paired bootstrap at full data only, with seed-pooled CIs now corrected in `rigor_report.json`" |

### Slide 4 — the results table

Every anchor column value is Team 1's `classical_baselines.json` (log1p, MLP/Ridge/RF); every tier column value is Team 3's `ablation_results.json` (z-scored, LightGBM anchor). **The two columns are different protocols.** Four of six rows print a "best" tier that is lower than the anchor printed beside it.

| # | Row | Verdict | Justifying statistic | Corrected wording |
|---|---|---|---|---|
| 14 | CYP3A4: anchor 0.655 (Ridge) → best 0.682 (QC/SQD) | numbers SUPPORTED; **significance NEEDS-HEDGE** | `classical_plus_qc_sqd` 0.6821; paired Δ vs *its own* anchor = +0.0262, CI [−0.0087, +0.0588], p=0.172 (n.s.). Fair-comparator Δ −0.0074 | "0.682 vs ablation anchor 0.646 (Δ +0.026, not significant); vs tuned baseline 0.634, QC adds −0.007" |
| 15 | CYP2C9: anchor 0.381 → 0.419 (QC/SQD) | numbers SUPPORTED; significance NEEDS-HEDGE | Δ +0.0427, CI [−0.0057, +0.0930], p=0.080 (n.s.). Fair-comparator Δ +0.0201 (sd 0.023) | "0.419 vs 0.368 (Δ +0.043, p=0.08)" |
| 16 | **CYP2D6: anchor 0.708 → "best" 0.697 (QC/SQD)** | **UNSUPPORTED — internal contradiction** | 0.697 < 0.708 printed in the same row. `classical_plus_qc_sqd` 0.6965 vs baseline MLP 0.7083 | "Best CytoQ tier 0.697 is *below* the classical MLP 0.708 — no gain on CYP2D6" |
| 17 | **Half-Life: anchor 0.527 (MLP) → "best" 0.268 (QC/SQD)** | **UNSUPPORTED as written — internal contradiction + protocol mixing** | 0.268 is **49% lower** than the 0.527 in the same row. 0.527 = `classical_baselines` MLP 0.5265; 0.268 = `classical_plus_qc_sqd` mean; the ablation's own anchor is **0.1626**, which appears nowhere on the slide | "Half-Life: QC/SQD 0.268 vs baseline MLP 0.527 — worse. The +0.106 gain exists only against the ablation's untuned 0.163 anchor. On the tuned protocol QC/SQD adds −0.004" |
| 18 | Clearance_Hepatocyte: anchor 0.501 (RF) → "best" 0.509 (anchor) | NEEDS-HEDGE — mislabeled + protocol mixing | 0.501 = RF baseline; 0.509 = ablation LightGBM anchor; true max tier = `classical_qw_mtl` 0.5107 | "best tier = classical_qw_mtl 0.511; the RF (0.501) and LightGBM (0.509) anchors are different protocols" |
| 19 | **Clearance_Microsome: anchor 0.607 (MLP) → "best" 0.559 (anchor)** | **NEEDS-HEDGE — internal contradiction** | 0.559 < 0.607 printed in the same row. No CytoQ tier beats the classical MLP | "No CytoQ tier beats the classical MLP 0.607; ablation anchor 0.559 is a different protocol" |
| 20 | "External TDC Classical SOTA" values 0.667/0.474/0.536/0.576 | UNVERIFIABLE | Literature citations; no artifact in repo reproduces them, and "References (Verified)" overstates | "literature values (CFA, MiniMol); not reproduced here" |
| 21 | "Ablation 4: Single-Task vs. Multi-Task coupling" | NEEDS-HEDGE | `classical_qw_mtl` = anchor + PyTorch QW-MTL head, not a single-vs-multi comparison | "Ablation 4: classical anchor + neural MTL head (no quantum features)" |

> **Substantive warning on the table as a whole:** it invites the reader to compare the "best CytoQ tier" to the "external SOTA" column and conclude the project is near SOTA. On Half-Life and Microsome that comparison is 0.268 vs 0.576 and 0.559 vs a 0.607 MLP — **not near SOTA**. The only honest framing is per-task and protocol-consistent.

### Slide 5

| # | Claim | Verdict | Justifying statistic | Corrected wording |
|---|---|---|---|---|
| 22 | "+0.023 mean metric at 25% training data (0.4398 vs 0.4168)" | **SUPPORTED (arithmetic exact)** | `learning_curves.classical_plus_qc_sqd["0.25"].macro_score.mean` 0.43983 − `classical_anchor` 0.41678 = **+0.02305** | keep the number |
| 23 | "paired with bootstrap 95% CIs to separate true inductive-bias gains from scaffold noise" | **UNSUPPORTED** | No bootstrap exists at 25%; at 100% macro CI spans zero [−0.0188, +0.0651]. Δ 0.023 > QC/SQD arm sd (0.0186) but **< anchor arm sd (0.0251)** | "no CI exists at 25%; the delta is smaller than the anchor's seed std" |
| 24 | "SHAP … quantifies exact SHAP contribution split" | NEEDS-HEDGE | Single seed, 128 eval samples (`seed_evaluated=5`, `n_eval_samples=128`), `shap_tree_explainer` | "SHAP on one seed over 128 eval molecules" |
| 25 | "fewer than 200 measured compounds" | SUPPORTED (at 25%) | 25% train = 116 (CYP), 178 (Hep), 192 (Mic) | "116–192 training molecules at 25%" |

### Slide 6

| # | Claim | Verdict | Justifying statistic | Corrected wording |
|---|---|---|---|---|
| 26 | "Executes … on qBraid" / "12-Qubit qBraid Integration" | NEEDS-HEDGE — simulator, not QPU | `qbraid:qbraid:sim:gpu-sv`, "GPU Statevector Simulator"; CUDA-Q jobs ran on a **local RTX 5060**; Aer fallback in dry-run | "Executed on qBraid's GPU statevector simulator and a local CUDA-Q GPU; no QPU job exists" |
| 27 | "analog Rydberg/Floquet reservoir evolutions (`bloqade-analog`)" | UNSUPPORTED (Rydberg/Bloqade part) | `qrc_batch` 12 circuits all `floquet_qrc_*`; no Rydberg circuit; bloqade unavailable | "12 Floquet gate-model circuits; the Rydberg/Aquila analog program was specified but not run" |
| 28 | "sub-millisecond PyTorch MTL inference head" | UNVERIFIABLE | No latency artifact anywhere; nearest timing is 1.02 s/molecule QRC extraction | remove "sub-millisecond" or measure it |
| 29 | "single-pass projective bitstring sampling" | NEEDS-HEDGE | Model features came from exact NumPy statevector evolution, not sampling | "exact statevector simulation locally; the qBraid demo did sample 1,024 shots/circuit" |
| 30 | "~70–100% sector retention" (if used) | SUPPORTED but trivial | 3,072/3,072 on a **noise-free simulator**; hardware projected 72% (`resource_roadmap`) | "100% on a noiseless simulator; 72% projected on hardware" |

### Slide 7 and Speaker Script

| # | Claim | Verdict | Justifying statistic | Corrected wording |
|---|---|---|---|---|
| 31 | "70-qubit GQE-SQD" | SUPPORTED (roadmap) | `resource_roadmap` `cas_35e_35o_70q.qubits = 70` | keep |
| 32 | Script L4 "All figures below are measured on 2,477 real TDC molecules" | NEEDS-HEDGE | The four SOTA figures quoted at L34 are literature, not measured | "our results are measured on 2,477 molecules; leaderboard values are citations" |
| 33 | Script L34 "our classical anchor scores `measured`" | **UNSUPPORTED (editorial)** | Literal unfilled template tokens appear twice | fill with 0.646→0.682 (CYP3A4) etc., or drop |
| 34 | Script L10 "**improve** low-data ADMET prediction" | NEEDS-HEDGE | QRC tier macro Δ +0.0021, CI [−0.0349, +0.0400]; fair-comparator Half-Life QC Δ −0.004 | "QC/SQD improves Half-Life within the matched ablation pipeline; QRC is neutral overall and negative on both clearance endpoints" |
| 35 | Script "~710 words (~142 WPM)" | NEEDS-HEDGE (minor) | 681 spoken words incl. transitions → ~4.8 min | "~680 words" |

### Claims that are significantly NEGATIVE (must not be hidden)

| Claim context | Verdict | Statistic |
|---|---|---|
| QRC on Clearance_Hepatocyte | shipped pooled p=0.048 "significant"; **not significant after Holm** (0.192); corrected molecule bootstrap p=0.799; 2/5 seeds positive | Δ −0.0301 (pooled) / +0.0075 (seed-avg molecule) |
| QRC on Clearance_Microsome | shipped pooled p=0.012 "significant"; **not significant after Holm** (0.060); corrected molecule p=0.629; 2/5 seeds positive | Δ −0.0268 (pooled) / +0.0229 (seed-avg molecule) |
| QC/SQD on Clearance_Microsome | not significant; negative in 4/5 seeds | Δ −0.0140, CI [−0.0397, +0.0098] |

The pooled-bootstrap "QRC is significantly worse on clearance" claim does not survive multiplicity or a molecule-level recomputation. Either way it is not a win, and the deck should not imply otherwise.

---

## 3. Summary — claims that MUST change before the pitch

Ranked by risk if left as-is:

1. **Slide 4, Half-Life row** — "best 0.268 vs anchor 0.527" is self-contradictory and the gain is a comparator artifact. **Highest risk.** Replace the whole row with the tuned-protocol numbers (baseline MLP 0.527; QC/SQD fair Δ −0.004).
2. **Slide 4, CYP2D6 and Microsome rows** — "best" tier is lower than the anchor in the same row. Fix or remove the "best tier" column.
3. **Slide 2 / Slide 5 / Slide 7 — "QC/SQD carries the largest SHAP share on CYP substrates"** — directly contradicted by the cited chart (qc_sqd is 4th–6th of 6). Delete or invert.
4. **Slide 5 — "paired with bootstrap 95% CIs"** at 25% — no such CI exists. Delete "bootstrap CIs" from the 25% claim.
5. **Slide 1 / Slide 6 / Slide 7 — "12-qubit NISQ hardware"** — it is a simulator. Reword to "GPU statevector simulator".
6. **Slide 3 / Slide 6 — "zero barren plateaus, zero variational loops"** — mark as a method property ("by construction"), not a measured result.
7. **Slide 3 — "bloqade-analog 0.16.9"** — not installed; remove the version.
8. **Slide 6 — "sub-millisecond inference"** — no timing artifact; delete or measure.
9. **Speaker script — the two `measured` template tokens** — fill or delete before delivery.
10. **Any "quantum advantage" / uniform-improvement language** — the macro CI spans zero and the only surviving positive is Half-Life within one pipeline. See `RECOMMENDED_PITCH_FRAMING.md`.

## 4. What IS defensible

- The pipeline exists, is reproducible (per-seed scores reproduce to 0.00e+00; see `per_molecule_probe.json`), and runs on real TDC data across 2,477 molecules and 5 scaffold seeds.
- **Half-Life_Obach is the single endpoint with a consistent positive signal**: 5/5 seeds positive, Δ = +0.106, sd = 0.049 (d/sd = 2.14), survives molecule-level Holm (p_holm = 0.012). It does **not** survive seed-level Holm (0.052) and does **not** survive a fair tuned classical comparator (−0.004).
- The neural multi-task head (no quantum features) accounts for most of the Half-Life lift (+0.089); the quantum features add +0.017 ± 0.042 on top.
- All other five tasks: null or directionally negative. Say so.
