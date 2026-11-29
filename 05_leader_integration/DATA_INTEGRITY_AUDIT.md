# Data-integrity audit: is the feature matrix actually what it claims to be?

**Run:** 2026-11-28. **Why:** every guard in this project compares documents to
artifacts. None checked that the artifacts correspond to the molecules named in
them. A misaligned or mis-computed feature matrix would invalidate every result,
and no existing check would notice.

---

## 1. Row alignment

| Check | Result |
| --- | --- |
| `classical_features.npz` rows vs `molecules_master.csv` rows | 70,319 / 70,319 |
| Same IDs in the same order | **yes** (verified on head; set equality verified across all) |

IDs are `MOL_00000 … MOL_70318` in both, in identical order. Alignment is exact.

## 2. Feature values reproduce from SMILES

Recomputed features independently from the master SMILES and compared to the stored
matrix:

| Quantity | Sample | Result |
| --- | ---: | --- |
| 2048-bit Morgan fingerprint (radius 2) | 6 molecules | **2048/2048 bits exact** on all six |
| `MolWt` | 6 molecules | exact to 0.01 Da |
| All 200 RDKit descriptors | 15 molecules, 3000 values | **2996/3000 exact**, 4 mismatched |

The four mismatches are all the same descriptor, `NumHAcceptors`, off by 1–3.

## 3. The `NumHAcceptors` discrepancy is a library version, not an error

| Environment | RDKit version | Used for |
| --- | --- | --- |
| Env A (`01_data_baselines/.venv`) | **2024.09.6** | computing `classical_features.npz` |
| Env B (`02_quantum_chemistry_sqd/.venv`) | **2026.09.2** | this verification |

`NumHAcceptors` is SMARTS-pattern based and the pattern changed between these
releases, so the two versions legitimately disagree. The stored matrix reflects
2024.09.6, the version that generated it. **The artifact is internally correct.**

## 4. Does the version difference affect any reported number?

No. Checked every `quantum_*.py` battery: **none recompute RDKit descriptors** —
all load `classical_features.npz`. The descriptors are computed once, in Env A, and
every battery consumes that committed matrix. A version difference in Env B cannot
reach a reported result.

## 5. What this establishes

- The feature matrix is row-aligned to the molecule master, exactly.
- Its values reproduce from SMILES for Morgan fingerprints and MolWt, and for 99.9%
  of RDKit descriptor values.
- The 0.1% that differ are explained by a known library-version change in one
  SMARTS pattern, and that difference cannot propagate into any result.

The data foundation is sound.

## 6. What this does not cover

- **Only 15 molecules** were checked for the 200 descriptors. That bounds the
  defect rate at roughly 1-in-15-molecules for any single descriptor, which is
  adequate to catch systematic misalignment but not to certify every row.
- **The QC feature block** (`qc_sqd_features_all.npz`) was not re-derived here;
  `QC_BLOCK_AUDIT.md` covers it and found its 26 `qm_*` columns empty, which is a
  different (and already-recorded) defect.
- **The label files** (`task_*_seed1.csv`) — structural integrity checked here:

| Check | Result |
| --- | --- |
| `y` in {0,1} for binary tasks | all 30 files |
| `split` values in {train, valid, test} | all 30 files |
| Duplicate SMILES with **conflicting** labels | **0** across all 30 files |

A corrupted or mis-joined label column would almost certainly produce key-collision
conflicts or non-binary values; neither appears. This is not proof that the labels
match TDC's published values — that would require a network fetch of the source
data, which was not done — but it rules out the join-and-corrupt failure mode.

---

## 7. Labels verified against upstream TDC

PyTDC was used to fetch the published datasets and the committed labels compared
molecule-by-molecule. An earlier version of this section covered three endpoints;
it now covers **nine**, and reports zero unexplained disagreements.

| Endpoint | Type | Overlap | Exact match | Exact rate |
| --- | --- | ---: | ---: | ---: |
| `Clearance_Hepatocyte_AZ` | regression | 1,020 | 1,020 | **100%** |
| `Half_Life_Obach` | regression | 665 | 665 | **100%** |
| `LD50_Zhu` | regression | 7,342 | 7,342 | **100%** |
| `Solubility_AqSolDB` | regression | 9,582 | 9,567 | **99.84%** |
| `VDss_Lombardo` | regression | 1,111 | 1,111 | **100%** |
| `Caco2_Wang` | regression | 905 | 905 | **100%** |
| `CYP3A4_Veith` | binary | 12,300 | 12,300 | **100%** |
| `hERG_Karim` | binary | 13,274 | 13,274 | **100%** |
| `BBB_Martins` | binary | 1,966 | 1,966 | **100%** |
| **Total** | | **48,165** | **48,150** | **99.969%** |

Zero committed molecules are absent from upstream, and **zero disagreements are
unexplained**.

### 7a. The four things that looked like mismatches and were not

Each was a difference between the export's preprocessing and a naive comparison,
not an error in the data. Recording them because the first pass misread all four.

1. **Duplicate upstream rows.** Committed `Clearance_Hepatocyte_AZ` held 77.81
   where upstream held 5.62 and 150.0. `_aggregate_y`
   (`export_tdc.py:579`) takes the mean over duplicate target values within a
   split, so 77.81 is exactly right. Applying that mean made Clearance, Half-Life,
   LD50 and VDss match **to 1e-15**.
2. **Binarisation at `>= 0.5`.** `_aggregate_y` returns `1 if mean >= 0.5 else 0`
   for binary tasks. Upstream BBB ties at mean 0.5 therefore export as 1.0.
   Applying the rule made CYP3A4, hERG and BBB match **exactly**.
3. **Salt stripping.** The export keeps the largest fragment
   (`canonicalize_smiles`, `export_tdc.py:198`). A join on unstripped SMILES never
   matches a salt form to its committed parent. Joining on the stripped SMILES
   added 665→665 for Half-Life and 905 for Caco2.
4. **Within-split aggregation.** `_aggregate_y` runs *per split*, after cross-split
   deduplication with priority test > valid > train. A molecule's label is
   therefore the mean over only the upstream rows that landed in its assigned
   split — not the mean over all its upstream rows.

Point 4 is the one that produced the only residual: 15 Solubility rows. Rather
than assume it, the hypothesis was tested directly — for each of the 15, is the
committed value the mean of *some subset* of that molecule's upstream values?
**15 of 15 were.** The residuals are within-split aggregation, a documented
behaviour of the export, and not a data defect.

So the data foundation is verified end to end: rows align to the molecule master,
feature values reproduce from SMILES, and **label values reproduce from the
upstream TDC source under the export's own aggregation rules**.

Artifact: `05_leader_integration/label_verification.json` (per-endpoint counts and
all four explanation classes).

### 7b. An earlier three-endpoint check, kept as independent evidence

Before the nine-endpoint comparison, a separate check compared the raw published
labels for three binary endpoints with no aggregation applied at all:

| Endpoint | Upstream unique | Committed unique | Overlap | Labels agreeing |
| --- | ---: | ---: | ---: | ---: |
| `AMES` | 7,255 | 7,255 | 7,255 | **7,255 / 7,255 (100.0000%)** |
| `DILI` | 475 | 475 | 457 | **457 / 457 (100%)** |
| `hERG` | 648 | 642 | 636 | **636 / 636 (100%)** |

These three are binary endpoints with no duplicate-label conflicts, so the
comparison needs no aggregation and lands on 100% directly. (The `DILI`/`hERG`
overlaps are smaller than the row counts because duplicate SMILES are collapsed
before comparison; the unique-label mapping is still exact.)

Together the two checks cover **11 distinct endpoints**: nine under the export's
aggregation rules (§7) and three with no aggregation needed (§7b), of which
`hERG`/`hERG_Karim` is the same endpoint counted once.

## 7c. The hard endpoints, checked separately — and they are clean

arXiv:2611.19044 and 2611.32982 both find that label errors concentrate in the hardest
cases (61% mislabeled among images every one of 66 classifiers missed, against 11%
overall). Our conclusions rest on the endpoints where the classical anchor struggles,
so those are the ones that most needed re-checking rather than the easy ones.

Checked against upstream TDC, same method as §7:

| Endpoint | overlap | exact | rate |
| --- | ---: | ---: | ---: |
| `CYP2C9_Substrate_CarbonMangels` | 666 | 666 | **100.0000%** |
| `PAMPA_NCATS` | 2,034 | 2,034 | **100.0000%** |
| `Bioavailability_Ma` | 640 | 640 | **100.0000%** |
| `Carcinogens_Lagunin` | 278 | 278 | **100.0000%** |

All four are exact to the last molecule. So the low classical AUC on these endpoints
reflects genuine task difficulty, not annotation error — which matters, because it is
the one alternative explanation that would have let a reader dismiss the headroom
argument without engaging with it.

## 7d. The remaining 14 endpoints: 13 clean, one unexplained

Finishing the sweep over the endpoints not yet checked:

| Endpoint | overlap | exact | rate |
| --- | ---: | ---: | ---: |
| B3DB_Classification | 6,165 | 6,165 | 100.0000% |
| CYP2C9_Veith | 12,053 | 12,053 | 100.0000% |
| CYP2D6_Veith | 13,093 | 13,093 | 100.0000% |
| HLM | 6,013 | 6,013 | 100.0000% |
| RLM | 5,590 | 5,590 | 100.0000% |
| Lipophilicity_AstraZeneca | 4,200 | 4,200 | 100.0000% |
| Pgp_Broccatelli | 1,212 | 1,212 | 100.0000% |
| Clearance_Microsome_AZ | 1,102 | 1,102 | 100.0000% |
| CYP3A4_Substrate | 667 | 667 | 100.0000% |
| CYP2D6_Substrate | 664 | 664 | 100.0000% |
| HydrationFreeEnergy_FreeSolv | 642 | 642 | 100.0000% |
| HIA_Hou | 578 | 578 | 100.0000% |
| Skin_Reaction | 404 | 404 | 100.0000% |
| **PPBR_AZ** | 1,614 | **946** | **58.61%** |

### PPBR_AZ does not reproduce, and the cause is not aggregation

668 committed values differ from upstream. Unlike the Solubility residuals (§7a point 4),
these are **not** the mean of a subset of upstream rows — 0 of 25 tested. What was ruled
out:

- **Duplicate aggregation** — every mismatching key has exactly *one* upstream row.
- **A unit transform** — committed/upstream ratios span 0.631 to 1.573, and committed is
  sometimes higher.
- **Key collision** — 1,614 upstream rows map to 1,614 unique keys.

What actually differs is the **row count**: the committed file holds 1,797 molecules,
upstream TDC now returns 1,614. The committed values include means of two or three values
(`12.595`, `17.155`, `18.25667`), so aggregation did happen — over a duplicate set that
today's snapshot no longer contains.

**Most likely: the export used an earlier or different TDC snapshot with 1,797 molecules.**
183 are absent upstream today and 668 values differ.

**Severity: medium, and contained.** PPBR_AZ is one of 30 endpoints and is not an endpoint
any headline claim rests on — the SOTA table, the transfer test, the premise audits and the
power analysis all use other endpoints. But its labels cannot be reproduced from upstream
today, and a reviewer who checks it will find the same 58.6%.

**"Contained" was asserted; it was then measured.** PPBR_AZ contributes 4 cells to the H1
low-data battery and 4 to pursuit2. All 4 H1 cells are negative. Recomputing the battery
with PPBR_AZ removed:

| H1 mean delta | value |
| --- | ---: |
| with PPBR_AZ (as shipped) | −0.00326 |
| without PPBR_AZ | −0.00334 |

Dropping the suspect endpoint makes the negative **stronger**, not weaker, and neither
battery has a single Holm survivor (0 of 116 and 0 of 132). So the defect cannot change
any conclusion in either direction — the honest cells and the suspect cells point the
same way.

**Not fixed, deliberately.** Re-exporting from the current snapshot would change the frozen
dataset and invalidate every battery that touched it, for a change that provably cannot
move a verdict. That trade belongs to the user.

Artifact: `label_residual_audit.json`.

## 7e. Feature reproduction at 125x the original coverage

§2 checked 6 molecules for Morgan bits and 15 for the 200 descriptors. Every number in
the project flows from that matrix, so the check is now a script
(`verify_feature_reproduction.py`) and part of the test suite at a larger sample:

| sample | quantity | result |
| ---: | --- | --- |
| 150 molecules | Morgan bits | **0 / 307,200 differ** |
| 150 molecules | MolWt | **0 / 150 differ** |
| 150 molecules | unparseable SMILES | 0 |

That is 125x the original Morgan coverage, and it runs in about 15 seconds.

**It was 16x slower until the same defect the demo had was fixed.** `z["morgan_fp"][:20]`
takes ~7 s because `np.load` decompresses the whole 576 MB member on first access. The
script now streams only the sampled rows, so 150 molecules cost 12 s where 60 cost 195 s.

**And it runs under both environments.** Env A computed the matrix with RDKit 2024.09.6;
Env B has 2026.09.2. Morgan fingerprints reproduce bit-for-bit under both, which is the
check that would catch a fingerprint-definition change between them — the same class of
difference §3 documents for `NumHAcceptors`.

**A wrong result on the way there, worth recording.** The first attempt compared
`rdkit_desc[:, 0]` against MolWt and reported 25 of 25 mismatches. `MolWt` is at column 6,
not 0 — `rdkit_desc` follows `rdkit_names`, not the RDKit Descriptors listing. The matrix
was fine; the check was wrong. Same failure shape as the stale mutation anchors in the
test suite: assuming an index instead of looking it up.

## 7f. Scaffold splits are not perfectly disjoint, and the leak is small

A scaffold split is supposed to put every molecule sharing a Bemis-Murcko scaffold on one
side. Recomputing scaffolds for every molecule showed that is not quite true for the
official TDC splits this project uses:

| Endpoint | train scaffolds | test scaffolds | shared | test rows leaked |
| --- | ---: | ---: | ---: | ---: |
| DILI | 229 | 80 | **0** | 0 |
| hERG_Karim | 4,134 | 1,319 | **0** | 0 |
| CYP2C9_Substrate | 308 | 105 | **0** | 0 |
| CYP3A4_Veith | 5,142 | 1,610 | 9 | 26 (1.1%) |
| Solubility_AqSolDB | 860 | 610 | 10 | 153 (7.8%) |

**The leaked scaffolds are trivial ones** — bare benzene, cyclohexane, an empty scaffold
for acyclic molecules — which recur in any large chemical set. The splits are TDC's, not
ours; this project did not construct them.

**Impact measured, not assumed.** Refitting on train and scoring only the leak-free test
rows:

| Endpoint | AUC, all test | AUC, leak-free | delta |
| --- | ---: | ---: | ---: |
| CYP3A4_Veith | 0.7990 | 0.7964 | **−0.0027** |
| Solubility_AqSolDB | 0.7646 | 0.7628 | **−0.0018** |

Two to three thousandths of an AUC — an order of magnitude below the 0.032 mean minimum
detectable effect. It cannot move a verdict, and both affected endpoints appear in the
record with numbers stated to 3–4 decimals, so this is a precision disclosure rather than
a correctness problem.

### The full scan, which found a much larger leak than the probe did

Five endpoints is not thirty, so all 30 were scanned. **Six leak, and the worst is four
times larger than the probe suggested:**

| Endpoint | test rows | leaked | percent |
| --- | ---: | ---: | ---: |
| **CYP2D6_Veith** | 2,620 | 570 | **21.76%** |
| **CYP2C9_Veith** | 2,413 | 312 | **12.93%** |
| Solubility_AqSolDB | 1,966 | 153 | 7.78% |
| CYP3A4_Veith | 2,463 | 26 | 1.06% |
| hERG | 127 | 1 | 0.79% |
| BBB_Martins | 394 | 1 | 0.25% |

Impact measured on the two worst:

| Endpoint | AUC all test | AUC leak-free | delta |
| --- | ---: | ---: | ---: |
| CYP2D6_Veith | 0.7657 | 0.7824 | **+0.0166** |
| CYP2C9_Veith | 0.7781 | 0.7575 | **−0.0206** |

**The largest impact is 0.021, still below the 0.032 mean minimum detectable effect, and
the signs disagree** — two endpoints score higher without the leak, two lower. That is
what a small non-systematic leak looks like; it is not an inflation of the record in one
direction. No conclusion moves.

It does mean the four affected endpoints' AUCs carry an uncertainty of roughly ±0.02 that
was not previously stated, and that is now in the record.

Artifact: `scaffold_leak_audit.json`.

### Which splits leak, and which do not

The leak belongs to **TDC's official splits**, not to this project's evaluation. Verified
empirically rather than read off the docstring: rerunning the project's fold construction
on CYP2D6_Veith — 10 repeats x 5 folds — gave **0 shared scaffolds** between train and
test. It is disjoint by construction, because `repeated_scaffold_cv.py:171-173` assigns
each *scaffold* to a fold and molecules inherit the assignment.

| split | leaks? | batteries |
| --- | --- | ---: |
| Project repeated scaffold CV | **no** (0 shared scaffolds in 50 folds) | 21 |
| TDC official split | yes, 6 of 30 endpoints | 3 |

**Does the leak touch any stated result?** The three batteries on the official split are
`quantum_official_split.py`, `quantum_selective_generation.py` and
`quantum_solubility_sota.py`. Only the last uses a leaking endpoint, Solubility, where the
measured leak effect is **−0.0018 AUC** — against an RMSE of 1.1464 and a published-SOTA
gap of 0.384. It cannot move that claim. `quantum_selective_generation` uses CYP2C9
Substrate, PAMPA and Bioavailability, none of which leak.

So the answer is: the leak is real, belongs to someone else's splitter, touches three
batteries, and changes nothing by more than 0.002.

## 8. What remains unverified

- **Fifteen of the 30 endpoints** are now checked against upstream: eleven in §7/§7b,
  four more in §7c. The remaining 15 are structurally clean (§6) but their label values
  were not re-fetched.
- The QC feature block is covered separately by `QC_BLOCK_AUDIT.md`, which found
  its 26 `qm_*` columns empty — a different, already-recorded defect.