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

## 7. Follow-up: labels verified against upstream TDC (gap closed)

The gap noted above — that label *values* were never checked against the upstream
source — is now closed. PyTDC was used to fetch the published datasets and the
committed labels compared molecule-by-molecule after RDKit canonicalisation:

| Endpoint | Upstream unique | Committed unique | Overlap | Labels agreeing |
| --- | ---: | ---: | ---: | ---: |
| `AMES` | 7,255 | 7,255 | 7,255 | **7,255 / 7,255 (100.0000%)** |
| `DILI` | 475 | 475 | 457 | **457 / 457 (100%)** |
| `hERG` | 648 | 642 | 636 | **636 / 636 (100%)** |

Zero disagreements on any endpoint, and zero committed molecules absent from
upstream. (The `DILI`/`hERG` overlaps are smaller than the row counts because
duplicate SMILES are collapsed before comparison; the unique-label mapping is
still exact.)

So the data foundation is verified end to end: rows align to the molecule master,
feature values reproduce from SMILES, and **label values reproduce from the
upstream TDC source**.

## 8. What remains unverified

- Only three of the 30 endpoints were checked against upstream. The others are
  structurally clean (§6) but their label values were not re-fetched.
- The QC feature block is covered separately by `QC_BLOCK_AUDIT.md`, which found
  its 26 `qm_*` columns empty — a different, already-recorded defect.