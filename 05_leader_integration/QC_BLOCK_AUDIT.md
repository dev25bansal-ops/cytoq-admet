# The QC feature block is not quantum chemistry

**Found:** 2026-11-28, during a literature-driven audit of the electronic-structure
channel.

**Status:** the finding is correct and the affected documents have been corrected.
The numerical results in the 315-cell battery are **not** invalidated — see
"What this does and does not change".

---

## 1. What was assumed

The deck, the README and `EVERY_ATTEMPT_VERDICT.md` describe the quantum arm as
adding a block of **"QC/SQD reactivity descriptors"** — HOMO/LUMO energies, gaps,
Mulliken charges, Fukui indices — computed with PySCF on real 3D structures. Slide
3 calls this "Channel 2 — Quantum Chemistry & BS-UHF SQD" and lists
`qc_sqd_features.npz` as "Substrate electronic & reactivity descriptors".

The `EVERY_ATTEMPT_VERDICT.md` M2 section goes further, stating that the one test
with genuine electronic structure on every row used "actual PySCF HF/STO-3G
values (`qc_mask=1`)" with subgroup sizes of 120–169 molecules per endpoint.

## 2. What the artifacts actually hold

`02_quantum_chemistry_sqd/artifacts/` contains five feature matrices with the same
54-column schema. Auditing `qc_mask` per column:

| Artifact | Rows | Valid `qm_*` entries |
| --- | ---: | ---: |
| `qc_sqd_features.npz` | 2,477 | **777** (real PySCF values) |
| `qc_sqd_features_full.npz` | 45,567 | **0** |
| `qc_sqd_features_incremental.npz` | 21,752 | **0** |
| `qc_sqd_features_all.npz` | 68,845 | **0** |
| `qc_gapfill_features.npz` | 1,526 | **0** |

The mechanism is in `reactivity_features/extract_qc_features.py:865`:
`"Explicit no-QM backend producing masked-out QM descriptors (qc_mask=0)"`.
The large matrices were built with that backend, so every one of their 26
`qm_*` columns is zero on every row.

Of the 54 columns, 26 are `qm_*` (all empty in the large artifacts) and 28 are
RDKit Gasteiger charges, RDKit 3D shape descriptors, and SMARTS-pattern `cyp_*`
counts. **All 28 are computed classically from the 2D graph** — none requires a
quantum calculation, and none could not be obtained from RDKit alone.

## 3. Why the existing guards did not catch it

`repeated_scaffold_cv.py:147` computes coverage as `matched / len(rows)` — the
fraction of task molecules that have a **row** in the QC matrix. It never checks
whether that row's `qm_*` entries carry values. Because `qc_sqd_features_all.npz`
has a row for essentially every molecule, coverage reads ~100% and the 95% guard
passes.

`align_qc_features` (`preflight_gate.py:164`) then copies the whole 54-column
block, empty columns included. The subsequent `if Xqc.std() == 0` check does not
fire either, because the 28 RDKit/SMARTS columns have std ≈ 5.08.

So three separate checks each passed while the block contained zero quantum
chemistry. The `quantum_pursuit2.py` M2 arm is the exception: it loads
`qc_sqd_features.npz` separately and restricts to molecules with `qc_mask=1`,
which is a genuine 777-molecule PySCF subgroup.

## 4. What this does and does not change

**Does not change the numerical results.** The batteries measured "classical
features + this 54-column block vs classical features alone". That comparison was
performed as described, and the block simply turned out to be more 2D descriptors.
Every delta and every Holm p-value stands.

**Does change what the results mean.** For the arms that loaded
`qc_sqd_features_all.npz`, the tests measured *"does adding more classical 2D
descriptors help?"* — not *"does adding quantum chemistry help?"*. Since the
answers were negative, the stronger claim survives: even with more classical
descriptors the classical anchor was not beaten. But the weaker framing in the
deck — that a *quantum chemistry* channel was tested and found wanting — is not
what was measured on those arms.

**Genuine quantum chemistry was tested in exactly two places**, and both are
narrower than the deck implies:

1. **M2 subgroup**, 777 molecules with real PySCF HF/STO-3G values, restricted to
   6 endpoints with ≥100 such molecules (120–169 per endpoint). Result:
   **−0.018**, 33% of cells positive, no Holm survivors. This one is real.
2. **`sqd_correlation.npz`**, 324 molecules with real MP2 correlation energies
   (`e_corr`, std 0.31 Ha). Result: **−0.034 to −0.047**. This one is real.

## 5. How this was missed, and the guard that now catches it

The project's own repeated lesson is that *a check is only as good as the
mechanism that keeps it current*. Here the mechanism was coverage-of-rows, which
is the wrong quantity: it answers "is the molecule present in the table?" when the
question that matters is "does the table have anything in it?".

`check_doc_claims.py` guard 7 now loads `qc_sqd_features_all.npz`, counts valid
`qm_*` entries against `qc_mask`, and fails if any document describes that block
as electronic/reactivity descriptors while the count is zero. Verified to fire on
all three real occurrences (README, deck slide 3, deck slide 6 phrasing).

## 6. What a reader should take from this

The two genuine quantum-chemistry tests are small — 777 and 324 molecules — and
both are negative. The large-scale batteries are a valid, and quite strong, test
of whether *extra 2D descriptors* help; they are not evidence about quantum
chemistry at scale, because the quantum columns were empty.

The honest summary for the deck is therefore narrower than "we tested quantum
chemistry at 70,000 molecules and it did not help". It is: **we tested quantum
chemistry on 777 and 324 molecules (two independent electronic-structure
computations) and it did not help; and we separately tested whether a much larger
block of classical descriptors helps, at 68,845 molecules, and it does not.**

Both are negative. Only the first is about quantum chemistry.
