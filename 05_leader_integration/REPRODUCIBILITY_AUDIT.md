# Reproducibility audit — fresh clone

**Run:** 2026-11-28. **Purpose:** prove that a judge who clones this repository
and runs nothing else gets the same numbers we report. This is the check a
reviewer performs first, and it is the one form of verification that cannot be
satisfied by the working tree being in a good state.

---

## Method

```bash
git clone . /tmp/freshclone          # 583 tracked files, 47 JSON artifacts
cd /tmp/freshclone
python 05_leader_integration/verify_headline_numbers.py
python 05_leader_integration/check_doc_claims.py
python 05_leader_integration/check_deck_geometry.py
python 05_leader_integration/verify_headline_claim.py
python 05_leader_integration/schema_audit.py --root .
```

The interpreter used is the repository's Env B virtualenv. No environment
variables, no network access, no files copied in from the working tree.

## Result

**Re-verified 2026-11-29 (second pass), at commit `dd1f0bf`**, after eight new audit
artifacts were added across rounds 30-40. A fresh clone was made and every judge-facing
command re-run against it:

| Check | Fresh clone |
| --- | --- |
| `demo.py` | **PASSED in 3.8 s** |
| `verify_headline_numbers.py` | 24/24 |
| `check_doc_claims.py` | PASS |
| `check_deck_geometry.py` | all slides fit |
| `verify_headline_claim.py` | ALL CHECKS PASSED |
| `schema_audit.py --root .` | 38/38 |
| `pytest 05_leader_integration/tests` | **67 passed** |

All eight new artifacts (`premise_audit`, `electronic_proxy_audit`,
`correlation_recoverability_audit`, `real_qc_vs_proxy_audit`, `label_residual_audit`,
`split_leakage_audit`, `seed_selection_audit`, `citation_audit`) plus
`JUDGING_HANDOFF.md` were confirmed tracked, so the guards that read them work in a
clone and not only in the author's working tree.

**First pass: re-verified 2026-11-29**, 43 commits after the original audit. The earlier table
said 17/17 because the headline verifier had 17 checks then; it has 24 now, so the
old row was stale in a way that would have understated the work while looking
authoritative. The table below is the current measurement.

| Check | Working tree | Fresh clone |
| --- | --- | --- |
| `verify_headline_numbers.py` | 24/24 | **24/24** |
| `check_doc_claims.py` | PASS | **PASS** |
| `check_deck_geometry.py` | all slides fit | **all slides fit** |
| `verify_headline_claim.py` | ALL CHECKS PASSED | **ALL CHECKS PASSED** |
| `schema_audit.py --root .` | 38/38 | **38/38** |
| `demo.py` (~6 s end to end) | PASSED | **PASSED in 5.9 s** |

Every artifact is committed. No `.venv` is tracked (0 in the clone), so the
clone is source + data only, as it should be.

## What this establishes

The claim "every headline number is recomputable from committed artifacts" is
now demonstrated rather than asserted: the artifacts, the verifiers and the
documents are all in the clone, and the verifiers pass there.

## What it does not establish

- The two virtualenvs are **not** in the repository, so re-running the *analysis*
  (as opposed to re-verifying the artifacts) still needs the environments built
  from the README. The verification path deliberately does not.
- The verifiers read committed JSON; they do not re-run the batteries. A judge
  who wants to check that `quantum_geometric_difference_results.json` came from
  `quantum_geometric_difference_scan.py` must run that script (~10 s).
