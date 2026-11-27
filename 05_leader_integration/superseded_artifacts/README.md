# Superseded artifacts

These JSON files were committed during the project but have **no generating script
and are cited by no document**. They are kept rather than deleted because they are
part of the audit trail — if a number in one of them ever turns out to matter, the
provenance should be recoverable.

They were moved here after a check found nine committed artifacts with no script
that writes them. Of those nine:

- `superseded_pursuit2_run_with_h3_artifact.json` — deliberately kept as the record
  of a withdrawn result; stays in `05_leader_integration/`.
- `barrier_sample.json`, `barrier_sample2.json` — **inputs** to the barrier probe,
  not outputs, so having no generator is correct. They stay where they are.
- `fair_comparison_independent.json`, `live_schema_audit_report.json` — cited by
  `fair_comparison_independent.py` and `STATUS_AND_ADVICE.md` respectively. Stay.
- `cv_smoke.json`, `cv_veith_check.json`, `study_cyp20.json` — exploratory runs from
  the early study phase, superseded by `repeated_cv_full.json` and the 315-cell
  pursuit batteries. Archived here.
- `barrier_endpoints_keep.json` — a scratch file created mid-run to preserve partial
  results during a restart; its contents are a subset of
  `barrier_endpoints.json`. Archived here.

## Why this matters

An artifact that exists but cannot be regenerated is indistinguishable from a
hand-edited one. The project's own rule — every claim traces to a committed
artifact produced by committed code — was violated by these four. Moving them out
of the analysed path restores the rule for everything that remains.

## Reproducing the rest

See the "Re-run the analysis from scratch" section of the top-level README. Every
JSON left in `05_leader_integration/` is written by one of those commands, except
the two input files and the deliberately-kept superseded record.
