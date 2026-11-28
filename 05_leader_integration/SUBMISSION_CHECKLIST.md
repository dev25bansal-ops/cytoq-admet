# Submission checklist — Challenge 1 (Excelsior Labs)

**Deadline:** Dec 2, 2026, 11:59 PM CT · **Judging:** Dec 3 · **Winners notified:** Dec 4
· **Winning presentation:** Dec 7, Quantum Developer Day

Generated 2026-11-28. Every row below was executed in this session; the command
shown is the one to re-run.

---

## Deliverables

| # | Deliverable | Path | State |
| --- | --- | --- | --- |
| 1 | 7-slide deck (markdown source) | `04_pitch_roadmap/slides_content/DECK_7_SLIDES.md` | 8 sections, all fit A4 |
| 2 | Rendered deck (print-ready HTML) | `04_pitch_roadmap/slides_content/DECK_7_SLIDES.html` | 21,721 bytes, 8 pages |
| 3 | 5-minute speaker script | `04_pitch_roadmap/slides_content/SPEAKER_SCRIPT.md` | ~730 words, 7 slides + Q&A |
| 4 | Repository README | `README.md` | headline matches 921-cell record |
| 5 | Complete negative record | `05_leader_integration/NEGATIVE_RECORD.md` | 38 batteries, 1052 cells |
| 6 | Headline verifier | `05_leader_integration/verify_headline_numbers.py` | 21/21 figures |
| 7 | Claim verifier | `05_leader_integration/verify_headline_claim.py` | ALL CHECKS PASSED |
| 8 | Schema audit | `05_leader_integration/schema_audit.py` | 38/38 |
| 9 | Reproducibility audit | `05_leader_integration/REPRODUCIBILITY_AUDIT.md` | 17/17 from a fresh clone (at `ba0aeae`) |
| 10 | Live smoke test | `05_leader_integration/smoke_test_batteries.py` | 9/9 batteries (~2 min) |
| 11 | Workflow/roadmap | `04_pitch_roadmap/` | 3-era resource roadmap |
| 12 | Code + artifacts | 4 module dirs + `05_leader_integration/` | 80/80 tests |

## Final verification (run before submitting)

```bash
# 1. Every headline number recomputes from committed artifacts
python 05_leader_integration/verify_headline_numbers.py      # expect: all 21 reproduce

# 2. No document claims what the artifacts do not support
python 05_leader_integration/verify_headline_claim.py        # expect: ALL CHECKS PASSED
python 05_leader_integration/check_doc_claims.py             # expect: PASS

# 3. Deck prints one A4 page per slide
python 05_leader_integration/check_deck_geometry.py          # expect: all slides fit

# 4. Data contract
python 05_leader_integration/schema_audit.py --root .         # expect: 38/38

# 5. Live code smoke test (re-runs 9 fast batteries, ~2 min)
python 05_leader_integration/smoke_test_batteries.py         # expect: all 9 reproduce

# 6. Full test suite (80 tests, all modules)
<env-b>/python -m pytest <9 test files> -q                   # expect: 80 passed
```

## What the submission claims (and what it does not)

**Claims:**
1. A reproducible hybrid pipeline for 6 coupled ADMET endpoints, schema-validated,
   with real CUDA-Q GPU execution and qBraid simulator cross-checks.
2. A quantified negative: 1052 measured cells across 38 batteries, zero Holm
   survivors, with the **mechanisms measured** (sample-complexity wall; 2D graph
   sufficiency; `24.09 kcal/mol` barrier gaps uncorrelated with ADMET at `ρ=0.03`).
3. A falsifiable proposal: correlated `CAS(14e,14o)` Compound I barriers, with a
   stated predicted effect (`+0.03` to `+0.08` Spearman) and a stated low prior.

**Explicitly not claimed:**
- Any quantum advantage on ADMET, at any sample size, for any architecture.
- The SQD `0.0 kcal/mol` result (retracted as a full-support tautology).
- The QC/SQD descriptor gain (block audit: 26 `qm_*` columns empty at scale).
- The QRC gain (random-width control reproduces it).

## Known limitations stated in the deck

- Classical anchor trails TDC SOTA by `0.012`–`0.093`; the negative rests on the
  *controlled comparison*, not absolute performance.
- Genuine electronic structure covers 777 (HF/STO-3G) and 324 (MP2) molecules —
  an order of magnitude short of what a cliff test needs.
- All quantum results are exact classical simulation; no physical QPU was used
  (0 credits on the account).

## Commit state at time of writing

`40342a0`+ — 31 batteries committed with artifacts,
80 tests passing across all modules, 21 headline figures verifying, 9/9 fast
batteries smoke-tested live.
