# Submission checklist — Challenge 1 (Excelsior Labs)

**Deadline:** Dec 2, 2026, 11:59 PM CT · **Judging:** Dec 3 · **Winners notified:** Dec 4
· **Winning presentation:** Dec 7, Quantum Developer Day

Generated 2026-11-28. Every row below was executed in this session; the command
shown is the one to re-run.

---

## Where to submit

**Repository:** https://github.com/dev25bansal-ops/cytoq-admet — public, 226 commits,
`master` is the default branch.

Verified end to end on 2026-11-30:
- anonymous API read returns 200
- `raw.githubusercontent.com` README fetch returns 200
- a fresh clone from that URL runs `demo.py` to PASSED in 3.5 s

The largest tracked file is `classical_features.npz` at 24.7 MB, under the 25 MB per-file
limit. Two 26–28 MB screening outputs were stripped to summaries because nothing depends
on their per-molecule rows; each records the command that regenerates them.

## Deliverables

| # | Deliverable | Path | State |
| --- | --- | --- | --- |
| 1 | 7-slide deck (markdown source) | `04_pitch_roadmap/slides_content/DECK_7_SLIDES.md` | 8 sections, all fit A4 |
| 2 | Rendered deck (print-ready HTML) | `04_pitch_roadmap/slides_content/DECK_7_SLIDES.html` | 23,598 bytes, 8 pages |
| 2a | ~~Print-ready PDF~~ | removed at the author's request; the deck ships as PPTX only | deleted |
| 2b | Designed PowerPoint | `04_pitch_roadmap/slides_content/DECK_7_SLIDES.pptx` | 9 designed slides, speaker notes embedded, schema-validated |
| 2c | Deck generator | `04_pitch_roadmap/slides_content/build_pptx.js` | pptxgenjs source; rebuild with `NODE_PATH=/tmp/pptxgen/node_modules node build_pptx.js` |
| 2d | Swimmer-plot data | `04_pitch_roadmap/slides_content/charts/verified_effects_swimmer.json` | emitted from the artifacts by `05_leader_integration/make_swimmer_plot.py`; slide 6 reads it, so no number is hand-copied |
| 2e | Written project report (PDF) | `04_pitch_roadmap/report/CytoQ_ADMET_Final_Project_Report.pdf` | 21 A4 pages, 10 sections + 3 appendices; every heading page number in the TOC verified against the rendered PDF; Figure 1 re-rendered from the artifacts at build time |
| 2f | Report build script | `04_pitch_roadmap/report/build_report.py` | concatenates `report_part1..5.html` + `report.css`, re-runs the swimmer plot, prints to PDF with headless Chrome; `python 04_pitch_roadmap/report/build_report.py` |
| 3 | 5-minute speaker script | `04_pitch_roadmap/slides_content/SPEAKER_SCRIPT.md` | 636 words = 4.39 min @145wpm, 4.89 @130 |
| 4 | Repository README | `README.md` | headline matches the 1370-cell record |
| 5 | Complete negative record | `05_leader_integration/NEGATIVE_RECORD.md` | 46 artifact-backed rows, 1370 cells |
| 6 | Headline verifier | `05_leader_integration/verify_headline_numbers.py` | 24/24 figures |
| 7 | Claim verifier | `05_leader_integration/verify_headline_claim.py` | ALL CHECKS PASSED |
| 8 | Schema audit | `05_leader_integration/schema_audit.py` | 38/38 |
| 9 | Reproducibility audit | `05_leader_integration/REPRODUCIBILITY_AUDIT.md` | all 6 checks pass from a fresh clone, re-verified 2026-11-29 |
| 10 | Live smoke test | `05_leader_integration/smoke_test_batteries.py` | 9/9 batteries (~2 min) |
| 11 | Workflow/roadmap | `04_pitch_roadmap/` | 3-era resource roadmap |
| 12 | Code + artifacts | 4 module dirs + `05_leader_integration/` | 84 tests in the guard suite |
| 13 | **Live demo (~6 s)** | `05_leader_integration/demo.py` | PASSED, re-measures the negative each run |

## Final verification (run before submitting)

```bash
# 0. THE DEMO -- one command, ~6 s, what a judge should run first
#    (use a venv; a bare python may lack numpy/pandas and will say so)
#    01_data_baselines/.venv/Scripts/python.exe 05_leader_integration/demo.py

# 1. Every headline number recomputes from committed artifacts
python 05_leader_integration/verify_headline_numbers.py      # expect: all 24 reproduce

# 2. No document claims what the artifacts do not support
python 05_leader_integration/verify_headline_claim.py        # expect: ALL CHECKS PASSED
python 05_leader_integration/check_doc_claims.py             # expect: PASS

# 3. Deck prints one A4 page per slide
python 05_leader_integration/check_deck_geometry.py          # expect: all slides fit

# 4. Data contract
python 05_leader_integration/schema_audit.py --root .         # expect: 38/38

# 5. Live code smoke test (re-runs 9 fast batteries, ~2 min)
python 05_leader_integration/smoke_test_batteries.py         # expect: all 9 reproduce

# 6. Guard suite (84 guards + the self-count check; 21 corrupt and assert failure, 7 clean-state ones mutation-probed)
02_quantum_chemistry_sqd/.venv/Scripts/python.exe -m pytest 05_leader_integration/tests -q   # expect: 89 passed = 84 guards + 1 self-count + 1 headline + 3 integration
```

## What the submission claims (and what it does not)

**Claims:**
1. A reproducible hybrid pipeline for 6 coupled ADMET endpoints, schema-validated,
   with real CUDA-Q GPU execution and qBraid simulator cross-checks.
2. A quantified ADMET negative: no tested quantum method beats the classical state of practice across the measured ADMET endpoints. The separate DYRK1A QSAR reconstruction is bounded: fixed-grid PQK survives Laplacian/poly3 controls, but fully nested selection yields only +0.0031 on scaffolds (9/10, p=0.0107) and +0.00075 on stratified splits (7/10, p=0.172), failing the two-protocol significance rule.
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

All 46 artifact-backed rows (45 unique artifact files; QRC fair-tuning and replication are separate rows) committed with artifacts, 1370 measured cells, 24 headline figures
verifying, 89 tests passing (84 guards), and `demo.py` reproducing the central negative in
about 6 seconds. Re-verify with the commands above rather than trusting this line --
it went stale once already.
