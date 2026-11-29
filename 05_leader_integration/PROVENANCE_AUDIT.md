# Provenance audit — does committed code regenerate committed artifacts?

**Run:** 2026-11-28. **Why:** every verifier in this repository reads committed
JSON. None of them proved that JSON *came from* the committed script. An
independent audit named this as the remaining gap after it found one artifact
field (`post_hoc_diagnosis`) that had been hand-inserted. This closes it for the
three fastest batteries, which are also the three most recently added.

## Method

For each battery: back up the committed JSON, re-run the committed script from
scratch, then compare every leaf of the two JSON trees (floats to 1e-9).

```bash
cp 05_leader_integration/<artifact>.json /tmp/regen/<artifact>.committed.json
python 05_leader_integration/<script>.py
# then diff leaf-by-leaf
```

## Result

| Battery | Leaves compared | Differing leaves |
| --- | ---: | ---: |
| `quantum_geometric_difference_scan.py` | 154 | **0** |
| `quantum_ensemble_diversity.py` | 131 | **0** |
| `quantum_property_alignment.py` | 678 | **0** (after fix below) |

Every measured number reproduces exactly. The scripts are deterministic: no
unseeded randomness, no time-dependent fields, no environment dependence.

## What the first run caught

The initial diff found **three** discrepancies, all of the same kind — fields
added by hand after the script last ran:

1. `quantum_geometric_difference_results.json` was missing `n_endpoint_cells`
   when regenerated (guard 8 consumes it; the script did not write it).
2. `quantum_property_alignment_results.json`'s `post_hoc_diagnosis` block was
   entirely hand-inserted, so re-running the script **would have deleted it**.
3. The same artifact's `design.n_cells` was present in both, but the diagnosis
   had a different nested shape than the script now produces.

Both scripts were changed to write those fields themselves. After the change the
diff is zero for all three. A future `git checkout` plus re-run now produces the
committed artifact byte-for-byte.

**This mattered:** without the fix, anyone regenerating the alignment artifact
would have silently lost the rank-transform control that the deck and the
verifier both cite — the artifact would still parse, the verifier would still
pass its other checks, and the diagnosis would simply be gone.

**The control now has its own artifact, and here are its numbers.**
`quantum_property_alignment_control.json` regenerates the control and checks it against
what was originally hand-inserted, within a 0.02 tolerance:

| quantity | raw | after rank transform |
| --- | ---: | ---: |
| quantum | 0.4840 | 0.5839 |
| classical | 0.0441 | 0.5974 |

All four reproduce, `conclusion_holds: true`. So the claim the deck makes — that the
apparent quantum win vanishes once both arms are rank-transformed — rests on a control
that is now reproducible rather than hand-entered. (This file went unreferenced by any
document until an orphan-artifact sweep found it; the numbers above are the link.)

## Two more batteries regenerated, and one needed an undocumented env var

Continuing the regeneration check on the fastest batteries:

| Script | Time | Result |
| --- | ---: | --- |
| `quantum_prior_test.py` | 44 s | regenerates |
| `quantum_qrc_fair_tuning.py` | 682 s | regenerates |

`quantum_prior_test.py` first appeared NOT to reproduce: the fresh run wrote 8 seeds,
while the committed artifact holds 40. The committed artifact is the 40-seed run from the
QPAT scaling test, and the seed count is set by `QPRIOR_SEEDS`, which **no document
mentioned**. With `QPRIOR_SEEDS=40` the output is **byte-identical** to the committed
file.

That is worth recording because the failure mode is quiet: a reviewer who re-ran the
script would get a different artifact, conclude the record was not reproducible, and be
wrong. The variable is now documented in the script's docstring and here.

## Mechanising the regeneration check (`regen_all.py`)

The 23-battery gap above is a batch job, so it now has a harness: `regen_all.py` runs
each `quantum_*.py`, diffs the output against the committed artifact, and classifies
IDENTICAL / DIFFERS (naming the differing keys) / FAILED / SKIPPED_BUDGET. The committed
artifact is copied aside and restored in a `finally` block.

**The harness itself had three defects before it produced trustworthy output**, each
found by inspecting a suspicious result rather than by reading the code:

1. **False DIFFERS with 0 differing keys.** For scripts that ignore `--out` and write in
   place, the freshly generated file *is* the artifact. The digest was taken before the
   restore and the diff after it, so the two disagreed by construction.
2. **16 of 42 batteries reported NO_ARTIFACT.** The script→artifact map guessed from
   filenames, but the convention diverges often: `quantum_cliff_and_qrc_nonlinear.py`
   writes `quantum_cliff_and_qrc_results.json`, `quantum_kernel_pursuit.py` writes
   `quantum_kernel_results.json`. The map now reads the output path out of the script's
   own source, which is definitive.
3. **Killing the batch mid-write truncated an artifact.** `git status` caught it and it
   was restored from HEAD; the harness restores in `finally`, but SIGKILL skips `finally`.
   Worth knowing before anyone stops a long run: check `git status` afterwards.

None of these are findings about the batteries. They are findings about the tool, and
they are recorded because a harness that reports confidently and wrongly is worse than
no harness.

## A battery whose cell count was hand-added, found by the harness

Running the batch found one real provenance defect before the time budget ran out.

`quantum_baseline_strength_results.json` carries `n_cells` **twice**: nested inside
`design` and at the top level. `quantum_baseline_strength.py` only ever wrote the nested
copy. The top-level one — the field `check_doc_claims.py` reads to count cells into the
record's 1,097 — had been **added by hand**, and regenerating the artifact silently
dropped it.

Both values were 2, so no number in the record was wrong. What was wrong is that the
count could not be reproduced from the code, which is exactly the class of defect this
audit exists to find (the same shape as the hand-inserted `post_hoc_diagnosis` above).

The script now writes it, and the regenerated artifact is **byte-identical to HEAD**:

    top-level n_cells = 2, design.n_cells = 2, robust = True, verdict unchanged

**No other battery has this shape.** Scanning every artifact that contains a top-level
`n_cells` against its script's source found no second case.

## A static check for the erasure risk, and two more cases it found

Running every battery takes hours. The retraction-erasure risk found in round 46 does
not need that: it is visible statically. `static_writer_check.py` compares each
artifact's top-level keys against the string literals in its script (plus anything the
script explicitly `_preserve`s). Anything left over is hand-authored and disappears on
re-run. It runs in about a second and covers all 42 batteries.

It immediately found **two more**, both introduced by me in earlier rounds:

| Artifact | Key | What it was |
| --- | --- | --- |
| `quantum_qrc_replication_results.json` | `n_cells_total` | the cell count `check_doc_claims.py` reads |
| `quantum_solubility_sota_results.json` | `known_defect_fixed` | the note recording that both arms were once the same model |

The second is the more uncomfortable one: it is the artifact-level record of a defect
that nearly published a fake null, and regenerating the battery would have deleted the
note explaining why the numbers are trustworthy.

Both keys are now written by their scripts. The check reports clean across all
artifacts and is wired into the test suite, so the class cannot come back.

## Do the scripts still run? (static import check)

`static_writer_check.py` reads source text; it cannot tell whether a script still *runs*.
`import_check.py` imports every script, which executes the top-level `sys.path` setup and
every import statement — enough to catch a moved module, a renamed dependency, or a path
that only worked from one working directory.

Result: **73 of 75 import cleanly.** The two skipped are `demo.py` and `regen_all.py`, both
of which call `main()` at import time and would run a full battery.

That is a clean result, and worth recording precisely because it was a plausible place
for a defect: several batteries reach into sibling directories
(`04_pitch_roadmap/qbraid_runner`, `03_quantum_reservoir_mtl`,
`02_quantum_chemistry_sqd/active_space_sqd`), and a single wrong relative path would make
a battery unreproducible without touching any artifact or document.

## Can the tests themselves fail? (checked, 7 of 7)

A suite of 72 tests in which some cannot fail is worse than no suite, because it reports
safety it does not provide. Six guards this session needed repair, and **every one was
found by trying to make it fail, never by reading it**.

Classified all 72:

| kind | count |
| --- | ---: |
| corrupt something and assert the check fires | 21 |
| may skip when a precondition is absent | 5 |
| assert only a clean state | 46 |

The last group is the risk: a test that says "the document contains X" passes forever if
X is never wrong. So seven of them were mutation-probed by corrupting the exact thing
each claims to protect:

| test | corruption | result |
| --- | --- | --- |
| `real_qc_losing_to_proxy` | flipped every delta sign | **DETECTED** |
| `correlation_recoverability` | R² 0.745 → 0.10 | **DETECTED** |
| `ppbr_containment` | made a PPBR cell positive | **DETECTED** |
| `spoken_script_premise` | reinserted the old opening line | **DETECTED** |
| `shap_claims` | 62.6% → 92.6% | **DETECTED** |
| `2d_blindness_premise` | restored the blind claim | **DETECTED** |
| `literature_gap_hedged` | removed the hedge | **DETECTED** |

**7 of 7.** No test in the suite is assertion-free, and the sampled clean-state tests do
fire when their subject is corrupted. A meta-test now enforces the weakest of these
properties so the suite cannot silently grow an assertion-free test later.

## Not yet verified this way

The 23 other batteries were not regenerated in this pass, mostly because they are
slow (`quantum_rydberg_and_mp2_nonlinear.py` ~17 min, `quantum_atom_som.py`
~5 min, several others 1–10 min). Their artifacts are checked against the
documents by `check_doc_claims.py`, but not against their own scripts.

Scaling this up is a batch job, not a research question: run each script, diff,
repeat. If any of them fails to regenerate, the failure mode will look exactly
like the three above — a field present in the artifact and absent from the
script's output.
