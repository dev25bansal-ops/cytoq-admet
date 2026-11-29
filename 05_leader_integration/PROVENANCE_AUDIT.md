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

## Not yet verified this way

The 23 other batteries were not regenerated in this pass, mostly because they are
slow (`quantum_rydberg_and_mp2_nonlinear.py` ~17 min, `quantum_atom_som.py`
~5 min, several others 1–10 min). Their artifacts are checked against the
documents by `check_doc_claims.py`, but not against their own scripts.

Scaling this up is a batch job, not a research question: run each script, diff,
repeat. If any of them fails to regenerate, the failure mode will look exactly
like the three above — a field present in the artifact and absent from the
script's output.
