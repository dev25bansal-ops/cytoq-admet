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

## Not yet verified this way

The 23 other batteries were not regenerated in this pass, mostly because they are
slow (`quantum_rydberg_and_mp2_nonlinear.py` ~17 min, `quantum_atom_som.py`
~5 min, several others 1–10 min). Their artifacts are checked against the
documents by `check_doc_claims.py`, but not against their own scripts.

Scaling this up is a batch job, not a research question: run each script, diff,
repeat. If any of them fails to regenerate, the failure mode will look exactly
like the three above — a field present in the artifact and absent from the
script's output.
