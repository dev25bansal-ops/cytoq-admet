"""Fit and apply the correlation-hardness predictor; regenerate the ranking.

WHY THIS FILE EXISTS
--------------------
`hardness_ranked.json` holds the model that ranks 49,115 molecules by predicted
correlation hardness -- the artifact behind the deck's headline "sp3 fraction
predicts it at rho = 0.798 held out". It was produced by a throwaway script that
was deleted, so **no committed code regenerates it**. The README's reproduce
section therefore could not actually reproduce the ranking.

This is that script, with the fit made explicit and the split recorded.

DESIGN
------
Inputs : hardness_confirm.json -- measured MP2 correlation energy for 373 molecules
         hardness_screen.json  -- the 2D descriptors for all 49,115
Features: sp3_frac, arom_frac, spiro, small_rings (chosen because they are the
         descriptors that correlate with the MEASUREMENT, not because they are
         the ones that seemed chemically plausible -- an earlier hand-weighted
         proxy scored rho = -0.154, i.e. backwards)
Fit    : ordinary least squares on a random half
Report : Spearman on the held-out half (this is the number quoted in the deck)
Apply  : the fitted model to every screened molecule, sorted hardest-first

The split seed is fixed so the reported rho is reproducible.

Usage:
    python 05_leader_integration/hardness_ranked_fit.py
Writes: 05_leader_integration/hardness_ranked.json
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

# This script writes a committed artifact whose coefficients the deck quotes. Without
# a BLAS thread pin the fit's last bits vary run to run, so every regeneration -- and
# every test-suite run, since a guard executes this script -- dirties the tree with a
# coin-flip diff. Same convention as the artifact batteries; check_doc_claims enforces
# it for quantum_* scripts but this one is not in that list.
for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
L = REPO / "05_leader_integration"
CONFIRM = L / "hardness_confirm.json"
SCREEN = L / "hardness_screen.json"
OUT = L / "hardness_ranked.json"

FEATURES = ("sp3_frac", "arom_frac", "spiro", "small_rings")
SPLIT_SEED = 0


def main() -> int:
    rows = json.loads(CONFIRM.read_text(encoding="utf-8"))
    # The 49,115 per-molecule rows live in a compressed .npz rather than the .json:
    # as JSON they were 26 MB, over the 25 MB host limit, and a first attempt to fix
    # that by stripping them broke this script with KeyError: 'rows'. The npz keeps the
    # same data at 2.3 MB and needs no regeneration.
    _screen = json.loads(SCREEN.read_text(encoding="utf-8"))
    if "rows" in _screen:
        screen_rows = _screen["rows"]
    else:
        zp = SCREEN.with_name("hardness_screen_rows.npz")
        if zp.is_file():
            z = np.load(zp, allow_pickle=False)
            # Materialise every column ONCE. `z[c][i]` inside the row loop re-decompresses
            # the whole array on each access, so the comprehension was O(n) full
            # decompressions of a 2.3 MB member -- it hung past 90 s on 49,115 rows.
            _cols = {c: z[c] for c in z.files}
            n = len(_cols["smiles"])
            screen_rows = [{c: (str(v[i]) if v.dtype.kind == "U" else float(v[i]))
                            for c, v in _cols.items()} for i in range(n)]
        else:
            print("no rows and no npz; regenerating the screen", flush=True)
            import subprocess as _sp
            _sp.run([sys.executable, str(Path(__file__).with_name("hardness_screen.py"))],
                    cwd=str(Path(__file__).resolve().parents[1]), check=True)
            screen_rows = json.loads(SCREEN.read_text(encoding="utf-8"))["rows"]
    by_smiles = {r["smiles"]: r for r in screen_rows}

    y = np.array([r["mp2_corr_per_e"] for r in rows])
    X = np.array([[by_smiles.get(r["smiles"], {}).get(f, np.nan) for f in FEATURES]
                  for r in rows], dtype=float)
    keep = np.isfinite(X).all(axis=1)
    X, y = X[keep], y[keep]
    print(f"fit pool: {len(y)} molecules with all {len(FEATURES)} descriptors")

    rng = np.random.default_rng(SPLIT_SEED)
    idx = rng.permutation(len(y))
    fit_i, test_i = idx[: len(idx) // 2], idx[len(idx) // 2:]

    mu = X[fit_i].mean(axis=0)
    sd = X[fit_i].std(axis=0) + 1e-9
    Z = (X - mu) / sd

    A = np.column_stack([np.ones(len(fit_i)), Z[fit_i]])
    coef, *_ = np.linalg.lstsq(A, y[fit_i], rcond=None)
    pred = np.column_stack([np.ones(len(test_i)), Z[test_i]]) @ coef
    rho, p = spearmanr(pred, y[test_i])
    print(f"held-out: fit on {len(fit_i)}, test on {len(test_i)} -> "
          f"rho = {rho:+.3f}, p = {p:.1e}")
    for f, c in zip(FEATURES, coef[1:]):
        print(f"    {f:14s} {c:+.5f}")

    # apply to every screened molecule
    # operate on arrays, not a 49k-element list of dicts -- the dict rebuild was the
    # slowest part of this script by far and is unnecessary now that the rows are npz.
    _zp = SCREEN.with_name("hardness_screen_rows.npz")
    if _zp.is_file():
        _z = np.load(_zp, allow_pickle=False)
        Xa = np.column_stack([_z[f].astype(float) for f in FEATURES])
        _cols = {c: _z[c] for c in _z.files}
    else:
        Xa = np.array([[r.get(f, np.nan) for f in FEATURES] for r in screen_rows], dtype=float)
        _cols = None
    Xa = np.nan_to_num(Xa, nan=0.0)
    score = coef[0] + ((Xa - mu) / sd) @ coef[1:]
    order = np.argsort(score)
    if _cols is not None:
        # write the ranked table as npz next to the json summary
        out_rows = {c: v[order] for c, v in _cols.items()}
        out_rows["hardness_mp2_pred"] = score[order]
        np.savez_compressed(OUT.with_name("hardness_ranked_rows.npz"), **out_rows)
        ranked_count = len(score)
        ranked = None
    else:
        ranked = [dict(screen_rows[i], hardness_mp2_pred=float(score[i])) for i in order]

    OUT.write_text(json.dumps({
        "model": {
            "features": list(FEATURES),
            "coef": coef.tolist(),
            "mu": mu.tolist(),
            "sd": sd.tolist(),
            "heldout_rho": float(rho),
            "heldout_p": float(p),
            "fit_n": int(len(fit_i)),
            "test_n": int(len(test_i)),
            "split_seed": SPLIT_SEED,
        },
        "rows_moved_to": ("hardness_ranked_rows.npz" if ranked is None
                          else None),
        "n_ranked": (ranked_count if ranked is None else len(ranked)),
    }, indent=1), encoding="utf-8")
    print(f"ranked {ranked_count if ranked is None else len(ranked)} molecules -> "
          f"{OUT.name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())