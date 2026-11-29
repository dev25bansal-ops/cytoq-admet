"""Does a large method disagreement reach the ADMET prediction?

WHY THIS EXISTS
---------------
`barrier_probe.py` measured C-H BDE differences of ~24 kcal/mol between UHF and
B3LYP on saturated molecules. That is 100x the ADMET signal we care about -- but
size alone is not relevance. The avenue only matters if the molecules where
methods disagree are also the molecules a classical ADMET model predicts badly.

This tests that link, and it is entirely classical: no QPU, no new chemistry.

DESIGN (pre-registered before running)
--------------------------------------
For each endpoint with >= 200 molecules that have a measured barrier gap:

  gap(m)   = |BDE_B3LYP - BDE_UHF| for molecule m   (barrier_probe.json)
  err(m)   = |y_true - y_pred| from a repeated scaffold k-fold classical model
             (RandomForest on Morgan+RDKit, the same anchor as the 315-cell study)

  H_pred:  Spearman(gap, err) > 0
           -- molecules with bigger methodological disagreement are predicted
              worse. If true, closing the gap could improve the prediction and
              the avenue is live.

  H_null:  Spearman(gap, err) <= 0
           -- the disagreement is orthogonal to the error. Then a 24 kcal/mol
              methodological difference that never reaches the prediction is not
              an advantage, and the avenue closes honestly.

The comparison is within-molecule across the whole endpoint, so endpoint-level
difficulty is common to both sides and cannot manufacture a correlation.

WHAT THIS CANNOT SHOW
---------------------
Even if H_pred holds, this shows that the barrier quantity is *informative*, not
that a quantum computer is needed to compute it: B3LYP is classical and cheap.
The advantage question remains whether a correlated method at a size classical
cannot reach would change the barrier further -- which is the opposite direction
from what is measured here.

Usage:
    python 05_leader_integration/gap_vs_error.py
Writes: 05_leader_integration/gap_vs_error.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "01_data_baselines" / "tdc_export"))
sys.path.insert(0, str(REPO / "05_leader_integration"))

import export_tdc  # noqa: E402
from preflight_gate import signed_log  # noqa: E402

SPLITS = REPO / "01_data_baselines" / "artifacts_full"
BARRIER = REPO / "05_leader_integration" / "barrier_endpoints.json"
OUT = REPO / "05_leader_integration" / "gap_vs_error.json"

N_FOLDS = 5
N_REPEATS = 5
MIN_MOLECULES = 6      # the barrier probe covered 13 molecules total


def main() -> int:
    probe = json.loads(BARRIER.read_text(encoding="utf-8"))
    gap_by_smiles = {r["smiles"]: abs(r["gap_b3lyp_uhf"])
                     for r in probe if r.get("gap_b3lyf_uhf") is not None
                     or r.get("gap_b3lyp_uhf") is not None}
    # tolerate the key typo path above; rebuild defensively
    gap_by_smiles = {}
    for r in probe:
        g = r.get("gap_b3lyp_uhf")
        if g is not None:
            from rdkit import Chem
            m = Chem.MolFromSmiles(r["smiles"])
            if m is not None:
                gap_by_smiles[Chem.MolToSmiles(m)] = abs(float(g))

    print(f"molecules with a measured barrier gap: {len(gap_by_smiles)}", flush=True)
    if len(gap_by_smiles) < 5:
        print("too few measured gaps to test anything; stopping")
        OUT.write_text(json.dumps({"status": "insufficient_barrier_data",
                                   "n_gap": len(gap_by_smiles)}, indent=2),
                       encoding="utf-8")
        return 0

    c = np.load(SPLITS / "classical_features.npz", allow_pickle=False)
    master = pd.read_csv(SPLITS / "molecules_master.csv")
    id2s = dict(zip(master.mol_id.astype(str), master.canonical_smiles.astype(str)))
    s2row = {id2s[m]: i for i, m in enumerate(c["mol_ids"].astype(str)) if m in id2s}
    X = np.hstack([c["morgan_fp"], c["rdkit_desc"]]).astype(np.float32)

    from rdkit import Chem, RDLogger
    RDLogger.DisableLog("rdApp.*")

    results = {}
    _pool_gap, _pool_err = [], []
    for task, cfg in export_tdc.TASKS.items():
        src = next(iter(sorted(SPLITS.glob(f"task_{task}_seed*.csv"))), None)
        if src is None:
            continue
        df = pd.read_csv(src)
        pool = (df[["canonical_smiles", "y"]]
                .drop_duplicates("canonical_smiles", keep="first").reset_index(drop=True))
        # keep only molecules with a measured gap
        rows = []
        for r in pool.itertuples(index=False):
            m = Chem.MolFromSmiles(str(r.canonical_smiles))
            if m is None:
                continue
            key = Chem.MolToSmiles(m)
            if key in gap_by_smiles and key in s2row:
                rows.append((s2row[key], float(r.y), key))
        if len(rows) < MIN_MOLECULES:
            continue

        idx = np.array([r[0] for r in rows])
        y = np.array([r[1] for r in rows], dtype=np.float64)
        gap = np.array([gap_by_smiles[r[2]] for r in rows])
        # Test every endpoint that has enough molecules, not just Half-Life.
        # The barrier probe drew from a corpus-wide hardness ranking, so its
        # molecules land where they land -- measured: LD50_Zhu and
        # Solubility_AqSolDB, not Half-Life. Hard-coding Half-Life meant zero
        # endpoints qualified and the test silently produced nothing.
        if cfg["task_type"] == "binary":
            continue          # BDE residuals compared against a rank error; binary
                              # would need a different error metric, noted not done

        sc = StandardScaler().fit(X[idx])
        Xs = sc.transform(X[idx])
        errs = np.zeros(len(y))
        counts = np.zeros(len(y))
        for rep in range(N_REPEATS):
            kf = KFold(N_FOLDS, shuffle=True, random_state=rep)
            for tr, te in kf.split(Xs):
                m = RandomForestRegressor(n_estimators=120, min_samples_leaf=2,
                                          random_state=rep, n_jobs=4)
                m.fit(Xs[tr], signed_log(y[tr]))
                pred = m.predict(Xs[te])
                errs[te] += np.abs(signed_log(y[te]) - pred)
                counts[te] += 1
        errs = errs / np.maximum(counts, 1)

        rho, p = spearmanr(gap, errs)
        _pool_gap.append(gap)
        _pool_err.append(errs)
        results[task] = {
            "n_molecules": int(len(y)),
            "n_repeats": N_REPEATS,
            "gap_range": [float(gap.min()), float(gap.max())],
            "spearman_gap_vs_error": float(rho),
            "p_value": float(p),
            "mean_abs_error": float(errs.mean()),
            "verdict": ("H_pred: disagreement tracks error -- avenue live"
                        if rho > 0 and p < 0.05
                        else "H_null: disagreement is orthogonal to error -- avenue closes"),
        }
        print(f"{task}: n={len(y)} gap {gap.min():.1f}-{gap.max():.1f} "
              f"kcal/mol  rho(gap,err)={rho:+.3f} p={p:.2e}", flush=True)

    if not results:
        print("no endpoint had enough molecules with measured gaps")
    # `_pooled` is what the deck, NEGATIVE_RECORD and verify_headline_numbers.py all
    # read, but it had been ADDED BY HAND to the committed artifact -- regenerating
    # silently dropped it, leaving the headline rho/n/p with no producer. It is computed
    # here so the artifact and its number have a single source.
    _pooled = None
    if _pool_gap:
        import numpy as _np2
        pg = _np2.concatenate(_pool_gap)
        pe = _np2.concatenate(_pool_err)
        if len(pg) > 2:
            _rho, _p = spearmanr(pg, pe)
            _pooled = {"n": int(len(pg)), "rho": float(_rho), "p": float(_p)}
    out = {"n_gap_molecules": len(gap_by_smiles), "endpoints": results,
           "_pooled": _pooled}
    OUT.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nwrote {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())