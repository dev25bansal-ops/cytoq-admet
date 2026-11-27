"""Were the SCF-failure molecules predicted WORSE? Saved as an artifact.

WHY THIS FILE EXISTS
--------------------
The barrier probe lost 10 of 36 molecules to SCF failure, and every failure was an
aromatic heterocycle -- where mean-field breaks down most. Analysing only the
survivors biases the test AGAINST finding a link between methodological
disagreement and prediction error.

There is a rigorous way to use the failures: a molecule where UHF cannot converge
is one where mean-field fails completely, the limiting case of a large gap. If the
link exists, those molecules should be predicted worst.

This was run once inline and its p-values were quoted in the deck and in
HARDNESS_SEARCH.md without ever being written to a file -- the one result in this
project with no artifact behind it. This makes it reproducible.

Usage:
    python 05_leader_integration/scf_failure_test.py
Writes: 05_leader_integration/scf_failure_test.json
"""
from __future__ import annotations

import json
import sys
import glob
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "01_data_baselines" / "tdc_export"))
sys.path.insert(0, str(REPO / "05_leader_integration"))

import export_tdc  # noqa: E402
from preflight_gate import signed_log  # noqa: E402

S = REPO / "01_data_baselines" / "artifacts_full"
OUT = REPO / "05_leader_integration" / "scf_failure_test.json"


def main() -> int:
    from rdkit import Chem, RDLogger
    RDLogger.DisableLog("rdApp.*")

    ok = {r["smiles"] for r in
          json.load(open(REPO / "05_leader_integration" / "barrier_endpoints.json"))}
    attempted = {}
    for f in ("barrier_sample", "barrier_sample2"):
        p = REPO / "05_leader_integration" / f"{f}.json"
        if not p.is_file():
            continue
        for task, items in json.loads(p.read_text(encoding="utf-8")).items():
            for it in items:
                attempted[it["smiles"]] = task

    c = np.load(S / "classical_features.npz", allow_pickle=False)
    master = pd.read_csv(S / "molecules_master.csv")
    id2s = dict(zip(master.mol_id.astype(str), master.canonical_smiles.astype(str)))
    s2row = {id2s[m]: i for i, m in enumerate(c["mol_ids"].astype(str)) if m in id2s}
    X = np.hstack([c["morgan_fp"], c["rdkit_desc"]]).astype(np.float32)

    out = {"attempted": len(attempted), "converged": len(ok),
           "failed": len(attempted) - len(ok), "endpoints": {}}

    for task in ("Half_Life_Obach", "Solubility_AqSolDB", "LD50_Zhu"):
        mine = {m for m, t in attempted.items() if t == task}
        if len(mine) < 8:
            continue
        src = sorted(glob.glob(str(S / f"task_{task}_seed*.csv")))[0]
        df = pd.read_csv(src)
        pool = df[["canonical_smiles", "y"]].drop_duplicates("canonical_smiles", keep="first")
        rows = []
        for r in pool.itertuples(index=False):
            m = Chem.MolFromSmiles(str(r.canonical_smiles))
            if m is None:
                continue
            k = Chem.MolToSmiles(m)
            if k in mine and k in s2row:
                rows.append((s2row[k], float(r.y), k))
        if len(rows) < 8:
            continue

        idx = np.array([r[0] for r in rows])
        y = np.array([r[1] for r in rows])
        sc = StandardScaler().fit(X[idx])
        Xs = sc.transform(X[idx])
        errs = np.zeros(len(y))
        cnt = np.zeros(len(y))
        for rep in range(5):
            for tr, te in KFold(5, shuffle=True, random_state=rep).split(Xs):
                m = RandomForestRegressor(120, min_samples_leaf=2,
                                          random_state=rep, n_jobs=4)
                m.fit(Xs[tr], signed_log(y[tr]))
                errs[te] += np.abs(signed_log(y[te]) - m.predict(Xs[te]))
                cnt[te] += 1
        errs /= np.maximum(cnt, 1)

        conv = np.array([r[2] in ok for r in rows])
        if conv.all() or (~conv).all():
            continue
        a, b = errs[conv], errs[~conv]
        u, pv = mannwhitneyu(b, a, alternative="greater")
        out["endpoints"][task] = {
            "n_converged": int(conv.sum()), "n_failed": int((~conv).sum()),
            "mean_err_converged": float(a.mean()),
            "mean_err_failed": float(b.mean()),
            "mannwhitney_p_failed_worse": float(pv),
            "verdict": ("failures predicted worse" if pv < 0.05
                        else "no difference -- bias does not hide an effect"),
        }
        print(f"{task:22s} conv n={conv.sum()} err={a.mean():.3f} | "
              f"failed n={(~conv).sum()} err={b.mean():.3f} | p={pv:.3f}",
              flush=True)

    OUT.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nwrote {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())