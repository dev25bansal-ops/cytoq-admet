"""Verify that the flagged H3/LD50_Zhu cell was a subsampling artifact.

The pursuit2 battery once flagged `H3/LD50_Zhu` as Holm-significant positive
(+0.028, 15/15 repeats). This script re-tests that specific claim across the
variable that produced it -- the MAX_N subsample cap -- and shows the cell is
negative at every configuration, i.e. the flag did not survive its own
sensitivity check.

Run:
    python 05_leader_integration/verify_h3_artifact.py
Exit code 0 iff every tested configuration is negative (confirming artifact).
"""
from __future__ import annotations

import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "05_leader_integration"))
sys.path.insert(0, str(REPO / "01_data_baselines" / "tdc_export"))

import quantum_pursuit2 as P  # noqa: E402
from preflight_gate import align_qc_features  # noqa: E402
from sklearn.decomposition import PCA  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402

CONFIGS = [(400, 7), (400, 99), (600, 7), (800, 7), (800, 99), (1500, 7)]
REPEATS = 2


def load_ld50():
    c = np.load(P.SPLITS / "classical_features.npz", allow_pickle=False)
    q = np.load(REPO / "02_quantum_chemistry_sqd" / "artifacts" / "qc_sqd_features_all.npz",
                allow_pickle=False)
    master = pd.read_csv(P.SPLITS / "molecules_master.csv")
    id2s = dict(zip(master.mol_id.astype(str), master.canonical_smiles.astype(str)))
    s2row = {id2s[m]: i for i, m in enumerate(c["mol_ids"].astype(str)) if m in id2s}
    qrow = {m: i for i, m in enumerate(q["mol_ids"].astype(str))}
    rid = c["mol_ids"].astype(str)
    Xc = np.hstack([c["morgan_fp"], c["rdkit_desc"]]).astype(np.float32)
    Xq = q["qc_features"]
    df = pd.read_csv(sorted(P.SPLITS.glob("task_LD50_Zhu_seed*.csv"))[0])
    pool = (df[["canonical_smiles", "y"]]
            .drop_duplicates("canonical_smiles", keep="first").reset_index(drop=True))
    rows = [(s2row[r.canonical_smiles], float(r.y), str(r.canonical_smiles))
            for r in pool.itertuples(index=False) if r.canonical_smiles in s2row]
    scaff = np.array([P.export_tdc.compute_murcko_scaffold(r[2]) for r in rows], dtype=object)
    return rows, scaff, Xc, Xq, qrow, rid


def h3_at_cap(rows, scaff_all, Xc, Xq, qrow, rid, max_n: int, pick_seed: int) -> tuple[int, float]:
    rng0 = np.random.default_rng(pick_seed)
    groups = defaultdict(list)
    for p, g in enumerate(scaff_all):
        groups[g].append(p)
    picked, cnt = [], 0
    for g in rng0.permutation(list(groups)):
        for p in groups[g]:
            picked.append(p)
            cnt += 1
        if cnt >= max_n:
            break
    picked = np.array(sorted(picked))
    y = np.array([rows[p][1] for p in picked])
    Xcls = Xc[[rows[p][0] for p in picked]]
    Xqc = align_qc_features([rid[rows[p][0]] for p in picked], qrow, Xq, "LD50_Zhu", 0.99)
    scaff = scaff_all[picked]

    g = defaultdict(list)
    for pp, ss in enumerate(scaff):
        g[ss].append(pp)
    gids = list(g)
    fit = P.make_fit("rf")
    ds = []
    for rep in range(REPEATS):
        rng = np.random.default_rng(5000 + rep)
        order = list(rng.permutation(len(gids)))
        fo = {gids[k]: i % 5 for i, k in enumerate(order)}
        fm = np.array([fo[s] for s in scaff])
        for f in range(5):
            te, tr = fm == f, fm != f
            if tr.sum() < 50:
                continue
            sc = StandardScaler().fit(Xcls[tr])
            nc = min(54, Xcls.shape[1], int(tr.sum()) - 1)
            pca = PCA(n_components=nc, random_state=rep).fit(sc.transform(Xcls[tr]))
            pa = fit(pca.transform(sc.transform(Xcls[tr])), y[tr],
                     pca.transform(sc.transform(Xcls[te])), "regression", rep)
            pq = fit(Xqc[tr], y[tr], Xqc[te], "regression", rep)
            ds.append(P.score("spearman", y[te], pq) - P.score("spearman", y[te], pa))
    return len(picked), float(np.mean(ds))


def main() -> int:
    rows, scaff, Xc, Xq, qrow, rid = load_ld50()
    print(f"LD50_Zhu full pool: {len(rows)} molecules\n")
    any_positive = False
    for max_n, seed in CONFIGS:
        n, d = h3_at_cap(rows, scaff, Xc, Xq, qrow, rid, max_n, seed)
        flag = "POSITIVE" if d > 0 else "negative"
        any_positive |= d > 0
        print(f"cap={max_n:5d} pick_seed={seed:3d}: n={n:5d} H3 delta={d:+.4f}  {flag}")
    print()
    if any_positive:
        print("RESULT: at least one configuration positive -> the flagged cell "
              "is NOT fully explained by the cap; investigate further.")
        return 1
    print("RESULT: negative in every configuration -> the flagged +0.028 cell "
          "does not survive a cap/seed sensitivity check; treat as artifact.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())