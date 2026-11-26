"""Verify that the flagged M1/lgb/CYP2C9_Veith cell was a coverage artifact.

The battery once reported `M1/lgb/CYP2C9_Veith` at +0.024 with 25/30 positive
repeat-folds -- a raw sign-test p of 1.6e-4 that would clear Holm at m=145. The
endpoint's QC coverage is 96.8%, so 3.2% of molecules received an all-zero QC
block (zero-fill). This script shows the cell flips sign when those molecules are
dropped from the pool for both arms, i.e. the "gain" measured the coverage gap.

Run:
    python 05_leader_integration/verify_coverage_artifact.py
Exit code 0 iff the no-zero-fill result is non-positive (confirming artifact).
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

TASK = "CYP2C9_Veith"
REPEATS = 4
MAX_N = 800


def run(rows, Xc, Xq, qrow, rid, zero_fill: bool) -> tuple[int, float, int, int]:
    y = np.array([r[1] for r in rows])
    Xcls = Xc[[r[0] for r in rows]]
    if zero_fill:
        Xqc = align_qc_features([rid[r[0]] for r in rows], qrow, Xq, TASK, 0.99)
    else:
        Xqc = np.stack([Xq[qrow[rid[r[0]]]] for r in rows]).astype(np.float32)
    scaff = np.array([P.export_tdc.compute_murcko_scaffold(r[2]) for r in rows], dtype=object)

    if len(rows) > MAX_N:
        rng0 = np.random.default_rng(7)
        g0 = defaultdict(list)
        for p, gg in enumerate(scaff):
            g0[gg].append(p)
        picked, cnt = [], 0
        for gg in rng0.permutation(list(g0)):
            for p in g0[gg]:
                picked.append(p)
                cnt += 1
            if cnt >= MAX_N:
                break
        picked = np.array(sorted(picked))
        y = y[picked]
        Xcls = Xcls[picked]
        Xqc = Xqc[picked]
        scaff = scaff[picked]

    g = defaultdict(list)
    for p, gg in enumerate(scaff):
        g[gg].append(p)
    gids = list(g)
    fit = P.make_fit("lgb")
    ds = []
    for rep in range(REPEATS):
        rng = np.random.default_rng(5000 + rep)
        order = list(rng.permutation(len(gids)))
        fo = {gids[k]: i % 5 for i, k in enumerate(order)}
        fm = np.array([fo[s] for s in scaff])
        for f in range(5):
            te, tr = fm == f, fm != f
            if te.sum() < 15 or tr.sum() < 100 or len(np.unique(y[tr])) < 2:
                continue
            a = fit(Xcls[tr], y[tr], Xcls[te], "binary", rep)
            b = fit(np.hstack([Xcls[tr], Xqc[tr]]), y[tr],
                    np.hstack([Xcls[te], Xqc[te]]), "binary", rep)
            ds.append(P.score("auprc", y[te], b) - P.score("auprc", y[te], a))
    d = np.array(ds)
    return len(y), float(d.mean()), int((d > 0).sum()), int(d.size)


def main() -> int:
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

    df = pd.read_csv(sorted(P.SPLITS.glob(f"task_{TASK}_seed*.csv"))[0])
    pool = (df[["canonical_smiles", "y"]]
            .drop_duplicates("canonical_smiles", keep="first").reset_index(drop=True))
    rows = [(s2row[r.canonical_smiles], float(r.y), str(r.canonical_smiles))
            for r in pool.itertuples(index=False) if r.canonical_smiles in s2row]

    n_all, d_fill, pos_fill, m_fill = run(rows, Xc, Xq, qrow, rid, zero_fill=True)
    have = [r for r in rows if qrow.get(rid[r[0]]) is not None]
    print(f"{TASK}: {len(rows)} molecules, {len(have)} with QC features "
          f"({len(have)/len(rows):.1%})")
    n_ok, d_nofill, pos_nofill, m_nofill = run(have, Xc, Xq, qrow, rid, zero_fill=False)

    print(f"  with zero-fill : n={n_all:4d} d={d_fill:+.4f} pos={pos_fill}/{m_fill}")
    print(f"  no zero-fill   : n={n_ok:4d} d={d_nofill:+.4f} pos={pos_nofill}/{m_nofill}")
    print()
    if d_fill > 0 and d_nofill <= 0:
        print("RESULT: gain is present only with zero-fill and disappears without "
              "it -> coverage artifact confirmed.")
        return 0
    print("RESULT: gain survives removal of zero-filled molecules -> NOT a "
          "coverage artifact; investigate as a possible real effect.")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())