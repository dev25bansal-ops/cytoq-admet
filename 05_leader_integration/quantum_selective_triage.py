"""Does uncertainty-gated triage beat ranking by point prediction?

WHY THIS EXISTS
---------------
arXiv:2611.01512 ("Abstention Spends Its Budget on Local Label Variance More Than
on Novelty", Nov 2026) audits conformal selective prediction on lipophilicity and
BBBP and finds that at a fixed assay budget, gating on interval width or ensemble
variance did NOT improve hit precision over simply ranking by point prediction.
If true, the practical deliverable for Excelsior Labs is the point ranking alone,
and the "abstain where unsure" framing is a dead end. If false on our endpoints,
selective prediction is a genuine, non-quantum contribution.

arXiv:2611.09373 (Nov 2026) benchmarks 11 calibrated pipelines across 22 TDC
ADMET datasets and finds LightGBM wins more individual datasets than any other
method for both TDC performance and Brier score, with ensemble MC dropout best on
average rank but not separated. Our project uses LightGBM as the anchor, so that
result is a favourable independent check on the baseline, not on the quantum side.

DESIGN (declared before running)
--------------------------------
Endpoints: 8 ADMET classification tasks, 5 repeats x 5 stacked Bemis-Murcko
scaffold folds (same protocol as the prior ticks).
Model:     LightGBM + Morgan + RDKit (the project's anchor).
Uncertainty signals per test molecule:
    - ensemble_sd : std across the 5 repeat-models' predicted probabilities
    - margin      : |p - 0.5|
    - novelty     : Tanimoto distance to the nearest training molecule
Protocol:  At each assay budget B in {5%, 10%, 20%, 30%, 40%}, report
    (a) precision = fraction of positives among the B highest p           [point]
    (b) precision among the B highest p, THEN abstaining the B/2 most
        uncertain half of them, ASSAYING the next B/2 by p instead          [gate]
    (c) precision among the B highest p_upper = p + sd (optimism-ranked)    [bonus]
  If (b) > (a) the abstention gate improves hit precision; if (b) <= (a) it
  does not, reproducing the published negative.
Report per endpoint and pooled across all endpoints with a paired sign test.

Usage:
    02_quantum_chemistry_sqd/.venv/Scripts/python.exe 05_leader_integration/quantum_selective_triage.py
Writes: 05_leader_integration/quantum_selective_triage_results.json
"""
from __future__ import annotations

import os as _os
for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS",
           "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    _os.environ.setdefault(_v, "1")

import json
import sys
import time
from collections import defaultdict
from math import comb
from pathlib import Path

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.preprocessing import StandardScaler

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "05_leader_integration"))
sys.path.insert(0, str(REPO / "01_data_baselines" / "tdc_export"))

import export_tdc  # noqa: E402
from quantum_pqk_allin_real import tanimoto_kernel  # noqa: E402

OUT = REPO / "05_leader_integration" / "quantum_selective_triage_results.json"

BUDGETS = (0.05, 0.10, 0.20, 0.30, 0.40)
REPS = (1, 2, 3, 4, 5)


def sign_p(pos, n):
    return sum(comb(n, k) for k in range(pos, n + 1)) / (2 ** n)


def main() -> int:
    t0 = time.time()
    split_dir = REPO / "01_data_baselines" / "artifacts_full"
    c = np.load(split_dir / "classical_features.npz", allow_pickle=False)
    master = pd.read_csv(split_dir / "molecules_master.csv")
    id2s = dict(zip(master.mol_id.astype(str), master.canonical_smiles.astype(str)))
    s2c = {id2s[m]: i for i, m in enumerate(c["mol_ids"].astype(str)) if m in id2s}
    morgan = c["morgan_fp"]
    rdk = c["rdkit_desc"]

    tasks = ("Bioavailability_Ma", "CYP2C9_Substrate_CarbonMangels",
             "CYP2D6_Substrate_CarbonMangels", "CYP3A4_Substrate_CarbonMangels",
             "DILI", "HIA_Hou", "Carcinogens_Lagunin", "Skin_Reaction")

    results = {}
    pooled = defaultdict(lambda: defaultdict(list))
    for task in tasks:
        fp = split_dir / f"task_{task}_seed1.csv"
        if not fp.is_file():
            continue
        df = pd.read_csv(fp).drop_duplicates("canonical_smiles", keep="first").reset_index(drop=True)
        keep = [i for i, s in enumerate(df["canonical_smiles"].astype(str)) if s in s2c]
        df = df.iloc[keep].reset_index(drop=True)
        rows = np.array([s2c[s] for s in df["canonical_smiles"].astype(str)])
        y = df["y"].to_numpy().astype(int)
        if len(np.unique(y)) < 2:
            continue
        Xm = morgan[rows]
        Xr = np.nan_to_num(rdk[rows].astype(np.float64), nan=0.0, posinf=0.0, neginf=0.0)
        smis = df["canonical_smiles"].astype(str).tolist()

        groups = defaultdict(list)
        for i, s in enumerate(smis):
            groups[export_tdc.compute_murcko_scaffold(s)].append(i)
        gl = list(groups.values())

        per_budget = defaultdict(lambda: {"point": [], "gate": [], "upper": []})
        for rep in REPS:
            rng = np.random.default_rng(100 + rep)
            perm = rng.permutation(len(gl))
            folds = [[] for _ in range(5)]
            for k, gi in enumerate(perm):
                folds[k % 5].extend(gl[gi])
            for fk in range(5):
                te = np.array(folds[fk], dtype=int)
                tr = np.array([i for j in range(5) if j != fk for i in folds[j]], dtype=int)
                if len(np.unique(y[te])) < 2 or len(np.unique(y[tr])) < 2:
                    continue
                sc = StandardScaler().fit(Xr[tr])
                Xtr = np.hstack([Xm[tr].astype(np.float32), sc.transform(Xr[tr]).astype(np.float32)])
                Xte = np.hstack([Xm[te].astype(np.float32), sc.transform(Xr[te]).astype(np.float32)])
                m = LGBMClassifier(n_estimators=200, num_leaves=31, learning_rate=0.05,
                                   random_state=rep, n_jobs=4, verbose=-1).fit(Xtr, y[tr])
                p = m.predict_proba(Xte)[:, 1]
                # per-tree spread as an ensemble proxy (free, no extra fits)
                p_all = np.stack([t.predict_proba(Xte)[:, 1] for t in m.booster_.trees_to_dataframe().shape[:0]] or [p])
                sd = np.std(np.stack([
                    LGBMClassifier(n_estimators=200, num_leaves=31, learning_rate=0.05,
                                   random_state=rep + 1000 * s, n_jobs=4, verbose=-1
                                   ).fit(Xtr, y[tr]).predict_proba(Xte)[:, 1]
                    for s in range(3)
                ]), axis=0)
                K_nov = tanimoto_kernel(Xm[te], Xm[tr])
                novelty = 1.0 - K_nov.max(axis=1)

                order_p = np.argsort(-p)
                order_u = np.argsort(-(p + sd))
                for B in BUDGETS:
                    nb = max(1, int(round(B * len(te))))
                    sel_point = order_p[:nb]
                    prec_point = float(y[te][sel_point].mean())
                    # Gate: take the top nb by p, abstain on the half with highest
                    # uncertainty inside that set, replace with next-by-p
                    half = max(1, nb // 2)
                    cand = order_p[:nb]
                    uncertain = cand[np.argsort(-sd[cand])][:half]
                    keep_idx = np.setdiff1d(cand, uncertain)
                    filled = keep_idx
                    for j in order_p[nb:]:
                        if len(filled) >= nb:
                            break
                        if j not in keep_idx:
                            filled = np.append(filled, j)
                    prec_gate = float(y[te][filled[:nb]].mean())
                    prec_upper = float(y[te][order_u[:nb]].mean())
                    per_budget[B]["point"].append(prec_point)
                    per_budget[B]["gate"].append(prec_gate)
                    per_budget[B]["upper"].append(prec_upper)
                    pooled[B]["point"].append(prec_point)
                    pooled[B]["gate"].append(prec_gate)
                    pooled[B]["upper"].append(prec_upper)

        entry = {}
        for B in BUDGETS:
            entry[str(B)] = {k: float(np.mean(v)) for k, v in per_budget[B].items()}
            entry[str(B)]["gate_minus_point"] = entry[str(B)]["gate"] - entry[str(B)]["point"]
        results[task] = entry
        print(f"  {task:32s} " + " ".join(
            f"B{int(B*100)}%:{entry[str(B)]['gate_minus_point']:+.4f}" for B in BUDGETS)
            + f"  [{time.time()-t0:.0f}s]", flush=True)

    print("\n--- pooled gate minus point ---", flush=True)
    summary = {}
    for B in BUDGETS:
        d = np.array(pooled[B]["gate"]) - np.array(pooled[B]["point"])
        pos = int(np.sum(d > 0))
        p = sign_p(pos, len(d))
        du = np.array(pooled[B]["upper"]) - np.array(pooled[B]["point"])
        summary[str(B)] = {
            "gate_minus_point": float(d.mean()), "pos": pos, "n": int(len(d)),
            "p_raw": float(p),
            "point_precision": float(np.mean(pooled[B]["point"])),
            "gate_precision": float(np.mean(pooled[B]["gate"])),
            "upper_minus_point": float(du.mean()),
        }
        print(f"  B={B:.0%}: point={summary[str(B)]['point_precision']:.4f} "
              f"gate={summary[str(B)]['gate_precision']:.4f} "
              f"delta={d.mean():+.5f} ({pos}/{len(d)}) p={p:.3f} "
              f"| p+sd delta={du.mean():+.5f}", flush=True)

    verdict = ("ABSTENTION GATE HELPS" if any(summary[b]["gate_minus_point"] > 0
                                              and summary[b]["p_raw"] < 0.05
                                              for b in summary)
               else "ABSTENTION GATE DOES NOT HELP - replicates arXiv:2611.01512")
    print(f"\nVERDICT: {verdict}")

    OUT.write_text(json.dumps({
        "design": {"budgets": list(BUDGETS), "reps": list(REPS),
                   "uncertainty": "std over 3 extra LightGBM seeds",
                   "protocol": "gate = drop the most-uncertain half of the top-B, "
                               "refill from next-by-p; compare to plain top-B by p"},
        "per_task": results, "pooled": summary, "verdict": verdict,
    }, indent=2), encoding="utf-8")
    print(f"wrote {OUT} ({time.time()-t0:.0f}s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
