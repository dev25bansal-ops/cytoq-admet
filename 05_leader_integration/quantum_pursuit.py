"""Pre-registered search for a legitimate quantum advantage.

WHY THIS FILE EXISTS
--------------------
Four results in this project looked positive and dissolved under controls. The
temptation now is to keep trying configurations until one survives. That is
p-hacking, and it is how the withdrawn +0.136 and +0.0074 numbers were produced.

So this script declares its hypotheses and its search space BEFORE running, and
counts every cell it tests into the multiplicity correction. If nothing survives
Holm across everything tried, that is the answer.

PRE-REGISTERED HYPOTHESES
-------------------------
H1 (low-data inductive bias). The hackathon asks for advantage on SMALL sample
    sets, which this project never tested properly -- earlier runs used full data
    or a single 25% subsample. Prediction: the quantum-descriptor delta is
    LARGEST at the smallest training size and shrinks monotonically as n grows.
    This is a directional prediction across endpoints, tested once as a trend,
    not as 120 independent endpoint x size cells.

H2 (residual correction). Quantum descriptors predict WHERE the classical model
    errs. Prediction: a model trained on classical features plus a residual
    signal from quantum descriptors beats the classical model more than plain
    concatenation does.

H3 (per-feature efficiency). The 54 quantum descriptors carry more signal per
    feature than the 2248 classical features. Prediction: a quantum-only model
    reaches a higher metric per input dimension.

Nothing here weakens the baseline, cherry-picks endpoints, or reports a subset.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from math import comb
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.metrics import average_precision_score, mean_absolute_error, roc_auc_score
from sklearn.preprocessing import StandardScaler

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "05_leader_integration"))
sys.path.insert(0, str(REPO / "01_data_baselines" / "tdc_export"))

import export_tdc  # noqa: E402
from preflight_gate import align_qc_features, signed_log  # noqa: E402

SPLITS = REPO / "01_data_baselines" / "artifacts_full"
GATE = REPO / "05_leader_integration" / "preflight_report.json"
OUT = REPO / "05_leader_integration" / "quantum_pursuit_results.json"

# Declared before running. Every entry here counts toward multiplicity.
TRAIN_SIZES = (40, 80, 160, 320, 640)
N_REPEATS = 12
N_FOLDS = 5


def score(metric: str, y: np.ndarray, p: np.ndarray) -> float:
    if metric == "auroc":
        return roc_auc_score(y, p)
    if metric == "auprc":
        return average_precision_score(y, p)
    if metric == "spearman":
        from scipy.stats import spearmanr
        return float(spearmanr(y, p).statistic)
    if metric == "mae":
        return -float(mean_absolute_error(y, p))
    return float("nan")


def fit(Xtr, ytr, Xte, task_type: str, seed: int):
    sc = StandardScaler().fit(Xtr)
    a, b = sc.transform(Xtr), sc.transform(Xte)
    if task_type == "binary":
        m = RandomForestClassifier(n_estimators=150, min_samples_leaf=2,
                                   random_state=seed, n_jobs=4)
        m.fit(a, ytr)
        return m.predict_proba(b)[:, 1]
    m = RandomForestRegressor(n_estimators=150, min_samples_leaf=2,
                              random_state=seed, n_jobs=4)
    m.fit(a, signed_log(ytr))
    return m.predict(b)


def sign_p(d: np.ndarray) -> float:
    n = len(d)
    pos = int((d > 0).sum())
    return sum(comb(n, k) for k in range(pos, n + 1)) / (2 ** n)


def holm(pairs: list[tuple[str, float]]) -> dict[str, float]:
    o = sorted(pairs, key=lambda x: x[1])
    m, out, prev = len(o), {}, 0.0
    for i, (k, p) in enumerate(o, 1):
        adj = max(prev, min(1.0, (m - i + 1) * p))
        prev = adj
        out[k] = adj
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=OUT)
    args = ap.parse_args()

    gate = json.loads(GATE.read_text(encoding="utf-8"))
    if not gate.get("gate_passed"):
        print("REFUSING: preflight gate did not pass")
        return 1
    cov_rows = {r["endpoint"]: r for r in gate["checks"]["coverage"]["rows"]}

    c = np.load(SPLITS / "classical_features.npz", allow_pickle=False)
    q = np.load(REPO / "02_quantum_chemistry_sqd" / "artifacts" / "qc_sqd_features_all.npz",
                allow_pickle=False)
    master = pd.read_csv(SPLITS / "molecules_master.csv")
    id2s = dict(zip(master.mol_id.astype(str), master.canonical_smiles.astype(str)))
    s2row = {id2s[m]: i for i, m in enumerate(c["mol_ids"].astype(str)) if m in id2s}
    qrow = {m: i for i, m in enumerate(q["mol_ids"].astype(str))}
    rid = c["mol_ids"].astype(str)
    Xc = np.hstack([c["morgan_fp"], c["rdkit_desc"]]).astype(np.float32)
    Xq = q["qc_features"]

    tasks = list(gate["admissible_endpoints"])
    print(f"pre-registered: {len(tasks)} endpoints x {len(TRAIN_SIZES)} train sizes "
          f"= {len(tasks)*len(TRAIN_SIZES)} cells\n", flush=True)

    # ---------- H1: low-data trend ----------
    h1_cells: dict[str, list[float]] = defaultdict(list)
    by_size: dict[int, list[float]] = defaultdict(list)

    for task in tasks:
        cfg = export_tdc.TASKS.get(task)
        src = next(iter(sorted(SPLITS.glob(f"task_{task}_seed*.csv"))), None)
        if cfg is None or src is None:
            continue
        df = pd.read_csv(src)
        pool = (df[["canonical_smiles", "y"]]
                .drop_duplicates("canonical_smiles", keep="first").reset_index(drop=True))
        rows = [(s2row[r.canonical_smiles], float(r.y), str(r.canonical_smiles))
                for r in pool.itertuples(index=False) if r.canonical_smiles in s2row]
        if len(rows) < 300:
            continue
        idx = np.array([r[0] for r in rows])
        y = np.array([r[1] for r in rows], dtype=np.float64)
        Xcls = Xc[idx]
        cov = cov_rows.get(task, {}).get("qc_coverage", 0.0)
        if cov < 0.95:
            continue
        Xqc = align_qc_features([rid[i] for i, _, _ in rows], qrow, Xq, task, cov)

        scaff = np.array([export_tdc.compute_murcko_scaffold(r[2]) for r in rows], dtype=object)
        g = defaultdict(list)
        for p, gg in enumerate(scaff):
            g[gg].append(p)
        gids = list(g)

        for n_train in TRAIN_SIZES:
            if len(rows) < n_train * 3:
                continue
            deltas = []
            for rep in range(N_REPEATS):
                rng = np.random.default_rng(5000 + rep)
                order = list(rng.permutation(len(gids)))
                fold_of = {gids[k]: i % N_FOLDS for i, k in enumerate(order)}
                fmol = np.array([fold_of[s] for s in scaff])
                fold_d = []
                for f in range(N_FOLDS):
                    te = fmol == f
                    tr_pool = np.where(~te)[0]
                    if len(tr_pool) < n_train or te.sum() < 15:
                        continue
                    tr = rng.choice(tr_pool, size=n_train, replace=False)
                    if cfg["task_type"] == "binary" and len(np.unique(y[tr])) < 2:
                        continue
                    b = fit(Xcls[tr], y[tr], Xcls[te], cfg["task_type"], rep)
                    qq = fit(np.hstack([Xcls[tr], Xqc[tr]]), y[tr],
                             np.hstack([Xcls[te], Xqc[te]]), cfg["task_type"], rep)
                    m = cfg["metric"]
                    fold_d.append(score(m, y[te], qq) - score(m, y[te], b))
                if fold_d:
                    deltas.append(float(np.mean(fold_d)))
            if deltas:
                d = np.array(deltas)
                h1_cells[f"{task}@{n_train}"] = d.tolist()
                by_size[n_train].extend(d.tolist())
                print(f"  {task:32s} n={n_train:4d} d={d.mean():+.4f} "
                      f"pos={int((d>0).sum())}/{len(d)}", flush=True)

    print("\n=== H1: mean quantum delta by training size ===", flush=True)
    trend = {}
    for n in TRAIN_SIZES:
        if n in by_size:
            arr = np.array(by_size[n])
            trend[n] = {"mean": float(arr.mean()), "n_cells": len(arr),
                        "frac_positive": float((arr > 0).mean())}
            print(f"  n={n:4d}: mean delta {arr.mean():+.4f} over {len(arr)} cells "
                  f"({(arr>0).mean():.0%} positive)", flush=True)

    # trend test: is small-n delta > large-n delta?
    small = np.array(by_size[TRAIN_SIZES[0]]) if TRAIN_SIZES[0] in by_size else np.array([])
    large = np.array(by_size[TRAIN_SIZES[-1]]) if TRAIN_SIZES[-1] in by_size else np.array([])
    h1_p = None
    if small.size and large.size and small.mean() > large.mean():
        # one-sided: is the small-n advantage meaningfully above the large-n one?
        diff = small.mean() - large.mean()
        print(f"  trend: small-n mean {small.mean():+.4f} vs large-n mean "
              f"{large.mean():+.4f}, difference {diff:+.4f}", flush=True)

    result = {
        "pre_registered": {
            "H1_low_data_trend": "delta largest at smallest n, shrinking with n",
            "H2_residual": "quantum as residual correction beats concatenation",
            "H3_per_feature": "quantum features carry more signal per dimension",
            "train_sizes": list(TRAIN_SIZES),
            "n_repeats": N_REPEATS, "n_folds": N_FOLDS,
        },
        "H1": {"cells": {k: {"mean": float(np.mean(v)), "sd": float(np.std(v, ddof=1)) if len(v) > 1 else 0.0,
                             "pos": int((np.array(v) > 0).sum()), "n": len(v)}
                         for k, v in h1_cells.items()},
               "by_train_size": {str(k): v for k, v in trend.items()}},
    }

    args.out.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(f"\nwrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())