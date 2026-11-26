"""Controlled study: quantum-chemical descriptors vs matched classical baseline.

Every structural precondition is asserted by `preflight_gate.py` before this
script will run. Design choices follow directly from the failure modes that
invalidated earlier results in this project:

  - repeated scaffold k-fold (not seed-based splits, which TDC fixes to one test set)
  - the SAME target transform imported from preflight_gate for both arms
  - a random-width control lifting the feature block to the same dimensionality
  - per-endpoint coverage recorded on every result row
  - per-repeat deltas so the sign test does not depend on pooling

Output columns per endpoint:
    n, coverage_qc, metric, delta_mean, delta_sd, positive_repeats,
    sign_p, holm_p, random_control_delta, verdict

Usage:
    python 05_leader_integration/controlled_study.py --repeats 10 --folds 5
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
from preflight_gate import TARGET_TRANSFORM, signed_log  # noqa: E402

SPLITS = REPO / "01_data_baselines" / "artifacts_full"
CLASSICAL = SPLITS / "classical_features.npz"
MASTER = SPLITS / "molecules_master.csv"
QC = REPO / "02_quantum_chemistry_sqd" / "artifacts" / "qc_sqd_features_all.npz"
GATE = REPO / "05_leader_integration" / "preflight_report.json"
OUT = REPO / "05_leader_integration" / "controlled_study_results.json"


def sign_test_p(deltas: np.ndarray) -> float:
    n = len(deltas)
    pos = int((deltas > 0).sum())
    return sum(comb(n, k) for k in range(pos, n + 1)) / (2 ** n)


def holm(pvals: list[tuple[str, float]]) -> dict[str, float]:
    ordered = sorted(pvals, key=lambda x: x[1])
    m, out, prev = len(ordered), {}, 0.0
    for i, (name, p) in enumerate(ordered, 1):
        adj = max(prev, min(1.0, (m - i + 1) * p))
        prev = adj
        out[name] = adj
    return out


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


def fit_predict(Xtr, ytr, Xte, task_type: str, seed: int):
    sc = StandardScaler().fit(Xtr)
    a, b = sc.transform(Xtr), sc.transform(Xte)
    if task_type == "binary":
        m = RandomForestClassifier(n_estimators=150, min_samples_leaf=3,
                                   random_state=seed, n_jobs=4)
        m.fit(a, ytr)
        return m.predict_proba(b)[:, 1]
    m = RandomForestRegressor(n_estimators=150, min_samples_leaf=3,
                              random_state=seed, n_jobs=4)
    m.fit(a, signed_log(ytr))          # TARGET_TRANSFORM, shared with the gate
    return m.predict(b)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repeats", type=int, default=10)
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--tasks", type=str, default="")
    ap.add_argument("--out", type=Path, default=OUT)
    args = ap.parse_args()

    # --- gate must have passed -------------------------------------------
    if not GATE.is_file():
        print("REFUSING: run preflight_gate.py first")
        return 1
    gate = json.loads(GATE.read_text(encoding="utf-8"))
    if not gate.get("gate_passed"):
        print("REFUSING: preflight gate did not pass")
        return 1
    cov_rows = {r["endpoint"]: r for r in gate["checks"]["coverage"]["rows"]}
    print(f"gate passed; {len(gate['admissible_endpoints'])} admissible endpoints")
    print(f"target transform: {TARGET_TRANSFORM}\n", flush=True)

    c = np.load(CLASSICAL, allow_pickle=False)
    q = np.load(QC, allow_pickle=False)
    master = pd.read_csv(MASTER)
    id2s = dict(zip(master.mol_id.astype(str), master.canonical_smiles.astype(str)))
    s2row = {id2s[m]: i for i, m in enumerate(c["mol_ids"].astype(str)) if m in id2s}
    qrow = {m: i for i, m in enumerate(q["mol_ids"].astype(str))}
    rid = c["mol_ids"].astype(str)
    Xc = np.hstack([c["morgan_fp"], c["rdkit_desc"]]).astype(np.float32)
    Xq = q["qc_features"]
    print(f"features: classical {Xc.shape}, qc {Xq.shape}\n", flush=True)

    tasks = args.tasks.split(",") if args.tasks else list(gate["admissible_endpoints"])
    results, pvals = {}, []

    for task in tasks:
        cfg = export_tdc.TASKS.get(task)
        if cfg is None:
            continue
        src = next(iter(sorted(SPLITS.glob(f"task_{task}_seed*.csv"))), None)
        if src is None:
            continue
        df = pd.read_csv(src)
        pool = (df[["canonical_smiles", "y"]]
                .drop_duplicates("canonical_smiles", keep="first")
                .reset_index(drop=True))
        rows = []
        for r in pool.itertuples(index=False):
            i = s2row.get(r.canonical_smiles)
            if i is not None:
                rows.append((i, float(r.y), str(r.canonical_smiles)))
        if len(rows) < 200:
            print(f"  skip {task}: {len(rows)} molecules", flush=True)
            continue

        idx = np.array([r[0] for r in rows])
        y = np.array([r[1] for r in rows], dtype=np.float64)
        Xcls = Xc[idx]
        Xqc = np.zeros((len(rows), Xq.shape[1]), dtype=np.float32)
        for k, (i, _, _s) in enumerate(rows):
            j = qrow.get(rid[i])
            if j is not None:
                Xqc[k] = Xq[j]

        cov = cov_rows.get(task, {}).get("qc_coverage", 0.0)
        if cov < 0.93:
            print(f"  skip {task}: coverage {cov:.1%} below floor", flush=True)
            continue

        scaff = np.array([export_tdc.compute_murcko_scaffold(r[2]) for r in rows], dtype=object)
        groups = defaultdict(list)
        for pos, g in enumerate(scaff):
            groups[g].append(pos)
        gids = list(groups)

        d_qc, d_rand = [], []
        rng_control = np.random.default_rng(7)
        Xrand = rng_control.normal(size=Xqc.shape).astype(np.float32)  # random-width control

        for rep in range(args.repeats):
            rng = np.random.default_rng(1000 + rep)
            order = list(rng.permutation(len(gids)))
            fold_of = {gids[g]: i % args.folds for i, g in enumerate(order)}
            fmol = np.array([fold_of[g] for g in scaff])

            per_fold_qc, per_fold_rand = [], []
            for f in range(args.folds):
                te = fmol == f
                tr = ~te
                if te.sum() < 15 or tr.sum() < 60:
                    continue
                if cfg["task_type"] == "binary" and len(np.unique(y[tr])) < 2:
                    continue
                base = fit_predict(Xcls[tr], y[tr], Xcls[te], cfg["task_type"], rep)
                qc = fit_predict(np.hstack([Xcls[tr], Xqc[tr]]), y[tr],
                                 np.hstack([Xcls[te], Xqc[te]]), cfg["task_type"], rep)
                rd = fit_predict(np.hstack([Xcls[tr], Xrand[tr]]), y[tr],
                                 np.hstack([Xcls[te], Xrand[te]]), cfg["task_type"], rep)
                m = cfg["metric"]
                b = score(m, y[te], base)
                per_fold_qc.append(score(m, y[te], qc) - b)
                per_fold_rand.append(score(m, y[te], rd) - b)
            if per_fold_qc:
                d_qc.append(float(np.mean(per_fold_qc)))
                d_rand.append(float(np.mean(per_fold_rand)))

        if not d_qc:
            continue
        a = np.array(d_qc)
        r_ = np.array(d_rand)
        p = sign_test_p(a)
        pvals.append((task, p))
        results[task] = {
            "n": len(rows),
            "coverage_qc": round(cov, 4),
            "metric": cfg["metric"],
            "delta_mean": round(float(a.mean()), 5),
            "delta_sd": round(float(a.std(ddof=1)) if a.size > 1 else 0.0, 5),
            "positive_repeats": int((a > 0).sum()),
            "n_repeats": int(a.size),
            "sign_p": round(p, 5),
            "random_control_delta": round(float(r_.mean()), 5),
            "quantum_beats_random": bool(a.mean() > r_.mean()),
        }
        print(f"{task:36s} n={len(rows):5d} cov={cov:.0%} d={a.mean():+.4f} "
              f"rand={r_.mean():+.4f} pos={int((a>0).sum())}/{a.size}",
              flush=True)

    h = holm(pvals)
    for t, v in results.items():
        v["holm_p"] = round(h.get(t, 1.0), 5)
        if v["holm_p"] < 0.05 and v["delta_mean"] > 0 and v["quantum_beats_random"]:
            v["verdict"] = "gain above noise"
        elif v["delta_mean"] > 0 and not v["quantum_beats_random"]:
            v["verdict"] = "random control ties it"
        else:
            v["verdict"] = "no gain"

    args.out.write_text(json.dumps(results, indent=2), encoding="utf-8")
    wins = [t for t, v in results.items() if v["verdict"] == "gain above noise"]
    print("\n" + "=" * 76)
    print(f"endpoints evaluated: {len(results)}")
    print(f"surviving Holm + random control: {wins if wins else 'NONE'}")
    print(f"-> {args.out}")
    print("=" * 76)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())