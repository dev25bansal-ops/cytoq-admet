"""Repeated scaffold k-fold evaluation across all 22 TDC ADMET endpoints.

Why this replaces the seed-based design: the TDC `admet_group` protocol ships one
fixed test set, so "5 seeds" was one evaluation run five times. Repeated
scaffold k-fold produces genuinely distinct held-out partitions by construction
(each molecule is held out in exactly one fold per repeat, and the fold
assignment is redrawn per repeat).

Design
------
- Pool all molecules per task, group by Bemis-Murcko scaffold.
- For each repeat r in 1..R: shuffle scaffolds, split into K contiguous folds.
- For each fold: train on the other K-1 folds, evaluate on the held-out fold.
- Report per-repeat mean metric, then aggregate across repeats.
- Both arms use identical folds and identical log1p preprocessing for regression.

The matched control is the same model on the same folds with and without the
QC/SQD feature block, so every comparison is paired within a fold.

Usage:
    python 05_leader_integration/repeated_scaffold_cv.py --repeats 10 --folds 5
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.metrics import average_precision_score, mean_absolute_error, roc_auc_score
from sklearn.preprocessing import StandardScaler

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "01_data_baselines" / "tdc_export"))
import export_tdc  # noqa: E402


def murcko(smiles: str) -> str:
    return export_tdc.compute_murcko_scaffold(smiles)


def load_task_pool(split_dir: Path, task: str) -> pd.DataFrame:
    """Rebuild the full task pool from any one seed file."""
    for cand in sorted(split_dir.glob(f"task_{task}_seed*.csv")):
        df = pd.read_csv(cand)
        return (df[["canonical_smiles", "y"]]
                .drop_duplicates("canonical_smiles", keep="first")
                .reset_index(drop=True))
    return pd.DataFrame()


def load_feature_bundle():
    c = np.load(REPO / "01_data_baselines" / "artifacts_full" / "classical_features.npz",
                allow_pickle=False)
    q = np.load(REPO / "02_quantum_chemistry_sqd" / "artifacts" / "qc_sqd_features_all.npz",
                allow_pickle=False)
    master = pd.read_csv(REPO / "01_data_baselines" / "artifacts_full" / "molecules_master.csv")
    id2s = dict(zip(master.mol_id.astype(str), master.canonical_smiles.astype(str)))
    s2row = {id2s[m]: i for i, m in enumerate(c["mol_ids"].astype(str)) if m in id2s}
    Xc = np.hstack([c["morgan_fp"], c["rdkit_desc"]]).astype(np.float32)
    qrow = {m: i for i, m in enumerate(q["mol_ids"].astype(str))}
    Xq = q["qc_features"]
    return s2row, Xc, Xq, qrow


def score(metric: str, y: np.ndarray, p: np.ndarray) -> float:
    if metric == "auroc":
        return roc_auc_score(y, p)
    if metric == "auprc":
        return average_precision_score(y, p)
    if metric == "spearman":
        return float(spearmanr(y, p).statistic)
    if metric == "mae":
        return -float(mean_absolute_error(y, p))  # sign: higher is better
    return float("nan")


def signed_log(y: np.ndarray) -> np.ndarray:
    """Log-like transform that is defined for negative values.

    Several ADMET endpoints are already logarithmic and can be negative
    (Caco2 log-permeability, Solubility log-molar, Lipophilicity logD). Plain
    log1p produces NaN there. Applying the identical transform to both arms
    keeps the comparison fair regardless of which one is used.
    """
    return np.sign(y) * np.log1p(np.abs(y))


def fit_predict(Xtr, ytr, Xte, task_type: str, seed: int):
    scaler = StandardScaler().fit(Xtr)
    a, b = scaler.transform(Xtr), scaler.transform(Xte)
    if task_type == "binary":
        m = RandomForestClassifier(n_estimators=200, min_samples_leaf=3,
                                   random_state=seed, n_jobs=4)
        m.fit(a, ytr)
        return m.predict_proba(b)[:, 1]
    m = RandomForestRegressor(n_estimators=200, min_samples_leaf=3,
                              random_state=seed, n_jobs=4)
    m.fit(a, signed_log(ytr))        # identical transform in both arms
    return m.predict(b)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split-dir", type=Path,
                    default=REPO / "01_data_baselines" / "artifacts_full")
    ap.add_argument("--repeats", type=int, default=10)
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--tasks", type=str, default="")
    ap.add_argument("--out", type=Path,
                    default=REPO / "05_leader_integration" / "repeated_cv_results.json")
    args = ap.parse_args()

    s2row, Xc, Xq, qrow = load_feature_bundle()
    tasks = [t for t in (args.tasks.split(",") if args.tasks else export_tdc.TASKS)]
    results: dict[str, dict] = {}

    for task in tasks:
        cfg = export_tdc.TASKS.get(task)
        if cfg is None:
            continue
        pool = load_task_pool(args.split_dir, task)
        if len(pool) < 100:
            print(f"  skip {task}: only {len(pool)} molecules")
            continue

        # attach features; drop molecules with no features
        rows = []
        for r in pool.itertuples(index=False):
            i = s2row.get(r.canonical_smiles)
            if i is None:
                continue
            rows.append((i, float(r.y), str(r.canonical_smiles)))
        if len(rows) < 100:
            print(f"  skip {task}: only {len(rows)} featurized")
            continue
        idx = np.array([r[0] for r in rows])
        y = np.array([r[1] for r in rows], dtype=np.float64)
        Xclass = Xc[idx]

        # QC block, aligned by the same molecule rows
        Xqc = np.zeros((len(rows), Xq.shape[1]), dtype=np.float32)
        # map feature-row index -> mol_id via the classical npz ordering
        master = pd.read_csv(REPO / "01_data_baselines" / "artifacts_full" / "molecules_master.csv")
        cnpz = np.load(REPO / "01_data_baselines" / "artifacts_full" / "classical_features.npz",
                       allow_pickle=False)
        rid = cnpz["mol_ids"].astype(str)
        matched = 0
        for k, (i, _, _smi) in enumerate(rows):
            j = qrow.get(rid[i])
            if j is not None:
                Xqc[k] = Xq[j]
                matched += 1

        # A molecule absent from the QC matrix silently becomes an all-zero
        # feature block. With enough of those, the two arms are no longer
        # comparable and any delta measures coverage, not chemistry. This exact
        # failure produced a spurious "+0.0074, 10/10 repeats" CYP2D6 result at
        # 64.9% coverage that reversed to -0.0027 at 96.8%.
        coverage = matched / len(rows) if rows else 0.0
        if coverage < 0.95:
            print(f"  skip {task}: QC coverage {coverage:.1%} below 95% "
                  f"({matched}/{len(rows)} molecules)")
            continue

        if Xqc.std() == 0:
            print(f"  skip {task}: QC features did not align")
            continue

        # scaffold groups
        # scaffold per kept molecule, tracked positionally (feature-row indices are
        # NOT positions into `pool`, so scaffold strings are carried alongside y)
        scaff = np.array([murcko(r[2]) for r in rows], dtype=object)
        groups = defaultdict(list)
        for pos, g in enumerate(scaff):
            groups[g].append(pos)
        group_ids = list(groups)

        metric = cfg["metric"]
        task_type = cfg["task_type"]
        per_repeat = []

        for rep in range(args.repeats):
            rng = np.random.default_rng(1000 + rep)
            order = list(rng.permutation(len(group_ids)))
            fold_of_group = {group_ids[g]: i % args.folds for i, g in enumerate(order)}
            fold_of_mol = np.array([fold_of_group[g] for g in scaff])

            d_class, d_qc = [], []
            for f in range(args.folds):
                te = fold_of_mol == f
                tr = ~te
                if te.sum() < 10 or tr.sum() < 50:
                    continue
                if task_type == "binary" and len(np.unique(y[tr])) < 2:
                    continue
                p_c = fit_predict(Xclass[tr], y[tr], Xclass[te], task_type, seed=rep)
                p_q = fit_predict(np.hstack([Xclass[tr], Xqc[tr]]), y[tr],
                                  np.hstack([Xclass[te], Xqc[te]]), task_type, seed=rep)
                d_class.append(score(metric, y[te], p_c))
                d_qc.append(score(metric, y[te], p_q))
            if d_class:
                per_repeat.append(float(np.mean(d_qc) - np.mean(d_class)))

        if not per_repeat:
            continue
        d = np.asarray(per_repeat)
        results[task] = {
            "metric": metric,
            "n_molecules": int(len(rows)),
            "n_repeats": int(d.size),
            "delta_mean": float(d.mean()),
            "delta_sd": float(d.std(ddof=1)) if d.size > 1 else 0.0,
            "positive_repeats": int((d > 0).sum()),
            "per_repeat": [float(x) for x in d],
            "benefit_exceeds_noise": bool(d.size > 1 and d.mean() > d.std(ddof=1)),
        }
        r = results[task]
        print(f"{task:42s} n={r['n_molecules']:5d} d={r['delta_mean']:+.4f} "
              f"sd={r['delta_sd']:.4f} pos={r['positive_repeats']}/{r['n_repeats']} "
              f"{'GAIN' if r['benefit_exceeds_noise'] else 'no'}")

    args.out.write_text(json.dumps(results, indent=2), encoding="utf-8")
    gains = [t for t, r in results.items() if r["benefit_exceeds_noise"]]
    print("\n" + "=" * 70)
    print(f"tasks evaluated: {len(results)}")
    print(f"gains above noise: {gains if gains else 'NONE'}")
    print("=" * 70)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())