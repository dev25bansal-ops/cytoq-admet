"""Fair comparison of quantum-chemical features on INDEPENDENT scaffold splits.

The committed ablation used the TDC `admet_group` protocol, whose test set is
fixed across seeds, so its "5 seeds" were one evaluation run five times.

This script re-evaluates the comparison on the independently re-split artifacts
from `resplit_independent_seeds.py`, with matched preprocessing across arms:

  - both arms use the same log1p regression transform
  - both arms use the same model family and hyperparameters
  - the quantum arm adds only `qc_sqd_features`

Usage:
    python 05_leader_integration/fair_comparison_independent.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.metrics import roc_auc_score, average_precision_score
from sklearn.preprocessing import StandardScaler

REPO = Path(__file__).resolve().parents[1]
SPLITS = REPO / "01_data_baselines" / "artifacts_independent"
CLASSICAL = REPO / "01_data_baselines" / "artifacts" / "classical_features.npz"
QC = REPO / "02_quantum_chemistry_sqd" / "artifacts" / "qc_sqd_features.npz"

TASKS = {
    "CYP3A4_Substrate_CarbonMangels": ("binary", "auroc"),
    "CYP2C9_Substrate_CarbonMangels": ("binary", "auprc"),
    "CYP2D6_Substrate_CarbonMangels": ("binary", "auprc"),
    "Half_Life_Obach": ("regression", "spearman"),
    "Clearance_Hepatocyte_AZ": ("regression", "spearman"),
    "Clearance_Microsome_AZ": ("regression", "spearman"),
}
SEEDS = (1, 2, 3, 4, 5)


def load_features():
    """Return (smiles_to_row, X_classical, X_qc).

    Classical arrays are keyed by mol_id, and `molecules_master.csv` maps each
    mol_id to its canonical SMILES. The split files carry SMILES, so the join has
    to go through that table -- joining SMILES against mol_ids silently yields
    all-zero features.
    """
    c = np.load(CLASSICAL, allow_pickle=False)
    q = np.load(QC, allow_pickle=False)
    c_ids = c["mol_ids"].astype(str)

    master = pd.read_csv(REPO / "01_data_baselines" / "artifacts" / "molecules_master.csv")
    id_to_smiles = dict(zip(master.mol_id.astype(str), master.canonical_smiles.astype(str)))
    smiles_to_row = {id_to_smiles[mid]: i for i, mid in enumerate(c_ids) if mid in id_to_smiles}

    X_class = np.hstack([c["morgan_fp"], c["rdkit_desc"]]).astype(np.float32)

    # QC features are a separate npz keyed by mol_id; align onto the classical rows
    q_ids = q["mol_ids"].astype(str)
    q_row = {mid: i for i, mid in enumerate(q_ids)}
    qc_feat = np.zeros((len(c_ids), q["qc_features"].shape[1]), dtype=np.float32)
    for i, mid in enumerate(c_ids):
        j = q_row.get(mid)
        if j is not None:
            qc_feat[i] = q["qc_features"][j]
    return smiles_to_row, X_class, qc_feat


def align(smiles: list[str], smiles_to_row: dict[str, int], X: np.ndarray) -> np.ndarray:
    out = np.zeros((len(smiles), X.shape[1]), dtype=np.float32)
    for i, s in enumerate(smiles):
        j = smiles_to_row.get(s)
        if j is not None:
            out[i] = X[j]
    return out


def score(task_type: str, metric: str, y: np.ndarray, p: np.ndarray) -> float:
    if task_type == "binary":
        return roc_auc_score(y, p) if metric == "auroc" else average_precision_score(y, p)
    return float(spearmanr(y, p).statistic)


def run_arm(X_tr, y_tr, X_te, y_te, task_type):
    scaler = StandardScaler().fit(X_tr)
    Xtr, Xte = scaler.transform(X_tr), scaler.transform(X_te)
    if task_type == "binary":
        m = RandomForestClassifier(n_estimators=200, min_samples_leaf=3,
                                   random_state=0, n_jobs=-1)
        m.fit(Xtr, y_tr)
        return m.predict_proba(Xte)[:, 1]
    y_fit = np.log1p(y_tr)                      # SAME transform for both arms
    m = RandomForestRegressor(n_estimators=200, min_samples_leaf=3,
                              random_state=0, n_jobs=-1)
    m.fit(Xtr, y_fit)
    return m.predict(Xte)


def main() -> int:
    smiles_to_row, X_class, X_qc = load_features()
    results = {}

    for task, (ttype, metric) in TASKS.items():
        deltas = []
        for seed in SEEDS:
            f = SPLITS / f"task_{task}_seed{seed}.csv"
            if not f.is_file():
                continue
            df = pd.read_csv(f)
            tr = df[df.split == "train"]
            te = df[df.split == "test"]
            if len(te) < 20:
                continue
            Xtr_c = align(tr.canonical_smiles.tolist(), smiles_to_row, X_class)
            Xte_c = align(te.canonical_smiles.tolist(), smiles_to_row, X_class)
            Xtr_q = align(tr.canonical_smiles.tolist(), smiles_to_row, X_qc)
            Xte_q = align(te.canonical_smiles.tolist(), smiles_to_row, X_qc)
            ytr, yte = tr.y.values, te.y.values

            # Guard: a SMILES join failure would zero every feature and produce a
            # fake "no effect". Verify real signal reached the model.
            if Xtr_c.std() == 0 or Xtr_q.std() == 0:
                raise RuntimeError(
                    f"Feature alignment failed for {task} seed {seed}: "
                    f"Xtr_c.std()={Xtr_c.std():.4g}, Xtr_q.std()={Xtr_q.std():.4g}"
                )

            p_c = run_arm(Xtr_c, ytr, Xte_c, yte, ttype)
            p_q = run_arm(np.hstack([Xtr_c, Xtr_q]), ytr,
                          np.hstack([Xte_c, Xte_q]), yte, ttype)
            deltas.append(score(ttype, metric, yte, p_q) - score(ttype, metric, yte, p_c))

        d = np.asarray(deltas, dtype=float)
        results[task] = {
            "metric": metric,
            "n_seeds": int(d.size),
            "delta_mean": float(d.mean()) if d.size else 0.0,
            "delta_sd": float(d.std(ddof=1)) if d.size > 1 else 0.0,
            "per_seed": [float(x) for x in d],
            "positive_seeds": int((d > 0).sum()),
            "benefit_exceeds_noise": bool(d.size > 1 and d.mean() > d.std(ddof=1)),
        }
        r = results[task]
        print(f"{task:38s} d={r['delta_mean']:+.4f} sd={r['delta_sd']:.4f} "
              f"pos={r['positive_seeds']}/{r['n_seeds']} "
              f"{'GAIN' if r['benefit_exceeds_noise'] else 'no gain'}")

    out = REPO / "05_leader_integration" / "fair_comparison_independent.json"
    out.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nWrote {out}")

    any_gain = [t for t, r in results.items() if r["benefit_exceeds_noise"]]
    print("\n" + "=" * 66)
    if any_gain:
        print(f"GAIN ABOVE NOISE on: {', '.join(any_gain)}")
        print("The quantum block shows a real benefit on independent splits.")
    else:
        print("NO GAIN ABOVE NOISE on any task, using independent splits")
        print("and matched preprocessing.")
    print("=" * 66)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())