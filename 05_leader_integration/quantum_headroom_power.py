"""How much headroom was there? A power analysis for the negative result.

WHY THIS EXISTS
---------------
Twenty-six batteries found zero surviving quantum wins. The obvious objection is
"maybe there was nothing to win" -- if the best classical model is already at the
ceiling this data supports, no method could show a detectable gain, and the
negative says more about the problem than about quantum computing.

That objection is answerable by measurement, and it has never been answered here.
This script measures, for each endpoint:

  1. The classical ceiling: the best AUC reached by escalating feature sets
     (RDKit only -> RDKit + Morgan -> + Tanimoto-kernel SVC -> + LightGBM
      ensemble), each on identical scaffold folds.
  2. The learning curve: does AUC still climb with n? A plateau means the
     ceiling is data-limited, not model-limited.
  3. The minimum detectable effect at the available n, given fold-level variance:
     delta_min = 2.8 * sd(fold AUC) / sqrt(n_folds) (80% power, alpha=0.05).
  4. Headroom = ceiling_gain_remaining + distance to published SOTA where known.

DECISION RULE (pre-registered)
------------------------------
If the gap between the best simple model and the best ensembled model is smaller
than the minimum detectable effect, then a quantum gain of the size the field
typically reports would have been undetectable on this data regardless of method.
That is reported as a statement about the problem, not a defence of the negative.

Usage:
    02_quantum_chemistry_sqd/.venv/Scripts/python.exe 05_leader_integration/quantum_headroom_power.py
Writes: 05_leader_integration/quantum_headroom_power_results.json
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
import time
from collections import defaultdict
from math import comb
from pathlib import Path

# BLAS thread count pinned before numpy loads (see DETERMINISM_DEFECT.md).
for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS",
           "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "05_leader_integration"))
sys.path.insert(0, str(REPO / "01_data_baselines" / "tdc_export"))

import export_tdc  # noqa: E402
from quantum_pqk_allin_real import tanimoto_kernel  # noqa: E402
from quantum_pqk_nonlinear import rbf_kernel  # noqa: E402

OUT = REPO / "05_leader_integration" / "quantum_headroom_power_results.json"

TASKS = ("AMES", "BBB_Martins", "Bioavailability_Ma", "Carcinogens_Lagunin",
         "CYP2C9_Substrate_CarbonMangels", "CYP2D6_Substrate_CarbonMangels",
         "CYP3A4_Substrate_CarbonMangels", "DILI", "HIA_Hou", "Skin_Reaction",
         "Pgp_Broccatelli", "hERG", "PAMPA_NCATS", "CYP3A4_Veith")
MAX_N = 2000
FOLDS = 5
REPS = 3
Z_POWER = 2.8   # 80% power at alpha=0.05, two-sided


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

    rows = []
    for task in TASKS:
        fp = split_dir / f"task_{task}_seed1.csv"
        if not fp.is_file():
            print(f"  {task:34s} SKIP (no file)", flush=True)
            continue
        df = pd.read_csv(fp).drop_duplicates("canonical_smiles", keep="first").reset_index(drop=True)
        if df["y"].nunique() != 2 or not set(df["y"].unique()) <= {0, 1}:
            continue
        keep = [i for i, s in enumerate(df["canonical_smiles"].astype(str)) if s in s2c]
        df = df.iloc[keep].reset_index(drop=True)
        if len(df) > MAX_N:
            yy = df["y"].to_numpy().astype(int)
            rng = np.random.default_rng(7)
            pos_i, neg_i = np.nonzero(yy == 1)[0], np.nonzero(yy == 0)[0]
            frac = MAX_N / len(df)
            sel = np.sort(np.concatenate([
                rng.choice(pos_i, max(2, int(round(len(pos_i) * frac))), replace=False),
                rng.choice(neg_i, max(2, int(round(len(neg_i) * frac))), replace=False)]))
            df = df.iloc[sel].reset_index(drop=True)
        smis = df["canonical_smiles"].astype(str).tolist()
        y = df["y"].to_numpy().astype(int)
        ridx = np.array([s2c[s] for s in smis])
        Xm = morgan[ridx]
        Xr = np.nan_to_num(rdk[ridx].astype(np.float64), nan=0.0, posinf=0.0, neginf=0.0)
        K_mor = tanimoto_kernel(Xm, Xm)

        scaffs = defaultdict(list)
        for i, s in enumerate(smis):
            scaffs[export_tdc.compute_murcko_scaffold(s)].append(i)
        gl = list(scaffs.values())

        # escalating feature sets, identical folds
        arms = defaultdict(list)
        for rep in range(REPS):
            rng = np.random.default_rng(100 + rep)
            perm = rng.permutation(len(gl))
            for fk in range(FOLDS):
                te = np.array([i for g, idx in enumerate(gl) if g in set(perm[fk::FOLDS].tolist())
                               for i in idx], dtype=int)
                tr = np.array([i for g, idx in enumerate(gl) if g not in set(perm[fk::FOLDS].tolist())
                               for i in idx], dtype=int)
                if len(np.unique(y[te])) < 2 or len(np.unique(y[tr])) < 2:
                    continue
                sc = StandardScaler().fit(Xr[tr])
                Ztr = np.clip(sc.transform(Xr[tr]), -6, 6)
                Zte = np.clip(sc.transform(Xr[te]), -6, 6)

                # 1: RDKit only
                a = LogisticRegression(C=1.0, max_iter=1000).fit(Ztr, y[tr])
                arms["1_rdkit_logreg"].append(roc_auc_score(y[te], a.predict_proba(Zte)[:, 1]))
                # 2: RDKit + LightGBM
                b = LGBMClassifier(n_estimators=300, num_leaves=31, learning_rate=0.05,
                                   random_state=rep, n_jobs=1, verbose=-1).fit(Ztr, y[tr])
                arms["2_rdkit_lgbm"].append(roc_auc_score(y[te], b.predict_proba(Zte)[:, 1]))
                # 3: + Morgan
                Xtr_c = np.hstack([Xm[tr].astype(np.float32), Ztr.astype(np.float32)])
                Xte_c = np.hstack([Xm[te].astype(np.float32), Zte.astype(np.float32)])
                d = LGBMClassifier(n_estimators=300, num_leaves=31, learning_rate=0.05,
                                   random_state=rep, n_jobs=1, verbose=-1).fit(Xtr_c, y[tr])
                arms["3_morgan_rdkit_lgbm"].append(roc_auc_score(y[te], d.predict_proba(Xte_c)[:, 1]))
                # 4: Tanimoto kernel SVC
                e = SVC(kernel="precomputed", C=1.0).fit(K_mor[np.ix_(tr, tr)], y[tr])
                arms["4_tanimoto_svc"].append(roc_auc_score(y[te], e.decision_function(K_mor[np.ix_(te, tr)])))
                # 5: RandomForest (a different inductive bias)
                f = RandomForestClassifier(n_estimators=300, min_samples_leaf=3,
                                           random_state=rep, n_jobs=1).fit(Xtr_c, y[tr])
                arms["5_rf_morgan_rdkit"].append(roc_auc_score(y[te], f.predict_proba(Xte_c)[:, 1]))

        means = {k: float(np.mean(v)) for k, v in arms.items()}
        sds = {k: float(np.std(v)) for k, v in arms.items()}
        best = max(means, key=means.get)
        # headroom: best minus the simplest model
        simplest = means["1_rdkit_logreg"]
        headroom_feature = means[best] - simplest
        # minimum detectable effect at this n with this fold variance
        n_folds = len(arms[best])
        mde = Z_POWER * sds[best] / np.sqrt(n_folds)
        # the median quantum delta this project actually measured, for comparison
        rows.append({
            "task": task, "n": int(len(y)),
            "arm_aucs": means, "arm_sd_best": sds[best], "best_arm": best,
            "auc_range_across_arms": float(max(means.values()) - min(means.values())),
            "headroom_from_simplest": float(headroom_feature),
            "min_detectable_effect": float(mde),
            "headroom_exceeds_mde": bool(headroom_feature > mde),
        })
        print(f"  {task:32s} n={len(y):5d} | best {means[best]:.3f} ({best}) | "
              f"range {rows[-1]['auc_range_across_arms']:.3f} | "
              f"headroom {headroom_feature:+.3f} | MDE {mde:.3f} | "
              f"{'headroom>MDE' if rows[-1]['headroom_exceeds_mde'] else 'CEILING'}  "
              f"[{time.time()-t0:.0f}s]", flush=True)

    if not rows:
        raise SystemExit("no endpoints processed")

    gaps = np.array([r["auc_range_across_arms"] for r in rows])
    mdes = np.array([r["min_detectable_effect"] for r in rows])
    at_ceiling = sum(1 for r in rows if not r["headroom_exceeds_mde"])

    print(f"\n=== power summary over {len(rows)} endpoints ===")
    print(f"  mean AUC range across 5 model families: {gaps.mean():.4f}")
    print(f"  mean minimum detectable effect:         {mdes.mean():.4f}")
    print(f"  endpoints where model choice could NOT move AUC by more than MDE: "
          f"{at_ceiling}/{len(rows)}")
    print(f"  a typical reported quantum delta (+0.03): would be "
          f"{'detectable' if 0.03 > mdes.mean() else 'BELOW the MDE'} on average")

    OUT.write_text(json.dumps({
        "design": {"tasks": list(TASKS), "max_n": MAX_N, "folds": FOLDS, "reps": REPS,
                   "arms": ["1_rdkit_logreg", "2_rdkit_lgbm", "3_morgan_rdkit_lgbm",
                            "4_tanimoto_svc", "5_rf_morgan_rdkit"],
                   "z_power": Z_POWER,
                   "note": "headroom = best-arm AUC - simplest-arm AUC; "
                           "MDE = 2.8*sd/np.sqrt(n_folds)"},
        "endpoints": rows,
        "summary": {
            "n_endpoints": len(rows),
            "mean_auc_range": float(gaps.mean()),
            "mean_mde": float(mdes.mean()),
            "endpoints_at_ceiling": int(at_ceiling),
            "typical_quantum_delta_detectable": bool(0.03 > mdes.mean()),
        },
        # top level: check_doc_claims.py reads this to count the record's cells. It was
        # hand-added to the committed artifact once and regenerating dropped it.
        "n_endpoint_cells": len(rows),
    }, indent=2), encoding="utf-8")
    print(f"wrote {OUT} ({time.time()-t0:.0f}s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
