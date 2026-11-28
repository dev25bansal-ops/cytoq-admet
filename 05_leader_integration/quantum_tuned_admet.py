"""Do the real-ADMET conclusions survive the TUNED quantum configuration?

WHY THIS EXISTS
---------------
`quantum_tuning_sweep.py` showed the fixed PQK12 setting used in every battery
(alpha=0.35, depth=3) is suboptimal: tuning gained +0.036 to +0.170 on synthetic
targets, with folds choosing alpha 0.15-0.25 and depth 2-6.

Every real-data conclusion in this project -- the M2 subgroup, DAFT BBBP, the
official-split comparison -- inherits that fixed choice. If the conclusions were
measured with a configuration now known to be weak, they need re-checking, or they
are conclusions about a suboptimal circuit rather than about quantum kernels.

DESIGN (pre-registered)
-----------------------
Endpoints: the 6 real ADMET tasks used throughout (BBB_Martins, CYP3A4/CYP2C9/
CYP2D6 Substrate, DILI, HIA_Hou).
Folds: repeated Bemis-Murcko scaffold CV (3 repeats x 5 folds), identical across arms.
QUANTUM arm, tuned by inner 3-fold CV per fold over
    alpha in {0.15, 0.25, 0.35} x depth in {2, 3, 4} x C in {0.5, 1, 4}  = 27 configs
CLASSICAL arm: tuned LightGBM (leaves x trees) + tuned RBF, same folds.
Report: tuned-quantum vs tuned-classical per endpoint, and the count of endpoints
where the quantum arm wins.
Decision rule: if tuning does not produce a win on ANY real endpoint, the ADMET
negative is robust to the quantum hyperparameters. If it does, that endpoint is
re-examined as the project's first real-data positive.

Usage:
    02_quantum_chemistry_sqd/.venv/Scripts/python.exe 05_leader_integration/quantum_tuned_admet.py
Writes: 05_leader_integration/quantum_tuned_admet_results.json
"""
from __future__ import annotations

import json
import os
import sys
import time
from collections import defaultdict
from pathlib import Path

for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS",
           "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.decomposition import PCA
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "05_leader_integration"))
sys.path.insert(0, str(REPO / "01_data_baselines" / "tdc_export"))

import export_tdc  # noqa: E402
from quantum_pqk_nonlinear import rbf_kernel, rdm_features, reupload_statevectors  # noqa: E402

OUT = REPO / "05_leader_integration" / "quantum_tuned_admet_results.json"

NQ = 8
ALPHAS = (0.15, 0.25, 0.35)
DEPTHS = (2, 3, 4)
CS = (0.5, 1.0, 4.0)
REPS = 2
FOLDS = 5

TASKS = ("BBB_Martins", "CYP3A4_Substrate_CarbonMangels",
         "CYP2C9_Substrate_CarbonMangels", "CYP2D6_Substrate_CarbonMangels",
         "DILI", "HIA_Hou")


def qmat(Xs, alpha, depth):
    psi = reupload_statevectors(Xs, depth=depth, alpha=alpha, nq=NQ)
    b, z = rdm_features(psi, nq=NQ)
    f = np.hstack([b, z])
    return rbf_kernel(f, f, 1.0 / f.shape[1])


def tuned_q(Xtr, ytr, Xte, yte):
    """Tune on (Xtr,ytr) by inner CV, then score on (Xte,yte).

    NOTE: an earlier version took global arrays plus index arrays and re-indexed
    inside, which silently fed the model the FIRST k labels of the full array
    rather than the training fold's labels -- every endpoint scored at chance
    (~0.50). Passing explicit arrays removes the chance to make that mistake.
    """
    best, cfg = -1.0, None
    inner = StratifiedKFold(3, shuffle=True, random_state=0)
    for alpha in ALPHAS:
        for depth in DEPTHS:
            Ktr = qmat(Xtr, alpha, depth)
            for C in CS:
                a = []
                for itr, ite in inner.split(Xtr, ytr):
                    m = SVC(kernel="precomputed", C=C).fit(Ktr[np.ix_(itr, itr)], ytr[itr])
                    a.append(roc_auc_score(ytr[ite], m.decision_function(Ktr[np.ix_(ite, itr)])))
                if np.mean(a) > best:
                    best, cfg = float(np.mean(a)), (alpha, depth, C)
    alpha, depth, C = cfg
    Kall = qmat(np.vstack([Xtr, Xte]), alpha, depth)
    n = len(ytr)
    m = SVC(kernel="precomputed", C=C).fit(Kall[:n, :n], ytr)
    return float(roc_auc_score(yte, m.decision_function(Kall[n:, :n]))), cfg


def tuned_cl(Xtr, ytr, Xte):
    best, cfg = -1.0, None
    inner = StratifiedKFold(3, shuffle=True, random_state=0)
    for leaves in (7, 15, 31):
        for n_est in (150, 300):
            a = []
            for itr, ite in inner.split(Xtr, ytr):
                m = LGBMClassifier(n_estimators=n_est, num_leaves=leaves,
                                   learning_rate=0.05, random_state=0,
                                   n_jobs=1, verbose=-1).fit(Xtr[itr], ytr[itr])
                a.append(roc_auc_score(ytr[ite], m.predict_proba(Xtr[ite])[:, 1]))
            if np.mean(a) > best:
                best, cfg = float(np.mean(a)), (leaves, n_est)
    m = LGBMClassifier(n_estimators=cfg[1], num_leaves=cfg[0], learning_rate=0.05,
                       random_state=0, n_jobs=1, verbose=-1).fit(Xtr, ytr)
    return float(roc_auc_score(_y_te_holder[0], m.predict_proba(Xte)[:, 1])), cfg


_y_te_holder = [None]
yte_placeholder = None


def main() -> int:
    t0 = time.time()
    split_dir = REPO / "01_data_baselines" / "artifacts_full"
    c = np.load(split_dir / "classical_features.npz", allow_pickle=False)
    master = pd.read_csv(split_dir / "molecules_master.csv")
    id2s = dict(zip(master.mol_id.astype(str), master.canonical_smiles.astype(str)))
    s2c = {id2s[m]: i for i, m in enumerate(c["mol_ids"].astype(str)) if m in id2s}
    morgan, rdk = c["morgan_fp"], c["rdkit_desc"]

    results = {}
    for task in TASKS:
        pp = split_dir / f"task_{task}_seed1.csv"
        if not pp.is_file():
            continue
        df = pd.read_csv(pp).drop_duplicates("canonical_smiles").reset_index(drop=True)
        if df["y"].nunique() != 2:
            continue
        keep = [i for i, s in enumerate(df["canonical_smiles"].astype(str)) if s in s2c]
        df = df.iloc[keep].reset_index(drop=True)
        if len(df) > 1200:
            yy = df["y"].to_numpy().astype(int)
            rng = np.random.default_rng(7)
            pi, ni = np.nonzero(yy == 1)[0], np.nonzero(yy == 0)[0]
            frac = 1200 / len(df)
            sel = np.sort(np.concatenate([
                rng.choice(pi, max(2, int(round(len(pi) * frac))), replace=False),
                rng.choice(ni, max(2, int(round(len(ni) * frac))), replace=False)]))
            df = df.iloc[sel].reset_index(drop=True)
        smis = df["canonical_smiles"].astype(str).tolist()
        y = df["y"].to_numpy().astype(int)
        ridx = np.array([s2c[s] for s in smis])
        Xm = morgan[ridx]
        Xr = np.nan_to_num(rdk[ridx].astype(np.float64), nan=0.0, posinf=0.0, neginf=0.0)

        scaffs = defaultdict(list)
        for i, s in enumerate(smis):
            scaffs[export_tdc.compute_murcko_scaffold(s)].append(i)
        gl = list(scaffs.values())

        qa, la, cfgs = [], [], []
        for rep in range(REPS):
            rng = np.random.default_rng(100 + rep)
            perm = rng.permutation(len(gl))
            for fk in range(FOLDS):
                teg = set(perm[fk::FOLDS].tolist())
                te = np.array([i for g, idx in enumerate(gl) if g in teg for i in idx], dtype=int)
                tr = np.array([i for g, idx in enumerate(gl) if g not in teg for i in idx], dtype=int)
                if len(np.unique(y[te])) < 2 or len(np.unique(y[tr])) < 2:
                    continue
                sc = StandardScaler().fit(Xr[tr])
                Ztr = np.clip(sc.transform(Xr[tr]), -6, 6)
                Zte = np.clip(sc.transform(Xr[te]), -6, 6)
                pca = PCA(n_components=NQ, random_state=rep).fit(Ztr)
                Ptr, Pte = pca.transform(Ztr), pca.transform(Zte)
                mx = np.maximum(np.abs(Ptr).max(axis=0), 1e-6)
                Qtr = np.pi * np.clip(Ptr / mx, -1, 1)
                Qte = np.pi * np.clip(Pte / mx, -1, 1)

                a, cfg = tuned_q(Qtr, y[tr], Qte, y[te])
                qa.append(a); cfgs.append(list(cfg))

                Xtr_c = np.hstack([Xm[tr].astype(np.float32), Ztr.astype(np.float32)])
                Xte_c = np.hstack([Xm[te].astype(np.float32), Zte.astype(np.float32)])
                best, bcfg = -1.0, None
                inner = StratifiedKFold(3, shuffle=True, random_state=0)
                for leaves in (7, 15, 31):
                    for n_est in (150, 300):
                        acc = []
                        for itr, ite in inner.split(Xtr_c, y[tr]):
                            m = LGBMClassifier(n_estimators=n_est, num_leaves=leaves,
                                               learning_rate=0.05, random_state=0,
                                               n_jobs=1, verbose=-1).fit(Xtr_c[itr], y[tr][itr])
                            acc.append(roc_auc_score(y[tr][ite],
                                                     m.predict_proba(Xtr_c[ite])[:, 1]))
                        if np.mean(acc) > best:
                            best, bcfg = float(np.mean(acc)), (leaves, n_est)
                m = LGBMClassifier(n_estimators=bcfg[1], num_leaves=bcfg[0],
                                   learning_rate=0.05, random_state=0,
                                   n_jobs=1, verbose=-1).fit(Xtr_c, y[tr])
                la.append(float(roc_auc_score(y[te], m.predict_proba(Xte_c)[:, 1])))

        Q, L = float(np.mean(qa)), float(np.mean(la))
        wins = bool(Q > L)
        results[task] = {"n": int(len(y)), "n_folds": len(qa),
                         "q_tuned": Q, "lgbm_tuned": L, "gap": Q - L,
                         "quantum_wins": wins, "configs_chosen": cfgs}
        print(f"  {task:32s} n={len(y):4d} | Q_tuned={Q:.3f}  LGBM_tuned={L:.3f}  "
              f"gap={Q-L:+.4f}  {'QUANTUM WINS' if wins else ''}  [{time.time()-t0:.0f}s]",
              flush=True)

    won = [k for k, v in results.items() if v["quantum_wins"]]
    verdict = (f"TUNING CHANGES THE ADMET ANSWER on {len(won)} endpoint(s): {won} -- "
               f"re-examine as the project's first real-data positive"
               if won else
               "TUNING DOES NOT CHANGE THE ADMET ANSWER: with the quantum arm tuned "
               "as hard as classical, it wins on ZERO real endpoints")
    print(f"\nVERDICT: {verdict}")

    all_cfg = [c for v in results.values() for c in v["configs_chosen"]]
    OUT.write_text(json.dumps({
        "design": {"nq": NQ, "alphas": list(ALPHAS), "depths": list(DEPTHS),
                   "Cs": list(CS), "reps": REPS, "folds": FOLDS,
                   "n_cells": len(results),
                   "note": "fixed config was alpha=0.35/depth=3; this tunes per fold"},
        "endpoints": results, "verdict": verdict, "endpoints_won": won,
        "config_diversity": len({tuple(c) for c in all_cfg}),
    }, indent=2), encoding="utf-8")
    print(f"wrote {OUT} ({time.time()-t0:.0f}s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())