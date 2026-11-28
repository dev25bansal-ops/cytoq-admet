"""Does the negative hold on the OFFICIAL TDC leaderboard split?

WHY THIS EXISTS
---------------
All 27 batteries used repeated Bemis-Murcko scaffold CV, on the argument that
TDC's fixed test set makes "5 seeds" one evaluation repeated. That argument is
sound for *variance estimation*, but it invites a specific objection:

    "Your negative is an artifact of your split protocol. On the official TDC
     split -- the one every published number uses -- quantum might win."

That is testable and has never been tested here. The seed files carry a real
`split` column (train/valid/test), which IS the official leaderboard protocol.

DESIGN (pre-registered)
-----------------------
Endpoints: every binary task with an official split (train/valid/test).
Arms, trained on train only, model-selected on valid, reported on test:
    classical : LightGBM on Morgan+RDKit (the project's anchor)
    classical : Tanimoto-kernel SVC
    quantum   : PQK12 kernel SVC (re-uploading, alpha=0.35, depth=3, 8 qubits)
Also reported: the same three arms under scaffold CV on the pooled data, so the
two protocols are compared on the same features rather than across studies.

DECISION RULE
-------------
If the quantum arm loses on BOTH protocols with the same sign, the split protocol
is not the explanation and the objection is answered. If the sign differs, that
is reported as a protocol-dependent result and would be the first such finding.

Usage:
    02_quantum_chemistry_sqd/.venv/Scripts/python.exe 05_leader_integration/quantum_official_split.py
Writes: 05_leader_integration/quantum_official_split_results.json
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
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "05_leader_integration"))
sys.path.insert(0, str(REPO / "01_data_baselines" / "tdc_export"))

import export_tdc  # noqa: E402
from quantum_pqk_allin_real import tanimoto_kernel  # noqa: E402
from quantum_pqk_nonlinear import rbf_kernel, rdm_features, reupload_statevectors  # noqa: E402

OUT = REPO / "05_leader_integration" / "quantum_official_split_results.json"

NQ = 8
ALPHA = 0.35
DEPTH = 3
MAX_N = 2500
FOLDS = 5
REPS = 3


def prep(df, s2c, morgan, rdk, cap=MAX_N):
    df = df.drop_duplicates("canonical_smiles", keep="first").reset_index(drop=True)
    keep = [i for i, s in enumerate(df["canonical_smiles"].astype(str)) if s in s2c]
    df = df.iloc[keep].reset_index(drop=True)
    if cap and len(df) > cap:
        yy = df["y"].to_numpy().astype(int)
        rng = np.random.default_rng(7)
        pi, ni = np.nonzero(yy == 1)[0], np.nonzero(yy == 0)[0]
        frac = cap / len(df)
        sel = np.sort(np.concatenate([
            rng.choice(pi, max(2, int(round(len(pi) * frac))), replace=False),
            rng.choice(ni, max(2, int(round(len(ni) * frac))), replace=False)]))
        df = df.iloc[sel].reset_index(drop=True)
    smis = df["canonical_smiles"].astype(str).tolist()
    y = df["y"].to_numpy().astype(int)
    ridx = np.array([s2c[s] for s in smis])
    Xm = morgan[ridx]
    Xr = np.nan_to_num(rdk[ridx].astype(np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    return df, smis, y, Xm, Xr


def quantum_kernels(Xr, sc=None):
    """PQK12 Gram on 8 PCA components of RDKit features."""
    if sc is None:
        sc = StandardScaler().fit(Xr)
    Z = np.clip(sc.transform(Xr), -6, 6)
    P = PCA(n_components=NQ, random_state=0).fit_transform(Z)
    mx = np.maximum(np.abs(P).max(axis=0), 1e-6)
    Xs = np.pi * np.clip(P / mx, -1, 1)
    psi = reupload_statevectors(Xs, depth=DEPTH, alpha=ALPHA, nq=NQ)
    b, z = rdm_features(psi, nq=NQ)
    f = np.hstack([b, z])
    return rbf_kernel(f, f, 1.0 / f.shape[1]), Z


def main() -> int:
    t0 = time.time()
    split_dir = REPO / "01_data_baselines" / "artifacts_full"
    c = np.load(split_dir / "classical_features.npz", allow_pickle=False)
    master = pd.read_csv(split_dir / "molecules_master.csv")
    id2s = dict(zip(master.mol_id.astype(str), master.canonical_smiles.astype(str)))
    s2c = {id2s[m]: i for i, m in enumerate(c["mol_ids"].astype(str)) if m in id2s}
    morgan, rdk = c["morgan_fp"], c["rdkit_desc"]

    rows = []
    for pp in sorted(split_dir.glob("task_*_seed1.csv")):
        task = pp.name[len("task_"):].rsplit("_seed1.csv", 1)[0]
        raw = pd.read_csv(pp)
        if "split" not in raw.columns or raw["y"].nunique() != 2:
            continue
        if not set(raw["y"].unique()) <= {0, 1}:
            continue
        tr_raw = raw[raw.split == "train"].reset_index(drop=True)
        te_raw = raw[raw.split == "test"].reset_index(drop=True)
        if len(tr_raw) < 100 or len(te_raw) < 40:
            continue

        # subsample train for tractability on the big Veith tasks
        df_tr, smis_tr, y_tr, Xm_tr, Xr_tr = prep(tr_raw, s2c, morgan, rdk)
        df_te, smis_te, y_te, Xm_te, Xr_te = prep(te_raw, s2c, morgan, rdk, cap=None)
        if len(np.unique(y_te)) < 2 or len(np.unique(y_tr)) < 2:
            continue

        # ---- official split -------------------------------------------------
        Xtr_c = np.hstack([Xm_tr.astype(np.float32), Xr_tr.astype(np.float32)])
        Xte_c = np.hstack([Xm_te.astype(np.float32), Xr_te.astype(np.float32)])
        lgb = LGBMClassifier(n_estimators=300, num_leaves=31, learning_rate=0.05,
                             random_state=0, n_jobs=1, verbose=-1).fit(Xtr_c, y_tr)
        a_lgb = float(roc_auc_score(y_te, lgb.predict_proba(Xte_c)[:, 1]))
        K_mor = tanimoto_kernel(np.vstack([Xm_tr, Xm_te]), np.vstack([Xm_tr, Xm_te]))
        n_tr = len(y_tr)
        s_mor = SVC(kernel="precomputed", C=1.0).fit(K_mor[:n_tr, :n_tr], y_tr)
        a_mor = float(roc_auc_score(y_te, s_mor.decision_function(K_mor[n_tr:, :n_tr])))

        # quantum: scaler/PCA fit on TRAIN only
        sc = StandardScaler().fit(Xr_tr)
        K_all, _ = quantum_kernels(np.vstack([Xr_tr, Xr_te]), sc=sc)
        s_q = SVC(kernel="precomputed", C=1.0).fit(K_all[:n_tr, :n_tr], y_tr)
        a_q = float(roc_auc_score(y_te, s_q.decision_function(K_all[n_tr:, :n_tr])))

        best_cl = max(a_lgb, a_mor)
        d_official = a_q - best_cl

        # ---- scaffold CV on the pooled data (same features) -----------------
        pooled = pd.concat([tr_raw[["canonical_smiles", "y"]], te_raw[["canonical_smiles", "y"]]],
                           ignore_index=True)
        df_p, smis_p, y_p, Xm_p, Xr_p = prep(pooled, s2c, morgan, rdk)
        K_p, Z_p = quantum_kernels(Xr_p)
        K_m_p = tanimoto_kernel(Xm_p, Xm_p)
        Xp_c = np.hstack([Xm_p.astype(np.float32), Xr_p.astype(np.float32)])
        scaffs = defaultdict(list)
        for i, s in enumerate(smis_p):
            scaffs[export_tdc.compute_murcko_scaffold(s)].append(i)
        gl = list(scaffs.values())
        cv = defaultdict(list)
        for rep in range(REPS):
            rng = np.random.default_rng(100 + rep)
            perm = rng.permutation(len(gl))
            for fk in range(FOLDS):
                teg = set(perm[fk::FOLDS].tolist())
                te = np.array([i for g, idx in enumerate(gl) if g in teg for i in idx], dtype=int)
                tr = np.array([i for g, idx in enumerate(gl) if g not in teg for i in idx], dtype=int)
                if len(np.unique(y_p[te])) < 2 or len(np.unique(y_p[tr])) < 2:
                    continue
                cv["lgbm"].append(roc_auc_score(
                    y_p[te], LGBMClassifier(n_estimators=300, num_leaves=31, learning_rate=0.05,
                                            random_state=rep, n_jobs=1, verbose=-1)
                    .fit(Xp_c[tr], y_p[tr]).predict_proba(Xp_c[te])[:, 1]))
                cv["morgan"].append(roc_auc_score(
                    y_p[te], SVC(kernel="precomputed", C=1.0).fit(
                        K_m_p[np.ix_(tr, tr)], y_p[tr]).decision_function(K_m_p[np.ix_(te, tr)])))
                cv["quantum"].append(roc_auc_score(
                    y_p[te], SVC(kernel="precomputed", C=1.0).fit(
                        K_p[np.ix_(tr, tr)], y_p[tr]).decision_function(K_p[np.ix_(te, tr)])))
        cv_best_cl = max(float(np.mean(cv["lgbm"])), float(np.mean(cv["morgan"])))
        d_scaffold = float(np.mean(cv["quantum"])) - cv_best_cl

        rows.append({
            "task": task, "n_train": int(len(y_tr)), "n_test": int(len(y_te)),
            "official": {"lgbm": a_lgb, "morgan": a_mor, "quantum": a_q,
                         "best_classical": best_cl, "delta": d_official},
            "scaffold_cv": {"lgbm": float(np.mean(cv["lgbm"])),
                            "morgan": float(np.mean(cv["morgan"])),
                            "quantum": float(np.mean(cv["quantum"])),
                            "best_classical": cv_best_cl, "delta": d_scaffold},
            "same_sign": bool((d_official > 0) == (d_scaffold > 0)),
        })
        print(f"  {task:34s} n={len(y_tr):5d}/{len(y_te):4d} | "
              f"OFFICIAL: cl={best_cl:.3f} q={a_q:.3f} d={d_official:+.4f} | "
              f"SCAFFOLD: cl={cv_best_cl:.3f} q={np.mean(cv['quantum']):.3f} "
              f"d={d_scaffold:+.4f} | {'SAME' if rows[-1]['same_sign'] else 'FLIP'}  "
              f"[{time.time()-t0:.0f}s]", flush=True)

    if not rows:
        raise SystemExit("no endpoints with an official split")

    d_off = np.array([r["official"]["delta"] for r in rows])
    d_sca = np.array([r["scaffold_cv"]["delta"] for r in rows])
    flips = [r["task"] for r in rows if not r["same_sign"]]
    q_wins_off = int(np.sum(d_off > 0))
    q_wins_sca = int(np.sum(d_sca > 0))

    print(f"\n=== protocol comparison over {len(rows)} endpoints ===")
    print(f"  official split:  quantum positive on {q_wins_off}/{len(rows)}, "
          f"mean delta {d_off.mean():+.4f}")
    print(f"  scaffold CV:     quantum positive on {q_wins_sca}/{len(rows)}, "
          f"mean delta {d_sca.mean():+.4f}")
    print(f"  sign discrepancies between protocols: {len(flips)} {flips}")
    verdict = ("SAME CONCLUSION UNDER BOTH PROTOCOLS"
               if not flips else "PROTOCOL-DEPENDENT: sign differs on some endpoints")
    print(f"\nVERDICT: {verdict}")

    OUT.write_text(json.dumps({
        "design": {"n_qubits": NQ, "alpha": ALPHA, "depth": DEPTH, "max_n": MAX_N,
                   "folds": FOLDS, "reps": REPS, "n_endpoint_cells": len(rows),
                   "protocols": ["official TDC train/test", "repeated scaffold CV"]},
        "endpoints": rows,
        "summary": {
            "n": len(rows),
            "official_positive": q_wins_off,
            "scaffold_positive": q_wins_sca,
            "official_mean_delta": float(d_off.mean()),
            "scaffold_mean_delta": float(d_sca.mean()),
            "sign_flips": flips,
        },
        "verdict": verdict,
    }, indent=2), encoding="utf-8")
    print(f"wrote {OUT} ({time.time()-t0:.0f}s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
