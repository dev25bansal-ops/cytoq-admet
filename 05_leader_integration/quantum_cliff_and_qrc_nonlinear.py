"""Activity-cliff ADMET test (with 3D/electrostatic PQK) and Data-Reuploading QRC
vs matched Random Fourier Features (RFF) + strict out-of-sample Huang target.

WHY THIS EXISTS
---------------
Literature scan (tick 2) surfaced three testable hypotheses we have not run:
  1. Activity cliffs (`QBioFusion-QSAR` 2606.21213, `DYRK1A` 2611.14179,
     `Monroe` 2608.18982): even when global AUC is tied, 3D/electrostatic PQK
     features may rescue test molecules whose nearest Morgan neighbour has the
     OPPOSITE label (where 2D fingerprints fail by construction).
  2. Data-reuploading QRC (`2611.17913v1`): repeated input encoding shifts
     reservoir capacity to higher-order non-linear terms. Tested with both
     linear (Logistic) and non-linear (RBF-SVC / MLP) readouts against matched
     52-dim Random Fourier Features (RFF-52) and LightGBM.
  3. Out-of-sample check on `huang_geo`: in `quantum_pqk_allin_real.py`, v_top
     was computed on the full 2400x2400 matrix. Here we compute v_top strictly
     on the training fold and test Nystrom extension out-of-sample, verifying
     whether the +0.073..+0.100 separation survives zero test leakage.

Usage:
    02_quantum_chemistry_sqd/.venv/Scripts/python.exe 05_leader_integration/quantum_cliff_and_qrc_nonlinear.py
Writes: 05_leader_integration/quantum_cliff_and_qrc_results.json
"""
from __future__ import annotations

# BLAS thread count must be pinned before numpy loads: multi-threaded reduction
# order changes eigendecomposition low bits, which shifted AUCs by up to 0.11
# between runs of identical code (see DETERMINISM_DEFECT.md).
import os as _os
for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS",
           "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    _os.environ.setdefault(_v, "1")

import hashlib
import json
import sys
import time
from collections import defaultdict
from math import comb
from pathlib import Path

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "05_leader_integration"))
sys.path.insert(0, str(REPO / "01_data_baselines" / "tdc_export"))

import export_tdc  # noqa: E402
from quantum_pqk_nonlinear import (  # noqa: E402
    rbf_kernel,
    rdm_features,
    reupload_statevectors,
    selfcheck,
)
from quantum_pqk_allin_real import (  # noqa: E402
    geometric_difference,
    holm,
    sign_p,
    tanimoto_kernel,
)

OUT = REPO / "05_leader_integration" / "quantum_cliff_and_qrc_results.json"


def rff_features(X: np.ndarray, n_dim: int, gamma: float, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    W = rng.normal(scale=np.sqrt(2.0 * gamma), size=(X.shape[1], n_dim))
    b = rng.uniform(0.0, 2.0 * np.pi, size=n_dim)
    return np.sqrt(2.0 / n_dim) * np.cos(X @ W + b)


def run_part_a_activity_cliffs() -> dict:
    print("\n=== PART A: Activity-Cliff ADMET Test (2D+3D/Gasteiger PQK vs Classical) ===", flush=True)
    split_dir = REPO / "01_data_baselines" / "artifacts_full"
    c = np.load(split_dir / "classical_features.npz", allow_pickle=False)
    q = np.load(REPO / "02_quantum_chemistry_sqd" / "artifacts" / "qc_sqd_features_all.npz",
                allow_pickle=False)
    master = pd.read_csv(split_dir / "molecules_master.csv")
    id2s = dict(zip(master.mol_id.astype(str), master.canonical_smiles.astype(str)))
    s2c = {id2s[m]: i for i, m in enumerate(c["mol_ids"].astype(str)) if m in id2s}
    q_ids = q["mol_ids"].astype(str)
    s2q = {id2s[m]: i for i, m in enumerate(q_ids) if m in id2s}

    morgan = c["morgan_fp"]
    rdk = c["rdkit_desc"]
    # cols 26..32 = 4 Gasteiger charge stats + 3 RDKit 3D shape descriptors (99.6% coverage)
    qc_3d = q["qc_features"][:, 26:33]

    tasks = (
        "Bioavailability_Ma",
        "CYP2C9_Substrate_CarbonMangels",
        "CYP2D6_Substrate_CarbonMangels",
        "CYP3A4_Substrate_CarbonMangels",
        "DILI",
        "HIA_Hou",
        "Carcinogens_Lagunin",
        "Skin_Reaction",
    )

    nq = 8
    results = {}
    pvals = []

    for task in tasks:
        cand = split_dir / f"task_{task}_seed1.csv"
        if not cand.is_file():
            continue
        df = pd.read_csv(cand).drop_duplicates("canonical_smiles", keep="first").reset_index(drop=True)
        keep = [i for i, s in enumerate(df["canonical_smiles"].astype(str)) if s in s2c and s in s2q]
        df = df.iloc[keep].reset_index(drop=True)
        smis = df["canonical_smiles"].astype(str).tolist()
        rows_c = np.array([s2c[s] for s in smis])
        rows_q = np.array([s2q[s] for s in smis])
        y = df["y"].to_numpy().astype(int)

        Xm = morgan[rows_c]
        Xr = np.nan_to_num(rdk[rows_c].astype(np.float64), nan=0.0, posinf=0.0, neginf=0.0)
        X3d = np.nan_to_num(qc_3d[rows_q].astype(np.float64), nan=0.0, posinf=0.0, neginf=0.0)
        Xcont = np.hstack([Xr, X3d])
        K_mor = tanimoto_kernel(Xm, Xm)

        scaffs = defaultdict(list)
        for idx, smi in enumerate(smis):
            scaffs[export_tdc.compute_murcko_scaffold(smi)].append(idx)
        scaf_groups = list(scaffs.values())

        cliff_aucs = defaultdict(list)
        all_aucs = defaultdict(list)
        cliff_bacc = defaultdict(list)
        n_cliffs_tot = 0

        for rep in range(5):
            rng = np.random.default_rng(100 + rep)
            perm = rng.permutation(len(scaf_groups))
            folds = [[] for _ in range(5)]
            for k, gi in enumerate(perm):
                folds[k % 5].extend(scaf_groups[gi])
            for fk in range(5):
                te = np.array(folds[fk], dtype=int)
                tr = np.array([i for j in range(5) if j != fk for i in folds[j]], dtype=int)
                if len(np.unique(y[te])) < 2 or len(np.unique(y[tr])) < 2:
                    continue

                # Nearest-train Tanimoto neighbour for each test molecule -> identify activity cliffs
                T_te_tr = K_mor[np.ix_(te, tr)]
                nn_idx = np.argmax(T_te_tr, axis=1)
                nn_sim = T_te_tr[np.arange(len(te)), nn_idx]
                nn_y = y[tr[nn_idx]]
                is_cliff = (nn_sim >= 0.45) & (nn_y != y[te])

                sc = StandardScaler().fit(Xcont[tr])
                Ztr = np.clip(sc.transform(Xcont[tr]), -6.0, 6.0)
                Zte = np.clip(sc.transform(Xcont[te]), -6.0, 6.0)
                # Combine 3D/Gasteiger (7 cols) + top PC of RDKit into 8 qubits
                pca1 = PCA(n_components=1, random_state=rep).fit(Ztr[:, :-7])
                p1_tr = pca1.transform(Ztr[:, :-7])
                p1_te = pca1.transform(Zte[:, :-7])
                Qtr = np.hstack([Ztr[:, -7:], p1_tr])
                Qte = np.hstack([Zte[:, -7:], p1_te])
                mx = np.maximum(np.abs(Qtr).max(axis=0), 1e-6)
                Xs_all = np.zeros((len(y), nq))
                Xs_all[tr] = np.pi * np.clip(Qtr / mx, -1.0, 1.0)
                Xs_all[te] = np.pi * np.clip(Qte / mx, -1.0, 1.0)

                K_rbf3d = rbf_kernel(Xs_all, Xs_all, gamma=1.0 / (2.0 * nq))
                psi = reupload_statevectors(Xs_all, depth=3, alpha=0.35, nq=nq)
                bl, zz = rdm_features(psi, nq=nq)
                f12 = np.hstack([bl, zz])
                K_pqk3d = rbf_kernel(f12, f12, gamma=1.0 / f12.shape[1])

                models_k = {
                    "morgan": K_mor,
                    "mkl_rbf3d": 0.7 * K_mor + 0.3 * K_rbf3d,
                    "mkl_pqk3d": 0.7 * K_mor + 0.3 * K_pqk3d,
                }
                preds = {}
                for mname, K_use in models_k.items():
                    svc = SVC(kernel="precomputed", C=1.0).fit(K_use[np.ix_(tr, tr)], y[tr])
                    s_te = svc.decision_function(K_use[np.ix_(te, tr)])
                    preds[mname] = s_te
                    all_aucs[mname].append(float(roc_auc_score(y[te], s_te)))

                lgb = LGBMClassifier(
                    n_estimators=200, num_leaves=31, learning_rate=0.05,
                    random_state=rep, n_jobs=4, verbose=-1,
                ).fit(np.hstack([Xm[tr].astype(np.float32), Ztr.astype(np.float32)]), y[tr])
                preds["lgbm"] = lgb.predict_proba(
                    np.hstack([Xm[te].astype(np.float32), Zte.astype(np.float32)])
                )[:, 1]
                all_aucs["lgbm"].append(float(roc_auc_score(y[te], preds["lgbm"])))

                # Score cliff subset if both classes present in cliff subset
                if np.sum(is_cliff) >= 6 and len(np.unique(y[te][is_cliff])) == 2:
                    n_cliffs_tot += int(np.sum(is_cliff))
                    yc = y[te][is_cliff]
                    for mname, s_te in preds.items():
                        sc_c = s_te[is_cliff]
                        cliff_aucs[mname].append(float(roc_auc_score(yc, sc_c)))
                        thr = 0.0 if mname != "lgbm" else 0.5
                        cliff_bacc[mname].append(float(balanced_accuracy_score(yc, (sc_c > thr).astype(int))))

        if not cliff_aucs["mkl_pqk3d"]:
            print(f"  {task:32s} (n={len(y):4d}) insufficient cliff folds", flush=True)
            continue

        q_c = np.array(cliff_aucs["mkl_pqk3d"])
        r_c = np.array(cliff_aucs["mkl_rbf3d"])
        l_c = np.array(cliff_aucs["lgbm"])
        m_c = np.array(cliff_aucs["morgan"])
        best_cl_c = np.maximum(np.maximum(r_c, l_c), m_c)
        d_rbf = q_c - r_c
        d_all = q_c - best_cl_c
        pos_all = int(np.sum(d_all > 0))
        p_raw = sign_p(pos_all, len(d_all))
        pvals.append((task, p_raw))

        results[task] = {
            "n": int(len(y)),
            "cliff_folds": int(len(q_c)),
            "cliff_mol_evals": n_cliffs_tot,
            "full_auc": {k: float(np.mean(v)) for k, v in all_aucs.items()},
            "cliff_auc": {k: float(np.mean(v)) for k, v in cliff_aucs.items()},
            "cliff_bacc": {k: float(np.mean(v)) for k, v in cliff_bacc.items()},
            "cliff_delta_vs_rbf3d": float(np.mean(d_rbf)),
            "cliff_pos_vs_rbf3d": int(np.sum(d_rbf > 0)),
            "cliff_delta_vs_best_cl": float(np.mean(d_all)),
            "cliff_pos_vs_best_cl": pos_all,
            "p_raw": float(p_raw),
        }
        print(
            f"  {task:30s} cliff_folds={len(q_c):2d} | Mor={np.mean(m_c):.3f} RBF3d={np.mean(r_c):.3f} "
            f"LGB={np.mean(l_c):.3f} PQK3d={np.mean(q_c):.3f} | "
            f"vs RBF3d={np.mean(d_rbf):+.4f} ({int(np.sum(d_rbf>0))}/{len(q_c)}), "
            f"vs best={np.mean(d_all):+.4f} ({pos_all}/{len(q_c)})",
            flush=True,
        )

    for tid, p in holm(pvals).items():
        results[tid]["p_holm"] = float(p)
    return results


def run_part_b_qrc_and_oos_geo() -> dict:
    print("\n=== PART B: Data-Reuploading QRC vs RFF-52 + Strict OOS Huang Geo ===", flush=True)
    n, nq = 2400, 8
    results = {}
    pvals = []

    for kind in ("k5_poly", "trig_pair", "huang_geo_oos"):
        for dseed in (11, 22):
            rng = np.random.default_rng(dseed + (int(hashlib.sha256(kind.encode()).hexdigest(), 16) % 1000))
            X = rng.normal(size=(n, nq))
            Xs = np.pi * X / np.abs(X).max(axis=0)

            # Data-reuploading QRC reservoir features (L=3, alpha=0.40 -> 52 observables)
            psi_l3 = reupload_statevectors(Xs, depth=3, alpha=0.40, nq=nq)
            bl3, zz3 = rdm_features(psi_l3, nq=nq)
            qrc_52 = np.hstack([bl3, zz3])  # (n, 52)

            # Deeper L=6 data-reuploading QRC (2611.17913v1)
            psi_l6 = reupload_statevectors(Xs, depth=6, alpha=0.40, nq=nq)
            bl6, zz6 = rdm_features(psi_l6, nq=nq)
            qrc6_52 = np.hstack([bl6, zz6])

            # Matched classical 52-dim Random Fourier Features
            rff_52 = rff_features(Xs, n_dim=52, gamma=0.40 ** 2, seed=dseed)

            if kind != "huang_geo_oos":
                trng = np.random.default_rng(99 + dseed)
                if kind == "k5_poly":
                    f = trng.choice(nq, size=5, replace=False)
                    score = np.prod(X[:, f], axis=1)
                else:
                    f = trng.choice(nq, size=4, replace=False)
                    score = np.sin(1.8 * X[:, f[0]]) * np.cos(1.8 * X[:, f[1]]) + np.sin(
                        1.5 * X[:, f[2]] * X[:, f[3]]
                    )
                y = (score > np.percentile(score, 20)).astype(int)

                # Evaluate linear + non-linear readouts on QRC vs RFF vs raw LightGBM/MLP
                skf = StratifiedKFold(5, shuffle=True, random_state=0)
                aucs = defaultdict(list)
                for tr, te in skf.split(Xs, y):
                    for name, F in (("RFF52", rff_52), ("QRC_L3", qrc_52), ("QRC_L6", qrc6_52)):
                        sc = StandardScaler().fit(F[tr])
                        Ftr, Fte = sc.transform(F[tr]), sc.transform(F[te])
                        lr = LogisticRegression(C=1.0, max_iter=500).fit(Ftr, y[tr])
                        aucs[f"{name}_lin"].append(float(roc_auc_score(y[te], lr.predict_proba(Fte)[:, 1])))
                        svc = SVC(kernel="rbf", C=1.0).fit(Ftr, y[tr])
                        aucs[f"{name}_rbf"].append(float(roc_auc_score(y[te], svc.decision_function(Fte))))
                        mlp = MLPClassifier((64, 32), max_iter=250, early_stopping=True, random_state=0).fit(Ftr, y[tr])
                        aucs[f"{name}_mlp"].append(float(roc_auc_score(y[te], mlp.predict_proba(Fte)[:, 1])))
                    lgb = LGBMClassifier(n_estimators=200, num_leaves=31, learning_rate=0.05,
                                         random_state=0, n_jobs=4, verbose=-1).fit(Xs[tr], y[tr])
                    aucs["raw_lgbm"].append(float(roc_auc_score(y[te], lgb.predict_proba(Xs[te])[:, 1])))
                    mlp_r = MLPClassifier((128, 64), max_iter=300, early_stopping=True, random_state=0).fit(Xs[tr], y[tr])
                    aucs["raw_mlp"].append(float(roc_auc_score(y[te], mlp_r.predict_proba(Xs[te])[:, 1])))

                cl_keys = ["RFF52_lin", "RFF52_rbf", "RFF52_mlp", "raw_lgbm", "raw_mlp"]
                q_keys = ["QRC_L3_lin", "QRC_L3_rbf", "QRC_L3_mlp", "QRC_L6_lin", "QRC_L6_rbf", "QRC_L6_mlp"]
                best_cl_f = np.max(np.vstack([aucs[k] for k in cl_keys]), axis=0)
                for qk in q_keys:
                    qf = np.array(aucs[qk])
                    deltas = qf - best_cl_f
                    pos = int(np.sum(deltas > 0))
                    p_raw = sign_p(pos, len(deltas))
                    cid = f"{kind}/s{dseed}/{qk}"
                    pvals.append((cid, p_raw))
                    results[cid] = {
                        "target": kind,
                        "seed": dseed,
                        "model": qk,
                        "q_auc": float(np.mean(qf)),
                        "best_cl_auc": float(np.mean(best_cl_f)),
                        "delta": float(np.mean(deltas)),
                        "pos_folds": pos,
                        "n_folds": len(deltas),
                        "p_raw": float(p_raw),
                    }
                best_q = max((results[f"{kind}/s{dseed}/{qk}"] for qk in q_keys), key=lambda x: x["delta"])
                print(
                    f"  {kind:13s} s={dseed} | cl={best_q['best_cl_auc']:.3f} | "
                    f"best_q={best_q['model']:10s} ({best_q['q_auc']:.3f}) delta={best_q['delta']:+.3f} ({best_q['pos_folds']}/5)",
                    flush=True,
                )
            else:
                # Strict out-of-sample Huang geometric-difference target:
                # fit v_top ONLY on X[tr] and label X[te] via Nystrom projection!
                K_pqk = rbf_kernel(qrc_52, qrc_52, gamma=1.0 / qrc_52.shape[1])
                K_rbf = rbf_kernel(Xs, Xs, gamma=1.0 / (2.0 * nq))
                skf_idx = StratifiedKFold(5, shuffle=True, random_state=0)
                # deterministic 5-fold split indices
                dummy = np.arange(n) % 2
                aucs = defaultdict(list)
                for tr, te in skf_idx.split(Xs, dummy):
                    Kq_tr = K_pqk[np.ix_(tr, tr)]
                    Kc_tr = K_rbf[np.ix_(tr, tr)]
                    evQ, UQ = np.linalg.eigh(0.5 * (Kq_tr + Kq_tr.T))
                    evQ = np.maximum(evQ, 1e-9)
                    Kq_half = (UQ * np.sqrt(evQ)) @ UQ.T
                    Kq_mhalf = (UQ / np.sqrt(evQ)) @ UQ.T
                    M = Kq_half @ np.linalg.solve(0.5 * (Kc_tr + Kc_tr.T) + 0.05 * np.eye(len(tr)), Kq_half)
                    _, UM = np.linalg.eigh(0.5 * (M + M.T))
                    v_tr = UM[:, -1]
                    # Nystrom extension to test points using K_pqk[te, tr]
                    alpha_vec = Kq_mhalf @ v_tr
                    score_tr = Kq_tr @ alpha_vec
                    score_te = K_pqk[np.ix_(te, tr)] @ alpha_vec
                    thr = np.median(score_tr)
                    y_tr = (score_tr > thr).astype(int)
                    y_te = (score_te > thr).astype(int)

                    svc_q = SVC(kernel="precomputed", C=1.0).fit(Kq_tr, y_tr)
                    aucs["PQK12"].append(float(roc_auc_score(y_te, svc_q.decision_function(K_pqk[np.ix_(te, tr)]))))
                    svc_c = SVC(kernel="precomputed", C=1.0).fit(Kc_tr, y_tr)
                    aucs["RBF"].append(float(roc_auc_score(y_te, svc_c.decision_function(K_rbf[np.ix_(te, tr)]))))
                    lgb = LGBMClassifier(n_estimators=200, num_leaves=31, learning_rate=0.05,
                                         random_state=0, n_jobs=4, verbose=-1).fit(Xs[tr], y_tr)
                    aucs["LGBM"].append(float(roc_auc_score(y_te, lgb.predict_proba(Xs[te])[:, 1])))
                    mlp_r = MLPClassifier((128, 64), max_iter=300, early_stopping=True, random_state=0).fit(Xs[tr], y_tr)
                    aucs["MLP"].append(float(roc_auc_score(y_te, mlp_r.predict_proba(Xs[te])[:, 1])))

                best_cl = np.maximum(np.maximum(aucs["RBF"], aucs["LGBM"]), aucs["MLP"])
                deltas = np.array(aucs["PQK12"]) - best_cl
                pos = int(np.sum(deltas > 0))
                p_raw = sign_p(pos, len(deltas))
                cid = f"{kind}/s{dseed}/PQK12"
                pvals.append((cid, p_raw))
                results[cid] = {
                    "target": kind,
                    "seed": dseed,
                    "q_auc": float(np.mean(aucs["PQK12"])),
                    "best_cl_auc": float(np.mean(best_cl)),
                    "cl_breakdown": {k: float(np.mean(v)) for k, v in aucs.items()},
                    "delta": float(np.mean(deltas)),
                    "pos_folds": pos,
                    "n_folds": len(deltas),
                    "p_raw": float(p_raw),
                }
                print(
                    f"  {kind:13s} s={dseed} | RBF={np.mean(aucs['RBF']):.3f} LGBM={np.mean(aucs['LGBM']):.3f} "
                    f"MLP={np.mean(aucs['MLP']):.3f} | PQK12={np.mean(aucs['PQK12']):.3f} "
                    f"delta={np.mean(deltas):+.3f} ({pos}/5)",
                    flush=True,
                )

    for cid, p in holm(pvals).items():
        results[cid]["p_holm"] = float(p)
    return results


def main() -> int:
    selfcheck()
    t0 = time.time()
    part_a = run_part_a_activity_cliffs()
    part_b = run_part_b_qrc_and_oos_geo()

    surv_a = [k for k, v in part_a.items() if v["cliff_delta_vs_best_cl"] > 0 and v["p_holm"] < 0.05]
    surv_b = [k for k, v in part_b.items() if v["delta"] > 0 and v["p_holm"] < 0.05]
    print(f"\nDone in {time.time() - t0:.1f}s | Cliff Holm survivors: {len(surv_a)} | QRC/Geo Holm survivors: {len(surv_b)}")

    OUT.write_text(json.dumps({
        "part_a_activity_cliffs": part_a,
        "part_b_qrc_and_oos_geo": part_b,
        "cliff_survivors": surv_a,
        "qrc_geo_survivors": surv_b,
    }, indent=2), encoding="utf-8")
    print(f"wrote {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
