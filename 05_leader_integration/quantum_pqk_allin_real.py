"""All-in non-linear Phase 2: non-oracle baselines (RBF, Poly, LightGBM, MLP),
Huang geometric difference g_CQ, and real ADMET Morgan+PQK multiple-kernel learning.

WHY THIS EXISTS
---------------
`quantum_pqk_nonlinear.py` showed that Projected Quantum Kernels (PQK12) with
bandwidth scaling (alpha=0.35) lift k5_poly AUC from 0.612 (untuned IQP) to 0.792,
beating global FQK on 5/6 cells, while still trailing an oracle `rbf_support`
baseline that knew which features mattered.

This script runs the two decisive follow-ups suggested by the 2026 literature
(arXiv:2611.27486, 2610.31260, 2607.11701 Q^2SAR, 2606.21213 QBioFusion-QSAR):

  Part A (Non-oracle non-linear regime, n=2400, 8 qubits):
    Compare PQK1, PQK12, and FQK against REAL (non-oracle) classical learners:
    tuned RBF, Poly (d=3,5,8), LightGBM, and a 2-layer MLP -- on k5_poly,
    k6_poly, trig_pair, AND a Huang geometric-difference target (top eigenvector
    of K_PQK^{1/2} (K_RBF + lam I)^{-1} K_PQK^{1/2}).

  Part B (Real ADMET QMKL, 5-repeat x 5-fold Bemis-Murcko scaffold CV):
    Test Morgan/Tanimoto + PQK12 MKL vs Morgan/Tanimoto + matched classical RBF
    MKL (with fold-local StandardScaler + PCA(8), zero leakage) and LightGBM
    across small-to-medium ADMET binary endpoints where Q^2SAR / QBioFusion-QSAR
    expect activity-cliff gains.

Usage:
    02_quantum_chemistry_sqd/.venv/Scripts/python.exe 05_leader_integration/quantum_pqk_allin_real.py
Writes: 05_leader_integration/quantum_pqk_allin_real_results.json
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
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "05_leader_integration"))
sys.path.insert(0, str(REPO / "01_data_baselines" / "tdc_export"))

import export_tdc  # noqa: E402
from quantum_pqk_nonlinear import (  # noqa: E402
    poly_kernel,
    rbf_kernel,
    rdm_features,
    reupload_statevectors,
    selfcheck,
)

OUT = REPO / "05_leader_integration" / "quantum_pqk_allin_real_results.json"


def sign_p(pos: int, n: int) -> float:
    return sum(comb(n, k) for k in range(pos, n + 1)) / (2 ** n)


def holm(pairs: list[tuple[str, float]]) -> dict[str, float]:
    o = sorted(pairs, key=lambda x: x[1])
    m, out, prev = len(o), {}, 0.0
    for i, (k, p) in enumerate(o, 1):
        adj = max(prev, min(1.0, (m - i + 1) * p))
        prev = adj
        out[k] = adj
    return out


def tanimoto_kernel(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    A = A.astype(np.float32)
    B = B.astype(np.float32)
    ab = A @ B.T
    aa = np.sum(A, axis=1, keepdims=True)
    bb = np.sum(B, axis=1, keepdims=True).T
    denom = aa + bb - ab
    return np.where(denom > 0, ab / np.maximum(denom, 1e-9), 0.0).astype(np.float64)


def geometric_difference(KQ: np.ndarray, KC: np.ndarray, lam: float = 0.05) -> tuple[float, np.ndarray]:
    """Huang et al. 2021 geometric difference g_CQ = sqrt(||K_Q^{1/2}(K_C+lam I)^{-1}K_Q^{1/2}||_inf)."""
    n = KQ.shape[0]
    evQ, UQ = np.linalg.eigh(0.5 * (KQ + KQ.T))
    evQ = np.maximum(evQ, 0.0)
    KQ_half = (UQ * np.sqrt(evQ)) @ UQ.T
    M = KQ_half @ np.linalg.solve(0.5 * (KC + KC.T) + lam * np.eye(n), KQ_half)
    evM, UM = np.linalg.eigh(0.5 * (M + M.T))
    g_cq = float(np.sqrt(max(evM[-1], 0.0)))
    v_top = UM[:, -1]
    return g_cq, v_top


def fold_kernel_aucs(K: np.ndarray, y: np.ndarray, seeds=(0, 1), n_folds=5) -> np.ndarray:
    aucs = []
    for cs in seeds:
        skf = StratifiedKFold(n_folds, shuffle=True, random_state=cs)
        for tr, te in skf.split(np.zeros(len(y)), y):
            m = SVC(kernel="precomputed", C=1.0).fit(K[np.ix_(tr, tr)], y[tr])
            aucs.append(roc_auc_score(y[te], m.decision_function(K[np.ix_(te, tr)])))
    return np.array(aucs, dtype=float)


def fold_tabular_aucs(X: np.ndarray, y: np.ndarray, model_kind: str, seeds=(0, 1), n_folds=5) -> np.ndarray:
    aucs = []
    for cs in seeds:
        skf = StratifiedKFold(n_folds, shuffle=True, random_state=cs)
        for tr, te in skf.split(X, y):
            sc = StandardScaler().fit(X[tr])
            Xtr, Xte = sc.transform(X[tr]), sc.transform(X[te])
            if model_kind == "lgbm":
                m = LGBMClassifier(
                    n_estimators=200, num_leaves=31, learning_rate=0.05,
                    random_state=cs, n_jobs=4, verbose=-1,
                ).fit(Xtr, y[tr])
                p = m.predict_proba(Xte)[:, 1]
            elif model_kind == "mlp":
                m = MLPClassifier(
                    hidden_layer_sizes=(128, 64), max_iter=300,
                    early_stopping=True, random_state=cs,
                ).fit(Xtr, y[tr])
                p = m.predict_proba(Xte)[:, 1]
            else:
                raise ValueError(model_kind)
            aucs.append(roc_auc_score(y[te], p))
    return np.array(aucs, dtype=float)


def run_part_a() -> dict:
    print("\n=== PART A: Non-oracle non-linear regime (n=2400, 8 qubits) ===", flush=True)
    n, nq = 2400, 8
    results = {}
    pvals = []

    for kind in ("k5_poly", "k6_poly", "trig_pair", "huang_geo"):
        for dseed in (11, 22):
            rng = np.random.default_rng(dseed + (int(hashlib.sha256(kind.encode()).hexdigest(), 16) % 1000))
            X = rng.normal(size=(n, nq))
            Xs = np.pi * X / np.abs(X).max(axis=0)

            # Precompute PQK12(L=3, alpha=0.4) and tuned RBF once for this X
            psi = reupload_statevectors(Xs, depth=3, alpha=0.40, nq=nq)
            bloch, zz_exp = rdm_features(psi, nq=nq)
            feat12 = np.hstack([bloch, zz_exp])
            K_pqk1 = rbf_kernel(bloch, bloch, gamma=1.0 / bloch.shape[1])
            K_pqk12 = rbf_kernel(feat12, feat12, gamma=1.0 / feat12.shape[1])
            K_fqk = np.abs(psi @ psi.conj().T) ** 2

            K_rbf_base = rbf_kernel(Xs, Xs, 1.0 / (2.0 * nq))
            K_rbf_tight = rbf_kernel(Xs, Xs, 2.0 / nq)
            K_rbf_wide = rbf_kernel(Xs, Xs, 0.25 / nq)

            g_cq, v_top = geometric_difference(K_pqk12, K_rbf_base, lam=0.05)

            trng = np.random.default_rng(99 + dseed)
            if kind == "k5_poly":
                f = trng.choice(nq, size=5, replace=False)
                score = np.prod(X[:, f], axis=1)
            elif kind == "k6_poly":
                f = trng.choice(nq, size=6, replace=False)
                score = np.prod(X[:, f], axis=1)
            elif kind == "trig_pair":
                f = trng.choice(nq, size=4, replace=False)
                score = np.sin(1.8 * X[:, f[0]]) * np.cos(1.8 * X[:, f[1]]) + np.sin(
                    1.5 * X[:, f[2]] * X[:, f[3]]
                )
            else:  # huang_geo engineered separation target
                score = v_top
            y = (score > np.percentile(score, 20 if kind != "huang_geo" else 50)).astype(int)

            cl = {
                "rbf_base": fold_kernel_aucs(K_rbf_base, y),
                "rbf_tight": fold_kernel_aucs(K_rbf_tight, y),
                "rbf_wide": fold_kernel_aucs(K_rbf_wide, y),
                "poly_d3": fold_kernel_aucs(poly_kernel(Xs, Xs, 3), y),
                "poly_d6": fold_kernel_aucs(poly_kernel(Xs, Xs, 6), y),
                "lgbm": fold_tabular_aucs(Xs, y, "lgbm"),
                "mlp": fold_tabular_aucs(Xs, y, "mlp"),
            }
            best_cl_folds = np.max(np.vstack(list(cl.values())), axis=0)
            best_cl_name = max(cl, key=lambda k: float(np.mean(cl[k])))

            q_models = {"FQK": K_fqk, "PQK1": K_pqk1, "PQK12": K_pqk12}
            for qname, Kq in q_models.items():
                qf = fold_kernel_aucs(Kq, y)
                deltas = qf - best_cl_folds
                pos = int(np.sum(deltas > 0))
                p_raw = sign_p(pos, len(deltas))
                cid = f"{kind}/s{dseed}/{qname}"
                pvals.append((cid, p_raw))
                results[cid] = {
                    "target": kind,
                    "seed": dseed,
                    "kernel": qname,
                    "g_cq_vs_rbf": g_cq,
                    "q_auc": float(np.mean(qf)),
                    "best_cl_auc": float(np.mean(best_cl_folds)),
                    "best_cl_name": best_cl_name,
                    "cl_breakdown": {k: float(np.mean(v)) for k, v in cl.items()},
                    "delta": float(np.mean(deltas)),
                    "pos_folds": pos,
                    "n_folds": len(deltas),
                    "p_raw": float(p_raw),
                }

            sub = [results[f"{kind}/s{dseed}/{q}"] for q in ("FQK", "PQK1", "PQK12")]
            best_q = max(sub, key=lambda x: x["delta"])
            print(
                f"  {kind:10s} s={dseed} g_CQ={g_cq:5.2f} | cl={best_q['best_cl_auc']:.3f} ({best_q['best_cl_name']:9s}) | "
                f"PQK12={results[f'{kind}/s{dseed}/PQK12']['q_auc']:.3f} | "
                f"best_q={best_q['kernel']} delta={best_q['delta']:+.3f} ({best_q['pos_folds']}/10)",
                flush=True,
            )

    for cid, p in holm(pvals).items():
        results[cid]["p_holm"] = float(p)
    return results


def run_part_b() -> dict:
    print("\n=== PART B: Real ADMET Morgan+PQK QMKL (5 repeats x 5 folds scaffold CV) ===", flush=True)
    split_dir = REPO / "01_data_baselines" / "artifacts_full"
    c = np.load(split_dir / "classical_features.npz", allow_pickle=False)
    master = pd.read_csv(split_dir / "molecules_master.csv")
    id2s = dict(zip(master.mol_id.astype(str), master.canonical_smiles.astype(str)))
    s2row = {id2s[m]: i for i, m in enumerate(c["mol_ids"].astype(str)) if m in id2s}
    morgan = c["morgan_fp"]
    rdk = c["rdkit_desc"]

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

    results = {}
    pvals = []
    nq = 8

    for task in tasks:
        cand = split_dir / f"task_{task}_seed1.csv"
        if not cand.is_file():
            continue
        df = pd.read_csv(cand).drop_duplicates("canonical_smiles", keep="first").reset_index(drop=True)
        keep = [i for i, s in enumerate(df["canonical_smiles"].astype(str)) if s in s2row]
        df = df.iloc[keep].reset_index(drop=True)
        rows = np.array([s2row[s] for s in df["canonical_smiles"].astype(str)])
        y = df["y"].to_numpy().astype(int)
        Xm = morgan[rows]
        Xr = np.nan_to_num(rdk[rows].astype(np.float64), nan=0.0, posinf=0.0, neginf=0.0)
        K_mor = tanimoto_kernel(Xm, Xm)

        # Group indices by Bemis-Murcko scaffold
        scaffs = defaultdict(list)
        for idx, smi in enumerate(df["canonical_smiles"].astype(str)):
            scaffs[export_tdc.compute_murcko_scaffold(smi)].append(idx)
        scaf_groups = list(scaffs.values())

        aucs_mor, aucs_mkl_rbf, aucs_mkl_pqk, aucs_lgbm = [], [], [], []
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

                # Fold-local scaling + PCA(8) -> zero leakage!
                sc = StandardScaler().fit(Xr[tr])
                Ztr = np.clip(sc.transform(Xr[tr]), -6.0, 6.0)
                Zte = np.clip(sc.transform(Xr[te]), -6.0, 6.0)
                pca = PCA(n_components=nq, random_state=rep).fit(Ztr)
                Ptr, Pte = pca.transform(Ztr), pca.transform(Zte)
                # Scale PCA coords to [-pi, pi] using train max only
                mx = np.maximum(np.abs(Ptr).max(axis=0), 1e-6)
                Xs_all = np.zeros((len(y), nq))
                Xs_all[tr] = np.pi * np.clip(Ptr / mx, -1.0, 1.0)
                Xs_all[te] = np.pi * np.clip(Pte / mx, -1.0, 1.0)

                # Classical RBF on PC8 (fold-local)
                K_rbf_all = rbf_kernel(Xs_all, Xs_all, gamma=1.0 / (2.0 * nq))

                # Non-commuting re-uploading PQK12 on PC8 (L=2, alpha=0.35)
                psi_all = reupload_statevectors(Xs_all, depth=2, alpha=0.35, nq=nq)
                bl, zz = rdm_features(psi_all, nq=nq)
                f12 = np.hstack([bl, zz])
                K_pqk_all = rbf_kernel(f12, f12, gamma=1.0 / f12.shape[1])

                K_mkl_c = 0.7 * K_mor + 0.3 * K_rbf_all
                K_mkl_q = 0.7 * K_mor + 0.3 * K_pqk_all

                for arr, K_use in (
                    (aucs_mor, K_mor),
                    (aucs_mkl_rbf, K_mkl_c),
                    (aucs_mkl_pqk, K_mkl_q),
                ):
                    m = SVC(kernel="precomputed", C=1.0).fit(K_use[np.ix_(tr, tr)], y[tr])
                    arr.append(float(roc_auc_score(y[te], m.decision_function(K_use[np.ix_(te, tr)]))))

                X_lgb_tr = np.hstack([Xm[tr].astype(np.float32), Ztr.astype(np.float32)])
                X_lgb_te = np.hstack([Xm[te].astype(np.float32), Zte.astype(np.float32)])
                lgb = LGBMClassifier(
                    n_estimators=200, num_leaves=31, learning_rate=0.05,
                    random_state=rep, n_jobs=4, verbose=-1,
                ).fit(X_lgb_tr, y[tr])
                aucs_lgbm.append(float(roc_auc_score(y[te], lgb.predict_proba(X_lgb_te)[:, 1])))

        a_mor = np.array(aucs_mor)
        a_rbf = np.array(aucs_mkl_rbf)
        a_pqk = np.array(aucs_mkl_pqk)
        a_lgb = np.array(aucs_lgbm)
        cl_best = np.maximum(np.maximum(a_mor, a_rbf), a_lgb)
        deltas_vs_rbf = a_pqk - a_rbf
        deltas_vs_all = a_pqk - cl_best

        pos_rbf = int(np.sum(deltas_vs_rbf > 0))
        pos_all = int(np.sum(deltas_vs_all > 0))
        p_raw = sign_p(pos_all, len(deltas_vs_all))
        pvals.append((task, p_raw))
        results[task] = {
            "n": int(len(y)),
            "n_folds": int(len(a_pqk)),
            "morgan_svc_auc": float(np.mean(a_mor)),
            "mkl_morgan_rbf_auc": float(np.mean(a_rbf)),
            "mkl_morgan_pqk12_auc": float(np.mean(a_pqk)),
            "lgbm_auc": float(np.mean(a_lgb)),
            "delta_vs_mkl_rbf": float(np.mean(deltas_vs_rbf)),
            "pos_vs_mkl_rbf": pos_rbf,
            "delta_vs_best_cl": float(np.mean(deltas_vs_all)),
            "pos_vs_best_cl": pos_all,
            "p_raw": float(p_raw),
        }
        print(
            f"  {task:32s} (n={len(y):4d}) | Mor={np.mean(a_mor):.3f} | MKL-RBF={np.mean(a_rbf):.3f} | "
            f"LGBM={np.mean(a_lgb):.3f} | MKL-PQK={np.mean(a_pqk):.3f} | "
            f"vs RBF={np.mean(deltas_vs_rbf):+.4f} ({pos_rbf}/{len(a_pqk)}), "
            f"vs all={np.mean(deltas_vs_all):+.4f} ({pos_all}/{len(a_pqk)})",
            flush=True,
        )

    for tid, p in holm(pvals).items():
        results[tid]["p_holm"] = float(p)
    return results


def main() -> int:
    selfcheck()
    t0 = time.time()
    part_a = run_part_a()
    part_b = run_part_b()

    surv_a = [k for k, v in part_a.items() if v["delta"] > 0 and v["p_holm"] < 0.05]
    surv_b = [k for k, v in part_b.items() if v["delta_vs_best_cl"] > 0 and v["p_holm"] < 0.05]
    print(f"\nDone in {time.time() - t0:.1f}s | Part A Holm survivors: {len(surv_a)} | Part B Holm survivors: {len(surv_b)}")

    OUT.write_text(json.dumps({
        "part_a_non_oracle_nonlinear": part_a,
        "part_b_admet_qmkl": part_b,
        "part_a_survivors": surv_a,
        "part_b_survivors": surv_b,
    }, indent=2), encoding="utf-8")
    print(f"wrote {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
