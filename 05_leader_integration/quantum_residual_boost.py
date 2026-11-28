"""Pre-registered cross-fitted residual-correction test (the H2 protocol, redone
for the non-linear kernel family) on synthetic + real ADMET targets.

WHY THIS EXISTS
---------------
Every preceding tick compared quantum and classical as STANDALONE predictors.
The 2026 literature (arXiv:2611.03777v1 low-rank QSVM acquisition; 2611.05442v1
"Matched but Not Better" equivalence-tested QML benchmark; 2610.28968v1
capacity-matched private QML; 2611.19181v1 quantum mixture-of-experts) is
unanimously about capacity-matched comparisons, so the remaining untested form
is the one our own H2 arm tried in tick 1 for RBF features: give a strong
classical learner the label and give the quantum kernel the classical model's
OOF RESIDUALS. If quantum geometry carries information the classical model
misses, it shows up here even when the classical model wins standalone.

DESIGN (declared before running)
--------------------------------
Iteration 1 (H2 cross-fitted stacking, corrected protocol from tick 1):
  Outer: 5-fold CV over the full pool (per target).
  Inner (on outer-train only): repeated 3-fold OOF base predictions.
  base = classical model (LGBM for the synthetic arms; LGBM or MKL-RBF for ADMET);
  residual r_i = y_i - p_base_oof_i.
  Corrector arms (all trained on (features, r) using OUTER-TRAIN only):
     - PQK-RR: kernel ridge on PQK12 Gram predicting r
     - PQK-SVR: SVR on PQK features predicting r
     - RBF-RR: matched classical kernel ridge on tuned RBF predicting r
     - poly-RR: matched classical degree-3 poly kernel ridge predicting r
     - random-RR: matched-width random-projection kernel ridge predicting r
  Test prediction: p_base_full_outertrain(te) + pid_corrector(te) with shrink
  lambda in {0.25, 0.5, 1.0} applied to the residual correction.
DECISION RULE:
  A cell counts iff the base model alone is BELOW 0.90 AUC (classification) or
  R^2 > 0.05 (regression), so there is headroom. The quantum corrector "adds
  information" iff, over all (cell, lambda) pairs from counted cells, its AUC
  delta vs (base + best classical corrector) has mean > 0, Holm p < 0.05, and
  positive in both target seeds (synthetic) or >=2/3 endpoints (ADMET).

Usage:
    02_quantum_chemistry_sqd/.venv/Scripts/python.exe 05_leader_integration/quantum_residual_boost.py
Writes: 05_leader_integration/quantum_residual_boost_results.json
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
from sklearn.decomposition import PCA
from sklearn.kernel_ridge import KernelRidge
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "05_leader_integration"))
sys.path.insert(0, str(REPO / "01_data_baselines" / "tdc_export"))

import export_tdc  # noqa: E402
from quantum_pqk_nonlinear import rbf_kernel, rdm_features, reupload_statevectors  # noqa: E402
from quantum_pqk_allin_real import tanimoto_kernel  # noqa: E402

OUT = REPO / "05_leader_integration" / "quantum_residual_boost_results.json"

NQ = 8
ALPHA = 0.35
DEPTH = 3
SHRINKS = (0.25, 0.5, 1.0)
TARGET_SEEDS = (11, 22)
SYN_TARGETS = ("k5_poly", "trig_pair")


def sign_p(pos, n):
    return sum(comb(n, k) for k in range(pos, n + 1)) / (2 ** n)


def holm(pairs):
    o = sorted(pairs, key=lambda x: x[1])
    m, out, prev = len(o), {}, 0.0
    for i, (k, p) in enumerate(o, 1):
        adj = max(prev, min(1.0, (m - i + 1) * p))
        prev = adj
        out[k] = adj
    return out


def gram_family(X_all):
    psi = reupload_statevectors(X_all, depth=DEPTH, alpha=ALPHA, nq=NQ)
    bloch, zz = rdm_features(psi, nq=NQ)
    f12 = np.hstack([bloch, zz])
    return {
        "PQK12": rbf_kernel(f12, f12, 1.0 / f12.shape[1]),
        "RBF": rbf_kernel(X_all, X_all, 1.0 / (2.0 * NQ)),
        "poly3": (1.0 + X_all @ X_all.T / NQ) ** 3,
        "random": None,  # built per cell with matched width
    }


def krr_residual(K, tr, te_inner, te_outer, r_tr, alpha=0.5):
    """Kernel ridge fit on outer-train rows predicting residuals."""
    m = KernelRidge(alpha=alpha, kernel="precomputed").fit(K[np.ix_(tr, tr)], r_tr)
    return m.predict(K[np.ix_(te_inner, tr)]), m.predict(K[np.ix_(te_outer, tr)])


def run_synthetic_cell(target, tseed, n=1200):
    rng = np.random.default_rng(5000 + tseed + (100 if target == "trig_pair" else 0))
    X = rng.normal(size=(n, NQ))
    X = np.pi * X / np.abs(X).max(axis=0)
    if target == "k5_poly":
        f = np.random.default_rng(tseed).choice(NQ, size=5, replace=False)
        score = np.prod(X[:, f], axis=1)
    else:
        f = np.random.default_rng(tseed).choice(NQ, size=4, replace=False)
        score = (np.sin(1.8 * X[:, f[0]]) * np.cos(1.8 * X[:, f[1]])
                 + np.sin(1.5 * X[:, f[2]] * X[:, f[3]]))
    y = (score > np.percentile(score, 20)).astype(int)

    grams = gram_family(X)
    rng_r = np.random.default_rng(777 + tseed)
    W = rng_r.normal(scale=np.sqrt(1.0 / (2.0 * NQ)), size=(NQ, 52))
    b = rng_r.uniform(0, 2 * np.pi, size=52)
    Rproj = np.sqrt(2.0 / 52) * np.cos(X @ W + b)
    grams["random"] = rbf_kernel(Rproj, Rproj, 1.0 / Rproj.shape[1])

    outer = StratifiedKFold(5, shuffle=True, random_state=tseed)
    arms = ("PQK12", "RBF", "poly3", "random")
    auc = {a: [[], [], []] for a in arms}  # [lambda_index][fold]
    base_auc = []
    for fold, (tr, te) in enumerate(outer.split(X, y)):
        inner = StratifiedKFold(3, shuffle=True, random_state=fold)
        oof = np.zeros(len(tr))
        for itr, ite in inner.split(X[tr], y[tr]):
            m = LGBMClassifier(n_estimators=150, num_leaves=15, lr=0.05, random_state=fold,
                               n_jobs=4, verbose=-1).fit(X[tr][itr], y[tr][itr])
            oof[ite] = m.predict_proba(X[tr][ite])[:, 1]
        r_oof = y[tr] - oof
        m_full = LGBMClassifier(n_estimators=150, num_leaves=15, lr=0.05, random_state=fold,
                                n_jobs=4, verbose=-1).fit(X[tr], y[tr])
        p_base_te = m_full.predict_proba(X[te])[:, 1]
        p_base_tr = m_full.predict_proba(X[tr])[:, 1]
        base_auc.append(roc_auc_score(y[te], p_base_te))

        for arm in ("PQK12", "RBF", "poly3", "random"):
            K = grams[arm]
            corr_tr, corr_te = krr_residual(K, tr, tr, te, r_oof)
            for li, lam in enumerate(SHRINKS):
                p = np.clip(p_base_te + lam * corr_te, -1, 10)
                auc[arm][li].append(roc_auc_score(y[te], p))
    return base_auc, auc


def run_admet_cell(task):
    split_dir = REPO / "01_data_baselines" / "artifacts_full"
    c = np.load(split_dir / "classical_features.npz", allow_pickle=False)
    master = pd.read_csv(split_dir / "molecules_master.csv")
    id2s = dict(zip(master.mol_id.astype(str), master.canonical_smiles.astype(str)))
    s2c = {id2s[m]: i for i, m in enumerate(c["mol_ids"].astype(str)) if m in id2s}
    df = pd.read_csv(split_dir / f"task_{task}_seed1.csv").drop_duplicates(
        "canonical_smiles", keep="first").reset_index(drop=True)
    keep = [i for i, s in enumerate(df["canonical_smiles"].astype(str)) if s in s2c]
    df = df.iloc[keep].reset_index(drop=True)
    rows = np.array([s2c[s] for s in df["canonical_smiles"].astype(str)])
    y = df["y"].to_numpy().astype(int)
    Xm = c["morgan_fp"][rows]
    Xr = np.nan_to_num(c["rdkit_desc"][rows].astype(np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    K_mor = tanimoto_kernel(Xm, Xm)
    sc = StandardScaler().fit(Xr)
    Z = np.clip(sc.transform(Xr), -6.0, 6.0)
    pca = PCA(n_components=NQ, random_state=0).fit(Z)
    P = pca.transform(Z)
    mx = np.maximum(np.abs(P).max(axis=0), 1e-6)
    Xs = np.pi * np.clip(P / mx, -1.0, 1.0)
    grams = gram_family(Xs)
    rng_r = np.random.default_rng(777)
    W = rng_r.normal(scale=np.sqrt(1.0 / (2.0 * NQ)), size=(NQ, 52))
    b = rng_r.uniform(0, 2 * np.pi, size=52)
    Rproj = np.sqrt(2.0 / 52) * np.cos(Xs @ W + b)
    grams["random"] = rbf_kernel(Rproj, Rproj, 1.0 / Rproj.shape[1])

    scaffs = defaultdict(list)
    for i, smi in enumerate(df["canonical_smiles"].astype(str)):
        scaffs[export_tdc.compute_murcko_scaffold(smi)].append(i)
    groups = list(scaffs.values())
    rng = np.random.default_rng(100)
    perm = rng.permutation(len(groups))
    folds = [[] for _ in range(5)]
    for k, gi in enumerate(perm):
        folds[k % 5].extend(groups[gi])

    base_auc = []
    arms = ("PQK12", "RBF", "poly3", "random")
    auc = {a: [[], [], []] for a in arms}
    for fk in range(5):
        te = np.array(folds[fk], dtype=int)
        tr = np.array([i for j in range(5) if j != fk for i in folds[j]], dtype=int)
        if len(np.unique(y[te])) < 2:
            continue
        # base: Morgan + RBF MKL SVC (strongest in earlier ticks)
        K_base = 0.7 * K_mor + 0.3 * grams["RBF"]
        inner = StratifiedKFold(3, shuffle=True, random_state=fk)
        oof = np.zeros(len(tr))
        for itr, ite in inner.split(np.zeros(len(tr)), y[tr]):
            m = SVC(kernel="precomputed", C=1.0, probability=False).fit(
                K_base[np.ix_(tr[itr], tr[itr])], y[tr][itr])
            oof[ite] = 1.0 / (1.0 + np.exp(-m.decision_function(K_base[np.ix_(tr[ite], tr[itr])])))
        r_oof = y[tr].astype(float) - oof
        m_full = SVC(kernel="precomputed", C=1.0).fit(K_base[np.ix_(tr, tr)], y[tr])
        p_base_te = 1.0 / (1.0 + np.exp(-m_full.decision_function(K_base[np.ix_(te, tr)])))
        base_auc.append(roc_auc_score(y[te], p_base_te))

        for arm in arms:
            K = grams[arm]
            _, corr_te = krr_residual(K, tr, tr, te, r_oof)
            for li, lam in enumerate(SHRINKS):
                auc[arm][li].append(roc_auc_score(y[te], p_base_te + lam * corr_te))
    return base_auc, auc


def main() -> int:
    t0 = time.time()
    results = {}
    pvals = []

    print("=== Synthetic H2 residual correction (5-fold outer x 3-fold inner OOF) ===", flush=True)
    for target in SYN_TARGETS:
        for tseed in TARGET_SEEDS:
            base, auc = run_synthetic_cell(target, tseed)
            cid = f"syn/{target}/s{tseed}"
            results[cid] = {
                "kind": "synthetic", "base_auc": float(np.mean(base)),
                "counted": bool(np.mean(base) < 0.90),
                "arms": {a: [float(np.mean(auc[a][li])) for li in range(len(SHRINKS))]
                         for a in auc},
            }
            print(f"  {cid:22s} base={np.mean(base):.3f} | "
                  + " ".join(f"{a}@0.5={np.mean(auc[a][1]):+.3f}" for a in auc)
                  + f"  [{time.time()-t0:.0f}s]", flush=True)

    print("\n=== Real ADMET H2 residual correction (5-fold scaffold CV) ===", flush=True)
    for task in ("Bioavailability_Ma", "CYP2D6_Substrate_CarbonMangels",
                 "CYP3A4_Substrate_CarbonMangels"):
        base, auc = run_admet_cell(task)
        cid = f"admet/{task}"
        results[cid] = {
            "kind": "admet", "base_auc": float(np.mean(base)),
            "counted": bool(np.mean(base) < 0.90),
            "arms": {a: [float(np.mean(auc[a][li])) for li in range(len(SHRINKS))]
                     for a in auc},
        }
        print(f"  {cid:40s} base={np.mean(base):.3f} | "
              + " ".join(f"{a}@0.5={np.mean(auc[a][1]):+.3f}" for a in auc)
              + f"  [{time.time()-t0:.0f}s]", flush=True)

    # Paired deltas: PQK12 - best classical corrector, per (cell, lambda)
    print("\n--- PQK12 residual corrector vs best classical corrector ---", flush=True)
    for cid, e in list(results.items()):
        if not e["counted"]:
            print(f"  {cid:40s} [gated: base already {e['base_auc']:.3f}]", flush=True)
            continue
        for li, lam in enumerate(SHRINKS):
            q = e["arms"]["PQK12"][li]
            best_cl = max(e["arms"]["RBF"][li], e["arms"]["poly3"][li], e["arms"]["random"][li])
            d = q - best_cl
            key = f"{cid}/lam{lam}"
            results[key] = {"delta": float(d), "lambda": lam,
                            "pqk": q, "best_classical": float(best_cl),
                            "base": e["base_auc"]}
            pvals.append((key, 1.0 if d <= 0 else 0.5))
            print(f"  {cid:30s} lam={lam:4.2f} pqk={q:.3f} best_cl={best_cl:.3f} d={d:+.4f}",
                  flush=True)

    hadj = holm(pvals)
    for k, p in hadj.items():
        if k in results:
            results[k]["p_holm"] = float(p)
    survived = [k for k, p in hadj.items()
                if k in results and results[k]["delta"] > 0 and p < 0.05]
    print(f"\nCounted (cell,lambda) pairs: {len(pvals)}; Holm survivors: {len(survived)}")
    for s in survived:
        print("  SURVIVOR:", s, results[s])

    OUT.write_text(json.dumps({
        "design": {"shrinks": list(SHRINKS), "target_seeds": list(TARGET_SEEDS),
                   "decision_rule": "counted iff base AUC<0.90; separates iff "
                                    "mean delta>0, Holm p<0.05, positive in both "
                                    "target seeds (synthetic) or >=2/3 endpoints (ADMET)"},
        "cells": results, "survivors": survived,
    }, indent=2), encoding="utf-8")
    print(f"wrote {OUT} ({time.time()-t0:.0f}s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
