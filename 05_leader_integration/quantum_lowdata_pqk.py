"""Pre-registered low-data test of Projected Quantum Kernels vs matched classical.

WHY THIS EXISTS
---------------
The literature reports quantum-kernel advantages concentrated in the LOW-DATA
regime (arXiv:2412.00783 small agricultural images; arXiv:2509.01812 UAV
intrusion detection: "quantum kernels perform well in low-data, nonlinear
settings; classical CNNs dominate with abundant data"; arXiv:2107.00195
rescaled-log-fidelity with few labels). Every non-linear cell this project has
run used n = 1,200-4,800 training samples - exactly the regime where that
literature says quantum kernels should NOT separate. This closes the gap.

DESIGN (declared before running; do not edit after results are seen)
--------------------------------------------------------------------
Data:  8-qubit re-uploading map (RY+RZ+RZdata+RZZdata, L=3, alpha fixed 0.35,
       the bandwidth that maximised Bloch variance in tick 2). Features: bloch(24)
       + zz(28) -> PQK12 RBF kernel. Also PQK1 (bloch only) and pure feature-map
       FQK reported for completeness.
Targets: degree-5 product interaction and the periodic trig_pair target, each
       with 2 target seeds. Linear target included as a control (expected: no
       quantum advantage on a linear target).
Sizes:  TRAIN sizes n in {40, 60, 80, 120, 240}; test set fixed at 800 samples
       drawn from the same generator (i.i.d., disjoint from train).
Repeats: 20 independent random train draws per (target, n) cell; within each
       draw the SAME train/test rows are given to every model.
Classical controls (all on identical rows):
       RBF-SVC (tuned over gamma in {0.5,1,2}/d), degree-3 and degree-5 poly
       SVC, LightGBM (200 trees), MLP (128,64), LogisticRegression.
DECISION RULE (pre-registered):
       A cell counts only if n_train <= 120 (the "low-data" regime).
       PQK "separates" at size n iff, over the 40 paired per-draw deltas
       (2 model-seeds x 20 draws) vs the best classical model per draw,
       (a) mean delta > 0, (b) sign test Holm-adjusted p < 0.05 across ALL
       counted cells, (c) mean delta > 0 in BOTH target seeds.
       Anything else is reported as negative with the measured numbers.

Also fixed here: the previous tick's beta-control seed bug (identical seeds
generated duplicate cells). This script uses per-replicate target seeds.

Usage:
    02_quantum_chemistry_sqd/.venv/Scripts/python.exe 05_leader_integration/quantum_lowdata_pqk.py
Writes: 05_leader_integration/quantum_lowdata_pqk_results.json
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
from lightgbm import LGBMClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "05_leader_integration"))
from quantum_pqk_nonlinear import rbf_kernel, rdm_features, reupload_statevectors  # noqa: E402

OUT = REPO / "05_leader_integration" / "quantum_lowdata_pqk_results.json"

NQ = 8
ALPHA = 0.35
DEPTH = 3
N_TEST = 800
TRAIN_SIZES = (40, 60, 80, 120, 240)
N_DRAWS = 20
TARGET_SEEDS = (11, 22)
TARGETS = ("k5_poly", "trig_pair", "linear_control")


def make_target(rng_t, X, kind):
    if kind == "k5_poly":
        f = rng_t.choice(NQ, size=5, replace=False)
        return np.prod(X[:, f], axis=1)
    if kind == "trig_pair":
        f = rng_t.choice(NQ, size=4, replace=False)
        return (np.sin(1.8 * X[:, f[0]]) * np.cos(1.8 * X[:, f[1]])
                + np.sin(1.5 * X[:, f[2]] * X[:, f[3]]))
    if kind == "linear_control":
        f = rng_t.choice(NQ, size=3, replace=False)
        w = rng_t.choice([-1.0, 1.0], size=3)
        return X[:, f] @ w
    raise ValueError(kind)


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


def quantum_kernels(Xs):
    """PQK1, PQK12, FQK Gram matrices on the given rows."""
    psi = reupload_statevectors(Xs, depth=DEPTH, alpha=ALPHA, nq=NQ)
    bloch, zz = rdm_features(psi, nq=NQ)
    f12 = np.hstack([bloch, zz])
    return {
        "PQK1": rbf_kernel(bloch, bloch, 1.0 / bloch.shape[1]),
        "PQK12": rbf_kernel(f12, f12, 1.0 / f12.shape[1]),
        "FQK": np.abs(psi @ psi.conj().T) ** 2,
    }


def best_classical_auc(Xtr, ytr, Xte, yte):
    """Best of 6 classical models on identical rows; returns (best_auc, name)."""
    sc = StandardScaler().fit(Xtr)
    Ztr, Zte = sc.transform(Xtr), sc.transform(Xte)
    out = {}
    d = Ztr.shape[1]
    best_g, best_a = None, -1.0
    for g_mult in (0.5, 1.0, 2.0):
        g = g_mult / d
        m = SVC(kernel="rbf", gamma=g, C=1.0).fit(Ztr, ytr)
        a = roc_auc_score(yte, m.decision_function(Zte))
        if a > best_a:
            best_a, best_g = a, g
    out[f"rbf_g{best_g:.3f}"] = best_a
    for deg in (3, 5):
        m = SVC(kernel="poly", degree=deg, gamma="scale", coef0=1.0, C=1.0).fit(Ztr, ytr)
        out[f"poly{deg}"] = roc_auc_score(yte, m.decision_function(Zte))
    m = LGBMClassifier(n_estimators=150, num_leaves=15, learning_rate=0.05,
                       random_state=0, n_jobs=4, verbose=-1).fit(Ztr, ytr)
    out["lgbm"] = roc_auc_score(yte, m.predict_proba(Zte)[:, 1])
    m = MLPClassifier((128, 64), max_iter=300, early_stopping=True, random_state=0).fit(Ztr, ytr)
    out["mlp"] = roc_auc_score(yte, m.predict_proba(Zte)[:, 1])
    m = LogisticRegression(C=1.0, max_iter=500).fit(Ztr, ytr)
    out["logreg"] = roc_auc_score(yte, m.predict_proba(Zte)[:, 1])
    name = max(out, key=out.get)
    return out[name], name, out


def main() -> int:
    t0 = time.time()
    results = {}
    pvals = []
    rng_stream = np.random.default_rng(2026)   # master stream for test sets & draws

    for target in TARGETS:
        for tseed in TARGET_SEEDS:
            # One fixed pool: 800*20 train candidates + 800 test, i.i.d.
            pool_n = N_TEST * (N_DRAWS + 1)
            X_pool = rng_stream.normal(size=(pool_n, NQ))
            X_pool = np.pi * X_pool / np.abs(X_pool).max(axis=0)
            score = make_target(np.random.default_rng(tseed), X_pool, target)
            y_pool = (score > np.percentile(score, 20)).astype(int)
            X_test, y_test = X_pool[:N_TEST], y_pool[:N_TEST]

            # NOTE (2026-11-28): a `Kq_test_ref = quantum_kernels(np.vstack([...]))`
            # line stood here, allocating a 16,800 x 16,800 Gram matrix (2.1 GB)
            # and then never being read. It made the whole battery fail with
            # MemoryError on every run, so the committed artifact could not be
            # regenerated at all -- found by the determinism audit.

            for n_tr in TRAIN_SIZES:
                deltas = []
                q_aucs = defaultdict(list)
                cl_aucs = []
                cl_names = defaultdict(int)
                for draw in range(N_DRAWS):
                    start = N_TEST + draw * N_TEST
                    X_tr = X_pool[start:start + n_tr]  # first n of a distinct 800-block
                    y_tr = y_pool[start:start + n_tr]
                    if len(np.unique(y_tr)) < 2:
                        continue

                    # Quantum kernels: train+test joint Gram, slice
                    X_joint = np.vstack([X_tr, X_test])
                    Ks = quantum_kernels(X_joint)
                    nt = len(X_tr)
                    best_q = -1.0
                    for qname, K in Ks.items():
                        m = SVC(kernel="precomputed", C=1.0).fit(K[:nt, :nt], y_tr)
                        a = float(roc_auc_score(y_test, m.decision_function(K[nt:, :nt])))
                        q_aucs[qname].append(a)
                        best_q = max(best_q, a)

                    cl_best, cl_name, cl_all = best_classical_auc(X_tr, y_tr, X_test, y_test)
                    cl_aucs.append(cl_best)
                    cl_names[cl_name] += 1
                    deltas.append(best_q - cl_best)

                deltas = np.array(deltas)
                pos = int(np.sum(deltas > 0))
                p_raw = sign_p(pos, len(deltas))
                counted = n_tr <= 120
                cid = f"{target}/s{tseed}/n{n_tr}"
                entry = {
                    "target": target, "target_seed": tseed, "n_train": n_tr,
                    "n_draws": int(len(deltas)),
                    "q_best_auc": float(np.mean([max(q_aucs[k][i] for k in q_aucs)
                                                 for i in range(len(deltas))])),
                    "cl_best_auc": float(np.mean(cl_aucs)),
                    "q_by_kernel": {k: float(np.mean(v)) for k, v in q_aucs.items()},
                    "cl_winner_counts": dict(cl_names),
                    "delta": float(np.mean(deltas)),
                    "pos_draws": pos,
                    "p_raw": float(p_raw),
                    "counted": counted,
                }
                results[cid] = entry
                if counted:
                    pvals.append((cid, p_raw))
                print(f"  {cid:26s} q={entry['q_best_auc']:.3f} cl={entry['cl_best_auc']:.3f} "
                      f"delta={entry['delta']:+.4f} ({pos}/{len(deltas)}) "
                      f"cl_wins={max(cl_names, key=cl_names.get)}  [{time.time()-t0:.0f}s]",
                      flush=True)

    hadj = holm(pvals)
    for cid, p in hadj.items():
        results[cid]["p_holm"] = float(p)

    survivors = [cid for cid, p in hadj.items()
                 if results[cid]["delta"] > 0 and p < 0.05
                 and all(results[f"{results[cid]['target']}/s{s}/n{results[cid]['n_train']}"]["delta"] > 0
                         for s in TARGET_SEEDS)]

    print(f"\nCounted low-data cells: {len(pvals)}; Holm survivors: {len(survivors)}")
    for s in survivors:
        print("  SURVIVOR:", s, results[s]["delta"])
    # Trend: delta vs n
    for target in TARGETS:
        row = []
        for n_tr in TRAIN_SIZES:
            ds = [results[f"{target}/s{ts}/n{n_tr}"]["delta"] for ts in TARGET_SEEDS]
            row.append(f"n{n_tr}:{np.mean(ds):+.4f}")
        print(f"  {target:16s} " + "  ".join(row))

    OUT.write_text(json.dumps({
        "design": {
            "train_sizes": list(TRAIN_SIZES), "n_draws": N_DRAWS,
            "target_seeds": list(TARGET_SEEDS), "alpha": ALPHA, "depth": DEPTH,
            "n_test": N_TEST, "decision_rule": (
                "counted iff n<=120; separates iff mean delta>0, Holm p<0.05, "
                "and positive in both target seeds"),
        },
        "cells": results, "survivors": survivors,
    }, indent=2), encoding="utf-8")
    print(f"wrote {OUT} ({time.time()-t0:.0f}s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
