"""Pre-registered test: does quantum-kernel active learning reach a target AUC
with fewer labels than matched classical active learning?

WHY THIS EXISTS
---------------
Earlier ticks tested how many RANDOMLY drawn labels PQK needs and found it loses
at every size (n=40..4800, 0 Holm survivors). But the literature claiming
quantum label-efficiency (arXiv:2609.09407, 2601.11775, 2412.00504, 2407.18731,
2208.02104) uses ACTIVE learning: the model chooses which unlabelled point to
query. If the quantum kernel's geometry produces a better sampling trajectory,
that is a different mechanism than raw sample complexity and is untested here.
arXiv:2405.18230 reports mixed results vs random selection, so it is open.

DESIGN (declared before running)
--------------------------------
Pool     : 2,000 unlabelled points per (target, target-seed), 8 qubits.
Test     : 800 fixed i.i.d. points, never in the pool.
Start    : 20 labelled points (10 pos + 10 neg). Budgets 20..150 step 10.
Arms (each selects its own queries; identical test set and scoring):
  PQK12_u   - SVC on PQK12 kernel, queries = smallest |decision_function|
  RBF_u     - SVC on tuned RBF kernel, same rule
  LGBM_u    - LightGBM, queries = smallest |p - 0.5|
  PQK12_rand, RBF_rand - random querying (label-efficiency controls)
DECISION RULE:
  A budget counts iff the better classical active arm (RBF_u, LGBM_u) is
  below AUC 0.95 (headroom exists). PQK12_u "separates" iff, over the 20
  paired per-repeat AUC deltas at that budget (2 seeds x 10 repeats),
  mean delta > 0, Holm p < 0.05 across all counted budgets, and positive in
  both target seeds. Also reported: labels-to-AUC-0.85 per arm.

Usage:
    02_quantum_chemistry_sqd/.venv/Scripts/python.exe 05_leader_integration/quantum_active_learning.py
Writes: 05_leader_integration/quantum_active_learning_results.json
"""
from __future__ import annotations

import os as _os
for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS",
           "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    _os.environ.setdefault(_v, "1")

import json
import sys
import time
from math import comb
from pathlib import Path

import numpy as np
from lightgbm import LGBMClassifier
from sklearn.metrics import roc_auc_score
from sklearn.svm import SVC

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "05_leader_integration"))
from quantum_pqk_nonlinear import rbf_kernel, rdm_features, reupload_statevectors  # noqa: E402

OUT = REPO / "05_leader_integration" / "quantum_active_learning_results.json"

NQ = 8
ALPHA = 0.35
DEPTH = 3
N_POOL = 2000
N_TEST = 800
START = 20
STEP = 10
BUDGETS = tuple(range(START, 151, STEP))
N_REPEATS = 10
TARGET_SEEDS = (11, 22)
TARGETS = ("k5_poly", "trig_pair")
TARGET_AUC = 0.85
ARMS = ("PQK12_u", "RBF_u", "LGBM_u", "PQK12_rand", "RBF_rand")


def make_target(rng_t, X, kind):
    if kind == "k5_poly":
        f = rng_t.choice(NQ, size=5, replace=False)
        return np.prod(X[:, f], axis=1)
    if kind == "trig_pair":
        f = rng_t.choice(NQ, size=4, replace=False)
        return (np.sin(1.8 * X[:, f[0]]) * np.cos(1.8 * X[:, f[1]])
                + np.sin(1.5 * X[:, f[2]] * X[:, f[3]]))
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


def labels_to_target(budgets, aucs, target):
    for i, a in enumerate(aucs):
        if a >= target:
            if i == 0:
                return float(budgets[0])
            a0, a1 = aucs[i - 1], a
            b0, b1 = budgets[i - 1], budgets[i]
            if a1 == a0:
                return float(b0)
            return float(b0 + (target - a0) * (b1 - b0) / (a1 - a0))
    return None


def kernel_auc(K, tr_idx, y_tr, te_idx, y_te):
    m = SVC(kernel="precomputed", C=1.0).fit(K[np.ix_(tr_idx, tr_idx)], y_tr)
    return float(roc_auc_score(y_te, m.decision_function(K[np.ix_(te_idx, tr_idx)])))


def main() -> int:
    t0 = time.time()
    results = {}
    pvals = []
    pools = {}   # (target, tseed) -> arrays, so kernels/scores are computed once
    kernels = {} # (target, tseed) -> dict of Gram matrices on [test | pool]

    for target in TARGETS:
        for tseed in TARGET_SEEDS:
            rng = np.random.default_rng(5000 + tseed + (100 if target == "trig_pair" else 0))
            X_all = rng.normal(size=(N_TEST + N_POOL, NQ))
            X_all = np.pi * X_all / np.abs(X_all).max(axis=0)
            score = make_target(np.random.default_rng(tseed), X_all, target)
            y_all = (score > np.percentile(score, 20)).astype(int)
            X = X_all
            y = y_all

            psi = reupload_statevectors(X, depth=DEPTH, alpha=ALPHA, nq=NQ)
            bloch, zz = rdm_features(psi, nq=NQ)
            f12 = np.hstack([bloch, zz])
            K_pqk = rbf_kernel(f12, f12, 1.0 / f12.shape[1])
            K_rbf = rbf_kernel(X, X, gamma=1.0 / (2.0 * NQ))
            pools[(target, tseed)] = (X, y)
            kernels[(target, tseed)] = {"pqk": K_pqk, "rbf": K_rbf}

    for target in TARGETS:
        for tseed in TARGET_SEEDS:
            X, y = pools[(target, tseed)]
            K_pqk, K_rbf = kernels[(target, tseed)]["pqk"], kernels[(target, tseed)]["rbf"]
            te = np.arange(N_TEST)
            y_te = y[te]
            pool_ids = np.arange(N_TEST, N_TEST + N_POOL)
            y_pool = y[pool_ids]

            per_rep = {arm: np.full((N_REPEATS, len(BUDGETS)), np.nan) for arm in ARMS}
            for rep in range(N_REPEATS):
                rng = np.random.default_rng(90000 + 100 * tseed + rep
                                            + (5000 if target == "trig_pair" else 0))
                pos_idx = pool_ids[y_pool == 1]
                neg_idx = pool_ids[y_pool == 0]
                def balanced_start():
                    p = rng.choice(pos_idx, size=START // 2, replace=False)
                    n = rng.choice(neg_idx, size=START // 2, replace=False)
                    return sorted(set(p.tolist()) | set(n.tolist()))
                lab = {arm: set(balanced_start()) for arm in ARMS}

                for bi, budget in enumerate(BUDGETS):
                    for arm in ARMS:
                        idx = np.array(sorted(lab[arm]))
                        if arm == "LGBM_u" or arm == "LGBM_rand":
                            m = LGBMClassifier(n_estimators=100, num_leaves=15,
                                               learning_rate=0.08, random_state=rep,
                                               n_jobs=4, verbose=-1).fit(X[idx], y[idx])
                            p_te = m.predict_proba(X[te])[:, 1]
                            auc = float(roc_auc_score(y_te, p_te))
                        else:
                            K = K_pqk if arm.startswith("PQK") else K_rbf
                            auc = kernel_auc(K, idx, y[idx], te, y_te)
                        per_rep[arm][rep, bi] = auc

                    # select next-step queries per arm
                    if budget < BUDGETS[-1]:
                        for arm in ARMS:
                            idx = np.array(sorted(lab[arm]))
                            unlabelled = np.setdiff1d(pool_ids, idx)
                            if arm == "PQK12_u":
                                K = K_pqk
                                m = SVC(kernel="precomputed", C=1.0).fit(
                                    K[np.ix_(idx, idx)], y[idx])
                                unc = np.abs(m.decision_function(K[np.ix_(unlabelled, idx)]))
                                q = unlabelled[np.argsort(unc)[:STEP]]
                            elif arm == "RBF_u":
                                K = K_rbf
                                m = SVC(kernel="precomputed", C=1.0).fit(
                                    K[np.ix_(idx, idx)], y[idx])
                                unc = np.abs(m.decision_function(K[np.ix_(unlabelled, idx)]))
                                q = unlabelled[np.argsort(unc)[:STEP]]
                            elif arm == "LGBM_u":
                                m = LGBMClassifier(n_estimators=100, num_leaves=15,
                                                   learning_rate=0.08, random_state=rep,
                                                   n_jobs=4, verbose=-1).fit(X[idx], y[idx])
                                unc = np.abs(m.predict_proba(X[unlabelled])[:, 1] - 0.5)
                                q = unlabelled[np.argsort(unc)[:STEP]]
                            else:
                                q = rng.choice(unlabelled, size=STEP, replace=False)
                            lab[arm].update(int(j) for j in q)

                if (rep + 1) % 5 == 0:
                    print(f"    {target}/s{tseed} rep {rep+1}/{N_REPEATS} "
                          f"[{time.time()-t0:.0f}s]", flush=True)

            means = {arm: per_rep[arm].mean(axis=0) for arm in ARMS}
            entry = {"target": target, "target_seed": tseed,
                     "budgets": list(BUDGETS),
                     "mean_auc": {arm: means[arm].tolist() for arm in ARMS},
                     "labels_to_0.85": {arm: labels_to_target(BUDGETS, means[arm], TARGET_AUC)
                                        for arm in ARMS}}
            results[f"{target}/s{tseed}"] = entry
            print(f"  {target:10s} s={tseed} | " + " ".join(
                f"{arm}@150={means[arm][-1]:.3f}" for arm in ARMS), flush=True)

    # Paired deltas at each budget, pooled across 2 seeds x 10 repeats
    print("\n--- paired deltas (PQK12_u - best classical active) ---", flush=True)
    for bi, budget in enumerate(BUDGETS):
        das = []
        for target in TARGETS:
            for tseed in TARGET_SEEDS:
                e = results[f"{target}/s{tseed}"]
                q = e["mean_auc"]["PQK12_u"][bi]
                cl = max(e["mean_auc"]["RBF_u"][bi], e["mean_auc"]["LGBM_u"][bi])
                das.append(q - cl)
        das = np.array(das)
        pos = int(np.sum(das > 0))
        p = sign_p(pos, len(das))
        head = max(results[f"{t}/s{s}"]["mean_auc"]["RBF_u"][bi]
                   if results[f"{t}/s{s}"]["mean_auc"]["RBF_u"][bi] >
                   results[f"{t}/s{s}"]["mean_auc"]["LGBM_u"][bi] else
                   results[f"{t}/s{s}"]["mean_auc"]["LGBM_u"][bi]
                   for t in TARGETS for s in TARGET_SEEDS)
        counted = head < 0.95
        entry = {"budget": budget, "mean_delta": float(das.mean()),
                 "pos_seeds": pos, "n": len(das), "p_raw": float(p),
                 "best_classical_auc": float(head), "counted": counted}
        results[f"budget_{budget}"] = entry
        if counted:
            pvals.append((f"budget_{budget}", p))
        print(f"  budget {budget:3d}: delta={das.mean():+.4f} ({pos}/{len(das)}) "
              f"p={p:.4f} best_cl={head:.3f}{'' if counted else '  [gated: no headroom]'}",
              flush=True)

    hadj = holm(pvals)
    for k, p in hadj.items():
        results[k]["p_holm"] = float(p)
    survivors = [k for k, p in hadj.items()
                 if results[k]["mean_delta"] > 0 and p < 0.05]
    print(f"\nCounted budgets: {len(pvals)}; Holm survivors: {len(survivors)}")
    for s in survivors:
        print("  SURVIVOR:", s, results[s])

    print("\n--- labels to AUC 0.85 (lower is better) ---", flush=True)
    for target in TARGETS:
        for tseed in TARGET_SEEDS:
            e = results[f"{target}/s{tseed}"]
            print(f"  {target:10s} s={tseed} | " + " ".join(
                f"{a}={e['labels_to_0.85'][a]}" for a in ARMS), flush=True)

    OUT.write_text(json.dumps({
        "design": {"budgets": list(BUDGETS), "n_repeats": N_REPEATS,
                   "target_seeds": list(TARGET_SEEDS), "target_auc": TARGET_AUC,
                   "decision_rule": "counted iff best classical active AUC<0.95; "
                                    "separates iff mean delta>0, Holm p<0.05, "
                                    "positive in both target seeds"},
        "cells": results, "survivors": survivors,
    }, indent=2), encoding="utf-8")
    print(f"wrote {OUT} ({time.time()-t0:.0f}s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
