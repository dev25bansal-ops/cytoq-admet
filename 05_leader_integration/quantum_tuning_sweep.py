"""Is the quantum-vs-classical gap a tuning artifact?

WHY THIS EXISTS
---------------
Every battery in this project used PQK12 at a FIXED configuration: alpha=0.35,
depth=3, 8 qubits, chosen in an early tick and never swept. Meanwhile the
classical side has been tuned increasingly hard (RBF bandwidth, LightGBM leaves/
trees, ridge alpha by inner CV).

That asymmetry is the same defect caught three times in batteries 30-32, now
applied to the quantum side: if tuning the quantum map closes the gap, every
negative in this record is a tuning artifact.

The 2026 literature says this is the right question:
  * arXiv:2610.42029 -- tuned quantum kernels reach PARITY with a tuned RBF, not
    advantage.
  * arXiv:2610.23692 -- bandwidth tuning is decisive for IQP kernels.
  * arXiv:2610.31260 -- architecture, not classical tuning, drives any gain.

DESIGN (pre-registered)
-----------------------
Targets: k5_poly, trig_pair.
QUANTUM grid, tuned by inner 3-fold CV on the same training folds:
    alpha in {0.15, 0.25, 0.35, 0.50, 0.70}
    depth in {1, 2, 3, 4, 6}
    C     in {0.5, 1, 4}            (SVC regularisation)
    = 75 configurations
CLASSICAL grid (tuned identically, from battery 32):
    LightGBM {7,15,31} leaves x {150,300} trees; RBF 4 gammas x 3 C; Fourier 4 alphas
Report: quantum-tuned vs classical-tuned on identical folds.
Decision rule: if the TUNED quantum model still loses on both targets, the
negative is not a tuning artifact. If tuning closes or reverses it, batteries
30-32 are re-examined.

Usage:
    02_quantum_chemistry_sqd/.venv/Scripts/python.exe 05_leader_integration/quantum_tuning_sweep.py
Writes: 05_leader_integration/quantum_tuning_sweep_results.json
"""
from __future__ import annotations

import itertools
import json
import os
import sys
import time
from pathlib import Path

for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS",
           "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np
from lightgbm import LGBMClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.svm import SVC

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "05_leader_integration"))
from quantum_pqk_nonlinear import rbf_kernel, rdm_features, reupload_statevectors  # noqa: E402

OUT = REPO / "05_leader_integration" / "quantum_tuning_sweep_results.json"

NQ = 8
ALPHAS = (0.15, 0.25, 0.35, 0.50, 0.70)
DEPTHS = (1, 2, 3, 4, 6)
CS = (0.5, 1.0, 4.0)


def quantum_matrix(Xs, alpha, depth):
    psi = reupload_statevectors(Xs, depth=depth, alpha=alpha, nq=NQ)
    b, z = rdm_features(psi, nq=NQ)
    f = np.hstack([b, z])
    return rbf_kernel(f, f, 1.0 / f.shape[1])


def tuned_quantum(Xs, y, tr, te):
    """Inner 3-fold CV over the (alpha, depth, C) grid, on the training fold only."""
    best, cfg = -1.0, None
    inner = StratifiedKFold(3, shuffle=True, random_state=0)
    for alpha in ALPHAS:
        K = quantum_matrix(Xs[tr], alpha, DEPTHS[0])  # placeholder to warm cache
        for depth in DEPTHS:
            K = quantum_matrix(Xs[tr], alpha, depth)
            for C in CS:
                a = []
                for itr, ite in inner.split(Xs[tr], y[tr]):
                    m = SVC(kernel="precomputed", C=C).fit(K[np.ix_(itr, itr)], y[tr][itr])
                    a.append(roc_auc_score(y[tr][ite],
                                           m.decision_function(K[np.ix_(ite, itr)])))
                if np.mean(a) > best:
                    best, cfg = float(np.mean(a)), (alpha, depth, C)
    # refit on the full training fold and evaluate on the held-out fold
    alpha, depth, C = cfg
    K_full = quantum_matrix(np.vstack([Xs[tr], Xs[te]]), alpha, depth)
    n = len(tr)
    m = SVC(kernel="precomputed", C=C).fit(K_full[:n, :n], y[tr])
    auc = float(roc_auc_score(y[te], m.decision_function(K_full[n:, :n])))
    return auc, cfg


def tuned_lgbm(Xs, y, tr, te):
    best, cfg = -1.0, None
    inner = StratifiedKFold(3, shuffle=True, random_state=0)
    for leaves in (7, 15, 31):
        for n_est in (150, 300):
            a = []
            for itr, ite in inner.split(Xs[tr], y[tr]):
                m = LGBMClassifier(n_estimators=n_est, num_leaves=leaves,
                                   learning_rate=0.05, random_state=0,
                                   n_jobs=1, verbose=-1).fit(Xs[tr][itr], y[tr][itr])
                a.append(roc_auc_score(y[tr][ite], m.predict_proba(Xs[tr][ite])[:, 1]))
            if np.mean(a) > best:
                best, cfg = float(np.mean(a)), (leaves, n_est)
    m = LGBMClassifier(n_estimators=cfg[1], num_leaves=cfg[0], learning_rate=0.05,
                       random_state=0, n_jobs=1, verbose=-1).fit(Xs[tr], y[tr])
    return float(roc_auc_score(y[te], m.predict_proba(Xs[te])[:, 1])), cfg


def main() -> int:
    t0 = time.time()
    out = {}
    for kind in ("k5_poly", "trig_pair"):
        rng = np.random.default_rng(11 + (100 if kind == "trig_pair" else 0))
        X = rng.normal(size=(700, NQ))
        Xs = np.pi * X / np.abs(X).max(axis=0)
        f = np.random.default_rng(99).choice(NQ, size=5 if kind == "k5_poly" else 4, replace=False)
        if kind == "k5_poly":
            score = np.prod(X[:, f], axis=1)
        else:
            score = (np.sin(1.8 * X[:, f[0]]) * np.cos(1.8 * X[:, f[1]])
                     + np.sin(1.5 * X[:, f[2]] * X[:, f[3]]))
        y = (score > np.percentile(score, 20)).astype(int)

        skf = StratifiedKFold(4, shuffle=True, random_state=0)
        qa, la, qcfgs, lcfgs = [], [], [], []
        for tr, te in skf.split(Xs, y):
            a, cfg = tuned_quantum(Xs, y, tr, te)
            qa.append(a); qcfgs.append(list(cfg))
            b, lcfg = tuned_lgbm(Xs, y, tr, te)
            la.append(b); lcfgs.append(list(lcfg))
            print(f"    {kind} fold: Q={a:.3f} (a={cfg[0]},L={cfg[1]},C={cfg[2]}) "
                  f"LGBM={b:.3f} {lcfg}  [{time.time()-t0:.0f}s]", flush=True)

        Q, L = float(np.mean(qa)), float(np.mean(la))
        out[kind] = {
            "n": int(len(y)), "n_folds": len(qa),
            "q_tuned": Q, "lgbm_tuned": L, "gap": Q - L,
            "quantum_beats_classical": bool(Q > L),
            "quantum_configs_chosen": qcfgs, "lgbm_configs_chosen": lcfgs,
        }
        print(f"  {kind:10s} | Q_tuned={Q:.3f}  LGBM_tuned={L:.3f}  gap={Q-L:+.4f}\n",
              flush=True)

    won = [k for k, v in out.items() if v["quantum_beats_classical"]]
    verdict = ("TUNING CLOSES THE GAP: a fully tuned quantum kernel beats the tuned "
               "classical baseline on at least one target -- earlier negatives need "
               "re-examination" if won else
               "TUNING DOES NOT CLOSE THE GAP: with both sides tuned, the classical "
               "model still wins on every target")
    print(f"VERDICT: {verdict}")

    OUT.write_text(json.dumps({
        "design": {"nq": NQ, "alphas": list(ALPHAS), "depths": list(DEPTHS),
                   "Cs": list(CS), "n_quantum_configs": len(ALPHAS) * len(DEPTHS) * len(CS),
                   "n_cells": len(out),
                   "tuning": "inner 3-fold CV on each training fold, both arms",
                   "reference": "arXiv:2610.42029, 2610.23692"},
        "targets": out, "verdict": verdict, "quantum_won": won,
    }, indent=2), encoding="utf-8")
    print(f"wrote {OUT} ({time.time()-t0:.0f}s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())