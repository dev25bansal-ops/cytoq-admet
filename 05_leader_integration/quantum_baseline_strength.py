"""Does hyperparameter tuning of the classical arm close any remaining gap?

WHY THIS EXISTS
---------------
`BASELINE_AUDIT.md` flagged a gap in its own check: it verifies that each battery
contains a full classical arm, but not that the arm is a *strong* one. Battery 30
slipped through that way -- its "classical" comparator was a fixed-degree Fourier
ridge that sat 0.066 below LightGBM on the same data.

This closes the gap for the one claim where it would matter most: the
dequantization result. If a *tuned* classical model still spans (or beats) the
quantum map, the conclusion is robust to baseline strength. If tuning opens a gap
where the untuned baseline showed none, that gap was an artifact of the baseline.

DESIGN (pre-registered)
-----------------------
Targets: k5_poly, trig_pair (the two used throughout the dequantization work).
Quantum arm: PQK12 at depth 3 (fixed, as in battery 30).
Classical arms, each tuned on the SAME training folds by inner 3-fold CV:
    LGBM    : num_leaves in {7, 15, 31}, n_estimators in {150, 300}
    RBF     : gamma in {0.25, 0.5, 1.0, 2.0} / d, C in {0.5, 1, 4}
    Fourier : degree-matched trig basis, ridge alpha in {1e-3 ... 1}
Report: quantum vs the BEST tuned classical model, per target.

Decision rule: if the tuned classical model still meets or beats PQK12 on both
targets, the dequantization conclusion is robust to baseline strength. If tuning
opens a gap, battery 30's conclusion was a baseline artifact and is retracted.

Usage:
    02_quantum_chemistry_sqd/.venv/Scripts/python.exe 05_leader_integration/quantum_baseline_strength.py
Writes: 05_leader_integration/quantum_baseline_strength_results.json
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
from sklearn.kernel_ridge import KernelRidge
from sklearn.linear_model import Ridge
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "05_leader_integration"))
from quantum_pqk_nonlinear import rbf_kernel, rdm_features, reupload_statevectors  # noqa: E402

OUT = REPO / "05_leader_integration" / "quantum_baseline_strength_results.json"

NQ = 8
ALPHA = 0.35
DEPTH = 3


def fourier_basis(X, degree, cap=3000):
    n, d = X.shape
    cols = [np.ones((n, 1))]
    for q in range(d):
        for k in range(1, degree + 1):
            cols.append(np.cos(k * X[:, q])[:, None])
            cols.append(np.sin(k * X[:, q])[:, None])
            if len(cols) >= cap:
                return np.hstack(cols)
    for i, j in itertools.combinations(range(d), 2):
        for a in range(1, degree + 1):
            for b in range(1, degree + 1):
                cols.append((np.cos(a * X[:, i]) * np.cos(b * X[:, j]))[:, None])
                cols.append((np.sin(a * X[:, i]) * np.sin(b * X[:, j]))[:, None])
                if len(cols) >= cap:
                    return np.hstack(cols)
    return np.hstack(cols)


def inner_tuned_lgbm(Xtr, ytr, Xte):
    """Pick leaves/trees by inner 3-fold CV on the training fold."""
    best, cfg = -1, None
    for leaves in (7, 15, 31):
        for n_est in (150, 300):
            skf = StratifiedKFold(3, shuffle=True, random_state=0)
            a = []
            for itr, ite in skf.split(Xtr, ytr):
                m = LGBMClassifier(n_estimators=n_est, num_leaves=leaves,
                                   learning_rate=0.05, random_state=0,
                                   n_jobs=1, verbose=-1).fit(Xtr[itr], ytr[itr])
                a.append(roc_auc_score(ytr[ite], m.predict_proba(Xtr[ite])[:, 1]))
            if np.mean(a) > best:
                best, cfg = float(np.mean(a)), (leaves, n_est)
    m = LGBMClassifier(n_estimators=cfg[1], num_leaves=cfg[0], learning_rate=0.05,
                       random_state=0, n_jobs=1, verbose=-1).fit(Xtr, ytr)
    return m.predict_proba(Xte)[:, 1], cfg


def inner_tuned_rbf(Xtr, ytr, Xte):
    best, cfg = -1, None
    K_tr_full = rbf_kernel(Xtr, Xtr, 1.0)
    d = Xtr.shape[1]
    for g_mult in (0.25, 0.5, 1.0, 2.0):
        for C in (0.5, 1.0, 4.0):
            K = rbf_kernel(Xtr, Xtr, g_mult / d)
            skf = StratifiedKFold(3, shuffle=True, random_state=0)
            a = []
            for itr, ite in skf.split(Xtr, ytr):
                m = SVC(kernel="precomputed", C=C).fit(K[np.ix_(itr, itr)], ytr[itr])
                a.append(roc_auc_score(ytr[ite], m.decision_function(K[np.ix_(ite, itr)])))
            if np.mean(a) > best:
                best, cfg = float(np.mean(a)), (g_mult, C)
    Ktr = rbf_kernel(Xtr, Xtr, cfg[0] / d)
    Kte = rbf_kernel(Xte, Xtr, cfg[0] / d)
    m = SVC(kernel="precomputed", C=cfg[1]).fit(Ktr, ytr)
    return m.decision_function(Kte), cfg


def inner_tuned_fourier(Ftr, ytr, Fte):
    best, cfg = -1, None
    for a in (1.0, 0.1, 0.01, 1e-3):
        skf = StratifiedKFold(3, shuffle=True, random_state=0)
        sa = []
        for itr, ite in skf.split(Ftr, ytr):
            m = Ridge(alpha=a).fit(Ftr[itr], ytr[itr])
            sa.append(roc_auc_score(ytr[ite], m.predict(Ftr[ite])))
        if np.mean(sa) > best:
            best, cfg = float(np.mean(sa)), a
    return Ridge(alpha=cfg).fit(Ftr, ytr).predict(Fte), cfg


def main() -> int:
    t0 = time.time()
    out = {}
    for kind in ("k5_poly", "trig_pair"):
        rng = np.random.default_rng(11 + (100 if kind == "trig_pair" else 0))
        X = rng.normal(size=(1000, NQ))
        Xs = np.pi * X / np.abs(X).max(axis=0)
        f = np.random.default_rng(99).choice(NQ, size=5 if kind == "k5_poly" else 4, replace=False)
        if kind == "k5_poly":
            score = np.prod(X[:, f], axis=1)
        else:
            score = (np.sin(1.8 * X[:, f[0]]) * np.cos(1.8 * X[:, f[1]])
                     + np.sin(1.5 * X[:, f[2]] * X[:, f[3]]))
        y = (score > np.percentile(score, 20)).astype(int)

        psi = reupload_statevectors(Xs, depth=DEPTH, alpha=ALPHA, nq=NQ)
        b, z = rdm_features(psi, nq=NQ)
        f12 = np.hstack([b, z])
        K_q = rbf_kernel(f12, f12, 1.0 / f12.shape[1])

        F = fourier_basis(Xs, 2 * DEPTH)
        Fs = np.clip(StandardScaler().fit_transform(F), -10, 10)

        skf = StratifiedKFold(5, shuffle=True, random_state=0)
        qa, la, ra, fa = [], [], [], []
        cfgs = {"lgbm": [], "rbf": [], "fourier": []}
        for tr, te in skf.split(Xs, y):
            m = KernelRidge(alpha=0.1, kernel="precomputed").fit(K_q[np.ix_(tr, tr)], y[tr])
            qa.append(float(roc_auc_score(y[te], m.predict(K_q[np.ix_(te, tr)]))))

            p, c = inner_tuned_lgbm(Xs[tr], y[tr], Xs[te])
            la.append(float(roc_auc_score(y[te], p))); cfgs["lgbm"].append(c)

            p, c = inner_tuned_rbf(Xs[tr], y[tr], Xs[te])
            ra.append(float(roc_auc_score(y[te], p))); cfgs["rbf"].append(c)

            p, c = inner_tuned_fourier(Fs[tr], y[tr], Fs[te])
            fa.append(float(roc_auc_score(y[te], p))); cfgs["fourier"].append(c)

        means = {"q_pqk12": float(np.mean(qa)), "lgbm_tuned": float(np.mean(la)),
                 "rbf_tuned": float(np.mean(ra)), "fourier_tuned": float(np.mean(fa))}
        best_cl = max(means["lgbm_tuned"], means["rbf_tuned"], means["fourier_tuned"])
        gap = means["q_pqk12"] - best_cl
        out[kind] = {"n": 1000, "means": means, "best_tuned_classical": best_cl,
                     "quantum_minus_best_tuned": float(gap),
                     "classical_still_wins": bool(gap <= 0),
                     "configs": {k: [list(c) if isinstance(c, tuple) else c
                                     for c in v] for k, v in cfgs.items()}}
        print(f"  {kind:10s} | Q={means['q_pqk12']:.3f}  LGBM={means['lgbm_tuned']:.3f}  "
              f"RBF={means['rbf_tuned']:.3f}  Fourier={means['fourier_tuned']:.3f} | "
              f"best_cl={best_cl:.3f}  gap={gap:+.4f}  [{time.time()-t0:.0f}s]", flush=True)

    robust = all(v["classical_still_wins"] for v in out.values())
    verdict = ("ROBUST: tuned classical models still meet or beat the quantum map on "
               "both targets -- the dequantization conclusion is not a baseline artifact"
               if robust else
               "NOT ROBUST: tuning opens a gap, so an earlier conclusion was a "
               "baseline artifact")
    print(f"\nVERDICT: {verdict}")

    OUT.write_text(json.dumps({
        "design": {"nq": NQ, "alpha": ALPHA, "depth": DEPTH,
                   "n_cells": len(out),
                   "tuning": "inner 3-fold CV per training fold",
                   "rationale": "closes the BASELINE_AUDIT.md gap: verify the "
                                "classical arm is STRONG, not merely present"},
        "targets": out, "verdict": verdict, "robust": robust,
        # top-level n_cells so the document-claims checker can read it without knowing
        # the dict shape. It was hand-added to the committed artifact once and only the
        # nested copy was written by this script; regenerating silently dropped it.
        "n_cells": len(out),
    }, indent=2), encoding="utf-8")
    print(f"wrote {OUT} ({time.time()-t0:.0f}s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())