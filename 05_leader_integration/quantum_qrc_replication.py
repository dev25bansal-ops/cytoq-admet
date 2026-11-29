"""Replication check for the QRC result in quantum_qrc_fair_tuning.py.

WHY THIS IS SEPARATE FROM THE DISCOVERY RUN
-------------------------------------------
Battery 37 found the first positive result in this record: under equal tuning on
both sides, the QRC arm beat a tuned RFF by +0.053 (15/16, p=3e-4) and a matched
nonlinear tanh ELM by +0.065 (16/16). Every other claim in this record is a
negative, so a single positive deserves more suspicion than a single null would.

This script re-runs the same comparison under conditions chosen to break a fragile
result:

  1. FRESH SEEDS. The discovery run used 11..88. These are 101..164. A result that
     only exists on the seeds it was found on is a seed artifact.
  2. LARGER n. 600 -> 1200. More samples make the target easier for both arms;
     a real representational advantage should persist, a lucky configuration
     should wash out.
  3. A THIRD TARGET FAMILY (xor_pair) not present in the discovery run.
  4. Tighter pre-registered rule: Q must beat the BETTER of RFF and tanh ELM on
     >= 75% of cells with sign-test p < 0.01, i.e. a stricter bar than discovery.

If replication fails, battery 37 is recorded as a seed-specific positive and the
record keeps its negative conclusion. If it holds, that is a genuine finding and
the single most important result in this project.

Usage:
    02_quantum_chemistry_sqd/.venv/Scripts/python.exe 05_leader_integration/quantum_qrc_replication.py
Writes: 05_leader_integration/quantum_qrc_replication_results.json
"""
from __future__ import annotations

import os as _os
for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS",
           "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    _os.environ.setdefault(_v, "1")

import hashlib
import json
import sys
import time
from math import comb
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "05_leader_integration"))

from quantum_pqk_nonlinear import rdm_features, reupload_statevectors  # noqa: E402

OUT = REPO / "05_leader_integration" / "quantum_qrc_replication_results.json"

NQ = 7
N = 1200
SEEDS = (101, 112, 123, 134, 145, 156, 167, 178)   # disjoint from discovery 11..88
ALPHAS = (0.15, 0.25, 0.40, 0.60, 0.85)
DEPTHS = (1, 2, 3, 4, 6)
CS = (0.3, 1.0, 3.0)
KINDS = ("k5_poly", "trig_pair", "xor_pair")
QRC_W = 3 * NQ + NQ * (NQ - 1) // 2


def sign_p(pos: int, n: int) -> float:
    if n == 0:
        return 1.0
    return sum(comb(n, k) for k in range(pos, n + 1)) / (2 ** n)


def rff(X, n_dim, gamma, seed):
    rs = np.random.default_rng(seed)
    W = rs.normal(scale=np.sqrt(2.0 * gamma), size=(X.shape[1], n_dim))
    b = rs.uniform(0, 2 * np.pi, size=n_dim)
    return np.cos(X @ W + b)


def elm(X, n_dim, alpha, seed):
    rs = np.random.default_rng(seed)
    W = rs.normal(scale=2.0 * alpha, size=(X.shape[1], n_dim))
    b = rs.uniform(-1, 1, size=n_dim)
    return np.tanh(X @ W + b)


def qrc(X, alpha, depth):
    psi = reupload_statevectors(X, depth=depth, alpha=alpha, nq=NQ)
    bl, zz = rdm_features(psi, nq=NQ)
    return np.hstack([bl, zz])


def score_config(F, y, tr, te, C):
    sc = StandardScaler().fit(F[tr])
    lr = LogisticRegression(C=C, max_iter=1000).fit(sc.transform(F[tr]), y[tr])
    return float(roc_auc_score(y[te], lr.predict_proba(sc.transform(F[te]))[:, 1]))


def make_target(kind, X, seed):
    trng = np.random.default_rng(99 + seed)
    if kind == "k5_poly":
        f = trng.choice(NQ, size=5, replace=False)
        score = np.prod(X[:, f], axis=1)
    elif kind == "trig_pair":
        f = trng.choice(NQ, size=4, replace=False)
        score = (np.sin(1.8 * X[:, f[0]]) * np.cos(1.8 * X[:, f[1]])
                 + np.sin(1.5 * X[:, f[2]] * X[:, f[3]]))
    else:  # xor_pair -- a parity interaction, new in this run
        f = trng.choice(NQ, size=2, replace=False)
        a, b = X[:, f[0]], X[:, f[1]]
        score = np.sign(a) * np.sign(b) + 0.5 * np.sin(1.2 * (a + b))
    return (score > np.percentile(score, 20)).astype(int)


def main() -> int:
    t0 = time.time()
    cells = []
    for kind in KINDS:
        for seed in SEEDS:
            rs = np.random.default_rng(seed + (int(hashlib.sha256(kind.encode()).hexdigest(), 16) % 1000))
            X = rs.normal(size=(N, NQ))
            Xs = np.pi * X / np.abs(X).max(axis=0)
            y = make_target(kind, X, seed)

            qf = {(a, d): qrc(Xs, a, d) for a in ALPHAS for d in DEPTHS}
            cf = {(a, d): rff(Xs, QRC_W, a ** 2, seed + int(1000 * a) + d)
                  for a in ALPHAS for d in DEPTHS}
            ef = {(a, d): elm(Xs, QRC_W, a, seed + int(1000 * a) + d)
                  for a in ALPHAS for d in DEPTHS}

            skf = StratifiedKFold(5, shuffle=True, random_state=0)
            qs, cs, es = [], [], []
            for tr, te in skf.split(Xs, y):
                inner = StratifiedKFold(3, shuffle=True, random_state=1)
                itr, iva = next(iter(inner.split(tr, y[tr])))
                gtr, gva = tr[itr], tr[iva]

                def best_of(feats):
                    best, cfg = -np.inf, None
                    for (a, d), F in feats.items():
                        for C in CS:
                            s = score_config(F, y, gtr, gva, C)
                            if s > best:
                                best, cfg = s, (a, d, C)
                    return cfg

                qa, qd, qC = best_of(qf)
                ca, cd, cC = best_of(cf)
                ea, ed, eC = best_of(ef)
                qs.append(score_config(qf[(qa, qd)], y, tr, te, qC))
                cs.append(score_config(cf[(ca, cd)], y, tr, te, cC))
                es.append(score_config(ef[(ea, ed)], y, tr, te, eC))

            q_m, c_m, e_m = float(np.mean(qs)), float(np.mean(cs)), float(np.mean(es))
            best_cl = max(c_m, e_m)
            cells.append({"kind": kind, "seed": seed, "q": q_m, "rff": c_m, "elm": e_m,
                          "delta_vs_best_classical": q_m - best_cl})
            print(f"  {kind:9s} seed={seed:3d}  Q {q_m:.4f}  RFF {c_m:.4f}  "
                  f"ELM {e_m:.4f}  d={q_m - best_cl:+.4f}  [{time.time()-t0:.0f}s]",
                  flush=True)

    d = np.array([c["delta_vs_best_classical"] for c in cells])
    pos = int(np.sum(d > 0)); n = len(d); p = sign_p(pos, n)
    frac = pos / n
    holds = bool(frac >= 0.75 and p < 0.01)

    print("\n--- replication summary ---", flush=True)
    print(f"  {n} cells, {pos} positive ({frac:.1%})", flush=True)
    print(f"  mean delta vs better of RFF/tanh = {d.mean():+.4f}", flush=True)
    print(f"  sign test p = {p:.6f}", flush=True)
    print(f"  rule: >=75% positive AND p<0.01 -> {'HOLDS' if holds else 'FAILS'}", flush=True)

    OUT.write_text(json.dumps({
        "design": {"nq": NQ, "n": N, "seeds": list(SEEDS), "kinds": list(KINDS),
                   "alphas": list(ALPHAS), "depths": list(DEPTHS), "Cs": list(CS),
                   "seeds_disjoint_from_discovery": True,
                   "discovery_seeds": [11, 22, 33, 44, 55, 66, 77, 88],
                   "selection": "nested; config chosen on inner split of train",
                   "decision_rule": "Q beats the better of RFF and tanh-ELM on >=75% "
                                    "of cells with sign-test p<0.01"},
        "cells": cells, "n": n, "pos": pos, "frac": frac,
        "delta_mean": float(d.mean()), "p": float(p),
        "replicates": holds,
        "verdict": ("REPLICATES -- QRC advantage holds on fresh seeds, larger n, "
                    "and a new target family" if holds else
                    "DOES NOT REPLICATE -- battery 37 was seed-specific"),
        "runtime_s": round(time.time() - t0, 1),
        # total cells, at the top level so check_doc_claims.py can count it. It was
        # hand-added to the committed artifact once; regenerating dropped it.
        "n_cells_total": int(n),
    }, indent=2), encoding="utf-8")
    print(f"wrote {OUT} ({time.time()-t0:.0f}s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())