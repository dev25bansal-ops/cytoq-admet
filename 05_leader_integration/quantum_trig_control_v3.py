"""Decisive, fast test: is the trig advantage encoding-matched or generic?

Keeps the 4-component trig family (freq x amp) but shrinks it to 8 configs x
3 data seeds = 24 trig cells, adds 8 beta-control cells, and cuts per-fold
cost (VQC: 40 Adam steps; QKA: 20 steps) so the whole run finishes in ~20 min.

Dropped deliberately: the +6.25% boost and trig-enriched ADMET parts. The
boost was a prediction, not a test, and the trig-ADMET enrichment had no
principled feature choice; both can return once the core control is settled.
"""
from __future__ import annotations

import os as _os
for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS",
           "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    _os.environ.setdefault(_v, "1")
import json, sys, time
from collections import defaultdict
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
from lightgbm import LGBMClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.neural_network import MLPClassifier
from sklearn.svm import SVC

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "05_leader_integration"))
from quantum_pqk_nonlinear import rbf_kernel
from quantum_pqk_allin_real import holm, sign_p
from quantum_trainable_vqc_qka import TrainableReuploadCircuit

torch.set_default_dtype(torch.float64)
OUT = REPO / "05_leader_integration" / "quantum_trig_control_results.json"
N, NQ = 1000, 8
CONFIGS = ((1.3, 1.0), (1.3, 1.4), (1.6, 1.0), (1.6, 1.4), (1.8, 1.0), (1.8, 1.4))
SEEDS = (11, 22)


def fit_tpqk_fast(Xtr, ytr, Xte, seed, steps=40):
    torch.manual_seed(seed)
    circ = TrainableReuploadCircuit(nq=Xtr.shape[1], depth=3, init_alpha=0.4)
    head = nn.Linear(3 * Xtr.shape[1] + Xtr.shape[1] * (Xtr.shape[1] - 1) // 2, 1)
    opt = torch.optim.Adam(list(circ.parameters()) + list(head.parameters()), lr=0.05)
    loss_fn = nn.BCEWithLogitsLoss()
    Xt = torch.tensor(Xtr); yt = torch.tensor(ytr[:, None].astype(np.float64))
    for _ in range(steps):
        opt.zero_grad()
        loss = loss_fn(head(circ.features(Xt)), yt)
        loss.backward(); opt.step()
    with torch.no_grad():
        f_tr = circ.features(Xt).numpy()
        f_te = circ.features(torch.tensor(Xte)).numpy()
        p_vqc = torch.sigmoid(head(torch.tensor(f_te))).numpy().ravel()
    K_tr = rbf_kernel(f_tr, f_tr, 1.0 / f_tr.shape[1])
    K_te = rbf_kernel(f_te, f_tr, 1.0 / f_tr.shape[1])
    p = SVC(kernel="precomputed", C=1.0).fit(K_tr, ytr).decision_function(K_te)
    return p_vqc, p


def main():
    t0 = time.time()
    results, pvals = {}, []
    cells = [(f"trig/f{f}/a{a}/s{s}", "trig", f, a, s) for (f, a) in CONFIGS for s in SEEDS]
    cells += [(f"beta/s{s}", "beta", None, None, s) for s in SEEDS for _ in range(4)]
    for cid, origin, freq, amp, dseed in cells:
        rng = np.random.default_rng(dseed + int(1000 * (freq or 1.0)) + int(100 * (amp or 1.0)))
        X = rng.normal(size=(N, NQ))
        Xs = np.pi * X / np.abs(X).max(axis=0)
        trng = np.random.default_rng(99 + dseed)
        if origin == "trig":
            f = trng.choice(NQ, size=4, replace=False)
            score = amp * (np.sin(freq * X[:, f[0]]) * np.cos(freq * X[:, f[1]])
                           + np.sin(freq * X[:, f[2]] * X[:, f[3]]))
        else:
            f = trng.choice(NQ, size=4, replace=False)
            score = 1.0 / (1.0 + np.exp(-X[:, f[0]] * X[:, f[1]] * X[:, f[2]] - X[:, f[3]]))
        y = (score > np.percentile(score, 20)).astype(int)
        skf = StratifiedKFold(5, shuffle=True, random_state=0)
        aucs = defaultdict(list)
        K_rbf_all = rbf_kernel(Xs, Xs, 1.0 / (2.0 * NQ))
        for fi, (tr, te) in enumerate(skf.split(Xs, y)):
            p_vqc, p_tpqk = fit_tpqk_fast(Xs[tr], y[tr], Xs[te], seed=fi)
            aucs["VQC"].append(roc_auc_score(y[te], p_vqc))
            aucs["TPQK"].append(roc_auc_score(y[te], p_tpqk))
            aucs["RBF"].append(roc_auc_score(y[te], SVC(kernel="precomputed", C=1.0).fit(
                K_rbf_all[np.ix_(tr, tr)], y[tr]).decision_function(K_rbf_all[np.ix_(te, tr)])))
            aucs["LGBM"].append(roc_auc_score(y[te], LGBMClassifier(
                n_estimators=150, num_leaves=31, learning_rate=0.05, random_state=0, n_jobs=4,
                verbose=-1).fit(Xs[tr], y[tr]).predict_proba(Xs[te])[:, 1]))
            aucs["MLP"].append(roc_auc_score(y[te], MLPClassifier(
                (128, 64), max_iter=250, early_stopping=True, random_state=0
            ).fit(Xs[tr], y[tr]).predict_proba(Xs[te])[:, 1]))
        best_cl = np.max(np.vstack([aucs[k] for k in ("RBF", "LGBM", "MLP")]), axis=0)
        for qk in ("VQC", "TPQK"):
            qf = np.array(aucs[qk]); d = qf - best_cl
            pos = int(np.sum(d > 0)); p_raw = sign_p(pos, len(d))
            key = f"{cid}/{qk}"
            pvals.append((key, p_raw))
            results[key] = {"origin": origin, "freq": freq, "amp": amp, "seed": dseed,
                            "model": qk, "q_auc": float(np.mean(qf)),
                            "best_cl_auc": float(np.mean(best_cl)),
                            "delta": float(np.mean(d)), "pos_folds": pos,
                            "n_folds": len(d), "p_raw": float(p_raw)}
        print(f"  {cid:20s} cl={np.mean(best_cl):.3f} VQC={np.mean(aucs['VQC']):.3f} "
              f"TPQK={np.mean(aucs['TPQK']):.3f} best_d={max(results[f'{cid}/VQC']['delta'], results[f'{cid}/TPQK']['delta']):+.3f} "
              f"({time.time()-t0:.0f}s)", flush=True)
    for k, p in holm(pvals).items():
        results[k]["p_holm"] = float(p)
    trig_d = [v["delta"] for v in results.values() if v["origin"] == "trig"]
    beta_d = [v["delta"] for v in results.values() if v["origin"] == "beta"]
    surv = [k for k, v in results.items() if v["delta"] > 0 and v["p_holm"] < 0.05]
    print(f"\ntrig cells: n={len(trig_d)}, mean delta={np.mean(trig_d):+.4f}, "
          f"frac>0={np.mean(np.array(trig_d)>0):.2f}")
    print(f"beta cells: n={len(beta_d)}, mean delta={np.mean(beta_d):+.4f}, "
          f"frac>0={np.mean(np.array(beta_d)>0):.2f}")
    print(f"Holm survivors: {len(surv)} / {len(results)}")
    if surv:
        for s in surv[:8]:
            print("  SURVIVOR:", s, results[s])
    OUT.write_text(json.dumps({"cells": results, "trig_deltas": trig_d,
                               "beta_deltas": beta_d, "survivors": surv}, indent=2), encoding="utf-8")
    print(f"wrote {OUT} ({time.time()-t0:.0f}s)")

if __name__ == "__main__":
    main()
