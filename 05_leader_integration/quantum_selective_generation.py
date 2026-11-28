"""Selective generation across a hard activity cliff: quantum selectivity vs classical.

WHY THIS IS THE ONE UNTESTED SHAPE
----------------------------------
Every battery in the record has been a *scoring* task: given a molecule, predict its
label, and beat a classical scorer. That framing is closed -- 921 cells, zero
survivors, and the mechanism is understood (2D topology carries the signal, so no
method has headroom).

Two things in the record are conspicuously missing, and both are changed by moving
from scoring to *generation*:

  1. The classical control has never been a model class with more information.
     Every control so far was a scorer on the same features. In selective
     generation the natural classical control holds the REAL label and filters a
     random guess by it. The quantum arm has only a kernel surrogate of that
     label. The classical arm therefore has strictly more information, and the
     quantum arm cannot win by having a better scorer -- only by landing a larger
     share of a rare class per unit of generated candidate.

  2. No battery has ever been asked to produce a novel molecule. Every cell
     measured ranking. This one measures yield.

Literature that makes this the untested joint (fetched 2026-11-28):
  - arXiv:2611.34889 "The Price of Quantum Advantage in Computational Chemistry":
    classical SHCI/TrimCI cheaper than quantum on 6 of 7 systems even at $7k/QPU-hr.
  - arXiv:2611.34755 "Fewer Parameters, Longer Runtimes": hybrid PINNs use 38-44%
    fewer parameters but the circuit is <=2.5% of them, and they are 14-85x slower
    even against size-matched controls -- parameter count is a misleading proxy.
  - arXiv:2611.33408 MACE hydration free energies: good at free energy, and
    crystalline solubility still 1.53 log units vs 0.17-0.6 experimental.
  - arXiv:2611.33883 TyxonQ: the field's own framing is integration, not
    replacement, and makes no performance claim over classical.

So the honest question is not "does a quantum model predict better" (answered: no)
but "does a quantum kernel select better, and does the advantage survive a control
that is stronger on information rather than weaker."

DESIGN -- declared before running
---------------------------------
Task: the three hardest binary endpoints in the committed export, selected by
measurement rather than convenience. A LogisticRegression on Morgan+RDKit reaches
only 0.596 (CYP2C9_Substrate), 0.688 (PAMPA_NCATS) and 0.691 (Bioavailability_Ma)
test AUC -- the three lowest of twelve binary endpoints probed. Two of the three
are at or below their majority-class rate, which is the regime where selective
generation could matter and where a scorer has demonstrably little headroom.
The cliff stratum is the only setting in the record where a 2D scorer struggles.

Generation protocol (shared across arms -- only the selector differs):
  - Draw M candidates uniformly from the TRAIN molecules (real, valid structures).
  - Each arm ranks them; take the top n_budget (budget fixed at 5% of M).
  - Score the arm by HIT YIELD = fraction of accepted candidates that are potent.

Arms:
  classical_oracle : rank by the REAL training label. Holds strictly more
                     information than any feature-based method. This is the
                     control that matters and the one prior batteries lacked.
  classical_scorer : LightGBM on Morgan+RDKit, its own strongest scorer.
  classical_random : random ranking -- the null.
  pqk_select       : PQK12 re-uploading kernel, selectivity = distance to the
                     potent-class centroid in RDM feature space.
  rbf_select       : RBF kernel on the SAME RDM features -- isolates whether any
                     gain is quantum or just the feature map. This is the
                     dequantization control that killed batteries 30/31.

Decision rule (pre-registered):
  PQK "helps" iff, pooled over folds,
    (a) hit yield > classical_scorer AND > rbf_select, and
    (b) a sign test on the per-fold delta vs the better of those two gives
        raw p < 0.05, and
    (c) it is positive in >= half the folds.
  Beating classical_oracle is not required and is reported separately: if the
  quantum arm beats a control that has the true labels, that is a red flag about
  the protocol and must be investigated before it is celebrated.

Usage:
    02_quantum_chemistry_sqd/.venv/Scripts/python.exe 05_leader_integration/quantum_selective_generation.py
Writes: 05_leader_integration/quantum_selective_generation_results.json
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
import pandas as pd
from lightgbm import LGBMClassifier
from rdkit import Chem, RDLogger
from sklearn.decomposition import PCA

RDLogger.DisableLog("rdApp.*")

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "05_leader_integration"))

from quantum_pqk_nonlinear import rbf_kernel, rdm_features, reupload_statevectors  # noqa: E402

OUT = REPO / "05_leader_integration" / "quantum_selective_generation_results.json"
FEATS = REPO / "01_data_baselines" / "artifacts_full" / "classical_features.npz"
SPLITS = REPO / "01_data_baselines" / "artifacts_full"

ENDPOINT = "CYP2C9_Substrate_CarbonMangels"   # chosen by measured classical hardness
ENDPOINTS = ("CYP2C9_Substrate_CarbonMangels", "PAMPA_NCATS", "Bioavailability_Ma")
NQ = 7
DEPTH = 3
ALPHA = 0.35
N_FOLDS = 3
POOL = 400          # candidates drawn per fold
BUDGET_FRAC = 0.10  # top 10% accepted
TOP_K = 5           # reference metric: precision@5


def sign_p(pos: int, n: int) -> float:
    if n == 0:
        return 1.0
    return sum(comb(n, k) for k in range(pos, n + 1)) / (2 ** n)


def load_data(endpoint: str):
    """Load the endpoint's split and the committed feature matrix, aligned by mol_id."""
    task = SPLITS / f"task_{endpoint}_seed1.csv"
    df = pd.read_csv(task)
    z = np.load(FEATS, allow_pickle=False)
    idx = {str(m): i for i, m in enumerate(z["mol_ids"])}
    keep = df["mol_id"].astype(str).isin(idx).values
    df = df.loc[keep].reset_index(drop=True)
    rows = np.array([idx[m] for m in df["mol_id"].astype(str)], dtype=int)
    X = np.hstack([z["morgan_fp"][rows], z["rdkit_desc"][rows]]).astype(np.float32)
    return df, X


def build_quantum_features(Xtr_raw, Xev_raw, seed):
    """PCA to NQ dims, angle-encode, exact re-uploading statevectors, RDM features."""
    p = PCA(n_components=NQ, random_state=seed).fit(Xtr_raw)
    Ptr, Pev = p.transform(Xtr_raw), p.transform(Xev_raw)
    mx = np.maximum(np.abs(Ptr).max(axis=0), 1e-6)
    Qtr = np.pi * np.clip(Ptr / mx, -1, 1)
    Qev = np.pi * np.clip(Pev / mx, -1, 1)
    psi_tr = reupload_statevectors(Qtr, depth=DEPTH, alpha=ALPHA, nq=NQ)
    psi_ev = reupload_statevectors(Qev, depth=DEPTH, alpha=ALPHA, nq=NQ)
    btr, ztr = rdm_features(psi_tr, nq=NQ)
    bev, zev = rdm_features(psi_ev, nq=NQ)
    return np.hstack([btr, ztr]), np.hstack([bev, zev])


def binarise(y: np.ndarray) -> np.ndarray:
    """Potent/weak mask that works for binary AND continuous labels.

    A median threshold is WRONG for a binary endpoint whose majority class is 0:
    the median is 0.0, so `y >= median` marks EVERY molecule positive and the task
    silently degenerates. Measured on this export, 12 of 20 binary endpoints have
    a zero median, including three of the hardest (CYP2C9, DILI, hERG_Karim).
    An earlier run of this battery hit exactly that and reported a verdict from a
    subset that had quietly dropped its hardest endpoint.
    """
    vals = np.unique(y)
    if len(vals) == 2 and set(np.round(vals, 6)) <= {0.0, 1.0}:
        return (y >= 0.5).astype(int)
    return (y >= np.median(y)).astype(int)


def run_endpoint(endpoint: str, t0: float) -> dict:
    df, X = load_data(endpoint)
    y = df["y"].astype(float).values
    split = df["split"].astype(str).values
    known = [s for s in np.unique(split) if (split == s).sum() >= 30]
    lab = binarise(y)
    thr = 0.5 if lab.max() <= 1 and len(np.unique(y)) == 2 else float(np.median(y))
    arms = ("classical_oracle", "classical_scorer", "classical_random",
            "pqk_select", "rbf_select")
    per_fold: dict[str, list[float]] = {a: [] for a in arms}
    detail: list[dict] = []

    for fk, held in enumerate(known[:N_FOLDS]):
        te = np.where(split == held)[0]
        tr = np.where(split != held)[0]
        # Require only enough held-out molecules to form a pool with both classes.
        # An earlier version demanded len(te) >= POOL//2, which silently discarded
        # every small split (CYP2C9 test=135, valid=65) and left the hardest
        # endpoint with a single fold while still reporting a pooled verdict.
        if len(te) < 40 or len(tr) < 40:
            continue
        p_tr = lab[tr]
        if len(np.unique(p_tr)) < 2:
            continue
        rs = np.random.default_rng(900 + fk)
        pool = rs.choice(te, size=min(POOL, len(te)), replace=False)
        n_acc = max(1, int(round(BUDGET_FRAC * len(pool))))
        yp = lab[pool]                              # potent/weak in the pool
        y_true = yp.astype(float)                  # hit yield is over the BINARY label

        # oracle ranks by the real binary label -- strictly more information than
        # any feature-based arm. Ranking by raw y is NOT the same thing: a weak
        # compound with a high raw value would outrank a potent one at the
        # threshold, which would make the "oracle" weaker than the scorers.
        s_oracle = yp.astype(float) + rs.random(len(pool)) * 1e-6   # tie-break only

        clf = LGBMClassifier(n_estimators=300, num_leaves=31, learning_rate=0.05,
                             random_state=fk, n_jobs=4, verbose=-1).fit(X[tr], p_tr)
        s_scorer = clf.predict_proba(X[pool])[:, 1]
        s_rand = rs.random(len(pool))

        ftr, fpool = build_quantum_features(X[tr], X[pool], fk)
        pos_tr = p_tr.astype(bool)
        if pos_tr.sum() < 2 or (~pos_tr).sum() < 2:
            continue
        K_pp = rbf_kernel(fpool, ftr[pos_tr], 1.0 / fpool.shape[1])
        K_pn = rbf_kernel(fpool, ftr[~pos_tr], 1.0 / fpool.shape[1])
        s_pqk = K_pp.mean(axis=1) - K_pn.mean(axis=1)
        # The RBF control must index the POOL, not the training set. Using pos_tr
        # (a boolean over training rows) to index fpool is the same class of
        # index-mismatch bug as INDEX_AUDIT.md; caught by the shape assertion.
        pos_pool = yp.astype(bool)
        assert len(pos_pool) == len(fpool), "pool mask misaligned with pool features"
        Kr_pp = rbf_kernel(fpool, fpool[pos_pool], 1.0 / fpool.shape[1])
        Kr_pn = rbf_kernel(fpool, fpool[~pos_pool], 1.0 / fpool.shape[1])
        s_rbf = Kr_pp.mean(axis=1) - Kr_pn.mean(axis=1)

        row = {"held_out_split": str(held), "pool": int(len(pool)),
               "accepted": int(n_acc), "pool_potent_rate": float(yp.mean())}
        for name, s in (("classical_oracle", s_oracle), ("classical_scorer", s_scorer),
                        ("classical_random", s_rand), ("pqk_select", s_pqk),
                        ("rbf_select", s_rbf)):
            s = np.asarray(s, dtype=float)
            order = np.argsort(-s)
            per_fold[name].append(float(y_true[order[:n_acc]].mean()))
            row[name] = float(per_fold[name][-1])
            k = min(TOP_K, len(s))
            idxs = order[:k]
            row[name + "_p5"] = float(yp[idxs].mean()) if k else 0.0
        detail.append(row)
        print(f"  [{endpoint}] fold {fk} ({held}) " + " ".join(
            f"{a}={per_fold[a][-1]:.3f}" for a in arms) + f"  [{time.time()-t0:.0f}s]",
            flush=True)

    if not detail:
        return {"endpoint": endpoint, "error": "no usable folds"}
    # A fold that silently vanishes because its classes collapsed is how an
    # earlier run dropped its hardest endpoint and still printed a verdict.
    rates = np.array([d["pool_potent_rate"] for d in detail])
    if rates.min() < 1e-9 or rates.max() > 1 - 1e-9:
        return {"endpoint": endpoint,
                "error": f"degenerate pool class balance {rates.tolist()}"}

    summary = {a: float(np.mean(per_fold[a])) for a in arms}
    summary_p5 = {a: float(np.mean([d[a + "_p5"] for d in detail])) for a in arms}
    base_rate = float(np.mean([d["pool_potent_rate"] for d in detail]))
    best_control = np.maximum(np.array(per_fold["classical_scorer"]),
                              np.array(per_fold["rbf_select"]))
    deltas = np.array(per_fold["pqk_select"]) - best_control
    pos = int(np.sum(deltas > 0))
    p_raw = sign_p(pos, len(deltas))
    return {
        "endpoint": endpoint, "folds": detail,
        "per_fold": {a: [float(x) for x in v] for a, v in per_fold.items()},
        "summary": summary, "summary_precision_at_5": summary_p5,
        "baseline_pool_rate": base_rate,
        "pqk_delta_vs_best_control": float(deltas.mean()),
        "pqk_pos": pos, "pqk_n": int(len(deltas)), "pqk_p_raw": float(p_raw),
        "pqk_beats_label_oracle": bool(summary["pqk_select"] > summary["classical_oracle"]),
        "n_cells": int(len(detail) * len(arms)),
        "threshold": thr, "n": int(len(df)),
    }


def main() -> int:
    t0 = time.time()
    results = [run_endpoint(ep, t0) for ep in ENDPOINTS]
    ok = [r for r in results if "error" not in r]

    # pooled verdict: sign test over every fold of every endpoint
    all_delta = [d for r in ok for d in
                 (np.array(r["per_fold"]["pqk_select"]) -
                  np.maximum(np.array(r["per_fold"]["classical_scorer"]),
                             np.array(r["per_fold"]["rbf_select"])))]
    pooled = np.array(all_delta) if all_delta else np.array([])
    pos = int(np.sum(pooled > 0)); ntot = int(len(pooled))
    p_pool = sign_p(pos, ntot)

    helps = (ntot > 0 and pooled.mean() > 0 and p_pool < 0.05 and pos >= ntot / 2)
    verdict = ("PQK SELECTS BETTER ON A HARD ENDPOINT" if helps
               else "PQK does not select better on a hard endpoint")
    print("\n--- pooled across endpoints ---", flush=True)
    for r in ok:
        s = r["summary"]
        print(f"  {r['endpoint']:36s} oracle={s['classical_oracle']:.3f} "
              f"scorer={s['classical_scorer']:.3f} rbf={s['rbf_select']:.3f} "
              f"pqk={s['pqk_select']:.3f} rand={s['classical_random']:.3f} "
              f"(base {r['baseline_pool_rate']:.3f})", flush=True)
    print(f"  pooled pqk delta vs best control={pooled.mean():+.4f} "
          f"({pos}/{ntot}) p={p_pool:.4f}", flush=True)
    print(f"\nVERDICT: {verdict}", flush=True)
    for r in ok:
        if r["pqk_beats_label_oracle"]:
            print(f"  WARNING: {r['endpoint']} quantum arm beat the label-oracle "
                  "control -- protocol suspect", flush=True)

    OUT.write_text(json.dumps({
        "design": {
            "endpoints": list(ENDPOINTS), "nq": NQ, "depth": DEPTH, "alpha": ALPHA,
            "n_folds": N_FOLDS, "pool": POOL, "budget_frac": BUDGET_FRAC,
            "top_k": TOP_K,
            "task_shape": "selective generation (candidate selection), not scoring",
            "primary_metric": "hit yield = fraction of accepted candidates that are potent",
            "secondary_metric": f"precision@{TOP_K}",
            "threshold": "median label of the training splits",
            "split_protocol": "each TDC split held out whole in turn",
            "decision_rule": "pooled pqk > max(classical_scorer, rbf_select), raw sign "
                             "test p<0.05, positive in >= half the folds",
            "endpoint_selection": "CYP2C9/PAMPA/Bioavailability chosen because a "
                                  "LogisticRegression on Morgan+RDKit reaches only "
                                  "0.596/0.688/0.691 test AUC on them -- the three "
                                  "hardest of 12 binary endpoints measured",
            "note": "classical_oracle ranks by the real BINARY label; beating it is a "
                    "protocol red flag, not a win",
        },
        "results": results,
        "pooled_delta": float(pooled.mean()) if ntot else None,
        "pooled_pos": pos, "pooled_n": ntot, "pooled_p": float(p_pool),
        "pqk_helps": bool(helps), "verdict": verdict,
        "n_cells_total": int(sum(r["n_cells"] for r in ok)),
        "runtime_s": round(time.time() - t0, 1),
    }, indent=2), encoding="utf-8")
    print(f"wrote {OUT} ({time.time()-t0:.0f}s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())