"""Does geometric difference g_CQ predict where a quantum kernel actually wins,
on 20 real ADMET endpoints?

WHY THIS EXISTS
---------------
Huang et al.'s geometric difference g_CQ = ||sqrt(K_Q) (K_C + lambda I)^-1 sqrt(K_Q)||_inf
is the field's stated criterion for *where* quantum kernels can beat classical
ones. Every test in this project picked a target and hoped. This one plays the
theory's own best case: compute g_CQ for every binary ADMET endpoint, then check
whether it predicts the measured advantage.

The 2026 literature gives a falsifiable prediction. Three independent papers say
it does NOT predict advantage:
  * arXiv:2610.02636 -- GD can grow through classical ill-conditioning and
    without task-label alignment.
  * arXiv:2607.20168 -- large GD throughout an equity study, but rho = -0.20
    between GD and out-of-sample gain.
  * arXiv:2610.09717 -- the high-GD projected kernel only narrowly beats
    baseline, while the best fidelity kernel has GD too small to certify a gain.

DESIGN (declared before running)
--------------------------------
Endpoints: all 20 binary ADMET tasks in artifacts_full, subsampled to at most
600 molecules each (stratified) so the 5-fold CV and O(n^3) GD stay cheap.
Kernels: PQK12 (re-uploading, alpha=0.35, depth=3, 8 qubits -- the family that
won every prior head-to-head) vs the best classical kernel per endpoint
(max of tuned RBF over 3 bandwidths and degree-3/5 polynomial, chosen on the
SAME folds).
Per endpoint we report:
  g_cq      : sqrt of the largest eigenvalue of Kq^{1/2}(Kc+lam I)^-1 Kq^{1/2}
  delta     : mean(quantum AUC) - mean(best classical AUC), 5 scaffold folds
  gdot_delta: the Huber-style bound ratio used in the PRX paper
Decision rule (pre-registered):
  Spearman rho between g_cq and delta across the 20 endpoints.
  Theory says rho > 0 significantly. The 2026 papers say rho ~ 0 or negative.
  Either outcome is a result; we report which.

Usage:
    02_quantum_chemistry_sqd/.venv/Scripts/python.exe 05_leader_integration/quantum_geometric_difference_scan.py
Writes: 05_leader_integration/quantum_geometric_difference_results.json
"""
from __future__ import annotations

# BLAS thread count must be pinned before numpy loads: multi-threaded reduction
# order changes eigendecomposition low bits, which shifted AUCs by up to 0.11
# between runs of identical code (see DETERMINISM_DEFECT.md).
import os as _os
for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS",
           "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    _os.environ.setdefault(_v, "1")

import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "05_leader_integration"))
sys.path.insert(0, str(REPO / "01_data_baselines" / "tdc_export"))

import export_tdc  # noqa: E402
from quantum_pqk_nonlinear import rbf_kernel, rdm_features, reupload_statevectors  # noqa: E402

OUT = REPO / "05_leader_integration" / "quantum_geometric_difference_results.json"

NQ = 8
ALPHA = 0.35
DEPTH = 3
MAX_N = 600
N_FOLDS = 5


def geometric_difference(Kq: np.ndarray, Kc: np.ndarray, lam: float = 0.05) -> float:
    """g_CQ = ||Kq^{1/2} (Kc + lam I)^{-1} Kq^{1/2}||_inf (Huang et al. 2021)."""
    n = Kq.shape[0]
    ev, U = np.linalg.eigh(0.5 * (Kq + Kq.T))
    ev = np.maximum(ev, 0.0)
    Kq_half = (U * np.sqrt(ev)) @ U.T
    M = Kq_half @ np.linalg.solve(0.5 * (Kc + Kc.T) + lam * np.eye(n), Kq_half)
    return float(np.sqrt(max(np.linalg.eigvalsh(0.5 * (M + M.T))[-1], 0.0)))


def fold_aucs(K: np.ndarray, y: np.ndarray, groups: list[list[int]], seed: int = 0) -> list[float]:
    """5-fold scaffold-group CV on a precomputed kernel."""
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(groups))
    out = []
    for f in range(N_FOLDS):
        te_g = set(perm[f::N_FOLDS].tolist())
        te = np.array([i for g, idx in enumerate(groups) if g in te_g for i in idx], dtype=int)
        tr = np.array([i for g, idx in enumerate(groups) if g not in te_g for i in idx], dtype=int)
        if len(np.unique(y[te])) < 2 or len(np.unique(y[tr])) < 2:
            continue
        m = SVC(kernel="precomputed", C=1.0).fit(K[np.ix_(tr, tr)], y[tr])
        out.append(float(roc_auc_score(y[te], m.decision_function(K[np.ix_(te, tr)]))))
    return out


def main() -> int:
    t0 = time.time()
    split_dir = REPO / "01_data_baselines" / "artifacts_full"
    c = np.load(split_dir / "classical_features.npz", allow_pickle=False)
    master = pd.read_csv(split_dir / "molecules_master.csv")
    id2s = dict(zip(master.mol_id.astype(str), master.canonical_smiles.astype(str)))
    s2c = {id2s[m]: i for i, m in enumerate(c["mol_ids"].astype(str)) if m in id2s}
    rdk = c["rdkit_desc"]

    rows = []
    for pp in sorted(split_dir.glob("task_*_seed1.csv")):
        task = pp.name[len("task_"):].rsplit("_seed1.csv", 1)[0]
        df = pd.read_csv(pp).drop_duplicates("canonical_smiles").reset_index(drop=True)
        if df["y"].nunique() != 2 or not set(df["y"].unique()) <= {0, 1}:
            continue
        keep = [i for i, s in enumerate(df["canonical_smiles"].astype(str)) if s in s2c]
        df = df.iloc[keep].reset_index(drop=True)
        if len(df) < 200:
            continue
        y_full = df["y"].to_numpy().astype(int)
        # stratified subsample
        if len(df) > MAX_N:
            rng = np.random.default_rng(7)
            pos = np.nonzero(y_full == 1)[0]
            neg = np.nonzero(y_full == 0)[0]
            frac = MAX_N / len(df)
            kp = rng.choice(pos, size=max(2, int(round(len(pos) * frac))), replace=False)
            kn = rng.choice(neg, size=max(2, int(round(len(neg) * frac))), replace=False)
            sel = np.sort(np.concatenate([kp, kn]))
            df = df.iloc[sel].reset_index(drop=True)
        smis = df["canonical_smiles"].astype(str).tolist()
        y = df["y"].to_numpy().astype(int)
        ridx = np.array([s2c[s] for s in smis])
        Xr = np.nan_to_num(rdk[ridx].astype(np.float64), nan=0.0, posinf=0.0, neginf=0.0)

        sc = StandardScaler().fit(Xr)
        Z = np.clip(sc.transform(Xr), -6, 6)
        from sklearn.decomposition import PCA
        P = PCA(n_components=NQ, random_state=0).fit_transform(Z)
        mx = np.maximum(np.abs(P).max(axis=0), 1e-6)
        Xs = np.pi * np.clip(P / mx, -1, 1)

        psi = reupload_statevectors(Xs, depth=DEPTH, alpha=ALPHA, nq=NQ)
        b, z = rdm_features(psi, nq=NQ)
        f12 = np.hstack([b, z])
        K_q = rbf_kernel(f12, f12, 1.0 / f12.shape[1])

        # best classical kernel per endpoint, chosen on identical folds
        cand = {}
        for gm in (0.5, 1.0, 2.0):
            cand[f"rbf{gm}"] = rbf_kernel(Xs, Xs, gm / NQ)
        for d in (3, 5):
            Kp = (1.0 + Xs @ Xs.T / NQ) ** d
            dd = np.sqrt(np.diag(Kp))
            cand[f"poly{d}"] = Kp / np.outer(dd, dd)

        scaffs = defaultdict(list)
        for i, s in enumerate(smis):
            scaffs[export_tdc.compute_murcko_scaffold(s)].append(i)
        groups = list(scaffs.values())

        q_aucs = fold_aucs(K_q, y, groups, seed=0)
        cl_best_name, cl_best = None, -1.0
        for name, Kc in cand.items():
            a = float(np.mean(fold_aucs(Kc, y, groups, seed=0)))
            if a > cl_best:
                cl_best, cl_best_name = a, name
        Kc_best = cand[cl_best_name]

        g = geometric_difference(K_q, Kc_best)
        q_mean = float(np.mean(q_aucs))
        delta = q_mean - cl_best
        rows.append({
            "task": task, "n": int(len(y)),
            "g_cq": g, "q_auc": q_mean, "cl_auc": cl_best,
            "cl_kernel": cl_best_name, "delta": float(delta),
        })
        print(f"  {task:34s} n={len(y):4d} | g_cq={g:7.2f} | q={q_mean:.3f} cl={cl_best:.3f} "
              f"({cl_best_name:7s}) | delta={delta:+.4f}  [{time.time()-t0:.0f}s]", flush=True)

    gs = np.array([r["g_cq"] for r in rows])
    ds = np.array([r["delta"] for r in rows])
    rho, p = spearmanr(gs, ds)
    top = max(rows, key=lambda r: r["g_cq"])

    print("\n=== Does geometric difference predict advantage? ===")
    print(f"  Spearman rho(g_cq, delta) = {rho:+.3f}, p = {p:.4f}, n = {len(rows)}")
    print(f"  highest g_cq endpoint: {top['task']} (g={top['g_cq']:.2f}) delta={top['delta']:+.4f}")
    pos = sum(1 for d in ds if d > 0)
    print(f"  endpoints with any positive quantum delta: {pos}/{len(ds)}")

    if rho > 0 and p < 0.05:
        verdict = "g_CQ PREDICTS ADVANTAGE (theory holds on ADMET)"
    elif rho < 0 and p < 0.05:
        verdict = "g_CQ ANTI-PREDICTS ADVANTAGE"
    else:
        verdict = "g_CQ DOES NOT PREDICT ADVANTAGE (replicates arXiv:2607.20168, 2610.02636)"
    print(f"\nVERDICT: {verdict}")

    OUT.write_text(json.dumps({
        "design": {"nq": NQ, "alpha": ALPHA, "depth": DEPTH, "max_n": MAX_N,
                   "n_folds": N_FOLDS, "split": "Bemis-Murcko scaffold groups",
                   "lambda_gd": 0.05},
        "endpoints": rows,
        "spearman_rho": float(rho), "spearman_p": float(p), "n": len(rows),
        "positive_endpoints": int(pos),
        "highest_g_endpoint": top["task"],
        "verdict": verdict,
        # consumed by check_doc_claims.py guard 8; written by the script so that
        # re-running it regenerates the artifact byte-for-byte instead of
        # dropping a hand-added field (found by the provenance diff, 2026-11-28)
        "n_endpoint_cells": len(rows),
    }, indent=2), encoding="utf-8")
    print(f"wrote {OUT} ({time.time()-t0:.0f}s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
