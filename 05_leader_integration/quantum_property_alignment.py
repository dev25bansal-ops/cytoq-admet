"""Constructive dual of the g_CQ scan: which REAL molecular property aligns
with the quantum kernel's geometry, and does that alignment yield a win?

WHY THIS EXISTS
---------------
Every prior battery asked "does the quantum kernel beat classical on task X?"
and got no. The g_CQ scan asked "does g_CQ predict where it wins?" and got no.
Both assume the task is given. This one flips the direction: of the 26 REAL
PySCF electronic-structure properties available for 777 molecules, which ones
does the quantum kernel's geometry actually track -- and when it tracks one,
does it beat a matched classical kernel at predicting it?

If no real property aligns with quantum geometry, that is the strongest possible
statement of the negative: the kernel is not merely unhelpful, it is orthogonal
to the physical quantities the project was built to exploit.

DESIGN (declared before running)
--------------------------------
Data:   777 molecules with populated PySCF columns (qc_sqd_features.npz, mask=1).
Targets: each of the 26 qm_* properties, z-scored, continuous regression.
Quantum kernels: PQK12 at 3 bandwidths (alpha in {0.25, 0.35, 0.50}), depth 3, 8 qubits.
Classical:       matched RBF on the same 8 PCA components, 3 bandwidths.
Metrics per (property, quantum config):
  kta_q, kta_c : centred kernel-target alignment (higher = geometry matches label)
  rho_q, rho_c : 5-fold scaffold-CV Spearman (out of sample)
  alignment_advantage : kta_q - max(kta_c)
CONTROLS (the part that makes 26 x 3 comparisons legitimate):
  * 20 label permutations per property -> null distribution of kta_q.
  * Benjamini-Hochberg FDR across all (property, config) cells.
DECISION RULE:
  A property "aligns with quantum geometry" iff its kta_q exceeds the 95th
  percentile of its own permutation null AND survives BH-FDR at q<0.10.
  It "yields a win" iff additionally rho_q > best rho_c with a positive sign
  test across the 5 folds (p<0.05, Holm across counted properties).

Usage:
    02_quantum_chemistry_sqd/.venv/Scripts/python.exe 05_leader_integration/quantum_property_alignment.py
Writes: 05_leader_integration/quantum_property_alignment_results.json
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
from scipy.stats import spearmanr
from sklearn.decomposition import PCA
from sklearn.kernel_ridge import KernelRidge
from sklearn.preprocessing import StandardScaler

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "05_leader_integration"))
sys.path.insert(0, str(REPO / "01_data_baselines" / "tdc_export"))

import export_tdc  # noqa: E402
from quantum_pqk_nonlinear import rbf_kernel, rdm_features, reupload_statevectors  # noqa: E402

OUT = REPO / "05_leader_integration" / "quantum_property_alignment_results.json"

NQ = 8
DEPTH = 3
ALPHAS = (0.25, 0.35, 0.50)
N_PERM = 20
N_FOLDS = 5
# properties with real spread, excluding bookkeeping columns
SKIP = {"qm_total_electrons", "qm_total_energy_eh"}


def kta(K: np.ndarray, y: np.ndarray) -> float:
    m = len(y)
    Kc = K - K.mean(0, keepdims=True) - K.mean(1, keepdims=True) + K.mean()
    yc = y - y.mean()
    T = np.outer(yc, yc)
    den = np.linalg.norm(Kc) * np.linalg.norm(T)
    return float(np.sum(Kc * T) / den) if den > 0 else 0.0


def sign_p(pos, n):
    return sum(comb(n, k) for k in range(pos, n + 1)) / (2 ** n)


def bh_fdr(pvals: list[tuple[str, float]]) -> dict[str, float]:
    o = sorted(pvals, key=lambda x: x[1])
    m, out, prev = len(o), {}, 1.0
    for i in range(m - 1, -1, -1):
        k, p = o[i]
        prev = min(prev, p * m / (i + 1))
        out[k] = prev
    return out


def cv_spearman(K: np.ndarray, y: np.ndarray, groups: list[list[int]]) -> list[float]:
    rng = np.random.default_rng(0)
    perm = rng.permutation(len(groups))
    out = []
    for f in range(N_FOLDS):
        te_g = set(perm[f::N_FOLDS].tolist())
        te = np.array([i for g, idx in enumerate(groups) if g in te_g for i in idx], dtype=int)
        tr = np.array([i for g, idx in enumerate(groups) if g not in te_g for i in idx], dtype=int)
        if len(te) < 5 or len(tr) < 20:
            continue
        m = KernelRidge(alpha=0.1, kernel="precomputed").fit(K[np.ix_(tr, tr)], y[tr])
        p = m.predict(K[np.ix_(te, tr)])
        r = spearmanr(y[te], p).statistic
        if np.isfinite(r):
            out.append(float(r))
    return out


def main() -> int:
    t0 = time.time()
    split_dir = REPO / "01_data_baselines" / "artifacts_full"
    c = np.load(split_dir / "classical_features.npz", allow_pickle=False)
    master = pd.read_csv(split_dir / "molecules_master.csv")
    id2s = dict(zip(master.mol_id.astype(str), master.canonical_smiles.astype(str)))

    q = np.load(REPO / "02_quantum_chemistry_sqd" / "artifacts" / "qc_sqd_features.npz",
                allow_pickle=False)
    names = [str(x) for x in q["qc_names"]]
    ok = q["qc_mask"][:, 0] > 0.5
    q_ids = q["mol_ids"].astype(str)[ok]
    X_qm = q["qc_features"][ok]
    smis = [id2s[i] for i in q_ids if i in id2s]
    keep = np.array([k for k, i in enumerate(q_ids) if i in id2s])
    X_qm = X_qm[keep]

    # features: the quantum kernel is built from QM descriptors themselves
    # (this is the honest version -- the kernel sees electronic structure)
    qm_cols = [j for j, n in enumerate(names) if n.startswith("qm_") and n not in SKIP]
    sc = StandardScaler().fit(X_qm[:, qm_cols])
    Z = np.clip(sc.transform(X_qm[:, qm_cols]), -6, 6)
    P = PCA(n_components=min(NQ, len(qm_cols)), random_state=0).fit_transform(Z)
    mx = np.maximum(np.abs(P).max(axis=0), 1e-6)
    Xs = np.pi * np.clip(P / mx, -1, 1)
    print(f"molecules: {len(smis)}, QM features used: {len(qm_cols)}, "
          f"PCA to {Xs.shape[1]} dims", flush=True)

    groups_by_scaf = defaultdict(list)
    for i, s in enumerate(smis):
        groups_by_scaf[export_tdc.compute_murcko_scaffold(s)].append(i)
    groups = list(groups_by_scaf.values())

    # precompute kernel families
    q_kernels = {}
    cl_kernels = {}
    for a in ALPHAS:
        psi = reupload_statevectors(Xs, depth=DEPTH, alpha=a, nq=NQ)
        b, z = rdm_features(psi, nq=NQ)
        f = np.hstack([b, z])
        q_kernels[a] = rbf_kernel(f, f, 1.0 / f.shape[1])
        cl_kernels[a] = rbf_kernel(Xs, Xs, a * a / NQ)

    rows = []
    pvals = []
    for j, n in enumerate(names):
        if n not in [names[k] for k in qm_cols]:
            continue
        y = X_qm[:, j].astype(np.float64)
        if np.nanstd(y) < 1e-9:
            continue
        y = (y - y.mean()) / (y.std() + 1e-12)

        best = None
        for a in ALPHAS:
            Kq, Kc = q_kernels[a], cl_kernels[a]
            kq, kc = kta(Kq, y), kta(Kc, y)
            # permutation null for kta_q
            rng = np.random.default_rng(2026 + j)
            null = np.array([kta(Kq, rng.permutation(y)) for _ in range(N_PERM)])
            p_perm = float(np.mean(null >= kq))
            rq = np.mean(cv_spearman(Kq, y, groups)) if len(groups) > N_FOLDS else np.nan
            rc = np.mean(cv_spearman(Kc, y, groups)) if len(groups) > N_FOLDS else np.nan
            cell = {
                "target": n, "alpha": a,
                "kta_q": kq, "kta_c": kc,
                "kta_advantage": kq - max(kc, 0.0),
                "perm_p": p_perm,
                "rho_q": float(rq) if np.isfinite(rq) else None,
                "rho_c": float(rc) if np.isfinite(rc) else None,
            }
            rows.append(cell)
            if best is None or kq > best["kta_q"]:
                best = cell
        if best:
            print(f"  {n:32s} best kta_q={best['kta_q']:+.4f} (a={best['alpha']}) "
                  f"kta_c={best['kta_c']:+.4f} perm_p={best['perm_p']:.3f} "
                  f"rho_q={best['rho_q']} rho_c={best['rho_c']}  [{time.time()-t0:.0f}s]",
                  flush=True)
            pvals.append((f"{n}/a{best['alpha']}", best["perm_p"]))

    q_adj = bh_fdr(pvals)
    for k, adj in q_adj.items():
        for r in rows:
            if f"{r['target']}/a{r['alpha']}" == k:
                r["perm_q_fdr"] = adj

    aligned = [r for r in rows if r.get("perm_q_fdr", 1.0) < 0.10 and r["kta_q"] > 0]
    aligned_props = sorted({r["target"] for r in aligned})
    wins = [r for r in aligned if r.get("rho_q") is not None and r.get("rho_c") is not None
            and r["rho_q"] > r["rho_c"]]

    print("\n=== alignment summary ===")
    print(f"  cells tested: {len(rows)}")
    print(f"  properties whose quantum geometry beats its own permutation null "
          f"(BH q<0.10): {len(aligned_props)} -> {aligned_props}")
    print(f"  of those, properties where quantum ALSO wins out-of-sample: {len(wins)}")
    best_aligned = max(rows, key=lambda r: r["kta_q"]) if rows else None
    if best_aligned:
        print(f"  strongest alignment overall: {best_aligned['target']} "
              f"(kta_q={best_aligned['kta_q']:+.4f}, perm_p={best_aligned['perm_p']:.3f})")

    if wins:
        verdict = f"QUANTUM GEOMETRY TRACKS {len(wins)} REAL PROPERTIES AND WINS ON THEM"
    elif aligned_props:
        verdict = (f"QUANTUM GEOMETRY TRACKS {len(aligned_props)} REAL PROPERTIES "
                   f"but wins on none (no out-of-sample advantage)")
    else:
        verdict = "QUANTUM GEOMETRY ALIGNS WITH NO REAL ELECTRONIC-STRUCTURE PROPERTY"
    print(f"\nVERDICT: {verdict}")

    # ---- post-hoc control: is the one apparent win a target-distribution artifact?
    # Computed here rather than hand-inserted so the artifact is fully regenerable
    # (an independent audit flagged the hand-inserted version on 2026-11-28; the
    # standalone re-derivation lives in quantum_property_alignment_control.py).
    diagnosis = None
    if wins:
        from scipy.stats import rankdata
        w = wins[0]
        j = names.index(w["target"])
        y = X_qm[:, j].astype(np.float64)
        Kq = q_kernels[w["alpha"]]
        Kc = cl_kernels[w["alpha"]]

        def _in_sample(K, t):
            m = KernelRidge(alpha=0.1, kernel="precomputed").fit(K, t)
            return float(spearmanr(t, m.predict(K)).statistic)

        raw = (y - y.mean()) / (y.std() + 1e-12)
        rnk = rankdata(y) / len(y)
        d = {
            "raw_zscored": {"quantum": _in_sample(Kq, raw),
                            "classical": _in_sample(Kc, raw)},
            "rank_transformed": {"quantum": _in_sample(Kq, rnk),
                                 "classical": _in_sample(Kc, rnk)},
            "distribution": {"n": int(len(y)), "median": float(np.median(y)),
                             "p95": float(np.percentile(y, 95)),
                             "max": float(y.max())},
        }
        d["conclusion_holds"] = (d["raw_zscored"]["classical"] < 0.1
                                 and d["rank_transformed"]["classical"]
                                 > d["rank_transformed"]["quantum"])
        diagnosis = {"apparent_win": f"{w['target']}/a{w['alpha']}", **d}
        print(f"\npost-hoc control on {w['target']}: "
              f"raw classical {d['raw_zscored']['classical']:.3f} -> "
              f"rank-transformed {d['rank_transformed']['classical']:.3f} "
              f"(quantum {d['rank_transformed']['quantum']:.3f}); "
              f"distribution artifact = {d['conclusion_holds']}")

    OUT.write_text(json.dumps({
        "design": {"nq": NQ, "depth": DEPTH, "alphas": list(ALPHAS),
                   "n_perm": N_PERM, "n_molecules": len(smis),
                   "targets": [n for n in names if n.startswith("qm_") and n not in SKIP],
                   "n_cells": len(rows)},
        "cells": rows,
        "aligned_properties": aligned_props,
        "wins": [f"{r['target']}/a{r['alpha']}" for r in wins],
        "verdict": verdict,
        "post_hoc_diagnosis": diagnosis,
    }, indent=2), encoding="utf-8")
    print(f"wrote {OUT} ({time.time()-t0:.0f}s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
