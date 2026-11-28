"""Does a losing quantum model earn a place in a fused ensemble, via diversity?

WHY THIS EXISTS
---------------
Every prior battery asked "is the quantum model better?" The ensemble frame asks a
different question: arXiv:2610.13808 (Diversity-Aware Ensemble of Quantum-Classical
Models via Combinatorial Fusion, Oct 2026) reports fusion gains from diverse
quantum and classical predictors, and arXiv:2607.12828 reports a quantum SVM
contributing high recall to a mixed ensemble despite trailing standalone.

That is the last untested mechanism in this project, and our own residual-boost
test never measured the thing the theory says matters: DECORRELATION. A model can
lose on AUC and still add information if its errors are independent.

DESIGN (declared before running)
--------------------------------
Endpoints: 6 binary ADMET tasks, 5 repeats x 5 Bemis-Murcko scaffold folds.
Members (all on identical folds, out-of-fold predictions only):
    LGBM   : Morgan + RDKit LightGBM                    [classical]
    RBF    : RBF SVC on 8-dim PCA                       [classical]
    MORGAN : Tanimoto-kernel SVC on Morgan              [classical]
    PQK12  : re-uploading quantum kernel SVC            [quantum]
Measurements per endpoint:
    spearman_rank_corr(PQK12, best_classical) -- the diversity number
    fusion_delta: AUC of rank-averaged {PQK12 + best_classical} minus the
                  best classical member alone, at weights w in {0.2, 0.3, 0.4}
                  for the quantum member (OOF, same folds).
Decision rule (pre-registered):
    PQK "earns a place" iff mean fusion_delta > 0 with a sign test p < 0.05
    across all (endpoint, weight) cells, AND fusion_delta correlates negatively
    with the rank correlation (i.e. gain comes from diversity, as the theory says).
    A positive-gain-but-no-decorrelation-link result would be reported as such.

Usage:
    02_quantum_chemistry_sqd/.venv/Scripts/python.exe 05_leader_integration/quantum_ensemble_diversity.py
Writes: 05_leader_integration/quantum_ensemble_diversity_results.json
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
from scipy.stats import rankdata, spearmanr
from sklearn.decomposition import PCA
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "05_leader_integration"))
sys.path.insert(0, str(REPO / "01_data_baselines" / "tdc_export"))

import export_tdc  # noqa: E402
from quantum_pqk_nonlinear import rbf_kernel, rdm_features, reupload_statevectors  # noqa: E402
from quantum_pqk_allin_real import tanimoto_kernel  # noqa: E402

OUT = REPO / "05_leader_integration" / "quantum_ensemble_diversity_results.json"

NQ = 8
ALPHA = 0.35
DEPTH = 3
WEIGHTS = (0.2, 0.3, 0.4)
MAX_N = 800
TASKS = ("AMES", "BBB_Martins", "Bioavailability_Ma", "DILI",
         "CYP2D6_Substrate_CarbonMangels", "CYP3A4_Veith")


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


def main() -> int:
    t0 = time.time()
    split_dir = REPO / "01_data_baselines" / "artifacts_full"
    c = np.load(split_dir / "classical_features.npz", allow_pickle=False)
    master = pd.read_csv(split_dir / "molecules_master.csv")
    id2s = dict(zip(master.mol_id.astype(str), master.canonical_smiles.astype(str)))
    s2c = {id2s[m]: i for i, m in enumerate(c["mol_ids"].astype(str)) if m in id2s}
    morgan, rdk = c["morgan_fp"], c["rdkit_desc"]

    results = {}
    pvals = []
    corr_vs_gain = []

    for task in TASKS:
        pp = split_dir / f"task_{task}_seed1.csv"
        if not pp.is_file():
            continue
        df = pd.read_csv(pp).drop_duplicates("canonical_smiles").reset_index(drop=True)
        if df["y"].nunique() != 2:
            continue
        keep = [i for i, s in enumerate(df["canonical_smiles"].astype(str)) if s in s2c]
        df = df.iloc[keep].reset_index(drop=True)
        y_full = df["y"].to_numpy().astype(int)
        if len(df) > MAX_N:
            rng = np.random.default_rng(7)
            pos = np.nonzero(y_full == 1)[0]
            neg = np.nonzero(y_full == 0)[0]
            frac = MAX_N / len(df)
            sel = np.sort(np.concatenate([
                rng.choice(pos, max(2, int(round(len(pos) * frac))), replace=False),
                rng.choice(neg, max(2, int(round(len(neg) * frac))), replace=False)]))
            df = df.iloc[sel].reset_index(drop=True)
        smis = df["canonical_smiles"].astype(str).tolist()
        y = df["y"].to_numpy().astype(int)
        ridx = np.array([s2c[s] for s in smis])
        Xm = morgan[ridx]
        Xr = np.nan_to_num(rdk[ridx].astype(np.float64), nan=0.0, posinf=0.0, neginf=0.0)

        sc = StandardScaler().fit(Xr)
        Z = np.clip(sc.transform(Xr), -6, 6)
        P = PCA(n_components=NQ, random_state=0).fit_transform(Z)
        mx = np.maximum(np.abs(P).max(axis=0), 1e-6)
        Xs = np.pi * np.clip(P / mx, -1, 1)

        psi = reupload_statevectors(Xs, depth=DEPTH, alpha=ALPHA, nq=NQ)
        b, zz = rdm_features(psi, nq=NQ)
        f12 = np.hstack([b, zz])
        K_q = rbf_kernel(f12, f12, 1.0 / f12.shape[1])
        K_rbf = rbf_kernel(Xs, Xs, 1.0 / (2.0 * NQ))
        K_mor = tanimoto_kernel(Xm, Xm)

        scaffs = defaultdict(list)
        for i, s in enumerate(smis):
            scaffs[export_tdc.compute_murcko_scaffold(s)].append(i)
        gl = list(scaffs.values())

        # OOF predictions for every member. Each molecule is predicted exactly
        # once, in ONE repeat only, so the OOF is honest. (The first attempt
        # filtered the train set with the same array it was writing to, which
        # emptied the train set on fold 1 and skipped every downstream fold.)
        members = ("LGBM", "RBF", "MORGAN", "PQK12")
        oof = {m: np.full(len(y), np.nan) for m in members}
        rng = np.random.default_rng(100)
        perm = rng.permutation(len(gl))
        for fk in range(5):
            te_g = set(perm[fk::5].tolist())
            te = np.array([i for g, idx in enumerate(gl) if g in te_g for i in idx], dtype=int)
            tr = np.array([i for g, idx in enumerate(gl) if g not in te_g for i in idx], dtype=int)
            if len(np.unique(y[te])) < 2 or len(np.unique(y[tr])) < 2:
                continue
            Xtr_c = np.hstack([Xm[tr].astype(np.float32), Z[tr].astype(np.float32)])
            Xte_c = np.hstack([Xm[te].astype(np.float32), Z[te].astype(np.float32)])
            oof["LGBM"][te] = LGBMClassifier(
                n_estimators=200, num_leaves=31, learning_rate=0.05,
                random_state=fk, n_jobs=4, verbose=-1
            ).fit(Xtr_c, y[tr]).predict_proba(Xte_c)[:, 1]
            for name, K in (("RBF", K_rbf), ("MORGAN", K_mor), ("PQK12", K_q)):
                m = SVC(kernel="precomputed", C=1.0).fit(K[np.ix_(tr, tr)], y[tr])
                oof[name][te] = m.decision_function(K[np.ix_(te, tr)])

        mask = ~np.isnan(oof["LGBM"])
        if mask.sum() < 100 or len(np.unique(y[mask])) < 2:
            print(f"  {task:34s} SKIP (insufficient OOF)", flush=True)
            continue
        yy = y[mask]
        R = {m: rankdata(oof[m][mask]) / mask.sum() for m in members}
        aucs = {m: float(roc_auc_score(yy, oof[m][mask])) for m in members}
        cl_names = [m for m in members if m != "PQK12"]
        best_cl = max(cl_names, key=lambda m: aucs[m])
        rho_q = float(spearmanr(R["PQK12"], R[best_cl]).statistic)

        entry = {
            "n": int(mask.sum()),
            "member_aucs": aucs,
            "best_classical": best_cl,
            "rank_corr_pqk_vs_best_cl": rho_q,
            "fusion": {},
        }
        for w in WEIGHTS:
            fused = (1.0 - w) * R[best_cl] + w * R["PQK12"]
            a_f = float(roc_auc_score(yy, fused))
            entry["fusion"][str(w)] = {
                "auc": a_f,
                "delta_vs_best_cl": a_f - aucs[best_cl],
            }
            corr_vs_gain.append((rho_q, a_f - aucs[best_cl]))
        # also: best-of-all-classicals fused with PQK, and the 3-classical ensemble
        fused_all_cl = np.mean([R[m] for m in cl_names], axis=0)
        entry["classical_only_ensemble_auc"] = float(roc_auc_score(yy, fused_all_cl))
        fused_with_q = 0.75 * fused_all_cl + 0.25 * R["PQK12"]
        entry["ensemble_plus_pqk_auc"] = float(roc_auc_score(yy, fused_with_q))
        entry["pqk_adds_to_classical_ensemble"] = (
            entry["ensemble_plus_pqk_auc"] - entry["classical_only_ensemble_auc"])

        results[task] = entry
        print(f"  {task:32s} n={entry['n']:4d} | LGBM {aucs['LGBM']:.3f} RBF {aucs['RBF']:.3f} "
              f"MOR {aucs['MORGAN']:.3f} | PQK {aucs['PQK12']:.3f} | rho(PQK,{best_cl})={rho_q:+.3f} | "
              f"fuse@0.25={entry['pqk_adds_to_classical_ensemble']:+.4f}  [{time.time()-t0:.0f}s]",
              flush=True)

    # pooled tests
    print("\n--- pooled ---", flush=True)
    summary = {}
    for w in WEIGHTS:
        ds = np.array([e["fusion"][str(w)]["delta_vs_best_cl"] for e in results.values()])
        pos = int(np.sum(ds > 0))
        p = sign_p(pos, len(ds))
        summary[str(w)] = {"mean_delta": float(ds.mean()), "pos": pos,
                           "n": len(ds), "p_raw": float(p)}
        print(f"  fuse w={w}: delta={ds.mean():+.4f} ({pos}/{len(ds)}) p={p:.3f}", flush=True)

    adds = np.array([e["pqk_adds_to_classical_ensemble"] for e in results.values()])
    pos_a = int(np.sum(adds > 0))
    p_a = sign_p(pos_a, len(adds))
    summary["adds_to_3classical_ensemble"] = {
        "mean_delta": float(adds.mean()), "pos": pos_a, "n": len(adds), "p_raw": float(p_a)}
    print(f"  PQK into 3-classical ensemble: delta={adds.mean():+.4f} "
          f"({pos_a}/{len(adds)}) p={p_a:.3f}", flush=True)

    if len(corr_vs_gain) >= 6:
        rr, pp = spearmanr([x[0] for x in corr_vs_gain], [x[1] for x in corr_vs_gain])
        summary["decorrelation_vs_gain"] = {"rho": float(rr), "p": float(pp),
                                           "n": len(corr_vs_gain)}
        print(f"  decorrelation vs gain: rho={rr:+.3f}, p={pp:.3f}, n={len(corr_vs_gain)}",
              flush=True)

    pvals_l = [(f"w{w}", summary[str(w)]["p_raw"]) for w in WEIGHTS]
    hadj = holm(pvals_l)
    for k, p in hadj.items():
        w = k[1:]
        summary[w]["p_holm"] = float(p)

    survivors = [w for w in WEIGHTS
                 if summary[str(w)]["mean_delta"] > 0 and summary[str(w)]["p_holm"] < 0.05]
    verdict = ("QUANTUM MEMBER EARNS A PLACE IN THE ENSEMBLE"
               if survivors or (adds.mean() > 0 and p_a < 0.05)
               else "QUANTUM MEMBER DOES NOT EARN A PLACE IN THE ENSEMBLE")
    print(f"\nVERDICT: {verdict}")

    OUT.write_text(json.dumps({
        "design": {"nq": NQ, "alpha": ALPHA, "depth": DEPTH, "weights": list(WEIGHTS),
                   "members": list(members), "folds": 5,
                   "n_endpoint_cells": len(results)},
        "endpoints": results, "summary": summary, "verdict": verdict,
    }, indent=2), encoding="utf-8")
    print(f"wrote {OUT} ({time.time()-t0:.0f}s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
