"""Is the quantum kernel's increment quantum, or just kernel diversity?

WHY THIS EXISTS
---------------
The record's second bounded positive (2026-11-30) is that an SVM on
mean(Morgan/Tanimoto, PQK) beats an identically-structured SVM on
mean(Morgan/Tanimoto, RBF): +0.0431 AUC over four ADMET endpoints (79/80
cells), +0.0814 on DYRK1A (20/20). Before that claim is allowed to stand, it
must survive the strongest control we can build against it: kernel DIVERSITY.

Morgan/Tanimoto is a Jaccard-type kernel on counts. RBF is a smooth radial
kernel on the PCA coordinates. PQK is a different shape entirely -- but so are
Laplacian (L1, heavier tails) and polynomial (degree-3, captures interactions).
If either of those classical kernels recovers the same increment, the finding
is "a second kernel family adds ~0.04", NOT "a quantum kernel adds 0.04" --
and the record's new positive must be retracted to its true size.

This is also what the literature predicts. arXiv:2305.17707 (Quantum-Classical
Multiple Kernel Learning) finds that mixtures with simpler, fixed non-parametric
quantum kernels LOSE relative weight as the feature count grows, while trainable
quantum kernels gain. Our PQK is a fixed non-parametric kernel. If the
diversity control reproduces the increment, the record joins that paper's
conclusion from a third direction.

DESIGN (pre-registered before running)
--------------------------------------
Datasets:
  endpoints : BBB_Martins, hERG_Karim, PAMPA_NCATS, DILI (as in the
              attribution battery), 2 CV modes, 10 seeds
  dyrk1a    : the ChEMBL reconstruction (2,046 molecules, cached), same protocol

Arms, all SYMMETRIC -- one fixed natural scale per kernel, one nested C:
  MKL-q   mean(Tanimoto, PQK)        -- the reported positive
  MKL-rbf mean(Tanimoto, RBF)        -- the original comparator
  MKL-lap mean(Tanimoto, Laplacian)  -- diversity control 1 (L1 kernel)
  MKL-poly mean(Tanimoto, poly3)     -- diversity control 2 (degree-3 kernel)
All share: folds, train-only PCA (7 dims), inner-split C selection in
{0.1, 1, 10}, mean-normalised kernel averaging. NO gradient boosting -- this
battery isolates the kernel question and deliberately drops the strongest
classical arm, which the attribution battery already showed wins.

Rules (declared before running):
  D1  MKL-q - MKL-rbf         must reproduce the reported increment
  D2  MKL-q - max(rbf, lap, poly)   per cell, the diversity-corrected delta
  D3  MKL-lap - MKL-rbf and MKL-poly - MKL-rbf   how much diversity alone buys
VERDICT (both datasets must agree):
  D2 > 0 with sign p < 0.05 on BOTH datasets -> the increment is quantum, not
     diversity, and the second positive stands as stated.
  Otherwise -> the increment belongs to kernel diversity; the record's second
     positive is retracted to "a differently-shaped second kernel adds ~0.04
     regardless of whether it is quantum" and the D2 number becomes the claim.

WHAT THIS CANNOT SHOW
---------------------
- It bounds the claim to the kernels tested: another classical family (graph
  diffusion, spectrum kernels) could do better or worse; that is stated, not
  exhausted.
- Same PQK parameterization as everywhere in this record (depth 3, alpha 0.40).
- No GB arm: this is not a statement about beating gradient boosting, only
  about the attribution of the reported increment.

Usage:
    02_quantum_chemistry_sqd/.venv/Scripts/python.exe 05_leader_integration/quantum_mkl_diversity.py
Writes: 05_leader_integration/quantum_mkl_diversity_results.json
"""
from __future__ import annotations

import os as _os
for _v in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS",
           "VECLIB_MAXIMUM_THREADS"):
    _os.environ.setdefault(_v, "1")
_os.environ.setdefault("OMP_NUM_THREADS", "4")

import json
import sys
import time
from collections import defaultdict
from math import comb
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "05_leader_integration"))
sys.path.insert(0, str(REPO / "01_data_baselines" / "tdc_export"))
sys.path.insert(0, str(REPO / "01_data_baselines" / "classical_anchor"))

import export_tdc  # noqa: E402
from quantum_pqk_nonlinear import rdm_features, reupload_statevectors  # noqa: E402
from featurize_classical import featurize_smiles  # noqa: E402

L = REPO / "05_leader_integration"
SPLITS = REPO / "01_data_baselines" / "artifacts_full"
DYRK_CACHE = L / "dyrk1a_chembl_ic50.json"
OUT = L / "quantum_mkl_diversity_results.json"

ENDPOINTS = ("BBB_Martins", "hERG_Karim", "PAMPA_NCATS", "DILI")
MODES = ("scaffold", "stratified")
N_SEEDS = 10
N_FOLDS = 5
NQ = 7
QCAP = 1200
CS = (0.1, 1.0, 10.0)
PQK_GAMMA_DENOM = 3 * NQ + NQ * (NQ - 1) // 2
ACTIVE_PIC50 = 6.0


def sign_p(pos: int, n: int) -> float:
    if n == 0:
        return 1.0
    return sum(comb(n, k) for k in range(pos, n + 1)) / (2 ** n)


def tanimoto(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    A = A.astype(np.float32)
    B = B.astype(np.float32)
    ab = A @ B.T
    den = A.sum(1)[:, None] + B.sum(1)[None, :] - ab
    return np.where(den > 0, ab / np.maximum(den, 1e-9), 0.0).astype(np.float64)


def rbf(A: np.ndarray, B: np.ndarray, gamma: float) -> np.ndarray:
    d2 = np.sum(A ** 2, 1)[:, None] + np.sum(B ** 2, 1)[None, :] - 2.0 * A @ B.T
    return np.exp(-gamma * np.maximum(d2, 0.0))


def laplacian(A: np.ndarray, B: np.ndarray, gamma: float) -> np.ndarray:
    d1 = np.sum(np.abs(A[:, None, :] - B[None, :, :]), axis=2)
    return np.exp(-gamma * d1)


def poly3(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    """Degree-3 inhomogeneous polynomial kernel, cosine-normalised (handles A != B)."""
    K = (1.0 + (A @ B.T) / A.shape[1]) ** 3
    dA = np.sqrt(np.maximum(np.sum(A * A, axis=1), 1e-12))
    dB = np.sqrt(np.maximum(np.sum(B * B, axis=1), 1e-12))
    return K / np.outer(dA, dB)


def arm_auc(Ktr, Kte, ytr, yte, itr, iva) -> float:
    best, bestC = -np.inf, CS[0]
    for C in CS:
        m = SVC(kernel="precomputed", C=C).fit(Ktr[np.ix_(itr, itr)], ytr[itr])
        s = roc_auc_score(ytr[iva], m.decision_function(Ktr[np.ix_(iva, itr)]))
        if s > best:
            best, bestC = s, C
    m = SVC(kernel="precomputed", C=bestC).fit(Ktr, ytr)
    return float(roc_auc_score(yte, m.decision_function(Kte)))


def mean_normalised(Km: np.ndarray, Kc: np.ndarray) -> np.ndarray:
    sm, sc = max(Km.mean(), 1e-9), max(Kc.mean(), 1e-9)
    return 0.5 * (Km / sm + Kc / sc)


def evaluate_fold(Ztr, Zte, Mtr, Mte, ytr, yte, seed) -> dict[str, float]:
    inner = StratifiedKFold(3, shuffle=True, random_state=seed)
    itr, iva = next(iter(inner.split(Ztr, ytr)))
    g_rbf = 1.0 / (2 * NQ)
    g_lap = 1.0 / NQ
    g_pqk = 1.0 / PQK_GAMMA_DENOM
    mx = np.maximum(np.abs(Ztr).max(axis=0), 1e-9)
    ptr = reupload_statevectors(np.pi * np.clip(Ztr / mx, -1, 1),
                                depth=3, alpha=0.40, nq=NQ)
    pte = reupload_statevectors(np.pi * np.clip(Zte / mx, -1, 1),
                                depth=3, alpha=0.40, nq=NQ)
    btr, ztr_ = rdm_features(ptr, nq=NQ)
    bte, zte_ = rdm_features(pte, nq=NQ)
    Ftr = np.hstack([btr, ztr_])
    Fte = np.hstack([bte, zte_])

    Mm = tanimoto(Mtr, Mtr)
    Mm_te = tanimoto(Mte, Mtr)
    blocks = {
        "q":    (rbf(Ftr, Ftr, g_pqk), rbf(Fte, Ftr, g_pqk)),
        "rbf":  (rbf(Ztr, Ztr, g_rbf), rbf(Zte, Ztr, g_rbf)),
        "lap":  (laplacian(Ztr, Ztr, g_lap), laplacian(Zte, Ztr, g_lap)),
        "poly": (poly3(Ztr, Ztr), poly3(Zte, Ztr)),
    }
    out = {}
    for name, (K, K_te) in blocks.items():
        out[name] = arm_auc(mean_normalised(Mm, K), mean_normalised(Mm_te, K_te),
                            ytr, yte, itr, iva)
    return out


def prepare_folds(smiles, y_all, Xall, morg, scaff, mode, seed):
    rng = np.random.default_rng(seed)
    if mode == "scaffold":
        groups = defaultdict(list)
        for i, s in enumerate(scaff):
            groups[str(s)].append(i)
        group_vals = list(groups.values())
        order = rng.permutation(len(group_vals))
        folds = [[] for _ in range(N_FOLDS)]
        for k, gi in enumerate(order):
            folds[k % N_FOLDS].extend(group_vals[gi])
        fold_idx = [np.asarray(f, dtype=np.int64) for f in folds]
    else:
        skf = StratifiedKFold(N_FOLDS, shuffle=True, random_state=seed)
        fold_idx = [te.astype(np.int64) for _, te in skf.split(Xall, y_all)]
    if len(y_all) > QCAP:
        keep = np.sort(rng.choice(len(y_all), QCAP, replace=False)).astype(np.int64)
    else:
        keep = np.arange(len(y_all), dtype=np.int64)
    pos_of = -np.ones(len(y_all), dtype=np.int64)
    pos_of[keep] = np.arange(len(keep), dtype=np.int64)
    fold_idx = [f[f >= 0] for f in (pos_of[np.intersect1d(f, keep)] for f in fold_idx)]
    return fold_idx, keep


def run_dataset(name: str, smiles, y_all, Xall, morg, scaff, cells) -> None:
    print(f"\n{name}: n={len(y_all)} pos={int(y_all.sum())}", flush=True)
    for mode in MODES:
        for seed in range(N_SEEDS):
            fold_idx, keep = prepare_folds(smiles, y_all, Xall, morg, scaff, mode, seed)
            y = y_all[keep]
            Xk = Xall[keep]
            Mk = morg[keep]
            t0 = time.time()
            per = defaultdict(list)
            for fk in range(N_FOLDS):
                te = fold_idx[fk]
                tr = np.concatenate([fold_idx[j] for j in range(N_FOLDS)
                                     if j != fk])
                if len(np.unique(y[te])) < 2 or len(np.unique(y[tr])) < 2:
                    continue
                sc = StandardScaler().fit(Xk[tr])
                pca = PCA(n_components=NQ, random_state=seed).fit(sc.transform(Xk[tr]))
                Ztr = pca.transform(sc.transform(Xk[tr]))
                Zte = pca.transform(sc.transform(Xk[te]))
                r = evaluate_fold(Ztr, Zte, Mk[tr], Mk[te], y[tr], y[te], seed)
                for k, v in r.items():
                    per[k].append(v)
            if not per.get("q"):
                continue
            aucs = {f"mkl_{k}": float(np.mean(v)) for k, v in per.items()}
            best_classical = max(aucs["mkl_rbf"], aucs["mkl_lap"], aucs["mkl_poly"])
            row = {"dataset": name, "mode": mode, "seed": seed, **aucs,
                   "best_classical": best_classical,
                   "D1_q_minus_rbf": aucs["mkl_q"] - aucs["mkl_rbf"],
                   "D2_q_minus_best": aucs["mkl_q"] - best_classical,
                   "D3_lap_minus_rbf": aucs["mkl_lap"] - aucs["mkl_rbf"],
                   "D3_poly_minus_rbf": aucs["mkl_poly"] - aucs["mkl_rbf"]}
            cells.append(row)
            print(f"  {name:10s} {mode:10s} s{seed:2d}  q {aucs['mkl_q']:.4f} "
                  f"rbf {aucs['mkl_rbf']:.4f} lap {aucs['mkl_lap']:.4f} "
                  f"poly {aucs['mkl_poly']:.4f} | D2 {row['D2_q_minus_best']:+.4f} "
                  f"[{time.time()-t0:.0f}s]", flush=True)


def load_endpoints():
    c = np.load(SPLITS / "classical_features.npz", allow_pickle=False)
    master = pd.read_csv(SPLITS / "molecules_master.csv")
    id2s = dict(zip(master.mol_id.astype(str), master.canonical_smiles.astype(str)))
    s2row = {id2s[m]: i for i, m in enumerate(c["mol_ids"].astype(str)) if m in id2s}
    for task in ENDPOINTS:
        src = next(iter(sorted(SPLITS.glob(f"task_{task}_seed*.csv"))), None)
        if src is None:
            continue
        df = pd.read_csv(src)[["canonical_smiles", "y"]].drop_duplicates(
            "canonical_smiles", keep="first")
        df = df[df["canonical_smiles"].isin(s2row)].reset_index(drop=True)
        if len(df) < 400:
            continue
        smiles = df["canonical_smiles"].tolist()
        y = (df["y"].to_numpy() >= 0.5).astype(np.int64)
        idx = np.array([s2row[s] for s in smiles])
        rdk = np.nan_to_num(c["rdkit_desc"][idx].astype(np.float64),
                            nan=0.0, posinf=0.0, neginf=0.0)
        morgan = c["morgan_fp"][idx].astype(np.float64)
        Xall = np.hstack([rdk, morgan])
        scaff = np.array([export_tdc.compute_murcko_scaffold(s) for s in smiles])
        yield task, smiles, y, Xall, morgan, scaff


def load_dyrk1a():
    d = json.loads(DYRK_CACHE.read_text(encoding="utf-8"))
    by: dict[str, list[float]] = defaultdict(list)
    from rdkit import Chem, RDLogger
    RDLogger.DisableLog("rdApp.*")
    for a in d["activities"]:
        v = a.get("standard_value")
        if not v or not a.get("canonical_smiles") or a.get("standard_units") != "nM":
            continue
        try:
            val = float(v)
        except (TypeError, ValueError):
            continue
        if val <= 0:
            continue
        mol = Chem.MolFromSmiles(a["canonical_smiles"])
        if mol is None:
            continue
        by[Chem.MolToSmiles(mol)].append(-np.log10(val * 1e-9))
    smiles = sorted(by)
    y = np.array([1 if float(np.median(by[s])) >= ACTIVE_PIC50 else 0 for s in smiles],
                 dtype=np.int64)
    morgan, rdk, _names = featurize_smiles(smiles, n_desc=200)
    morgan = morgan.astype(np.float64)
    rdk = rdk.astype(np.float64)
    Xall = np.hstack([rdk, morgan])
    scaff = np.array([export_tdc.compute_murcko_scaffold(s) for s in smiles])
    return "dyrk1a", smiles, y, Xall, morgan, scaff


def summarise(cells, key):
    v = [c0[key] for c0 in cells]
    pos = int(sum(1 for x in v if x > 0))
    return {"mean_delta": float(np.mean(v)) if v else None,
            "pos": pos, "n": len(v),
            "p": sign_p(pos, len(v)) if v else None}


def main() -> int:
    t0 = time.time()
    cells: list[dict] = []
    for name, smiles, y, Xall, morgan, scaff in load_endpoints():
        run_dataset(name, smiles, y, Xall, morgan, scaff, cells)
    name, smiles, y, Xall, morgan, scaff = load_dyrk1a()
    run_dataset(name + " (DYRK1A)", smiles, y, Xall, morgan, scaff, cells)

    n_cells = len(cells)
    out = {"run": "2026-11-30",
           "question": ("Is the record's quantum-kernel increment (vs an "
                        "identically-structured classical kernel) quantum "
                        "signal, or kernel diversity?"),
           "design": {"endpoints": list(ENDPOINTS), "dyrk1a": True,
                      "modes": list(MODES), "seeds": N_SEEDS, "folds": N_FOLDS,
                      "nq": NQ, "cap": QCAP, "Cs": list(CS),
                      "arms": ["MKL-q (PQK)", "MKL-rbf", "MKL-lap", "MKL-poly"],
                      "note_no_gb": "gradient boosting deliberately excluded: "
                                    "this battery isolates kernel attribution",
                      "cells": n_cells},
           "cells": cells,
           "n_cells": n_cells,
           "D1_endpoints": None,
           "D2_endpoints": None,
           "D3_lap_endpoints": None,
           "D3_poly_endpoints": None,
           "D1_dyrk1a": None,
           "D2_dyrk1a": None,
           "D3_lap_dyrk1a": None,
           "D3_poly_dyrk1a": None}

    endpoints_cells = [c for c in cells if c["dataset"] != "dyrk1a (DYRK1A)"]
    dyrk1a_cells = [c for c in cells if c["dataset"].startswith("dyrk1a")]
    out["D1_endpoints"] = summarise(endpoints_cells, "D1_q_minus_rbf")
    out["D2_endpoints"] = summarise(endpoints_cells, "D2_q_minus_best")
    out["D3_lap_endpoints"] = summarise(endpoints_cells, "D3_lap_minus_rbf")
    out["D3_poly_endpoints"] = summarise(endpoints_cells, "D3_poly_minus_rbf")
    out["D1_dyrk1a"] = summarise(dyrk1a_cells, "D1_q_minus_rbf")
    out["D2_dyrk1a"] = summarise(dyrk1a_cells, "D2_q_minus_best")
    out["D3_lap_dyrk1a"] = summarise(dyrk1a_cells, "D3_lap_minus_rbf")
    out["D3_poly_dyrk1a"] = summarise(dyrk1a_cells, "D3_poly_minus_rbf")

    def passes(s):
        return (s["mean_delta"] is not None and s["mean_delta"] > 0
                and s["p"] < 0.05)

    survives = passes(out["D2_endpoints"]) and passes(out["D2_dyrk1a"])
    out["quantum_increment_survives_diversity"] = bool(survives)
    out["verdict"] = (
        "the quantum kernel's increment survives the diversity control on both "
        "datasets: it is not merely a second-kernel effect"
        if survives else
        "the increment does not survive the diversity control: a Laplacian or "
        "polynomial second kernel recovers as much or more, so the reported "
        "gain belongs to kernel diversity, not to the quantum kernel")
    OUT.write_text(json.dumps(out, indent=1, default=float), encoding="utf-8")
    print("\n--- summary ---")
    for lab in ("endpoints", "dyrk1a"):
        for k in ("D1", "D2", "D3_lap", "D3_poly"):
            s = out[f"{k}_{lab}"]
            print(f"  {lab:9s} {k:8s}: {s['mean_delta']:+.4f} "
                  f"({s['pos']}/{s['n']}) p={s['p']:.4f}")
    print(f"VERDICT: {out['verdict']}")
    print(f"wrote {OUT}  ({time.time()-t0:.0f}s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())