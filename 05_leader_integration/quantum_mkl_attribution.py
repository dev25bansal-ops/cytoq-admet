"""Is the QMKL QSAR advantage the quantum kernel, or the multiple-kernel structure?

WHY THIS EXISTS
---------------
2026-11-30 sweep of the quantum-drug-discovery literature (arxiv API) found the
largest claimed ADMET-adjacent advantage in this project's reading:

  arXiv:2607.11701 (Q²SAR) -- "Quantum Multiple Kernel Learning ... AUC 0.8750
  versus 0.8037 for gradient boosting" on a DYRK1A QSAR benchmark. +0.071 AUC.

Its abstract reports no dataset size, no splits, no seeds, no kernel
specification, and no code. Its companion literature, arXiv:2606.21213
(QBioFusion-QSAR), independently reports the same shape this record keeps
finding: a QMKL win on one five-fold run that "did not exceed Morgan/Tanimoto
on mean MCC" across ten random partitions, with paired bootstrap intervals
spanning zero. Two papers, same area, one claiming +0.071, one finding zero
under repetition -- and neither isolates WHICH part of the multiple-kernel
does the work.

That joint is exactly what this record measures. QMKL combines a quantum
kernel with something classical. Beating gradient boosting shows multiple-kernel
learning helps; it does not show the quantum kernel contributes. The record's
own PQK batteries already found real-endpoint PQK losing to matched classical
(324-molecule MP2: rho -0.11 to -0.45; electronic proxy: +0.002). What was never
run is the clean decomposition:

  GB     gradient boosting on full 2D features          (Q²SAR's comparator)
  MKL-c  SVM on mean(Morgan/Tanimoto, classical RBF)    (multiple kernels, NO quantum)
  MKL-q  SVM on mean(Morgan/Tanimoto, PQK)              (Q²SAR's structure)

with identical folds, identical nested C selection, identical data.

PRE-REGISTERED QUESTIONS (declared before running)
--------------------------------------------------
R1  Q²SAR replication : delta(MKLq - GB) > 0, sign p < 0.05, >=70% cells positive.
R2  Quantum attribution: delta(MKLq - MKLc) > 0, sign p < 0.05.
R3  Partition robustness (QBioFusion's lesson): any R1 win must hold in >= 8 of
    10 partition seeds per endpoint; per-seed deltas are reported regardless.
R4  Decomposition: delta(MKLc - GB). If MKLc captures the same delta as MKLq,
    the effect is the multiple-kernel structure, not the quantum kernel.

VERDICT RULE: the Q²SAR advantage "survives" iff R1 AND R2 both pass. R1
passing with R2 failing means the quantum kernel contributes nothing and the
win -- if real -- belongs to the classical kernel composition.

DESIGN
------
Endpoints: 4 binary ADMET tasks with n >= 400 in the committed matrix --
  BBB_Martins (QBioFusion territory), hERG_Karim (largest n), PAMPA_NCATS,
  DILI -- all real TDC labels, official pools.
Features: the committed 2048-bit Morgan + 200 RDKit block. Per fold:
  - PCA to 7 dims on TRAIN ONLY (all arms consume the same 7 coords)
  - PQK: re-uploading statevectors (depth 3, alpha 0.40, 7 qubits, n=1200 cap
    for statevector cost; subsample by seed when larger), RDM features (42),
    RBF kernel (gamma = 1/42) -- the record's standard PQK.
  - classical kernel: RBF over the same 7 PCA dims, gamma matched (1/(2*7)).
  - Morgan kernel: Tanimoto over the 2048-bit fingerprint.
CV: two modes, both reported --
  scaffold (Bemis-Murcko)  : the project's stricter standard, primary
  stratified               : the papers' (unstated but customary) protocol, secondary
10 partition seeds x 5 folds per endpoint per mode.
Readout: SVC(kernel=precomputed), C in {0.1, 1, 10} chosen on an inner 3-fold
of the training fold (nested). GB: LGBM on full 2D features, same folds.
Cells: one per (endpoint, mode, seed) = 4 x 2 x 10 = 80 cells.

WHAT THIS CANNOT SHOW
---------------------
- The DYRK1A dataset is not public in Q²SAR's abstract; this tests the CLAIM's
  structure on different, fully-reported data, not their exact numbers.
- n=1200 statevector cap subsamples hERG/PAMPA pools; every arm sees the same
  subsample.
- One PQK parameterization, as everywhere in this record.

Usage:
    02_quantum_chemistry_sqd/.venv/Scripts/python.exe 05_leader_integration/quantum_mkl_attribution.py
Writes: 05_leader_integration/quantum_mkl_attribution_results.json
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

import export_tdc  # noqa: E402
from quantum_pqk_nonlinear import rdm_features, reupload_statevectors  # noqa: E402

try:
    from lightgbm import LGBMClassifier
except Exception:                                    # pragma: no cover
    LGBMClassifier = None

SPLITS = REPO / "01_data_baselines" / "artifacts_full"
OUT = REPO / "05_leader_integration" / "quantum_mkl_attribution_results.json"

ENDPOINTS = ("BBB_Martins", "hERG_Karim", "PAMPA_NCATS", "DILI")
MODES = ("scaffold", "stratified")
N_SEEDS = 10
N_FOLDS = 5
NQ = 7
QCAP = 1200            # statevector budget; pools larger than this are subsampled
CS = (0.1, 1.0, 10.0)
PQK_GAMMA_DENOM = 3 * NQ + NQ * (NQ - 1) // 2     # 42 = RDM width


def sign_p(pos: int, n: int) -> float:
    if n == 0:
        return 1.0
    return sum(comb(n, k) for k in range(pos, n + 1)) / (2 ** n)


def tanimoto(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    A = A.astype(np.float32)
    B = B.astype(np.float32)
    ab = A @ B.T
    aa = A.sum(1)[:, None]
    bb = B.sum(1)[None, :]
    den = aa + bb - ab
    return np.where(den > 0, ab / np.maximum(den, 1e-9), 0.0).astype(np.float64)


def rbf(A: np.ndarray, B: np.ndarray, gamma: float) -> np.ndarray:
    d2 = (np.sum(A ** 2, 1)[:, None] + np.sum(B ** 2, 1)[None, :] - 2.0 * A @ B.T)
    return np.exp(-gamma * np.maximum(d2, 0.0))


def svc_auc(Ktr: np.ndarray, Kva: np.ndarray, Kte: np.ndarray,
            ytr: np.ndarray, yva: np.ndarray, yte: np.ndarray) -> float:
    """Nested C selection on (tr, va), scored once on te."""
    best, cfg = -np.inf, CS[0]
    for C in CS:
        m = SVC(kernel="precomputed", C=C).fit(Ktr, ytr)
        s = roc_auc_score(yva, m.decision_function(Kva))
        if s > best:
            best, cfg = s, C
    m = SVC(kernel="precomputed", C=cfg).fit(Ktr, ytr)
    return float(roc_auc_score(yte, m.decision_function(Kte)))


def main() -> int:
    t0 = time.time()
    c = np.load(SPLITS / "classical_features.npz", allow_pickle=False)
    master = pd.read_csv(SPLITS / "molecules_master.csv")
    id2s = dict(zip(master.mol_id.astype(str), master.canonical_smiles.astype(str)))
    s2row = {id2s[m]: i for i, m in enumerate(c["mol_ids"].astype(str)) if m in id2s}
    morgan = c["morgan_fp"]
    rdk = c["rdkit_desc"]

    cells = []
    for task in ENDPOINTS:
        src = next(iter(sorted(SPLITS.glob(f"task_{task}_seed*.csv"))), None)
        if src is None:
            continue
        df = pd.read_csv(src)[["canonical_smiles", "y"]].drop_duplicates(
            "canonical_smiles", keep="first")
        df = df[df["canonical_smiles"].isin(s2row)].reset_index(drop=True)
        if len(df) < 400:
            print(f"{task}: pool {len(df)} < 400, skipped", flush=True)
            continue
        smiles = df["canonical_smiles"].tolist()
        y_all = (df["y"].to_numpy() >= 0.5).astype(np.int64)
        idx = np.array([s2row[s] for s in smiles])
        Xall = np.hstack([np.nan_to_num(rdk[idx].astype(np.float64),
                                        nan=0.0, posinf=0.0, neginf=0.0),
                          morgan[idx].astype(np.float32).astype(np.float64)])
        morg = morgan[idx].astype(np.float64)
        scaff = np.array([export_tdc.compute_murcko_scaffold(s) for s in smiles])
        print(f"\n{task}: n={len(y_all)} pos={int(y_all.sum())}", flush=True)

        for mode in MODES:
            for seed in range(N_SEEDS):
                rng = np.random.default_rng(seed)
                if mode == "scaffold":
                    groups = defaultdict(list)
                    for i, s in enumerate(scaff):
                        groups[s].append(i)
                    # groups.values(), NOT groups[gi]: indexing a string-keyed
                    # defaultdict with an int key silently CREATES an empty list
                    # for that key and returns it -- every fold came out empty and
                    # every fold was skipped by the class-balance check
                    group_vals = list(groups.values())
                    order = rng.permutation(len(group_vals))
                    folds = [[] for _ in range(N_FOLDS)]
                    for k, gi in enumerate(order):
                        folds[k % N_FOLDS].extend(group_vals[gi])
                    fold_idx = [np.asarray(f, dtype=np.int64) for f in folds]
                else:
                    skf = StratifiedKFold(N_FOLDS, shuffle=True, random_state=seed)
                    fold_idx = [te.astype(np.int64) for _, te in skf.split(Xall, y_all)]

                # cap by subsample, identical across arms. fold_idx holds ORIGINAL
                # row indices; after subselecting we must remap them to positions
                # within the kept subset, or y[te] indexes past the end.
                if len(y_all) > QCAP:
                    keep = np.sort(rng.choice(len(y_all), QCAP, replace=False))
                    keep = keep.astype(np.int64)
                else:
                    keep = np.arange(len(y_all), dtype=np.int64)
                pos_of = -np.ones(len(y_all), dtype=np.int64)
                pos_of[keep] = np.arange(len(keep), dtype=np.int64)
                y = y_all[keep]
                Xk = Xall[keep]
                Mk = morg[keep]
                fold_idx = [pos_of[np.intersect1d(f, keep)]
                            for f in fold_idx]
                fold_idx = [f[f >= 0] for f in fold_idx]

                d_gb = []
                for fk in range(N_FOLDS):
                    te = fold_idx[fk]
                    tr = np.concatenate([fold_idx[j] for j in range(N_FOLDS)
                                         if j != fk])
                    if len(np.unique(y[te])) < 2 or len(np.unique(y[tr])) < 2:
                        continue
                    # train-only PCA, shared by every kernel arm
                    sc = StandardScaler().fit(Xk[tr])
                    pca = PCA(n_components=NQ, random_state=seed).fit(
                        sc.transform(Xk[tr]))
                    Ztr = pca.transform(sc.transform(Xk[tr]))
                    Zte = pca.transform(sc.transform(Xk[te]))
                    inner = StratifiedKFold(3, shuffle=True, random_state=seed)
                    itr, iva = next(iter(inner.split(Ztr, y[tr])))

                    # kernel blocks; every matrix is (rows x train-cols)
                    Mm = tanimoto(Mk[tr], Mk[tr])
                    Mm_te = tanimoto(Mk[te], Mk[tr])
                    Kr = rbf(Ztr, Ztr, 1.0 / (2 * NQ))
                    Kr_te = rbf(Zte, Ztr, 1.0 / (2 * NQ))
                    gq = 1.0 / PQK_GAMMA_DENOM
                    mx = np.maximum(np.abs(Ztr).max(axis=0), 1e-9)
                    ptr = reupload_statevectors(np.pi * np.clip(Ztr / mx, -1, 1),
                                                depth=3, alpha=0.40, nq=NQ)
                    pte = reupload_statevectors(np.pi * np.clip(Zte / mx, -1, 1),
                                                depth=3, alpha=0.40, nq=NQ)
                    btr, ztr_ = rdm_features(ptr, nq=NQ)
                    bte, zte_ = rdm_features(pte, nq=NQ)
                    Ftr = np.hstack([btr, ztr_])
                    Fte = np.hstack([bte, zte_])
                    Kq = rbf(Ftr, Ftr, gq)
                    Kq_te = rbf(Fte, Ftr, gq)

                    def mk(Km, Kc, Km_te, Kc_te):
                        # average of mean-normalised kernels
                        sm, sc_ = max(Km.mean(), 1e-9), max(Kc.mean(), 1e-9)
                        return (0.5 * (Km / sm + Kc / sc_),
                                0.5 * (Km_te / sm + Kc_te / sc_))

                    Kc_tr, Kc_te = mk(Mm, Kr, Mm_te, Kr_te)
                    Kq_tr, Kq_te = mk(Mm, Kq, Mm_te, Kq_te)

                    def svc_auc(Ktr, Kte):
                        best, bestC = -np.inf, CS[0]
                        for C in CS:
                            m = SVC(kernel="precomputed", C=C).fit(
                                Ktr[np.ix_(itr, itr)], y[tr][itr])
                            s = roc_auc_score(y[tr][iva],
                                              m.decision_function(Ktr[np.ix_(iva, itr)]))
                            if s > best:
                                best, bestC = s, C
                        m = SVC(kernel="precomputed", C=bestC).fit(Ktr, y[tr])
                        return float(roc_auc_score(y[te], m.decision_function(Kte)))

                    mcl = svc_auc(Kc_tr, Kc_te)
                    mql = svc_auc(Kq_tr, Kq_te)
                    gbm = LGBMClassifier(n_estimators=300, num_leaves=31,
                                         learning_rate=0.05, n_jobs=4,
                                         random_state=seed, verbose=-1).fit(
                        Xk[tr], y[tr])
                    gb = float(roc_auc_score(y[te],
                                             gbm.predict_proba(Xk[te])[:, 1]))
                    d_gb.append((mql, mcl, gb))
                if not d_gb:
                    continue
                q = np.array([x[0] for x in d_gb]); cl = np.array([x[1] for x in d_gb])
                gb_ = np.array([x[2] for x in d_gb]).astype(float)
                row = {"task": task, "mode": mode, "seed": seed,
                       "mkl_q": float(q.mean()), "mkl_c": float(cl.mean()),
                       "gb": float(gb_.mean()),
                       "delta_mql_minus_gb": float((q - gb_).mean()),
                       "delta_mqc_minus_gb": float((cl - gb_).mean()),
                       "delta_mql_minus_mqlc": float((q - cl).mean())}
                cells.append(row)
                print(f"  {task:14s} {mode:10s} s{seed:2d}  MKLq {row['mkl_q']:.4f} "
                      f"MKLc {row['mkl_c']:.4f} GB {row['gb']:.4f} | "
                      f"q-gb {row['delta_mql_minus_gb']:+.4f} c-gb {row['delta_mqc_minus_gb']:+.4f} "
                      f"q-c {row['delta_mql_minus_mqlc']:+.4f}  [{time.time()-t0:.0f}s]",
                      flush=True)

    def summarise(key: str) -> dict:
        v = [c[key] for c in cells]
        pos = int(sum(1 for x in v if x > 0))
        return {"mean_delta": float(np.mean(v)) if v else None,
                "pos": pos, "n": len(v), "p": sign_p(pos, len(v)) if v else None}

    r1 = summarise("delta_mql_minus_gb")
    r2 = summarise("delta_mql_minus_mqlc")
    r4 = summarise("delta_mqc_minus_gb")
    # R3: per endpoint x mode, does the sign hold in >=8/10 partition seeds?
    r3 = {}
    for task in sorted({c0["task"] for c0 in cells}):
        for mode in MODES:
            series = [c0["delta_mql_minus_gb"] for c0 in cells
                      if c0["task"] == task and c0["mode"] == mode]
            if series:
                r3[f"{task}/{mode}"] = int(sum(1 for x in series if x > 0))
    r1_pass = r1["mean_delta"] > 0 and r1["p"] < 0.05 and r1["pos"] / r1["n"] >= 0.7
    r2_pass = r2["mean_delta"] > 0 and r2["p"] < 0.05
    survives = bool(r1_pass and r2_pass)
    verdict = ("Q2SAR's advantage survives attribution: the quantum kernel adds "
               "to multiple-kernel learning at sign-test significance"
               if survives else
               ("the claimed direction reproduces but dies at attribution: the "
                "multiple-kernel structure, not the quantum kernel, carries any "
                "gain MKL-q shows" if r1_pass else
                "the Q2SAR direction does not reproduce on this data; MKL-q "
                "does not beat gradient boosting under matched conditions"))
    out = {
        "run": "2026-11-30",
        "literature_trigger": {
            "claim": "arXiv:2607.11701 Q2SAR -- QMKL AUC 0.8750 vs GB 0.8037 on DYRK1A",
            "companion": "arXiv:2606.21213 QBioFusion -- QMKL win disappears across "
                         "ten partitions; paired bootstrap spans zero",
            "gap_tested": "QMKL vs a classical kernel composition of identical "
                          "structure -- isolates the quantum kernel from MKL itself",
        },
        "design": {"endpoints": list(ENDPOINTS), "modes": list(MODES),
                   "seeds": N_SEEDS, "folds": N_FOLDS, "nq": NQ, "cap": QCAP,
                   "Cs": list(CS), "cells": len(cells)},
        "cells": cells,
        "n_cells": len(cells),
        "R1_mklq_vs_gb": r1, "R1_pass": bool(r1_pass),
        "R2_mklq_vs_mklc": r2, "R2_pass": bool(r2_pass),
        "R3_per_seed_positive": r3,
        "R4_mklc_vs_gb": r4,
        "survives_attribution": survives,
        "verdict": verdict,
        "elapsed_s": round(time.time() - t0, 1),
    }
    OUT.write_text(json.dumps(out, indent=1, default=float), encoding="utf-8")
    print("\n--- summary ---")
    print(f"R1 MKLq-GB  : {r1['mean_delta']:+.4f} ({r1['pos']}/{r1['n']}) p={r1['p']:.4f} -> {'PASS' if r1_pass else 'FAIL'}")
    print(f"R4 MKLc-GB  : {r4['mean_delta']:+.4f} ({r4['pos']}/{r4['n']}) p={r4['p']:.4f}")
    print(f"R2 MKLq-MKLc: {r2['mean_delta']:+.4f} ({r2['pos']}/{r2['n']}) p={r2['p']:.4f} -> {'PASS' if r2_pass else 'FAIL'}")
    print(f"VERDICT: {verdict}")
    print(f"wrote {OUT}  ({out['elapsed_s']}s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())