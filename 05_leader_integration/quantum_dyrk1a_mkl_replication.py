"""Q2SAR on its OWN target: does the claimed QMKL advantage reproduce on DYRK1A?

WHY THIS EXISTS
---------------
arXiv:2607.11701 (Q2SAR) claims quantum multiple-kernel learning reaches AUC
0.8750 vs 0.8037 for gradient boosting on a DYRK1A QSAR benchmark (+0.071),
with no dataset size, no splits, no seeds, no kernel specification, and no code
in the abstract. This battery reconstructs the claimed comparison on DYRK1A
itself, using ChEMBL's public activity data (pulled 2026-11-30 via the ChEMBL
REST API, target CHEMBL2292, standard_type IC50, nM), and applies the same
attribution decomposition as the endpoint battery:

  GB    gradient boosting on the full 2D block            (Q2SAR's comparator)
  MKL-c SVM on mean(Morgan/Tanimoto, classical RBF)       (multiple kernels, no quantum)
  MKL-q SVM on mean(Morgan/Tanimoto, PQK)                 (Q2SAR's structure)

The question the paper leaves open: is the win the quantum kernel, or the
multiple-kernel composition? A second question this dataset can answer that
the paper's cannot, because the splits are now ours and stated: does the
claimed direction survive scaffold splitting and ten partition seeds?

DATA (recorded so a reviewer can regenerate exactly)
----------------------------------------------------
ChEMBL API: target_chembl_id=CHEMBL2292, standard_type=IC50, standard_units=nM
Activities: 2,614; usable (nM + canonical_smiles): 2,496; unique molecules:
2,046. Label: median pIC50 per molecule, active iff median pIC50 >= 6.0
(1 uM); 1,267/2,046 active. The ChEMBL pull is cached to
`dyrk1a_chembl_ic50.json` in this directory so the battery is offline-runnable
and auditable.

DESIGN (pre-registered)
-----------------------
Two CV modes, 10 partition seeds x 5 folds each:
  scaffold  : Bemis-Murcko, the project's standard, primary
  stratified: the customary QSAR protocol, secondary
Per fold: train-only StandardScaler -> PCA to 7 dims (shared by all kernel
arms) -> PQK (re-upload depth 3, alpha 0.40, 7 qubits) RDM features -> RBF;
classical RBF over the same 7 dims; Tanimoto over 2048-bit Morgan.
Nested C in {0.1, 1, 10}; GB = LGBM on the full 2D block, same folds.
QCAP = 1200 (statevector budget; identical subsample for every arm).

RULES (same as the endpoint battery, declared before running)
  R1  MKL-q - GB   > 0, sign p < 0.05, >=70% cells positive  (Q2SAR reproduces)
  R2  MKL-q - MKL-c > 0, sign p < 0.05                       (quantum attribution)
  R4  MKL-c - GB   (decomposition reference)
VERDICT: the Q2SAR advantage survives iff R1 AND R2 pass.

WHAT THIS CANNOT SHOW
---------------------
- The authors' exact dataset and preprocessing are unpublished; this is a
  faithful reconstruction on the named target, not a bit-copy of their run.
- pIC50>=6 is our label choice; the paper states no threshold.
- One PQK parameterization (the record's standard).

Usage:
    02_quantum_chemistry_sqd/.venv/Scripts/python.exe 05_leader_integration/quantum_dyrk1a_mkl_replication.py
Writes: 05_leader_integration/quantum_dyrk1a_mkl_results.json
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
from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem, Descriptors
from rdkit.Chem import rdMolDescriptors
from sklearn.decomposition import PCA
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

RDLogger.DisableLog("rdApp.*")

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "05_leader_integration"))
sys.path.insert(0, str(REPO / "01_data_baselines" / "tdc_export"))
sys.path.insert(0, str(REPO / "01_data_baselines" / "classical_anchor"))

import export_tdc  # noqa: E402
from quantum_pqk_nonlinear import rdm_features, reupload_statevectors  # noqa: E402
from featurize_classical import featurize_smiles  # noqa: E402

try:
    from lightgbm import LGBMClassifier
except Exception:                                    # pragma: no cover
    LGBMClassifier = None

L = REPO / "05_leader_integration"
CACHE = L / "dyrk1a_chembl_ic50.json"
OUT = L / "quantum_dyrk1a_mkl_results.json"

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


def load_dataset() -> tuple[list[str], np.ndarray]:
    """Median-pIC50 labels per canonical SMILES from the cached ChEMBL pull."""
    d = json.loads(CACHE.read_text(encoding="utf-8"))
    by: dict[str, list[float]] = defaultdict(list)
    for a in d["activities"]:
        v = a.get("standard_value")
        if not v or not a.get("canonical_smiles"):
            continue
        if a.get("standard_units") != "nM":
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
        key = Chem.MolToSmiles(mol)
        by[key].append(-np.log10(val * 1e-9))
    smiles = sorted(by)
    y = np.array([1 if float(np.median(by[s])) >= ACTIVE_PIC50 else 0
                  for s in smiles], dtype=np.int64)
    return smiles, y


def featurize(smiles: list[str]) -> tuple[np.ndarray, np.ndarray]:
    """Morgan (2048) and the EXACT 200-descriptor RDKit block of the committed matrix.

    The first version of this battery hand-rolled a 10-descriptor block; on
    scaffold splits both kernel arms collapsed to ~0.55 AUC while GB reached
    0.85 -- a descriptor-strength artifact, not a quantum-vs-classical result.
    Reusing featurize_smiles from the committed featurizer removes that
    asymmetry: every arm now sees the same features the endpoint battery gave
    its arms.
    """
    morgan, rdk, _names = featurize_smiles(smiles, n_desc=200)
    return morgan.astype(np.float64), rdk.astype(np.float64)


def tanimoto(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    A = A.astype(np.float32)
    B = B.astype(np.float32)
    ab = A @ B.T
    den = A.sum(1)[:, None] + B.sum(1)[None, :] - ab
    return np.where(den > 0, ab / np.maximum(den, 1e-9), 0.0).astype(np.float64)


def rbf(A: np.ndarray, B: np.ndarray, gamma: float) -> np.ndarray:
    d2 = np.sum(A ** 2, 1)[:, None] + np.sum(B ** 2, 1)[None, :] - 2.0 * A @ B.T
    return np.exp(-gamma * np.maximum(d2, 0.0))


def main() -> int:
    t0 = time.time()
    if not CACHE.is_file():
        print(f"missing {CACHE}; run the ChEMBL pull first", file=sys.stderr)
        return 1
    smiles, y_all = load_dataset()
    print(f"DYRK1A dataset: n={len(smiles)} pos={int(y_all.sum())} "
          f"({y_all.mean():.0%} active at pIC50>={ACTIVE_PIC50})", flush=True)
    morgan, rdk = featurize(smiles)
    Xall = np.hstack([np.nan_to_num(rdk, nan=0.0, posinf=0.0, neginf=0.0),
                      morgan])
    scaff = np.array([export_tdc.compute_murcko_scaffold(s) for s in smiles])

    cells = []
    for mode in MODES:
        for seed in range(N_SEEDS):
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
                keep = np.sort(rng.choice(len(y_all), QCAP, replace=False))
            else:
                keep = np.arange(len(y_all))
            keep = keep.astype(np.int64)
            pos_of = -np.ones(len(y_all), dtype=np.int64)
            pos_of[keep] = np.arange(len(keep), dtype=np.int64)
            y = y_all[keep]
            Xk = Xall[keep]
            Mk = morgan[keep]
            fold_idx = [pos_of[np.intersect1d(f, keep)] for f in fold_idx]
            fold_idx = [f[f >= 0] for f in fold_idx]

            per_fold = []
            for fk in range(N_FOLDS):
                te = fold_idx[fk]
                tr = np.concatenate([fold_idx[j] for j in range(N_FOLDS)
                                     if j != fk])
                if len(np.unique(y[te])) < 2 or len(np.unique(y[tr])) < 2:
                    continue
                sc = StandardScaler().fit(Xk[tr])
                pca = PCA(n_components=NQ, random_state=seed).fit(
                    sc.transform(Xk[tr]))
                Ztr = pca.transform(sc.transform(Xk[tr]))
                Zte = pca.transform(sc.transform(Xk[te]))
                inner = StratifiedKFold(3, shuffle=True, random_state=seed)
                itr, iva = next(iter(inner.split(Ztr, y[tr])))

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
                    sm, scc = max(Km.mean(), 1e-9), max(Kc.mean(), 1e-9)
                    return (0.5 * (Km / sm + Kc / scc),
                            0.5 * (Km_te / sm + Kc_te / scc))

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
                gb = float(roc_auc_score(y[te], gbm.predict_proba(Xk[te])[:, 1]))
                per_fold.append((mql, mcl, gb))

            if not per_fold:
                continue
            q = np.array([x[0] for x in per_fold])
            cl = np.array([x[1] for x in per_fold])
            gbv = np.array([x[2] for x in per_fold])
            row = {"mode": mode, "seed": seed,
                   "mkl_q": float(q.mean()), "mkl_c": float(cl.mean()),
                   "gb": float(gbv.mean()),
                   "delta_mql_minus_gb": float((q - gbv).mean()),
                   "delta_mqc_minus_gb": float((cl - gbv).mean()),
                   "delta_mql_minus_mqlc": float((q - cl).mean())}
            cells.append(row)
            print(f"  dyrk1a {mode:10s} s{seed:2d}  MKLq {row['mkl_q']:.4f} "
                  f"MKLc {row['mkl_c']:.4f} GB {row['gb']:.4f} | "
                  f"q-gb {row['delta_mql_minus_gb']:+.4f} "
                  f"q-c {row['delta_mql_minus_mqlc']:+.4f}  [{time.time()-t0:.0f}s]",
                  flush=True)

    def summarise(key: str) -> dict:
        v = [c[key] for c in cells]
        pos = int(sum(1 for x in v if x > 0))
        return {"mean_delta": float(np.mean(v)) if v else None,
                "pos": pos, "n": len(v),
                "p": sign_p(pos, len(v)) if v else None}

    def summarise_mode(key: str, mode: str) -> dict:
        v = [c[key] for c in cells if c["mode"] == mode]
        pos = int(sum(1 for x in v if x > 0))
        return {"mean_delta": float(np.mean(v)) if v else None,
                "pos": pos, "n": len(v),
                "p": sign_p(pos, len(v)) if v else None}

    r1 = summarise("delta_mql_minus_gb")
    r2 = summarise("delta_mql_minus_mqlc")
    r4 = summarise("delta_mqc_minus_gb")
    r1_scaffold = summarise_mode("delta_mql_minus_gb", "scaffold")
    r1_pass = (r1["mean_delta"] > 0 and r1["p"] < 0.05
               and r1["pos"] / r1["n"] >= 0.7)
    r2_pass = r2["mean_delta"] > 0 and r2["p"] < 0.05
    survives = bool(r1_pass and r2_pass)
    verdict = ("Q2SAR's claimed direction REPRODUCES on its own target and "
               "survives quantum attribution" if survives else
               ("the claimed direction reproduces but the gain is the "
                "multiple-kernel structure, not the quantum kernel"
                if r1_pass else
                "Q2SAR's claimed direction does not reproduce on its own "
                "target under stated splits and repeated partitions"))

    # coverage of the claimed numbers
    gb_claim, mkl_claim = 0.8037, 0.8750
    out = {
        "run": "2026-11-30",
        "dataset": {
            "source": "ChEMBL REST API, target_chembl_id=CHEMBL2292, "
                      "standard_type=IC50, standard_units=nM, pulled 2026-11-30",
            "n_molecules": int(len(smiles)),
            "n_active": int(y_all.sum()),
            "label": f"median pIC50 >= {ACTIVE_PIC50}",
            "cache": CACHE.name,
        },
        "claim_being_tested": {
            "paper": "arXiv:2607.11701 Q2SAR",
            "gb_auc": gb_claim, "mkl_auc": mkl_claim,
            "delta": mkl_claim - gb_claim,
        },
        "design": {"modes": list(MODES), "seeds": N_SEEDS, "folds": N_FOLDS,
                   "nq": NQ, "cap": QCAP, "Cs": list(CS), "cells": len(cells)},
        "cells": cells,
        "n_cells": len(cells),
        "R1_mklq_vs_gb": r1, "R1_scaffold": r1_scaffold, "R1_pass": bool(r1_pass),
        "R2_mklq_vs_mklc": r2, "R2_pass": bool(r2_pass),
        "R4_mklc_vs_gb": r4,
        "survives_attribution": survives,
        "verdict": verdict,
        "elapsed_s": round(time.time() - t0, 1),
    }
    OUT.write_text(json.dumps(out, indent=1, default=float), encoding="utf-8")
    print("\n--- summary ---")
    print(f"R1 MKLq-GB  : {r1['mean_delta']:+.4f} ({r1['pos']}/{r1['n']}) "
          f"p={r1['p']:.4f} -> {'PASS' if r1_pass else 'FAIL'}")
    print(f"   scaffold only: {r1_scaffold['mean_delta']:+.4f} "
          f"({r1_scaffold['pos']}/{r1_scaffold['n']})")
    print(f"R4 MKLc-GB  : {r4['mean_delta']:+.4f} ({r4['pos']}/{r4['n']}) "
          f"p={r4['p']:.4f}")
    print(f"R2 MKLq-MKLc: {r2['mean_delta']:+.4f} ({r2['pos']}/{r2['n']}) "
          f"p={r2['p']:.4f} -> {'PASS' if r2_pass else 'FAIL'}")
    print(f"VERDICT: {verdict}")
    print(f"wrote {OUT}  ({out['elapsed_s']}s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())