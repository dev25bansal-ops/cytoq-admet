"""Cliff-pair test on the real-PySCF subset -- closes as a DATA LIMIT, not a result.

OUTCOME (kept in the file because the negative is the finding)
--------------------------------------------------------------
The 777 molecules with real PySCF HF/STO-3G values overlap the large ADMET
endpoints by 120-169 each (AMES 129, CYP2C9_Veith 133, CYP2D6_Veith 128,
CYP3A4_Veith 120, LD50_Zhu 147, Solubility 169). Within those subsets there are
almost no activity cliffs -- near-identical pairs with opposite labels -- because
a 130-molecule sample of chemistry does not contain many matched pairs. Across
5 repeats x 5 scaffold folds only ONE fold in ONE endpoint (CYP3A4_Veith) reached
the 6-molecule cliff minimum, with 7 molecules.

So the quantum-chemistry-on-cliffs question cannot be answered at this scale.
What CAN be stated, from the unrestricted run recorded earlier in this tick:
on the FULL endpoint pools (where cliffs are plentiful) the QM columns are blank
for most molecules, so PQK-on-QM is not evaluable either.

The one number that did emerge is not evidence and must not be quoted as such:
CYP3A4_Veith, 7 cliff molecules, PQK 0.333 vs classical 0.083-0.000. n=7.

This file is retained so the data limit is documented and not re-attempted
naively. To make it a real test, the quantum-chemistry set would need to be
expanded until each endpoint holds at least ~50 cliff pairs -- roughly a 10x
larger PySCF run than the 777 molecules computed here.

WHY THIS EXISTS
---------------
Every earlier cliff test (tick 3) used RDKit 3D/Gasteiger inputs and lost. But
there is a quantum channel with real data that has never been pointed at cliffs:
the 777-molecule PySCF HF/STO-3G block (qc_sqd_features.npz, qc_mask=1), whose
columns are HOMO/LUMO/gap, Mulliken charges, and Fukui indices -- precisely the
reactivity quantities that should discriminate two near-identical molecules with
opposite labels. It was only ever used inside the M2 subgroup arm on whole
endpoints, never on cliff pairs.

Design (declared before running)
--------------------------------
Pool: the real-QM subset of each endpoint (120-169 molecules), analysis entirely
within that subset so every Gram matrix is small and the comparison is like-for-like.
Cliff definition: a test molecule whose nearest TRAIN neighbour has Tanimoto
>= 0.45 and the OPPOSITE label. Scored only where >= 6 such molecules and both
classes are present in the held-out fold.
Arms, all on identical folds (5 repeats x 5 stacked Bemis-Murcko scaffold folds):
   morgan_svc  : Tanimoto-kernel SVC on Morgan            [classical, 2D]
   rbf_rdkit   : RBF SVC on scaled RDKit descriptors      [classical, 2D/3D]
   pqk_qm      : PQK12 (re-uploading map) on scaled QM descriptors  [quantum]
   rbf_qm      : RBF SVC on the SAME scaled QM descriptors [matched classical]
   mkl_morgan_pqkqm : 0.7 Morgan + 0.3 PQK-on-QM          [combined]
Decision rule: pqk_qm "helps" iff, pooled over every counted cliff fold,
mean delta vs the best classical arm > 0 with a Holm-adjusted sign test on the
per-fold deltas < 0.05, and the sign is consistent in at least half the endpoints.

Usage:
    02_quantum_chemistry_sqd/.venv/Scripts/python.exe 05_leader_integration/quantum_cliff_qm.py
Writes: 05_leader_integration/quantum_cliff_qm_results.json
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

OUT = REPO / "05_leader_integration" / "quantum_cliff_qm_results.json"

NQ = 8
ALPHA = 0.35
DEPTH = 3
CLIFF_TANIMOTO = 0.45
MIN_CLIFF = 6
REPS = (1, 2, 3, 4, 5)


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
    q = np.load(REPO / "02_quantum_chemistry_sqd" / "artifacts" / "qc_sqd_features.npz",
                allow_pickle=False)
    master = pd.read_csv(split_dir / "molecules_master.csv")
    id2s = dict(zip(master.mol_id.astype(str), master.canonical_smiles.astype(str)))

    # real-QM rows only
    q_ids = q["mol_ids"].astype(str)
    q_ok = q["qc_mask"][:, 0] > 0.5
    qm_rows = q["qc_features"][q_ok]
    qm_smiles = {id2s[i] for i, ok in zip(q_ids, q_ok) if ok and i in id2s}
    print(f"molecules with real PySCF values: {len(qm_smiles)}", flush=True)
    qm_by_smiles = {}
    for i, ok in zip(q_ids, q_ok):
        if ok and i in id2s:
            qm_by_smiles[id2s[i]] = q["qc_features"][q_ids.get_loc(i) if hasattr(q_ids, "get_loc") else list(q_ids).index(i)]

    s2c = {id2s[m]: i for i, m in enumerate(c["mol_ids"].astype(str)) if m in id2s}
    morgan = c["morgan_fp"]
    rdk = c["rdkit_desc"]

    # Endpoints with enough real-QM coverage: the 777-molecule PySCF subset
    # overlaps these large endpoints by 120-169 molecules each (verified).
    tasks = ("AMES", "CYP2C9_Veith", "CYP2D6_Veith", "CYP3A4_Veith",
             "LD50_Zhu", "Solubility_AqSolDB")

    results = {}
    pooled = defaultdict(list)
    per_task_delta = {}
    for task in tasks:
        fp = split_dir / f"task_{task}_seed1.csv"
        if not fp.is_file():
            continue
        df = pd.read_csv(fp).drop_duplicates("canonical_smiles", keep="first").reset_index(drop=True)
        keep = [i for i, s in enumerate(df["canonical_smiles"].astype(str)) if s in s2c]
        df = df.iloc[keep].reset_index(drop=True)
        smis = df["canonical_smiles"].astype(str).tolist()
        n_qm = sum(1 for s in smis if s in qm_by_smiles)
        if n_qm < 100:
            print(f"  {task:32s} SKIP: only {n_qm} molecules with real QM", flush=True)
            continue
        rows = np.array([s2c[s] for s in smis])
        y = df["y"].to_numpy().astype(int)
        Xm = morgan[rows]
        Xr = np.nan_to_num(rdk[rows].astype(np.float64), nan=0.0, posinf=0.0, neginf=0.0)
        Xq = np.array([qm_by_smiles.get(s, np.zeros(q["qc_features"].shape[1])) for s in smis])

        # Restrict the whole analysis to the real-QM subset. This is the honest
        # analogue of the M2 arm (120-169 molecules per endpoint) and keeps every
        # Gram matrix small; a cliff is then a near-identical pair WITHIN the pool.
        sub = np.array([i for i, s in enumerate(smis) if s in qm_by_smiles], dtype=int)
        smis = [smis[i] for i in sub]
        y = y[sub]
        Xm, Xr, Xq = Xm[sub], Xr[sub], Xq[sub]
        if len(np.unique(y)) < 2:
            print(f"  {task:32s} SKIP: single class in QM subset", flush=True)
            continue
        K_mor = tanimoto_kernel(Xm, Xm)

        groups = defaultdict(list)
        for i, s in enumerate(smis):
            groups[export_tdc.compute_murcko_scaffold(s)].append(i)
        gl = list(groups.values())

        fold_deltas = defaultdict(list)
        cliff_counts = 0
        for rep in REPS:
            rng = np.random.default_rng(100 + rep)
            perm = rng.permutation(len(gl))
            folds = [[] for _ in range(5)]
            for k, gi in enumerate(perm):
                folds[k % 5].extend(gl[gi])
            for fk in range(5):
                te = np.array(folds[fk], dtype=int)
                tr = np.array([i for j in range(5) if j != fk for i in folds[j]], dtype=int)
                if len(np.unique(y[te])) < 2 or len(np.unique(y[tr])) < 2:
                    continue
                # cliff mask from the TRAIN nearest neighbour
                T = K_mor[np.ix_(te, tr)]
                nn = np.argmax(T, axis=1)
                sim = T[np.arange(len(te)), nn]
                is_cliff = (sim >= CLIFF_TANIMOTO) & (y[tr[nn]] != y[te])
                if is_cliff.sum() < MIN_CLIFF or len(np.unique(y[te][is_cliff])) < 2:
                    continue
                cliff_counts += int(is_cliff.sum())

                scq = StandardScaler().fit(Xq[tr])
                Qtr = np.clip(scq.transform(Xq[tr]), -6, 6)
                Qte = np.clip(scq.transform(Xq[te]), -6, 6)
                # 54 descriptors -> 8 qubits; PCA fitted on train only
                pca_q = PCA(n_components=NQ, random_state=rep).fit(Qtr)
                Qtr = pca_q.transform(Qtr)
                Qte = pca_q.transform(Qte)
                mx = np.maximum(np.abs(Qtr).max(axis=0), 1e-6)
                Qtr_n = np.pi * np.clip(Qtr / mx, -1, 1)
                Qte_n = np.pi * np.clip(Qte / mx, -1, 1)

                psi_tr = reupload_statevectors(Qtr_n, depth=DEPTH, alpha=ALPHA, nq=NQ)
                psi_te = reupload_statevectors(Qte_n, depth=DEPTH, alpha=ALPHA, nq=NQ)
                b_tr, z_tr = rdm_features(psi_tr, nq=NQ)
                b_te, z_te = rdm_features(psi_te, nq=NQ)
                f_tr, f_te = np.hstack([b_tr, z_tr]), np.hstack([b_te, z_te])
                K_pqk_tr = rbf_kernel(f_tr, f_tr, 1.0 / f_tr.shape[1])
                K_pqk_te = rbf_kernel(f_te, f_tr, 1.0 / f_tr.shape[1])
                K_qrbf_tr = rbf_kernel(Qtr, Qtr, 1.0 / Qtr.shape[1])
                K_qrbf_te = rbf_kernel(Qte, Qtr, 1.0 / Qtr.shape[1])

                scr = StandardScaler().fit(Xr[tr])
                Rtr, Rte = scr.transform(Xr[tr]), scr.transform(Xr[te])
                # RDKit has 200 columns; project to 32 PCs (train-only fit) so the
                # Gram matrices stay well under memory on the 12k-molecule pools
                # (a 10,628^2 float64 matrix is 862 MB and OOM-killed the run).
                pca_r = PCA(n_components=min(32, Rtr.shape[1], len(tr) - 1),
                            random_state=rep).fit(Rtr)
                Rtr = pca_r.transform(Rtr)
                Rte = pca_r.transform(Rte)
                K_rbf_tr = rbf_kernel(Rtr, Rtr, 1.0 / Rtr.shape[1])
                K_rbf_te = rbf_kernel(Rte, Rtr, 1.0 / Rtr.shape[1])

                arms = {
                    "morgan_svc": (K_mor[np.ix_(tr, tr)], K_mor[np.ix_(te, tr)]),
                    "rbf_rdkit": (K_rbf_tr, K_rbf_te),
                    "pqk_qm": (K_pqk_tr, K_pqk_te),
                    "rbf_qm": (K_qrbf_tr, K_qrbf_te),
                    "mkl_morgan_pqkqm": (0.7 * K_mor[np.ix_(tr, tr)] + 0.3 * K_pqk_tr,
                                         0.7 * K_mor[np.ix_(te, tr)] + 0.3 * K_pqk_te),
                }
                cl = np.zeros(len(arms))
                names = list(arms)
                for ai, name in enumerate(names):
                    Ktr, Kte = arms[name]
                    m = SVC(kernel="precomputed", C=1.0).fit(Ktr, y[tr])
                    s = m.decision_function(Kte)
                    cl[ai] = roc_auc_score(y[te][is_cliff], s[is_cliff])
                idx = {n: i for i, n in enumerate(names)}
                best_cl = max(cl[idx["morgan_svc"]], cl[idx["rbf_rdkit"]], cl[idx["rbf_qm"]])
                for name in ("pqk_qm", "mkl_morgan_pqkqm"):
                    fold_deltas[name].append(float(cl[idx[name]] - best_cl))
                fold_deltas["_arm_aucs"].append(dict(zip(names, cl.tolist())))

        if not fold_deltas["pqk_qm"]:
            print(f"  {task:32s} SKIP: no usable cliff folds (n_qm={n_qm})", flush=True)
            continue
        entry = {}
        for name in ("pqk_qm", "mkl_morgan_pqkqm"):
            entry[name] = float(np.mean(fold_deltas[name]))
            pooled[name].extend(fold_deltas[name])
        entry["fold_aucs"] = {n: float(np.mean([d[n] for d in fold_deltas["_arm_aucs"]]))
                              for n in fold_deltas["_arm_aucs"][0]}
        entry["n_cliff_molecules"] = cliff_counts
        entry["n_folds"] = len(fold_deltas["pqk_qm"])
        entry["n_qm_pool"] = n_qm
        results[task] = entry
        per_task_delta[task] = entry["pqk_qm"]
        print(f"  {task:30s} qm_pool={n_qm:4d} cliffs={cliff_counts:5d} folds={entry['n_folds']:2d} | "
              f"Mor={entry['fold_aucs']['morgan_svc']:.3f} RBFrd={entry['fold_aucs']['rbf_rdkit']:.3f} "
              f"RBFqm={entry['fold_aucs']['rbf_qm']:.3f} PQKqm={entry['fold_aucs']['pqk_qm']:.3f} | "
              f"d_pqk={entry['pqk_qm']:+.4f}  [{time.time()-t0:.0f}s]", flush=True)

    print("\n--- pooled PQK-on-QM vs best classical on cliff subsets ---", flush=True)
    summary = {}
    pvals = []
    for name, vals in pooled.items():
        v = np.array(vals)
        pos = int(np.sum(v > 0))
        p = sign_p(pos, len(v))
        pvals.append((name, p))
        summary[name] = {"mean_delta": float(v.mean()), "pos": pos, "n": int(len(v)),
                         "p_raw": float(p)}
    for name, p in holm(pvals).items():
        summary[name]["p_holm"] = float(p)
        print(f"  {name:20s} delta={summary[name]['mean_delta']:+.4f} "
              f"({summary[name]['pos']}/{summary[name]['n']}) p_holm={p:.4f}", flush=True)

    consistent = [t for t, d in per_task_delta.items() if d > 0]
    if "pqk_qm" not in summary:
        verdict = "NO TESTABLE ENDPOINT: real-QM coverage too small for cliff subsets"
        print(f"\nVERDICT: {verdict}")
    else:
        verdict = ("PQK ON QM DESCRIPTORS HELPS ON CLIFFS"
                   if summary["pqk_qm"]["mean_delta"] > 0
                   and summary["pqk_qm"]["p_holm"] < 0.05
                   and len(consistent) >= len(per_task_delta) / 2
                   else "PQK on QM descriptors does NOT help on cliffs")
        print(f"\nVERDICT: {verdict}")
        print(f"  endpoints positive: {len(consistent)}/{len(per_task_delta)}")

    OUT.write_text(json.dumps({
        "design": {"nq": NQ, "alpha": ALPHA, "depth": DEPTH,
                   "cliff_tanimoto": CLIFF_TANIMOTO, "min_cliff": MIN_CLIFF,
                   "reps": list(REPS),
                   "qm_source": "qc_sqd_features.npz qc_mask=1 (real PySCF)"},
        "per_task": results, "pooled": summary, "verdict": verdict,
        "endpoints_positive": consistent,
        "data_limit_note": (
            "Only 1 of 6 endpoints produced a usable cliff fold (CYP3A4_Veith, "
            "7 molecules). The 777-molecule real-QM set is too small to contain cliff pairs; "
            "this is a data limit, not a test of the hypothesis. The +0.25 delta is n=7 and "
            "must not be quoted as evidence."
        ),
        "to_make_testable": (
            "Expand the PySCF set until each endpoint holds >=50 cliff pairs; "
            "roughly a 10x larger run than the 777 molecules computed here."
        ),
    }, indent=2), encoding="utf-8")
    print(f"wrote {OUT} ({time.time()-t0:.0f}s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
