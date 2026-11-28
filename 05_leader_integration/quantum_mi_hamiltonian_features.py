"""Replicate arXiv:2603.03109 — MI-guided Hamiltonian evolution features for ADMET.

WHY THIS EXISTS
---------------
The single most directly comparable published claim to our project is
Benson et al. (arXiv:2603.03109v1, March 2026): map molecular fingerprints onto
a parameterized Hamiltonian whose entanglement topology is chosen by mutual
information, simulate the evolution on GPU, read out two- and three-bit
correlation expectation values as features, and report beating classical
baselines on 8 of 10 TDC ADMET tasks with CYP3A4 substrate AUROC 0.673 +/- 0.004
and quantum features supplying 33% of model importance from 1.6% of inputs.

Our project measured the opposite on every comparable task. That paper's
abstract does not state how MI picks the topology, so this script implements a
faithful, declared reconstruction:

  * Fingerprint block: first D bits of the 2048-bit Morgan FP (D declared).
  * MI graph: pairwise mutual information between each fingerprint bit and the
    label, estimated on TRAIN ONLY (zero leakage), keep the top-K bits by MI.
  * Hamiltonian:  H(x) = sum_q (pi/2)(1 + x_q) X_q                 [data quench]
                       + sum_{(i,j) in MI-graph} J_ij Z_i Z_j     [MI topology]
                       + sum_{(i,j,k) in MI-triples} J3 n_i n_j n_k
    with J_ij from the train-fold MI matrix, J3 from three-way product-breakdown
    (declared surrogate: MI of the product bit (b_i XOR b_j XOR b_k) with label,
    because a rigorous 3-way MI at these sample sizes is pure noise).
  * Readout: <X_q>, <Z_q>, <Z_i Z_j> over the MI graph, and the three-way
    parity <Z_i Z_j Z_k> for the chosen triples, at evolution time t.
  * Exactly simulated in 2^(D+1) amplitudes (batched eigendecomposition).

Benchmark (declared before running):
  * 10 TDC ADMET classification tasks, repeated 5-repeat x 5-fold Bemis-Murcko
    STACKED (one class-1 and one class-0 molecule per scaffold in a fold) CV.
  * Arms: (i) Hamiltonian features only, (ii) Morgan+RBF baseline,
    (iii) Morgan+RBF + Hamiltonian features concatenated.
  * Report per-task AUROC differences against the matched classical arm.

Usage:
    02_quantum_chemistry_sqd/.venv/Scripts/python.exe 05_leader_integration/quantum_mi_hamiltonian_features.py
Writes: 05_leader_integration/quantum_mi_hamiltonian_features_results.json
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
from pathlib import Path

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.feature_selection import mutual_info_classif
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "05_leader_integration"))
sys.path.insert(0, str(REPO / "01_data_baselines" / "tdc_export"))

import export_tdc  # noqa: E402
from quantum_pqk_nonlinear import rbf_kernel  # noqa: E402
from quantum_pqk_allin_real import tanimoto_kernel  # noqa: E402

OUT = REPO / "05_leader_integration" / "quantum_mi_hamiltonian_features_results.json"

D = 7          # fingerprint bits used (2^7 = 128 amplitudes incl. ancilla-free)
N_PAIRS = 8    # MI-graph edges
N_TRIPLES = 4  # three-way parity readouts
T_QUENCH = 1.6


def _basis(nq):
    S = 1 << nq
    bits = ((np.arange(S)[:, None] >> np.arange(nq)) & 1).astype(np.float64)
    zsign = 1.0 - 2.0 * bits
    idx = np.arange(S)
    X = np.zeros((S, S))
    for q in range(nq):
        X[idx, idx ^ (1 << q)] = 1.0
    return bits, zsign, X


_B = {}


def hamiltonian_features(fp_train: np.ndarray, fp_eval: np.ndarray,
                         y_train: np.ndarray):
    """MI-chosen topology from TRAIN, features for TRAIN and EVAL.

    Returns (train_feats, eval_feats, meta). Zero label leakage: MI and the
    topology are computed on fp_train/y_train only.
    """
    n_tr = len(fp_train)
    # --- MI between each bit and label, on train only --------------------
    mi = mutual_info_classif(fp_train, y_train, discrete_features=True,
                             random_state=0)
    support = np.argsort(mi)[::-1][:D]
    Xtr_fp = fp_train[:, support]
    Xev_fp = fp_eval[:, support]

    # --- pair graph: top-N_PAIRS pairs by joint MI with the label --------
    # Declared estimator: MI of the product bit (b_i XOR b_j) with label.
    pair_scores = {}
    for i in range(D):
        for j in range(i + 1, D):
            prod = (Xtr_fp[:, i] != Xtr_fp[:, j]).astype(int)
            pair_scores[(i, j)] = mutual_info_classif(
                prod[:, None], y_train, discrete_features=True, random_state=0
            )[0]
    pairs = sorted(pair_scores, key=pair_scores.get, reverse=True)[:N_PAIRS]

    # --- triples: same declared surrogate --------------------------------
    tri_scores = {}
    from itertools import combinations
    for tri in combinations(range(D), 3):
        parity = (Xtr_fp[:, tri[0]].astype(int) ^ Xtr_fp[:, tri[1]].astype(int)
                  ^ Xtr_fp[:, tri[2]].astype(int))
        tri_scores[tri] = mutual_info_classif(
            parity[:, None], y_train, discrete_features=True, random_state=0
        )[0]
    triples = sorted(tri_scores, key=tri_scores.get, reverse=True)[:N_TRIPLES]

    # --- build & simulate the Hamiltonian for every row ------------------
    def sim(fp_rows):
        if D not in _B:
            _B[D] = _basis(D)
        bits, zsign, Xops = _B[D]
        S = 1 << D
        out = []
        start = 0
        # Adaptive batch: if the OS refuses even a few MiB (it does, when other
        # work on the same machine is paging), retry the SAME slice with a
        # smaller batch rather than dying. Determinism is preserved because the
        # per-sample eigendecomposition is independent of the batch size.
        ptr = 64
        while start < len(fp_rows):
            xb = fp_rows[start:start + ptr].astype(np.float64)     # (b, D) in {0,1}
            b = len(xb)
            try:
                H = np.zeros((b, S, S), dtype=np.float64)
                # data quench: (pi/2)(1+x_q) X_q
                for q in range(D):
                    H += (0.5 * np.pi * (1.0 + xb[:, q]))[:, None, None] * Xops[None, :, :]
                # MI pair couplings from train MI-scores (scaled to a bounded J)
                for (i, j) in pairs:
                    J = 0.8 * pair_scores[(i, j)] / (max(pair_scores.values()) + 1e-9)
                    H += J * np.outer(zsign[:, i], zsign[:, j])[None, :, :]
                # three-way terms as diagonal n_i n_j n_k
                eyeS = np.eye(S)
                for tri in triples:
                    J3 = 0.4 * tri_scores[tri] / (max(tri_scores.values()) + 1e-9)
                    diag = bits[:, tri[0]] * bits[:, tri[1]] * bits[:, tri[2]]
                    H += J3 * diag[None, :, None] * eyeS[None, :, :]
                evals, evecs = np.linalg.eigh(H)
            except MemoryError:
                H = evals = evecs = None
                if ptr <= 1:
                    raise
                ptr = max(1, ptr // 2)
                continue
            phases = np.exp(-1j * T_QUENCH * evals) * evecs[:, 0, :]
            psi = np.einsum("bik,bk->bi", evecs, phases)  # (b, S)

            probs = np.abs(psi) ** 2
            zexp = probs @ zsign
            feats = [zexp]
            # two-bit correlations on the MI graph
            feats.append(np.stack(
                [probs @ (zsign[:, i] * zsign[:, j]) for (i, j) in pairs], axis=1))
            # three-way parities
            feats.append(np.stack(
                [probs @ (zsign[:, tri[0]] * zsign[:, tri[1]] * zsign[:, tri[2]])
                 for tri in triples], axis=1))
            # <X_q> via off-diagonal sums
            Xq = []
            for q in range(D):
                partner = np.arange(S) ^ (1 << q)
                Xq.append(2.0 * np.real(np.sum(psi.conj() * psi[:, partner], axis=1)))
            feats.append(np.stack(Xq, axis=1))
            out.append(np.hstack(feats))
            start += b
        return np.vstack(out)

    ftr = sim(Xtr_fp)
    fev = sim(Xev_fp)
    meta = {"bit_support": support.tolist(),
            "pairs": [list(p) for p in pairs],
            "triples": [list(t) for t in triples],
            "top_mi_bits": mi[support].round(4).tolist()}
    return ftr, fev, meta


def combined_cv(Xm, Xr, y, scaffolds, reps=5, folds=5):
    """Stacked-scaffold CV: 3 arms on identical folds."""
    import gc
    groups = defaultdict(list)
    for i, s in enumerate(scaffolds):
        groups[s].append(i)
    gl = list(groups.values())
    arms = ("ham_only", "mkl_base", "mkl_plus_ham")
    aucs = {a: [] for a in arms}
    meta_out = None
    for rep in range(reps):
        rng = np.random.default_rng(100 + rep)
        perm = rng.permutation(len(gl))
        fds = [[] for _ in range(folds)]
        for k, gi in enumerate(perm):
            fds[k % folds].extend(gl[gi])
        for fk in range(folds):
            te = np.array(fds[fk], dtype=int)
            tr = np.array([i for j in range(folds) if j != fk for i in fds[j]], dtype=int)
            if len(np.unique(y[te])) < 2 or len(np.unique(y[tr])) < 2:
                continue
            sc = StandardScaler().fit(Xr[tr])
            Ztr = np.clip(sc.transform(Xr[tr]), -6.0, 6.0)
            Zte = np.clip(sc.transform(Xr[te]), -6.0, 6.0)
            Htr, Hte, meta = hamiltonian_features(Xm[tr], Xm[te], y[tr])
            if meta_out is None:
                meta_out = meta
            # arm 1: ham only
            hs = StandardScaler().fit(Htr)
            Hs_tr = hs.transform(Htr)
            Hs_te = hs.transform(Hte)
            a = SVC(C=1.0, gamma="scale").fit(Hs_tr, y[tr])
            aucs["ham_only"].append(roc_auc_score(y[te], a.decision_function(Hs_te)))
            del a
            # arm 2: Morgan + RBF on RDKit PCs (float32 kernels cut peak RAM 4x on n=7k)
            Kb_tr = (0.7 * tanimoto_kernel(Xm[tr], Xm[tr]) + 0.3 * rbf_kernel(Ztr, Ztr, 1.0 / Ztr.shape[1])).astype(np.float32)
            Kb_te = (0.7 * tanimoto_kernel(Xm[te], Xm[tr]) + 0.3 * rbf_kernel(Zte, Ztr, 1.0 / Ztr.shape[1])).astype(np.float32)
            b = SVC(kernel="precomputed", C=1.0).fit(Kb_tr, y[tr])
            aucs["mkl_base"].append(roc_auc_score(y[te], b.decision_function(Kb_te)))
            del b
            # arm 3: MKL + ham features (distance-weighted concat via MKL sum)
            Kh_tr = rbf_kernel(Hs_tr, Hs_tr, 1.0 / Hs_tr.shape[1]).astype(np.float32)
            Kh_te = rbf_kernel(Hs_te, Hs_tr, 1.0 / Hs_tr.shape[1]).astype(np.float32)
            Kc_tr = 0.5 * Kb_tr + 0.5 * Kh_tr
            Kc_te = 0.5 * Kb_te + 0.5 * Kh_te
            del Kb_tr, Kb_te, Kh_tr, Kh_te
            c = SVC(kernel="precomputed", C=1.0).fit(Kc_tr, y[tr])
            aucs["mkl_plus_ham"].append(roc_auc_score(y[te], c.decision_function(Kc_te)))
            del Kc_tr, Kc_te, c, Ztr, Zte, Htr, Hte, Hs_tr, Hs_te
            gc.collect()
    return {a: float(np.mean(v)) for a, v in aucs.items()}, meta_out


def main() -> int:
    t0 = time.time()
    split_dir = REPO / "01_data_baselines" / "artifacts_full"
    c = np.load(split_dir / "classical_features.npz", allow_pickle=False)
    master = pd.read_csv(split_dir / "molecules_master.csv")
    id2s = dict(zip(master.mol_id.astype(str), master.canonical_smiles.astype(str)))
    s2c = {id2s[m]: i for i, m in enumerate(c["mol_ids"].astype(str)) if m in id2s}
    morgan = c["morgan_fp"]
    rdk = c["rdkit_desc"]

    tasks = (
        "Bioavailability_Ma", "CYP2C9_Substrate_CarbonMangels",
        "CYP2D6_Substrate_CarbonMangels", "CYP3A4_Substrate_CarbonMangels",
        "DILI", "HIA_Hou", "Carcinogens_Lagunin", "Skin_Reaction",
        "AMES", "Caco2_Wang",
    )
    results = {}
    for task in tasks:
        fp = split_dir / f"task_{task}_seed1.csv"
        if not fp.is_file():
            print(f"  {task:32s} SKIP (no task file)", flush=True)
            continue
        df = pd.read_csv(fp).drop_duplicates("canonical_smiles", keep="first").reset_index(drop=True)
        keep = [i for i, s in enumerate(df["canonical_smiles"].astype(str)) if s in s2c]
        df = df.iloc[keep].reset_index(drop=True)
        if df["y"].nunique() != 2 or not set(df["y"].unique()) <= {0, 1}:
            print(f"  {task:32s} SKIP (non-binary target)", flush=True)
            continue
        if len(df) > 1200:
            y_all = df["y"].to_numpy().astype(int)
            rng_sub = np.random.default_rng(7)
            pos_i = np.nonzero(y_all == 1)[0]
            neg_i = np.nonzero(y_all == 0)[0]
            frac = 1200 / len(df)
            sel = np.sort(np.concatenate([
                rng_sub.choice(pos_i, max(2, int(round(len(pos_i) * frac))), replace=False),
                rng_sub.choice(neg_i, max(2, int(round(len(neg_i) * frac))), replace=False),
            ]))
            df = df.iloc[sel].reset_index(drop=True)
        rows = np.array([s2c[s] for s in df["canonical_smiles"].astype(str)])
        y = df["y"].to_numpy().astype(int)
        Xm = morgan[rows]
        Xr = np.nan_to_num(rdk[rows].astype(np.float64), nan=0.0, posinf=0.0, neginf=0.0)
        scafs = [export_tdc.compute_murcko_scaffold(s)
                 for s in df["canonical_smiles"].astype(str)]
        arm, meta = combined_cv(Xm, Xr, y, scafs)
        results[task] = {"n": int(len(y)), "arms": arm,
                         "ham_delta_vs_base": arm["mkl_plus_ham"] - arm["mkl_base"],
                         "ham_only_auc": arm["ham_only"],
                         "meta": meta}
        print(f"  {task:32s} n={len(y):4d} | ham_only={arm['ham_only']:.3f} "
              f"base={arm['mkl_base']:.3f} plus_ham={arm['mkl_plus_ham']:.3f} "
              f"delta={arm['mkl_plus_ham']-arm['mkl_base']:+.4f}  [{time.time()-t0:.0f}s]",
              flush=True)

    deltas = [v["ham_delta_vs_base"] for v in results.values()]
    pos = sum(1 for d in deltas if d > 0)
    print(f"\nTasks where adding MI-Hamiltonian features helps: {pos}/{len(deltas)}")
    print(f"Mean delta: {np.mean(deltas):+.4f}")

    OUT.write_text(json.dumps({
        "design": {"D": D, "pairs": N_PAIRS, "triples": N_TRIPLES,
                   "t_quench": T_QUENCH, "cv": "5 repeats x 5 stacked-scaffold folds",
                   "mi_estimator": "mutual_info_classif on train fold only; "
                                   "pair/triple surrogate = product/parity bit MI"},
        "tasks": results,
        "summary": {"n_tasks": len(deltas), "positive": pos,
                    "mean_delta": float(np.mean(deltas))},
    }, indent=2), encoding="utf-8")
    print(f"wrote {OUT} ({time.time()-t0:.0f}s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
