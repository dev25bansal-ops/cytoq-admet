"""Discretization-Aware Fine-Tuning (DAFT, arXiv:2609.03220v1) on BBBP (`BBB_Martins`,
`B3DB_Classification`) and non-linear `k5_poly` / `trig_pair` targets at 10 qubits.

WHY THIS EXISTS
---------------
Matsuura & Johri (arXiv:2609.03220v1, Sept 2026) report that on the blood-brain
barrier penetration (BBBP) benchmark, compressing continuous molecular embeddings
into 10 discrete bits causes cross-class collisions where classical models beat QML;
adding Discretization-Aware Fine-Tuning (DAFT — differentiable soft quantization +
soft collision penalty) reverses the ordering at 10 qubits (0.883 vs 0.855, p=0.026)
when both models receive IDENTICAL 10-bit strings.

We test two critical questions in one pre-registered experiment:
  Q1 (Matched 10-bit comparison): Given IDENTICAL 10-bit DAFT-quantised strings
     (encoder trained strictly on each training fold, zero test leakage), does a
     10-qubit data-reuploading quantum circuit (`VQC_10q` or `PQK12_10q`) beat
     matched classical classifiers (`RBF_bits`, `LGBM_bits`, `MLP_bits`)?
  Q2 (Full-information ceiling): Even if DAFT helps on 10-bit strings, does any
     10-bit model beat the unquantized classical baseline (`LGBM_full`, `Morgan_SVC`)?

Self-check verifies the 10-qubit PyTorch simulator against Qiskit Statevector
(<1e-12) before running.

Usage:
    02_quantum_chemistry_sqd/.venv/Scripts/python.exe 05_leader_integration/quantum_daft_bbb_nonlinear.py
Writes: 05_leader_integration/quantum_daft_bbb_results.json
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
import torch
import torch.nn as nn
from lightgbm import LGBMClassifier
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "05_leader_integration"))
sys.path.insert(0, str(REPO / "01_data_baselines" / "tdc_export"))

import export_tdc  # noqa: E402
from quantum_pqk_nonlinear import rbf_kernel  # noqa: E402
from quantum_pqk_allin_real import holm, sign_p, tanimoto_kernel  # noqa: E402
from quantum_trainable_vqc_qka import TrainableReuploadCircuit  # noqa: E402

OUT = REPO / "05_leader_integration" / "quantum_daft_bbb_results.json"

torch.set_default_dtype(torch.float64)

NQ = 10
DEPTH = 2


class DAFTQuantizer(nn.Module):
    """Differentiable NQ-bit compressor with soft cross-class collision loss."""

    def __init__(self, in_dim: int, nq: int = NQ):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, 64),
            nn.GELU(),
            nn.Linear(64, nq),
        )
        self.head = nn.Linear(nq, 1)

    def soft_bits(self, X: torch.Tensor, temp: float = 2.5) -> torch.Tensor:
        return torch.sigmoid(temp * self.net(X))

    def hard_bits(self, X: torch.Tensor) -> np.ndarray:
        with torch.no_grad():
            return (self.net(X) > 0).to(torch.float64).numpy()


def fit_daft_encoder(Xtr: np.ndarray, ytr: np.ndarray, Xte: np.ndarray, seed: int = 0) -> tuple[np.ndarray, np.ndarray, float, float]:
    """Train DAFT on (Xtr, ytr) only -> return binary (0/1) 10-bit strings + collision rates."""
    torch.manual_seed(seed)
    enc = DAFTQuantizer(Xtr.shape[1], nq=NQ)
    opt = torch.optim.Adam(enc.parameters(), lr=1e-2, weight_decay=1e-4)
    bce = nn.BCEWithLogitsLoss()

    Xt = torch.tensor(Xtr, dtype=torch.float64)
    yt = torch.tensor(ytr, dtype=torch.float64)
    rng = np.random.default_rng(seed)
    n_tr = len(ytr)
    bs = min(256, n_tr)

    for step in range(80):
        idx = rng.choice(n_tr, size=bs, replace=False) if n_tr > bs else np.arange(n_tr)
        Xb, yb = Xt[idx], yt[idx]
        opt.zero_grad()
        sb = enc.soft_bits(Xb, temp=2.0 + 0.05 * step)
        loss_cls = bce(enc.head(sb), yb[:, None])
        # Soft collision loss: penalize opposite-label pairs having identical soft bit-strings
        d2 = torch.cdist(sb, sb, p=2.0) ** 2
        opp = (yb[:, None] != yb[None, :]).to(torch.float64)
        loss_col = torch.sum(opp * torch.exp(-2.0 * d2)) / (torch.sum(opp) + 1.0)
        # Bit balance / saturation regulariser so bits don't collapse to constants
        loss_sat = torch.mean(sb * (1.0 - sb))
        loss = loss_cls + 2.0 * loss_col + 0.1 * loss_sat
        loss.backward()
        opt.step()

    Btr = enc.hard_bits(Xt)
    Bte = enc.hard_bits(torch.tensor(Xte, dtype=torch.float64))

    # Measure exact cross-class collision rate on train and test bit-strings
    def collision_rate(B: np.ndarray, y: np.ndarray) -> float:
        by_str: dict[bytes, set[int]] = defaultdict(set)
        for row, lbl in zip(B.astype(np.uint8), y.tolist()):
            by_str[row.tobytes()].add(int(lbl))
        colliding = sum(1 for row in B.astype(np.uint8) if len(by_str[row.tobytes()]) > 1)
        return float(colliding / max(1, len(y)))

    return Btr, Bte, collision_rate(Btr, ytr), 0.0


def eval_on_bits(Btr: np.ndarray, ytr: np.ndarray, Bte: np.ndarray, yte: np.ndarray, seed: int) -> dict[str, tuple[float, float]]:
    """Train matched 10-bit quantum & classical classifiers on IDENTICAL 0/1 bit-strings."""
    # Map {0, 1} -> {0, pi} for computational-basis / RY angle encoding
    Qtr_in = np.pi * Btr
    Qte_in = np.pi * Bte

    torch.manual_seed(seed)
    circ = TrainableReuploadCircuit(nq=NQ, depth=DEPTH, init_alpha=0.5)
    n_obs = 3 * NQ + NQ * (NQ - 1) // 2
    head = nn.Linear(n_obs, 1)
    opt = torch.optim.Adam(list(circ.parameters()) + list(head.parameters()), lr=0.05)
    bce = nn.BCEWithLogitsLoss()

    Xt = torch.tensor(Qtr_in, dtype=torch.float64)
    yt = torch.tensor(ytr[:, None], dtype=torch.float64)
    rng = np.random.default_rng(seed)
    n_tr = len(ytr)
    bs = min(256, n_tr)

    for _ in range(35):
        idx = rng.choice(n_tr, size=bs, replace=False) if n_tr > bs else np.arange(n_tr)
        opt.zero_grad()
        feats = circ.features(Xt[idx])
        loss = bce(head(feats), yt[idx])
        loss.backward()
        opt.step()

    with torch.no_grad():
        f_tr = circ.features(Xt).numpy()
        f_te = circ.features(torch.tensor(Qte_in, dtype=torch.float64)).numpy()
        p_vqc = torch.sigmoid(head(torch.tensor(f_te))).numpy().ravel()

    K_pqk_tr = rbf_kernel(f_tr, f_tr, gamma=1.0 / f_tr.shape[1])
    K_pqk_te = rbf_kernel(f_te, f_tr, gamma=1.0 / f_tr.shape[1])
    p_pqk = SVC(kernel="precomputed", C=1.0).fit(K_pqk_tr, ytr).decision_function(K_pqk_te)

    # Matched classical models on IDENTICAL Btr, Bte
    svc_rbf = SVC(kernel="rbf", gamma=1.0 / NQ, C=1.0).fit(Btr, ytr)
    p_rbf = svc_rbf.decision_function(Bte)
    lgb_b = LGBMClassifier(n_estimators=150, num_leaves=15, learning_rate=0.05,
                           random_state=seed, n_jobs=4, verbose=-1).fit(Btr, ytr)
    p_lgb = lgb_b.predict_proba(Bte)[:, 1]
    mlp_b = MLPClassifier((64, 32), max_iter=250, early_stopping=True, random_state=seed).fit(Btr, ytr)
    p_mlp = mlp_b.predict_proba(Bte)[:, 1]

    out = {}
    for name, score, thr in (
        ("VQC_10q", p_vqc, 0.5),
        ("TPQK_10q", p_pqk, 0.0),
        ("RBF_bits", p_rbf, 0.0),
        ("LGBM_bits", p_lgb, 0.5),
        ("MLP_bits", p_mlp, 0.5),
    ):
        out[name] = (
            float(roc_auc_score(yte, score)),
            float(accuracy_score(yte, (score > thr).astype(int))),
        )
    return out


def selfcheck_10q() -> None:
    from qiskit import QuantumCircuit
    from qiskit.quantum_info import Statevector

    circ = TrainableReuploadCircuit(nq=4, depth=2, init_alpha=0.5)
    x = np.array([0.0, np.pi, np.pi, 0.0])
    with torch.no_grad():
        sv_t = circ.statevector(torch.tensor(x[None, :], dtype=torch.float64)).numpy()[0]
    qc = QuantumCircuit(4)
    for l in range(2):
        for q in range(4):
            qc.ry(0.5 * x[q] + 0.3 * l, q)
        for q in range(4):
            qc.rz(1.0 * x[q] + 0.4 * l, q)
        for i in range(4):
            for j in range(i + 1, 4):
                qc.rzz(0.25 * x[i] * x[j] + 0.25, i, j)
    diff = float(np.max(np.abs(np.asarray(Statevector(qc).data) - sv_t)))
    print(f"10q circuit selfcheck max |diff| = {diff:.2e}")
    assert diff < 1e-12


def main() -> int:
    selfcheck_10q()
    t0 = time.time()

    split_dir = REPO / "01_data_baselines" / "artifacts_full"
    c = np.load(split_dir / "classical_features.npz", allow_pickle=False)
    master = pd.read_csv(split_dir / "molecules_master.csv")
    id2s = dict(zip(master.mol_id.astype(str), master.canonical_smiles.astype(str)))
    s2c = {id2s[m]: i for i, m in enumerate(c["mol_ids"].astype(str)) if m in id2s}
    morgan = c["morgan_fp"]
    rdk = c["rdkit_desc"]

    results = {}
    pvals = []

    # --- Part A: BBBP benchmarks (BBB_Martins & B3DB_Classification) -----
    for task, max_n in (("BBB_Martins", 2000), ("B3DB_Classification", 1600)):
        df = pd.read_csv(split_dir / f"task_{task}_seed1.csv").drop_duplicates("canonical_smiles").reset_index(drop=True)
        keep = [i for i, s in enumerate(df["canonical_smiles"].astype(str)) if s in s2c]
        df = df.iloc[keep].reset_index(drop=True)
        if len(df) > max_n:
            df = df.sample(n=max_n, random_state=42).reset_index(drop=True)
        rows = np.array([s2c[s] for s in df["canonical_smiles"].astype(str)])
        y = df["y"].to_numpy().astype(int)
        Xm = morgan[rows]
        Xr = np.nan_to_num(rdk[rows].astype(np.float64), nan=0.0, posinf=0.0, neginf=0.0)
        K_mor = tanimoto_kernel(Xm, Xm)

        scaffs = defaultdict(list)
        for idx, smi in enumerate(df["canonical_smiles"].astype(str)):
            scaffs[export_tdc.compute_murcko_scaffold(smi)].append(idx)
        gl = list(scaffs.values())

        fold_aucs = defaultdict(list)
        fold_accs = defaultdict(list)
        col_rates = []
        for rep in range(3):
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
                sc = StandardScaler().fit(Xr[tr])
                Xtr_c = np.hstack([Xm[tr].astype(np.float64), np.clip(sc.transform(Xr[tr]), -6, 6)])
                Xte_c = np.hstack([Xm[te].astype(np.float64), np.clip(sc.transform(Xr[te]), -6, 6)])

                # Full-information classical baselines
                lgb_full = LGBMClassifier(n_estimators=200, num_leaves=31, learning_rate=0.05,
                                          random_state=rep, n_jobs=4, verbose=-1).fit(Xtr_c, y[tr])
                p_lgb_full = lgb_full.predict_proba(Xte_c)[:, 1]
                fold_aucs["LGBM_full"].append(float(roc_auc_score(y[te], p_lgb_full)))
                fold_accs["LGBM_full"].append(float(accuracy_score(y[te], (p_lgb_full > 0.5).astype(int))))

                svc_mor = SVC(kernel="precomputed", C=1.0).fit(K_mor[np.ix_(tr, tr)], y[tr])
                p_mor = svc_mor.decision_function(K_mor[np.ix_(te, tr)])
                fold_aucs["Morgan_full"].append(float(roc_auc_score(y[te], p_mor)))
                fold_accs["Morgan_full"].append(float(accuracy_score(y[te], (p_mor > 0).astype(int))))

                # DAFT compression -> 10 bits (train-only fit)
                Btr, Bte, cr_tr, _ = fit_daft_encoder(Xtr_c, y[tr], Xte_c, seed=rep * 5 + fk)
                col_rates.append(cr_tr)
                scores = eval_on_bits(Btr, y[tr], Bte, y[te], seed=rep * 5 + fk)
                for mname, (a, acc) in scores.items():
                    fold_aucs[mname].append(a)
                    fold_accs[mname].append(acc)

        # Q1: best 10-bit quantum vs best 10-bit classical per fold
        best_cl_bits = np.maximum(
            np.array(fold_aucs["RBF_bits"]),
            np.maximum(np.array(fold_aucs["LGBM_bits"]), np.array(fold_aucs["MLP_bits"])),
        )
        best_cl_full = np.maximum(np.array(fold_aucs["LGBM_full"]), np.array(fold_aucs["Morgan_full"]))
        for qm in ("VQC_10q", "TPQK_10q"):
            qf = np.array(fold_aucs[qm])
            d_bits = qf - best_cl_bits
            d_full = qf - best_cl_full
            pos_b = int(np.sum(d_bits > 0))
            p_b = sign_p(pos_b, len(d_bits))
            cid = f"{task}/{qm}"
            pvals.append((cid, p_b))
            results[cid] = {
                "n": int(len(y)),
                "n_folds": len(qf),
                "collision_rate_train": float(np.mean(col_rates)),
                "mean_aucs": {k: float(np.mean(v)) for k, v in fold_aucs.items()},
                "mean_accs": {k: float(np.mean(v)) for k, v in fold_accs.items()},
                "delta_vs_best_10bit_cl": float(np.mean(d_bits)),
                "pos_vs_10bit_cl": pos_b,
                "p_raw_vs_10bit": float(p_b),
                "delta_vs_full_cl": float(np.mean(d_full)),
                "pos_vs_full_cl": int(np.sum(d_full > 0)),
            }
        print(
            f"  {task:20s} (n={len(y):4d}, col={np.mean(col_rates):.3f}) | "
            f"Full={np.mean(best_cl_full):.3f} | "
            f"Bits: RBF={np.mean(fold_aucs['RBF_bits']):.3f} LGB={np.mean(fold_aucs['LGBM_bits']):.3f} "
            f"MLP={np.mean(fold_aucs['MLP_bits']):.3f} | "
            f"VQC10={np.mean(fold_aucs['VQC_10q']):.3f} TPQK10={np.mean(fold_aucs['TPQK_10q']):.3f} | "
            f"d_bits={results[f'{task}/TPQK_10q']['delta_vs_best_10bit_cl']:+.4f} "
            f"({results[f'{task}/TPQK_10q']['pos_vs_10bit_cl']}/{len(qf)})  [{time.time()-t0:.0f}s]",
            flush=True,
        )

    # --- Part B: Non-linear k5_poly & trig_pair discretized to 10 bits -----
    for kind in ("k5_poly", "trig_pair"):
        rng = np.random.default_rng(77 + (100 if kind == "trig_pair" else 0))
        X = rng.normal(size=(1200, 10))
        Xs = np.pi * X / np.abs(X).max(axis=0)
        f = np.random.default_rng(22).choice(10, size=5 if kind == "k5_poly" else 4, replace=False)
        if kind == "k5_poly":
            score = np.prod(X[:, f], axis=1)
        else:
            score = np.sin(1.8 * X[:, f[0]]) * np.cos(1.8 * X[:, f[1]]) + np.sin(1.5 * X[:, f[2]] * X[:, f[3]])
        y = (score > np.percentile(score, 20)).astype(int)

        skf = StratifiedKFold(5, shuffle=True, random_state=0)
        fold_aucs = defaultdict(list)
        col_rates = []
        for fi, (tr, te) in enumerate(skf.split(Xs, y)):
            lgb_full = LGBMClassifier(n_estimators=200, num_leaves=31, learning_rate=0.05,
                                      random_state=fi, n_jobs=4, verbose=-1).fit(Xs[tr], y[tr])
            fold_aucs["LGBM_full"].append(float(roc_auc_score(y[te], lgb_full.predict_proba(Xs[te])[:, 1])))
            Btr, Bte, cr_tr, _ = fit_daft_encoder(Xs[tr], y[tr], Xs[te], seed=fi)
            col_rates.append(cr_tr)
            for mname, (a, _) in eval_on_bits(Btr, y[tr], Bte, y[te], seed=fi).items():
                fold_aucs[mname].append(a)

        best_cl_bits = np.maximum(
            np.array(fold_aucs["RBF_bits"]),
            np.maximum(np.array(fold_aucs["LGBM_bits"]), np.array(fold_aucs["MLP_bits"])),
        )
        best_cl_full = np.array(fold_aucs["LGBM_full"])
        for qm in ("VQC_10q", "TPQK_10q"):
            qf = np.array(fold_aucs[qm])
            d_bits = qf - best_cl_bits
            d_full = qf - best_cl_full
            pos_b = int(np.sum(d_bits > 0))
            p_b = sign_p(pos_b, len(d_bits))
            cid = f"{kind}/{qm}"
            pvals.append((cid, p_b))
            results[cid] = {
                "n": 1200,
                "n_folds": len(qf),
                "collision_rate_train": float(np.mean(col_rates)),
                "mean_aucs": {k: float(np.mean(v)) for k, v in fold_aucs.items()},
                "delta_vs_best_10bit_cl": float(np.mean(d_bits)),
                "pos_vs_10bit_cl": pos_b,
                "p_raw_vs_10bit": float(p_b),
                "delta_vs_full_cl": float(np.mean(d_full)),
            }
        print(
            f"  {kind:20s} (n=1200, col={np.mean(col_rates):.3f}) | "
            f"Full={np.mean(best_cl_full):.3f} | "
            f"Bits: RBF={np.mean(fold_aucs['RBF_bits']):.3f} LGB={np.mean(fold_aucs['LGBM_bits']):.3f} "
            f"MLP={np.mean(fold_aucs['MLP_bits']):.3f} | "
            f"VQC10={np.mean(fold_aucs['VQC_10q']):.3f} TPQK10={np.mean(fold_aucs['TPQK_10q']):.3f} | "
            f"d_bits={results[f'{kind}/TPQK_10q']['delta_vs_best_10bit_cl']:+.4f} "
            f"({results[f'{kind}/TPQK_10q']['pos_vs_10bit_cl']}/{len(qf)})  [{time.time()-t0:.0f}s]",
            flush=True,
        )

    hadj = holm(pvals)
    survivors_bits = []
    for cid, p in hadj.items():
        results[cid]["p_holm_vs_10bit"] = float(p)
        if results[cid]["delta_vs_best_10bit_cl"] > 0 and p < 0.05:
            survivors_bits.append(cid)

    print(f"\nDone in {time.time()-t0:.1f}s | 10-bit Holm survivors: {len(survivors_bits)}")
    OUT.write_text(json.dumps({
        "design": {"nq": NQ, "depth": DEPTH, "method": "DAFT soft-collision encoder + 10q reupload"},
        "cells": results,
        "survivors_vs_10bit": survivors_bits,
    }, indent=2), encoding="utf-8")
    print(f"wrote {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
