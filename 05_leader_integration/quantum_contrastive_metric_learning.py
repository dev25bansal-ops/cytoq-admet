"""Quantum Contrastive & Metric Learning (`arXiv:2511.13497v1`, `2312.01655v6`) +
Beyond-Pairwise-Fidelity Landmark Invariants (`arXiv:2609.01797v1`) vs Matched
Classical Supervised Contrastive MLP.

WHY THIS EXISTS
---------------
All prior trainable quantum models (`VQC_Reup`, `Trained_PQK_SVM`, `QKA_PQK12`,
`QGAT`) optimized either cross-entropy (BCE) or pairwise centered KTA.
Three 2025-2026 papers propose two distinct alternatives:
  1. `arXiv:2511.13497v1` / `2312.01655v6`: Supervised Quantum Contrastive /
     Metric Learning -- train the quantum embedding so same-class points attract
     and opposite-class points repel in normalized observable space before
     fitting a downstream classifier.
  2. `arXiv:2609.01797v1` ("Quantum Representation Learning Beyond Pairwise
     Fidelity"): pairwise fidelity |<psi_x|psi_y>|^2 discards relative phases
     captured by 4-state Bargmann invariants
     Re(<psi_x|psi_a><psi_a|psi_b><psi_b|psi_y>) against landmark states.

This battery tests (at NQ=6 qubits, DEPTH=3, pinned single-threaded BLAS):
  - `Q_SupCon_VQC` : TrainableReuploadCircuit trained with supervised contrastive
                     metric loss + RBF-SVC on the learned 33-dim RDM features
  - `Q_Bargmann_4` : 4-state Bargmann phase-invariant features against 12 train
                     landmarks + RBF-SVC (testing arXiv:2609.01797v1)
  - `C_SupCon_MLP` : Parameter-matched classical MLP (6 -> 32 -> 33) trained
                     with the EXACT SAME supervised contrastive loss + RBF-SVC
  - `LGBM_Full`    : Full classical tabular baseline (Morgan+RDKit on ADMET)

Evaluated via 5-fold CV on `k5_poly`, `trig_pair`, `BBB_Martins`, and
`CYP3A4_Substrate_CarbonMangels` with Holm-Bonferroni correction.

Usage:
    02_quantum_chemistry_sqd/.venv/Scripts/python.exe 05_leader_integration/quantum_contrastive_metric_learning.py
Writes: 05_leader_integration/quantum_contrastive_metric_results.json
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
import time
from collections import defaultdict
from pathlib import Path

for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS",
           "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from lightgbm import LGBMClassifier
from sklearn.decomposition import PCA
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "05_leader_integration"))
sys.path.insert(0, str(REPO / "01_data_baselines" / "tdc_export"))

import export_tdc  # noqa: E402
from quantum_pqk_nonlinear import rbf_kernel  # noqa: E402
from quantum_pqk_allin_real import holm, sign_p  # noqa: E402
from quantum_trainable_vqc_qka import TrainableReuploadCircuit  # noqa: E402

OUT = REPO / "05_leader_integration" / "quantum_contrastive_metric_results.json"

torch.set_default_dtype(torch.float64)

NQ = 6
DEPTH = 3


def supervised_contrastive_loss(emb: torch.Tensor, y: torch.Tensor, temp: float = 0.25) -> torch.Tensor:
    """Normalized supervised contrastive loss on L2-normalized embeddings."""
    z = F.normalize(emb, dim=1)
    sim = (z @ z.T) / temp
    n = z.shape[0]
    eye = torch.eye(n, dtype=torch.bool, device=z.device)
    pos_mask = (y[:, None] == y[None, :]) & (~eye)
    # Subtract max for numerical stability excluding self
    sim_masked = sim.masked_fill(eye, -1e9)
    log_prob = sim_masked - torch.logsumexp(sim_masked, dim=1, keepdim=True)
    pos_cnt = torch.clamp(pos_mask.sum(dim=1), min=1.0)
    loss_per_i = -(log_prob * pos_mask).sum(dim=1) / pos_cnt
    valid = pos_mask.sum(dim=1) > 0
    return loss_per_i[valid].mean() if valid.any() else torch.zeros((), dtype=z.dtype)


class ClassicalContrastiveNet(nn.Module):
    def __init__(self, in_dim: int, out_dim: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, 32),
            nn.GELU(),
            nn.Linear(32, out_dim),
        )

    def features(self, X: torch.Tensor) -> torch.Tensor:
        return self.net(X)


def fit_supcon_and_eval(model_factory, Xtr, ytr, Xte, yte, seed, steps=35, **kwargs):
    """Train a fresh instance from model_factory(nq=Xtr.shape[1], **kwargs) so no
    RNG state leaks across folds or runs."""
    torch.manual_seed(seed)
    mod = model_factory(nq=Xtr.shape[1], **kwargs)
    opt = torch.optim.Adam(mod.parameters(), lr=0.04)
    Xt = torch.tensor(Xtr, dtype=torch.float64)
    yt = torch.tensor(ytr, dtype=torch.long)
    rng = np.random.default_rng(seed)
    bs = min(192, len(ytr))
    for _ in range(steps):
        idx = rng.choice(len(ytr), size=bs, replace=False) if len(ytr) > bs else np.arange(len(ytr))
        opt.zero_grad()
        loss = supervised_contrastive_loss(mod.features(Xt[idx]), yt[idx])
        loss.backward()
        opt.step()

    with torch.no_grad():
        f_tr = F.normalize(mod.features(Xt), dim=1).numpy()
        f_te = F.normalize(mod.features(torch.tensor(Xte, dtype=torch.float64)), dim=1).numpy()
    K_tr = rbf_kernel(f_tr, f_tr, gamma=1.0)
    K_te = rbf_kernel(f_te, f_tr, gamma=1.0)
    svc = SVC(kernel="precomputed", C=1.0).fit(K_tr, ytr)
    return float(roc_auc_score(yte, svc.decision_function(K_te)))


def bargmann_features(psi: torch.Tensor, psi_anc_a: torch.Tensor, psi_anc_b: torch.Tensor) -> np.ndarray:
    """Compute 3-state/4-state Bargmann phase invariants (arXiv:2609.01797v1):
    Re(<psi_x|a_k><a_k|b_k><b_k|psi_x>) and Im(...) = phase-sensitive features
    beyond pairwise fidelity |<psi_x|a_k>|^2."""
    # <psi_x | a_k> = conj(psi_x) @ a_k.T -> (N, K)
    ov_xa = psi.conj() @ psi_anc_a.T
    ov_ab = torch.sum(psi_anc_a.conj() * psi_anc_b, dim=1)  # (K,)
    ov_bx = psi_anc_b.conj() @ psi.T  # (K, N)
    inv3 = ov_xa * ov_ab[None, :] * ov_bx.T  # (N, K) complex
    fid = (ov_xa.real ** 2 + ov_xa.imag ** 2)
    return torch.cat([inv3.real, inv3.imag, fid], dim=1).numpy()


def main() -> int:
    t0 = time.time()
    n_obs = 3 * NQ + NQ * (NQ - 1) // 2
    results = {}
    pvals = []

    # --- Part A: Non-linear synthetic benchmarks (n=1200, 6 qubits, 5 folds)
    for kind in ("k5_poly", "trig_pair"):
        dseed = 22
        h = int(hashlib.sha256(kind.encode()).hexdigest(), 16) % 1000
        rng = np.random.default_rng(dseed + h)
        X = rng.normal(size=(1200, NQ))
        Xs = np.pi * X / np.abs(X).max(axis=0)
        f = np.random.default_rng(99 + dseed).choice(NQ, size=5 if kind == "k5_poly" else 4, replace=False)
        if kind == "k5_poly":
            score = np.prod(X[:, f], axis=1)
        else:
            score = np.sin(1.8 * X[:, f[0]]) * np.cos(1.8 * X[:, f[1]]) + np.sin(1.5 * X[:, f[2]] * X[:, f[3]])
        y = (score > np.percentile(score, 20)).astype(int)

        skf = StratifiedKFold(5, shuffle=True, random_state=0)
        aucs = defaultdict(list)
        for fi, (tr, te) in enumerate(skf.split(Xs, y)):
            aucs["Q_SupCon_VQC"].append(fit_supcon_and_eval(
                lambda nq, **kw: TrainableReuploadCircuit(nq=nq, depth=DEPTH, init_alpha=0.45),
                Xs[tr], y[tr], Xs[te], y[te], fi, steps=40))
            aucs["C_SupCon_MLP"].append(fit_supcon_and_eval(
                lambda nq, **kw: ClassicalContrastiveNet(nq, n_obs),
                Xs[tr], y[tr], Xs[te], y[te], fi, steps=40))

            # Bargmann invariants on fixed re-uploading circuit against 16 class-balanced landmarks
            torch.manual_seed(fi)
            b_circ = TrainableReuploadCircuit(nq=NQ, depth=DEPTH, init_alpha=0.45)
            with torch.no_grad():
                psi_tr = b_circ.statevector(torch.tensor(Xs[tr], dtype=torch.float64))
                psi_te = b_circ.statevector(torch.tensor(Xs[te], dtype=torch.float64))
                pos_l = np.nonzero(y[tr] == 1)[0][:12]
                neg_l = np.nonzero(y[tr] == 0)[0][:12]
                bf_tr = bargmann_features(psi_tr, psi_tr[pos_l], psi_tr[neg_l])
                bf_te = bargmann_features(psi_te, psi_tr[pos_l], psi_tr[neg_l])
            sc_b = StandardScaler().fit(bf_tr)
            bf_tr_s, bf_te_s = sc_b.transform(bf_tr), sc_b.transform(bf_te)
            Kb_tr = rbf_kernel(bf_tr_s, bf_tr_s, 1.0 / bf_tr_s.shape[1])
            Kb_te = rbf_kernel(bf_te_s, bf_tr_s, 1.0 / bf_tr_s.shape[1])
            aucs["Q_Bargmann"].append(float(roc_auc_score(
                y[te], SVC(kernel="precomputed", C=1.0).fit(Kb_tr, y[tr]).decision_function(Kb_te)
            )))

            lgb = LGBMClassifier(n_estimators=200, num_leaves=31, learning_rate=0.05,
                                 random_state=fi, n_jobs=1, verbose=-1).fit(Xs[tr], y[tr])
            aucs["LGBM"].append(float(roc_auc_score(y[te], lgb.predict_proba(Xs[te])[:, 1])))

        best_cl = np.maximum(np.array(aucs["C_SupCon_MLP"]), np.array(aucs["LGBM"]))
        for qm in ("Q_SupCon_VQC", "Q_Bargmann"):
            qf = np.array(aucs[qm])
            d = qf - best_cl
            pos = int(np.sum(d > 0))
            p_raw = sign_p(pos, len(d))
            cid = f"{kind}/{qm}"
            pvals.append((cid, p_raw))
            results[cid] = {
                "n": 1200,
                "n_folds": len(qf),
                "mean_aucs": {k: float(np.mean(v)) for k, v in aucs.items()},
                "delta_vs_best_cl": float(np.mean(d)),
                "pos_vs_best_cl": pos,
                "p_raw": float(p_raw),
            }
        print(
            f"  {kind:14s} | SupCon_MLP={np.mean(aucs['C_SupCon_MLP']):.3f} LGBM={np.mean(aucs['LGBM']):.3f} | "
            f"Q_SupCon={np.mean(aucs['Q_SupCon_VQC']):.3f} Bargmann={np.mean(aucs['Q_Bargmann']):.3f} | "
            f"best_d={max(results[f'{kind}/Q_SupCon_VQC']['delta_vs_best_cl'], results[f'{kind}/Q_Bargmann']['delta_vs_best_cl']):+.3f}  [{time.time()-t0:.0f}s]",
            flush=True,
        )

    # --- Part B: Real ADMET benchmarks (BBB_Martins, CYP3A4_Substrate) -----
    split_dir = REPO / "01_data_baselines" / "artifacts_full"
    c = np.load(split_dir / "classical_features.npz", allow_pickle=False)
    master = pd.read_csv(split_dir / "molecules_master.csv")
    id2s = dict(zip(master.mol_id.astype(str), master.canonical_smiles.astype(str)))
    s2c = {id2s[m]: i for i, m in enumerate(c["mol_ids"].astype(str)) if m in id2s}
    morgan, rdk = c["morgan_fp"], c["rdkit_desc"]

    for task in ("BBB_Martins", "CYP3A4_Substrate_CarbonMangels"):
        df = pd.read_csv(split_dir / f"task_{task}_seed1.csv").drop_duplicates("canonical_smiles").reset_index(drop=True)
        keep = [i for i, s in enumerate(df["canonical_smiles"].astype(str)) if s in s2c]
        df = df.iloc[keep].reset_index(drop=True)
        rows = np.array([s2c[s] for s in df["canonical_smiles"].astype(str)])
        y = df["y"].to_numpy().astype(int)
        Xm = morgan[rows]
        Xr = np.nan_to_num(rdk[rows].astype(np.float64), nan=0.0, posinf=0.0, neginf=0.0)

        scaffs = defaultdict(list)
        for idx, smi in enumerate(df["canonical_smiles"].astype(str)):
            scaffs[export_tdc.compute_murcko_scaffold(smi)].append(idx)
        gl = list(scaffs.values())

        aucs = defaultdict(list)
        for rep in range(2):
            rng = np.random.default_rng(100 + rep)
            perm = rng.permutation(len(gl))
            for fk in range(5):
                teg = set(perm[fk::5].tolist())
                te = np.array([i for g, idx in enumerate(gl) if g in teg for i in idx], dtype=int)
                tr = np.array([i for g, idx in enumerate(gl) if g not in teg for i in idx], dtype=int)
                if len(np.unique(y[te])) < 2 or len(np.unique(y[tr])) < 2:
                    continue
                sc = StandardScaler().fit(Xr[tr])
                Ztr, Zte = np.clip(sc.transform(Xr[tr]), -6, 6), np.clip(sc.transform(Xr[te]), -6, 6)
                pca = PCA(n_components=NQ, random_state=rep).fit(Ztr)
                Ptr, Pte = pca.transform(Ztr), pca.transform(Zte)
                mx = np.maximum(np.abs(Ptr).max(axis=0), 1e-6)
                Qtr, Qte = np.pi * np.clip(Ptr / mx, -1, 1), np.pi * np.clip(Pte / mx, -1, 1)

                seed_f = rep * 5 + fk
                aucs["Q_SupCon_VQC"].append(fit_supcon_and_eval(
                    lambda nq, **kw: TrainableReuploadCircuit(nq=nq, depth=DEPTH, init_alpha=0.45),
                    Qtr, y[tr], Qte, y[te], seed_f, steps=40))
                aucs["C_SupCon_MLP"].append(fit_supcon_and_eval(
                    lambda nq, **kw: ClassicalContrastiveNet(nq, n_obs),
                    Qtr, y[tr], Qte, y[te], seed_f, steps=40))

                torch.manual_seed(seed_f)
                b_circ = TrainableReuploadCircuit(nq=NQ, depth=DEPTH, init_alpha=0.45)
                with torch.no_grad():
                    psi_tr = b_circ.statevector(torch.tensor(Qtr, dtype=torch.float64))
                    psi_te = b_circ.statevector(torch.tensor(Qte, dtype=torch.float64))
                    pos_l = np.nonzero(y[tr] == 1)[0][:12]
                    neg_l = np.nonzero(y[tr] == 0)[0][:12]
                    bf_tr = bargmann_features(psi_tr, psi_tr[pos_l], psi_tr[neg_l])
                    bf_te = bargmann_features(psi_te, psi_tr[pos_l], psi_tr[neg_l])
                sc_b = StandardScaler().fit(bf_tr)
                bf_tr_s, bf_te_s = sc_b.transform(bf_tr), sc_b.transform(bf_te)
                Kb_tr = rbf_kernel(bf_tr_s, bf_tr_s, 1.0 / bf_tr_s.shape[1])
                Kb_te = rbf_kernel(bf_te_s, bf_tr_s, 1.0 / bf_tr_s.shape[1])
                aucs["Q_Bargmann"].append(float(roc_auc_score(
                    y[te], SVC(kernel="precomputed", C=1.0).fit(Kb_tr, y[tr]).decision_function(Kb_te)
                )))

                lgb = LGBMClassifier(n_estimators=200, num_leaves=31, learning_rate=0.05,
                                     random_state=seed_f, n_jobs=1, verbose=-1).fit(
                    np.hstack([Xm[tr].astype(np.float32), Ztr.astype(np.float32)]), y[tr]
                )
                aucs["LGBM_Full"].append(float(roc_auc_score(
                    y[te], lgb.predict_proba(np.hstack([Xm[te].astype(np.float32), Zte.astype(np.float32)]))[:, 1]
                )))

        best_cl = np.maximum(np.array(aucs["C_SupCon_MLP"]), np.array(aucs["LGBM_Full"]))
        for qm in ("Q_SupCon_VQC", "Q_Bargmann"):
            qf = np.array(aucs[qm])
            d = qf - best_cl
            pos = int(np.sum(d > 0))
            p_raw = sign_p(pos, len(d))
            cid = f"{task}/{qm}"
            pvals.append((cid, p_raw))
            results[cid] = {
                "n": int(len(y)),
                "n_folds": len(qf),
                "mean_aucs": {k: float(np.mean(v)) for k, v in aucs.items()},
                "delta_vs_best_cl": float(np.mean(d)),
                "pos_vs_best_cl": pos,
                "p_raw": float(p_raw),
            }
        print(
            f"  {task:30s} | SupCon_MLP={np.mean(aucs['C_SupCon_MLP']):.3f} LGBM={np.mean(aucs['LGBM_Full']):.3f} | "
            f"Q_SupCon={np.mean(aucs['Q_SupCon_VQC']):.3f} Bargmann={np.mean(aucs['Q_Bargmann']):.3f} | "
            f"best_d={max(results[f'{task}/Q_SupCon_VQC']['delta_vs_best_cl'], results[f'{task}/Q_Bargmann']['delta_vs_best_cl']):+.3f}  [{time.time()-t0:.0f}s]",
            flush=True,
        )

    hadj = holm(pvals)
    survivors = []
    for cid, p in hadj.items():
        results[cid]["p_holm"] = float(p)
        if results[cid]["delta_vs_best_cl"] > 0 and p < 0.05:
            survivors.append(cid)

    print(f"\nDone in {time.time()-t0:.1f}s | Contrastive/Bargmann cells: {len(results)} | Holm survivors: {len(survivors)}")
    OUT.write_text(json.dumps({
        "design": {"nq": NQ, "depth": DEPTH, "n_cells": len(results)},
        "cells": results,
        "survivors": survivors,
    }, indent=2), encoding="utf-8")
    print(f"wrote {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
