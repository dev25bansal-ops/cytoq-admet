"""Trainable Data-Reuploading VQC, Trained-Circuit PQK-SVM (arXiv:2604.26675),
and Trainable Quantum Kernel Alignment (QKA-PQK12) via exact PyTorch autograd.

WHY THIS EXISTS
---------------
Every quantum kernel and reservoir tested so far used FIXED encoding weights
(alpha, L, t_evol). This script removes that limitation by training the
quantum circuit parameters directly on each training fold with exact PyTorch
gradients over our 256-dim (8-qubit) statevector simulator:

  1. `VQC_Reup`: trainable 3-layer non-commuting data-reuploading circuit
     (per-qubit trainable scaling alpha_{l,q}, biases beta_{l,q}, and ZZ
     couplings J_{l,e}) + linear readout over 52 Bloch/ZZ observables.
  2. `Trained_PQK_SVM` (arXiv:2604.26675v2): uses the fold-trained VQC circuit
     as a learned nonlinear embedding into a Projected Quantum Kernel SVM.
  3. `QKA_PQK12`: optimises the circuit's encoding weights directly to maximise
     training-fold centered Kernel-Target Alignment (KTA) of PQK12, then fits SVC.

Self-check verifies the PyTorch simulator against Qiskit Statevector (<1e-12)
before running. Tested on nonlinear targets (k5_poly, trig_pair, n=1200) AND
three real ADMET endpoints (5 repeats x 5 scaffold folds, zero test leakage).

Usage:
    02_quantum_chemistry_sqd/.venv/Scripts/python.exe 05_leader_integration/quantum_trainable_vqc_qka.py
Writes: 05_leader_integration/quantum_trainable_vqc_qka_results.json
"""
from __future__ import annotations

import os as _os
for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS",
           "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    _os.environ.setdefault(_v, "1")

import hashlib
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from lightgbm import LGBMClassifier
from sklearn.decomposition import PCA
from sklearn.metrics import roc_auc_score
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

OUT = REPO / "05_leader_integration" / "quantum_trainable_vqc_qka_results.json"

torch.set_default_dtype(torch.float64)


def _torch_basis(nq: int):
    S = 1 << nq
    bits = ((np.arange(S)[:, None] >> np.arange(nq)) & 1).astype(np.float64)
    zsign = 1.0 - 2.0 * bits  # (S, nq)
    ii = [i for i in range(nq) for j in range(i + 1, nq)]
    jj = [j for i in range(nq) for j in range(i + 1, nq)]
    zz = zsign[:, ii] * zsign[:, jj]
    return (
        torch.tensor(zsign, dtype=torch.float64),
        torch.tensor(zz, dtype=torch.float64),
        ii,
        jj,
    )


class TrainableReuploadCircuit(nn.Module):
    """Exact differentiable 8-qubit non-commuting data-reuploading circuit."""

    def __init__(self, nq: int = 8, depth: int = 3, init_alpha: float = 0.4):
        super().__init__()
        self.nq = nq
        self.depth = depth
        zsign, zz, ii, jj = _torch_basis(nq)
        self.register_buffer("zsign", zsign)
        self.register_buffer("zz", zz)
        self.ii = ii
        self.jj = jj
        n_pairs = len(ii)

        # Trainable per-layer, per-qubit scaling & bias + per-layer ZZ scale/bias
        self.wy = nn.Parameter(torch.full((depth, nq), init_alpha))
        self.by = nn.Parameter(0.3 * torch.arange(depth, dtype=torch.float64)[:, None].repeat(1, nq))
        self.wz = nn.Parameter(torch.full((depth, nq), 2.0 * init_alpha))
        self.bz = nn.Parameter(0.4 * torch.arange(depth, dtype=torch.float64)[:, None].repeat(1, nq))
        self.wzz = nn.Parameter(torch.full((depth, n_pairs), init_alpha * init_alpha))
        self.bzz = nn.Parameter(torch.full((depth, n_pairs), 0.25))

    def statevector(self, X: torch.Tensor) -> torch.Tensor:
        n = X.shape[0]
        S = 1 << self.nq
        psi_re = torch.zeros((n, S), dtype=torch.float64, device=X.device)
        psi_im = torch.zeros((n, S), dtype=torch.float64, device=X.device)
        psi_re[:, 0] = 1.0

        for layer in range(self.depth):
            ay = X * self.wy[layer] + self.by[layer]
            cy = torch.cos(0.5 * ay)
            sy = torch.sin(0.5 * ay)

            re_t = psi_re.view([n] + [2] * self.nq)
            im_t = psi_im.view([n] + [2] * self.nq)
            for q in range(self.nq):
                ax = self.nq - q
                r0, r1 = re_t.select(ax, 0), re_t.select(ax, 1)
                i0, i1 = im_t.select(ax, 0), im_t.select(ax, 1)
                cq = cy[:, q].view((n,) + (1,) * (self.nq - 1))
                sq = sy[:, q].view((n,) + (1,) * (self.nq - 1))
                nr0 = cq * r0 - sq * r1
                nr1 = sq * r0 + cq * r1
                ni0 = cq * i0 - sq * i1
                ni1 = sq * i0 + cq * i1
                re_t = torch.stack([nr0, nr1], dim=ax) if False else re_t
                # rebuild safely without in-place overwrite aliasing
                re_t = torch.stack([nr0, nr1], dim=ax)
                im_t = torch.stack([ni0, ni1], dim=ax)
            psi_re = re_t.reshape(n, S)
            psi_im = im_t.reshape(n, S)

            az = X * self.wz[layer] + self.bz[layer]
            th_zz = (X[:, self.ii] * X[:, self.jj]) * self.wzz[layer] + self.bzz[layer]
            phase = -0.5 * (az @ self.zsign.T) - 0.5 * (th_zz @ self.zz.T)
            cp = torch.cos(phase)
            sp = torch.sin(phase)
            n_re = psi_re * cp - psi_im * sp
            n_im = psi_re * sp + psi_im * cp
            psi_re, psi_im = n_re, n_im

        return torch.complex(psi_re, psi_im)

    def features(self, X: torch.Tensor) -> torch.Tensor:
        """Differentiable 52-dim Bloch + ZZ expectation vector."""
        psi = self.statevector(X)
        probs = psi.real * psi.real + psi.imag * psi.imag
        z_exp = probs @ self.zsign
        zz_exp = probs @ self.zz
        n = X.shape[0]
        re_t = psi.real.view([n] + [2] * self.nq)
        im_t = psi.imag.view([n] + [2] * self.nq)
        dims = tuple(range(1, self.nq))
        xs, ys = [], []
        for q in range(self.nq):
            ax = self.nq - q
            r0, r1 = re_t.select(ax, 0), re_t.select(ax, 1)
            i0, i1 = im_t.select(ax, 0), im_t.select(ax, 1)
            # Re(p0* p1) = r0*r1 + i0*i1; Im(p0* p1) = r0*i1 - i0*r1
            xs.append(2.0 * torch.sum(r0 * r1 + i0 * i1, dim=dims))
            ys.append(2.0 * torch.sum(r0 * i1 - i0 * r1, dim=dims))
        return torch.cat([torch.stack(xs, dim=1), torch.stack(ys, dim=1), z_exp, zz_exp], dim=1)


def selfcheck_torch() -> None:
    from qiskit import QuantumCircuit
    from qiskit.quantum_info import SparsePauliOp, Statevector

    nq, depth, alpha = 4, 2, 0.4
    mod = TrainableReuploadCircuit(nq=nq, depth=depth, init_alpha=alpha)
    rng = np.random.default_rng(17)
    X = rng.uniform(-1.5, 1.5, size=(3, nq))
    with torch.no_grad():
        Xt = torch.tensor(X, dtype=torch.float64)
        psi_t = mod.statevector(Xt).numpy()
        feat_t = mod.features(Xt).numpy()

    max_sv, max_obs = 0.0, 0.0
    for r in range(3):
        x = X[r]
        qc = QuantumCircuit(nq)
        for layer in range(depth):
            for q in range(nq):
                qc.ry(alpha * x[q] + 0.3 * layer, q)
            for q in range(nq):
                qc.rz(2.0 * alpha * x[q] + 0.4 * layer, q)
            for i in range(nq):
                for j in range(i + 1, nq):
                    qc.rzz((alpha * alpha) * x[i] * x[j] + 0.25, i, j)
        sv = Statevector(qc)
        max_sv = max(max_sv, float(np.max(np.abs(np.asarray(sv.data) - psi_t[r]))))
        for q in range(nq):
            for idx_p, ch in enumerate(("X", "Y", "Z")):
                pstr = ["I"] * nq
                pstr[nq - 1 - q] = ch
                val = float(np.real(sv.expectation_value(SparsePauliOp("".join(pstr)))))
                max_obs = max(max_obs, abs(val - feat_t[r, idx_p * nq + q]))
    print(f"torch selfcheck: max |sv diff| = {max_sv:.2e}, max |obs diff| = {max_obs:.2e}")
    assert max_sv < 1e-12 and max_obs < 1e-12


def fit_vqc_and_pqk(Xtr: np.ndarray, ytr: np.ndarray, Xte: np.ndarray, seed: int = 0):
    """Train VQC end-to-end on (Xtr, ytr) -> return VQC test probs + trained-circuit PQK12 probs."""
    torch.manual_seed(seed)
    nq = Xtr.shape[1]
    circ = TrainableReuploadCircuit(nq=nq, depth=3, init_alpha=0.4)
    head = nn.Linear(3 * nq + nq * (nq - 1) // 2, 1)
    opt = torch.optim.Adam(list(circ.parameters()) + list(head.parameters()), lr=0.05)
    loss_fn = nn.BCEWithLogitsLoss()

    Xt = torch.tensor(Xtr, dtype=torch.float64)
    yt = torch.tensor(ytr[:, None], dtype=torch.float64)
    for _ in range(90):
        opt.zero_grad()
        feats = circ.features(Xt)
        loss = loss_fn(head(feats), yt)
        loss.backward()
        opt.step()

    with torch.no_grad():
        f_tr = circ.features(Xt).numpy()
        Xte_t = torch.tensor(Xte, dtype=torch.float64)
        f_te = circ.features(Xte_t).numpy()
        p_vqc = torch.sigmoid(head(torch.tensor(f_te))).numpy().ravel()

    K_tr = rbf_kernel(f_tr, f_tr, gamma=1.0 / f_tr.shape[1])
    K_te = rbf_kernel(f_te, f_tr, gamma=1.0 / f_tr.shape[1])
    svc = SVC(kernel="precomputed", C=1.0).fit(K_tr, ytr)
    p_trained_pqk = svc.decision_function(K_te)
    return p_vqc, p_trained_pqk


def fit_qka_pqk(Xtr: np.ndarray, ytr: np.ndarray, Xte: np.ndarray, seed: int = 0, steps: int = 60):
    """Optimise circuit parameters to maximise training-fold centered KTA of PQK12."""
    torch.manual_seed(seed)
    nq = Xtr.shape[1]
    circ = TrainableReuploadCircuit(nq=nq, depth=3, init_alpha=0.4)
    log_gamma = nn.Parameter(torch.tensor(np.log(1.0 / (3 * nq + nq * (nq - 1) // 2))))
    opt = torch.optim.Adam(list(circ.parameters()) + [log_gamma], lr=0.04)

    Xt = torch.tensor(Xtr, dtype=torch.float64)
    yc = torch.tensor(ytr - ytr.mean(), dtype=torch.float64)
    T = torch.outer(yc, yc)
    T_norm = torch.linalg.norm(T) + 1e-12

    rng = np.random.default_rng(seed)
    n_tr = len(ytr)
    batch = min(n_tr, 256)

    for _ in range(steps):
        idx = rng.choice(n_tr, size=batch, replace=False) if n_tr > batch else np.arange(n_tr)
        Xb = Xt[idx]
        yb = yc[idx]
        Tb = torch.outer(yb, yb)
        opt.zero_grad()
        fb = circ.features(Xb)
        d2 = torch.cdist(fb, fb, p=2.0) ** 2
        K = torch.exp(-torch.exp(log_gamma) * d2)
        Kc = K - K.mean(0, keepdim=True) - K.mean(1, keepdim=True) + K.mean()
        kta_val = torch.sum(Kc * Tb) / (torch.linalg.norm(Kc) * (torch.linalg.norm(Tb) + 1e-12) + 1e-12)
        (-kta_val).backward()
        opt.step()

    with torch.no_grad():
        f_tr = circ.features(Xt).numpy()
        f_te = circ.features(torch.tensor(Xte, dtype=torch.float64)).numpy()
        gamma = float(torch.exp(log_gamma).item())
    K_tr = rbf_kernel(f_tr, f_tr, gamma=gamma)
    K_te = rbf_kernel(f_te, f_tr, gamma=gamma)
    return K_tr, K_te


def run_part_a_nonlinear() -> dict:
    print("\n=== PART A: Trainable VQC & QKA-PQK on non-linear targets (n=1200, 8 qubits) ===", flush=True)
    n, nq = 1200, 8
    results = {}
    pvals = []

    for kind in ("k5_poly", "trig_pair"):
        for dseed in (11, 22):
            rng = np.random.default_rng(dseed + (int(hashlib.sha256(kind.encode()).hexdigest(), 16) % 1000))
            X = rng.normal(size=(n, nq))
            Xs = np.pi * X / np.abs(X).max(axis=0)
            trng = np.random.default_rng(99 + dseed)
            if kind == "k5_poly":
                f = trng.choice(nq, size=5, replace=False)
                score = np.prod(X[:, f], axis=1)
            else:
                f = trng.choice(nq, size=4, replace=False)
                score = np.sin(1.8 * X[:, f[0]]) * np.cos(1.8 * X[:, f[1]]) + np.sin(
                    1.5 * X[:, f[2]] * X[:, f[3]]
                )
            y = (score > np.percentile(score, 20)).astype(int)

            skf = StratifiedKFold(5, shuffle=True, random_state=0)
            aucs = defaultdict(list)
            for fold_i, (tr, te) in enumerate(skf.split(Xs, y)):
                p_vqc, p_tpqk = fit_vqc_and_pqk(Xs[tr], y[tr], Xs[te], seed=fold_i)
                K_qka_tr, K_qka_te = fit_qka_pqk(Xs[tr], y[tr], Xs[te], seed=fold_i)
                svc_qka = SVC(kernel="precomputed", C=1.0).fit(K_qka_tr, y[tr])

                aucs["VQC_Reup"].append(float(roc_auc_score(y[te], p_vqc)))
                aucs["Trained_PQK_SVM"].append(float(roc_auc_score(y[te], p_tpqk)))
                aucs["QKA_PQK12"].append(float(roc_auc_score(y[te], svc_qka.decision_function(K_qka_te))))

                K_rbf = rbf_kernel(Xs, Xs, 1.0 / (2.0 * nq))
                aucs["RBF"].append(float(roc_auc_score(
                    y[te], SVC(kernel="precomputed", C=1.0).fit(K_rbf[np.ix_(tr, tr)], y[tr]).decision_function(K_rbf[np.ix_(te, tr)])
                )))
                lgb = LGBMClassifier(n_estimators=200, num_leaves=31, learning_rate=0.05,
                                     random_state=0, n_jobs=4, verbose=-1).fit(Xs[tr], y[tr])
                aucs["LGBM"].append(float(roc_auc_score(y[te], lgb.predict_proba(Xs[te])[:, 1])))
                mlp = MLPClassifier((128, 64), max_iter=300, early_stopping=True, random_state=0).fit(Xs[tr], y[tr])
                aucs["MLP"].append(float(roc_auc_score(y[te], mlp.predict_proba(Xs[te])[:, 1])))

            best_cl = np.max(np.vstack([aucs[k] for k in ("RBF", "LGBM", "MLP")]), axis=0)
            q_keys = ("VQC_Reup", "Trained_PQK_SVM", "QKA_PQK12")
            for qk in q_keys:
                qf = np.array(aucs[qk])
                deltas = qf - best_cl
                pos = int(np.sum(deltas > 0))
                p_raw = sign_p(pos, len(deltas))
                cid = f"{kind}/s{dseed}/{qk}"
                pvals.append((cid, p_raw))
                results[cid] = {
                    "target": kind,
                    "seed": dseed,
                    "model": qk,
                    "q_auc": float(np.mean(qf)),
                    "best_cl_auc": float(np.mean(best_cl)),
                    "delta": float(np.mean(deltas)),
                    "pos_folds": pos,
                    "n_folds": len(deltas),
                    "p_raw": float(p_raw),
                }
            bq = max((results[f"{kind}/s{dseed}/{qk}"] for qk in q_keys), key=lambda x: x["delta"])
            print(
                f"  {kind:10s} s={dseed} | cl={bq['best_cl_auc']:.3f} | "
                f"VQC={np.mean(aucs['VQC_Reup']):.3f} TPQK={np.mean(aucs['Trained_PQK_SVM']):.3f} "
                f"QKA={np.mean(aucs['QKA_PQK12']):.3f} | best_d={bq['delta']:+.3f} ({bq['pos_folds']}/5)",
                flush=True,
            )

    for cid, p in holm(pvals).items():
        results[cid]["p_holm"] = float(p)
    return results


def run_part_b_admet_qka() -> dict:
    print("\n=== PART B: Trainable QKA-PQK MKL on real ADMET (3 endpoints x 5 repeats x 5 folds) ===", flush=True)
    split_dir = REPO / "01_data_baselines" / "artifacts_full"
    c = np.load(split_dir / "classical_features.npz", allow_pickle=False)
    master = pd.read_csv(split_dir / "molecules_master.csv")
    id2s = dict(zip(master.mol_id.astype(str), master.canonical_smiles.astype(str)))
    s2c = {id2s[m]: i for i, m in enumerate(c["mol_ids"].astype(str)) if m in id2s}
    morgan = c["morgan_fp"]
    rdk = c["rdkit_desc"]

    tasks = (
        "Bioavailability_Ma",
        "CYP2D6_Substrate_CarbonMangels",
        "CYP3A4_Substrate_CarbonMangels",
    )
    nq = 8
    results = {}
    pvals = []

    for task in tasks:
        df = pd.read_csv(split_dir / f"task_{task}_seed1.csv").drop_duplicates("canonical_smiles", keep="first").reset_index(drop=True)
        keep = [i for i, s in enumerate(df["canonical_smiles"].astype(str)) if s in s2c]
        df = df.iloc[keep].reset_index(drop=True)
        rows = np.array([s2c[s] for s in df["canonical_smiles"].astype(str)])
        y = df["y"].to_numpy().astype(int)
        Xm = morgan[rows]
        Xr = np.nan_to_num(rdk[rows].astype(np.float64), nan=0.0, posinf=0.0, neginf=0.0)
        K_mor = tanimoto_kernel(Xm, Xm)

        scaffs = defaultdict(list)
        for idx, smi in enumerate(df["canonical_smiles"].astype(str)):
            scaffs[export_tdc.compute_murcko_scaffold(smi)].append(idx)
        scaf_groups = list(scaffs.values())

        aucs = defaultdict(list)
        for rep in range(5):
            rng = np.random.default_rng(100 + rep)
            perm = rng.permutation(len(scaf_groups))
            folds = [[] for _ in range(5)]
            for k, gi in enumerate(perm):
                folds[k % 5].extend(scaf_groups[gi])
            for fk in range(5):
                te = np.array(folds[fk], dtype=int)
                tr = np.array([i for j in range(5) if j != fk for i in folds[j]], dtype=int)
                if len(np.unique(y[te])) < 2 or len(np.unique(y[tr])) < 2:
                    continue

                sc = StandardScaler().fit(Xr[tr])
                Ztr = np.clip(sc.transform(Xr[tr]), -6.0, 6.0)
                Zte = np.clip(sc.transform(Xr[te]), -6.0, 6.0)
                pca = PCA(n_components=nq, random_state=rep).fit(Ztr)
                Ptr, Pte = pca.transform(Ztr), pca.transform(Zte)
                mx = np.maximum(np.abs(Ptr).max(axis=0), 1e-6)
                Xtr_s = np.pi * np.clip(Ptr / mx, -1.0, 1.0)
                Xte_s = np.pi * np.clip(Pte / mx, -1.0, 1.0)

                # Classical matched MKL (with RBF)
                K_rbf_tr = rbf_kernel(Xtr_s, Xtr_s, 1.0 / (2.0 * nq))
                K_rbf_te = rbf_kernel(Xte_s, Xtr_s, 1.0 / (2.0 * nq))
                Km_tr = K_mor[np.ix_(tr, tr)]
                Km_te = K_mor[np.ix_(te, tr)]

                # Fold-trained QKA-PQK12
                Kq_tr, Kq_te = fit_qka_pqk(Xtr_s, y[tr], Xte_s, seed=rep * 5 + fk, steps=45)

                for mname, Ktr_u, Kte_u in (
                    ("MKL_RBF", 0.7 * Km_tr + 0.3 * K_rbf_tr, 0.7 * Km_te + 0.3 * K_rbf_te),
                    ("MKL_QKA_PQK", 0.7 * Km_tr + 0.3 * Kq_tr, 0.7 * Km_te + 0.3 * Kq_te),
                ):
                    svc = SVC(kernel="precomputed", C=1.0).fit(Ktr_u, y[tr])
                    aucs[mname].append(float(roc_auc_score(y[te], svc.decision_function(Kte_u))))

                lgb = LGBMClassifier(n_estimators=200, num_leaves=31, learning_rate=0.05,
                                     random_state=rep, n_jobs=4, verbose=-1).fit(
                    np.hstack([Xm[tr].astype(np.float32), Ztr.astype(np.float32)]), y[tr]
                )
                aucs["LGBM"].append(float(roc_auc_score(
                    y[te], lgb.predict_proba(np.hstack([Xm[te].astype(np.float32), Zte.astype(np.float32)]))[:, 1]
                )))

        aq = np.array(aucs["MKL_QKA_PQK"])
        ar = np.array(aucs["MKL_RBF"])
        al = np.array(aucs["LGBM"])
        best_cl = np.maximum(ar, al)
        d_rbf = aq - ar
        d_all = aq - best_cl
        pos_all = int(np.sum(d_all > 0))
        p_raw = sign_p(pos_all, len(d_all))
        pvals.append((task, p_raw))
        results[task] = {
            "n": int(len(y)),
            "n_folds": int(len(aq)),
            "mkl_rbf_auc": float(np.mean(ar)),
            "lgbm_auc": float(np.mean(al)),
            "mkl_qka_pqk_auc": float(np.mean(aq)),
            "delta_vs_mkl_rbf": float(np.mean(d_rbf)),
            "pos_vs_mkl_rbf": int(np.sum(d_rbf > 0)),
            "delta_vs_best_cl": float(np.mean(d_all)),
            "pos_vs_best_cl": pos_all,
            "p_raw": float(p_raw),
        }
        print(
            f"  {task:30s} | MKL-RBF={np.mean(ar):.3f} LGBM={np.mean(al):.3f} | "
            f"MKL-QKA={np.mean(aq):.3f} | vs RBF={np.mean(d_rbf):+.4f} ({int(np.sum(d_rbf>0))}/{len(aq)}), "
            f"vs all={np.mean(d_all):+.4f} ({pos_all}/{len(aq)})",
            flush=True,
        )

    for tid, p in holm(pvals).items():
        results[tid]["p_holm"] = float(p)
    return results


def main() -> int:
    selfcheck_torch()
    t0 = time.time()
    part_a = run_part_a_nonlinear()
    part_b = run_part_b_admet_qka()

    surv_a = [k for k, v in part_a.items() if v["delta"] > 0 and v["p_holm"] < 0.05]
    surv_b = [k for k, v in part_b.items() if v["delta_vs_best_cl"] > 0 and v["p_holm"] < 0.05]
    print(f"\nDone in {time.time() - t0:.1f}s | Nonlinear Holm survivors: {len(surv_a)} | ADMET QKA survivors: {len(surv_b)}")

    OUT.write_text(json.dumps({
        "part_a_trainable_nonlinear": part_a,
        "part_b_admet_qka": part_b,
        "nonlinear_survivors": surv_a,
        "admet_qka_survivors": surv_b,
    }, indent=2), encoding="utf-8")
    print(f"wrote {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
