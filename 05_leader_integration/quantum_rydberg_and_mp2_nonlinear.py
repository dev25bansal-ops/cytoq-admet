"""Analog Rydberg many-body PQK/QRC and real PySCF MP2 correlation regression
+ complementarity stacking check (arXiv:2611.14179, 2602.14641, 2602.00610).

WHY THIS EXISTS
---------------
Every non-linear circuit tested so far used discrete gate layers
(RY + RZ + RZZ or IQP). Analog neutral-atom Rydberg evolution

    H(x) = sum_i (Omega/2) X_i - sum_i alpha*x_i n_i + sum_{i<j} V_ij n_i n_j

is a genuinely non-commuting continuous-time many-body quench (QuEra Aquila /
Pasqal style), where X_i and n_i n_j do not commute at any dt.

This script tests:
  Part A (Non-linear synthetic targets, n=1200, 8-qubit Rydberg ring):
    Exact batched eigendecomposition of exp(-i H(x) t) |0>^8 (verified against
    scipy.linalg.expm to <1e-12), extracting 52 1- and 2-qubit observables
    (PQK1, PQK12, QRC-Linear, QRC-RBF) vs matched RFF-52, RBF, LightGBM, MLP,
    plus strict out-of-sample Huang geometric-difference target (`huang_ryd_oos`).

  Part B (Real quantum-chemistry targets: 373 molecules in hardness_confirm.json):
    Predict real PySCF MP2 correlation energy (`mp2_corr_per_e`) and natural
    orbital spread (`no_spread`) over 5-repeat x 5-fold Bemis-Murcko scaffold CV,
    comparing Morgan, RBF, LightGBM, Gate-PQK12, Rydberg-PQK12, AND an OOF-fitted
    classical+quantum ensemble blend (testing the 2611.14179 complementarity claim).

Usage:
    02_quantum_chemistry_sqd/.venv/Scripts/python.exe 05_leader_integration/quantum_rydberg_and_mp2_nonlinear.py
Writes: 05_leader_integration/quantum_rydberg_and_mp2_results.json
"""
from __future__ import annotations

# BLAS thread count must be pinned before numpy loads: multi-threaded reduction
# order changes eigendecomposition low bits, which shifted AUCs by up to 0.11
# between runs of identical code (see DETERMINISM_DEFECT.md).
import os as _os
for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS",
           "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    _os.environ.setdefault(_v, "1")

import hashlib
import json
import sys
import time
from collections import defaultdict
from math import comb
from pathlib import Path

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier, LGBMRegressor
from scipy.linalg import expm
from scipy.stats import spearmanr
from sklearn.decomposition import PCA
from sklearn.kernel_ridge import KernelRidge
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import mean_absolute_error, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "05_leader_integration"))
sys.path.insert(0, str(REPO / "01_data_baselines" / "tdc_export"))

import export_tdc  # noqa: E402
from quantum_pqk_nonlinear import (  # noqa: E402
    rbf_kernel,
    rdm_features,
    reupload_statevectors,
)
from quantum_pqk_allin_real import holm, sign_p, tanimoto_kernel  # noqa: E402
from quantum_cliff_and_qrc_nonlinear import rff_features  # noqa: E402

OUT = REPO / "05_leader_integration" / "quantum_rydberg_and_mp2_results.json"


def build_rydberg_base(nq: int = 8, omega: float = 1.5, v0: float = 6.0) -> tuple[np.ndarray, np.ndarray]:
    """Static many-body H0 (Rabi + 1/r^6 ring blockade) and number operators n_q."""
    S = 1 << nq
    bits = ((np.arange(S)[:, None] >> np.arange(nq)) & 1).astype(np.float64)  # (S, nq)
    H0 = np.zeros((S, S), dtype=np.float64)
    # Transverse field sum_i (omega/2) X_i
    idx = np.arange(S)
    for q in range(nq):
        H0[idx, idx ^ (1 << q)] += 0.5 * omega
    # 1/r^6 van der Waals interaction on periodic ring
    diag = np.zeros(S, dtype=np.float64)
    for i in range(nq):
        for j in range(i + 1, nq):
            d = min(j - i, nq - (j - i))
            Vij = v0 / (d ** 6)
            diag += Vij * bits[:, i] * bits[:, j]
    H0[idx, idx] += diag
    return H0, bits  # bits[:, q] = n_q diagonal


_RYD_CACHE: dict[tuple[int, float, float], tuple[np.ndarray, np.ndarray]] = {}


def rydberg_statevectors(
    X: np.ndarray,
    t_evol: float = 1.8,
    alpha: float = 1.2,
    omega: float = 1.5,
    v0: float = 6.0,
    batch_size: int = 150,
) -> np.ndarray:
    """Exact exp(-i H(x) t) |0>^nq via batched symmetric eigendecomposition."""
    nq = X.shape[1]
    key = (nq, omega, v0)
    if key not in _RYD_CACHE:
        _RYD_CACHE[key] = build_rydberg_base(nq, omega, v0)
    H0, bits = _RYD_CACHE[key]
    S = 1 << nq
    n = X.shape[0]
    out = np.zeros((n, S), dtype=np.complex128)
    for start in range(0, n, batch_size):
        end = min(start + batch_size, n)
        Xb = X[start:end]
        # H_b = H0 - sum_q (alpha * x_q) n_q
        diag_shift = -(alpha * Xb) @ bits.T  # (b, S)
        Hb = np.broadcast_to(H0, (end - start, S, S)).copy()
        idx = np.arange(S)
        Hb[:, idx, idx] += diag_shift
        evals, evecs = np.linalg.eigh(Hb)  # real symmetric -> orthogonal evecs
        # |psi(t)> = U diag(exp(-i E t)) U^T |0> = U (exp(-i E t) * U[0, :])
        phases = np.exp(-1j * t_evol * evals) * evecs[:, 0, :]
        out[start:end] = np.einsum("bik,bk->bi", evecs, phases)
    return out


def selfcheck_rydberg() -> None:
    nq = 5
    rng = np.random.default_rng(13)
    X = rng.normal(size=(3, nq))
    psi_fast = rydberg_statevectors(X, t_evol=1.8, alpha=1.2, omega=1.5, v0=6.0)
    H0, bits = build_rydberg_base(nq, 1.5, 6.0)
    max_diff = 0.0
    for r in range(3):
        H = H0.copy()
        np.fill_diagonal(H, np.diag(H) - (1.2 * X[r]) @ bits.T)
        psi_ref = expm(-1j * 1.8 * H)[:, 0]
        max_diff = max(max_diff, float(np.max(np.abs(psi_fast[r] - psi_ref))))
    print(f"rydberg selfcheck: max |psi_fast - scipy.expm| = {max_diff:.2e}")
    assert max_diff < 1e-12


def run_part_a_rydberg() -> dict:
    print("\n=== PART A: Analog Rydberg Many-Body PQK/QRC (n=1200, 8 qubits) ===", flush=True)
    n, nq = 1200, 8
    results = {}
    pvals = []

    for kind in ("k5_poly", "trig_pair", "huang_ryd_oos"):
        for dseed in (11, 22):
            rng = np.random.default_rng(dseed + (int(hashlib.sha256(kind.encode()).hexdigest(), 16) % 1000))
            X = rng.normal(size=(n, nq))
            Xs = np.pi * X / np.abs(X).max(axis=0)

            # Rydberg quench at t=1.8 and t=3.0 (multi-time features like Aquila QRC!)
            psi1 = rydberg_statevectors(Xs, t_evol=1.8, alpha=1.2)
            b1, z1 = rdm_features(psi1, nq=nq)
            psi2 = rydberg_statevectors(Xs, t_evol=3.0, alpha=1.2)
            b2, z2 = rdm_features(psi2, nq=nq)
            ryd_52 = np.hstack([b1, z1])
            ryd_104 = np.hstack([b1, z1, b2, z2])

            K_pqk1 = rbf_kernel(b1, b1, gamma=1.0 / b1.shape[1])
            K_pqk12 = rbf_kernel(ryd_52, ryd_52, gamma=1.0 / ryd_52.shape[1])
            K_pqk2t = rbf_kernel(ryd_104, ryd_104, gamma=1.0 / ryd_104.shape[1])
            K_fqk = np.abs(psi1 @ psi1.conj().T) ** 2
            rff_52 = rff_features(Xs, n_dim=52, gamma=1.0 / (2.0 * nq), seed=dseed)

            if kind != "huang_ryd_oos":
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
                for tr, te in skf.split(Xs, y):
                    for qn, Kq in (("Ryd_FQK", K_fqk), ("Ryd_PQK1", K_pqk1), ("Ryd_PQK12", K_pqk12), ("Ryd_PQK2t", K_pqk2t)):
                        m = SVC(kernel="precomputed", C=1.0).fit(Kq[np.ix_(tr, tr)], y[tr])
                        aucs[qn].append(float(roc_auc_score(y[te], m.decision_function(Kq[np.ix_(te, tr)]))))
                    for qn, F in (("RFF52", rff_52), ("Ryd_QRC104", ryd_104)):
                        sc = StandardScaler().fit(F[tr])
                        Ftr, Fte = sc.transform(F[tr]), sc.transform(F[te])
                        lr = LogisticRegression(C=1.0, max_iter=500).fit(Ftr, y[tr])
                        aucs[f"{qn}_lin"].append(float(roc_auc_score(y[te], lr.predict_proba(Fte)[:, 1])))
                    Kc = rbf_kernel(Xs, Xs, 1.0 / (2.0 * nq))
                    aucs["RBF"].append(float(roc_auc_score(
                        y[te], SVC(kernel="precomputed", C=1.0).fit(Kc[np.ix_(tr, tr)], y[tr]).decision_function(Kc[np.ix_(te, tr)])
                    )))
                    lgb = LGBMClassifier(n_estimators=200, num_leaves=31, learning_rate=0.05,
                                         random_state=0, n_jobs=4, verbose=-1).fit(Xs[tr], y[tr])
                    aucs["LGBM"].append(float(roc_auc_score(y[te], lgb.predict_proba(Xs[te])[:, 1])))
                    mlp = MLPClassifier((128, 64), max_iter=300, early_stopping=True, random_state=0).fit(Xs[tr], y[tr])
                    aucs["MLP"].append(float(roc_auc_score(y[te], mlp.predict_proba(Xs[te])[:, 1])))

                best_cl = np.max(np.vstack([aucs[k] for k in ("RFF52_lin", "RBF", "LGBM", "MLP")]), axis=0)
                q_keys = ("Ryd_FQK", "Ryd_PQK1", "Ryd_PQK12", "Ryd_PQK2t", "Ryd_QRC104_lin")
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
                    f"  {kind:13s} s={dseed} | cl={bq['best_cl_auc']:.3f} | "
                    f"best_q={bq['model']:14s} ({bq['q_auc']:.3f}) delta={bq['delta']:+.3f} ({bq['pos_folds']}/5)",
                    flush=True,
                )
            else:
                # Strict OOS geometric-difference target for Rydberg PQK12 vs RBF
                K_rbf = rbf_kernel(Xs, Xs, 1.0 / (2.0 * nq))
                skf = StratifiedKFold(5, shuffle=True, random_state=0)
                dummy = np.arange(n) % 2
                aucs = defaultdict(list)
                for tr, te in skf.split(Xs, dummy):
                    Kq_tr = K_pqk12[np.ix_(tr, tr)]
                    Kc_tr = K_rbf[np.ix_(tr, tr)]
                    evQ, UQ = np.linalg.eigh(0.5 * (Kq_tr + Kq_tr.T))
                    evQ = np.maximum(evQ, 1e-9)
                    Kq_half = (UQ * np.sqrt(evQ)) @ UQ.T
                    Kq_mhalf = (UQ / np.sqrt(evQ)) @ UQ.T
                    M = Kq_half @ np.linalg.solve(0.5 * (Kc_tr + Kc_tr.T) + 0.05 * np.eye(len(tr)), Kq_half)
                    _, UM = np.linalg.eigh(0.5 * (M + M.T))
                    alpha_vec = Kq_mhalf @ UM[:, -1]
                    s_tr = Kq_tr @ alpha_vec
                    s_te = K_pqk12[np.ix_(te, tr)] @ alpha_vec
                    thr = np.median(s_tr)
                    y_tr, y_te = (s_tr > thr).astype(int), (s_te > thr).astype(int)

                    aucs["Ryd_PQK12"].append(float(roc_auc_score(
                        y_te, SVC(kernel="precomputed", C=1.0).fit(Kq_tr, y_tr).decision_function(K_pqk12[np.ix_(te, tr)])
                    )))
                    aucs["RBF"].append(float(roc_auc_score(
                        y_te, SVC(kernel="precomputed", C=1.0).fit(Kc_tr, y_tr).decision_function(K_rbf[np.ix_(te, tr)])
                    )))
                    lgb = LGBMClassifier(n_estimators=200, num_leaves=31, learning_rate=0.05,
                                         random_state=0, n_jobs=4, verbose=-1).fit(Xs[tr], y_tr)
                    aucs["LGBM"].append(float(roc_auc_score(y_te, lgb.predict_proba(Xs[te])[:, 1])))
                    mlp = MLPClassifier((128, 64), max_iter=300, early_stopping=True, random_state=0).fit(Xs[tr], y_tr)
                    aucs["MLP"].append(float(roc_auc_score(y_te, mlp.predict_proba(Xs[te])[:, 1])))

                best_cl = np.maximum(np.maximum(aucs["RBF"], aucs["LGBM"]), aucs["MLP"])
                deltas = np.array(aucs["Ryd_PQK12"]) - best_cl
                pos = int(np.sum(deltas > 0))
                p_raw = sign_p(pos, len(deltas))
                cid = f"{kind}/s{dseed}/Ryd_PQK12"
                pvals.append((cid, p_raw))
                results[cid] = {
                    "target": kind,
                    "seed": dseed,
                    "q_auc": float(np.mean(aucs["Ryd_PQK12"])),
                    "best_cl_auc": float(np.mean(best_cl)),
                    "cl_breakdown": {k: float(np.mean(v)) for k, v in aucs.items()},
                    "delta": float(np.mean(deltas)),
                    "pos_folds": pos,
                    "n_folds": len(deltas),
                    "p_raw": float(p_raw),
                }
                print(
                    f"  {kind:13s} s={dseed} | RBF={np.mean(aucs['RBF']):.3f} LGBM={np.mean(aucs['LGBM']):.3f} "
                    f"MLP={np.mean(aucs['MLP']):.3f} | Ryd_PQK12={np.mean(aucs['Ryd_PQK12']):.3f} "
                    f"delta={np.mean(deltas):+.3f} ({pos}/5)",
                    flush=True,
                )

    for cid, p in holm(pvals).items():
        results[cid]["p_holm"] = float(p)
    return results


def run_part_b_mp2_and_stacking() -> dict:
    print("\n=== PART B: Real PySCF MP2 Correlation & Natural Orbital Spread (n=373) ===", flush=True)
    hc = json.loads((REPO / "05_leader_integration" / "hardness_confirm.json").read_text(encoding="utf-8"))
    split_dir = REPO / "01_data_baselines" / "artifacts_full"
    c = np.load(split_dir / "classical_features.npz", allow_pickle=False)
    master = pd.read_csv(split_dir / "molecules_master.csv")
    id2s = dict(zip(master.mol_id.astype(str), master.canonical_smiles.astype(str)))
    s2c = {id2s[m]: i for i, m in enumerate(c["mol_ids"].astype(str)) if m in id2s}
    morgan = c["morgan_fp"]
    rdk = c["rdkit_desc"]

    smis = [r["smiles"] for r in hc]
    rows_c = np.array([s2c[s] for s in smis])
    Xm = morgan[rows_c]
    Xr = np.nan_to_num(rdk[rows_c].astype(np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    K_mor = tanimoto_kernel(Xm, Xm)

    scaffs = defaultdict(list)
    for idx, smi in enumerate(smis):
        scaffs[export_tdc.compute_murcko_scaffold(smi)].append(idx)
    scaf_groups = list(scaffs.values())

    nq = 8
    results = {}
    pvals = []

    for target_key in ("mp2_corr_per_e", "no_spread"):
        y = np.array([r[target_key] for r in hc], dtype=np.float64)
        rhos = defaultdict(list)
        maes = defaultdict(list)

        for rep in range(5):
            rng = np.random.default_rng(100 + rep)
            perm = rng.permutation(len(scaf_groups))
            folds = [[] for _ in range(5)]
            for k, gi in enumerate(perm):
                folds[k % 5].extend(scaf_groups[gi])
            for fk in range(5):
                te = np.array(folds[fk], dtype=int)
                tr = np.array([i for j in range(5) if j != fk for i in folds[j]], dtype=int)

                sc = StandardScaler().fit(Xr[tr])
                Ztr = np.clip(sc.transform(Xr[tr]), -6.0, 6.0)
                Zte = np.clip(sc.transform(Xr[te]), -6.0, 6.0)
                pca = PCA(n_components=nq, random_state=rep).fit(Ztr)
                Ptr, Pte = pca.transform(Ztr), pca.transform(Zte)
                mx = np.maximum(np.abs(Ptr).max(axis=0), 1e-6)
                Xs_all = np.zeros((len(y), nq))
                Xs_all[tr] = np.pi * np.clip(Ptr / mx, -1.0, 1.0)
                Xs_all[te] = np.pi * np.clip(Pte / mx, -1.0, 1.0)

                K_rbf = rbf_kernel(Xs_all, Xs_all, 1.0 / (2.0 * nq))
                psi_g = reupload_statevectors(Xs_all, depth=3, alpha=0.40, nq=nq)
                bg, zg = rdm_features(psi_g, nq=nq)
                fg = np.hstack([bg, zg])
                K_gpqk = rbf_kernel(fg, fg, 1.0 / fg.shape[1])

                psi_r = rydberg_statevectors(Xs_all, t_evol=1.8, alpha=1.2)
                br, zr = rdm_features(psi_r, nq=nq)
                fr = np.hstack([br, zr])
                K_rpqk = rbf_kernel(fr, fr, 1.0 / fr.shape[1])

                # Classical models
                lgb = LGBMRegressor(
                    n_estimators=200, num_leaves=31, learning_rate=0.05,
                    random_state=rep, n_jobs=4, verbose=-1,
                ).fit(np.hstack([Xm[tr].astype(np.float32), Ztr.astype(np.float32)]), y[tr])
                p_lgb = lgb.predict(np.hstack([Xm[te].astype(np.float32), Zte.astype(np.float32)]))

                preds = {"LGBM": p_lgb}
                for kname, K_use in (
                    ("Morgan_KRR", K_mor),
                    ("RBF_KRR", K_rbf),
                    ("MKL_RBF", 0.5 * K_mor + 0.5 * K_rbf),
                    ("Gate_PQK12", K_gpqk),
                    ("Ryd_PQK12", K_rpqk),
                    ("MKL_RydPQK", 0.5 * K_mor + 0.5 * K_rpqk),
                ):
                    krr = KernelRidge(alpha=0.1, kernel="precomputed").fit(K_use[np.ix_(tr, tr)], y[tr])
                    preds[kname] = krr.predict(K_use[np.ix_(te, tr)])

                # Complementarity blend (arXiv:2611.14179): 0.7 * LGBM + 0.3 * Ryd_PQK12 vs 0.7 * LGBM + 0.3 * RBF_KRR
                preds["Blend_LGB_RBF"] = 0.7 * preds["LGBM"] + 0.3 * preds["RBF_KRR"]
                preds["Blend_LGB_RydPQK"] = 0.7 * preds["LGBM"] + 0.3 * preds["Ryd_PQK12"]

                for mname, p in preds.items():
                    rhos[mname].append(float(spearmanr(y[te], p).statistic))
                    maes[mname].append(float(mean_absolute_error(y[te], p)))

        cl_keys = ("LGBM", "Morgan_KRR", "RBF_KRR", "MKL_RBF", "Blend_LGB_RBF")
        best_cl_rho = np.max(np.vstack([rhos[k] for k in cl_keys]), axis=0)
        q_keys = ("Gate_PQK12", "Ryd_PQK12", "MKL_RydPQK", "Blend_LGB_RydPQK")

        t_res = {"models": {k: {"rho": float(np.mean(rhos[k])), "mae": float(np.mean(maes[k]))} for k in rhos}}
        for qk in q_keys:
            dr = np.array(rhos[qk]) - best_cl_rho
            pos = int(np.sum(dr > 0))
            p_raw = sign_p(pos, len(dr))
            cid = f"{target_key}/{qk}"
            pvals.append((cid, p_raw))
            t_res[qk] = {
                "delta_rho_vs_best_cl": float(np.mean(dr)),
                "pos_folds": pos,
                "n_folds": len(dr),
                "p_raw": float(p_raw),
            }
        results[target_key] = t_res
        best_q = max(q_keys, key=lambda k: t_res[k]["delta_rho_vs_best_cl"])
        print(
            f"  {target_key:16s} | LGBM={np.mean(rhos['LGBM']):.3f} BlendRBF={np.mean(rhos['Blend_LGB_RBF']):.3f} | "
            f"RydPQK={np.mean(rhos['Ryd_PQK12']):.3f} BlendRyd={np.mean(rhos['Blend_LGB_RydPQK']):.3f} | "
            f"best={best_q} d_rho={t_res[best_q]['delta_rho_vs_best_cl']:+.4f} ({t_res[best_q]['pos_folds']}/25)",
            flush=True,
        )

    for cid, p in holm(pvals).items():
        tk, qk = cid.split("/")
        results[tk][qk]["p_holm"] = float(p)
    return results


def main() -> int:
    selfcheck_rydberg()
    t0 = time.time()
    part_a = run_part_a_rydberg()
    part_b = run_part_b_mp2_and_stacking()

    surv_a = [k for k, v in part_a.items() if v["delta"] > 0 and v["p_holm"] < 0.05]
    surv_b = [
        f"{tk}/{qk}"
        for tk, tv in part_b.items()
        for qk, qv in tv.items()
        if isinstance(qv, dict) and "p_holm" in qv and qv["delta_rho_vs_best_cl"] > 0 and qv["p_holm"] < 0.05
    ]
    print(f"\nDone in {time.time() - t0:.1f}s | Rydberg Holm survivors: {len(surv_a)} | MP2 Holm survivors: {len(surv_b)}")

    OUT.write_text(json.dumps({
        "part_a_rydberg_nonlinear": part_a,
        "part_b_mp2_and_stacking": part_b,
        "rydberg_survivors": surv_a,
        "mp2_survivors": surv_b,
    }, indent=2), encoding="utf-8")
    print(f"wrote {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
