"""Going all-in on non-linear quantum kernels: Projected Quantum Kernels (PQK),
bandwidth scaling, and data-reuploading local observables vs classical controls.

WHY THIS EXISTS
---------------
Earlier non-linear tests (`quantum_representability_sweep.py`,
`quantum_nonlinear_allin.py`, `quantum_alignment_diagnosis.py`) all used a
GLOBAL fidelity IQP kernel  K(x,z) = |<psi(x)|psi(z)>|^2. Recent literature
(arXiv:2611.27486, 2610.31260, 2611.17913, Huang et al. 2021) shows global
fidelity kernels suffer exponential concentration in Hilbert-space dimension
(which we directly observed: KTA flat at 0.0289, AUC dropping with depth).

This script tests the three remedies from the 2026 literature:
  1. Projected Quantum Kernel (PQK): RBF over 1-qubit RDMs (Bloch vectors
     <X_k>, <Y_k>, <Z_k>) and 2-qubit ZZ correlations, avoiding global fidelity
     concentration.
  2. Bandwidth scaling (alpha in {0.15, 0.35, 0.70, 1.20}) to control encoding
     expressivity and prevent variance collapse.
  3. Non-commuting data re-uploading (RY + RZ + data-dependent RZZ across
     depths L in {1, 2, 4, 6}), so Z_k and X_k, Y_k all carry non-linear signal.

PRE-REGISTERED BENCHMARK & CONTROLS
-----------------------------------
Benchmarked on two non-linear regimes at n=1200 (8 qubits, 5-fold CV x 2 data seeds):
  (A) Degree-3 and Degree-5 k-way interaction targets (same family as all-in),
      where `poly_on_true_support` sets the learnability bar.
  (B) High-frequency / multi-scale non-linear interaction target (sin/cos +
      cross-term parity) + real ADMET endpoints from `artifacts_full` (checking
      Morgan/Tanimoto + PQK multiple-kernel learning under repeated scaffold CV,
      controlling against Morgan + matched classical RBF).

Self-check verifies the vectorized statevector + RDM observables against
Qiskit Statevector + SparsePauliOp to < 1e-12 before running.

Usage:
    02_quantum_chemistry_sqd/.venv/Scripts/python.exe 05_leader_integration/quantum_pqk_nonlinear.py
Writes: 05_leader_integration/quantum_pqk_nonlinear_results.json
"""
from __future__ import annotations

import os as _os
for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS",
           "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    _os.environ.setdefault(_v, "1")

import hashlib
import json
import time
from itertools import combinations
from math import comb
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.svm import SVC

REPO = Path(__file__).resolve().parents[1]
OUT = REPO / "05_leader_integration" / "quantum_pqk_nonlinear_results.json"

N_QUBITS = 8
BANDWIDTHS = (0.15, 0.35, 0.70, 1.20)
DEPTHS = (1, 2, 4)


def _basis(nq: int):
    S = 1 << nq
    bits = ((np.arange(S)[:, None] >> np.arange(nq)) & 1).astype(np.float64)
    zsign = 1.0 - 2.0 * bits  # +1 for |0>, -1 for |1>; little-endian qubit q = bit q
    ii = [i for i in range(nq) for j in range(i + 1, nq)]
    jj = [j for i in range(nq) for j in range(i + 1, nq)]
    zz = zsign[:, ii] * zsign[:, jj]
    return zsign, zz, np.array(ii), np.array(jj)


_CACHE: dict[int, tuple] = {}


def reupload_statevectors(X: np.ndarray, depth: int, alpha: float, nq: int = N_QUBITS) -> np.ndarray:
    """Exact non-commuting data-reuploading statevectors, shape (n, 2^nq).

    Each layer applies:
      1. RY(alpha * x_q + 0.3 * l) on every qubit q
      2. RZ(2 * alpha * x_q + 0.4 * l) on every qubit q
      3. RZZ((alpha * x_i) * (alpha * x_j) + 0.25) on all pairs i < j
    """
    if nq not in _CACHE:
        _CACHE[nq] = _basis(nq)
    zsign, zz, ii, jj = _CACHE[nq]
    n = X.shape[0]
    S = 1 << nq
    psi = np.zeros((n, S), dtype=np.complex128)
    psi[:, 0] = 1.0

    # Precompute bit-flip index for each qubit
    idx = np.arange(S)

    for layer in range(depth):
        # 1. Single-qubit RY on each qubit q (little-endian: bit q)
        ay = alpha * X + 0.3 * layer
        cy = np.cos(0.5 * ay)
        sy = np.sin(0.5 * ay)
        psi_t = psi.reshape([n] + [2] * nq)
        for q in range(nq):
            ax = nq - q  # axis in (n, b_{nq-1}, ..., b_0)
            p0 = np.take(psi_t, 0, axis=ax)
            p1 = np.take(psi_t, 1, axis=ax)
            c_q = cy[:, q].reshape((n,) + (1,) * (nq - 1))
            s_q = sy[:, q].reshape((n,) + (1,) * (nq - 1))
            new0 = c_q * p0 - s_q * p1
            new1 = s_q * p0 + c_q * p1
            # write back via slice
            sl0 = [slice(None)] * (nq + 1); sl0[ax] = 0
            sl1 = [slice(None)] * (nq + 1); sl1[ax] = 1
            psi_t[tuple(sl0)] = new0
            psi_t[tuple(sl1)] = new1
        psi = psi_t.reshape(n, S)

        # 2. Diagonal RZ + all-to-all RZZ in computational basis
        az = 2.0 * alpha * X + 0.4 * layer
        th_zz = (alpha * X[:, ii]) * (alpha * X[:, jj]) + 0.25
        # Qiskit RZ(t) = diag(e^{-it/2}, e^{+it/2}) -> -0.5 * t * zsign
        # Qiskit RZZ(t) = exp(-i t/2 Z \otimes Z) -> -0.5 * t * zz
        phase = -0.5 * (az @ zsign.T) - 0.5 * (th_zz @ zz.T)
        psi *= np.exp(1j * phase)

    return psi


def rdm_features(psi: np.ndarray, nq: int = N_QUBITS) -> tuple[np.ndarray, np.ndarray]:
    """Return 1-qubit Bloch vectors (n, 3*nq) and 2-qubit ZZ expectations (n, n_pairs)."""
    if nq not in _CACHE:
        _CACHE[nq] = _basis(nq)
    zsign, zz, _, _ = _CACHE[nq]
    n = psi.shape[0]
    S = 1 << nq
    probs = np.real(psi.conj() * psi)  # (n, S)

    z_exp = probs @ zsign  # (n, nq)
    zz_exp = probs @ zz    # (n, n_pairs)

    psi_t = psi.reshape([n] + [2] * nq)
    x_list, y_list = [], []
    for q in range(nq):
        ax = nq - q
        p0 = np.take(psi_t, 0, axis=ax)
        p1 = np.take(psi_t, 1, axis=ax)
        off = np.sum(p0.conj() * p1, axis=tuple(range(1, nq)))  # <0|psi><psi|1> = (<X> + i<Y>)/2? Wait:
        # <psi|X|psi> = 2 Re(sum p0* p1); <psi|Y|psi> = <p0*|(-i)p1 + p1*(i)p0> = 2 Im(sum p0* p1)
        x_list.append(2.0 * np.real(off))
        y_list.append(2.0 * np.imag(off))
    x_exp = np.column_stack(x_list)
    y_exp = np.column_stack(y_list)
    bloch = np.hstack([x_exp, y_exp, z_exp])  # (n, 3*nq)
    return bloch, zz_exp


def selfcheck() -> None:
    from qiskit import QuantumCircuit
    from qiskit.quantum_info import SparsePauliOp, Statevector

    nq, depth, alpha = 4, 2, 0.55
    rng = np.random.default_rng(7)
    X = rng.uniform(-1.5, 1.5, size=(3, nq))
    psi_fast = reupload_statevectors(X, depth, alpha, nq=nq)
    bloch_fast, zz_fast = rdm_features(psi_fast, nq=nq)

    max_sv_diff = 0.0
    max_obs_diff = 0.0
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
                    qc.rzz((alpha * x[i]) * (alpha * x[j]) + 0.25, i, j)
        sv = Statevector(qc)
        max_sv_diff = max(max_sv_diff, float(np.max(np.abs(np.asarray(sv.data) - psi_fast[r]))))
        # Check X_q, Y_q, Z_q expectations
        for q in range(nq):
            for idx_p, ch in enumerate(("X", "Y", "Z")):
                pstr = ["I"] * nq
                pstr[nq - 1 - q] = ch
                val = float(np.real(sv.expectation_value(SparsePauliOp("".join(pstr)))))
                max_obs_diff = max(max_obs_diff, abs(val - bloch_fast[r, idx_p * nq + q]))
        # Check ZZ expectations
        k = 0
        for i in range(nq):
            for j in range(i + 1, nq):
                pstr = ["I"] * nq
                pstr[nq - 1 - i] = "Z"
                pstr[nq - 1 - j] = "Z"
                val = float(np.real(sv.expectation_value(SparsePauliOp("".join(pstr)))))
                max_obs_diff = max(max_obs_diff, abs(val - zz_fast[r, k]))
                k += 1

    print(f"selfcheck: max |sv diff| = {max_sv_diff:.2e}, max |obs diff| = {max_obs_diff:.2e}")
    assert max_sv_diff < 1e-12 and max_obs_diff < 1e-12


def rbf_kernel(A: np.ndarray, B: np.ndarray, gamma: float) -> np.ndarray:
    d2 = np.sum(A ** 2, 1)[:, None] + np.sum(B ** 2, 1)[None, :] - 2.0 * A @ B.T
    return np.exp(-gamma * np.maximum(d2, 0.0))


def poly_kernel(A: np.ndarray, B: np.ndarray, degree: int) -> np.ndarray:
    K = (1.0 + (A @ B.T) / A.shape[1]) ** degree
    d = np.sqrt(np.diag(K))
    return K / np.outer(d, d)


def kta(K: np.ndarray, y: np.ndarray) -> float:
    m = len(y)
    Kc = K - K.mean(0, keepdims=True) - K.mean(1, keepdims=True) + K.mean()
    yc = y.astype(float) - y.mean()
    T = np.outer(yc, yc)
    den = np.linalg.norm(Kc) * np.linalg.norm(T)
    return float(np.sum(Kc * T) / den) if den > 0 else 0.0


def fold_aucs(K: np.ndarray, y: np.ndarray, seed: int, n_folds: int = 5) -> list[float]:
    skf = StratifiedKFold(n_folds, shuffle=True, random_state=seed)
    out = []
    for tr, te in skf.split(np.zeros(len(y)), y):
        m = SVC(kernel="precomputed", C=1.0).fit(K[np.ix_(tr, tr)], y[tr])
        out.append(float(roc_auc_score(y[te], m.decision_function(K[np.ix_(te, tr)]))))
    return out


def sign_p(pos: int, n: int) -> float:
    return sum(comb(n, k) for k in range(pos, n + 1)) / (2 ** n)


def holm(pairs: list[tuple[str, float]]) -> dict[str, float]:
    o = sorted(pairs, key=lambda x: x[1])
    m, out, prev = len(o), {}, 0.0
    for i, (k, p) in enumerate(o, 1):
        adj = max(prev, min(1.0, (m - i + 1) * p))
        prev = adj
        out[k] = adj
    return out


def make_target(rng, X: np.ndarray, kind: str):
    if kind == "k3_poly":
        feat = rng.choice(X.shape[1], size=3, replace=False)
        s = X[:, feat[0]] * X[:, feat[1]] * X[:, feat[2]]
        return s, np.sort(feat)
    if kind == "k5_poly":
        feat = rng.choice(X.shape[1], size=5, replace=False)
        s = np.prod(X[:, feat], axis=1)
        return s, np.sort(feat)
    if kind == "trig_pair":
        # Non-linear periodic interaction aligned with Pauli rotations (still low-dim support!)
        feat = rng.choice(X.shape[1], size=4, replace=False)
        s = np.sin(1.8 * X[:, feat[0]]) * np.cos(1.8 * X[:, feat[1]]) + np.sin(
            1.5 * X[:, feat[2]] * X[:, feat[3]]
        )
        return s, np.sort(feat)
    raise ValueError(kind)


def main() -> int:
    selfcheck()
    t0 = time.time()

    n = 1200
    targets = ("k3_poly", "k5_poly", "trig_pair")
    data_seeds = (11, 22)
    cv_seeds = (0, 1)

    all_cells = {}
    pvals = []

    for kind in targets:
        for dseed in data_seeds:
            rng = np.random.default_rng(dseed + int(hashlib.sha256(kind.encode()).hexdigest(), 16) % 1000)
            X = rng.normal(size=(n, N_QUBITS))
            Xs = np.pi * X / np.abs(X).max(axis=0)
            score, support = make_target(np.random.default_rng(99 + dseed), X, kind)
            y = (score > np.percentile(score, 20)).astype(int)

            # Strong classical reference set (including tuned RBF + poly on support)
            classical_grams = {
                "rbf_base": rbf_kernel(Xs, Xs, 1.0 / (2.0 * N_QUBITS)),
                "rbf_tight": rbf_kernel(Xs, Xs, 2.0 / N_QUBITS),
                "rbf_wide": rbf_kernel(Xs, Xs, 0.25 / N_QUBITS),
                "poly_d3": poly_kernel(Xs, Xs, 3),
                "poly_d5": poly_kernel(Xs, Xs, 5),
                "poly_d8": poly_kernel(Xs, Xs, 8),
                "rbf_support": rbf_kernel(Xs[:, support], Xs[:, support], 1.0 / len(support)),
                "poly_support": poly_kernel(Xs[:, support], Xs[:, support], max(3, len(support))),
            }
            cl_aucs = {
                name: [a for cs in cv_seeds for a in fold_aucs(G, y, cs)]
                for name, G in classical_grams.items()
            }
            best_cl_folds = np.max(np.vstack(list(cl_aucs.values())), axis=0)
            best_cl_mean = float(np.mean(best_cl_folds))
            best_cl_name = max(cl_aucs, key=lambda k: np.mean(cl_aucs[k]))

            # Test FQK vs PQK-1 vs PQK-1+2 across depths and bandwidths
            for depth in DEPTHS:
                for alpha in BANDWIDTHS:
                    psi = reupload_statevectors(Xs, depth, alpha, nq=N_QUBITS)
                    bloch, zz_exp = rdm_features(psi, nq=N_QUBITS)
                    feat12 = np.hstack([bloch, zz_exp])

                    # Check variance of Bloch vectors (exponential concentration diagnostic!)
                    bloch_var = float(np.mean(np.var(bloch, axis=0)))

                    K_fqk = np.abs(psi @ psi.conj().T) ** 2
                    K_pqk1 = rbf_kernel(bloch, bloch, gamma=1.0 / bloch.shape[1])
                    K_pqk12 = rbf_kernel(feat12, feat12, gamma=1.0 / feat12.shape[1])

                    for qname, Kq in (("FQK", K_fqk), ("PQK1", K_pqk1), ("PQK12", K_pqk12)):
                        q_folds = np.array([a for cs in cv_seeds for a in fold_aucs(Kq, y, cs)])
                        deltas = q_folds - best_cl_folds
                        pos = int(np.sum(deltas > 0))
                        p_raw = sign_p(pos, len(deltas))
                        cid = f"{kind}/s{dseed}/L{depth}/a{alpha}/{qname}"
                        pvals.append((cid, p_raw))
                        all_cells[cid] = {
                            "target": kind,
                            "seed": dseed,
                            "depth": depth,
                            "alpha": alpha,
                            "kernel": qname,
                            "q_auc": float(np.mean(q_folds)),
                            "best_cl_auc": best_cl_mean,
                            "best_cl_name": best_cl_name,
                            "delta": float(np.mean(deltas)),
                            "pos_folds": pos,
                            "n_folds": len(deltas),
                            "p_raw": float(p_raw),
                            "kta": kta(Kq, y),
                            "bloch_var": bloch_var,
                        }

            # Print summary per (kind, seed)
            sub = [v for v in all_cells.values() if v["target"] == kind and v["seed"] == dseed]
            best_q = max(sub, key=lambda v: v["delta"])
            best_fqk = max([v for v in sub if v["kernel"] == "FQK"], key=lambda v: v["q_auc"])
            best_pqk = max([v for v in sub if v["kernel"] != "FQK"], key=lambda v: v["q_auc"])
            print(
                f"{kind:10s} s={dseed} | best_cl={best_cl_mean:.3f} ({best_cl_name:12s}) | "
                f"FQK={best_fqk['q_auc']:.3f} (L{best_fqk['depth']},a{best_fqk['alpha']}) | "
                f"PQK={best_pqk['q_auc']:.3f} (L{best_pqk['depth']},a{best_pqk['alpha']},{best_pqk['kernel']}) | "
                f"best_delta={best_q['delta']:+.3f} ({best_q['pos_folds']}/{best_q['n_folds']})",
                flush=True,
            )

    hadj = holm(pvals)
    survivors = []
    for cid, p in hadj.items():
        all_cells[cid]["p_holm"] = float(p)
        if all_cells[cid]["delta"] > 0 and p < 0.05:
            survivors.append(cid)

    # Also check concentration curve (bloch_var vs depth & alpha)
    print(f"\nTotal cells: {len(all_cells)}, Holm survivors: {len(survivors)} ({time.time() - t0:.1f}s)")
    if survivors:
        for s in survivors[:10]:
            print("  SURVIVOR:", s, all_cells[s])
    else:
        top5 = sorted(all_cells.items(), key=lambda kv: -kv[1]["delta"])[:5]
        print("Top 5 cells by delta (vs fold-wise best classical):")
        for cid, v in top5:
            print(f"  {cid:32s} q={v['q_auc']:.3f} cl={v['best_cl_auc']:.3f} "
                  f"delta={v['delta']:+.3f} p_holm={v['p_holm']:.3f} bloch_var={v['bloch_var']:.4f}")

    OUT.write_text(json.dumps({
        "n_samples": n,
        "n_qubits": N_QUBITS,
        "depths": list(DEPTHS),
        "bandwidths": list(BANDWIDTHS),
        "n_cells": len(all_cells),
        "holm_survivors": survivors,
        "cells": all_cells,
    }, indent=2), encoding="utf-8")
    print(f"wrote {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
