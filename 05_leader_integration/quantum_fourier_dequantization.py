"""Is our best quantum model dequantizable by a Fourier surrogate?

WHY THIS EXISTS
---------------
arXiv:2610.00841 ("Neural Fourier Surrogates for Data Reuploading Quantum
Networks", 2026) shows data-reuploading QNNs have expectation values that are
trigonometric polynomials of bounded degree in the inputs, and that a classical
Fourier-series surrogate matches them.

Every prior battery asked "does quantum beat classical?". This asks a sharper
question: **can the quantum model be reproduced classically at all?** If a
classical model on the same Fourier basis matches the quantum embedding, then the
quantum component is not merely less accurate -- it is classically simulable, and
no advantage is possible in principle.

DESIGN (pre-registered)
-----------------------
For PQK12 (re-uploading, depth L=3, 8 qubits) the observable features are
polynomials in cos/sin of the input angles up to degree 2L=6. We build the
explicit classical Fourier/trigonometric basis of the same degree and fit:
    C_Fourier : ridge on the full trig basis up to degree 6
    C_Poly    : ridge on monomials up to degree 6 (Taylor-equivalent control)
    Q_PQK12   : PQK12 kernel SVC (the project's strongest quantum arm)
Report the three AUCs and the *residual gap*, on identical folds.

If C_Fourier matches Q_PQK12 within noise, the quantum map is dequantizable and
that is the end of it in principle, not just in practice.

Usage:
    02_quantum_chemistry_sqd/.venv/Scripts/python.exe 05_leader_integration/quantum_fourier_dequantization.py
Writes: 05_leader_integration/quantum_fourier_dequant_results.json
"""
from __future__ import annotations

import itertools
import json
import os
import sys
import time
from pathlib import Path

for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS",
           "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np
from sklearn.kernel_ridge import KernelRidge
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "05_leader_integration"))
from quantum_pqk_nonlinear import rbf_kernel, rdm_features, reupload_statevectors  # noqa: E402

OUT = REPO / "05_leader_integration" / "quantum_fourier_dequant_results.json"

NQ = 8
ALPHA = 0.35
DEPTH = 3
DEGREE = 2 * DEPTH          # the circuit's polynomial degree in the angles
MAX_FOURIER_TERMS = 4000    # cap for tractability

def _preserve(path, keys):
    """Keys in an existing artifact that this script does not generate.

    Some artifacts carry hand-written correction blocks -- the retraction of an earlier
    verdict, with the measured numbers that justify it. Those are prose, not output, so
    the script cannot regenerate them; but rewriting the file without them would erase
    the retraction and reinstate a conclusion the project has withdrawn. Preserving them
    is the only correct behaviour.

    Found by regen_all.py: regenerating quantum_fourier_dequantization.py and
    quantum_dequant_vs_depth.py silently dropped their CORRECTION / INVALIDATED blocks.
    """
    try:
        old = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}
    if not isinstance(old, dict):
        return {}
    return {k: old[k] for k in keys if k in old}



def fourier_basis(X: np.ndarray, degree: int, cap: int = MAX_FOURIER_TERMS) -> np.ndarray:
    """Trigonometric basis: products of cos(k*x_q) / sin(k*x_q) with total degree <= d."""
    n, d = X.shape
    cols = [np.ones((n, 1))]
    # single-qubit harmonics
    for q in range(d):
        for k in range(1, degree + 1):
            cols.append(np.cos(k * X[:, q])[:, None])
            cols.append(np.sin(k * X[:, q])[:, None])
    # pairwise products (the ZZ-like terms the circuit generates)
    for i, j in itertools.combinations(range(d), 2):
        cols.append((np.cos(X[:, i]) * np.cos(X[:, j]))[:, None])
        cols.append((np.cos(X[:, i]) * np.sin(X[:, j]))[:, None])
        cols.append((np.sin(X[:, i]) * np.sin(X[:, j]))[:, None])
        if len(cols) >= cap:
            break
    F = np.hstack(cols)
    return F[:, :cap]


def poly_basis(X: np.ndarray, degree: int, cap: int = MAX_FOURIER_TERMS) -> np.ndarray:
    """Monomial basis up to degree, the Taylor-equivalent control."""
    n, d = X.shape
    cols = [np.ones((n, 1))]
    for total in range(1, degree + 1):
        for combo in itertools.combinations_with_replacement(range(d), total):
            cols.append(np.prod(X[:, combo], axis=1)[:, None])
            if len(cols) >= cap:
                return np.hstack(cols)
    return np.hstack(cols)


def main() -> int:
    t0 = time.time()
    results = {}
    rows = []

    for kind in ("k5_poly", "trig_pair"):
        rng = np.random.default_rng(11 + (100 if kind == "trig_pair" else 0))
        X = rng.normal(size=(1000, NQ))
        Xs = np.pi * X / np.abs(X).max(axis=0)
        f = np.random.default_rng(99).choice(NQ, size=5 if kind == "k5_poly" else 4, replace=False)
        if kind == "k5_poly":
            score = np.prod(X[:, f], axis=1)
        else:
            score = (np.sin(1.8 * X[:, f[0]]) * np.cos(1.8 * X[:, f[1]])
                     + np.sin(1.5 * X[:, f[2]] * X[:, f[3]]))
        y = (score > np.percentile(score, 20)).astype(int)

        psi = reupload_statevectors(Xs, depth=DEPTH, alpha=ALPHA, nq=NQ)
        b, z = rdm_features(psi, nq=NQ)
        f12 = np.hstack([b, z])
        K_q = rbf_kernel(f12, f12, 1.0 / f12.shape[1])

        F = fourier_basis(Xs, DEGREE)
        P = poly_basis(Xs, DEGREE)
        scF, scP = StandardScaler().fit(F), StandardScaler().fit(P)
        Fs, Ps = np.clip(scF.transform(F), -10, 10), np.clip(scP.transform(P), -10, 10)

        skf = StratifiedKFold(5, shuffle=True, random_state=0)
        aucs = {"Q_PQK12": [], "C_Fourier": [], "C_Poly": []}
        for tr, te in skf.split(Xs, y):
            m = KernelRidge(alpha=0.1, kernel="precomputed").fit(K_q[np.ix_(tr, tr)], y[tr])
            aucs["Q_PQK12"].append(float(roc_auc_score(y[te], m.predict(K_q[np.ix_(te, tr)]))))
            for nm, D in (("C_Fourier", Fs), ("C_Poly", Ps)):
                mm = KernelRidge(alpha=1.0, kernel="linear").fit(D[tr], y[tr])
                aucs[nm].append(float(roc_auc_score(y[te], mm.predict(D[te]))))

        means = {k: float(np.mean(v)) for k, v in aucs.items()}
        gap = means["Q_PQK12"] - means["C_Fourier"]
        results[kind] = {
            "n": 1000, "n_folds": len(aucs["Q_PQK12"]),
            "n_fourier_terms": int(F.shape[1]), "n_poly_terms": int(P.shape[1]),
            "mean_aucs": means,
            "quantum_minus_fourier": float(gap),
            "dequantized": bool(abs(gap) < 0.02),
        }
        rows.append(results[kind])
        print(f"  {kind:12s} | Q_PQK12={means['Q_PQK12']:.3f}  "
              f"C_Fourier={means['C_Fourier']:.3f}  C_Poly={means['C_Poly']:.3f} | "
              f"Q-C_Fourier={gap:+.4f} | terms={F.shape[1]}  [{time.time()-t0:.0f}s]",
              flush=True)

    n_deq = sum(1 for r in rows if r["dequantized"])
    verdict = ("QUANTUM MAP IS DEQUANTIZABLE: a classical Fourier surrogate of the "
               "same degree matches it" if n_deq == len(rows) else
               "PARTIAL: Fourier surrogate does not fully match on every target")
    print(f"\nVERDICT: {verdict}  ({n_deq}/{len(rows)} dequantized)")

    _keep = _preserve(OUT, ('CORRECTION', 'verdict_corrected'))
    payload = {
        "design": {"nq": NQ, "alpha": ALPHA, "depth": DEPTH, "degree": DEGREE,
                   "n_cells": len(rows),
                   "reference": "arXiv:2610.00841"},
        "cells": results, "verdict": verdict,
        "n_dequantized": n_deq,
        "n_cells": len(rows),     # top level: what check_doc_claims.py reads
    }
    payload.update(_keep)          # hand-written CORRECTION block survives a re-run
    OUT.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"wrote {OUT} ({time.time()-t0:.0f}s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
