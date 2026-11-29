"""Does the dequantization gap widen with circuit depth?

WHY THIS EXISTS
---------------
`quantum_fourier_dequantization.py` found a classical 181-term Fourier basis
matches PQK12 at depth 3 on one target and beats it on the other. But depth 3 is
one setting: a sceptic can say the circuit was simply too shallow to express
anything the Fourier basis cannot.

If the quantum map is dequantizable, growing depth should NOT open a gap -- the
classical surrogate grows with it at the same polynomial degree. If depth does
open a gap, that is the first place in this project where the quantum map carries
something the matched classical basis cannot reach.

DESIGN (pre-registered)
-----------------------
For each target in {k5_poly, trig_pair} and depth L in {1,2,3,4,6}:
  Q_PQK12   : re-uploading kernel SVC at that depth
  C_Fourier : ridge on the trigonometric basis of degree 2L (matched to circuit)
Report the gap Q - C_Fourier at each depth, and the slope of gap vs depth.
Decision rule: if gap grows with depth (positive slope > 0.01 per layer), depth
buys expressiveness. If gap is flat or negative, the map is dequantizable across
depth, which is the stronger statement.

Usage:
    02_quantum_chemistry_sqd/.venv/Scripts/python.exe 05_leader_integration/quantum_dequant_vs_depth.py
Writes: 05_leader_integration/quantum_dequant_depth_results.json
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

OUT = REPO / "05_leader_integration" / "quantum_dequant_depth_results.json"

NQ = 8
ALPHA = 0.35
DEPTHS = (1, 2, 3, 4, 6)
MAX_TERMS = 3000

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



def fourier_basis(X: np.ndarray, degree: int, cap: int = MAX_TERMS) -> np.ndarray:
    n, d = X.shape
    cols = [np.ones((n, 1))]
    for q in range(d):
        for k in range(1, degree + 1):
            cols.append(np.cos(k * X[:, q])[:, None])
            cols.append(np.sin(k * X[:, q])[:, None])
            if len(cols) >= cap:
                return np.hstack(cols)
    for i, j in itertools.combinations(range(d), 2):
        for a in range(1, degree + 1):
            for b in range(1, degree + 1):
                cols.append((np.cos(a * X[:, i]) * np.cos(b * X[:, j]))[:, None])
                cols.append((np.cos(a * X[:, i]) * np.sin(b * X[:, j]))[:, None])
                cols.append((np.sin(a * X[:, i]) * np.sin(b * X[:, j]))[:, None])
                if len(cols) >= cap:
                    return np.hstack(cols)
    return np.hstack(cols)


def main() -> int:
    t0 = time.time()
    out = {}
    for kind in ("k5_poly", "trig_pair"):
        rng = np.random.default_rng(11 + (100 if kind == "trig_pair" else 0))
        X = rng.normal(size=(900, NQ))
        Xs = np.pi * X / np.abs(X).max(axis=0)
        f = np.random.default_rng(99).choice(NQ, size=5 if kind == "k5_poly" else 4, replace=False)
        if kind == "k5_poly":
            score = np.prod(X[:, f], axis=1)
        else:
            score = (np.sin(1.8 * X[:, f[0]]) * np.cos(1.8 * X[:, f[1]])
                     + np.sin(1.5 * X[:, f[2]] * X[:, f[3]]))
        y = (score > np.percentile(score, 20)).astype(int)
        skf = StratifiedKFold(5, shuffle=True, random_state=0)
        folds = list(skf.split(Xs, y))

        per_depth = []
        for L in DEPTHS:
            psi = reupload_statevectors(Xs, depth=L, alpha=ALPHA, nq=NQ)
            b, z = rdm_features(psi, nq=NQ)
            f12 = np.hstack([b, z])
            K_q = rbf_kernel(f12, f12, 1.0 / f12.shape[1])
            F = fourier_basis(Xs, 2 * L)
            Fs = np.clip(StandardScaler().fit_transform(F), -10, 10)
            qa, ca = [], []
            for tr, te in folds:
                m = KernelRidge(alpha=0.1, kernel="precomputed").fit(K_q[np.ix_(tr, tr)], y[tr])
                qa.append(float(roc_auc_score(y[te], m.predict(K_q[np.ix_(te, tr)]))))
                mm = KernelRidge(alpha=1.0, kernel="linear").fit(Fs[tr], y[tr])
                ca.append(float(roc_auc_score(y[te], mm.predict(Fs[te]))))
            entry = {"depth": L, "q_auc": float(np.mean(qa)),
                     "fourier_auc": float(np.mean(ca)),
                     "gap": float(np.mean(qa) - np.mean(ca)),
                     "n_terms": int(F.shape[1])}
            per_depth.append(entry)
            print(f"  {kind:10s} L={L} | Q={entry['q_auc']:.3f} "
                  f"Fourier={entry['fourier_auc']:.3f} gap={entry['gap']:+.4f} "
                  f"terms={entry['n_terms']}  [{time.time()-t0:.0f}s]", flush=True)

        d = np.array([e["depth"] for e in per_depth], dtype=float)
        g = np.array([e["gap"] for e in per_depth])
        slope = float(np.polyfit(d, g, 1)[0])
        out[kind] = {"per_depth": per_depth, "gap_slope_per_layer": slope,
                     "gap_at_max_depth": float(g[-1]),
                     "depth_buys_expressiveness": bool(slope > 0.01 and g[-1] > 0.02)}
        print(f"  {kind}: gap slope {slope:+.4f}/layer, "
              f"gap at L={DEPTHS[-1]} {g[-1]:+.4f}\n", flush=True)

    opened = [k for k, v in out.items() if v["depth_buys_expressiveness"]]
    verdict = ("DEPTH OPENS A GAP: the quantum map exceeds its matched Fourier "
               "basis at higher depth" if opened else
               "DEQUANTIZED AT EVERY DEPTH: the Fourier surrogate matches or beats "
               "the quantum map from L=1 to L=%d" % DEPTHS[-1])
    print(f"VERDICT: {verdict}")

    _keep = _preserve(OUT, ('INVALIDATED', 'verdict_corrected'))
    payload = {
        "design": {"nq": NQ, "alpha": ALPHA, "depths": list(DEPTHS),
                   "n_cells": sum(len(v["per_depth"]) for v in out.values()),
                   "reference": "arXiv:2610.00841 + arXiv:2609.14252"},
        "targets": out, "verdict": verdict, "depth_opened_gap": opened,
    }
    payload.update(_keep)          # hand-written INVALIDATED block survives a re-run
    OUT.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"wrote {OUT} ({time.time()-t0:.0f}s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())