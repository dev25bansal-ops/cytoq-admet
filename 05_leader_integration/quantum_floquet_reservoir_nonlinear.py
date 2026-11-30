"""Does the Floquet/driven-reservoir nonlinearity class survive our own gate?

WHY THIS EXISTS
---------------
arXiv:2609.11071v2 ("Coherent Floquet quantum reservoirs for molecular property
prediction") reports a driven/discrete-time-crystal reservoir that "outperforms
an echo-state network" on inhibitor and BBB classification and spectral-gap
forecasting. arXiv:2412.06758v1 claims QRC robustness advantages on molecular
bioactivity. Neither abstract states splits, effect sizes, seed counts, or
whether the classical side received equal tuning.

Those are exactly the three controls this project's record found decisive:

  * scaffold vs random splits (the record's own scaffold-leak disclosure);
  * sign tests over many seeds (single-cell wins are indistinguishable from luck);
  * EQUAL tuning on both arms (the static QRC's fixed-config "win" turned into
    +0.053 under equal nested tuning -- battery 37 -- and its classical rivals
    were then under-powered, which is how it survived as a bounded positive).

A driven (Floquet) reservoir is a STRICTLY richer nonlinearity class than the
static quench the record already tested: the drive makes the generator
time-dependent, so the field and interaction terms fail to commute at every
instant, and the kicked structure creates a second incommensurate timescale. If
the record's negative is an artifact of testing only static circuits, this is
where it would break. That claim is testable on synthetic targets at the same
size, seeds and tuning protocol as battery 37, which is what this battery does.

DESIGN (pre-registered before running)
--------------------------------------
Targets : same two synthetic targets as battery 37 (k5_poly, trig_pair), same
          n=600, same 8 seeds, same 5-fold outer CV -- so the numbers line up
          cell-for-cell with quantum_qrc_fair_tuning_results.json.
Arms, all width-42 RDM readouts, all tuned over an IDENTICAL grid cardinality
        (5 x 5 x 3 = 75 configs, nested selection on an inner split of the
        training fold only):
  A. static QRC   -- re-uploading statevectors (the record's bounded positive)
  B. Floquet QRC  -- driven kicked Ising ring, exact statevector, 4 kicks;
                     grid tunes drive amplitude, kick period, readout C
  C. RFF (cosine) -- battery 37's smooth classical control
  D. tanh ELM     -- battery 37's matched NONLINEAR classical control
Decision rule (pre-registered):
  The Floquet class "cuts through" iff, pooled over the 16 cells, the tuned
  Floquet arm beats the BETTER of the two tuned classical arms with sign-test
  p < 0.05 and is positive in >= half the cells. Beating only the RFF arm while
  losing to tanh ELM is NOT a cut-through -- that failure mode already killed
  the static QRC's fixed-config claim.

WHAT THIS CANNOT SHOW
---------------------
- Synthetic targets only. A win here would justify a transfer run to real ADMET
  (battery 37's positive failed transfer 10/45); a loss here says nothing about
  Floquet reservoirs on real data beyond "no evidence from the natural testbed".
- Exact noiseless statevector simulation up to 7 qubits. Hardware dephasing
  (which the Floquet paper itself reports hurting its tasks) is not modeled.
- One drive family (kicked Ising ring, 4 kicks, alternating-axis pulses). The
  grid tunes amplitude, period and readout, not the drive schedule itself.

Usage:
    02_quantum_chemistry_sqd/.venv/Scripts/python.exe 05_leader_integration/quantum_floquet_reservoir_nonlinear.py
Writes: 05_leader_integration/quantum_floquet_reservoir_results.json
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
from math import comb
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "05_leader_integration"))

from quantum_pqk_nonlinear import rdm_features, reupload_statevectors  # noqa: E402

OUT = REPO / "05_leader_integration" / "quantum_floquet_reservoir_results.json"

NQ = 7
N = 600
SEEDS = (11, 22, 33, 44, 55, 66, 77, 88)
KINDS = ("k5_poly", "trig_pair")
ALPHAS = (0.15, 0.25, 0.40, 0.60, 0.85)
DEPTHS = (1, 2, 3, 4, 6)
CS = (0.3, 1.0, 3.0)
F_AMP = (0.6, 0.9, 1.2, 1.6, 2.0)
F_TAU = (0.5, 0.8, 1.1, 1.5, 2.0)
N_KICKS = 4
QRC_W = 3 * NQ + NQ * (NQ - 1) // 2   # 42


def sign_p(pos: int, n: int) -> float:
    if n == 0:
        return 1.0
    return sum(comb(n, k) for k in range(pos, n + 1)) / (2 ** n)


def rff(X: np.ndarray, n_dim: int, gamma: float, seed: int) -> np.ndarray:
    rs = np.random.default_rng(seed)
    W = rs.normal(scale=np.sqrt(2.0 * gamma), size=(X.shape[1], n_dim))
    b = rs.uniform(0, 2 * np.pi, size=n_dim)
    return np.cos(X @ W + b)


def elm(X: np.ndarray, n_dim: int, alpha: float, seed: int) -> np.ndarray:
    rs = np.random.default_rng(seed)
    W = rs.normal(scale=2.0 * alpha, size=(X.shape[1], n_dim))
    b = rs.uniform(-1, 1, size=n_dim)
    return np.tanh(X @ W + b)


def qrc_static(X: np.ndarray, alpha: float, depth: int) -> np.ndarray:
    psi = reupload_statevectors(X, depth=depth, alpha=alpha, nq=NQ)
    bl, zz = rdm_features(psi, nq=NQ)
    return np.hstack([bl, zz])


# ---- Floquet / kicked-Ising reservoir ----------------------------------------
def _zbits(nq: int) -> np.ndarray:
    """(S, nq) of +1/-1 Z eigenvalues per basis state (little-endian)."""
    bits = ((np.arange(1 << nq)[:, None] >> np.arange(nq)) & 1).astype(np.float64)
    return 1.0 - 2.0 * bits


def _ring_zz(z: np.ndarray) -> np.ndarray:
    """Diagonal sum_i Z_i Z_{i+1 mod nq} for every basis state, shape (S,)."""
    nq = z.shape[1]
    s = np.zeros(z.shape[0])
    for i in range(nq):
        s += z[:, i] * z[:, (i + 1) % nq]
    return s


def floquet_statevectors(X: np.ndarray, amp: float, tau: float,
                         nq: int = NQ, kicks: int = N_KICKS) -> np.ndarray:
    """Exact statevector of a kicked Ising ring driven by the data field.

    Data encoding: the input x enters as a longitudinal field, so the field term
    (-sum_i x_i Z_i) and the interaction (amp * sum_i Z_i Z_{i+1}) are BOTH
    diagonal in the computational basis -- the field evolution between kicks is
    an elementwise phase and needs no eigendecomposition. The pi/2 pulse about X
    between kicks is what makes the generator time-dependent: the composite map
    U = [P . D(x)]^kicks does not commute with itself at any step, since P and
    D(x) do not commute. That non-commutation is the entire point of the class.
    """
    n = X.shape[0]
    S = 1 << nq
    z = _zbits(nq)
    ring = _ring_zz(z)                       # (S,)
    psi = np.zeros((n, S), dtype=np.complex128)
    psi[:, 0] = 1.0
    idx = np.arange(S)
    for k in range(kicks):
        # field + interaction: diagonal phase. The FIELD strength is fixed at 1
        # (x is already scaled to [-pi, pi]); `amp` scales only the ZZ
        # interaction. They must not share a factor: if the field scaled with
        # amp, the diagonal evolution would depend only on (amp * tau) and half
        # the grid would be redundant -- the quantum arm would tune ~5 distinct
        # configs against the classical arms' 25, biasing the gate in our own
        # favour. Decoupled, amp and tau tune genuinely different things.
        field = -X @ z.T                               # (n, S)
        phase = np.exp(-1j * tau * (amp * ring[None, :] + field))
        psi = psi * phase
        # pi/2 rotation about X on every qubit (creates superposition so the
        # data-dependent phases become observable in the RDM readout)
        psi = _apply_xrot_all(psi, nq)
    bl, zz = rdm_features(psi, nq=nq)
    return np.hstack([bl, zz])


def _apply_xrot_all(psi: np.ndarray, nq: int) -> np.ndarray:
    """Apply a genuine pi/2 rotation about X, R = exp(-i (pi/4) X), to every qubit.

    The angle convention is the load-bearing detail: exp(-i (pi/4) X) is a half
    flip (|0> -> (|0> - i|1>)/sqrt2), which creates the superposition the drive
    needs. An exp(-i (pi/2) X) is a FULL flip -- the state stays in the
    computational basis, the data-dependent phases remain global phases, and
    every RDM expectation collapses to the same constant (the first version did
    exactly this: propagator verified, features all zero). DTC convention is the
    pi/2 pulse.
    """
    n = psi.shape[0]
    out = psi.reshape([n] + [2] * nq).copy()
    c = np.cos(np.pi / 4)          # 1/sqrt2
    s = -1j * np.sin(np.pi / 4)    # -i/sqrt2
    # new0 = c*old0 + s*old1 ; new1 = s*old0 + c*old1
    # The copies are load-bearing: np.take returns views, so writing new0 into
    # `out` first (through the aliased view) corrupted p1 before it was read.
    for q in range(nq):
        ax = nq - q
        p0 = np.take(out, 0, axis=ax).copy()
        p1 = np.take(out, 1, axis=ax).copy()
        out = _assign_pair(out, c * p0 + s * p1, s * p0 + c * p1, ax)
    return out.reshape(n, -1)


def _assign_pair(arr: np.ndarray, new0: np.ndarray, new1: np.ndarray,
                 axis: int) -> np.ndarray:
    """Write new0/new1 back along `axis` of a reshaped statevector tensor."""
    sl0 = [slice(None)] * arr.ndim
    sl1 = [slice(None)] * arr.ndim
    sl0[axis] = 0
    sl1[axis] = 1
    arr[tuple(sl0)] = new0
    arr[tuple(sl1)] = new1
    return arr


def make_target(kind: str, X: np.ndarray, seed: int) -> np.ndarray:
    trng = np.random.default_rng(99 + seed)
    if kind == "k5_poly":
        f = trng.choice(NQ, size=5, replace=False)
        score = np.prod(X[:, f], axis=1)
    else:
        f = trng.choice(NQ, size=4, replace=False)
        score = (np.sin(1.8 * X[:, f[0]]) * np.cos(1.8 * X[:, f[1]])
                 + np.sin(1.5 * X[:, f[2]] * X[:, f[3]]))
    return (score > np.percentile(score, 20)).astype(int)


def score_config(F: np.ndarray, y: np.ndarray, tr: np.ndarray, te: np.ndarray,
                 C: float) -> float:
    sc = StandardScaler().fit(F[tr])
    lr = LogisticRegression(C=C, max_iter=1000).fit(sc.transform(F[tr]), y[tr])
    return float(roc_auc_score(y[te], lr.predict_proba(sc.transform(F[te]))[:, 1]))


def main() -> int:
    t0 = time.time()
    cells = []
    for kind in KINDS:
        for seed in SEEDS:
            rs = np.random.default_rng(
                seed + int(hashlib.sha256(kind.encode()).hexdigest(), 16) % 1000)
            X = rs.normal(size=(N, NQ))
            Xs = np.pi * X / np.abs(X).max(axis=0)
            y = make_target(kind, X, seed)

            # Precompute every configuration's feature matrix ONCE per arm.
            qfeats = {(a, d): qrc_static(Xs, a, d) for a in ALPHAS for d in DEPTHS}
            ffeats = {(a, t): floquet_statevectors(Xs, amp=a, tau=t)
                      for a in F_AMP for t in F_TAU}
            cfeats = {(a, d): rff(Xs, n_dim=QRC_W, gamma=a ** 2,
                                  seed=seed + int(1000 * a) + d)
                      for a in ALPHAS for d in DEPTHS}
            efeats = {(a, d): elm(Xs, n_dim=QRC_W, alpha=a,
                                  seed=seed + int(1000 * a) + d)
                      for a in ALPHAS for d in DEPTHS}

            skf = StratifiedKFold(5, shuffle=True, random_state=0)
            q_t, f_t, c_t, e_t = [], [], [], []
            for tr, te in skf.split(Xs, y):
                inner = StratifiedKFold(3, shuffle=True, random_state=1)
                itr, iva = next(iter(inner.split(tr, y[tr])))
                gtr, gva = tr[itr], tr[iva]

                def best_of(feats):
                    best, cfg = -np.inf, None
                    for key, F in feats.items():
                        for C in CS:
                            s = score_config(F, y, gtr, gva, C)
                            if s > best:
                                best, cfg = s, (key, C)
                    return cfg

                (qk, qC) = best_of(qfeats)
                (fk, fC) = best_of(ffeats)
                (ck, cC) = best_of(cfeats)
                (ek, eC) = best_of(efeats)
                q_t.append(score_config(qfeats[qk], y, tr, te, qC))
                f_t.append(score_config(ffeats[fk], y, tr, te, fC))
                c_t.append(score_config(cfeats[ck], y, tr, te, cC))
                e_t.append(score_config(efeats[ek], y, tr, te, eC))

            row = {"kind": kind, "seed": seed,
                   "static_tuned": float(np.mean(q_t)),
                   "floquet_tuned": float(np.mean(f_t)),
                   "rff_tuned": float(np.mean(c_t)),
                   "elm_tuned": float(np.mean(e_t))}
            row["delta_vs_best_classical"] = row["floquet_tuned"] - max(
                row["rff_tuned"], row["elm_tuned"])
            row["delta_vs_rff"] = row["floquet_tuned"] - row["rff_tuned"]
            row["floquet_minus_static"] = row["floquet_tuned"] - row["static_tuned"]
            cells.append(row)
            print(f"  {kind:10s} seed={seed:3d}  F {row['floquet_tuned']:.4f} "
                  f"S {row['static_tuned']:.4f} RFF {row['rff_tuned']:.4f} "
                  f"ELM {row['elm_tuned']:.4f} | d_bestC "
                  f"{row['delta_vs_best_classical']:+.4f}  [{time.time()-t0:.0f}s]",
                  flush=True)

    d = np.array([c["delta_vs_best_classical"] for c in cells])
    pos = int(np.sum(d > 0))
    p = sign_p(pos, len(d))
    cut = bool(d.mean() > 0 and p < 0.05 and pos >= len(d) / 2)
    d_static = np.array([c["floquet_minus_static"] for c in cells])
    pos_s = int(np.sum(d_static > 0))
    p_s = sign_p(pos_s, len(d_static))

    verdict = ("FLOQUET CLASS CUTS THROUGH under equal tuning (p<0.05)"
               if cut else
               "Floquet reservoir does NOT beat the better tuned classical arm "
               "under equal tuning: the richer driven nonlinearity does not move "
               "the record's negative on this testbed")
    print("\n--- summary ---", flush=True)
    print(f"  Floquet vs better classical: delta={d.mean():+.4f} ({pos}/{len(d)}) "
          f"p={p:.4f}", flush=True)
    print(f"  Floquet vs static QRC      : delta={d_static.mean():+.4f} "
          f"({pos_s}/{len(d_static)}) p={p_s:.4f}", flush=True)
    print(f"VERDICT: {verdict}", flush=True)

    OUT.write_text(json.dumps({
        "design": {
            "nq": NQ, "n": N, "seeds": list(SEEDS), "kinds": list(KINDS),
            "static_grid": {"alphas": list(ALPHAS), "depths": list(DEPTHS),
                            "Cs": list(CS)},
            "floquet_grid": {"amps": list(F_AMP), "taus": list(F_TAU),
                             "Cs": list(CS), "kicks": N_KICKS},
            "configs_per_arm_per_cell": 75,
            "selection": "nested -- config chosen on an inner split of the "
                         "training fold, scored once on the held-out fold",
            "decision_rule": "floquet beats the BETTER tuned classical arm, pooled "
                             "sign-test p<0.05, positive in >= half the cells",
            "literature_trigger": "arXiv:2609.11071 (Floquet reservoir, claimed "
                                  "echo-state win, no splits/effects/tuning "
                                  "disclosed); arXiv:2412.06758 (QRC bioactivity)",
        },
        "cells": cells,
        "n_cells": len(cells),
        "floquet_vs_best_classical": float(d.mean()),
        "floquet_vs_best_classical_pos": pos,
        "floquet_vs_best_classical_p": p,
        "floquet_vs_static": float(d_static.mean()),
        "floquet_vs_static_pos": pos_s,
        "floquet_vs_static_p": p_s,
        "cuts_through": cut,
        "verdict": verdict,
        "elapsed_s": round(time.time() - t0, 1),
    }, indent=2), encoding="utf-8")
    print(f"wrote {OUT}  ({time.time()-t0:.0f}s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())