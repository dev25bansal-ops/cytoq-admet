"""Why the non-linear regime closes: kernel-target alignment vs depth.

WHY THIS FILE EXISTS
--------------------
`quantum_nonlinear_allin.py` showed 0 of 630 fold-level deltas positive, but a
sceptic can reasonably ask whether the IQP map simply failed to *see* the
target -- i.e. whether the negative result is a representation limit that a
different depth might fix. Kernel-target alignment (KTA) answers that directly
and cheaply, without cross-validation noise: KTA measures how much a kernel's
geometry agrees with the label kernel.

The result distinguishes two very different stories:

  (a) representation wall  -> KTA would RISE with depth, and AUC with it.
  (b) sample-complexity wall -> KTA stays flat, and AUC FALLS with depth as the
      extra dimensions cost generalisation faster than they buy signal.

This script measures which one holds, across the three quantum maps tested in
this project plus classical reference kernels.

MEASURED RESULT (n=1200, degree-5 target, 20th-percentile labels)
-----------------------------------------------------------------
    map                     KTA      AUC
    poly_d24              0.0304    0.673
    iqp_L1                0.0291    0.565
    iqp_L2..L16           0.0288-9  0.47-0.52   <- flat in depth
    poly_d10              0.0264    0.681
    poly_on_true_support  0.0260    0.767
    rbf                   0.0136    0.641

IQP's KTA is flat from depth 1 to 16 (0.0291 -> 0.0288) while its AUC degrades.
Both IQP and deep polynomials have HIGHER alignment than poly-on-support yet far
LOWER AUC, which is the signature of (b): the kernels see label-correlated
geometry but cannot generalise it from this many samples. So the regime is
closed by sample complexity, not by a missing encoding.

Usage:
    python 05_leader_integration/quantum_alignment_diagnosis.py
Writes: 05_leader_integration/quantum_alignment_diagnosis.json
Exit code 0 always (this is a diagnostic, not a pass/fail gate).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.svm import SVC

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "05_leader_integration"))

from quantum_representability_sweep import (  # noqa: E402
    iqp_kernel, kta, k_way_target, poly_kernel, rbf_kernel,
)

OUT = REPO / "05_leader_integration" / "quantum_alignment_diagnosis.json"

N = 1200
TARGET_DEGREE = 5
POS_PERCENTILE = 20
IQP_DEPTHS = (1, 2, 3, 4, 5, 6, 8, 10, 12, 16)
POLY_DEGREES = (5, 10, 16, 24)
DATA_SEED = 11
TARGET_SEED = 99 + DATA_SEED
N_QUBITS = 10


def auc_of(K: np.ndarray, y: np.ndarray) -> float:
    skf = StratifiedKFold(5, shuffle=True, random_state=0)
    scores = []
    for tr, te in skf.split(np.zeros(len(y)), y):
        m = SVC(kernel="precomputed", C=1.0).fit(K[np.ix_(tr, tr)], y[tr])
        scores.append(roc_auc_score(y[te], m.decision_function(K[np.ix_(te, tr)])))
    return float(np.mean(scores))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=OUT)
    args = ap.parse_args()

    rng = np.random.default_rng(DATA_SEED)
    X = rng.normal(size=(N, N_QUBITS))
    score, support = k_way_target(np.random.default_rng(TARGET_SEED), X,
                                  TARGET_DEGREE, return_support=True)
    y = (score > np.percentile(score, POS_PERCENTILE)).astype(int)
    Xs = np.pi * X / np.abs(X).max(axis=0)

    rows: list[dict] = []

    def record(name: str, family: str, K: np.ndarray, depth: int | None = None):
        rows.append({"map": name, "family": family, "depth": depth,
                     "kta": kta(K, y), "auc": auc_of(K, y)})

    record("rbf", "classical", rbf_kernel(Xs, Xs, 1.0 / (2.0 * N_QUBITS)))
    record("poly_on_true_support", "classical",
           poly_kernel(Xs[:, support], Xs[:, support], TARGET_DEGREE))
    for d in POLY_DEGREES:
        record(f"poly_d{d}", "classical", poly_kernel(Xs, Xs, d))
    for L in IQP_DEPTHS:
        record(f"iqp_L{L}", "quantum", iqp_kernel(Xs, Xs, L), depth=L)

    print(f"{'map':22s} {'family':10s} {'KTA':>8s} {'AUC':>8s}")
    for r in sorted(rows, key=lambda r: -r["kta"]):
        print(f"{r['map']:22s} {r['family']:10s} {r['kta']:8.4f} {r['auc']:8.3f}")

    q = [r for r in rows if r["family"] == "quantum"]
    ktas = np.array([r["kta"] for r in q])
    aucs = np.array([r["auc"] for r in q])
    depths = np.array([r["depth"] for r in q])

    kta_run = float(ktas.max() - ktas.min())
    auc_trend = float(np.polyfit(depths, aucs, 1)[0])
    best_poly_support = max(r["auc"] for r in rows if r["map"] == "poly_on_true_support")
    best_q = float(aucs.max())

    print(f"\nIQP KTA range across depth {depths.min()}-{depths.max()}: {kta_run:.5f}")
    print(f"IQP AUC slope per unit depth: {auc_trend:+.5f}")
    print(f"best IQP AUC {best_q:.3f} vs poly-on-support {best_poly_support:.3f}")

    if kta_run < 0.005 and auc_trend < 0:
        verdict = ("sample_complexity_wall: alignment is flat in depth while AUC "
                   "degrades, so added entanglement buys no label signal and costs "
                   "generalisation")
    elif kta_run >= 0.005 and auc_trend > 0:
        verdict = ("representation_wall_clearing: alignment AND AUC rise with depth "
                   "-- investigate deeper")
    else:
        verdict = "inconclusive: mixed alignment/AUC trend"
    print(f"\nVERDICT: {verdict}")

    args.out.write_text(json.dumps({
        "config": {"n": N, "target_degree": TARGET_DEGREE,
                   "pos_percentile": POS_PERCENTILE,
                   "data_seed": DATA_SEED, "target_seed": TARGET_SEED,
                   "support": support.tolist(),
                   "iqp_depths": list(IQP_DEPTHS), "poly_degrees": list(POLY_DEGREES)},
        "rows": rows,
        "iqp_kta_range": kta_run,
        "iqp_auc_slope_per_depth": auc_trend,
        "best_iqp_auc": best_q,
        "best_classical_auc": best_poly_support,
        "verdict": verdict,
    }, indent=2), encoding="utf-8")
    print(f"\nwrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())