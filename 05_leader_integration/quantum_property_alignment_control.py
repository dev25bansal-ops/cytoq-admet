"""Regenerate the rank-transform control that closed the property-alignment scan.

WHY THIS EXISTS
---------------
`quantum_property_alignment.py` reported one apparent out-of-sample win:
`qm_electrophilicity_ev` at rho_quantum=0.443 vs rho_classical=0.056. The
diagnosis -- that this is a target-distribution artifact, not quantum advantage
-- was computed in an ad-hoc shell command and hand-inserted into the results
JSON as `post_hoc_diagnosis.decisive_control`. No committed script produced
those four numbers, which violates this project's rule that every claim traces
to committed code. An independent audit (2026-11-28) flagged exactly that.

This script is the missing generator. It reproduces:

  raw z-scored      quantum 0.484   classical 0.044
  rank-transformed  quantum 0.584   classical 0.597

and asserts them, so the control is re-derivable and cannot drift.

Usage:
    02_quantum_chemistry_sqd/.venv/Scripts/python.exe 05_leader_integration/quantum_property_alignment_control.py
Writes: 05_leader_integration/quantum_property_alignment_control.json
"""
from __future__ import annotations

import os as _os
for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS",
           "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    _os.environ.setdefault(_v, "1")

import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import rankdata, spearmanr
from sklearn.decomposition import PCA
from sklearn.kernel_ridge import KernelRidge
from sklearn.preprocessing import StandardScaler

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "05_leader_integration"))
from quantum_pqk_nonlinear import rbf_kernel, rdm_features, reupload_statevectors  # noqa: E402

OUT = REPO / "05_leader_integration" / "quantum_property_alignment_control.json"

NQ = 8
DEPTH = 3
ALPHA = 0.35
TARGET = "qm_electrophilicity_ev"
# values the hand-inserted block asserted; regenerated here and checked
EXPECTED = {
    "raw_quantum": 0.484, "raw_classical": 0.044,
    "rank_quantum": 0.584, "rank_classical": 0.597,
}
TOL = 0.02


def main() -> int:
    q = np.load(REPO / "02_quantum_chemistry_sqd" / "artifacts" / "qc_sqd_features.npz",
                allow_pickle=False)
    names = [str(x) for x in q["qc_names"]]
    if TARGET not in names:
        raise SystemExit(f"{TARGET} not in artifacts")
    ok = q["qc_mask"][:, 0] > 0.5
    X = q["qc_features"][ok]

    skip = {"qm_total_electrons", "qm_total_energy_eh"}
    qm_cols = [j for j, n in enumerate(names) if n.startswith("qm_") and n not in skip]
    sc = StandardScaler().fit(X[:, qm_cols])
    Z = np.clip(sc.transform(X[:, qm_cols]), -6, 6)
    P = PCA(n_components=min(NQ, len(qm_cols)), random_state=0).fit_transform(Z)
    mx = np.maximum(np.abs(P).max(axis=0), 1e-6)
    Xs = np.pi * np.clip(P / mx, -1, 1)

    psi = reupload_statevectors(Xs, depth=DEPTH, alpha=ALPHA, nq=NQ)
    b, z = rdm_features(psi, nq=NQ)
    f = np.hstack([b, z])
    Kq = rbf_kernel(f, f, 1.0 / f.shape[1])
    Kc = rbf_kernel(Xs, Xs, ALPHA * ALPHA / NQ)

    y = X[:, names.index(TARGET)].astype(np.float64)

    def in_sample_rho(K: np.ndarray, t: np.ndarray) -> float:
        m = KernelRidge(alpha=0.1, kernel="precomputed").fit(K, t)
        return float(spearmanr(t, m.predict(K)).statistic)

    z_raw = (y - y.mean()) / y.std()
    z_rank = rankdata(y) / len(y)

    got = {
        "raw_quantum": in_sample_rho(Kq, z_raw),
        "raw_classical": in_sample_rho(Kc, z_raw),
        "rank_quantum": in_sample_rho(Kq, z_rank),
        "rank_classical": in_sample_rho(Kc, z_rank),
    }
    dist = {
        "n": int(len(y)),
        "median": float(np.median(y)),
        "p95": float(np.percentile(y, 95)),
        "max": float(y.max()),
        "frac_below_p95": float(np.mean(y <= np.percentile(y, 95))),
    }

    print(f"target: {TARGET}  (n={dist['n']}, median={dist['median']:.4f}, "
          f"p95={dist['p95']:.4f}, max={dist['max']:.2f})")
    print(f"  {'transform':18s} {'quantum':>8s} {'classical':>10s}")
    print(f"  {'raw z-scored':18s} {got['raw_quantum']:8.3f} {got['raw_classical']:10.3f}")
    print(f"  {'rank-transformed':18s} {got['rank_quantum']:8.3f} {got['rank_classical']:10.3f}")

    checks = {k: abs(got[k] - EXPECTED[k]) < TOL for k in EXPECTED}
    for k, v in checks.items():
        print(f"  {'OK ' if v else 'MISMATCH'} {k}: got {got[k]:.3f}, expected {EXPECTED[k]:.3f}")
    conclusion_holds = (got["raw_classical"] < 0.1
                        and got["rank_classical"] > got["rank_quantum"])
    print(f"  conclusion (apparent win is a distribution artifact): "
          f"{'HOLDS' if conclusion_holds else 'FAILS'}")

    OUT.write_text(json.dumps({
        "target": TARGET, "alpha": ALPHA, "depth": DEPTH, "nq": NQ,
        "distribution": dist,
        "measured": got, "asserted_in_diagnosis": EXPECTED, "tolerance": TOL,
        "all_within_tolerance": all(checks.values()),
        "conclusion_holds": bool(conclusion_holds),
        "note": ("Regenerates the rank-transform control previously hand-inserted "
                 "into quantum_property_alignment_results.json; flagged by the "
                 "2026-11-28 independent audit as having no generating script."),
    }, indent=2), encoding="utf-8")
    print(f"wrote {OUT}")
    return 0 if all(checks.values()) and conclusion_holds else 1


if __name__ == "__main__":
    raise SystemExit(main())
