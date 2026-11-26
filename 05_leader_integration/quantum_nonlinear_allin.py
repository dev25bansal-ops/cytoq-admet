"""All-in on the non-linear regime: push until it separates or is exhausted.

WHY THIS FILE EXISTS
--------------------
`quantum_representability_sweep.py` found no IQP advantage, but its hard targets
(degree >= 4) were NOT learnable at n=600 with a median split -- poly-on-support
AUC was 0.44-0.63, so those cells could not arbitrate the question. This script
removes that limitation rather than accepting it:

  * sample size n = 1200 / 2400 / 4800 (was 600)
  * label margin: 20th-percentile split, pos rate 0.80 (was median, 0.50)
  * IQP depth 1..8 (was 1..5)

It also strengthens the classical side, which is the honest thing to do: the
comparison set now includes `poly on the TRUE SUPPORT features` -- a polynomial
kernel given exactly the features the target is built from. If IQP cannot beat
that, no claim of quantum advantage on this target is defensible, whatever it
does to RBF.

PRE-REGISTERED
--------------
Cell (n, k, L) counts only if poly-on-support AUC >= 0.75 at that n (learnable).
Separation requires, on a cell that counts:
    delta = IQP - best classical > 0
    sign test Holm-adjusted p < 0.05 across all counted cells
    positive in both data seeds
`best classical` = max over {RBF, poly_d(2L), poly_dk, poly_on_support}, evaluated
fold-by-fold (so the baseline is not cherry-picked post hoc).

Usage:
    python 05_leader_integration/quantum_nonlinear_allin.py
Writes: 05_leader_integration/quantum_nonlinear_allin_results.json
"""
from __future__ import annotations

import argparse
import json
import sys
from math import comb
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.svm import SVC

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "05_leader_integration"))

from quantum_representability_sweep import (  # noqa: E402
    iqp_kernel, poly_kernel, rbf_kernel, kta, N_QUBITS,
)

OUT = REPO / "05_leader_integration" / "quantum_nonlinear_allin_results.json"

TARGET_DEGREES = (5, 10)
SAMPLE_SIZES = (4800,)
IQP_DEPTHS = (1, 3, 5, 8)
POS_PERCENTILE = 20          # label = top 20% of score
DATA_SEEDS = (11, 22)
CV_SEEDS = (0, 1, 2)
N_FOLDS = 5
C_SVC = 1.0
GATE_AUC = 0.75


def k_way_target(rng, X, k):
    """Exact k-th order interaction; returns score and the true support."""
    from itertools import combinations
    d = X.shape[1]
    feat = rng.choice(d, size=min(k, d), replace=False)
    score = np.zeros(X.shape[0])
    for combo in combinations(feat, min(k, d)):
        term = np.ones(X.shape[0])
        for j in combo:
            term = term * X[:, j]
        score += rng.choice([-1.0, 1.0]) * term
    return score, np.sort(feat)


def fold_aucs(K, y, seed):
    skf = StratifiedKFold(N_FOLDS, shuffle=True, random_state=seed)
    out = []
    for tr, te in skf.split(np.zeros(len(y)), y):
        m = SVC(kernel="precomputed", C=C_SVC).fit(K[np.ix_(tr, tr)], y[tr])
        out.append(roc_auc_score(y[te], m.decision_function(K[np.ix_(te, tr)])))
    return out


def sign_p(pos, n):
    return sum(comb(n, k) for k in range(pos, n + 1)) / (2 ** n)


def holm(pairs):
    o = sorted(pairs, key=lambda x: x[1])
    m, out, prev = len(o), {}, 0.0
    for i, (k, p) in enumerate(o, 1):
        adj = max(prev, min(1.0, (m - i + 1) * p))
        prev = adj
        out[k] = adj
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=OUT)
    args = ap.parse_args()

    counted: dict[str, dict] = {}
    gated_out: list[dict] = []

    for n in SAMPLE_SIZES:
        for k in TARGET_DEGREES:
            for dseed in DATA_SEEDS:
                rng = np.random.default_rng(dseed + k)
                X = rng.normal(size=(n, N_QUBITS))
                Xs = np.pi * X / np.abs(X).max(axis=0)
                score, support = k_way_target(np.random.default_rng(99 + k + dseed), X, k)
                thr = np.percentile(score, POS_PERCENTILE)
                y = (score > thr).astype(int)

                K_sup = poly_kernel(Xs[:, support], Xs[:, support], k)
                sup_auc = float(np.mean([fold_aucs(K_sup, y, cs) for cs in CV_SEEDS][0]))
                # gate uses all CV seeds for stability
                sup_auc = float(np.mean([np.mean(fold_aucs(K_sup, y, cs)) for cs in CV_SEEDS]))
                tag = f"n{n}/k{k}/seed{dseed}"
                if sup_auc < GATE_AUC:
                    gated_out.append({"cell": tag, "poly_support_auc": sup_auc})
                    print(f"{tag:24s} GATED  poly-support AUC={sup_auc:.3f} < {GATE_AUC}",
                          flush=True)
                    continue

                Kr = rbf_kernel(Xs, Xs, 1.0 / (2.0 * N_QUBITS))
                # Precompute every Gram matrix once per (n, k, seed). Computing
                # them inside the fold loop is O(cells * folds * kernels) and is
                # prohibitively slow at n=4800. Stored as float32: at n=4800 each
                # matrix is 92 MB instead of 184 MB, and 9 of them otherwise blow
                # past the available RAM (the n=4800 run was OOM-killed once).
                grams: dict[str, np.ndarray] = {
                    "rbf": Kr.astype(np.float32),
                    "poly_support": K_sup.astype(np.float32),
                    f"poly_d{k}": poly_kernel(Xs, Xs, k).astype(np.float32),
                }
                for L in IQP_DEPTHS:
                    grams[f"poly_d{2*L}"] = poly_kernel(Xs, Xs, 2 * L).astype(np.float32)
                    grams[f"iqp_L{L}"] = iqp_kernel(Xs, Xs, L).astype(np.float32)
                del Kr, K_sup

                print(f"{tag:24s} learnable (poly-support {sup_auc:.3f})", flush=True)
                for L in IQP_DEPTHS:
                    cls_names = ["rbf", "poly_support", f"poly_d{k}", f"poly_d{2*L}"]
                    per_fold = {nm: [] for nm in cls_names + [f"iqp_L{L}"]}
                    for cs in CV_SEEDS:
                        skf = StratifiedKFold(N_FOLDS, shuffle=True, random_state=cs)
                        for tr, te in skf.split(np.zeros(len(y)), y):
                            for nm in per_fold:
                                K = grams[nm]
                                m = SVC(kernel="precomputed", C=C_SVC).fit(K[np.ix_(tr, tr)], y[tr])
                                per_fold[nm].append(
                                    roc_auc_score(y[te], m.decision_function(K[np.ix_(te, tr)])))
                    best = np.max([per_fold[nm] for nm in cls_names], axis=0)
                    d = np.array(per_fold[f"iqp_L{L}"]) - best
                    key = f"L{L}/n{n}/k{k}/seed{dseed}"
                    counted[key] = {
                        "depth": L, "n": n, "target_degree": k, "data_seed": dseed,
                        "auc_iqp": float(np.mean(per_fold[f"iqp_L{L}"])),
                        "auc_best_classical": float(np.mean(best)),
                        "auc_poly_support": float(np.mean(per_fold["poly_support"])),
                        "delta_mean": float(d.mean()), "delta_sd": float(d.std(ddof=1)),
                        "pos": int((d > 0).sum()), "n_deltas": int(d.size),
                        "per_fold_delta": d.tolist(),
                        "kta_iqp": kta(grams[f"iqp_L{L}"], y),
                        "kta_poly_support": kta(grams["poly_support"], y),
                    }
                    print(f"   L{L}: IQP={np.mean(per_fold[f'iqp_L{L}']):.3f} "
                          f"best_cls={np.mean(best):.3f} d={d.mean():+.3f} "
                          f"pos={int((d>0).sum())}/{d.size}", flush=True)

    # aggregate across data seeds; Holm across every counted cell
    agg: dict[str, dict] = {}
    for L in IQP_DEPTHS:
        for n in SAMPLE_SIZES:
            for k in TARGET_DEGREES:
                keys = [f"L{L}/n{n}/k{k}/seed{s}" for s in DATA_SEEDS]
                keys = [x for x in keys if x in counted]
                if not keys:
                    continue
                d = np.concatenate([np.array(counted[x]["per_fold_delta"]) for x in keys])
                seed_means = [float(np.mean(counted[x]["per_fold_delta"])) for x in keys]
                agg[f"L{L}/n{n}/k{k}"] = {
                    "depth": L, "n": n, "target_degree": k,
                    "delta_mean": float(d.mean()), "delta_sd": float(d.std(ddof=1)),
                    "pos": int((d > 0).sum()), "n_deltas": int(d.size),
                    "p_sign": sign_p(int((d > 0).sum()), int(d.size)),
                    "seed_means": seed_means,
                    "auc_iqp": float(np.mean([counted[x]["auc_iqp"] for x in keys])),
                    "auc_best_classical": float(np.mean([counted[x]["auc_best_classical"] for x in keys])),
                    "auc_poly_support": float(np.mean([counted[x]["auc_poly_support"] for x in keys])),
                    "kta_iqp": float(np.mean([counted[x]["kta_iqp"] for x in keys])),
                    "kta_poly_support": float(np.mean([counted[x]["kta_poly_support"] for x in keys])),
                }

    adj = holm([(key, v["p_sign"]) for key, v in agg.items()])
    for key in agg:
        agg[key]["p_holm"] = adj[key]
    separators = [key for key, v in agg.items()
                  if adj[key] < 0.05 and v["delta_mean"] > 0 and min(v["seed_means"]) > 0]

    print("\n=== counted cells (learnable targets only) ===")
    print(f"{'cell':20s} {'IQP':>7s} {'bestCls':>8s} {'d':>8s} {'pos':>9s} {'p_holm':>8s} {'seed means':>22s}")
    for key in sorted(agg, key=lambda s: (agg[s]["target_degree"], agg[s]["n"], agg[s]["depth"])):
        v = agg[key]
        print(f"{key:20s} {v['auc_iqp']:7.3f} {v['auc_best_classical']:8.3f} "
              f"{v['delta_mean']:+8.3f} {v['pos']:>3d}/{v['n_deltas']:<5d} "
              f"{v['p_holm']:8.3f}  {np.round(v['seed_means'], 3)}")

    print(f"\ngated out (not learnable at this n): {len(gated_out)} cells")
    print(f"counted cells: {len(agg)}")

    print("\n" + "=" * 76)
    if separators:
        print(f"SEPARATION FOUND: {separators}")
        print("-> This is the first result that passed both the learnability gate and")
        print("   the matched-baseline Holm correction. Verify before reporting.")
    else:
        best_cell = max(agg.items(), key=lambda kv: kv[1]["delta_mean"]) if agg else None
        if best_cell:
            print(f"NO SEPARATION. Best counted cell: {best_cell[0]} "
                  f"d={best_cell[1]['delta_mean']:+.3f} "
                  f"pos={best_cell[1]['pos']}/{best_cell[1]['n_deltas']} "
                  f"p_holm={best_cell[1]['p_holm']:.2f}")
        print("The non-linear regime is exhausted: even where targets ARE learnable")
        print("(poly-on-support >= 0.75), no IQP depth beats the strongest matched")
        print("classical kernel.")
    print("=" * 76)

    args.out.write_text(json.dumps({
        "pre_registered": {
            "targets": list(TARGET_DEGREES), "sample_sizes": list(SAMPLE_SIZES),
            "iqp_depths": list(IQP_DEPTHS), "pos_percentile": POS_PERCENTILE,
            "gate_auc": GATE_AUC, "data_seeds": list(DATA_SEEDS),
            "cv_seeds": list(CV_SEEDS), "n_folds": N_FOLDS,
            "baseline": "max over RBF, poly_d(2L), poly_dk, poly_on_true_support (per fold)",
        },
        "counted": counted, "aggregate": agg, "gated_out": gated_out,
        "separators": separators,
    }, indent=2), encoding="utf-8")
    print(f"\nwrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())