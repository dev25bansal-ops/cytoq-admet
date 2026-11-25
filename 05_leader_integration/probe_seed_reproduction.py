"""Supplementary probe: reproduce the ablation pipeline and dump per-molecule test predictions.

Why this exists (statistical validity audit):
  `ablation_results.json` computes its paired bootstrap by CONCATENATING the 5 seeds'
  test predictions (n_test = 670 = 5 x 134 for Half-Life). The 5 seeds share the same
  134 test molecules, so the pooled bootstrap treats 5 correlated replicates as 670
  independent points and reports CIs that are too narrow. This probe re-runs the tiers,
  saves per-molecule predictions for every seed, and lets the audit recompute:
    * per-seed deltas (reproducibility across training runs), and
    * a molecule-level paired bootstrap on seed-averaged predictions (generalization).

Run with C:\\Python314\\python.exe (needs torch), from the repo root:
    C:\\Python314\\python.exe 05_leader_integration/probe_seed_reproduction.py
Writes: 05_leader_integration/per_molecule_probe.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "03_quantum_reservoir_mtl"))

from multitask_head.cytoq_mtl import CANONICAL_TASKS, CytoQAnchoredMTL  # noqa: E402
from multitask_head.evaluate_ablations import load_real_multitask_dataset  # noqa: E402

OUT = Path(__file__).resolve().parent / "per_molecule_probe.json"
SEEDS = (1, 2, 3, 4, 5)
TIERS = ("classical_anchor", "classical_plus_qc_sqd", "classical_plus_qrc")


def score(spec, y: np.ndarray, p: np.ndarray) -> float:
    if spec.metric == "spearman":
        return float(spearmanr(y, p).statistic)
    from sklearn.metrics import average_precision_score, roc_auc_score

    return float(roc_auc_score(y, p) if spec.metric == "auroc" else average_precision_score(y, p))


def main() -> None:
    reported = json.loads(
        (REPO / "03_quantum_reservoir_mtl" / "artifacts" / "ablation_results.json").read_text()
    )
    result: dict = {"seeds": list(SEEDS), "tiers": {}, "reported": {}, "per_seed_check": {}}

    anchor_bundles: dict = {}
    for tier in TIERS:
        result["tiers"][tier] = {}
    preds: dict = {tier: {} for tier in TIERS}

    for seed in SEEDS:
        ds = load_real_multitask_dataset(REPO, seeds=(seed,))
        splits = ds.splits_by_seed[seed]
        targets = ds.targets_by_seed[seed]
        for tier in TIERS:
            model = CytoQAnchoredMTL(tier=tier, tasks=CANONICAL_TASKS, seed=1000 + seed)
            model.fit(
                ds.features,
                targets,
                train_mask=splits == "train",
                valid_mask=splits == "valid",
                precomputed_anchor=anchor_bundles.get(seed),
            )
            if seed not in anchor_bundles:
                anchor_bundles[seed] = model.get_anchor_bundle()
            p_all = model.predict(ds.features)
            preds[tier][seed] = {}
            for t_idx, spec in enumerate(CANONICAL_TASKS):
                m = (splits[:, t_idx] == "test") & np.isfinite(targets[:, t_idx])
                y = targets[m, t_idx]
                p = p_all[m, t_idx]
                s = score(spec, y, p)
                rep = reported["ablation_tiers"][tier]["tasks"][spec.name]["per_seed"][str(seed)]
                result["per_seed_check"].setdefault(tier, {}).setdefault(spec.name, {})[str(seed)] = {
                    "probe": s,
                    "reported": rep,
                    "abs_diff": abs(s - rep),
                }
                preds[tier][seed][spec.name] = {
                    "score": s,
                    "mol_ids": ds.mol_ids[m].tolist(),
                    "y": y.tolist(),
                    "pred": p.tolist(),
                }
        print(f"seed {seed} done", flush=True)

    # Keep only what the audit needs per-molecule: Half-Life + the two clearance tasks.
    keep_tasks = {"Half_Life_Obach", "Clearance_Hepatocyte_AZ", "Clearance_Microsome_AZ"}
    for tier in TIERS:
        result["tiers"][tier] = {
            t: {str(s): preds[tier][s][t] for s in SEEDS} for t in keep_tasks
        }

    # Concentration analysis at molecule level: seed-averaged predictions.
    conc: dict = {}
    for tier in ("classical_plus_qc_sqd", "classical_plus_qrc"):
        conc[tier] = {}
        for task in ("Half_Life_Obach",):
            a = preds["classical_anchor"]
            b = preds[tier]
            y = np.asarray(a[SEEDS[0]][task]["y"], dtype=float)
            mol_ids = a[SEEDS[0]][task]["mol_ids"]
            # sanity: identical molecule order across seeds
            for s in SEEDS[1:]:
                assert a[s][task]["mol_ids"] == mol_ids, "test molecule order changed across seeds"
            pa = np.mean([a[s][task]["pred"] for s in SEEDS], axis=0)
            pb = np.mean([b[s][task]["pred"] for s in SEEDS], axis=0)
            n = y.size
            full_delta = float(spearmanr(y, pb).statistic - spearmanr(y, pa).statistic)
            loo = np.empty(n)
            for i in range(n):
                keep = np.ones(n, dtype=bool)
                keep[i] = False
                loo[i] = spearmanr(y[keep], pb[keep]).statistic - spearmanr(y[keep], pa[keep]).statistic
            pred_change = np.abs(pb - pa)
            order = np.argsort(-pred_change)
            trimmed = {}
            for k in (1, 2, 5, 10, 20):
                keep = np.ones(n, dtype=bool)
                keep[order[:k]] = False
                trimmed[str(k)] = float(
                    spearmanr(y[keep], pb[keep]).statistic - spearmanr(y[keep], pa[keep]).statistic
                )
            conc[tier][task] = {
                "n_molecules": int(n),
                "seed_averaged_delta": full_delta,
                "loo_delta_min": float(loo.min()),
                "loo_delta_max": float(loo.max()),
                "loo_delta_std": float(loo.std()),
                "n_molecules_whose_removal_kills_half_the_delta": int(
                    np.sum(full_delta - loo > full_delta / 2)
                ),
                "delta_after_dropping_top_k_pred_changes": trimmed,
                "pred_change_top10_share": float(
                    np.sort(pred_change)[::-1][:10].sum() / max(1e-12, pred_change.sum())
                ),
            }
    result["concentration"] = conc

    OUT.write_text(json.dumps(result, indent=1))
    worst = max(
        (v["abs_diff"] for tier in result["per_seed_check"].values() for task in tier.values() for v in task.values()),
        default=0.0,
    )
    print(f"wrote {OUT}  (max |probe - reported| per-seed score = {worst:.2e})")


if __name__ == "__main__":
    main()