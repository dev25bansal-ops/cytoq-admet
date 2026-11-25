"""Reproducible statistical-rigor checks for the CytoQ-ADMET submission.

Computes, from the EXISTING artifacts only (no re-training):

  (a) Holm-Bonferroni adjusted p-values across the 6 tasks, per ablation tier.
      Both the raw (pooled-seed, as shipped) p-values and a corrected
      molecule-level paired bootstrap p-value (seed-averaged predictions,
      n = number of DISTINCT test molecules) are reported.

  (b) Whether each task's delta exceeds the seed-to-seed standard deviation
      (delta / sd_seed, i.e. a signal-to-noise ratio across the 5 scaffold splits).

  (c) Minimum detectable effect (MDE) at the actual held-out sizes
      (n_test = 134-221 distinct molecules -- NOT the pooled 670-1105),
      for AUROC, AUPRC and Spearman, at alpha = 0.05, power = 0.80.

  (d) Supplementary probe results (per-molecule predictions dumped by
      `probe_seed_reproduction.py`) -- present only if that probe has been run.

Run with the project venv (numpy/scipy available):
    E:\\qbraid_hackathon\\01_data_baselines\\.venv\\Scripts\\python.exe ^
        05_leader_integration/run_rigor_checks.py
Writes: 05_leader_integration/rigor_report.json
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
from scipy import stats

REPO = Path(__file__).resolve().parents[1]
ABLATION = REPO / "03_quantum_reservoir_mtl" / "artifacts" / "ablation_results.json"
BASELINES = REPO / "01_data_baselines" / "artifacts" / "classical_baselines.json"
PROBE = Path(__file__).resolve().parent / "per_molecule_probe.json"
FAIR_COMPARATOR = Path(__file__).resolve().parent / "fair_comparator_probe.json"
OUT = Path(__file__).resolve().parent / "rigor_report.json"

CANONICAL_TASKS = [
    "CYP3A4_Substrate_CarbonMangels",
    "CYP2C9_Substrate_CarbonMangels",
    "CYP2D6_Substrate_CarbonMangels",
    "Half_Life_Obach",
    "Clearance_Hepatocyte_AZ",
    "Clearance_Microsome_AZ",
]
BASE_TIER = "classical_anchor"
TIERS = ["classical_qw_mtl", "classical_plus_qc_sqd", "classical_plus_qrc", "cytoq_mtl_full"]
ALPHA = 0.05
POWER = 0.80


# --------------------------------------------------------------------------- #
# (a) Holm-Bonferroni
# --------------------------------------------------------------------------- #
def holm_adjust(p_values: dict[str, float]) -> dict[str, dict]:
    """Holm-Bonferroni step-down adjustment.

    Order the m p-values ascending: p_(1) <= ... <= p_(m).
    Adjusted p_(k) = max_{j<=k} [ min(1, (m - j + 1) * p_(j)) ]  (monotone enforcing).
    Reject H_(k) while adjusted p_(k) <= alpha.
    """
    items = sorted(p_values.items(), key=lambda kv: kv[1])
    m = len(items)
    adjusted: list[tuple[str, float, float, int]] = []
    running_max = 0.0
    for rank, (name, p) in enumerate(items, start=1):
        factor = m - rank + 1
        raw_adj = min(1.0, factor * p)
        running_max = max(running_max, raw_adj)
        adjusted.append((name, p, running_max, factor))
    out: dict[str, dict] = {}
    for name, p, adj, factor in adjusted:
        out[name] = {
            "p_raw": float(p),
            "rank": int(factor),  # multiplier applied at this step
            "holm_factor": int(factor),
            "p_holm": float(adj),
            "reject_at_0.05": bool(adj <= ALPHA),
        }
    return out


def benjamini_hochberg(p_values: dict[str, float]) -> dict[str, float]:
    items = sorted(p_values.items(), key=lambda kv: kv[1])
    m = len(items)
    q = {}
    running_min = 1.0
    for rank in range(m, 0, -1):
        name, p = items[rank - 1]
        val = min(1.0, p * m / rank)
        running_min = min(running_min, val)
        q[name] = float(running_min)
    return q


# --------------------------------------------------------------------------- #
# (b) Seed-to-seed signal-to-noise
# --------------------------------------------------------------------------- #
def seed_std_checks(ablation: dict) -> dict:
    out: dict = {}
    seeds = [str(s) for s in ablation["seeds"]]
    for tier in TIERS:
        out[tier] = {}
        for task in CANONICAL_TASKS:
            base = ablation["ablation_tiers"][BASE_TIER]["tasks"][task]["per_seed"]
            cand = ablation["ablation_tiers"][tier]["tasks"][task]["per_seed"]
            deltas = np.array([cand[s] - base[s] for s in seeds], dtype=float)
            mean_delta = float(deltas.mean())
            sd_delta = float(deltas.std(ddof=1))
            sd_cand = float(ablation["ablation_tiers"][tier]["tasks"][task]["std"])
            sd_base = float(ablation["ablation_tiers"][BASE_TIER]["tasks"][task]["std"])
            # one-sample t over the 5 seed deltas (df = 4)
            if sd_delta > 0:
                t_stat = mean_delta / (sd_delta / math.sqrt(len(deltas)))
                p_t = float(2.0 * stats.t.sf(abs(t_stat), df=len(deltas) - 1))
            else:
                t_stat, p_t = float("inf") if mean_delta != 0 else 0.0, 0.0
            out[tier][task] = {
                "delta_mean": mean_delta,
                "delta_sd_across_seeds": sd_delta,
                "exceeds_seed_std": bool(abs(mean_delta) > sd_delta),
                "delta_over_seed_sd": float(mean_delta / sd_delta) if sd_delta > 0 else None,
                "seed_t_stat_df4": float(t_stat),
                "seed_t_p_two_sided": p_t,
                "n_seeds_with_positive_delta": int((deltas > 0).sum()),
                "per_seed_deltas": {s: float(d) for s, d in zip(seeds, deltas)},
                "tier_task_std": sd_cand,
                "base_task_std": sd_base,
            }
    return out


# --------------------------------------------------------------------------- #
# (c) Minimum detectable effect
# --------------------------------------------------------------------------- #
def _z(alpha: float = ALPHA, power: float = POWER) -> float:
    return float(stats.norm.ppf(1 - alpha / 2) + stats.norm.ppf(power))


def mde_for_n(n: int, n_pos: int | None = None) -> dict:
    """MDE at two-sided alpha, 80% power, for BOTH question shapes.

    (i)  SINGLE-COEFFICIENT MDE: detect a metric value != chance/0.
         AUROC (Hanley-McNeil at A=0.5), AUPRC (binomial vs prevalence), Spearman (Fisher z vs 0).
    (ii) DIFFERENCE MDE: detect that two models differ. Reported as an UNPAIRED-DIFFERENCE
         bound (sqrt(2) x single-coefficient SE). The paired-difference MDE is much smaller
         and is measured empirically in `corrected_molecule_bootstrap` via the probe; it is
         the number a paired design is actually entitled to.
    """
    z = _z()
    if n_pos is None:
        n_pos = n // 2
    n_neg = n - n_pos

    a = 0.5
    var_a = (a * (1 - a) * (1 + (n_pos - 1) * (1 - a) / (2 - a) + (n_neg - 1) * a / (1 + a))) / (
        n_pos * n_neg
    )
    mde_auroc_single = z * math.sqrt(var_a)

    pi = n_pos / n
    mde_auprc_single = z * math.sqrt(pi * (1 - pi) / max(1, n_pos))

    se_z = 1.0 / math.sqrt(max(1, n - 3))
    mde_spearman_single = math.tanh(z * se_z)

    return {
        "n": int(n),
        "n_pos": int(n_pos),
        "n_neg": int(n_neg),
        "prevalence": float(pi),
        "z_alpha_0.05_power_0.80": z,
        "mde_auroc_single_vs_chance": mde_auroc_single,
        "mde_auprc_single_vs_prevalence": mde_auprc_single,
        "mde_spearman_single_vs_zero": mde_spearman_single,
        "mde_auroc_difference_unpaired": mde_auroc_single * math.sqrt(2),
        "mde_spearman_difference_unpaired": math.tanh(z * se_z * math.sqrt(2)),
        "note": (
            "single-* = detect the metric value itself; *_difference_unpaired = detect a "
            "difference between two models assuming independent errors. A PAIRED design "
            "(same test molecules) has a smaller MDE; see corrected_molecule_bootstrap for "
            "the empirically achieved paired resolution."
        ),
    }


def mde_table(ablation: dict) -> dict:
    """Per-task MDE at the true distinct-test sizes.

    The `n_test` recorded in ablation_results.json is POOLED across seeds
    (5 x 134 = 670). Distinct molecules per test fold are n_test / 5.
    Positives per fold come from the task CSV `split == test` counts.
    """
    # observed per-seed test sizes and positive counts (computed from CSVs if available)
    csv_dir = REPO / "01_data_baselines" / "artifacts"
    out: dict = {"note": "MDE at DISTINCT held-out molecules per seed (not pooled)."}
    for task in CANONICAL_TASKS:
        pooled_n = int(
            ablation["paired_bootstrap_audit"][f"{TIERS[1]}_vs_{BASE_TIER}"]["tasks"][task]["n_test"]
        )
        n_distinct = pooled_n // 5
        spec = next(t for t in ablation["tasks"] if t["name"] == task)
        n_pos = None
        csv_path = csv_dir / f"task_{task}_seed1.csv"
        if spec["task_type"] == "binary" and csv_path.is_file():
            import csv as _csv

            with csv_path.open(newline="", encoding="utf-8") as fh:
                n_pos = sum(
                    1
                    for row in _csv.DictReader(fh)
                    if row["split"] == "test" and float(row["y"]) > 0.5
                )
        out[task] = {
            "metric": spec["metric"],
            "pooled_n_in_json": pooled_n,
            "distinct_n_per_seed": n_distinct,
            "n_pos_per_seed": n_pos,
            **mde_for_n(n_distinct, n_pos),
        }
    return out


# --------------------------------------------------------------------------- #
# (d) Corrected molecule-level bootstrap (from the probe, if present)
# --------------------------------------------------------------------------- #
def corrected_molecule_bootstrap(probe: dict, n_boot: int = 2000, seed: int = 42) -> dict | None:
    """Paired bootstrap over DISTINCT test molecules using seed-averaged predictions."""
    if not probe or "tiers" not in probe:
        return None
    rng = np.random.default_rng(seed)
    results: dict = {}
    seeds = [str(s) for s in probe["seeds"]]
    base = probe["tiers"].get(BASE_TIER)
    if base is None:
        return None
    for tier in ("classical_plus_qc_sqd", "classical_plus_qrc"):
        results[tier] = {}
        for task in base:
            y = np.asarray(base[task][seeds[0]]["y"], dtype=float)
            pa = np.mean([base[task][s]["pred"] for s in seeds], axis=0)
            pb = np.mean([probe["tiers"][tier][task][s]["pred"] for s in seeds], axis=0)
            n = y.size
            is_binary = _TASK_METRICS[task] in ("auroc", "auprc")
            min_unique = 2 if is_binary else 3
            observed = _metric_for(y, pb, probe, task) - _metric_for(y, pa, probe, task)
            deltas = []
            for _ in range(n_boot):
                idx = rng.integers(0, n, n)
                if len(np.unique(y[idx])) < min_unique:
                    continue
                deltas.append(_metric_for(y[idx], pb[idx], probe, task) - _metric_for(y[idx], pa[idx], probe, task))
            arr = np.asarray(deltas)
            deltas_sorted = np.sort(arr)
            ci_low, ci_high = np.percentile(arr, [2.5, 97.5])
            # two-sided bootstrap p: 2*min(frac<=0, frac>=0), floored at 1/n_boot
            p_two = min(1.0, 2.0 * min(float(np.mean(arr <= 0)), float(np.mean(arr >= 0))))
            p_two = max(p_two, 1.0 / n_boot)
            results[tier][task] = {
                "n_distinct_molecules": int(n),
                "observed_delta_seedavg": float(observed),
                "delta_mean": float(arr.mean()),
                "ci_95_low": float(ci_low),
                "ci_95_high": float(ci_high),
                "p_value_molecule_bootstrap": float(p_two),
                "n_boot": int(len(arr)),
                "paired_bootstrap_se": float(arr.std(ddof=1)),
                "mde_paired_difference_80pct_power": float(_z() * arr.std(ddof=1)),
                "significant_ci_excludes_zero": bool(ci_low > 0 or ci_high < 0),
            }
    return results


def _metric_for(y: np.ndarray, p: np.ndarray, probe: dict, task: str) -> float:
    # detect metric from the tier means: binary tasks were scored by AUROC/AUPRC
    metric = _TASK_METRICS[task]
    if metric == "spearman":
        r = stats.spearmanr(y, p).statistic
        return float(r) if np.isfinite(r) else 0.0
    from sklearn.metrics import average_precision_score, roc_auc_score

    if len(np.unique(y)) < 2:
        return 0.0
    return float(roc_auc_score(y, p) if metric == "auroc" else average_precision_score(y, p))


_TASK_METRICS = {
    "CYP3A4_Substrate_CarbonMangels": "auroc",
    "CYP2C9_Substrate_CarbonMangels": "auprc",
    "CYP2D6_Substrate_CarbonMangels": "auprc",
    "Half_Life_Obach": "spearman",
    "Clearance_Hepatocyte_AZ": "spearman",
    "Clearance_Microsome_AZ": "spearman",
}


# --------------------------------------------------------------------------- #
# Assembly
# --------------------------------------------------------------------------- #
def main() -> None:
    ablation = json.loads(ABLATION.read_text())
    baselines = json.loads(BASELINES.read_text()) if BASELINES.is_file() else None
    probe = json.loads(PROBE.read_text()) if PROBE.is_file() else None

    report: dict = {
        "generated_from": str(ABLATION),
        "method_notes": {
            "pooled_bootstrap_caveat": (
                "paired_bootstrap_audit n_test pools 5 seeds (5 x ~134 = 670). The 5 seeds share "
                "the SAME held-out molecules, so pooled resampling treats correlated replicates as "
                "independent points and yields CIs that are too narrow. Treat shipped p-values as "
                "optimistic; the corrected molecule-level bootstrap below is authoritative."
            ),
            "holm": "Holm-Bonferroni step-down across the 6 tasks within each tier (family = tier).",
        },
    }

    # (a) Holm on shipped (pooled) p-values
    report["holm_shipped_pooled"] = {}
    for tier in TIERS:
        pvals = {
            task: float(ablation["paired_bootstrap_audit"][f"{tier}_vs_{BASE_TIER}"]["tasks"][task]["p_value"])
            for task in CANONICAL_TASKS
        }
        report["holm_shipped_pooled"][tier] = {
            "holm": holm_adjust(pvals),
            "benjamini_hochberg_q": benjamini_hochberg(pvals),
        }

    # (a') Holm on the seed-level t-test (5 independent training runs; the statistically
    #      defensible family for "does this tier help on this task").
    seed_checks = seed_std_checks(ablation)
    report["seed_to_seed"] = seed_checks
    report["holm_seed_ttest"] = {}
    for tier in TIERS:
        pvals = {task: seed_checks[tier][task]["seed_t_p_two_sided"] for task in CANONICAL_TASKS}
        report["holm_seed_ttest"][tier] = {
            "holm": holm_adjust(pvals),
            "benjamini_hochberg_q": benjamini_hochberg(pvals),
        }

    # (a'') Holm on the corrected molecule-level bootstrap, if the probe exists
    corrected = corrected_molecule_bootstrap(probe) if probe else None
    report["corrected_molecule_bootstrap"] = corrected
    if corrected:
        report["holm_corrected_molecule"] = {}
        for tier in corrected:
            pvals = {task: v["p_value_molecule_bootstrap"] for task, v in corrected[tier].items()}
            report["holm_corrected_molecule"][tier] = {
                "holm": holm_adjust(pvals),
                "benjamini_hochberg_q": benjamini_hochberg(pvals),
            }

    # (b) seed std table is already in report["seed_to_seed"]

    # (c) MDE
    report["mde"] = mde_table(ablation)

    # (c') Shipped macro "CI" semantics: it is the mean of per-task CI bounds, not a CI
    #      of the macro delta. Record the defect and compute a proper across-task interval.
    macro_audit = {}
    for tier in TIERS:
        key = f"{tier}_vs_{BASE_TIER}"
        audit = ablation["paired_bootstrap_audit"][key]
        shipped = audit["macro_ci_95_mean_bounds"]
        task_cis = [(audit["tasks"][t]["ci_95_low"], audit["tasks"][t]["ci_95_high"]) for t in CANONICAL_TASKS]
        deltas = np.array([audit["tasks"][t]["delta_mean"] for t in CANONICAL_TASKS])
        # proper across-task interval: t-based on the 6 task deltas (df=5). This captures
        # between-task heterogeneity, which is the dominant source of macro uncertainty.
        se = float(deltas.std(ddof=1) / math.sqrt(len(deltas)))
        tcrit = float(stats.t.ppf(0.975, df=len(deltas) - 1))
        macro_audit[tier] = {
            "shipped_macro_ci_bounds": shipped,
            "diagnosis": (
                "mean of per-task CI bounds (evaluate_ablations.py lines 845-846), NOT a "
                "bootstrap distribution of the macro statistic; understates between-task "
                "heterogeneity."
            ),
            "mean_of_low_bounds": float(np.mean([c[0] for c in task_cis])),
            "mean_of_high_bounds": float(np.mean([c[1] for c in task_cis])),
            "across_task_t_ci_95": [float(deltas.mean() - tcrit * se), float(deltas.mean() + tcrit * se)],
            "across_task_mean_delta": float(deltas.mean()),
            "across_task_sd": float(deltas.std(ddof=1)),
            "spans_zero_across_task": bool(deltas.mean() - tcrit * se <= 0 <= deltas.mean() + tcrit * se),
        }
    report["macro_ci_audit"] = macro_audit

    # (d) comparator audit: does the anchor match the project's own classical baseline?
    if baselines:
        cmp_rows = {}
        for task in CANONICAL_TASKS:
            b = baselines["tasks"][task]
            best_model = max(b["models"].items(), key=lambda kv: kv[1].get("full_test_mean", -1))
            anchor_mean = ablation["ablation_tiers"][BASE_TIER]["tasks"][task]["mean"]
            cmp_rows[task] = {
                "metric": b["metric"],
                "ablation_anchor_mean": anchor_mean,
                "project_baseline_best_model": best_model[0],
                "project_baseline_best_mean": best_model[1]["full_test_mean"],
                "gap_baseline_minus_anchor": float(best_model[1]["full_test_mean"] - anchor_mean),
                "baseline_uses_log1p": bool(baselines["metadata"].get("log1p_regression", False)),
            }
        report["comparator_audit"] = cmp_rows

    # (e) Fair-comparator probe: does the QC/SQD gain survive a properly-tuned log1p anchor?
    if FAIR_COMPARATOR.is_file():
        fair = json.loads(FAIR_COMPARATOR.read_text())
        report["fair_comparator_probe"] = {
            "protocol": (
                "Same LightGBM (300 trees / 31 leaves), log1p targets for regression, "
                "StandardScaler on QC features, zero-filled by qc_mask; classical-only vs "
                "classical + QC/SQD, 5 seeds, same scaffold splits."
            ),
            "per_task": fair,
            "note": (
                "If the QC/SQD delta here is near zero, the ablation's Half-Life gain is a "
                "property of its z-scored anchor, not of the quantum features."
            ),
        }

    # verdict summary
    verdict = {}
    for tier in TIERS:
        holm_shipped = report["holm_shipped_pooled"][tier]["holm"]
        holm_seed = report["holm_seed_ttest"][tier]["holm"]
        row = {
            "tasks_significant_shipped_pooled_holm": [t for t, v in holm_shipped.items() if v["reject_at_0.05"]],
            "tasks_significant_seed_ttest_holm": [t for t, v in holm_seed.items() if v["reject_at_0.05"]],
        }
        if corrected:
            holm_corr = report["holm_corrected_molecule"].get(tier, {}).get("holm", {})
            row["tasks_significant_corrected_molecule_holm"] = [
                t for t, v in holm_corr.items() if v["reject_at_0.05"]
            ]
        verdict[tier] = row
    report["verdict"] = verdict

    OUT.write_text(json.dumps(report, indent=2))
    print(f"wrote {OUT}")

    # console digest
    print("\n=== Holm (shipped pooled p) ===")
    for tier in TIERS:
        sig = [f"{t}={v['p_holm']:.4f}" for t, v in report["holm_shipped_pooled"][tier]["holm"].items() if v["reject_at_0.05"]]
        print(f"  {tier}: {sig if sig else 'NONE survive'}")
    print("\n=== Holm (seed-level t-test, 5 independent runs) ===")
    for tier in TIERS:
        sig = [f"{t}={v['p_holm']:.4f}" for t, v in report["holm_seed_ttest"][tier]["holm"].items() if v["reject_at_0.05"]]
        print(f"  {tier}: {sig if sig else 'NONE survive'}")
    if corrected:
        print("\n=== Holm (corrected molecule-level bootstrap) ===")
        for tier in corrected:
            sig = [f"{t}={v['p_holm']:.4f}" for t, v in report["holm_corrected_molecule"][tier]["holm"].items() if v["reject_at_0.05"]]
            print(f"  {tier}: {sig if sig else 'NONE survive'}")
    print("\n=== MDE at true held-out n ===")
    for task, m in report["mde"].items():
        if task == "note":
            continue
        print(
            f"  {task[:28]:28s} {m['metric']:8s} n={m['distinct_n_per_seed']:4d} "
            f"auroc_single={m['mde_auroc_single_vs_chance']:.3f} "
            f"auroc_diff={m['mde_auroc_difference_unpaired']:.3f} "
            f"spearman_single={m['mde_spearman_single_vs_zero']:.3f} "
            f"spearman_diff={m['mde_spearman_difference_unpaired']:.3f}"
        )
    print("\n=== Macro CI audit (shipped bounds are mean-of-per-task-bounds) ===")
    for tier, m in report["macro_ci_audit"].items():
        print(
            f"  {tier:24s} shipped={['%.4f' % v for v in m['shipped_macro_ci_bounds']]} "
            f"across_task_t95={['%.4f' % v for v in m['across_task_t_ci_95']]} "
            f"spans_zero={m['spans_zero_across_task']}"
        )


if __name__ == "__main__":
    main()