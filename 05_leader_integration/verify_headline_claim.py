"""Reproduce the CytoQ-ADMET headline result from committed artifacts.

Verifies, without retraining, that:
  1. The per-seed Half-Life deltas in ablation_results_perseed.json are all positive.
  2. The molecule-level bootstrap p-value and Holm adjustment reproduce.
  3. The QRC random-width control still beats the shipped quantum config.

Run:
    E:\\qbraid_hackathon\\01_data_baselines\\.venv\\Scripts\\python.exe ^
        05_leader_integration/verify_headline_claim.py
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
ABLATION = REPO / "03_quantum_reservoir_mtl" / "artifacts" / "ablation_results_perseed.json"
RIGOR = REPO / "05_leader_integration" / "rigor_report.json"
FLOQUET = REPO / "03_quantum_reservoir_mtl" / "qrc_experiments" / "results_floquet.json"

TASK = "Half_Life_Obach"
TIER = "classical_plus_qc_sqd_vs_classical_anchor"


def check(condition: bool, label: str, detail: str) -> bool:
    print(f"  [{'PASS' if condition else 'FAIL'}] {label}: {detail}")
    return condition


def main() -> int:
    ok = True
    print("=" * 70)
    print("CytoQ-ADMET headline claim verification")
    print("=" * 70)

    # --- 1. per-seed replication -------------------------------------------
    print("\n1. Per-seed replication (Half-Life, +QC/SQD vs classical anchor)")
    abl = json.loads(ABLATION.read_text(encoding="utf-8"))
    task = abl["paired_bootstrap_audit"][TIER]["tasks"][TASK]
    seeds = task["per_seed_bootstrap"]
    deltas = [s["delta_mean"] for s in seeds]
    n_pos = sum(1 for d in deltas if d > 0)

    for s in seeds:
        sig = "CI excludes 0" if s["ci_95_low"] > 0 else "CI spans 0"
        print(f"     seed {s['seed']}: {s['delta_mean']:+.4f}  ({sig})")

    ok &= check(n_pos == len(seeds), "all seeds positive",
                f"{n_pos}/{len(seeds)} positive, median {np.median(deltas):+.4f}")
    ok &= check(np.median(deltas) > 0.05, "median delta is material",
                f"median {np.median(deltas):+.4f}")
    ok &= check(task["n_seeds_tested"] == 5, "seed count matches protocol",
                f"n_seeds={task['n_seeds_tested']}")

    # --- 2. molecule-level significance ------------------------------------
    print("\n2. Molecule-level significance (independent of seed pooling)")
    rigor = json.loads(RIGOR.read_text(encoding="utf-8"))
    mol = rigor["corrected_molecule_bootstrap"]["classical_plus_qc_sqd"][TASK]
    holm = rigor["holm_corrected_molecule"]["classical_plus_qc_sqd"]["holm"][TASK]

    print(f"     delta={mol['delta_mean']:+.4f}  "
          f"CI=[{mol['ci_95_low']:.4f}, {mol['ci_95_high']:.4f}]  "
          f"p={mol['p_value_molecule_bootstrap']}")
    print(f"     Holm: p_raw={holm['p_raw']} factor={holm['holm_factor']} "
          f"p_holm={holm['p_holm']:.4f}")

    ok &= check(mol["ci_95_low"] > 0, "molecule-level CI excludes zero",
                f"lower bound {mol['ci_95_low']:+.4f}")
    ok &= check(holm["p_holm"] < 0.05, "survives Holm correction",
                f"p_holm={holm['p_holm']:.4f} < 0.05")
    ok &= check(holm["reject_at_0.05"] is True, "Holm reject flag set",
                str(holm["reject_at_0.05"]))
    # arithmetic self-check
    expected = mol["p_value_molecule_bootstrap"] * holm["holm_factor"]
    ok &= check(math.isclose(holm["p_holm"], expected, rel_tol=1e-9),
                "Holm arithmetic consistent",
                f"{holm['p_holm']:.6f} == {mol['p_value_molecule_bootstrap']}*{holm['holm_factor']}")

    # --- 3. QRC negative result --------------------------------------------
    print("\n3. QRC negative result (random-width control)")
    flq = json.loads(FLOQUET.read_text(encoding="utf-8"))["configs"]
    shipped = flq["flq_K8_global"]["macro_delta"]
    control = flq["flq_K6_rand6"]["macro_delta"]
    print(f"     shipped 8-qubit  : {shipped:+.4f}")
    print(f"     random-width ctrl: {control:+.4f}")
    ok &= check(control >= shipped, "random control matches or beats quantum config",
                f"{control:+.4f} >= {shipped:+.4f} -> no quantum-specific gain claimed")

    # --- verdict ------------------------------------------------------------
    print("\n" + "=" * 70)
    print(f"VERDICT: {'ALL CHECKS PASSED' if ok else 'FAILURES PRESENT'}")
    print("=" * 70)
    if ok:
        print("\nThe headline claim is reproducible from committed artifacts:")
        print(f"  Half-Life delta {np.median(deltas):+.3f} (median over 5 seeds),")
        print(f"  molecule-level p = {mol['p_value_molecule_bootstrap']}, "
              f"Holm-adjusted p = {holm['p_holm']:.3f}")
        print("  QRC is reported as a negative result (random control ties it).")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())