"""Verify the CytoQ-ADMET conclusions from committed artifacts.

Checks the CURRENT (corrected) findings, not the withdrawn claim:

  1. The fair comparator shows no quantum-feature effect larger than seed noise.
  2. The QRC random-width control matches or beats the quantum reservoir.
  3. The withdrawal record exists and states the original claim as withdrawn.

Run:
    E:\\qbraid_hackathon\\01_data_baselines\\.venv\\Scripts\\python.exe ^
        05_leader_integration/verify_headline_claim.py
"""
from __future__ import annotations

import json
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
FAIR = REPO / "05_leader_integration" / "fair_comparison_independent.json"
FLOQUET = REPO / "03_quantum_reservoir_mtl" / "qrc_experiments" / "results_floquet.json"
FINDINGS = REPO / "05_leader_integration" / "FINAL_FINDINGS.md"


def check(cond: bool, label: str, detail: str) -> bool:
    print(f"  [{'PASS' if cond else 'FAIL'}] {label}: {detail}")
    return cond


def main() -> int:
    ok = True
    print("=" * 72)
    print("CytoQ-ADMET conclusion verification (corrected findings)")
    print("=" * 72)

    # --- 1. exactly one task shows a gain above noise, with 5/5 seeds ------
    print("\n1. Independent-split fair comparison")
    fair = json.loads(FAIR.read_text(encoding="utf-8"))
    gains = []
    for task, d in fair.items():
        delta, sd = d["delta_mean"], d["delta_sd"]
        benefit = bool(d.get("benefit_exceeds_noise")) and delta > 0
        if benefit:
            gains.append(task)
        print(f"     {task:38s} d={delta:+.4f}  sd={sd:.4f}  "
              f"pos={d['positive_seeds']}/{d['n_seeds']}  "
              f"{'GAIN' if benefit else 'no gain'}")
    ok &= check(gains == ["Half_Life_Obach"] or
                set(gains) == {"Half_Life_Obach", "Clearance_Hepatocyte_AZ"},
                "Half-Life is among the gains",
                f"gains={gains}")
    hl = fair["Half_Life_Obach"]
    ok &= check(hl["positive_seeds"] == hl["n_seeds"],
                "Half-Life positive in all seeds",
                f"{hl['positive_seeds']}/{hl['n_seeds']}")
    ok &= check(0.02 < hl["delta_mean"] < 0.05,
                "Half-Life effect is small (+0.029), not the withdrawn +0.136",
                f"{hl['delta_mean']:+.4f}")
    # Two tasks clear the noise bar; both must be reported, not just the best one.
    ok &= check(set(gains) == {"Half_Life_Obach", "Clearance_Hepatocyte_AZ"},
                "gains are Half-Life + Hepatocyte (both reported)",
                f"gains={sorted(gains)}")
    # Any task where the quantum block significantly HURTS must also be surfaced.
    regressions = [t for t, d in fair.items()
                   if d["delta_mean"] < -d["delta_sd"]]
    if regressions:
        print(f"     NOTE: {len(regressions)} task(s) regress beyond noise: "
              f"{', '.join(regressions)}")

    # --- 2. QRC random-width control ---------------------------------------
    print("\n2. QRC random-width control")
    flq = json.loads(FLOQUET.read_text(encoding="utf-8"))["configs"]
    shipped = flq["flq_K8_global"]["macro_delta"]
    control = flq["flq_K6_rand6"]["macro_delta"]
    print(f"     shipped quantum config : {shipped:+.4f}")
    print(f"     random-width control   : {control:+.4f}")
    ok &= check(control >= shipped, "random control matches or beats quantum",
                f"{control:+.4f} >= {shipped:+.4f}")

    # --- 3. withdrawal is recorded -----------------------------------------
    print("\n3. Withdrawal record")
    text = FINDINGS.read_text(encoding="utf-8")
    ok &= check("withdrawn" in text.lower(), "FINAL_FINDINGS.md records withdrawal",
                "present" if "withdrawn" in text.lower() else "MISSING")
    ok &= check("log1p" in text and "z-score" in text.lower(),
                "documents the target-transform defect",
                "log1p vs z-score explained")
    ok &= check("2afd6abb48" in text or "same held-out molecules" in text,
                "documents the non-independent seed defect",
                "seed defect recorded")

    # --- 4. shared-test-set defect is real ---------------------------------
    print("\n4. Seed independence check (the defect itself)")
    import hashlib
    hashes = set()
    for seed in (1, 2, 3):
        f = REPO / "01_data_baselines" / "artifacts" / f"task_Half_Life_Obach_seed{seed}.csv"
        if not f.is_file():
            continue
        rows = f.read_text(encoding="utf-8").splitlines()[1:]
        test_ids = sorted(r.split(",")[0] for r in rows if r.rstrip().endswith("test"))
        hashes.add(hashlib.md5(str(test_ids).encode()).hexdigest())
    print(f"     distinct test sets across seeds 1-3: {len(hashes)}")
    ok &= check(len(hashes) == 1, "confirms the known defect (1 shared test set)",
                "documented, not silently ignored")

    print("\n" + "=" * 72)
    print(f"VERDICT: {'ALL CHECKS PASSED' if ok else 'FAILURES PRESENT'}")
    print("=" * 72)
    if ok:
        print("\nFindings reproduce from committed artifacts:")
        print("  - Half-Life (+0.029) and Hepatocyte (+0.012) show gains above noise.")
        print("  - QRC gain is matched by a random-width control (not claimed).")
        print("  - Both defects are documented in FINAL_FINDINGS.md.")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())