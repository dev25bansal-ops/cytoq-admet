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
FAIR = REPO / "05_leader_integration" / "fair_comparator_probe.json"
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

    # --- 1. no POSITIVE quantum effect exceeds seed noise -----------------
    print("\n1. Fair comparison: does any task show delta > +sd(delta)?")
    fair = json.loads(FAIR.read_text(encoding="utf-8"))
    offenders = []
    for task, d in fair.items():
        delta, sd = d["delta"], d["sd_delta"]
        # A benefit requires a POSITIVE delta larger than seed noise. A negative
        # delta larger than noise is a (small) regression, not an advantage.
        benefit = delta > sd
        if benefit:
            offenders.append(task)
        tag = "BENEFIT" if benefit else ("regression" if delta < -sd else "within noise")
        print(f"     {task:38s} d={delta:+.4f}  sd={sd:.4f}  {tag}")
    ok &= check(not offenders, "no quantum benefit exceeds seed noise",
                f"{len(offenders)} task(s) showed a real gain" if offenders
                else f"all {len(fair)} tasks: no gain above noise")
    # Note the one case where a regression exceeds noise -- must not be hidden.
    regressions = [t for t, d in fair.items() if d["delta"] < -d["sd_delta"]]
    if regressions:
        print(f"     NOTE: {len(regressions)} task(s) show a small regression "
              f"beyond noise: {', '.join(regressions)}")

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
        print("  - No quantum feature block shows a gain above seed noise.")
        print("  - QRC gain is matched by a random-width control.")
        print("  - Both defects are documented in FINAL_FINDINGS.md.")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())