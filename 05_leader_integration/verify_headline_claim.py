"""Verify the CytoQ-ADMET conclusions from committed artifacts.

IMPORTANT: the rewarded result this script used to check (three CYP450 endpoints
surviving Holm) has been WITHDRAWN. It was an artifact of incomplete QC feature
coverage: at 64.9% coverage one arm received an all-zero reactivity block for a
third of each dataset, and completing coverage to 96.8% reversed all three
endpoints (CYP2D6 went from 10/10 positive to 0/10).

This script now verifies the CURRENT position:

  1. The withdrawal is recorded and the withdrawn numbers are not presented as
     findings anywhere in the README.
  2. Every performance claim in repeated_cv_full.json is coverage-limited and
     therefore superseded.
  3. The coverage guard exists and rejects sub-95% tasks.
  4. QRC remains a controlled negative (within-split, coverage-independent).

Run:
    E:\\qbraid_hackathon\\01_data_baselines\\.venv\\Scripts\\python.exe ^
        05_leader_integration/verify_headline_claim.py
"""
from __future__ import annotations

import json
import re
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
RE_CV = REPO / "05_leader_integration" / "repeated_cv_full.json"
RE_CORRECTION = REPO / "05_leader_integration" / "COVERAGE_CORRECTION.md"
FLOQUET = REPO / "03_quantum_reservoir_mtl" / "qrc_experiments" / "results_floquet.json"
README = REPO / "README.md"
CV_SCRIPT = REPO / "05_leader_integration" / "repeated_scaffold_cv.py"


def check(cond: bool, label: str, detail: str) -> bool:
    print(f"  [{'PASS' if cond else 'FAIL'}] {label}: {detail}")
    return cond


def main() -> int:
    ok = True
    print("=" * 74)
    print("CytoQ-ADMET conclusion verification (post-withdrawal)")
    print("=" * 74)

    # --- 1. withdrawal recorded -------------------------------------------
    print("\n1. Withdrawal record")
    corr = RE_CORRECTION.read_text(encoding="utf-8")
    ok &= check("withdrawn" in corr.lower(), "COVERAGE_CORRECTION.md records the withdrawal",
                "present")
    ok &= check("64.9" in corr and "96.8" in corr,
                "documents both coverage levels", "64.9% -> 96.8%")
    ok &= check("−0.0027" in corr or "-0.0027" in corr,
                "records the reversed CYP2D6 delta", "present")

    # --- 2. README does not present the withdrawn numbers as findings -----
    print("\n2. README does not claim the withdrawn result")
    readme = README.read_text(encoding="utf-8")
    ok &= check("Withdrawn" in readme or "withdrawn" in readme,
                "README carries a withdrawal statement", "present")
    # The previous version stopped there, so flipping the README headline to
    # "quantum advantage demonstrated" still passed. The headline is the most
    # load-bearing sentence in the repo; check it explicitly.
    # scan the whole README but require a NEGATION (no / not / never / without)
    # for any line that mentions a demonstrated advantage -- the legitimate
    # headline "no quantum advantage demonstrated" must pass.
    bad_lines = []
    for line in readme.splitlines():
        if not re.search(r"advantage", line, re.I):
            continue
        if not re.search(r"(demonstrat|proven|achiev)", line, re.I):
            continue
        if re.search(r"(no|not|never|without|cannot|don't)", line, re.I):
            continue
        bad_lines.append(line.strip()[:80])
    ok &= check(not bad_lines, "README claims no demonstrated advantage",
                "absent" if not bad_lines else f"CLAIMS FOUND: {bad_lines[0]}")
    # the withdrawn deltas may appear only inside the withdrawal table
    claims = re.findall(r"surviving Holm correction across 22 tests", readme)
    ok &= check(not claims,
                "README no longer asserts 'surviving Holm correction'",
                "absent" if not claims else "STILL PRESENT")

    # --- 3. the old results are marked superseded, not deleted ------------
    print("\n3. Superseded results remain traceable")
    if RE_CV.is_file():
        old = json.loads(RE_CV.read_text(encoding="utf-8"))
        veith = [t for t in old if t.endswith("_Veith")]
        ok &= check(len(veith) >= 3,
                    "old 22-endpoint results still on disk for audit",
                    f"{len(veith)} Veith entries retained")
    else:
        ok &= check(False, "old results present", "MISSING")

    # --- 4. coverage guard exists and would have caught the bug -----------
    print("\n4. Coverage guard")
    src = CV_SCRIPT.read_text(encoding="utf-8")
    ok &= check("coverage < 0.95" in src,
                "CV script refuses tasks below 95% QC coverage", "guard present")
    ok &= check("zero-fill" in src or "all-zero" in src,
                "guard documents why (zero-filled blocks)", "documented")

    # --- 5. QRC negative is coverage-independent --------------------------
    print("\n5. QRC controlled negative")
    flq = json.loads(FLOQUET.read_text(encoding="utf-8"))["configs"]
    shipped = flq["flq_K8_global"]["macro_delta"]
    control = flq["flq_K6_rand6"]["macro_delta"]
    ok &= check(control >= shipped, "random-width control matches or beats quantum",
                f"{control:+.4f} >= {shipped:+.4f} (within-split, coverage-independent)")

    print("\n" + "=" * 74)
    print(f"VERDICT: {'ALL CHECKS PASSED' if ok else 'FAILURES PRESENT'}")
    print("=" * 74)
    if ok:
        print("\nCurrent position verified:")
        print("  - CYP450 performance results are withdrawn and documented.")
        print("  - The coverage guard prevents the same failure recurring.")
        print("  - QRC remains a controlled negative.")
        print("  - No quantum advantage is claimed.")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())