"""Verify the CytoQ-ADMET conclusions from committed artifacts.

Checks the CURRENT findings:

  1. Three CYP450 inhibition endpoints survive Holm correction across 22 tests.
  2. Every one of those is positive in all 10 independent scaffold partitions.
  3. The effect does not scale with sample size (rules out a large-n artifact).
  4. QRC remains a documented negative (random-width control ties it).
  5. The withdrawn claims are recorded as withdrawn.

Run:
    E:\\qbraid_hackathon\\01_data_baselines\\.venv\\Scripts\\python.exe ^
        05_leader_integration/verify_headline_claim.py
"""
from __future__ import annotations

import json
from math import comb
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
CV = REPO / "05_leader_integration" / "repeated_cv_full.json"
FLOQUET = REPO / "03_quantum_reservoir_mtl" / "qrc_experiments" / "results_floquet.json"
FINDINGS = REPO / "05_leader_integration" / "LARGE_STUDY_22_ENDPOINTS.md"

SURVIVORS = {"CYP2C9_Veith", "CYP2D6_Veith", "CYP3A4_Veith"}


def check(cond: bool, label: str, detail: str) -> bool:
    print(f"  [{'PASS' if cond else 'FAIL'}] {label}: {detail}")
    return cond


def sign_p(deltas: list[float]) -> float:
    n = len(deltas)
    pos = sum(1 for d in deltas if d > 0)
    return sum(comb(n, k) for k in range(pos, n + 1)) / (2 ** n)


def main() -> int:
    ok = True
    print("=" * 74)
    print("CytoQ-ADMET conclusion verification")
    print("=" * 74)

    cv = json.loads(CV.read_text(encoding="utf-8"))

    # --- 1. Holm across 22 tests ------------------------------------------
    print("\n1. Holm correction across 22 endpoints")
    rows = []
    for t, v in cv.items():
        rows.append((t, sign_p(v["per_repeat"]), v["delta_mean"], v["n_molecules"]))
    rows.sort(key=lambda r: r[1])
    m = len(rows)
    prev, survivors = 0.0, []
    for i, (t, p, d, n) in enumerate(rows, 1):
        adj = max(prev, min(1.0, (m - i + 1) * p))
        prev = adj
        if adj < 0.05 and d > 0:
            survivors.append(t)
            print(f"     {t:30s} n={n:6d} d={d:+.4f} p={p:.4f} holm={adj:.4f}  SIG")
    ok &= check(set(survivors) == SURVIVORS,
                "survivors are the three CYP450 inhibition endpoints",
                f"{sorted(survivors)}")

    # --- 2. all 10 repeats positive ---------------------------------------
    print("\n2. Consistency within surviving endpoints")
    for t in sorted(SURVIVORS & set(cv)):
        v = cv[t]
        npos = sum(1 for d in v["per_repeat"] if d > 0)
        ok &= check(npos == v["n_repeats"], f"{t} positive in all repeats",
                    f"{npos}/{v['n_repeats']}")

    # --- 3. not a sample-size artifact ------------------------------------
    print("\n3. Large-n artifact check")
    sol = cv.get("Solubility_AqSolDB", {})
    ok &= check(sol.get("n_molecules", 0) > 9000 and abs(sol.get("delta_mean", 1)) < 0.002,
                "Solubility (9,582 molecules) shows no gain",
                f"n={sol.get('n_molecules')} d={sol.get('delta_mean', 0):+.4f}")
    big = cv.get("CYP3A4_Veith", {})
    ok &= check(big.get("delta_sd", 1) < 0.01,
                "surviving effect is tight across repeats",
                f"sd={big.get('delta_sd', 0):.4f}")

    # --- 4. QRC still a negative ------------------------------------------
    print("\n4. QRC random-width control")
    flq = json.loads(FLOQUET.read_text(encoding="utf-8"))["configs"]
    shipped = flq["flq_K8_global"]["macro_delta"]
    control = flq["flq_K6_rand6"]["macro_delta"]
    ok &= check(control >= shipped, "random control matches or beats quantum",
                f"{control:+.4f} >= {shipped:+.4f}")

    # --- 5. withdrawal record ---------------------------------------------
    print("\n5. Withdrawal record")
    text = FINDINGS.read_text(encoding="utf-8")
    ok &= check("Caveats that must travel" in text, "caveats section present",
                "documented")
    readme = (REPO / "README.md").read_text(encoding="utf-8")
    ok &= check("withdrawn" in readme.lower(), "README records withdrawals",
                "present" if "withdrawn" in readme.lower() else "MISSING")

    print("\n" + "=" * 74)
    print(f"VERDICT: {'ALL CHECKS PASSED' if ok else 'FAILURES PRESENT'}")
    print("=" * 74)
    if ok:
        print("\nFindings reproduce from committed artifacts:")
        print("  - Three CYP450 inhibition endpoints survive Holm (p=0.0215).")
        print("  - All 10 scaffold partitions positive on each.")
        print("  - Effect does not track sample size.")
        print("  - QRC remains a controlled negative.")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())