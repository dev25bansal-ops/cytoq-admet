"""Recompute headline counts from artifacts and check every doc that cites them.

WHY THIS FILE EXISTS
--------------------
Three separate documents drifted from the artifacts during this project:

  * the deck said "153 cells" when the artifacts held 315
  * the verdict doc said "> 400 cells"
  * the deck's QRC paragraph cited "+0.068, Holm p=0.042", a figure present in
    no artifact, when the measured values were +0.100 / +0.097

Each was caught by hand, one at a time, late. This script makes the check
mechanical: it recomputes the counts from the committed JSON and asserts that
every document quoting them agrees. Run it before submitting, and in CI if the
repo ever grows one.

Usage:
    python 05_leader_integration/check_doc_claims.py
Exit 0 iff every checked claim matches its artifact.
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]

# Docs contain unicode minus signs and em dashes; the Windows console defaults to
# cp1252 and crashes mid-report, hiding the findings.
try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass
L = REPO / "05_leader_integration"

# artifact -> key path holding a dict of cells
CELL_SOURCES = {
    "H1 low-data": (L / "quantum_pursuit_results.json", ("H1", "cells")),
    "pursuit2": (L / "quantum_pursuit2_results.json", ("cells",)),
    "kernel": (L / "quantum_kernel_results.json", ("cells",)),
    "representability": (L / "quantum_representability_results.json", ("aggregate",)),
    "all-in": (L / "quantum_nonlinear_allin_results.json", ("aggregate",)),
    "quantum prior": (L / "quantum_prior_results.json", ("cells",)),
}

DOCS = [
    REPO / "04_pitch_roadmap" / "slides_content" / "DECK_7_SLIDES.md",
    L / "EVERY_ATTEMPT_VERDICT.md",
    REPO / "README.md",
]


def _get(d, path):
    for k in path:
        d = d[k]
    return d


def main() -> int:
    counts: dict[str, int] = {}
    for name, (path, keys) in CELL_SOURCES.items():
        if not path.is_file():
            print(f"MISSING artifact for {name}: {path.name}")
            return 1
        counts[name] = len(_get(json.loads(path.read_text(encoding="utf-8")), keys))
    total = sum(counts.values())

    print("cells per artifact:")
    for name, n in counts.items():
        print(f"  {name:18s} {n:4d}")
    print(f"  {'TOTAL':18s} {total:4d}\n")

    problems: list[str] = []

    # 1. every doc that quotes a total must quote THE total
    total_pat = re.compile(r"(\d{2,4})\s+(?:pre-registered\s+)?cells")
    for doc in DOCS:
        if not doc.is_file():
            continue
        text = doc.read_text(encoding="utf-8")
        for m in total_pat.finditer(text):
            n = int(m.group(1))
            # ignore per-artifact counts that legitimately appear (e.g. "132 cells"),
            # and subset counts like "4 of 29 cells at n=40"
            before = text[max(0, m.start() - 12):m.start()]
            if n in counts.values() or n in (64, 54, 27, 21, 17, 9, 10):
                continue
            if "of " in before:
                continue
            if n != total:
                ctx = text[max(0, m.start() - 60):m.end() + 40].replace("\n", " ")
                problems.append(f"{doc.name}: cites '{n} cells' but total is {total} "
                                f"-- ...{ctx.strip()}...")

    # 2. the retracted QRC figure must not appear
    for doc in DOCS:
        if not doc.is_file():
            continue
        text = doc.read_text(encoding="utf-8")
        if "0.068" in text and "Holm p=0.042" in text:
            problems.append(f"{doc.name}: still cites the retracted QRC figure "
                            "0.068 / Holm p=0.042 (no artifact contains it)")

    # 3. superseded 20-seed numbers must be labelled as superseded if present
    for doc in DOCS:
        if not doc.is_file():
            continue
        text = doc.read_text(encoding="utf-8")
        if "+0.017" in text and "17/20" in text and "superseded" not in text.lower():
            problems.append(f"{doc.name}: cites the superseded +0.017 / 17-of-20 "
                            "Half-Life result without labelling it superseded")

    print("=" * 70)
    if problems:
        for p in problems:
            print(f"FAIL  {p}")
        print("=" * 70)
        return 1
    print(f"PASS  all cited counts and figures match the artifacts (total {total} cells)")
    print("=" * 70)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())