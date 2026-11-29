"""Does every script's declared input file exist, and is it the one the docs describe?

WHY THIS EXISTS
---------------
Round 64 found `gap_vs_error.py` reading `barrier_probe.json` (18 molecules) while the
committed artifact and `HARDNESS_SEARCH.md` both described `barrier_endpoints.json`
(26 molecules). The script ran without error and wrote a plausible artifact; the only
symptom was that its n could never reach the committed n. Nothing failed loudly.

This checks the general shape statically: extract every literal path a script builds from
`REPO`/`L`/`SPLITS` and confirm the file exists. A missing input is a hard error at
runtime, but a path that exists and holds the WRONG data is silent -- so files whose
names appear in more than one variant (`*_probe` vs `*_endpoints`, `*_screen` vs
`*_ranked`) are listed for review.

Usage: python 05_leader_integration/input_path_audit.py
"""
from __future__ import annotations

import re
import sys
from collections import defaultdict
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
L = REPO / "05_leader_integration"

# REPO / "a" / "b.json"   or   L / "x.json"
PATH_RE = re.compile(r'(?:REPO|L|SPLITS|ART)\s*((?:/\s*"[^"]+")+)')


def main() -> int:
    missing: list[tuple[str, str]] = []
    referenced: dict[str, list[str]] = defaultdict(list)

    for script in sorted(list(L.glob("*.py")) + list(REPO.glob("*/*.py"))
                         + list(REPO.glob("*/*/*.py"))):
        if ".venv" in str(script) or script.name == "input_path_audit.py":
            continue  # the audit's own regex examples are not input paths
        try:
            src = script.read_text(encoding="utf-8", errors="replace")
        except Exception:
            continue
        for m in PATH_RE.finditer(src):
            parts = re.findall(r'"([^"]+)"', m.group(1))
            if not parts:
                continue
            # the anchor matters: `L / "x.json"` is 05_leader_integration/x.json while
            # `REPO / "a" / "b"` is from the repo root. The first version resolved
            # everything from REPO and reported 131 false positives.
            anchor = m.group(0).split("/")[0].strip()
            base = {"L": L,
                    "SPLITS": REPO / "01_data_baselines" / "artifacts_full",
                    "ART": REPO / "01_data_baselines" / "artifacts_full"}.get(anchor, REPO)
            rel = Path(*parts)
            referenced[rel.name].append(script.name)
            if not (base / rel).exists():
                missing.append((script.name, f"{anchor}/{'/'.join(parts)}"))

    print(f"literal input paths referenced: {len(referenced)}\n")

    if missing:
        print(f"MISSING ({len(missing)}): a script names a file that is not in the repo")
        for script, rel in missing[:15]:
            print(f"  {script:44s} -> {rel}")
        print()

    # near-duplicate names: the round-64 failure mode
    stems: dict[str, list[str]] = defaultdict(list)
    for name in referenced:
        stem = re.sub(r"[_-]?(probe|endpoints|screen|ranked|full|all|confirm)$", "", name.rsplit(".", 1)[0])
        stems[stem].append(name)
    ambiguous = {k: v for k, v in stems.items() if len(v) > 1}
    if ambiguous:
        print(f"NEAR-DUPLICATE INPUT NAMES ({len(ambiguous)}): a script could be reading")
        print("the wrong variant; check each against its artifact and docs")
        for stem, names in sorted(ambiguous.items()):
            print(f"  {stem}: {sorted(names)}")
            for n in sorted(names):
                print(f"     {n:34s} used by {sorted(set(referenced[n]))[:3]}")
        print()

    if missing:
        return 1
    print("OK: every literal input path exists")
    if ambiguous:
        print(f"NOTE: {len(ambiguous)} near-duplicate name group(s) above need a human look")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
