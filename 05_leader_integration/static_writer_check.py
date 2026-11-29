"""Find artifact keys that no script writes -- the retraction-erasure risk.

WHY THIS EXISTS
---------------
Round 46 found that two artifacts carry hand-written CORRECTION / INVALIDATED blocks
which their scripts never write. Regenerating either would have silently erased the
retraction of a withdrawn verdict. Running every battery is slow; this check is static
and takes a second, so it can run over ALL of them.

For each `*_results.json` with a matching `.py`, compare the artifact's top-level keys
against the keys the script appears to write (string literals) plus any keys it
explicitly preserves. Anything left over is hand-authored and would vanish on re-run.

Usage: python 05_leader_integration/static_writer_check.py
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

L = Path(__file__).resolve().parent
STR = re.compile(r"""["']([A-Za-z_][A-Za-z0-9_]*)["']""")
PRESERVE = re.compile(r"_preserve\((.*?)\)", re.S)


def main() -> int:
    risky = []
    for art in sorted(L.glob("*_results.json")):
        script = art.with_name(art.name.replace("_results.json", ".py"))
        if not script.is_file():
            continue
        try:
            data = json.loads(art.read_text(encoding="utf-8"))
        except Exception:
            continue
        if not isinstance(data, dict):
            continue
        src = script.read_text(encoding="utf-8", errors="replace")
        written = set(STR.findall(src))
        preserved: set[str] = set()
        for m in PRESERVE.finditer(src):
            preserved |= set(STR.findall(m.group(1)))
        missing = [k for k in data if k not in written and k not in preserved]
        if missing:
            risky.append((art.name, script.name, missing))

    if not risky:
        print("OK: every top-level artifact key is written or explicitly preserved "
              "by its script")
        return 0
    print("AT RISK: these artifact keys no script writes, so regeneration erases them")
    for art, script, keys in risky:
        print(f"  {art}")
        print(f"    script : {script}")
        print(f"    keys   : {keys}")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
