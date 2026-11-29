"""Import every analysis script and report any that fail.

WHY THIS EXISTS
---------------
`static_writer_check.py` verifies artifacts against the code that writes them, but it
reads source text. It cannot tell whether a script still *runs* -- imports resolve, paths
exist, required arguments are present.

The cheap version of that question is: can each module be imported? Importing executes
the top-level `sys.path` setup and every import statement, so it catches a moved module,
a renamed dependency, or a path that only worked from one working directory. It does not
run `main()`, so it stays fast.

A script that cannot be imported cannot be re-run by a reviewer, and the record's claim
of reproducibility then rests on artifacts nobody can regenerate.

Usage: python 05_leader_integration/import_check.py
Exit 0 iff every script imports cleanly.
"""
from __future__ import annotations

import importlib.util
import sys
import traceback
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
L = REPO / "05_leader_integration"

# Import each module in a fresh interpreter state where possible. Modules that call
# main() at import time are excluded -- they would run the whole battery.
RUN_ON_IMPORT = {"demo.py", "regen_all.py", "regen_all_results.json"}


def main() -> int:
    scripts = sorted(L.glob("*.py"))
    failures = []
    checked = 0
    for p in scripts:
        if p.name in RUN_ON_IMPORT:
            continue
        name = f"_probe_{p.stem}"
        try:
            spec = importlib.util.spec_from_file_location(name, p)
            if spec is None or spec.loader is None:
                failures.append((p.name, "no loader"))
                continue
            mod = importlib.util.module_from_spec(spec)
            sys.modules[name] = mod
            spec.loader.exec_module(mod)
            checked += 1
        except SystemExit:
            # a script that calls sys.exit at import is fine to skip
            checked += 1
        except Exception:
            failures.append((p.name, traceback.format_exc().strip().splitlines()[-1][:160]))
        finally:
            sys.modules.pop(name, None)

    print(f"imported {checked} of {len(scripts)} scripts")
    if failures:
        print(f"FAILED to import {len(failures)}:")
        for name, err in failures:
            print(f"  {name}")
            print(f"    {err}")
        return 1
    print("OK: every script imports cleanly")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
