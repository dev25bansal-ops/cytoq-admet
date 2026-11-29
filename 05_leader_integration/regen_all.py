"""Regenerate every battery and diff against its committed artifact.

WHY THIS EXISTS
---------------
`PROVENANCE_AUDIT.md` records that 23 of 26 batteries were never regenerated from their
own scripts: their artifacts are checked against the *documents* but not against the
*code that supposedly produced them*. Two rounds ago a spot check found a real defect of
exactly this kind -- `quantum_prior_test.py` writes 8 seeds by default while the committed
artifact is a 40-seed run gated on an undocumented `QPRIOR_SEEDS`, so a reviewer re-running
it would see a different file and conclude the record is not reproducible.

This script closes the gap mechanically for as many batteries as fit in a time budget.

DESIGN
------
For each `quantum_*.py` that writes a `<name>_results.json`:
  1. run it with `--out <temp>` if it accepts that flag, else snapshot and restore the
     committed artifact around the run
  2. compare the new bytes to the committed bytes
  3. classify: IDENTICAL / DIFFERS (with the differing keys) / FAILED / SKIPPED

Nothing is overwritten in the repository: the committed artifact is copied aside and
restored in a finally block, so a crash cannot leave the tree dirty.

Usage:
    python 05_leader_integration/regen_all.py [--budget-seconds N] [--only name]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
L = REPO / "05_leader_integration"
OUT = L / "regen_all_results.json"


_ART_RE = __import__("re").compile(r"""["']([a-z0-9_]+_results\.json)["']""")


def artifact_for(script: Path) -> Path | None:
    """The results file a battery writes.

    Read it out of the script's own source rather than guessing from the filename: the
    naming convention diverges often enough (quantum_cliff_and_qrc_nonlinear.py writes
    quantum_cliff_and_qrc_results.json; quantum_kernel_pursuit.py writes
    quantum_kernel_results.json) that a convention-based map reported 16 of 42 batteries
    as having no artifact at all.
    """
    src = script.read_text(encoding="utf-8", errors="replace")
    for cand in sorted(set(_ART_RE.findall(src))):
        p = L / cand
        if p.is_file():
            return p
    return None


def digest(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()[:16]


def diff_keys(a: Path, b: Path) -> list[str]:
    try:
        ja = json.loads(a.read_text(encoding="utf-8"))
        jb = json.loads(b.read_text(encoding="utf-8"))
    except Exception:
        return ["<unparseable>"]
    if not isinstance(ja, dict) or not isinstance(jb, dict):
        return ["<not a dict>"] if ja != jb else []
    return [k for k in sorted(set(ja) | set(jb)) if ja.get(k) != jb.get(k)]


def run_one(script: Path, budget_left: float) -> dict:
    art = artifact_for(script)
    if art is None:
        return {"script": script.name, "status": "NO_ARTIFACT",
                "note": "no matching *_results.json by naming convention"}
    src = script.read_text(encoding="utf-8", errors="replace")
    accepts_out = "--out" in src

    backup = Path(tempfile.gettempdir()) / f"regen_backup_{art.name}"
    tmp = Path(tempfile.gettempdir()) / f"regen_new_{art.name}"
    shutil.copy2(art, backup)
    if tmp.exists():
        tmp.unlink()

    cmd = [sys.executable, "-u", str(script)]
    if accepts_out:
        cmd += ["--out", str(tmp)]
    t0 = time.time()
    try:
        r = subprocess.run(cmd, cwd=str(REPO), capture_output=True, text=True,
                           encoding="utf-8", errors="replace",
                           timeout=max(30.0, budget_left))
        rc, elapsed = r.returncode, time.time() - t0
        err = (r.stderr or r.stdout or "")[-300:].replace("\n", " ")
    except subprocess.TimeoutExpired:
        rc, elapsed, err = -9, time.time() - t0, "timed out"
    finally:
        # For scripts that ignore --out and write in place, the freshly generated file
        # IS `art`. Snapshot it to a side file BEFORE restoring, otherwise the digest is
        # taken pre-restore while the diff is taken post-restore and the two disagree --
        # which produced a spurious "DIFFERS with 0 differing keys".
        produced = tmp if tmp.is_file() else art
        # when the script honours --out, `produced` IS `tmp`; copying it onto itself
        # raises SameFileError on Windows and killed the whole batch
        if produced.is_file() and produced.resolve() != tmp.resolve():
            shutil.copy2(produced, tmp)
        # restore the committed artifact unconditionally
        shutil.copy2(backup, art)
        if tmp.is_file():
            new_digest, compare_to = digest(tmp), tmp
        else:
            new_digest, compare_to = digest(art), art

    if rc != 0:
        return {"script": script.name, "artifact": art.name, "status": "FAILED",
                "rc": rc, "seconds": round(elapsed, 1), "stderr_tail": err}
    keys = diff_keys(art, compare_to)
    return {
        "script": script.name, "artifact": art.name,
        "status": "IDENTICAL" if new_digest == digest(art) and not keys else "DIFFERS",
        "seconds": round(elapsed, 1),
        "differs_in": keys[:12],
        "n_differs": len(keys),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--budget-seconds", type=float, default=1800.0)
    ap.add_argument("--only", type=str, default=None)
    args = ap.parse_args()

    scripts = sorted(L.glob("quantum_*.py"))
    if args.only:
        scripts = [s for s in scripts if args.only in s.stem]
    print(f"{len(scripts)} candidate scripts, budget {args.budget_seconds:.0f}s\n", flush=True)

    started = time.time()
    results = []
    for s in scripts:
        left = args.budget_seconds - (time.time() - started)
        if left <= 30:
            results.append({"script": s.name, "status": "SKIPPED_BUDGET"})
            continue
        print(f"  {s.name:44s} ...", end=" ", flush=True)
        res = run_one(s, left)
        results.append(res)
        print(f"{res['status']:10s} {res.get('seconds','')}s "
              f"{res.get('n_differs','')}", flush=True)

    tally = {}
    for r in results:
        tally[r["status"]] = tally.get(r["status"], 0) + 1
    print("\n" + str(tally))
    OUT.write_text(json.dumps({
        "ran_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "budget_seconds": args.budget_seconds,
        "tally": tally, "results": results,
    }, indent=2), encoding="utf-8")
    print(f"wrote {OUT.name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
