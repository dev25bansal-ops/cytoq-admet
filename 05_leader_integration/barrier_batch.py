"""Run the barrier probe over the endpoint-sampled molecules.

WHY THIS EXISTS
---------------
`barrier_probe.py` computes BDEs for the molecules it is given. The file
`barrier_endpoints.json` -- the 26 molecules with measured gaps that everything
downstream depends on -- was produced by an uncommitted driver at the repo root, so
the artifact existed and its generator did not. This is that driver.

It reads `barrier_sample.json` (and `barrier_sample2.json` for the resumed portion),
probes each molecule, and writes `barrier_endpoints.json`. It is resumable, which
matters because a full run is ~30 minutes of SCF.

Usage:
    python 05_leader_integration/barrier_batch.py
    python 05_leader_integration/barrier_batch.py --resume
Writes: 05_leader_integration/barrier_endpoints.json
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "05_leader_integration"))

from barrier_probe import probe  # noqa: E402

L = REPO / "05_leader_integration"
OUT = L / "barrier_endpoints.json"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--samples", nargs="+",
                    default=["barrier_sample.json", "barrier_sample2.json"])
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()

    rows: list[dict] = []
    done: set[str] = set()
    if args.resume and args.out.is_file():
        rows = json.loads(args.out.read_text(encoding="utf-8"))
        done = {r["smiles"] for r in rows}
        print(f"resuming with {len(done)} already measured", flush=True)

    t0 = time.time()
    for name in args.samples:
        p = L / name
        if not p.is_file():
            print(f"skip {name}: not present")
            continue
        for task, items in json.loads(p.read_text(encoding="utf-8")).items():
            todo = [it for it in items if it["smiles"] not in done]
            if not todo:
                continue
            print(f"--- {task} ({len(todo)}) ---", flush=True)
            for k, it in enumerate(todo, 1):
                r = probe(it["smiles"])
                if r and r.get("gap_b3lyp_uhf") is not None:
                    r["task"] = task
                    r["pred"] = it["pred"]
                    rows.append(r)
                    done.add(it["smiles"])
                    print(f"  {k:2d} gap={r['gap_b3lyp_uhf']:+7.2f}  "
                          f"{it['smiles'][:42]}", flush=True)
                else:
                    print(f"  {k:2d} failed     {it['smiles'][:42]}", flush=True)
                args.out.write_text(json.dumps(rows, indent=1), encoding="utf-8")

    args.out.write_text(json.dumps(rows, indent=1), encoding="utf-8")
    print(f"\n{len(rows)} measured in {time.time()-t0:.0f}s -> {args.out.name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())