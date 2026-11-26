"""Merge per-shard battery results into one JSON with global Holm correction.

Each shard computes its own within-shard Holm p-values, but the multiplicity
that matters is across ALL cells tested in the battery. This merges the cells
from every shard and recomputes Holm once over the combined set.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def holm(pairs):
    o = sorted(pairs, key=lambda x: x[1])
    m, out, prev = len(o), {}, 0.0
    for i, (k, p) in enumerate(o, 1):
        adj = max(prev, min(1.0, (m - i + 1) * p))
        prev = adj
        out[k] = adj
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pattern", required=True, help="glob for shard JSONs")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    cells = {}
    pre = {}
    for p in sorted(Path(".").glob(args.pattern)):
        d = json.loads(p.read_text(encoding="utf-8"))
        if "pre_registered" in d:
            pre = d["pre_registered"]
        for k, v in d.get("cells", {}).items():
            if k in cells:
                raise SystemExit(f"duplicate cell {k} across shards")
            cells[k] = v

    adj = holm([(k, v["p_sign"]) for k, v in cells.items()])
    for k in cells:
        cells[k]["p_holm"] = adj[k]
    survivors = [k for k in cells if adj[k] < 0.05 and cells[k]["mean"] > 0]

    print(f"merged {len(cells)} cells")
    prefixes = sorted({k.split("/")[0] + ("/" + k.split("/")[1] if "/" in k else "")
                       for k in cells})
    for pfx in prefixes:
        vals = [v["mean"] for k, v in cells.items() if k.startswith(pfx)]
        if vals:
            import numpy as np
            print(f"  {pfx:24s} n={len(vals):3d} mean={np.mean(vals):+.4f} "
                  f"frac_pos={np.mean(np.array(vals) > 0):.0%}")
    print(f"Holm-significant positive cells: {survivors if survivors else 'NONE'}")

    Path(args.out).write_text(json.dumps({
        "pre_registered": pre, "cells": cells,
        "holm_significant_positive": survivors,
    }, indent=2), encoding="utf-8")
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
