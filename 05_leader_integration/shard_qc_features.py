"""Shard QC descriptor extraction over the full molecule set and merge results.

The single-process run over 45k molecules accumulates a 45k x 54 float64 array
plus per-molecule metadata dicts and dies silently under memory pressure. This
splits the work into fixed-size chunks, runs each in its own process, then
concatenates the .npz outputs in the original molecule order.

Usage:
    python 05_leader_integration/shard_qc_features.py --chunk 4000
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
SCRIPT = REPO / "02_quantum_chemistry_sqd" / "reactivity_features" / "extract_qc_features.py"
PY = REPO / "02_quantum_chemistry_sqd" / ".venv" / "Scripts" / "python.exe"
import os
MASTER = Path(os.environ.get("QC_MASTER", REPO / "01_data_baselines" / "artifacts_full" / "molecules_master.csv"))
OUT_DIR = Path(os.environ.get("QC_OUT_DIR", REPO / "02_quantum_chemistry_sqd" / "artifacts" / "qc_shards"))
FINAL = Path(os.environ.get("QC_FINAL", REPO / "02_quantum_chemistry_sqd" / "artifacts" / "qc_sqd_features_full.npz"))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--chunk", type=int, default=2000)
    ap.add_argument("--workers", type=int, default=12)
    args = ap.parse_args()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    master = pd.read_csv(MASTER)
    n = len(master)
    n_chunks = (n + args.chunk - 1) // args.chunk
    print(f"{n} molecules -> {n_chunks} chunks of <= {args.chunk}, "
          f"{args.workers} parallel", flush=True)

    # write inputs up front
    for i in range(n_chunks):
        start = i * args.chunk
        stop = min(start + args.chunk, n)
        sub = OUT_DIR / f"in_{i:03d}.csv"
        if not sub.is_file():
            master.iloc[start:stop].to_csv(sub, index=False)

    def run_chunk(i: int) -> tuple[int, int, str]:
        out = OUT_DIR / f"chunk_{i:03d}.npz"
        if out.is_file():
            return i, 0, "cached"
        sub = OUT_DIR / f"in_{i:03d}.csv"
        rc = subprocess.run(
            [str(PY), "-u", str(SCRIPT),
             "--molecules-csv", str(sub),
             "--output", str(out),
             "--qm-backend", "none", "--seed", "42"],
            capture_output=True, text=True,
        )
        if rc.returncode != 0:
            return i, rc.returncode, rc.stderr[-500:]
        sub.unlink(missing_ok=True)
        return i, 0, "ok"

    from concurrent.futures import ThreadPoolExecutor, as_completed
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(run_chunk, i) for i in range(n_chunks)]
        done = 0
        for fut in as_completed(futures):
            i, rc, msg = fut.result()
            done += 1
            print(f"  [{done}/{n_chunks}] chunk {i}: {msg}", flush=True)
            if rc != 0:
                print(f"  FAILED chunk {i} rc={rc}", flush=True)
                return 1

    # merge in order
    ids, feats, masks, names = [], [], [], None
    for i in range(n_chunks):
        d = np.load(OUT_DIR / f"chunk_{i:03d}.npz", allow_pickle=False)
        ids.append(d["mol_ids"].astype(str))
        feats.append(d["qc_features"])
        masks.append(d["qc_mask"])
        if names is None:
            names = d["qc_names"].astype(str)
    all_ids = np.concatenate(ids)
    all_feat = np.concatenate(feats)
    all_mask = np.concatenate(masks)
    FINAL.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(FINAL, mol_ids=all_ids, qc_features=all_feat,
                        qc_mask=all_mask, qc_names=names)
    print(f"\nMerged {len(all_ids)} molecules -> {FINAL}")
    print(f"  features {all_feat.shape}, mask valid fraction {all_mask.mean():.3f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())