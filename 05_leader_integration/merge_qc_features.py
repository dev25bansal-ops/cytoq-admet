"""Merge the original and incremental QC feature artifacts into one.

The 22-endpoint study featurized 45,567 molecules; the 30-endpoint expansion
added 24,752 more, computed separately (shard_qc_features.py with QC_MASTER /
QC_OUT_DIR / QC_FINAL overrides). Downstream CV needs a single npz covering all
70,319 molecules.

Both artifacts share the same descriptor schema (same qc_names), so the merge is
a row concatenation with the master molecule ordering preserved.

Usage:
    python 05_leader_integration/merge_qc_features.py
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
BASE = REPO / "02_quantum_chemistry_sqd" / "artifacts" / "qc_sqd_features_full.npz"
INC = REPO / "02_quantum_chemistry_sqd" / "artifacts" / "qc_sqd_features_incremental.npz"
MASTER = REPO / "01_data_baselines" / "artifacts_full" / "molecules_master.csv"
OUT = REPO / "02_quantum_chemistry_sqd" / "artifacts" / "qc_sqd_features_all.npz"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", type=Path, default=BASE)
    ap.add_argument("--incremental", type=Path, default=INC)
    ap.add_argument("--master", type=Path, default=MASTER)
    ap.add_argument("--out", type=Path, default=OUT)
    args = ap.parse_args()

    for p in (args.base, args.incremental):
        if not p.is_file():
            print(f"MISSING: {p}")
            return 1

    b = np.load(args.base, allow_pickle=False)
    i = np.load(args.incremental, allow_pickle=False)

    b_ids = b["mol_ids"].astype(str)
    i_ids = i["mol_ids"].astype(str)
    b_names = b["qc_names"].astype(str)
    i_names = i["qc_names"].astype(str)

    if list(b_names) != list(i_names):
        print("SCHEMA MISMATCH: descriptor names differ between artifacts")
        print(f"  base: {len(b_names)}  incremental: {len(i_names)}")
        return 1

    print(f"base:        {len(b_ids):6d} molecules x {b['qc_features'].shape[1]}")
    print(f"incremental: {len(i_ids):6d} molecules x {i['qc_features'].shape[1]}")

    overlap = set(b_ids) & set(i_ids)
    if overlap:
        print(f"WARNING: {len(overlap)} molecules in both; keeping the base copy")

    keep = ~np.isin(i_ids, np.array(list(overlap))) if overlap else np.ones(len(i_ids), bool)
    all_ids = np.concatenate([b_ids, i_ids[keep]])
    all_feat = np.concatenate([b["qc_features"], i["qc_features"][keep]])
    all_mask = np.concatenate([b["qc_mask"], i["qc_mask"][keep]])

    # reorder to master ordering so downstream joins are positional-safe
    master = pd.read_csv(args.master)
    order = {m: k for k, m in enumerate(master.mol_id.astype(str))}
    pos = np.array([order.get(m, -1) for m in all_ids])
    valid = pos >= 0
    if not valid.all():
        print(f"WARNING: {int((~valid).sum())} feature rows have no master entry; dropping")
    all_ids, all_feat, all_mask, pos = all_ids[valid], all_feat[valid], all_mask[valid], pos[valid]
    sort = np.argsort(pos)
    all_ids, all_feat, all_mask = all_ids[sort], all_feat[sort], all_mask[sort]

    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out, mol_ids=all_ids, qc_features=all_feat.astype(np.float32),
                        qc_mask=all_mask.astype(np.uint8), qc_names=b_names)

    covered = len(all_ids)
    print(f"\nmerged: {covered} molecules -> {args.out}")
    print(f"  master coverage: {covered}/{len(master)} ({covered/len(master):.1%})")
    print(f"  mask valid fraction: {all_mask.mean():.3f}")
    print(f"  features finite: {np.isfinite(all_feat).all()}")

    missing = len(master) - covered
    if missing:
        print(f"  NOTE: {missing} master molecules still lack features")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())