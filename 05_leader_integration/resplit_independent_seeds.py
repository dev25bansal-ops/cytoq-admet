"""Re-split TDC task pools into genuinely independent scaffold splits.

The `admet_group` backend ships ONE fixed test set for all seeds (see
export_tdc.fetch_task_splits), so the committed seed files share held-out
molecules. That makes "5 seeds" one evaluation run five times, not five
replications.

This script rebuilds each task's molecule pool from the committed seed files and
regenerates scaffold splits per seed using RDKit Bemis-Murcko scaffolding, which
does vary the test set. Output goes to a separate directory so the original
artifacts are untouched.

Usage:
    python 05_leader_integration/resplit_independent_seeds.py --seeds 1 2 3 4 5 \\
        --out 01_data_baselines/artifacts_independent
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "01_data_baselines" / "tdc_export"))

import export_tdc  # noqa: E402

TASKS = [
    "CYP3A4_Substrate_CarbonMangels",
    "CYP2C9_Substrate_CarbonMangels",
    "CYP2D6_Substrate_CarbonMangels",
    "Half_Life_Obach",
    "Clearance_Hepatocyte_AZ",
    "Clearance_Microsome_AZ",
]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3, 4, 5])
    ap.add_argument("--src-dir", type=Path,
                    default=REPO / "01_data_baselines" / "artifacts")
    ap.add_argument("--out", type=Path,
                    default=REPO / "01_data_baselines" / "artifacts_independent")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    for task in TASKS:
        src = args.src_dir / f"task_{task}_seed1.csv"
        if not src.is_file():
            print(f"  SKIP {task}: {src} missing")
            continue
        df = pd.read_csv(src)
        task_type = export_tdc.TASKS.get(task, {}).get("task_type", "regression")
        # Rebuild the full task pool: every molecule appears in exactly one split
        pool = (
            df[["canonical_smiles", "y"]]
            .drop_duplicates("canonical_smiles", keep="first")
            .reset_index(drop=True)
        )
        for seed in args.seeds:
            sp = export_tdc.scaffold_split(
                pool, smiles_col="canonical_smiles", frac=(0.7, 0.1, 0.2), seed=int(seed)
            )
            rows = []
            for name in ("train", "valid", "test"):
                part = sp[name]
                if part.empty:
                    continue
                for r in part.itertuples(index=False):
                    rows.append({"canonical_smiles": r.canonical_smiles,
                                 "y": r.y, "split": name})
            out_df = pd.DataFrame(rows)
            out_df["mol_id"] = [f"MOL_{i:05d}" for i in range(len(out_df))]
            out_df = out_df[["mol_id", "canonical_smiles", "y", "split"]]
            if task_type == "binary":
                out_df["y"] = out_df["y"].astype(int)
            out_df.to_csv(args.out / f"task_{task}_seed{seed}.csv", index=False)
        print(f"  {task}: pool={len(pool)} -> {len(args.seeds)} independent splits")

    # Master table spanning all tasks
    all_smiles = set()
    for task in TASKS:
        src = args.src_dir / f"task_{task}_seed1.csv"
        if src.is_file():
            all_smiles.update(pd.read_csv(src)["canonical_smiles"].astype(str))
    master = pd.DataFrame({"canonical_smiles": sorted(all_smiles)})
    master.insert(0, "mol_id", [f"MOL_{i:05d}" for i in range(len(master))])
    master.to_csv(args.out / "molecules_master.csv", index=False)
    print(f"\nWrote independent splits to {args.out} ({len(master)} molecules)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())