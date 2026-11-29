"""Reproduce the committed feature matrix from the master SMILES.

WHY THIS EXISTS
---------------
DATA_INTEGRITY_AUDIT.md verified feature reproduction on 15 molecules. That bounds the
defect rate but does not certify the matrix, and every number in the project flows from
it: 1,097 cells, the SFTW pipeline, the demo, every battery.

This script recomputes Morgan fingerprints and MolWt from `molecules_master.csv` for a
configurable sample and compares bit-for-bit against `classical_features.npz`. It is the
largest-sample check available in a couple of minutes.

Usage:
    python 05_leader_integration/verify_feature_reproduction.py [--n 150]
Exit 0 iff every sampled bit and MolWt matches.

NOTE ON COLUMN ORDER: `rdkit_desc` columns are named in `rdkit_names`, and the order is
NOT the RDKit Descriptors listing -- MolWt is at index 6, not 0. A check that assumed
index 0 reported 25 of 25 mismatches and was wrong about the data, not the matrix.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem, Descriptors

RDLogger.DisableLog("rdApp.*")

REPO = Path(__file__).resolve().parents[1]
ART = REPO / "01_data_baselines" / "artifacts_full"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=150)
    ap.add_argument("--seed", type=int, default=1)
    args = ap.parse_args()

    z = np.load(ART / "classical_features.npz", allow_pickle=False)
    names = [str(n) for n in z["rdkit_names"]]
    # NOTE: z["morgan_fp"][:20] takes ~7 s because np.load decompresses the whole
    # 576 MB member on first access. The script only needs the sampled rows, so they are
    # pulled once, here, after the sample is drawn -- see the _stream_rows helper below.

    if "MolWt" not in names:
        print("FAIL: rdkit_names has no MolWt column")
        return 1
    mw_col = names.index("MolWt")

    master = pd.read_csv(ART / "molecules_master.csv")
    if len(master) != len(z["mol_ids"]):
        print(f"FAIL: master has {len(master)} rows, features {len(z['mol_ids'])}")
        return 1
    if list(master.mol_id.astype(str)) != list(z["mol_ids"].astype(str)):
        print("FAIL: mol_id order differs between master and feature matrix")
        return 1

    rng = np.random.default_rng(args.seed)
    idx = rng.choice(len(master), min(args.n, len(master)), replace=False)

    import zipfile

    def _stream_rows(member: str, rows) -> np.ndarray:
        """Read only the requested rows of an .npy member inside the .npz.

        np.load materialises the whole member (morgan_fp is 576 MB uncompressed), which
        made this script take minutes for a 20-molecule sample. Streaming costs the same
        wall time for the first row and nothing after.
        """
        with zipfile.ZipFile(ART / "classical_features.npz") as zf:
            with zf.open(f"{member}.npy") as fh:
                ver = np.lib.format.read_magic(fh)
                shape, _fort, dtype = np.lib.format.read_array_header_1_0(fh)
                n_cols = int(np.prod(shape[1:])) if len(shape) > 1 else 1
                row_bytes = n_cols * dtype.itemsize
                order = np.argsort(rows)
                out = np.empty((len(rows),) + shape[1:], dtype=dtype)
                prev = -1
                for k, r in enumerate(rows[order]):
                    skip = (int(r) - prev - 1) * row_bytes
                    if skip:
                        fh.seek(skip, 1)
                    out[order[k]] = np.frombuffer(fh.read(row_bytes), dtype=dtype).reshape(
                        shape[1:] or ())
                    prev = int(r)
                return out

    sampled_morgan = _stream_rows("morgan_fp", idx)
    sampled_desc = _stream_rows("rdkit_desc", idx)

    bad_bits = total_bits = bad_mw = unparseable = 0
    for pos, i in enumerate(idx):
        mol = Chem.MolFromSmiles(master.canonical_smiles.iloc[i])
        if mol is None:
            unparseable += 1
            continue
        fp = AllChem.GetMorganFingerprintAsBitVect(mol, 2, nBits=2048)
        packed = np.zeros(2048, dtype=np.int8)
        AllChem.DataStructs.ConvertToNumpyArray(fp, packed)
        bad_bits += int((packed != sampled_morgan[pos].astype(np.int8)).sum())
        total_bits += 2048
        if abs(Descriptors.MolWt(mol) - float(sampled_desc[pos][mw_col])) > 0.01:
            bad_mw += 1

    n_ok = len(idx) - unparseable
    print(f"sampled {len(idx)} molecules from {len(master)}")
    print(f"  morgan bits differing : {bad_bits}/{total_bits}")
    print(f"  MolWt mismatches      : {bad_mw}/{n_ok}")
    print(f"  unparseable SMILES    : {unparseable}")

    if bad_bits or bad_mw or unparseable:
        print("FAIL: the feature matrix does not reproduce from the master SMILES")
        return 1
    print("OK: every sampled feature reproduces exactly")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
