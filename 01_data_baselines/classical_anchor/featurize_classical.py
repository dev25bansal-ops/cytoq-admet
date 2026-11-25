"""Classical molecular featurization for CytoQ-ADMET.

Reads ``molecules_master.csv`` and computes:
  - 2048-bit Morgan fingerprints (radius=2) -> ``morgan_fp`` (M, 2048) float32
  - 200 RDKit 2D physicochemical descriptors -> ``rdkit_desc`` (M, 200) float32

Outputs a compressed ``.npz`` matching SHARED_CONTRACT.md:
  - ``mol_ids``: (M,) unicode str
  - ``morgan_fp``: (M, 2048) float32
  - ``rdkit_desc``: (M, 200) float32
  - ``rdkit_names``: (200,) unicode str
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path
from typing import Callable, List, Sequence, Tuple

import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs
from rdkit.Chem import AllChem, Descriptors

try:
    from rdkit.Chem import rdFingerprintGenerator

    _HAS_MORGAN_GEN = True
except ImportError:  # pragma: no cover - older RDKit fallback
    rdFingerprintGenerator = None
    _HAS_MORGAN_GEN = False

logger = logging.getLogger(__name__)

DEFAULT_ARTIFACTS_DIR = Path(__file__).resolve().parent.parent / "artifacts"
DEFAULT_MASTER_CSV = DEFAULT_ARTIFACTS_DIR / "molecules_master.csv"
DEFAULT_OUTPUT_NPZ = DEFAULT_ARTIFACTS_DIR / "classical_features.npz"

TARGET_DESC_DIM = 200
MORGAN_RADIUS = 2
MORGAN_NBITS = 2048
_FLOAT32_CLIP = 1.0e30


def get_descriptor_specs(n_desc: int = TARGET_DESC_DIM) -> List[Tuple[str, Callable]]:
    """Return a deterministic list of exactly ``n_desc`` RDKit 2D descriptor pairs."""
    desc_list: List[Tuple[str, Callable]] = list(Descriptors._descList)
    if len(desc_list) >= n_desc:
        return desc_list[:n_desc]

    # Pad deterministically if an older RDKit build exposes fewer than n_desc descriptors.
    padded = list(desc_list)
    for idx in range(len(desc_list), n_desc):
        padded.append((f"pad_{idx:03d}", lambda _mol: 0.0))
    return padded


def _build_morgan_fn(radius: int, n_bits: int) -> Callable[[Chem.Mol], np.ndarray]:
    """Build a Morgan bit-vector function with rdFingerprintGenerator and legacy fallback."""
    if _HAS_MORGAN_GEN and hasattr(rdFingerprintGenerator, "GetMorganGenerator"):
        gen = rdFingerprintGenerator.GetMorganGenerator(radius=radius, fpSize=n_bits)

        def _compute(mol: Chem.Mol) -> np.ndarray:
            arr = gen.GetFingerprintAsNumPy(mol)
            return np.asarray(arr, dtype=np.float32)

        return _compute

    def _compute_legacy(mol: Chem.Mol) -> np.ndarray:  # pragma: no cover - older RDKit
        bv = AllChem.GetMorganFingerprintAsBitVect(mol, radius=radius, nBits=n_bits)
        arr = np.zeros((n_bits,), dtype=np.float32)
        DataStructs.ConvertToNumpyArray(bv, arr)
        return arr

    return _compute_legacy


def _safe_float(val: object) -> float:
    """Convert a descriptor output to a finite float within float32 range."""
    if val is None:
        return 0.0
    try:
        fval = float(val)
    except (TypeError, ValueError):
        return 0.0
    if not np.isfinite(fval):
        return 0.0
    if fval > _FLOAT32_CLIP:
        return _FLOAT32_CLIP
    if fval < -_FLOAT32_CLIP:
        return -_FLOAT32_CLIP
    return fval


def featurize_smiles(
    smiles_list: Sequence[str],
    radius: int = MORGAN_RADIUS,
    n_bits: int = MORGAN_NBITS,
    n_desc: int = TARGET_DESC_DIM,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute Morgan fingerprints and RDKit 2D descriptors for a sequence of SMILES.

    Returns:
        morgan_fp: (M, n_bits) float32
        rdkit_desc: (M, n_desc) float32
        rdkit_names: (n_desc,) unicode str
    """
    m = len(smiles_list)
    desc_specs = get_descriptor_specs(n_desc=n_desc)
    rdkit_names = np.asarray([name for name, _ in desc_specs], dtype=str)
    morgan_fn = _build_morgan_fn(radius=radius, n_bits=n_bits)

    morgan_fp = np.zeros((m, n_bits), dtype=np.float32)
    rdkit_desc = np.zeros((m, n_desc), dtype=np.float32)
    invalid_count = 0

    for i, smi in enumerate(smiles_list):
        smi_str = "" if pd.isna(smi) else str(smi).strip()
        mol = Chem.MolFromSmiles(smi_str) if smi_str else None
        if mol is None:
            invalid_count += 1
            logger.warning("Invalid SMILES at index %d: %r (using zero vector)", i, smi)
            continue

        morgan_fp[i] = morgan_fn(mol)
        for j, (_, fn) in enumerate(desc_specs):
            try:
                raw_val = fn(mol)
            except Exception:
                raw_val = 0.0
            rdkit_desc[i, j] = np.float32(_safe_float(raw_val))

    # Final safety guard ensuring finite float32 arrays.
    morgan_fp = np.nan_to_num(morgan_fp, nan=0.0, posinf=0.0, neginf=0.0).astype(
        np.float32, copy=False
    )
    rdkit_desc = np.nan_to_num(rdkit_desc, nan=0.0, posinf=0.0, neginf=0.0).astype(
        np.float32, copy=False
    )

    if invalid_count > 0:
        logger.warning("Total invalid SMILES encountered: %d / %d", invalid_count, m)

    return morgan_fp, rdkit_desc, rdkit_names


def featurize_master_csv(
    master_csv: Path,
    output_npz: Path,
    radius: int = MORGAN_RADIUS,
    n_bits: int = MORGAN_NBITS,
    n_desc: int = TARGET_DESC_DIM,
) -> Path:
    """Read ``molecules_master.csv``, compute classical features, and write ``.npz``."""
    master_csv = Path(master_csv)
    output_npz = Path(output_npz)
    if not master_csv.exists():
        raise FileNotFoundError(f"Master molecules CSV not found: {master_csv}")

    df = pd.read_csv(master_csv)
    required_cols = {"mol_id", "canonical_smiles"}
    missing = required_cols - set(df.columns)
    if missing:
        raise ValueError(
            f"Missing required columns in {master_csv}: {sorted(missing)}"
        )

    mol_ids = np.asarray(df["mol_id"].astype(str).tolist(), dtype=str)
    smiles_list = df["canonical_smiles"].tolist()

    morgan_fp, rdkit_desc, rdkit_names = featurize_smiles(
        smiles_list, radius=radius, n_bits=n_bits, n_desc=n_desc
    )

    output_npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output_npz,
        mol_ids=mol_ids,
        morgan_fp=morgan_fp,
        rdkit_desc=rdkit_desc,
        rdkit_names=rdkit_names,
    )
    logger.info(
        "Saved classical features to %s: M=%d, morgan_fp=%s, rdkit_desc=%s",
        output_npz,
        len(mol_ids),
        morgan_fp.shape,
        rdkit_desc.shape,
    )
    return output_npz


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compute 2048-bit Morgan fingerprints and 200 RDKit 2D descriptors."
    )
    parser.add_argument(
        "--master-csv",
        type=Path,
        default=DEFAULT_MASTER_CSV,
        help=f"Path to molecules_master.csv (default: {DEFAULT_MASTER_CSV})",
    )
    parser.add_argument(
        "--output-npz",
        type=Path,
        default=DEFAULT_OUTPUT_NPZ,
        help=f"Path to output classical_features.npz (default: {DEFAULT_OUTPUT_NPZ})",
    )
    parser.add_argument("--radius", type=int, default=MORGAN_RADIUS)
    parser.add_argument("--nbits", type=int, default=MORGAN_NBITS)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s"
    )
    args = parse_args(argv)
    featurize_master_csv(
        master_csv=args.master_csv,
        output_npz=args.output_npz,
        radius=args.radius,
        n_bits=args.nbits,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
