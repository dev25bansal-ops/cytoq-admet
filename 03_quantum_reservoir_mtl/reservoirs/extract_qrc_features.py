"""Extract and persist Quantum Reservoir Computing features (SHARED_CONTRACT.md).

Reads `01_data_baselines/artifacts/classical_features.npz` (plus optional
`task_*_seed*.csv` splits for leakage-free train-only fitting) or provided
NumPy arrays, runs:
  1. RydbergQRCEncoder (neutral-atom Rydberg chain, arXiv:2412.06758)
  2. FloquetQRCEncoder (driven-dissipative Floquet QRC, arXiv:2609.11071v2)
  3. MIHamiltonianEncoder (MI-guided 2/3-body Ising, arXiv:2603.03109)
and saves `03_quantum_reservoir_mtl/artifacts/qrc_features.npz` with keys:
  mol_ids, qrc_rydberg, qrc_floquet, mi_hamiltonian,
  rydberg_names, floquet_names, mi_names.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Any, Optional, Sequence

import numpy as np

from .floquet_qrc import FloquetQRCEncoder
from .mi_hamiltonian import MIHamiltonianEncoder
from .rydberg_qrc import RydbergQRCEncoder


_MODULE_DIR = Path(__file__).resolve().parent
_TEAM3_ROOT = _MODULE_DIR.parent
_REPO_ROOT = _TEAM3_ROOT.parent

DEFAULT_CLASSICAL_FEATURES_PATH = (
    _REPO_ROOT / "01_data_baselines" / "artifacts" / "classical_features.npz"
)
DEFAULT_SPLITS_DIR = _REPO_ROOT / "01_data_baselines" / "artifacts"
DEFAULT_OUTPUT_PATH = _TEAM3_ROOT / "artifacts" / "qrc_features.npz"


def _build_combined_features(
    morgan_fp: np.ndarray,
    rdkit_desc: Optional[np.ndarray] = None,
    rdkit_names: Optional[Sequence[str]] = None,
) -> tuple[np.ndarray, list[str]]:
    fp = np.asarray(morgan_fp, dtype=np.float32)
    if fp.ndim != 2:
        raise ValueError(f"morgan_fp must be 2D, got shape {fp.shape}")
    names = [f"morgan_{i}" for i in range(fp.shape[1])]

    if rdkit_desc is None:
        return fp, names

    desc = np.asarray(rdkit_desc, dtype=np.float32)
    if desc.ndim != 2 or desc.shape[0] != fp.shape[0]:
        raise ValueError(
            f"rdkit_desc shape {desc.shape} incompatible with morgan_fp shape {fp.shape}"
        )
    if rdkit_names is not None and len(rdkit_names) == desc.shape[1]:
        desc_names = [str(n) for n in rdkit_names]
    else:
        desc_names = [f"rdkit_{i}" for i in range(desc.shape[1])]

    combined = np.hstack([fp, desc]).astype(np.float32)
    return combined, names + desc_names


def _load_split_train_mask(
    mol_ids: np.ndarray,
    split_csv: Optional[Path] = None,
    splits_dir: Optional[Path] = None,
    split_seed: int = 1,
) -> tuple[np.ndarray, Optional[np.ndarray]]:
    """Derive leakage-free train_mask (and optional primary y) from TDC split CSVs."""
    mol_id_list = [str(m) for m in mol_ids]
    id_to_pos = {mid: idx for idx, mid in enumerate(mol_id_list)}
    n_mols = len(mol_id_list)

    csv_paths: list[Path] = []
    if split_csv is not None:
        p = Path(split_csv)
        if p.exists():
            csv_paths = [p]
    elif splits_dir is not None and Path(splits_dir).exists():
        csv_paths = sorted(Path(splits_dir).glob(f"task_*_seed{split_seed}.csv"))

    if not csv_paths:
        return np.ones(n_mols, dtype=bool), None

    # A molecule is eligible for fitting only if it is in `train` in at least one
    # split file and NEVER in `valid` or `test` in any loaded split file.
    ever_train = np.zeros(n_mols, dtype=bool)
    ever_eval = np.zeros(n_mols, dtype=bool)
    y_primary = np.full(n_mols, np.nan, dtype=np.float64)

    for csv_idx, path in enumerate(csv_paths):
        with open(path, "r", encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f)
            for row in reader:
                mid = row.get("mol_id")
                if mid not in id_to_pos:
                    continue
                pos = id_to_pos[mid]
                sp_val = (row.get("split") or "").strip().lower()
                if sp_val == "train":
                    ever_train[pos] = True
                    if csv_idx == 0:
                        try:
                            y_primary[pos] = float(row["y"])
                        except (KeyError, TypeError, ValueError):
                            pass
                elif sp_val in ("valid", "val", "test"):
                    ever_eval[pos] = True

    train_mask = ever_train & (~ever_eval)
    if not np.any(train_mask):
        # Fallback if all molecules appear in some eval split across different tasks:
        # use the primary task's train split strictly.
        train_mask = np.zeros(n_mols, dtype=bool)
        with open(csv_paths[0], "r", encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f)
            for row in reader:
                mid = row.get("mol_id")
                if mid in id_to_pos and (row.get("split") or "").strip().lower() == "train":
                    train_mask[id_to_pos[mid]] = True

    if not np.any(train_mask):
        return np.ones(n_mols, dtype=bool), None

    y_out = y_primary if np.any(np.isfinite(y_primary[train_mask])) else None
    return train_mask, y_out


def generate_synthetic_classical_features(
    n_molecules: int = 40,
    n_morgan: int = 2048,
    n_rdkit: int = 200,
    seed: int = 42,
) -> dict[str, np.ndarray]:
    """Generate synthetic classical features matching `classical_features.npz` schema."""
    rng = np.random.default_rng(seed)
    mol_ids = np.array([f"MOL_{i:05d}" for i in range(n_molecules)])
    morgan_fp = (rng.random((n_molecules, n_morgan)) < 0.12).astype(np.float32)
    rdkit_desc = rng.normal(0.0, 1.0, size=(n_molecules, n_rdkit)).astype(np.float32)
    rdkit_names = np.array([f"rdkit_desc_{j:03d}" for j in range(n_rdkit)])
    return {
        "mol_ids": mol_ids,
        "morgan_fp": morgan_fp,
        "rdkit_desc": rdkit_desc,
        "rdkit_names": rdkit_names,
    }


def extract_qrc_features(
    mol_ids: np.ndarray,
    morgan_fp: np.ndarray,
    rdkit_desc: Optional[np.ndarray] = None,
    rdkit_names: Optional[Sequence[str]] = None,
    train_mask: Optional[np.ndarray] = None,
    y_train: Optional[np.ndarray] = None,
    rydberg_encoder: Optional[RydbergQRCEncoder] = None,
    floquet_encoder: Optional[FloquetQRCEncoder] = None,
    mi_encoder: Optional[MIHamiltonianEncoder] = None,
    random_state: int = 42,
) -> dict[str, Any]:
    """Fit all three quantum reservoir encoders on train_mask and transform all molecules."""
    mol_ids_arr = np.asarray(mol_ids).astype(str)
    X_all, feat_names = _build_combined_features(
        morgan_fp=morgan_fp,
        rdkit_desc=rdkit_desc,
        rdkit_names=rdkit_names,
    )
    n_mols = X_all.shape[0]
    if len(mol_ids_arr) != n_mols:
        raise ValueError(
            f"mol_ids length ({len(mol_ids_arr)}) != feature rows ({n_mols})"
        )

    if train_mask is None:
        mask = np.ones(n_mols, dtype=bool)
    else:
        mask = np.asarray(train_mask, dtype=bool)
        if mask.shape != (n_mols,):
            raise ValueError(f"train_mask shape {mask.shape} != ({n_mols},)")
        if not np.any(mask):
            raise ValueError("train_mask must contain at least one True entry")

    X_fit = X_all[mask]
    y_fit: Optional[np.ndarray] = None
    if y_train is not None:
        y_arr = np.asarray(y_train)
        if len(y_arr) == n_mols:
            y_fit = y_arr[mask]
        elif len(y_arr) == int(np.sum(mask)):
            y_fit = y_arr
        else:
            raise ValueError(
                f"y_train length ({len(y_arr)}) must match n_mols ({n_mols}) or sum(train_mask) ({int(np.sum(mask))})"
            )

    ryd = rydberg_encoder or RydbergQRCEncoder(random_state=random_state)
    flq = floquet_encoder or FloquetQRCEncoder(random_state=random_state)
    mi = mi_encoder or MIHamiltonianEncoder(random_state=random_state)

    ryd.fit(X_fit, y=y_fit, feature_names=feat_names)
    flq.fit(X_fit, y=y_fit, feature_names=feat_names)
    mi.fit(X_fit, y=y_fit, feature_names=feat_names)

    qrc_rydberg = ryd.transform(X_all).astype(np.float32)
    qrc_floquet = flq.transform(X_all).astype(np.float32)
    mi_hamiltonian = mi.transform(X_all).astype(np.float32)

    return {
        "mol_ids": mol_ids_arr,
        "qrc_rydberg": qrc_rydberg,
        "qrc_floquet": qrc_floquet,
        "mi_hamiltonian": mi_hamiltonian,
        "rydberg_names": np.asarray(ryd.feature_names_out_, dtype=str),
        "floquet_names": np.asarray(flq.feature_names_out_, dtype=str),
        "mi_names": np.asarray(mi.feature_names_out_, dtype=str),
    }


def extract_and_save_qrc_features(
    classical_features_path: Optional[Path | str] = DEFAULT_CLASSICAL_FEATURES_PATH,
    output_path: Path | str = DEFAULT_OUTPUT_PATH,
    split_csv: Optional[Path | str] = None,
    splits_dir: Optional[Path | str] = DEFAULT_SPLITS_DIR,
    split_seed: int = 1,
    synthetic_data: Optional[dict[str, np.ndarray]] = None,
    use_synthetic_if_missing: bool = False,
    rydberg_qubits: int = 10,
    floquet_qubits: int = 8,
    mi_sites: int = 8,
    random_state: int = 42,
) -> dict[str, Any]:
    """Load classical features (or synthetic arrays), extract QRC features, and save NPZ."""
    if synthetic_data is not None:
        data = synthetic_data
    else:
        cf_path = Path(classical_features_path) if classical_features_path is not None else DEFAULT_CLASSICAL_FEATURES_PATH
        if cf_path.exists():
            with np.load(cf_path, allow_pickle=False) as npz:
                data = {k: npz[k] for k in npz.files}
        elif use_synthetic_if_missing:
            data = generate_synthetic_classical_features(seed=random_state)
        else:
            raise FileNotFoundError(
                f"Classical features archive not found at {cf_path}. "
                "Wait for Team 1 export or pass synthetic_data / use_synthetic_if_missing=True."
            )

    mol_ids = data["mol_ids"]
    morgan_fp = data["morgan_fp"]
    rdkit_desc = data["rdkit_desc"] if "rdkit_desc" in data else None
    rdkit_names = data["rdkit_names"] if "rdkit_names" in data else None

    if synthetic_data is not None:
        train_mask = np.ones(len(mol_ids), dtype=bool)
        y_train = None
    else:
        train_mask, y_train = _load_split_train_mask(
            mol_ids,
            split_csv=Path(split_csv) if split_csv is not None else None,
            splits_dir=Path(splits_dir) if splits_dir is not None else None,
            split_seed=split_seed,
        )

    ryd_enc = RydbergQRCEncoder(n_qubits=rydberg_qubits, random_state=random_state)
    flq_enc = FloquetQRCEncoder(n_qubits=floquet_qubits, random_state=random_state)
    mi_enc = MIHamiltonianEncoder(n_sites=mi_sites, random_state=random_state)

    result = extract_qrc_features(
        mol_ids=mol_ids,
        morgan_fp=morgan_fp,
        rdkit_desc=rdkit_desc,
        rdkit_names=rdkit_names,
        train_mask=train_mask,
        y_train=y_train,
        rydberg_encoder=ryd_enc,
        floquet_encoder=flq_enc,
        mi_encoder=mi_enc,
        random_state=random_state,
    )

    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_path, **result)
    return result


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Extract Rydberg, Floquet, and MI-Hamiltonian QRC features."
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=DEFAULT_CLASSICAL_FEATURES_PATH,
        help="Path to classical_features.npz",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT_PATH,
        help="Path to write qrc_features.npz",
    )
    parser.add_argument(
        "--split-csv",
        type=Path,
        default=None,
        help="Optional task_*_seed*.csv for leakage-free train-only fitting",
    )
    parser.add_argument(
        "--splits-dir",
        type=Path,
        default=DEFAULT_SPLITS_DIR,
        help="Directory containing task_*_seed*.csv splits",
    )
    parser.add_argument("--split-seed", type=int, default=1)
    parser.add_argument("--rydberg-qubits", type=int, default=10)
    parser.add_argument("--floquet-qubits", type=int, default=8)
    parser.add_argument("--mi-sites", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--synthetic-if-missing",
        action="store_true",
        help="Use synthetic features if classical_features.npz is absent",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    res = extract_and_save_qrc_features(
        classical_features_path=args.input,
        output_path=args.output,
        split_csv=args.split_csv,
        splits_dir=args.splits_dir,
        split_seed=args.split_seed,
        use_synthetic_if_missing=args.synthetic_if_missing,
        rydberg_qubits=args.rydberg_qubits,
        floquet_qubits=args.floquet_qubits,
        mi_sites=args.mi_sites,
        random_state=args.seed,
    )
    print(
        f"Saved QRC features to {args.output}: "
        f"M={len(res['mol_ids'])}, "
        f"qrc_rydberg={res['qrc_rydberg'].shape}, "
        f"qrc_floquet={res['qrc_floquet'].shape}, "
        f"mi_hamiltonian={res['mi_hamiltonian'].shape}"
    )
