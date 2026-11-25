"""Cross-team artifact schema validator for CytoQ-ADMET (SHARED_CONTRACT.md).

Validates every artifact across Teams 1-4:
  - Team 1: `molecules_master.csv`, `task_<name>_seed<1..5>.csv`,
            `classical_features.npz`, `classical_baselines.json`
  - Team 2: `qc_sqd_features.npz`, `sqd_benchmarks.json`
  - Team 3: `qrc_features.npz`, `ablation_results.json`
  - Team 4: generated slide chart PNGs, qBraid execution JSON, roadmap JSON/MD

Can be imported as a Python API (`audit_workspace(...)`) or invoked via CLI.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass, field
import json
import math
from pathlib import Path
import sys
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple

import numpy as np
import pandas as pd

try:
    from rdkit import Chem
    from rdkit.Chem.Scaffolds import MurckoScaffold

    _HAS_RDKIT = True
except ImportError:
    Chem = None  # type: ignore
    MurckoScaffold = None  # type: ignore
    _HAS_RDKIT = False


CANONICAL_TASKS: Dict[str, Dict[str, str]] = {
    "CYP3A4_Substrate_CarbonMangels": {"task_type": "binary", "metric": "auroc"},
    "CYP2C9_Substrate_CarbonMangels": {"task_type": "binary", "metric": "auprc"},
    "CYP2D6_Substrate_CarbonMangels": {"task_type": "binary", "metric": "auprc"},
    "Half_Life_Obach": {"task_type": "regression", "metric": "spearman"},
    "Clearance_Hepatocyte_AZ": {"task_type": "regression", "metric": "spearman"},
    "Clearance_Microsome_AZ": {"task_type": "regression", "metric": "spearman"},
}

CANONICAL_SEEDS: Tuple[int, ...] = (1, 2, 3, 4, 5)
VALID_SPLITS: frozenset[str] = frozenset({"train", "valid", "test"})
EXPECTED_ABLATION_TIERS: Tuple[str, ...] = (
    "classical_anchor",
    "classical_qw_mtl",
    "classical_plus_qc_sqd",
    "classical_plus_qrc",
    "cytoq_mtl_full",
)
PNG_MAGIC = b"\x89PNG\r\n\x1a\n"


@dataclass
class CheckResult:
    name: str
    passed: bool
    details: Dict[str, Any] = field(default_factory=dict)
    errors: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)


@dataclass
class AuditReport:
    root_dir: str
    passed: bool
    checks: List[CheckResult] = field(default_factory=list)

    @property
    def errors(self) -> List[str]:
        out: List[str] = []
        for c in self.checks:
            for e in c.errors:
                out.append(f"[{c.name}] {e}")
        return out

    @property
    def warnings(self) -> List[str]:
        out: List[str] = []
        for c in self.checks:
            for w in c.warnings:
                out.append(f"[{c.name}] {w}")
        return out

    def to_dict(self) -> Dict[str, Any]:
        return {
            "root_dir": self.root_dir,
            "passed": self.passed,
            "num_checks": len(self.checks),
            "num_passed": sum(1 for c in self.checks if c.passed),
            "num_failed": sum(1 for c in self.checks if not c.passed),
            "errors": self.errors,
            "warnings": self.warnings,
            "checks": [asdict(c) for c in self.checks],
        }


def _check_str_array(arr: np.ndarray, label: str, errors: List[str]) -> None:
    if arr.dtype.kind not in ("U", "S", "O"):
        errors.append(f"{label} must have string dtype, got {arr.dtype}")


def validate_master_csv(path: Path) -> Tuple[CheckResult, List[str]]:
    """Validate `molecules_master.csv` and return (CheckResult, ordered_mol_ids)."""
    errors: List[str] = []
    warnings: List[str] = []
    details: Dict[str, Any] = {"path": str(path)}
    mol_ids: List[str] = []

    if not path.is_file():
        errors.append(f"Missing file: {path}")
        return CheckResult("molecules_master.csv", False, details, errors, warnings), mol_ids

    df = pd.read_csv(path)
    expected_cols = ["mol_id", "canonical_smiles", "inchikey"]
    missing = [c for c in expected_cols if c not in df.columns]
    if missing:
        errors.append(f"Missing required columns: {missing}")
        return CheckResult("molecules_master.csv", False, details, errors, warnings), mol_ids

    if df.empty:
        errors.append("molecules_master.csv is empty (0 rows)")
        return CheckResult("molecules_master.csv", False, details, errors, warnings), mol_ids

    for col in expected_cols:
        if df[col].isna().any():
            n_na = int(df[col].isna().sum())
            errors.append(f"Column '{col}' contains {n_na} NaN/null values")

    mol_ids = df["mol_id"].astype(str).tolist()
    if len(set(mol_ids)) != len(mol_ids):
        errors.append("Duplicate mol_id entries found in molecules_master.csv")

    inchikeys = df["inchikey"].astype(str).tolist()
    if len(set(inchikeys)) != len(inchikeys):
        warnings.append("Duplicate inchikey entries detected in molecules_master.csv")

    if _HAS_RDKIT:
        invalid_smiles = 0
        for smi in df["canonical_smiles"].astype(str):
            if Chem.MolFromSmiles(smi) is None:
                invalid_smiles += 1
        if invalid_smiles > 0:
            errors.append(f"Found {invalid_smiles} invalid SMILES in molecules_master.csv")

    details["num_molecules"] = len(mol_ids)
    return CheckResult("molecules_master.csv", len(errors) == 0, details, errors, warnings), mol_ids


def validate_task_csv(
    path: Path,
    task_name: str,
    master_mol_id_set: Optional[Set[str]] = None,
    check_scaffold_leakage: bool = True,
) -> CheckResult:
    """Validate one `task_<name>_seed<s>.csv` file against SHARED_CONTRACT.md."""
    name = path.name
    errors: List[str] = []
    warnings: List[str] = []
    details: Dict[str, Any] = {"path": str(path), "task": task_name}

    if not path.is_file():
        errors.append(f"Missing task split file: {path}")
        return CheckResult(name, False, details, errors, warnings)

    df = pd.read_csv(path)
    required = ["mol_id", "canonical_smiles", "y", "split"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        errors.append(f"Missing columns: {missing}")
        return CheckResult(name, False, details, errors, warnings)

    if df.empty:
        errors.append("Task CSV has 0 rows")
        return CheckResult(name, False, details, errors, warnings)

    splits = df["split"].astype(str).str.strip().str.lower()
    bad_splits = set(splits.unique()) - VALID_SPLITS
    if bad_splits:
        errors.append(f"Invalid split labels {sorted(bad_splits)}; expected subset of {sorted(VALID_SPLITS)}")

    # Split completeness & cross-split mol_id leakage
    split_counts = {s: int((splits == s).sum()) for s in ("train", "valid", "test")}
    details["split_counts"] = split_counts
    for s_name, cnt in split_counts.items():
        if cnt == 0:
            warnings.append(f"Split '{s_name}' has 0 rows")

    mol_ids = df["mol_id"].astype(str)
    if mol_ids.nunique() != len(mol_ids):
        errors.append("Duplicate mol_id within task CSV (cross-split or intra-split duplicate)")

    if master_mol_id_set is not None:
        unknown = set(mol_ids.tolist()) - master_mol_id_set
        if unknown:
            errors.append(f"{len(unknown)} mol_ids missing from molecules_master.csv (e.g. {sorted(unknown)[:3]})")

    y_num = pd.to_numeric(df["y"], errors="coerce")
    if y_num.isna().any() or not np.all(np.isfinite(y_num.to_numpy(dtype=np.float64))):
        errors.append("Target column 'y' contains non-numeric or non-finite values")
    elif task_name in CANONICAL_TASKS and CANONICAL_TASKS[task_name]["task_type"] == "binary":
        unique_y = set(y_num.to_numpy(dtype=np.float64).tolist())
        if not unique_y.issubset({0.0, 1.0}):
            errors.append(f"Binary task has non-binary labels: {sorted(unique_y)}")

    if check_scaffold_leakage and _HAS_RDKIT and not errors:
        scaf_by_split: Dict[str, Set[str]] = {"train": set(), "valid": set(), "test": set()}
        for smi, sp in zip(df["canonical_smiles"].astype(str), splits):
            mol = Chem.MolFromSmiles(smi)
            if mol is not None and sp in scaf_by_split:
                scaf = MurckoScaffold.MurckoScaffoldSmiles(mol=mol, includeChirality=False)
                scaf_by_split[sp].add(scaf)
        # Note: acyclic molecules share empty scaffold ""; only check non-empty Murcko ring scaffolds
        for s_set in scaf_by_split.values():
            s_set.discard("")
        tr_va = scaf_by_split["train"] & scaf_by_split["valid"]
        tr_te = scaf_by_split["train"] & scaf_by_split["test"]
        va_te = scaf_by_split["valid"] & scaf_by_split["test"]
        overlap = len(tr_va) + len(tr_te) + len(va_te)
        details["nonempty_scaffold_overlap"] = overlap
        if overlap > 0:
            warnings.append(
                f"Detected {overlap} shared non-empty Murcko scaffolds across splits "
                f"(train-valid={len(tr_va)}, train-test={len(tr_te)}, valid-test={len(va_te)})"
            )

    details["num_rows"] = len(df)
    return CheckResult(name, len(errors) == 0, details, errors, warnings)


def validate_classical_features_npz(
    path: Path,
    expected_mol_ids: Optional[Sequence[str]] = None,
) -> CheckResult:
    """Validate `classical_features.npz` against SHARED_CONTRACT.md."""
    errors: List[str] = []
    warnings: List[str] = []
    details: Dict[str, Any] = {"path": str(path)}

    if not path.is_file():
        errors.append(f"Missing file: {path}")
        return CheckResult("classical_features.npz", False, details, errors, warnings)

    with np.load(path, allow_pickle=False) as data:
        required = {"mol_ids", "morgan_fp", "rdkit_desc", "rdkit_names"}
        missing = required - set(data.files)
        if missing:
            errors.append(f"Missing NPZ keys: {sorted(missing)}")
            return CheckResult("classical_features.npz", False, details, errors, warnings)

        mol_ids = data["mol_ids"]
        morgan_fp = data["morgan_fp"]
        rdkit_desc = data["rdkit_desc"]
        rdkit_names = data["rdkit_names"]

        _check_str_array(mol_ids, "mol_ids", errors)
        _check_str_array(rdkit_names, "rdkit_names", errors)

        if mol_ids.ndim != 1:
            errors.append(f"mol_ids must be 1D, got {mol_ids.shape}")
        m = int(mol_ids.shape[0])

        if morgan_fp.shape != (m, 2048):
            errors.append(f"morgan_fp shape {morgan_fp.shape} != expected ({m}, 2048)")
        if morgan_fp.dtype != np.float32:
            errors.append(f"morgan_fp dtype {morgan_fp.dtype} != float32")
        if not np.all(np.isfinite(morgan_fp)):
            errors.append("morgan_fp contains NaN/Inf")
        elif not np.all((morgan_fp == 0.0) | (morgan_fp == 1.0)):
            warnings.append("morgan_fp contains values outside {0.0, 1.0}")

        if rdkit_desc.shape != (m, 200):
            errors.append(f"rdkit_desc shape {rdkit_desc.shape} != expected ({m}, 200)")
        if rdkit_desc.dtype != np.float32:
            errors.append(f"rdkit_desc dtype {rdkit_desc.dtype} != float32")
        if not np.all(np.isfinite(rdkit_desc)):
            errors.append("rdkit_desc contains NaN/Inf")

        if rdkit_names.shape != (200,):
            errors.append(f"rdkit_names shape {rdkit_names.shape} != expected (200,)")

        if expected_mol_ids is not None:
            actual_ids = [str(x) for x in mol_ids.tolist()]
            if actual_ids != list(expected_mol_ids):
                if set(actual_ids) != set(expected_mol_ids):
                    errors.append("mol_ids set does not match molecules_master.csv")
                else:
                    warnings.append("mol_ids order differs from molecules_master.csv")

        details["num_molecules"] = m
        details["morgan_shape"] = list(morgan_fp.shape)
        details["rdkit_shape"] = list(rdkit_desc.shape)

    return CheckResult("classical_features.npz", len(errors) == 0, details, errors, warnings)


def validate_classical_baselines_json(
    path: Path,
    expected_tasks: Optional[Iterable[str]] = None,
) -> CheckResult:
    """Validate `classical_baselines.json`."""
    errors: List[str] = []
    warnings: List[str] = []
    details: Dict[str, Any] = {"path": str(path)}

    if not path.is_file():
        errors.append(f"Missing file: {path}")
        return CheckResult("classical_baselines.json", False, details, errors, warnings)

    payload = json.loads(path.read_text(encoding="utf-8"))
    if "tasks" not in payload or not isinstance(payload["tasks"], dict):
        errors.append("Missing 'tasks' dictionary")
        return CheckResult("classical_baselines.json", False, details, errors, warnings)

    req_tasks = list(expected_tasks) if expected_tasks is not None else list(CANONICAL_TASKS.keys())
    missing_tasks = [t for t in req_tasks if t not in payload["tasks"]]
    if missing_tasks:
        errors.append(f"Missing tasks in classical_baselines.json: {missing_tasks}")

    for t_name, t_entry in payload["tasks"].items():
        models = t_entry.get("models", {})
        if not models:
            errors.append(f"Task '{t_name}' has no evaluated models")
            continue
        for m_name, m_entry in models.items():
            full_mean = m_entry.get("full_test_mean")
            if full_mean is not None and not math.isfinite(float(full_mean)):
                errors.append(f"{t_name}/{m_name} full_test_mean is not finite")
            fracs = m_entry.get("fractions", {})
            if not fracs:
                warnings.append(f"{t_name}/{m_name} missing low-data 'fractions'")

    details["num_tasks"] = len(payload["tasks"])
    return CheckResult("classical_baselines.json", len(errors) == 0, details, errors, warnings)


def validate_qc_sqd_features_npz(
    path: Path,
    expected_mol_ids: Optional[Sequence[str]] = None,
) -> CheckResult:
    """Validate `qc_sqd_features.npz` against SHARED_CONTRACT.md."""
    errors: List[str] = []
    warnings: List[str] = []
    details: Dict[str, Any] = {"path": str(path)}

    if not path.is_file():
        errors.append(f"Missing file: {path}")
        return CheckResult("qc_sqd_features.npz", False, details, errors, warnings)

    with np.load(path, allow_pickle=False) as data:
        required = {"mol_ids", "qc_features", "qc_mask", "qc_names"}
        missing = required - set(data.files)
        if missing:
            errors.append(f"Missing NPZ keys: {sorted(missing)}")
            return CheckResult("qc_sqd_features.npz", False, details, errors, warnings)

        mol_ids = data["mol_ids"]
        qc_features = data["qc_features"]
        qc_mask = data["qc_mask"]
        qc_names = data["qc_names"]

        _check_str_array(mol_ids, "mol_ids", errors)
        _check_str_array(qc_names, "qc_names", errors)

        if mol_ids.ndim != 1 or qc_names.ndim != 1:
            errors.append(f"Expected 1D mol_ids/qc_names, got {mol_ids.shape}, {qc_names.shape}")

        m, f_qc = int(mol_ids.shape[0]), int(qc_names.shape[0])
        if qc_features.shape != (m, f_qc):
            errors.append(f"qc_features shape {qc_features.shape} != expected ({m}, {f_qc})")
        if qc_mask.shape != (m, f_qc):
            errors.append(f"qc_mask shape {qc_mask.shape} != expected ({m}, {f_qc})")
        if qc_features.dtype != np.float32:
            errors.append(f"qc_features dtype {qc_features.dtype} != float32")
        if qc_mask.dtype != np.uint8:
            errors.append(f"qc_mask dtype {qc_mask.dtype} != uint8")
        if not np.all(np.isfinite(qc_features)):
            errors.append("qc_features contains NaN/Inf")
        unique_mask = set(np.unique(qc_mask).tolist())
        if not unique_mask.issubset({0, 1}):
            errors.append(f"qc_mask contains non-binary entries: {unique_mask}")

        if expected_mol_ids is not None:
            actual_ids = [str(x) for x in mol_ids.tolist()]
            if set(actual_ids) != set(expected_mol_ids):
                errors.append("mol_ids set in qc_sqd_features.npz does not match molecules_master.csv")

        details["shape"] = [m, f_qc]
        details["mask_valid_fraction"] = float(np.mean(qc_mask)) if qc_mask.size else 0.0

    return CheckResult("qc_sqd_features.npz", len(errors) == 0, details, errors, warnings)


def validate_sqd_benchmarks_json(path: Path) -> CheckResult:
    """Validate `sqd_benchmarks.json`."""
    errors: List[str] = []
    warnings: List[str] = []
    details: Dict[str, Any] = {"path": str(path)}

    if not path.is_file():
        errors.append(f"Missing file: {path}")
        return CheckResult("sqd_benchmarks.json", False, details, errors, warnings)

    payload = json.loads(path.read_text(encoding="utf-8"))
    benchmarks = payload.get("benchmarks", [])
    if not isinstance(benchmarks, list) or len(benchmarks) == 0:
        errors.append("sqd_benchmarks.json contains no benchmark entries")
        return CheckResult("sqd_benchmarks.json", False, details, errors, warnings)

    for entry in benchmarks:
        name = entry.get("name", "unknown")
        for key in ("e_hf_scf", "e_casci", "e_sqd"):
            val = entry.get(key)
            if val is None or not math.isfinite(float(val)):
                errors.append(f"Benchmark '{name}' has non-finite {key}={val}")

    details["num_benchmarks"] = len(benchmarks)
    details["num_spin_gaps"] = len(payload.get("spin_gaps", []))
    return CheckResult("sqd_benchmarks.json", len(errors) == 0, details, errors, warnings)


def validate_qrc_features_npz(
    path: Path,
    expected_mol_ids: Optional[Sequence[str]] = None,
) -> CheckResult:
    """Validate `qrc_features.npz` against SHARED_CONTRACT.md."""
    errors: List[str] = []
    warnings: List[str] = []
    details: Dict[str, Any] = {"path": str(path)}

    if not path.is_file():
        errors.append(f"Missing file: {path}")
        return CheckResult("qrc_features.npz", False, details, errors, warnings)

    with np.load(path, allow_pickle=False) as data:
        required = {"mol_ids", "qrc_rydberg", "qrc_floquet", "mi_hamiltonian"}
        missing = required - set(data.files)
        if missing:
            errors.append(f"Missing NPZ keys: {sorted(missing)}")
            return CheckResult("qrc_features.npz", False, details, errors, warnings)

        mol_ids = data["mol_ids"]
        _check_str_array(mol_ids, "mol_ids", errors)
        if mol_ids.ndim != 1:
            errors.append(f"mol_ids must be 1D, got {mol_ids.shape}")
        m = int(mol_ids.shape[0])

        for key in ("qrc_rydberg", "qrc_floquet", "mi_hamiltonian"):
            arr = data[key]
            if arr.ndim != 2 or arr.shape[0] != m or arr.shape[1] == 0:
                errors.append(f"{key} shape {arr.shape} invalid for M={m}")
            if arr.dtype != np.float32:
                errors.append(f"{key} dtype {arr.dtype} != float32")
            if not np.all(np.isfinite(arr)):
                errors.append(f"{key} contains NaN/Inf")
            details[f"{key}_shape"] = list(arr.shape)

        if expected_mol_ids is not None:
            actual_ids = [str(x) for x in mol_ids.tolist()]
            if set(actual_ids) != set(expected_mol_ids):
                errors.append("mol_ids set in qrc_features.npz does not match molecules_master.csv")

    return CheckResult("qrc_features.npz", len(errors) == 0, details, errors, warnings)


def validate_ablation_results_json(
    path: Path,
    expected_tasks: Optional[Iterable[str]] = None,
) -> CheckResult:
    """Validate `ablation_results.json` against SHARED_CONTRACT.md."""
    errors: List[str] = []
    warnings: List[str] = []
    details: Dict[str, Any] = {"path": str(path)}

    if not path.is_file():
        errors.append(f"Missing file: {path}")
        return CheckResult("ablation_results.json", False, details, errors, warnings)

    payload = json.loads(path.read_text(encoding="utf-8"))
    for key in (
        "ablation_tiers",
        "learning_curves",
        "shap_attribution",
        "matched_regularization_audit",
        "paired_bootstrap_audit",
    ):
        if key not in payload:
            errors.append(f"Missing required top-level key '{key}'")

    tiers = payload.get("ablation_tiers", {})
    missing_tiers = [t for t in EXPECTED_ABLATION_TIERS if t not in tiers]
    if missing_tiers:
        errors.append(f"Missing ablation tiers: {missing_tiers}")

    req_tasks = list(expected_tasks) if expected_tasks is not None else list(CANONICAL_TASKS.keys())
    for tier_name, tier_val in tiers.items():
        t_dict = tier_val.get("tasks", {})
        for t_name in req_tasks:
            if t_name not in t_dict:
                errors.append(f"Tier '{tier_name}' missing task '{t_name}'")
            else:
                mean_v = t_dict[t_name].get("mean")
                if mean_v is None or not math.isfinite(float(mean_v)):
                    errors.append(f"Tier '{tier_name}' task '{t_name}' has non-finite mean={mean_v}")

    reg_audit = payload.get("matched_regularization_audit", {})
    if reg_audit and not reg_audit.get("all_tiers_matched", False):
        errors.append("matched_regularization_audit.all_tiers_matched is False")

    details["dataset_source"] = payload.get("dataset_source")
    details["n_molecules"] = payload.get("n_molecules")
    details["tiers"] = list(tiers.keys())
    return CheckResult("ablation_results.json", len(errors) == 0, details, errors, warnings)


def validate_pitch_outputs(
    charts_dir: Optional[Path] = None,
    qbraid_json: Optional[Path] = None,
    roadmap_json: Optional[Path] = None,
) -> CheckResult:
    """Validate optional Team 4 outputs (PNG charts, qBraid dry-run/live JSON, roadmap JSON)."""
    errors: List[str] = []
    warnings: List[str] = []
    details: Dict[str, Any] = {}

    if charts_dir is not None:
        expected_pngs = (
            "tdc_leaderboard_comparison.png",
            "low_data_learning_curves.png",
            "shap_quantum_attributions.png",
        )
        for png_name in expected_pngs:
            p = charts_dir / png_name
            if not p.is_file():
                errors.append(f"Missing chart PNG: {p}")
            else:
                raw = p.read_bytes()
                if not raw.startswith(PNG_MAGIC) or len(raw) < 5_000:
                    errors.append(f"Invalid or tiny PNG ({len(raw)} bytes): {p}")
        details["charts_dir"] = str(charts_dir)

    if qbraid_json is not None:
        if not qbraid_json.is_file():
            errors.append(f"Missing qBraid execution JSON: {qbraid_json}")
        else:
            qp = json.loads(qbraid_json.read_text(encoding="utf-8"))
            if qp.get("project") != "CytoQ-ADMET":
                errors.append(f"Unexpected project in {qbraid_json}: {qp.get('project')}")
            details["qbraid_execution_mode"] = qp.get("execution_mode")

    if roadmap_json is not None:
        if not roadmap_json.is_file():
            errors.append(f"Missing resource roadmap JSON: {roadmap_json}")
        else:
            rp = json.loads(roadmap_json.read_text(encoding="utf-8"))
            if "monotonic_scaling_summary" not in rp:
                errors.append(f"Missing 'monotonic_scaling_summary' in {roadmap_json}")
            details["roadmap_eras"] = len(rp.get("monotonic_scaling_summary", []))

    return CheckResult("team4_pitch_outputs", len(errors) == 0, details, errors, warnings)


def audit_workspace(
    root_dir: Path,
    seeds: Sequence[int] = CANONICAL_SEEDS,
    tasks: Optional[Sequence[str]] = None,
    check_team4: bool = True,
    charts_dir: Optional[Path] = None,
    qbraid_json: Optional[Path] = None,
    roadmap_json: Optional[Path] = None,
) -> AuditReport:
    """Run full cross-team schema audit over a CytoQ-ADMET workspace root."""
    root = Path(root_dir)
    selected_tasks = list(tasks) if tasks is not None else list(CANONICAL_TASKS.keys())
    checks: List[CheckResult] = []

    t1_dir = root / "01_data_baselines" / "artifacts"
    t2_dir = root / "02_quantum_chemistry_sqd" / "artifacts"
    t3_dir = root / "03_quantum_reservoir_mtl" / "artifacts"

    master_res, master_ids = validate_master_csv(t1_dir / "molecules_master.csv")
    checks.append(master_res)
    master_id_set = set(master_ids) if master_ids else None

    for t_name in selected_tasks:
        for s in seeds:
            csv_path = t1_dir / f"task_{t_name}_seed{s}.csv"
            checks.append(validate_task_csv(csv_path, t_name, master_mol_id_set=master_id_set))

    checks.append(
        validate_classical_features_npz(t1_dir / "classical_features.npz", expected_mol_ids=master_ids or None)
    )
    checks.append(
        validate_classical_baselines_json(t1_dir / "classical_baselines.json", expected_tasks=selected_tasks)
    )
    checks.append(
        validate_qc_sqd_features_npz(t2_dir / "qc_sqd_features.npz", expected_mol_ids=master_ids or None)
    )
    checks.append(validate_sqd_benchmarks_json(t2_dir / "sqd_benchmarks.json"))
    checks.append(
        validate_qrc_features_npz(t3_dir / "qrc_features.npz", expected_mol_ids=master_ids or None)
    )
    checks.append(
        validate_ablation_results_json(t3_dir / "ablation_results.json", expected_tasks=selected_tasks)
    )

    if check_team4:
        c_dir = charts_dir if charts_dir is not None else (root / "04_pitch_roadmap" / "slides_content" / "charts")
        q_json = qbraid_json if qbraid_json is not None else (root / "04_pitch_roadmap" / "qbraid" / "qbraid_dry_run.json")
        r_json = roadmap_json if roadmap_json is not None else (root / "04_pitch_roadmap" / "qbraid" / "resource_roadmap.json")
        checks.append(validate_pitch_outputs(charts_dir=c_dir, qbraid_json=q_json, roadmap_json=r_json))

    passed = all(c.passed for c in checks)
    return AuditReport(root_dir=str(root), passed=passed, checks=checks)


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Validate CytoQ-ADMET cross-team artifacts against SHARED_CONTRACT.md.")
    parser.add_argument(
        "--root",
        type=Path,
        default=Path(__file__).resolve().parents[1],
        help="Workspace root containing 01_data_baselines/, 02_quantum_chemistry_sqd/, 03_quantum_reservoir_mtl/.",
    )
    parser.add_argument("--seeds", nargs="+", type=int, default=list(CANONICAL_SEEDS))
    parser.add_argument("--skip-team4", action="store_true", help="Skip checking Team 4 charts/qBraid/roadmap files.")
    parser.add_argument("--out-json", type=Path, default=None, help="Optional path to save audit JSON report.")
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    report = audit_workspace(
        root_dir=args.root,
        seeds=args.seeds,
        check_team4=not args.skip_team4,
    )
    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(report.to_dict(), indent=2), encoding="utf-8")

    summary = report.to_dict()
    print(
        f"[schema_audit] root={report.root_dir} passed={report.passed} "
        f"({summary['num_passed']}/{summary['num_checks']} checks passed)"
    )
    for err in report.errors:
        print(f"  ERROR: {err}", file=sys.stderr)
    for warn in report.warnings:
        print(f"  WARN:  {warn}")
    return 0 if report.passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
