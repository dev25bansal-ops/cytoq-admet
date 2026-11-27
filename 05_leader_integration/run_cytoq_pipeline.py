"""Unified 4-Team End-to-End Orchestrator for CytoQ-ADMET.

Supports two execution modes:
  - ``--mode synthetic``: Generates a compact 48-molecule multi-task TDC-format
    benchmark across all 6 coupled ADMET tasks and 5 scaffold seeds into an
    isolated workspace (default: ``05_leader_integration/integration_artifacts/synthetic_run/``),
    runs Team 1 -> Team 2 -> Team 3 -> Chart Schema Adapter -> Team 4 -> Schema Audit,
    without overwriting live team artifacts.
  - ``--mode live``: Orchestrates cross-environment execution across Env A
    (``01_data_baselines/.venv`` with ``numpy<2`` for PyTDC) and Env B / ML env
    (``02_quantum_chemistry_sqd/.venv`` with ``numpy>=2.1`` for PySCF/SQD/QRC/MTL/Charts/qBraid).
"""

from __future__ import annotations

import argparse
from dataclasses import asdict
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

THIS_DIR = Path(__file__).resolve().parent
REPO_ROOT = THIS_DIR.parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

import schema_audit  # noqa: E402


DEFAULT_SYNTHETIC_ROOT = THIS_DIR / "integration_artifacts" / "synthetic_run"

# 48 diverse drug-like SMILES spanning >30 distinct Murcko scaffolds
SYNTHETIC_SMILES_POOL: Tuple[str, ...] = (
    "c1ccccc1",
    "Cc1ccccc1",
    "c1ccc(O)cc1",
    "CC(=O)Oc1ccccc1C(=O)O",
    "CC(=O)Nc1ccc(O)cc1",
    "CCOc1ccc(NC(C)=O)cc1",
    "CC(C)Cc1ccc(C(C)C(=O)O)cc1",
    "c1cccnc1",
    "Cc1cccnc1",
    "CN1CCC[C@H]1c1cccnc1",
    "c1ccc2ccccc2c1",
    "CC(C)NCC(O)COc1cccc2ccccc12",
    "c1ccc2[nH]ccc2c1",
    "COc1ccc2[nH]cc(CCNC(C)=O)c2c1",
    "O=C1CCCCN1",
    "C1CCCCC1",
    "CN1C=NC2=C1C(=O)N(C(=O)N2C)C",
    "Cn1cnc2c1c(=O)[nH]c(=O)n2C",
    "c1cnc2ccccc2n1",
    "Cc1nnc2n1-c1ccc(Cl)cc1C(c1ccccc1F)=NC2",
    "CC(=O)CC(c1ccccc1)c1c(O)c2ccccc2oc1=O",
    "COc1ccc2c(c1)[C@]13CCCC[C@@H]1[C@@H](C2)N(C)CC3",
    "COc1ccc(CCN(C)CCCC(C#N)(c2ccc(OC)c(OC)c2)C(C)C)cc1OC",
    "COc1ccc2[nH]c(S(=O)Cc3ncc(C)c(OC)c3C)nc2c1",
    "CC(C)(C)NCC(O)c1ccc(O)c(CO)c1",
    "Clc1ccc(C(c2ccccc2)c2ccc(Cl)cc2)cc1",
    "Fc1ccc(C(=O)CCCN2CCC(O)(c3ccc(Cl)cc3)CC2)cc1",
    "O=C(O)c1ccccc1O",
    "COC(=O)c1ccccc1",
    "c1ccc(Nc2ccccc2)cc1",
    "Brc1ccccc1",
    "FC(F)(F)c1ccccc1",
    "COc1cc2ncnc(Nc3ccc(F)c(Cl)c3)c2cc1OC",
    "CN(C)CCC=C1c2ccccc2CCc2ccccc12",
    "CC1(C)SC2C(NC(=O)Cc3ccccc3)C(=O)N2C1C(=O)O",
    "Nc1ccc(S(=O)(=O)Nc2nccs2)cc1",
    "Oc1ccc(Cl)cc1Cc1cc(Cl)ccc1O",
    "CC(=O)c1ccc(C)cc1",
    "O=Cc1ccc(OC)cc1",
    "CCCC(=O)Nc1ccc(OCC(O)CNC(C)C)c(C(C)=O)c1",
    "Cc1nc(N)nc2c1ncn2C1OC(CO)C(O)C1O",
    "CC1=CC(=O)c2ccccc2C1=O",
    "O=C1NC(=O)c2ccccc21",
    "CCN(CC)CCOC(=O)c1ccc(N)cc1",
    "Cc1ccc(S(=O)(=O)N)cc1",
    "c1ccc(C2CCCCC2)cc1",
    "CN(C)c1ccc(C(=O)c2ccccc2)cc1",
    "O=C(Nc1ccc(Cl)cc1)c1ccccc1O",
)


# ---------------------------------------------------------------------------
# Environment & Subprocess Helpers
# ---------------------------------------------------------------------------

def _venv_python(venv_dir: Path) -> Path:
    win = venv_dir / "Scripts" / "python.exe"
    if win.is_file():
        return win
    posix = venv_dir / "bin" / "python"
    return posix


def _probe_python_modules(python_exe: Path, modules: Sequence[str]) -> Tuple[bool, List[str]]:
    if not python_exe.is_file():
        return False, list(modules)
    code = (
        "import importlib.util, json, sys; "
        "mods = json.loads(sys.argv[1]); "
        "missing = [m for m in mods if importlib.util.find_spec(m) is None]; "
        "print(json.dumps(missing))"
    )
    proc = subprocess.run(
        [str(python_exe), "-c", code, json.dumps(list(modules))],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        return False, list(modules)
    try:
        missing = json.loads(proc.stdout.strip())
    except json.JSONDecodeError:
        return False, list(modules)
    return len(missing) == 0, missing


def resolve_environment_pythons(
    env_a_python: Optional[Path] = None,
    env_b_python: Optional[Path] = None,
    env_ml_python: Optional[Path] = None,
) -> Dict[str, Any]:
    """Discover best available Python interpreters for Env A, Env B (QM/SQD), and ML/Charts."""
    cur_py = Path(sys.executable)
    default_env_a = _venv_python(REPO_ROOT / "01_data_baselines" / ".venv")
    default_env_b = _venv_python(REPO_ROOT / "02_quantum_chemistry_sqd" / ".venv")
    fallback_py314 = Path(r"C:\Python314\python.exe")

    candidates_a = [p for p in (env_a_python, default_env_a, cur_py, fallback_py314) if p is not None]
    candidates_b = [p for p in (env_b_python, default_env_b, cur_py) if p is not None]
    candidates_ml = [p for p in (env_ml_python, default_env_b, cur_py, fallback_py314) if p is not None]

    # Env A: check if PyTDC is installed; otherwise find one with rdkit+pandas+sklearn+lightgbm
    env_a_tdc: Optional[Path] = None
    for cand in candidates_a:
        ok, _ = _probe_python_modules(cand, ["tdc", "rdkit", "pandas"])
        if ok:
            env_a_tdc = cand
            break

    env_a_classical: Optional[Path] = None
    for cand in candidates_a:
        ok, _ = _probe_python_modules(cand, ["rdkit", "pandas", "sklearn", "numpy"])
        if ok:
            env_a_classical = cand
            break

    # Env B: PySCF + Qiskit + qiskit_addon_sqd + qiskit_aer + rdkit
    env_b_resolved: Optional[Path] = None
    for cand in candidates_b:
        ok, _ = _probe_python_modules(cand, ["pyscf", "qiskit", "qiskit_addon_sqd", "qiskit_aer", "rdkit"])
        if ok:
            env_b_resolved = cand
            break

    # Env ML: torch + sklearn + matplotlib + qiskit_aer + rdkit (for Team 3 & Team 4)
    env_ml_resolved: Optional[Path] = None
    for cand in candidates_ml:
        ok, _ = _probe_python_modules(cand, ["torch", "sklearn", "matplotlib", "qiskit_aer", "rdkit"])
        if ok:
            env_ml_resolved = cand
            break

    return {
        "env_a_tdc": env_a_tdc,
        "env_a_classical": env_a_classical,
        "env_b_quantum": env_b_resolved,
        "env_ml_charts": env_ml_resolved,
    }


def _run_step(
    label: str,
    cmd: List[str],
    cwd: Optional[Path] = None,
    env_extra: Optional[Dict[str, str]] = None,
) -> float:
    """Execute a subprocess step, raising RuntimeError with stdout/stderr on failure."""
    t0 = time.perf_counter()
    env = os.environ.copy()
    env.setdefault("PYTHONUNBUFFERED", "1")
    # OpenBLAS sizes its thread pool from the core count and then fails with
    # "Memory allocation still failed after 10 retries" on machines where free
    # RAM is tight -- this killed the PySCF step of the integration test at
    # ~2.9 GB free. Pipeline steps are small; one BLAS thread each is both
    # sufficient and far more robust. Callers can still override.
    for var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        env.setdefault(var, "1")
    if env_extra:
        env.update(env_extra)

    proc = subprocess.run(
        cmd,
        cwd=str(cwd or REPO_ROOT),
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    dt = time.perf_counter() - t0
    if proc.returncode != 0:
        raise RuntimeError(
            f"Step '{label}' failed (exit={proc.returncode}) in {dt:.2f}s.\n"
            f"CMD: {' '.join(cmd)}\n"
            f"STDOUT:\n{proc.stdout}\n"
            f"STDERR:\n{proc.stderr}"
        )
    print(f"[pipeline] {label} completed in {dt:.2f}s")
    return dt


# ---------------------------------------------------------------------------
# Chart Schema Adapter (Bridges Team 1 + Team 3 JSON -> Team 4 generate_charts.py)
# ---------------------------------------------------------------------------

def adapt_baselines_for_charts(baselines_json_path: Path, out_path: Path) -> Path:
    """Adapt Team 1 `classical_baselines.json` into the schema expected by `generate_charts.py`."""
    raw = json.loads(baselines_json_path.read_text(encoding="utf-8"))
    adapted_tasks: Dict[str, Any] = {}

    for t_key, t_val in raw.get("tasks", {}).items():
        models_in = t_val.get("models", {})
        models_out: Dict[str, Any] = {}
        low_data_out: Dict[str, Any] = {}

        for m_name, m_val in models_in.items():
            full_mean = m_val.get("full_test_mean")
            full_std = m_val.get("full_test_std")
            if full_mean is not None:
                models_out[m_name] = {
                    "mean": full_mean,
                    "std": full_std if full_std is not None else 0.0,
                }
            fracs = m_val.get("fractions", {})
            if isinstance(fracs, dict) and fracs:
                low_data_out[m_name] = {
                    fk: {
                        "mean": fv.get("test_mean"),
                        "std": fv.get("test_std", 0.0),
                    }
                    for fk, fv in fracs.items()
                    if fv.get("test_mean") is not None
                }

        adapted_tasks[t_key] = {
            "task_type": t_val.get("task_type"),
            "metric": t_val.get("metric"),
            "models": models_out,
            "low_data": low_data_out,
        }

    out_payload = {
        "metadata": raw.get("metadata", {}),
        "tasks": adapted_tasks,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out_payload, indent=2), encoding="utf-8")
    return out_path


def adapt_ablation_for_charts(ablation_json_path: Path, out_path: Path) -> Path:
    """Adapt Team 3 `ablation_results.json` into the schema expected by `generate_charts.py`."""
    raw = json.loads(ablation_json_path.read_text(encoding="utf-8"))

    tier_to_chart_key = {
        "classical_anchor": "Ablation_1_Classical",
        "classical_plus_qc_sqd": "Ablation_2_QC_SQD",
        "classical_plus_qrc": "Ablation_3_QRC",
        "classical_qw_mtl": "Ablation_4_MTL_no_Q",
        "cytoq_mtl_full": "Ablation_5_Full_CytoQ",
    }

    ablations_out: Dict[str, Dict[str, Any]] = {}
    raw_tiers = raw.get("ablation_tiers", {})
    for tier_key, chart_key in tier_to_chart_key.items():
        if tier_key not in raw_tiers:
            continue
        t_tasks = raw_tiers[tier_key].get("tasks", {})
        ablations_out[chart_key] = {
            t_name: {
                "mean": t_info.get("mean"),
                "std": t_info.get("std", 0.0),
            }
            for t_name, t_info in t_tasks.items()
        }

    # Transpose learning_curves["cytoq_mtl_full"][frac]["tasks"][task] -> low_data["Quantum_MTL"][task][frac]
    low_data_quantum: Dict[str, Dict[str, Any]] = {}
    lc_full = raw.get("learning_curves", {}).get("cytoq_mtl_full", {})
    for frac_key, frac_obj in lc_full.items():
        for t_name, t_vals in frac_obj.get("tasks", {}).items():
            low_data_quantum.setdefault(t_name, {})[frac_key] = {
                "mean": t_vals.get("mean"),
                "std": t_vals.get("std", 0.0),
            }

    # Adapt shap_attribution -> shap.feature_groups + shap.top_quantum_descriptors
    shap_in = raw.get("shap_attribution", {})
    per_task_shares = shap_in.get("per_task_group_shares", {})
    cyp_tasks = [
        "CYP3A4_Substrate_CarbonMangels",
        "CYP2C9_Substrate_CarbonMangels",
        "CYP2D6_Substrate_CarbonMangels",
    ]
    pk_tasks = [
        "Half_Life_Obach",
        "Clearance_Hepatocyte_AZ",
        "Clearance_Microsome_AZ",
    ]

    def _agg_cluster(task_list: Sequence[str]) -> Dict[str, float]:
        acc = {"classical": 0.0, "qc_sqd": 0.0, "qrc": 0.0}
        cnt = 0
        for tk in task_list:
            g_map = per_task_shares.get(tk)
            if not isinstance(g_map, dict):
                continue
            acc["classical"] += float(g_map.get("morgan_fp", 0.0)) + float(g_map.get("rdkit_desc", 0.0))
            acc["qc_sqd"] += float(g_map.get("qc_sqd", 0.0))
            acc["qrc"] += (
                float(g_map.get("qrc_rydberg", 0.0))
                + float(g_map.get("qrc_floquet", 0.0))
                + float(g_map.get("mi_hamiltonian", 0.0))
            )
            cnt += 1
        if cnt > 0:
            return {k: v / cnt for k, v in acc.items()}
        return acc

    top_descriptors: List[Dict[str, Any]] = []
    raw_lgbm_shap = shap_in.get("raw_lgbm_tree_shap", {})
    raw_torch_shap = shap_in.get("raw_torch_grad_input", {})
    quantum_groups = ("qc_sqd", "qrc_rydberg", "qrc_floquet", "mi_hamiltonian")

    for tk, shares in per_task_shares.items():
        short_task = tk.split("_")[0]
        lgbm_row = raw_lgbm_shap.get(tk, {})
        torch_row = raw_torch_shap.get(tk, {})
        for qg in quantum_groups:
            val_lgb = float(lgbm_row.get(qg, 0.0))
            val_pth = float(torch_row.get(qg, 0.0))
            mag = float(shares.get(qg, 0.0))
            # Use raw TreeSHAP/grad-input magnitude when available, else normalized share
            score = 0.5 * (val_lgb + val_pth) if (val_lgb > 0 or val_pth > 0) else mag
            tag = "QC/SQD" if qg == "qc_sqd" else "QRC"
            top_descriptors.append(
                {
                    "name": f"{qg} ({short_task})",
                    "group": tag,
                    "importance": round(score, 6),
                }
            )
    top_descriptors.sort(key=lambda item: item["importance"], reverse=True)

    out_payload = {
        "schema_version": raw.get("schema_version", "1.0"),
        "dataset_source": raw.get("dataset_source"),
        "ablations": ablations_out,
        "low_data": {"Quantum_MTL": low_data_quantum},
        "shap": {
            "feature_groups": {
                "CYP_Substrates": _agg_cluster(cyp_tasks),
                "PK_Clearance_HalfLife": _agg_cluster(pk_tasks),
            },
            "top_quantum_descriptors": top_descriptors[:8],
        },
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out_payload, indent=2), encoding="utf-8")
    return out_path


# ---------------------------------------------------------------------------
# Synthetic Workspace Generator (Calls Team 1's actual process_and_export)
# ---------------------------------------------------------------------------

def generate_synthetic_tdc_workspace(
    run_root: Path,
    env_python: Path,
    seeds: Sequence[int] = (1, 2, 3, 4, 5),
) -> Path:
    """Create a realistic 48-molecule 6-task TDC CSV workspace via Team 1 `export_tdc.py`."""
    t1_art = run_root / "01_data_baselines" / "artifacts"
    t1_art.mkdir(parents=True, exist_ok=True)

    driver = f"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem import Descriptors, rdMolDescriptors

sys.path.insert(0, {json.dumps(str(REPO_ROOT / "01_data_baselines" / "tdc_export"))})
import export_tdc

smiles_pool = {json.dumps(list(SYNTHETIC_SMILES_POOL))}
seeds = {json.dumps(list(seeds))}

rows = []
for idx, smi in enumerate(smiles_pool):
    mol = Chem.MolFromSmiles(smi)
    assert mol is not None, f"Invalid SMILES in pool: {{smi}}"
    mw = Descriptors.MolWt(mol)
    logp = Descriptors.MolLogP(mol)
    arom = rdMolDescriptors.CalcNumAromaticRings(mol)
    hba = rdMolDescriptors.CalcNumHBA(mol)
    het = rdMolDescriptors.CalcNumHeteroatoms(mol)
    score = 0.35 * logp + 0.45 * arom + 0.008 * mw - 0.15 * hba + 0.10 * het
    rows.append((smi, score, mw, logp, arom))

scores = np.array([r[1] for r in rows], dtype=np.float64)
med = float(np.median(scores))
rng = np.random.default_rng(2026)

task_defs = list(export_tdc.TASKS.keys())
raw_task_splits = {{}}

for t_idx, task_name in enumerate(task_defs):
    task_type = export_tdc.TASKS[task_name]["task_type"]
    noise = rng.normal(0.0, 0.25, size=len(rows))
    if task_type == "binary":
        # spread thresholds across percentiles that stay inside [0, 100]; an
        # unclamped 40 + 5*t_idx exceeded 100 once the registry grew past 12
        # endpoints, and numpy rejects out-of-range percentiles outright
        threshold = np.percentile(scores, min(40 + 5 * t_idx, 90))
        y_vals = ((scores + noise) >= threshold).astype(int)
    else:
        sign = -0.45 if "Half_Life" in task_name else 0.55
        y_vals = np.exp(1.6 + sign * (scores - med) + 0.2 * noise)

    # Build task-specific subset (~85% coverage per task so multi-task sparsity is exercised)
    keep_mask = rng.random(len(rows)) >= 0.12
    if int(keep_mask.sum()) < 36:
        keep_mask[:] = True
    df_task = pd.DataFrame({{
        "smiles": [rows[i][0] for i in range(len(rows)) if keep_mask[i]],
        "y": [y_vals[i] for i in range(len(rows)) if keep_mask[i]],
    }})
    raw_task_splits[task_name] = {{}}
    for s in seeds:
        sp = export_tdc.scaffold_split(df_task, smiles_col="smiles", frac=(0.65, 0.15, 0.20), seed=int(s))
        raw_task_splits[task_name][int(s)] = sp

summary = export_tdc.process_and_export(
    raw_task_splits=raw_task_splits,
    output_dir=Path({json.dumps(str(t1_art))}),
    strip_salts=True,
)
print(f"Exported {{summary['num_molecules']}} molecules and {{len(summary['files_written'])}} files.")
"""
    _run_step("Team1:generate_synthetic_tdc_csvs", [str(env_python), "-c", driver])
    return t1_art


# ---------------------------------------------------------------------------
# Team 2 Compact / Full SQD Benchmark Runner Helper
# ---------------------------------------------------------------------------

def run_team2_sqd_benchmarks(
    out_json: Path,
    env_b_python: Path,
    full_suite: bool = False,
) -> None:
    """Invoke Team 2's `sqd_cyp_solver` in Env B to write `sqd_benchmarks.json`."""
    sqd_dir = REPO_ROOT / "02_quantum_chemistry_sqd" / "active_space_sqd"
    if full_suite:
        _run_step(
            "Team2:sqd_cyp_benchmarks_full",
            [str(env_b_python), str(sqd_dir / "sqd_cyp_solver.py")],
        )
        default_out = REPO_ROOT / "02_quantum_chemistry_sqd" / "artifacts" / "sqd_benchmarks.json"
        if out_json.resolve() != default_out.resolve() and default_out.is_file():
            out_json.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(default_out, out_json)
        return

    # Compact synthetic verification suite (~5s) exercising RHF, BS-UHF, ROHF, and spin gap
    driver = f"""
import json, sys, time
from dataclasses import asdict
from pathlib import Path
sys.path.insert(0, {json.dumps(str(sqd_dir))})
import sqd_cyp_solver as sqd

t0 = time.perf_counter()
cases = [
    dict(name="H2_eq", atom="H 0 0 0; H 0 0 0.735", charge=0, spin=0, basis="sto-3g", ncas=2, nelecas=(1,1), method="RHF", spin_label="singlet", shots=1024, reps=2, num_batches=1, samples_per_batch=32, trim_ratio=1.0, compute_full_fci=True),
    dict(name="[FeO]2+", atom="Fe 0 0 0; O 0 0 1.65", charge=2, spin=0, basis="6-31g", ncas=6, nelecas=(4,4), method="BS-UHF", spin_label="singlet", shots=2048, reps=3, num_batches=2, samples_per_batch=32, trim_ratio=0.75, compute_full_fci=False),
    dict(name="[FeO]2+", atom="Fe 0 0 0; O 0 0 1.65", charge=2, spin=2, basis="6-31g", ncas=6, nelecas=(5,3), method="ROHF", spin_label="triplet", shots=2048, reps=3, num_batches=2, samples_per_batch=32, trim_ratio=0.75, compute_full_fci=False),
]
results = []
for c in cases:
    ham = sqd.build_active_space_hamiltonian(
        name=c["name"], atom=c["atom"], charge=c["charge"], spin=c["spin"],
        basis=c["basis"], ncas=c["ncas"], nelecas=c["nelecas"],
        method=c["method"], spin_label=c["spin_label"], compute_full_fci=c["compute_full_fci"]
    )
    res = sqd.solve_active_space_sqd(
        ham,
        sampler_config=sqd.SQDSamplerConfig(shots=c["shots"], reps=c["reps"], backend_mode="aer", seed=42),
        samples_per_batch=c["samples_per_batch"],
        num_batches=c["num_batches"],
        trim_ratio=c["trim_ratio"],
        seed=42,
    )
    results.append(res)

spin_gaps = [sqd.compute_spin_gap(results[1], results[2])]
payload = {{
    "metadata": {{
        "pipeline": "CytoQ-ADMET Active-Space SQD (Synthetic Integration Suite)",
        "literature_references": sqd.LITERATURE_REFERENCES,
        "backend_mode": "aer",
        "seed": 42,
        "hartree_to_kcal_mol": sqd.HARTREE_TO_KCAL_MOL,
        "total_runtime_seconds": float(time.perf_counter() - t0),
    }},
    "benchmarks": [asdict(r) for r in results],
    "spin_gaps": spin_gaps,
    "descriptors": [sqd.summarize_sqd_descriptors(r) for r in results],
}}
out_p = Path({json.dumps(str(out_json))})
out_p.parent.mkdir(parents=True, exist_ok=True)
out_p.write_text(json.dumps(payload, indent=2), encoding="utf-8")
print(f"Wrote compact SQD benchmarks -> {{out_p}} ({{len(results)}} cases)")
"""
    _run_step("Team2:sqd_cyp_benchmarks_compact", [str(env_b_python), "-c", driver])


# ---------------------------------------------------------------------------
# Pipeline Execution
# ---------------------------------------------------------------------------

def run_cytoq_pipeline(
    mode: str = "synthetic",
    out_root: Optional[Path] = None,
    env_a_python: Optional[Path] = None,
    env_b_python: Optional[Path] = None,
    env_ml_python: Optional[Path] = None,
    skip_fetch: bool = False,
    qm_backend: str = "auto",
    qm_method: str = "hf",
    basis: str = "sto-3g",
    max_qm_atoms: Optional[int] = None,
    qbraid_backend: str = "gpu-sv",
    dry_run_qbraid: Optional[bool] = None,
    seeds: Sequence[int] = (1, 2, 3, 4, 5),
    eval_seeds: Optional[Sequence[int]] = None,
    baseline_models: Optional[Sequence[str]] = None,
    baseline_fractions: Optional[Sequence[float]] = None,
    n_bootstrap: Optional[int] = None,
) -> Dict[str, Any]:
    """Run the unified CytoQ-ADMET 4-team pipeline in `synthetic` or `live` mode."""
    t_total = time.perf_counter()
    if mode not in ("synthetic", "live"):
        raise ValueError(f"Unsupported mode {mode!r}; expected 'synthetic' or 'live'.")

    envs = resolve_environment_pythons(env_a_python, env_b_python, env_ml_python)
    if envs["env_b_quantum"] is None:
        raise RuntimeError(
            "No Python environment with PySCF + Qiskit + qiskit-addon-sqd + qiskit-aer + rdkit found. "
            "Pass --env-b-python pointing to 02_quantum_chemistry_sqd/.venv."
        )
    if envs["env_ml_charts"] is None:
        raise RuntimeError(
            "No Python environment with torch + scikit-learn + matplotlib + qiskit-aer + rdkit found. "
            "Pass --env-ml-python or install ML/chart packages into Env B."
        )

    py_b: Path = envs["env_b_quantum"]
    py_ml: Path = envs["env_ml_charts"]
    py_a_classical: Path = envs["env_a_classical"] or py_ml
    py_a_tdc: Optional[Path] = envs["env_a_tdc"]

    run_root = Path(out_root) if out_root is not None else (
        DEFAULT_SYNTHETIC_ROOT if mode == "synthetic" else REPO_ROOT
    )
    run_root.mkdir(parents=True, exist_ok=True)

    t1_art = run_root / "01_data_baselines" / "artifacts"
    t2_art = run_root / "02_quantum_chemistry_sqd" / "artifacts"
    t3_art = run_root / "03_quantum_reservoir_mtl" / "artifacts"
    t4_charts_dir = run_root / "04_pitch_roadmap" / "slides_content" / "charts"
    t4_qbraid_dir = run_root / "04_pitch_roadmap" / "qbraid"

    timings: Dict[str, float] = {}
    csv_seed_strs = [str(int(s)) for s in seeds]
    eff_eval_seeds = list(eval_seeds) if eval_seeds is not None else (
        [int(s) for s in seeds[:2]] if mode == "synthetic" else [int(s) for s in seeds]
    )
    eff_eval_seed_strs = [str(int(s)) for s in eff_eval_seeds]
    eff_models = list(baseline_models) if baseline_models is not None else (
        ["RandomForest", "Ridge"] if mode == "synthetic" else ["LightGBM", "RandomForest", "Ridge", "MLP"]
    )
    eff_fractions = list(baseline_fractions) if baseline_fractions is not None else (
        [0.50, 1.00] if mode == "synthetic" else [0.25, 0.50, 0.75, 1.00]
    )
    eff_fraction_strs = [f"{float(f):.2f}" for f in eff_fractions]

    # ------------------------------------------------------------------
    # Step 1: Data Export (Team 1)
    # ------------------------------------------------------------------
    if mode == "synthetic":
        t0 = time.perf_counter()
        generate_synthetic_tdc_workspace(run_root, env_python=py_a_classical, seeds=seeds)
        timings["step1_tdc_export"] = time.perf_counter() - t0
    else:
        if not skip_fetch:
            export_script = REPO_ROOT / "01_data_baselines" / "tdc_export" / "export_tdc.py"
            if py_a_tdc is not None:
                timings["step1_tdc_export"] = _run_step(
                    "Team1:export_tdc_live_pytdc",
                    [
                        str(py_a_tdc),
                        str(export_script),
                        "--run-fetch",
                        "--output-dir",
                        str(t1_art),
                        "--seeds",
                        *csv_seed_strs,
                    ],
                )
            else:
                # Fall back to Dataverse HTTP backend using py_a_classical (needs requests+rdkit+pandas)
                timings["step1_tdc_export"] = _run_step(
                    "Team1:export_tdc_live_dataverse",
                    [
                        str(py_a_classical),
                        str(export_script),
                        "--run-fetch",
                        "--backend",
                        "dataverse",
                        "--output-dir",
                        str(t1_art),
                        "--seeds",
                        *csv_seed_strs,
                    ],
                )

    master_csv = t1_art / "molecules_master.csv"
    classical_npz = t1_art / "classical_features.npz"
    baselines_json = t1_art / "classical_baselines.json"

    # ------------------------------------------------------------------
    # Step 2: Classical Featurization & Baselines (Team 1)
    # ------------------------------------------------------------------
    timings["step2a_featurize_classical"] = _run_step(
        "Team1:featurize_classical",
        [
            str(py_a_classical),
            str(REPO_ROOT / "01_data_baselines" / "classical_anchor" / "featurize_classical.py"),
            "--master-csv",
            str(master_csv),
            "--output-npz",
            str(classical_npz),
        ],
    )

    timings["step2b_run_baselines"] = _run_step(
        "Team1:run_baselines",
        [
            str(py_a_classical),
            str(REPO_ROOT / "01_data_baselines" / "classical_anchor" / "run_baselines.py"),
            "--artifacts-dir",
            str(t1_art),
            "--features-npz",
            str(classical_npz),
            "--output-json",
            str(baselines_json),
            "--seeds",
            *eff_eval_seed_strs,
            "--models",
            *eff_models,
            "--fractions",
            *eff_fraction_strs,
            "--n-jobs",
            "1" if mode == "synthetic" else "4",
            "--allow-lgbm-fallback",
        ],
    )

    # ------------------------------------------------------------------
    # Step 3: Quantum Chemistry & SQD (Team 2 in Env B)
    # ------------------------------------------------------------------
    eff_qm_backend = "pyscf" if (mode == "synthetic" and qm_backend == "auto") else qm_backend
    eff_max_atoms = max_qm_atoms if max_qm_atoms is not None else (14 if mode == "synthetic" else 28)
    qc_npz = t2_art / "qc_sqd_features.npz"

    timings["step3a_extract_qc_features"] = _run_step(
        "Team2:extract_qc_features",
        [
            str(py_b),
            str(REPO_ROOT / "02_quantum_chemistry_sqd" / "reactivity_features" / "extract_qc_features.py"),
            "--molecules-csv",
            str(master_csv),
            "--output",
            str(qc_npz),
            "--qm-backend",
            eff_qm_backend,
            "--qm-method",
            qm_method,
            "--basis",
            basis,
            "--max-qm-atoms",
            str(eff_max_atoms),
        ],
    )

    sqd_json = t2_art / "sqd_benchmarks.json"
    t0 = time.perf_counter()
    run_team2_sqd_benchmarks(sqd_json, env_b_python=py_b, full_suite=(mode == "live"))
    timings["step3b_sqd_benchmarks"] = time.perf_counter() - t0

    # ------------------------------------------------------------------
    # Step 4: QRC Feature Extraction & 5-Tier MTL Ablations (Team 3)
    # ------------------------------------------------------------------
    qrc_npz = t3_art / "qrc_features.npz"
    timings["step4a_extract_qrc_features"] = _run_step(
        "Team3:extract_qrc_features",
        [
            str(py_ml),
            "-m",
            "reservoirs.extract_qrc_features",
            "--input",
            str(classical_npz),
            "--output",
            str(qrc_npz),
            "--splits-dir",
            str(t1_art),
            "--split-seed",
            eff_eval_seed_strs[0],
        ],
        cwd=REPO_ROOT / "03_quantum_reservoir_mtl",
    )

    ablation_json = t3_art / "ablation_results.json"
    eff_boot = n_bootstrap if n_bootstrap is not None else (100 if mode == "synthetic" else 500)
    lc_fracs_tuple = tuple(float(f) for f in eff_fractions)
    mtl_driver = f"""
import sys
from pathlib import Path
sys.path.insert(0, {json.dumps(str(REPO_ROOT / "03_quantum_reservoir_mtl"))})
from multitask_head.evaluate_ablations import load_real_multitask_dataset, run_ablation_suite

ds = load_real_multitask_dataset(
    repo_root=Path({json.dumps(str(run_root))}),
    seeds={json.dumps(eff_eval_seeds)},
)
res = run_ablation_suite(
    dataset=ds,
    learning_curve_fractions={json.dumps(list(lc_fracs_tuple))},
    n_bootstrap={int(eff_boot)},
    output_path=Path({json.dumps(str(ablation_json))}),
)
print(f"Ablations complete: source={{res['dataset_source']}} n_mol={{res['n_molecules']}}")
"""
    timings["step4b_evaluate_ablations"] = _run_step(
        "Team3:evaluate_ablations",
        [str(py_ml), "-c", mtl_driver],
    )

    # ------------------------------------------------------------------
    # Step 5: Schema Adaptation & Team 4 Pitch/qBraid Deliverables
    # ------------------------------------------------------------------
    t0 = time.perf_counter()
    charts_baselines_json = t4_charts_dir / "classical_baselines_charts.json"
    charts_ablation_json = t4_charts_dir / "ablation_results_charts.json"
    adapt_baselines_for_charts(baselines_json, charts_baselines_json)
    adapt_ablation_for_charts(ablation_json, charts_ablation_json)
    timings["step5a_chart_schema_adapter"] = time.perf_counter() - t0

    timings["step5b_generate_charts"] = _run_step(
        "Team4:generate_charts",
        [
            str(py_ml),
            str(REPO_ROOT / "04_pitch_roadmap" / "slides_content" / "generate_charts.py"),
            "--baselines-json",
            str(charts_baselines_json),
            "--ablation-json",
            str(charts_ablation_json),
            "--out-dir",
            str(t4_charts_dir),
        ],
    )

    use_dry_run = True if (dry_run_qbraid is None and mode == "synthetic") else bool(dry_run_qbraid)
    qbraid_json = t4_qbraid_dir / ("qbraid_dry_run.json" if use_dry_run else "qbraid_live_run.json")
    qb_cmd = [
        str(py_ml),
        str(REPO_ROOT / "04_pitch_roadmap" / "qbraid_runner" / "qbraid_execute.py"),
        "--mode",
        "all",
        "--backend",
        qbraid_backend,
        "--shots",
        "512" if mode == "synthetic" else "1024",
        "--out",
        str(qbraid_json),
    ]
    if use_dry_run:
        qb_cmd.append("--dry-run")
    timings["step5c_qbraid_execute"] = _run_step("Team4:qbraid_execute", qb_cmd)

    roadmap_prefix = t4_qbraid_dir / "resource_roadmap"
    timings["step5d_resource_roadmap"] = _run_step(
        "Team4:resource_roadmap",
        [
            str(py_ml),
            str(REPO_ROOT / "04_pitch_roadmap" / "qbraid_runner" / "resource_roadmap.py"),
            "--format",
            "both",
            "--out",
            str(roadmap_prefix),
        ],
    )

    # ------------------------------------------------------------------
    # Step 6: Cross-Team Schema Audit
    # ------------------------------------------------------------------
    t0 = time.perf_counter()
    audit_report = schema_audit.audit_workspace(
        root_dir=run_root,
        seeds=seeds,
        check_team4=True,
        charts_dir=t4_charts_dir,
        qbraid_json=qbraid_json,
        roadmap_json=Path(f"{roadmap_prefix}.json"),
    )
    audit_path = run_root / "schema_audit_report.json"
    audit_path.write_text(json.dumps(audit_report.to_dict(), indent=2), encoding="utf-8")
    timings["step6_schema_audit"] = time.perf_counter() - t0

    if not audit_report.passed:
        raise RuntimeError(
            f"Schema audit FAILED ({len(audit_report.errors)} errors):\n"
            + "\n".join(audit_report.errors)
        )

    summary = {
        "mode": mode,
        "run_root": str(run_root),
        "total_runtime_seconds": round(time.perf_counter() - t_total, 2),
        "timings_seconds": {k: round(v, 2) for k, v in timings.items()},
        "environments_used": {k: (str(v) if v is not None else None) for k, v in envs.items()},
        "schema_audit_passed": audit_report.passed,
        "schema_audit_checks": len(audit_report.checks),
        "artifacts": {
            "molecules_master_csv": str(master_csv),
            "classical_features_npz": str(classical_npz),
            "classical_baselines_json": str(baselines_json),
            "qc_sqd_features_npz": str(qc_npz),
            "sqd_benchmarks_json": str(sqd_json),
            "qrc_features_npz": str(qrc_npz),
            "ablation_results_json": str(ablation_json),
            "charts_dir": str(t4_charts_dir),
            "qbraid_json": str(qbraid_json),
            "roadmap_json": f"{roadmap_prefix}.json",
            "roadmap_md": f"{roadmap_prefix}.md",
            "schema_audit_report": str(audit_path),
        },
    }
    summary_path = run_root / "pipeline_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[pipeline] SUCCESS ({mode}) in {summary['total_runtime_seconds']:.2f}s -> {summary_path}")
    return summary


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="CytoQ-ADMET unified 4-team pipeline orchestrator.")
    parser.add_argument("--mode", choices=["synthetic", "live"], default="synthetic")
    parser.add_argument("--out-root", type=Path, default=None, help="Output root directory (default: integration_artifacts/synthetic_run for synthetic; repo root for live).")
    parser.add_argument("--env-a-python", type=Path, default=None, help="Python executable for Env A (PyTDC / numpy<2).")
    parser.add_argument("--env-b-python", type=Path, default=None, help="Python executable for Env B (PySCF / Qiskit-SQD / RDKit).")
    parser.add_argument("--env-ml-python", type=Path, default=None, help="Python executable for ML/QRC/Charts (defaults to Env B or current Python).")
    parser.add_argument("--skip-fetch", action="store_true", help="In --mode live, skip TDC download if CSVs already exist.")
    parser.add_argument("--qm-backend", choices=["auto", "xtb", "pyscf", "none"], default="auto")
    parser.add_argument("--qm-method", choices=["hf", "b3lyp"], default="hf")
    parser.add_argument("--basis", default="sto-3g")
    parser.add_argument("--max-qm-atoms", type=int, default=None)
    parser.add_argument("--qbraid-backend", default="gpu-sv")
    parser.add_argument("--dry-run-qbraid", action="store_true", help="Force --dry-run on qbraid_execute.py even in live mode.")
    parser.add_argument("--seeds", nargs="+", type=int, default=[1, 2, 3, 4, 5])
    parser.add_argument("--eval-seeds", nargs="+", type=int, default=None, help="Subset of seeds to evaluate (synthetic defaults to [1, 2]).")
    parser.add_argument("--baseline-models", nargs="+", default=None, help="Classical baseline models (synthetic defaults to RandomForest Ridge).")
    parser.add_argument("--baseline-fractions", nargs="+", type=float, default=None, help="Train fractions (synthetic defaults to 0.50 1.00).")
    parser.add_argument("--n-bootstrap", type=int, default=None)
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    run_cytoq_pipeline(
        mode=args.mode,
        out_root=args.out_root,
        env_a_python=args.env_a_python,
        env_b_python=args.env_b_python,
        env_ml_python=args.env_ml_python,
        skip_fetch=args.skip_fetch,
        qm_backend=args.qm_backend,
        qm_method=args.qm_method,
        basis=args.basis,
        max_qm_atoms=args.max_qm_atoms,
        qbraid_backend=args.qbraid_backend,
        dry_run_qbraid=True if args.dry_run_qbraid else None,
        seeds=args.seeds,
        eval_seeds=args.eval_seeds,
        baseline_models=args.baseline_models,
        baseline_fractions=args.baseline_fractions,
        n_bootstrap=args.n_bootstrap,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
