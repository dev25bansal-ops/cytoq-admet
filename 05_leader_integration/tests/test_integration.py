"""Cross-team integration tests for CytoQ-ADMET (`05_leader_integration/`)."""

from __future__ import annotations

import json
from pathlib import Path
import shutil
import sys

import numpy as np
import pandas as pd
import pytest

INTEGRATION_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = INTEGRATION_DIR.parent
if str(INTEGRATION_DIR) not in sys.path:
    sys.path.insert(0, str(INTEGRATION_DIR))
if str(REPO_ROOT / "04_pitch_roadmap" / "slides_content") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "04_pitch_roadmap" / "slides_content"))

import generate_charts  # noqa: E402
import run_cytoq_pipeline  # noqa: E402
import schema_audit  # noqa: E402


def test_schema_audit_catches_leakage_nan_and_mask_violations(tmp_path: Path) -> None:
    # Build minimal valid master + task CSV + NPZs, then inject contract violations
    t1 = tmp_path / "01_data_baselines" / "artifacts"
    t2 = tmp_path / "02_quantum_chemistry_sqd" / "artifacts"
    t3 = tmp_path / "03_quantum_reservoir_mtl" / "artifacts"
    t1.mkdir(parents=True)
    t2.mkdir(parents=True)
    t3.mkdir(parents=True)

    master_df = pd.DataFrame(
        {
            "mol_id": ["MOL_00000", "MOL_00001", "MOL_00002"],
            "canonical_smiles": ["CCO", "c1ccccc1", "CC(=O)O"],
            "inchikey": ["LFQSCWFLJHTTHZ-UHFFFAOYSA-N", "UHOVQNZJYSORNB-UHFFFAOYSA-N", "QTBSBXVTEAMEQO-UHFFFAOYSA-N"],
        }
    )
    master_csv = t1 / "molecules_master.csv"
    master_df.to_csv(master_csv, index=False)
    m_res, m_ids = schema_audit.validate_master_csv(master_csv)
    assert m_res.passed
    assert m_ids == ["MOL_00000", "MOL_00001", "MOL_00002"]

    # Cross-split leakage (MOL_00000 in both train and test) must fail
    leaky_csv = t1 / "task_CYP3A4_Substrate_CarbonMangels_seed1.csv"
    pd.DataFrame(
        {
            "mol_id": ["MOL_00000", "MOL_00001", "MOL_00000"],
            "canonical_smiles": ["CCO", "c1ccccc1", "CCO"],
            "y": [0, 1, 0],
            "split": ["train", "valid", "test"],
        }
    ).to_csv(leaky_csv, index=False)
    leak_res = schema_audit.validate_task_csv(
        leaky_csv, "CYP3A4_Substrate_CarbonMangels", master_mol_id_set=set(m_ids)
    )
    assert not leak_res.passed
    assert any("Duplicate mol_id" in e for e in leak_res.errors)

    # Non-binary qc_mask and NaN qc_features must fail
    bad_qc = t2 / "qc_sqd_features.npz"
    np.savez_compressed(
        bad_qc,
        mol_ids=np.array(m_ids, dtype=str),
        qc_features=np.array([[np.nan, 1.0], [0.0, 1.0], [0.0, 1.0]], dtype=np.float32),
        qc_mask=np.array([[2, 1], [1, 1], [1, 1]], dtype=np.uint8),
        qc_names=np.array(["f1", "f2"], dtype=str),
    )
    qc_res = schema_audit.validate_qc_sqd_features_npz(bad_qc, expected_mol_ids=m_ids)
    assert not qc_res.passed
    assert any("NaN/Inf" in e for e in qc_res.errors)
    assert any("non-binary" in e for e in qc_res.errors)


def test_chart_schema_adapters_preserve_team1_and_team3_outputs(tmp_path: Path) -> None:
    """Verify adapter bridges Team 1 + Team 3 real JSON schemas into Team 4 generate_charts.py."""
    ablation_src = REPO_ROOT / "03_quantum_reservoir_mtl" / "artifacts" / "ablation_results.json"
    assert ablation_src.is_file(), f"Expected Team 3 artifact at {ablation_src}"

    # Create a matching Team 1 classical_baselines.json structure
    tasks = list(schema_audit.CANONICAL_TASKS.keys())
    baselines_mock = {
        "metadata": {"schema_version": "1.0"},
        "tasks": {
            t: {
                "task_type": schema_audit.CANONICAL_TASKS[t]["task_type"],
                "metric": schema_audit.CANONICAL_TASKS[t]["metric"],
                "models": {
                    "LightGBM": {
                        "full_test_mean": 0.65,
                        "full_test_std": 0.02,
                        "fractions": {
                            "0.25": {"test_mean": 0.55, "test_std": 0.03},
                            "0.50": {"test_mean": 0.59, "test_std": 0.02},
                            "0.75": {"test_mean": 0.63, "test_std": 0.02},
                            "1.00": {"test_mean": 0.65, "test_std": 0.02},
                        },
                    }
                },
            }
            for t in tasks
        },
    }
    base_in = tmp_path / "classical_baselines.json"
    base_in.write_text(json.dumps(baselines_mock), encoding="utf-8")

    base_adapted = run_cytoq_pipeline.adapt_baselines_for_charts(base_in, tmp_path / "base_charts.json")
    abl_adapted = run_cytoq_pipeline.adapt_ablation_for_charts(ablation_src, tmp_path / "abl_charts.json")

    chart_data = generate_charts.load_experiment_data(base_adapted, abl_adapted)
    assert len(chart_data.classical_anchor) == 6
    assert len(chart_data.ablation_order) == 5
    assert "Abl 5: CytoQ-ADMET" in chart_data.ablation_order
    assert len(chart_data.low_data_classical["CYP3A4_Substrate_CarbonMangels"]) == 4
    assert len(chart_data.low_data_quantum["CYP3A4_Substrate_CarbonMangels"]) == 4
    assert "CYP Substrates" in chart_data.shap_groups
    assert "PK Clearance & Half-Life" in chart_data.shap_groups
    assert len(chart_data.shap_top_descriptors) > 0


def test_end_to_end_synthetic_4team_pipeline(tmp_path: Path) -> None:
    """Run the full 4-team synthetic pipeline into tmp_path and audit every artifact."""
    run_root = tmp_path / "syn_workspace"
    summary = run_cytoq_pipeline.run_cytoq_pipeline(
        mode="synthetic",
        out_root=run_root,
        seeds=(1, 2, 3, 4, 5),
        eval_seeds=(1, 2),
        baseline_models=("RandomForest", "Ridge"),
        baseline_fractions=(0.50, 1.00),
        max_qm_atoms=14,
        n_bootstrap=50,
    )
    assert summary["schema_audit_passed"] is True
    assert Path(summary["artifacts"]["molecules_master_csv"]).is_file()
    assert Path(summary["artifacts"]["classical_features_npz"]).is_file()
    assert Path(summary["artifacts"]["classical_baselines_json"]).is_file()
    assert Path(summary["artifacts"]["qc_sqd_features_npz"]).is_file()
    assert Path(summary["artifacts"]["sqd_benchmarks_json"]).is_file()
    assert Path(summary["artifacts"]["qrc_features_npz"]).is_file()
    assert Path(summary["artifacts"]["ablation_results_json"]).is_file()
    assert Path(summary["artifacts"]["qbraid_json"]).is_file()
    assert Path(summary["artifacts"]["roadmap_json"]).is_file()

    charts_dir = Path(summary["artifacts"]["charts_dir"])
    for png in (
        "tdc_leaderboard_comparison.png",
        "low_data_learning_curves.png",
        "shap_quantum_attributions.png",
    ):
        assert (charts_dir / png).is_file()

    # Re-run schema_audit independently to confirm clean pass
    report = schema_audit.audit_workspace(
        root_dir=run_root,
        seeds=(1, 2, 3, 4, 5),
        check_team4=True,
        charts_dir=charts_dir,
        qbraid_json=Path(summary["artifacts"]["qbraid_json"]),
        roadmap_json=Path(summary["artifacts"]["roadmap_json"]),
    )
    assert report.passed, f"Schema audit failed: {report.errors}"
