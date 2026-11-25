"""Pytest suite for CytoQ-ADMET slide chart generator and deck invariants."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

SLIDES_DIR = Path(__file__).resolve().parent
if str(SLIDES_DIR) not in sys.path:
    sys.path.insert(0, str(SLIDES_DIR))

import generate_charts as gc  # noqa: E402

PNG_MAGIC = b"\x89PNG\r\n\x1a\n"
EXPECTED_FILES = (
    "tdc_leaderboard_comparison.png",
    "low_data_learning_curves.png",
    "shap_quantum_attributions.png",
)


def _assert_valid_png(path: Path) -> None:
    assert path.exists(), f"Missing generated PNG: {path}"
    raw = path.read_bytes()
    assert len(raw) > 5_000, f"PNG file unexpectedly small ({len(raw)} bytes): {path}"
    assert raw.startswith(PNG_MAGIC), f"File does not start with PNG magic bytes: {path}"


def test_mock_preview_generates_all_three_pngs(tmp_path: Path) -> None:
    rc = gc.main(["--mock-preview", "--out-dir", str(tmp_path)])
    assert rc == 0
    for name in EXPECTED_FILES:
        _assert_valid_png(tmp_path / name)


def test_cli_subprocess_mock_preview(tmp_path: Path) -> None:
    script = SLIDES_DIR / "generate_charts.py"
    proc = subprocess.run(
        [sys.executable, str(script), "--mock-preview", "--out-dir", str(tmp_path)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    for name in EXPECTED_FILES:
        _assert_valid_png(tmp_path / name)


def test_missing_inputs_without_mock_preview_errors_cleanly(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    missing_base = tmp_path / "does_not_exist_baselines.json"
    missing_abl = tmp_path / "does_not_exist_ablation.json"
    out_dir = tmp_path / "charts"

    with pytest.raises(FileNotFoundError, match="--mock-preview"):
        gc.load_experiment_data(missing_base, missing_abl)

    rc = gc.main(
        [
            "--baselines-json",
            str(missing_base),
            "--ablation-json",
            str(missing_abl),
            "--out-dir",
            str(out_dir),
        ]
    )
    assert rc == 1
    captured = capsys.readouterr()
    assert "ERROR:" in captured.err
    assert not out_dir.exists()


def test_json_loading_schema_variant_nested_tasks(tmp_path: Path) -> None:
    """Verify standard nested `tasks` schema matching SHARED_CONTRACT.md."""
    baselines_payload = {
        "tasks": {
            t["key"]: {
                "metric": t["metric"],
                "models": {
                    "LightGBM": {"mean": 0.55 + 0.01 * idx, "std": 0.02},
                    "RandomForest": {"mean": 0.52 + 0.01 * idx, "std": 0.025},
                },
                "low_data": {
                    "0.25": {"mean": 0.45 + 0.01 * idx, "std": 0.03},
                    "0.50": {"mean": 0.49 + 0.01 * idx, "std": 0.025},
                    "0.75": {"mean": 0.53 + 0.01 * idx, "std": 0.022},
                    "1.00": {"mean": 0.55 + 0.01 * idx, "std": 0.02},
                },
            }
            for idx, t in enumerate(gc.TASKS)
        }
    }
    ablation_payload = {
        "ablations": {
            "Ablation_1_Classical": {
                t["key"]: {"mean": 0.55 + 0.01 * idx, "std": 0.02}
                for idx, t in enumerate(gc.TASKS)
            },
            "Ablation_2_QC_SQD": {
                t["key"]: {"mean": 0.57 + 0.01 * idx, "std": 0.018}
                for idx, t in enumerate(gc.TASKS)
            },
            "Ablation_3_QRC": {
                t["key"]: {"mean": 0.58 + 0.01 * idx, "std": 0.017}
                for idx, t in enumerate(gc.TASKS)
            },
            "Ablation_5_Full_CytoQ": {
                t["key"]: {"mean": 0.60 + 0.01 * idx, "std": 0.015}
                for idx, t in enumerate(gc.TASKS)
            },
        },
        "low_data": {
            "Quantum_MTL": {
                t["key"]: {
                    "0.25": {"mean": 0.51 + 0.01 * idx, "std": 0.025},
                    "0.50": {"mean": 0.55 + 0.01 * idx, "std": 0.02},
                    "0.75": {"mean": 0.58 + 0.01 * idx, "std": 0.018},
                    "1.00": {"mean": 0.60 + 0.01 * idx, "std": 0.015},
                }
                for idx, t in enumerate(gc.TASKS)
            }
        },
        "shap": {
            "feature_groups": {
                "CYP_Substrates": {"classical": 0.52, "qc_sqd": 0.28, "qrc": 0.20},
                "PK_Clearance_HalfLife": {"classical": 0.57, "qc_sqd": 0.24, "qrc": 0.19},
            },
            "top_quantum_descriptors": [
                {"name": "qc_fukui_f0_max", "group": "QC/SQD", "importance": 0.091},
                {"name": "qrc_rydberg_z2", "group": "QRC", "importance": 0.074},
                {"name": "qc_bs_uhf_spin_gap", "group": "QC/SQD", "importance": 0.062},
            ],
        },
    }

    base_path = tmp_path / "classical_baselines.json"
    abl_path = tmp_path / "ablation_results.json"
    out_dir = tmp_path / "charts"
    base_path.write_text(json.dumps(baselines_payload), encoding="utf-8")
    abl_path.write_text(json.dumps(ablation_payload), encoding="utf-8")

    data = gc.load_experiment_data(base_path, abl_path)
    assert data.is_mock is False
    assert len(data.classical_anchor) == 6
    assert len(data.ablation_order) == 4
    assert len(data.low_data_classical["CYP3A4_Substrate_CarbonMangels"]) == 4
    assert len(data.low_data_quantum["Half_Life_Obach"]) == 4
    assert "CYP Substrates" in data.shap_groups
    assert len(data.shap_top_descriptors) == 3

    rc = gc.main(
        [
            "--baselines-json",
            str(base_path),
            "--ablation-json",
            str(abl_path),
            "--out-dir",
            str(out_dir),
        ]
    )
    assert rc == 0
    for name in EXPECTED_FILES:
        _assert_valid_png(out_dir / name)


def test_json_loading_schema_variant_flat_lists(tmp_path: Path) -> None:
    """Verify alternative flat/list-pair JSON shape is handled gracefully."""
    baselines_payload = {
        t["key"]: {
            "LightGBM": [0.50 + 0.02 * idx, 0.015],
            "low_data_curves": {
                "LightGBM": {
                    "25%": [0.42, 0.03],
                    "50%": [0.46, 0.02],
                    "75%": [0.49, 0.02],
                    "100%": [0.50 + 0.02 * idx, 0.015],
                }
            },
        }
        for idx, t in enumerate(gc.TASKS)
    }
    ablation_payload = {
        "tasks": {
            t["key"]: {
                "ablations": {
                    "ablation_1": {"score": 0.50 + 0.02 * idx, "std_score": 0.015},
                    "ablation_5_full": {"score": 0.56 + 0.02 * idx, "std_score": 0.012},
                },
                "learning_curves": {
                    "0.25": 0.48,
                    "0.50": 0.52,
                    "0.75": 0.55,
                    "1.00": 0.56 + 0.02 * idx,
                },
                "shap": {
                    "Classical": 0.60,
                    "Quantum_SQD": 0.25,
                    "QRC_Floquet": 0.15,
                },
            }
            for idx, t in enumerate(gc.TASKS)
        },
        "shap_summary": {
            "quantum_descriptors": {
                "qc_homo_lumo_gap": 0.077,
                "qrc_floquet_corr": 0.055,
            }
        },
    }

    base_path = tmp_path / "base_flat.json"
    abl_path = tmp_path / "abl_flat.json"
    out_dir = tmp_path / "charts_flat"
    base_path.write_text(json.dumps(baselines_payload), encoding="utf-8")
    abl_path.write_text(json.dumps(ablation_payload), encoding="utf-8")

    rc = gc.main(
        [
            "--baselines-json",
            str(base_path),
            "--ablation-json",
            str(abl_path),
            "--out-dir",
            str(out_dir),
        ]
    )
    assert rc == 0
    for name in EXPECTED_FILES:
        _assert_valid_png(out_dir / name)


def test_forbidden_citation_absent_and_verified_citations_present() -> None:
    deck_text = (SLIDES_DIR / "DECK_7_SLIDES.md").read_text(encoding="utf-8")
    script_text = (SLIDES_DIR / "SPEAKER_SCRIPT.md").read_text(encoding="utf-8")
    combined = deck_text + "\n" + script_text
    forbidden = "2601." + "00656"
    assert forbidden not in combined

    for required in (
        "0.474",
        "0.667",
        "0.536",
        "0.576",
        "CAS(63,58)",
        "CAS(8e,6o)",
        "2412.06758",
        "2603.03109",
        "2603.22778",
        "2610.16379",
    ):
        assert required in deck_text, f"Missing required verified citation/number in DECK_7_SLIDES.md: {required}"
