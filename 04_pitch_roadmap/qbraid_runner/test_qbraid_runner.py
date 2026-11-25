"""Pytest suite for CytoQ-ADMET qbraid_runner deliverables."""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import pytest

RUNNER_DIR = Path(__file__).resolve().parent
if str(RUNNER_DIR) not in sys.path:
    sys.path.insert(0, str(RUNNER_DIR))

import qbraid_execute  # noqa: E402
import resource_roadmap  # noqa: E402


# ---------------------------------------------------------------------------
# Tests for qbraid_execute.py
# ---------------------------------------------------------------------------

def test_dry_run_all_workloads_and_json_serialization(tmp_path: Path) -> None:
    out_file = tmp_path / "dry_run.json"
    result = qbraid_execute.run_pipeline(
        mode="all",
        backend="gpu-sv",
        shots=512,
        dry_run=True,
        t_steps=3,
        n_molecules=2,
    )
    assert result["execution_mode"] == "dry_run"
    assert result["resolved_device"]["qbraid_device_id"] == "qbraid:qbraid:sim:gpu-sv"

    qrc = result["qrc_batch"]
    assert qrc["n_qubits"] == 12
    assert qrc["n_molecules"] == 2
    assert qrc["t_steps"] == 3
    assert qrc["n_circuits"] == 6
    for circ in qrc["circuits"]:
        assert circ["metrics"]["n_qubits"] == 12
        assert circ["metrics"]["transpiled_two_qubit_gates"] > 0
        assert circ["metrics"]["transpiled_depth"] > 0
        assert circ["observables"] is None

    sqd = result["sqd_batch"]
    assert sqd["n_qubits"] == 12
    assert sqd["active_space"]["n_spatial_orbitals"] == 6
    assert sqd["active_space"]["target_n_alpha"] == 4
    assert sqd["active_space"]["target_n_beta"] == 4
    assert sqd["active_space"]["target_sz"] == 0
    for circ in sqd["circuits"]:
        assert circ["metrics"]["n_qubits"] == 12
        assert circ["metrics"]["transpiled_two_qubit_gates"] > 0
        assert circ["postselection"] is None

    # JSON round-trip
    out_file.write_text(json.dumps(result, indent=2), encoding="utf-8")
    loaded = json.loads(out_file.read_text(encoding="utf-8"))
    assert loaded["qrc_batch"]["n_qubits"] == 12
    assert loaded["sqd_batch"]["n_qubits"] == 12


def test_aer_fallback_qrc_and_sqd_execution() -> None:
    result = qbraid_execute.run_pipeline(
        mode="all",
        backend="gpu-sv",
        shots=256,
        dry_run=False,
        t_steps=2,
        n_molecules=2,
        seed=7,
    )
    assert result["execution_mode"] == "aer_fallback"

    # Floquet QRC non-empty feature vectors and bounded expectation values
    qrc = result["qrc_batch"]
    expected_dim_per_step = 12 + qrc["n_lattice_edges"]
    assert qrc["feature_dim_per_step"] == expected_dim_per_step
    assert qrc["total_feature_dim_per_molecule"] == 2 * expected_dim_per_step
    assert len(qrc["molecule_feature_vectors"]) == 2

    for mol_id, vec in qrc["molecule_feature_vectors"].items():
        assert len(vec) == qrc["total_feature_dim_per_molecule"]
        assert any(abs(v) > 1e-6 for v in vec), f"Feature vector for {mol_id} should be non-trivial"
        assert all(-1.0 <= v <= 1.0 for v in vec)

    # SQD bitstring conservation & post-selection diagnostics
    sqd = result["sqd_batch"]
    assert sqd["postselection_summary"]["total_shots"] == 256 * sqd["n_circuits"]
    assert sqd["postselection_summary"]["overall_retention_rate"] == pytest.approx(1.0)

    for circ in sqd["circuits"]:
        post = circ["postselection"]
        assert post is not None
        assert post["total_shots"] == 256
        assert post["valid_sector_shots"] == 256
        assert post["rejected_shots"] == 0
        assert post["retention_rate"] == pytest.approx(1.0)
        assert post["unique_valid_bitstrings"] >= 1
        assert post["subspace_proxy_energy_ha"] is not None
        # Verify every retained bitstring actually has 4 alpha + 4 beta electrons
        for entry in post["top_bitstrings"]:
            bs = entry["bitstring"]
            assert len(bs) == 12
            alpha_ones = sum(1 for q in range(6) if bs[11 - q] == "1")
            beta_ones = sum(1 for q in range(6, 12) if bs[11 - q] == "1")
            assert alpha_ones == 4
            assert beta_ones == 4


def test_sqd_postselection_filters_sector_leakage() -> None:
    # Mix valid (N_alpha=4, N_beta=4) and invalid bitstrings
    valid_hf = "001111" + "001111"  # qubits 0..3 = 1 (4 alpha), qubits 6..9 = 1 (4 beta)
    invalid_3_4 = "001111" + "000111"  # 3 alpha, 4 beta -> rejected
    invalid_5_4 = "001111" + "011111"  # 5 alpha, 4 beta -> rejected
    counts = {valid_hf: 70, invalid_3_4: 20, invalid_5_4: 10}

    post = qbraid_execute.postselect_sqd_counts(counts, n_spatial_orbitals=6, target_n_alpha=4, target_n_beta=4)
    assert post["total_shots"] == 100
    assert post["valid_sector_shots"] == 70
    assert post["rejected_shots"] == 30
    assert post["retention_rate"] == pytest.approx(0.7)
    assert post["unique_valid_bitstrings"] == 1
    assert post["top_bitstrings"][0]["bitstring"] == valid_hf


def test_aquila_analog_spec_constraints() -> None:
    spec = qbraid_execute.build_aquila_analog_spec([0.1] * 12, spacing_um=5.5, evolution_time_us=2.0)
    assert spec["n_atoms"] == 12
    assert spec["min_pairwise_distance_um"] >= 4.0
    assert len(spec["positions_um"]) == 12
    assert len(spec["schedule"]["time_points_us"]) == 4

    with pytest.raises(ValueError, match="4.0"):
        qbraid_execute.build_aquila_analog_spec([0.1] * 12, spacing_um=3.2)


def test_qbraid_live_mock_integration(monkeypatch: pytest.MonkeyPatch) -> None:
    """Exercise the qbraid>=0.13.0 QbraidProvider code path using a mock provider."""
    valid_hf = "001111001111"

    class MockResultData:
        def get_counts(self) -> dict[str, int]:
            return {valid_hf: 64}

    class MockJob:
        def result(self) -> SimpleNamespace:
            return SimpleNamespace(data=MockResultData())

    class MockDevice:
        def run(self, qc: object, shots: int = 64) -> MockJob:
            return MockJob()

    class MockProvider:
        def get_device(self, device_id: str) -> MockDevice:
            assert device_id == "qbraid:qbraid:sim:gpu-sv"
            return MockDevice()

    monkeypatch.setattr(qbraid_execute, "HAS_QBRAID", True)
    monkeypatch.setattr(qbraid_execute, "QbraidProvider", MockProvider)
    monkeypatch.setattr(qbraid_execute, "_has_qbraid_credentials", lambda: True)
    monkeypatch.setattr(qbraid_execute, "qbraid", SimpleNamespace())

    result = qbraid_execute.run_pipeline(mode="sqd", backend="gpu-sv", shots=64, dry_run=False)
    assert result["execution_mode"] == "qbraid_live"
    assert result["fallback_reason"] is None
    assert result["sqd_batch"]["postselection_summary"]["valid_sector_shots"] == 64 * 3


def test_qbraid_execute_cli_dry_run_and_aer(tmp_path: Path) -> None:
    out_dry = tmp_path / "cli_dry.json"
    proc = subprocess.run(
        [
            sys.executable,
            str(RUNNER_DIR / "qbraid_execute.py"),
            "--mode",
            "all",
            "--backend",
            "aws:quera:qpu:aquila",
            "--shots",
            "128",
            "--dry-run",
            "--out",
            str(out_dry),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    data = json.loads(out_dry.read_text(encoding="utf-8"))
    assert data["execution_mode"] == "dry_run"
    assert data["resolved_device"]["qbraid_device_id"] == "aws:quera:qpu:aquila"

    out_aer = tmp_path / "cli_aer.json"
    proc_aer = subprocess.run(
        [
            sys.executable,
            str(RUNNER_DIR / "qbraid_execute.py"),
            "--mode",
            "qrc",
            "--backend",
            "qbraid_ionq",
            "--shots",
            "128",
            "--t-steps",
            "2",
            "--n-molecules",
            "1",
            "--out",
            str(out_aer),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_aer.returncode == 0, proc_aer.stderr
    data_aer = json.loads(out_aer.read_text(encoding="utf-8"))
    assert data_aer["execution_mode"] == "aer_fallback"
    assert len(data_aer["qrc_batch"]["molecule_feature_vectors"]["CYP_REF_001"]) == 2 * (12 + 17)


# ---------------------------------------------------------------------------
# Tests for resource_roadmap.py
# ---------------------------------------------------------------------------

def test_roadmap_three_eras_specs_and_monotonic_scaling() -> None:
    roadmap = resource_roadmap.build_roadmap()

    assert "era_1_nisq_2026" in roadmap
    assert "era_2_gqe_sqd_2027" in roadmap
    assert "era_3_ftqc_compound_i" in roadmap

    e1 = roadmap["era_1_nisq_2026"]
    e2 = roadmap["era_2_gqe_sqd_2027"]
    e3 = roadmap["era_3_ftqc_compound_i"]

    assert e1["floquet_qrc"]["qubits"] == 12
    assert e1["cyp450_sqd"]["active_space"] == "CAS(8e,6o)"
    assert e1["cyp450_sqd"]["qubits"] == 12

    assert e2["cas_24e_24o"]["qubits"] == 48
    assert e2["cas_35e_35o_70q"]["qubits"] == 70
    assert e2["cas_35e_35o_70q"]["active_space"] == "CAS(35e,35o)"

    ft = e3["compound_i_cas63_58"]
    assert ft["active_space"] == "CAS(63,58)"
    assert ft["system_spin_orbitals"] == 116
    assert ft["sparse_qubitization"]["logical_qubits"] > 1000
    assert ft["sparse_qubitization"]["toffoli_count"] > 1e9
    assert ft["sparse_qubitization"]["t_count_catalytic_4x"] == 4 * ft["sparse_qubitization"]["toffoli_count"]
    assert ft["representative_ftqc_footprint"]["total_physical_qubits"] > 1_000_000

    # Strict monotonic scaling across Era 1 -> Era 2 -> Era 3
    summary = roadmap["monotonic_scaling_summary"]
    assert len(summary) == 3
    assert summary[0]["qubits"] < summary[1]["qubits"] < summary[2]["qubits"]
    assert summary[0]["spatial_orbitals"] < summary[1]["spatial_orbitals"] < summary[2]["spatial_orbitals"]
    assert summary[0]["gate_complexity_metric"] < summary[1]["gate_complexity_metric"] < summary[2]["gate_complexity_metric"]
    assert summary[0]["shot_or_toffoli_budget"] < summary[1]["shot_or_toffoli_budget"] < summary[2]["shot_or_toffoli_budget"]

    # Check verified literature citations are present
    serialized = json.dumps(roadmap)
    for required_ref in ("2603.22778", "2610.16379", "2412.06758", "2603.03109", "Maekawa", "Kumar", "Blunt"):
        assert required_ref in serialized


def test_roadmap_markdown_and_cli(tmp_path: Path) -> None:
    prefix = tmp_path / "cytoq_roadmap"
    proc = subprocess.run(
        [
            sys.executable,
            str(RUNNER_DIR / "resource_roadmap.py"),
            "--format",
            "both",
            "--out",
            str(prefix),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr

    json_file = tmp_path / "cytoq_roadmap.json"
    md_file = tmp_path / "cytoq_roadmap.md"
    assert json_file.exists()
    assert md_file.exists()

    parsed = json.loads(json_file.read_text(encoding="utf-8"))
    assert parsed["era_3_ftqc_compound_i"]["compound_i_cas63_58"]["active_space"] == "CAS(63,58)"

    md_text = md_file.read_text(encoding="utf-8")
    assert "CAS(8e,6o)" in md_text
    assert "CAS(35e,35o)" in md_text
    assert "CAS(63,58)" in md_text
    assert "| Era | Qubits |" in md_text


def test_forbidden_citation_absent_from_all_files() -> None:
    forbidden_id = "2601." + "00656"
    for path in RUNNER_DIR.rglob("*"):
        if path.is_file() and path.suffix in {".py", ".json", ".md", ".txt"}:
            content = path.read_text(encoding="utf-8", errors="ignore")
            assert forbidden_id not in content, f"Forbidden arXiv ID found in {path}"
