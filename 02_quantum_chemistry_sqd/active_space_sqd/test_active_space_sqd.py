"""Deterministic pytest suite for active_space_sqd."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

_PKG_ROOT = Path(__file__).resolve().parent.parent
if str(_PKG_ROOT) not in sys.path:
    sys.path.insert(0, str(_PKG_ROOT))

import numpy as np
import pytest

from active_space_sqd import (
    HARTREE_TO_KCAL_MOL,
    SQDSamplerConfig,
    build_active_space_hamiltonian,
    compute_spin_gap,
    solve_active_space_sqd,
    summarize_sqd_descriptors,
)


def test_h2_sto3g_cas22_matches_fci_and_trim_policy() -> None:
    ham = build_active_space_hamiltonian(
        name="H2_test",
        atom="H 0 0 0; H 0 0 0.735",
        charge=0,
        spin=0,
        basis="sto-3g",
        ncas=2,
        nelecas=(1, 1),
        method="RHF",
        compute_full_fci=True,
    )
    assert ham.h1e.shape == (2, 2)
    assert ham.h2e.shape == (2, 2, 2, 2)
    assert ham.e_fci is not None
    assert np.isfinite(ham.ecore)

    res = solve_active_space_sqd(
        ham,
        sampler_config=SQDSamplerConfig(shots=2048, reps=2, backend_mode="aer", seed=42),
        samples_per_batch=32,
        num_batches=2,
        trim_ratio=0.8,
        seed=42,
    )
    assert abs(res.e_sqd - ham.e_fci) < 1e-4
    assert res.e_corr < -0.01
    assert res.trim_policy_config["samples_per_batch"] == 32
    assert res.subspace_dim_total >= 2


def test_lih_sto3g_cas44_and_full_fci() -> None:
    ham_cas44 = build_active_space_hamiltonian(
        name="LiH_CAS44",
        atom="Li 0 0 0; H 0 0 1.595",
        charge=0,
        spin=0,
        basis="sto-3g",
        ncas=4,
        nelecas=(2, 2),
        method="RHF",
    )
    assert ham_cas44.h1e.shape == (4, 4)
    assert ham_cas44.h2e.shape == (4, 4, 4, 4)

    res_cas44 = solve_active_space_sqd(
        ham_cas44,
        sampler_config=SQDSamplerConfig(shots=4096, reps=3, backend_mode="aer", seed=42),
        samples_per_batch=16,
        num_batches=2,
        trim_ratio=0.8,
        seed=42,
    )
    assert abs(res_cas44.error_vs_casci) < 1e-4
    assert res_cas44.e_corr < -1e-4

    ham_full = build_active_space_hamiltonian(
        name="LiH_CAS46",
        atom="Li 0 0 0; H 0 0 1.595",
        charge=0,
        spin=0,
        basis="sto-3g",
        ncas=6,
        nelecas=(2, 2),
        method="RHF",
        compute_full_fci=True,
    )
    assert ham_full.e_fci is not None
    res_full = solve_active_space_sqd(
        ham_full,
        sampler_config=SQDSamplerConfig(shots=4096, reps=4, backend_mode="aer", seed=42),
        samples_per_batch=64,
        num_batches=4,
        trim_ratio=0.75,
        seed=42,
    )
    assert abs(res_full.e_sqd - ham_full.e_fci) < 1e-4
    assert res_full.e_corr < -0.01


def test_bs_uhf_stretched_h2_spin_symmetry_breaking() -> None:
    ham_bs = build_active_space_hamiltonian(
        name="H2_stretched_BS",
        atom="H 0 0 0; H 0 0 2.0",
        charge=0,
        spin=0,
        basis="sto-3g",
        ncas=2,
        nelecas=(1, 1),
        method="BS-UHF",
        compute_full_fci=True,
    )
    assert ham_bs.scf_converged
    assert ham_bs.s2_scf > 0.5
    assert ham_bs.spin_contamination > 0.5
    assert len(ham_bs.uno_occupancies) == 2
    assert 0.5 < ham_bs.uno_occupancies[1] < 1.0 < ham_bs.uno_occupancies[0] < 1.5
    assert ham_bs.h1e.shape == (2, 2)
    assert ham_bs.h2e.shape == (2, 2, 2, 2)

    res = solve_active_space_sqd(
        ham_bs,
        sampler_config=SQDSamplerConfig(shots=2048, reps=2, backend_mode="aer", seed=42),
        samples_per_batch=32,
        num_batches=1,
        seed=42,
    )
    assert ham_bs.e_fci is not None
    assert abs(res.e_sqd - ham_bs.e_fci) < 1e-4
    assert res.e_corr < -0.10


def test_feo_cas86_spin_states_and_spin_gap() -> None:
    geom = "Fe 0 0 0; O 0 0 1.65"
    ham_singlet = build_active_space_hamiltonian(
        name="[FeO]2+",
        atom=geom,
        charge=2,
        spin=0,
        basis="6-31g",
        ncas=6,
        nelecas=(4, 4),
        method="BS-UHF",
        spin_label="singlet",
    )
    ham_triplet = build_active_space_hamiltonian(
        name="[FeO]2+",
        atom=geom,
        charge=2,
        spin=2,
        basis="6-31g",
        ncas=6,
        nelecas=(5, 3),
        method="ROHF",
        spin_label="triplet",
    )

    assert ham_singlet.h1e.shape == (6, 6)
    assert ham_singlet.h2e.shape == (6, 6, 6, 6)
    assert ham_singlet.s2_scf > 1.0
    assert len(ham_singlet.uno_occupancies) == 6
    assert ham_triplet.h1e.shape == (6, 6)

    res_singlet = solve_active_space_sqd(
        ham_singlet,
        sampler_config=SQDSamplerConfig(shots=4096, reps=4, backend_mode="aer", seed=42),
        samples_per_batch=64,
        num_batches=4,
        trim_ratio=0.75,
        seed=42,
    )
    res_triplet = solve_active_space_sqd(
        ham_triplet,
        sampler_config=SQDSamplerConfig(shots=4096, reps=4, backend_mode="aer", seed=42),
        samples_per_batch=48,
        num_batches=4,
        trim_ratio=0.75,
        seed=42,
    )

    assert res_singlet.e_corr < -0.1
    assert res_triplet.e_corr <= 0.0
    assert abs(res_singlet.error_vs_casci) < 1e-3
    assert abs(res_triplet.error_vs_casci) < 1e-3

    gap = compute_spin_gap(res_singlet, res_triplet)
    assert np.isfinite(gap["delta_e_sqd_ha"])
    assert np.isfinite(gap["delta_e_sqd_kcal_mol"])
    assert abs(gap["delta_e_sqd_kcal_mol"] - gap["delta_e_sqd_ha"] * HARTREE_TO_KCAL_MOL) < 1e-9
    assert abs(gap["sqd_gap_error_kcal_mol"]) < 1.0

    desc = summarize_sqd_descriptors(res_singlet)
    assert desc["active_space"] == "CAS(8e,6o)"
    assert desc["sqd_radical_index"] > 0.0


def test_noisy_configuration_recovery_and_qbraid_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("QBRAID_API_KEY", raising=False)
    ham = build_active_space_hamiltonian(
        name="LiH_noisy",
        atom="Li 0 0 0; H 0 0 1.595",
        charge=0,
        spin=0,
        basis="sto-3g",
        ncas=4,
        nelecas=(2, 2),
        method="RHF",
    )
    res = solve_active_space_sqd(
        ham,
        sampler_config=SQDSamplerConfig(
            shots=2048,
            reps=2,
            backend_mode="qbraid",
            depolarizing_noise=0.01,
            seed=42,
        ),
        samples_per_batch=16,
        num_batches=2,
        trim_ratio=0.8,
        seed=42,
    )
    assert res.backend_metadata["requested_backend"] == "qbraid"
    assert res.backend_metadata["fallback_used"] is True
    assert res.backend_metadata["executed_backend"] == "aer_fallback"
    assert res.num_unique_sampled_bitstrings > res.num_valid_sector_bitstrings
    assert abs(res.error_vs_casci) < 1e-3


def test_sqd_benchmarks_json_schema_and_values() -> None:
    artifact_path = (
        Path(__file__).resolve().parent.parent / "artifacts" / "sqd_benchmarks.json"
    )
    assert artifact_path.exists(), f"Missing benchmark artifact at {artifact_path}"
    raw_text = artifact_path.read_text(encoding="utf-8")
    assert "2601.00656" not in raw_text

    data = json.loads(raw_text)
    assert "metadata" in data
    assert "benchmarks" in data
    assert "spin_gaps" in data
    assert "descriptors" in data

    refs = data["metadata"]["literature_references"]
    assert "arXiv:2607.05786" in refs
    assert "arXiv:2611.04496" in refs

    names = {b["name"] for b in data["benchmarks"]}
    assert "[FeO]2+" in names
    assert "Imidazole_CYP_ligand" in names
    assert "Phenol_CYP_substrate" in names
    assert "H2_eq" in names
    assert "LiH" in names

    for b in data["benchmarks"]:
        assert np.isfinite(b["e_hf_active"])
        assert np.isfinite(b["e_sqd"])
        assert np.isfinite(b["e_corr"])
        assert b["e_corr"] <= 1e-9
        assert b["subspace_dim_total"] >= 1

    assert len(data["spin_gaps"]) >= 3
    for gap in data["spin_gaps"]:
        assert np.isfinite(gap["delta_e_sqd_ha"])
        assert np.isfinite(gap["delta_e_sqd_kcal_mol"])
        assert abs(gap["sqd_gap_error_kcal_mol"]) < 1.0
