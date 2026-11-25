"""Unit and integration tests for quantum-chemical & CYP450 soft-spot features."""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
import pytest

from reactivity_features import (
    BENCHMARK_CYP_SUBSTRATES,
    QC_FEATURE_NAMES,
    PySCFBackend,
    XTBBackend,
    compute_pyscf_fukui,
    extract_molecule_qc_features,
    extract_qc_feature_matrix,
    extract_rdkit_softspot_features,
    generate_3d_conformer,
    load_qc_features_npz,
    main,
    resolve_qm_backend,
    save_qc_features_npz,
    validate_qc_npz,
)
from reactivity_features.extract_qc_features import (
    CYP_SOFTSPOT_NAMES,
    QM_FEATURE_NAMES,
    QM_SOFTSPOT_INTERACTION_NAMES,
    RDKIT_3D_NAMES,
    RDKIT_GASTEIGER_NAMES,
)

SUBSTRATES_BY_NAME = {name: smi for _mid, name, smi in BENCHMARK_CYP_SUBSTRATES}


def test_etkdg_3d_conformers_on_cyp_probes() -> None:
    """3D ETKDGv3 embedding produces deterministic, finite geometries on CYP probes."""
    expected_heavy = {
        "midazolam": 23,
        "warfarin": 23,
        "dextromethorphan": 20,
    }
    for name, n_heavy in expected_heavy.items():
        smi = SUBSTRATES_BY_NAME[name]
        c1 = generate_3d_conformer(smi, seed=42, num_confs=1, optimize_ff="mmff94")
        c2 = generate_3d_conformer(smi, seed=42, num_confs=1, optimize_ff="mmff94")

        assert c1.success_2d is True
        assert c1.success_3d is True
        assert c1.heavy_atom_count == n_heavy
        assert c1.coords_angstrom is not None
        assert c1.coords_angstrom.shape == (len(c1.symbols), 3)
        assert np.all(np.isfinite(c1.coords_angstrom))
        assert np.allclose(c1.coords_angstrom, c2.coords_angstrom, atol=1e-6)


def test_etkdg_multiconf_and_invalid_smiles() -> None:
    """Multi-conformer lowest-energy selection and invalid SMILES fail cleanly."""
    warfarin_multi = generate_3d_conformer(
        SUBSTRATES_BY_NAME["warfarin"], seed=7, num_confs=3, optimize_ff="uff"
    )
    assert warfarin_multi.success_3d is True
    assert warfarin_multi.ff_energy is not None
    assert np.isfinite(warfarin_multi.ff_energy)

    bad = generate_3d_conformer("NOT_A_VALID_SMILES_$$$", seed=42)
    assert bad.success_2d is False
    assert bad.success_3d is False
    assert bad.mol_2d is None
    assert bad.error == "invalid_smiles"


def test_pyscf_hf_and_fukui_physics() -> None:
    """PySCF HF/STO-3G yields valid global descriptors and normalized Fukui indices."""
    backend = PySCFBackend(method="hf", basis="sto-3g", max_qm_atoms=20)
    assert backend.is_available()

    for drug in ("caffeine", "phenacetin", "acetaminophen"):
        conf = generate_3d_conformer(SUBSTRATES_BY_NAME[drug], seed=42)
        qm = backend.run(conf)
        assert qm.converged is True, f"{drug} failed: {qm.error}"
        assert qm.homo_ev < qm.lumo_ev
        assert qm.homo_lumo_gap_ev > 0.0
        assert qm.chemical_hardness_ev > 0.0
        assert qm.electrophilicity_ev > 0.0
        assert qm.total_energy_eh < 0.0
        assert np.isfinite(qm.dipole_debye) and qm.dipole_debye >= 0.0

        assert qm.atomic_charges is not None
        assert np.isclose(np.sum(qm.atomic_charges), float(conf.charge), atol=1e-5)

        for f_arr in (qm.fukui_f0, qm.fukui_fminus, qm.fukui_fplus):
            assert f_arr is not None
            assert f_arr.shape == (len(conf.symbols),)
            assert np.all(f_arr >= 0.0)
            assert np.isclose(np.sum(f_arr), 1.0, atol=1e-10)


def test_pyscf_b3lyp_and_direct_fukui_helper() -> None:
    """B3LYP/STO-3G and compute_pyscf_fukui satisfy physical normalization."""
    conf = generate_3d_conformer("CCO", seed=42)
    be = PySCFBackend(method="b3lyp", basis="sto-3g", max_qm_atoms=10)
    atoms = [(s, tuple(xyz)) for s, xyz in zip(conf.symbols, conf.coords_angstrom)]
    pm, mf = be._build_and_run_scf(atoms, charge=0, spin=0)
    assert mf.converged
    fukui = compute_pyscf_fukui(pm, mf)
    for key in ("f0", "f_minus", "f_plus"):
        arr = fukui[key]
        assert np.all(arr >= 0.0)
        assert np.isclose(np.sum(arr), 1.0, atol=1e-12)

    res = be.run(conf)
    assert res.converged is True
    assert res.homo_lumo_gap_ev > 0.0


def test_rdkit_cyp_softspots_and_gasteiger() -> None:
    """CYP450 SMARTS motifs and Gasteiger charges fire on canonical CYP probes."""
    probes = {
        "midazolam": SUBSTRATES_BY_NAME["midazolam"],
        "warfarin": SUBSTRATES_BY_NAME["warfarin"],
        "dextromethorphan": SUBSTRATES_BY_NAME["dextromethorphan"],
        "phenacetin": SUBSTRATES_BY_NAME["phenacetin"],
        "verapamil": SUBSTRATES_BY_NAME["verapamil"],
        "thioridazine": "CN1CCCCC1CCN1c2ccccc2Sc2ccc(SC)cc21",
    }
    results = {}
    for name, smi in probes.items():
        conf = generate_3d_conformer(smi, seed=42)
        info = extract_rdkit_softspot_features(conf)
        assert info["gasteiger_valid"] is True
        assert info["shape3d_valid"] is True
        assert info["softspot_valid"] is True
        for k, v in info["values"].items():
            assert np.isfinite(v), f"{name} {k} not finite: {v}"
        results[name] = info["values"]

    assert results["midazolam"]["cyp_benzylic_ch_count"] >= 2
    assert results["midazolam"]["cyp_alpha_hetero_ch_count"] >= 1
    assert results["warfarin"]["cyp_benzylic_ch_count"] >= 1
    assert results["warfarin"]["cyp_activated_arom_ch_count"] >= 1
    assert results["phenacetin"]["cyp_o_dealkylation_count"] == 1
    assert results["dextromethorphan"]["cyp_o_dealkylation_count"] == 1
    assert results["dextromethorphan"]["cyp_n_dealkylation_count"] >= 2
    assert results["dextromethorphan"]["cyp_tert_amine_nox_count"] == 1
    assert results["verapamil"]["cyp_o_dealkylation_count"] == 4
    assert results["thioridazine"]["cyp_s_oxidation_count"] >= 1


def test_qc_mask_missingness_and_imputation() -> None:
    """Exceeding max_qm_atoms or invalid SMILES sets qc_mask=0 without NaNs."""
    molecules = [
        ("MOL_CAFFEINE", SUBSTRATES_BY_NAME["caffeine"]),  # 14 heavy atoms -> QM runs
        ("MOL_MIDAZOLAM", SUBSTRATES_BY_NAME["midazolam"]),  # 23 heavy atoms -> QM skipped
        ("MOL_BAD", "INVALID_SMILES"),  # invalid -> all 0s
    ]
    backend = PySCFBackend(method="hf", basis="sto-3g", max_qm_atoms=16)
    ds = extract_qc_feature_matrix(
        molecules, qm_backend=backend, seed=42, impute_strategy="mean"
    )

    feats = ds["qc_features"]
    mask = ds["qc_mask"]
    names = list(ds["qc_names"])

    assert feats.shape == (3, len(QC_FEATURE_NAMES))
    assert mask.shape == (3, len(QC_FEATURE_NAMES))
    assert feats.dtype == np.float32
    assert mask.dtype == np.uint8
    assert np.all(np.isfinite(feats))

    qm_indices = [names.index(n) for n in QM_FEATURE_NAMES + QM_SOFTSPOT_INTERACTION_NAMES]
    rdkit_indices = [
        names.index(n)
        for n in RDKIT_GASTEIGER_NAMES + RDKIT_3D_NAMES + CYP_SOFTSPOT_NAMES
    ]

    # Row 0 (caffeine): all valid
    assert np.all(mask[0] == 1)
    # Row 1 (midazolam): QM masked out (0), RDKit valid (1)
    assert np.all(mask[1, qm_indices] == 0)
    assert np.all(mask[1, rdkit_indices] == 1)
    # Column-mean imputation copies caffeine's valid QM value into midazolam's missing QM entries
    assert np.allclose(feats[1, qm_indices], feats[0, qm_indices], atol=1e-6)
    # Row 2 (invalid SMILES): all masked out (0), still finite
    assert np.all(mask[2] == 0)
    assert np.all(np.isfinite(feats[2]))


def test_xtb_backend_clean_unavailability() -> None:
    """XTBBackend handles unavailable CLI/tblite cleanly without crashing."""
    xtb = XTBBackend()
    conf = generate_3d_conformer(SUBSTRATES_BY_NAME["caffeine"], seed=42)
    if not xtb.is_available():
        res = xtb.run(conf)
        assert res.converged is False
        assert res.error == "xtb_unavailable"
        resolved = resolve_qm_backend("auto", max_qm_atoms=20)
        assert isinstance(resolved, PySCFBackend)

    null_be = resolve_qm_backend("none")
    vec, mask, meta = extract_molecule_qc_features(
        SUBSTRATES_BY_NAME["caffeine"], qm_backend=null_be
    )
    assert meta["qm_converged"] is False
    assert np.sum(mask) == len(RDKIT_GASTEIGER_NAMES) + len(RDKIT_3D_NAMES) + len(CYP_SOFTSPOT_NAMES)
    assert np.isnan(vec[0])  # un-imputed single-molecule vector marks missing as NaN


def test_npz_roundtrip_and_cli_entrypoint(tmp_path: Path) -> None:
    """CLI --demo and --molecules-csv produce schema-valid .npz artifacts."""
    out_demo = tmp_path / "demo_qc.npz"
    rc = main(
        [
            "--demo",
            "--qm-backend",
            "pyscf",
            "--qm-method",
            "hf",
            "--max-qm-atoms",
            "15",
            "--limit",
            "4",
            "--output",
            str(out_demo),
        ]
    )
    assert rc == 0
    summary = validate_qc_npz(out_demo)
    assert summary["num_molecules"] == 4
    assert summary["num_features"] == len(QC_FEATURE_NAMES)

    loaded = load_qc_features_npz(out_demo)
    assert loaded["qc_features"].dtype == np.float32
    assert loaded["qc_mask"].dtype == np.uint8
    assert loaded["mol_ids"].shape == (4,)
    assert loaded["qc_names"].shape == (len(QC_FEATURE_NAMES),)

    # Also test CSV ingestion path with --qm-backend none for fast round-trip
    csv_path = tmp_path / "molecules_master.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["mol_id", "canonical_smiles", "inchikey"])
        writer.writerow(["MOL_00000", SUBSTRATES_BY_NAME["caffeine"], "DUMMY_KEY_1"])
        writer.writerow(["MOL_00001", SUBSTRATES_BY_NAME["warfarin"], "DUMMY_KEY_2"])

    out_csv = tmp_path / "csv_qc.npz"
    rc2 = main(
        [
            "--molecules-csv",
            str(csv_path),
            "--qm-backend",
            "none",
            "--output",
            str(out_csv),
        ]
    )
    assert rc2 == 0
    summary2 = validate_qc_npz(out_csv)
    assert summary2["num_molecules"] == 2
    loaded2 = load_qc_features_npz(out_csv)
    assert list(loaded2["mol_ids"]) == ["MOL_00000", "MOL_00001"]
    # Save round-trip sanity
    out_copy = tmp_path / "copy.npz"
    save_qc_features_npz(out_copy, loaded2)
    validate_qc_npz(out_copy)
