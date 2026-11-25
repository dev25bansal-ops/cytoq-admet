"""Offline unit and integration tests for classical_anchor featurization and baselines."""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
import pytest
from rdkit import Chem
from rdkit.Chem import rdMolDescriptors

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

import featurize_classical  # noqa: E402
import run_baselines  # noqa: E402


SYNTHETIC_SMILES: List[str] = [
    "CCO",
    "CC(=O)O",
    "c1ccccc1",
    "Cc1ccccc1",
    "CC(=O)Oc1ccccc1C(=O)O",
    "CC(C)Cc1ccc(C(C)C(=O)O)cc1",
    "CN1C=NC2=C1C(=O)N(C(=O)N2C)C",
    "COc1ccc2[nH]c(S(=O)Cc3ncc(C)c(OC)c3C)nc2c1",
    "CC(C)(C)NCC(O)c1ccc(O)c(CO)c1",
    "Clc1ccc(C(c2ccccc2)c2ccc(Cl)cc2)cc1",
    "Fc1ccc(C(=O)CCCN2CCC(O)(c3ccc(Cl)cc3)CC2)cc1",
    "c1ccncc1",
    "c1ccc2ccccc2c1",
    "CC(N)Cc1ccccc1",
    "CCN(CC)CC",
    "CCOCC",
    "CC(=O)Nc1ccc(O)cc1",
    "O=C(O)c1ccccc1O",
    "COC(=O)c1ccccc1",
    "CCS(=O)(=O)CC",
    "c1ccc(Nc2ccccc2)cc1",
    "CC1CCCCC1",
    "O=C1CCCCN1",
    "c1cnc2ccccc2n1",
    "Brc1ccccc1",
    "FC(F)(F)c1ccccc1",
    "CC(C)NCC(O)COc1cccc2ccccc12",
    "COc1cc2ncnc(Nc3ccc(F)c(Cl)c3)c2cc1OC",
    "CN(C)CCC=C1c2ccccc2CCc2ccccc12",
    "CC1(C)SC2C(NC(=O)Cc3ccccc3)C(=O)N2C1C(=O)O",
    "Nc1ccc(S(=O)(=O)Nc2nccs2)cc1",
    "Oc1ccc(Cl)cc1Cc1cc(Cl)ccc1O",
    "CC(=O)c1ccc(C)cc1",
    "O=Cc1ccc(OC)cc1",
    "CCCC(=O)Nc1ccc(OCC(O)CNC(C)C)c(C(C)=O)c1",
    "Cc1nc(N)nc2c1ncn2C1OC(CO)C(O)C1O",
    "CN1CCC23c4c5ccc(O)c4OC2C(O)C=CC3C1C5",
    "COc1ccc(CCN(C)CCCC(C#N)(c2ccc(OC)c(OC)c2)C(C)C)cc1OC",
    "c1ccc(P(c2ccccc2)c2ccccc2)cc1",
    "CC1=CC(=O)c2ccccc2C1=O",
    "O=C1NC(=O)c2ccccc21",
    "CCN(CC)CCOC(=O)c1ccc(N)cc1",
    "Cc1ccc(S(=O)(=O)N)cc1",
    "O=C(O)CCC(=O)O",
    "NCC(=O)O",
    "c1ccc(C2CCCCC2)cc1",
    "CC(C)c1ccc(C)cc1O",
    "COc1ccc(C=O)cc1O",
    "Nc1ncnc2c1ncn2C1OC(CO)C(O)C1O",
    "CC(=O)N1CCN(c2ccc(OCC3COC(Cn4cncn4)(c4ccc(Cl)cc4Cl)O3)cc2)CC1",
    "CCc1nc(N)nc(N)c1-c1ccc(Cl)cc1",
    "COc1cc(Nc2c(C#N)cnc3cc(OCCCN4CCN(C)CC4)c(OC)cc23)c(Cl)cc1Cl",
    "CN(C)c1ccc(C(=O)c2ccccc2)cc1",
    "Cc1ncc([N+](=O)[O-])n1CCO",
    "O=C(Nc1ccc(Cl)cc1)c1ccccc1O",
    "CCCCc1oc2ccccc2c1C(=O)c1cc(I)c(OCCN(CC)CC)c(I)c1",
    "CC(C)Cc1ccc(C(=O)c2ccccc2)cc1",
    "COc1ccc2c(c1)c(CC(=O)O)c(C)n2C(=O)c1ccc(Cl)cc1",
    "Clc1cccc(Cl)c1",
    "c1ccc(-c2nc3ccccc3[nH]2)cc1",
]


def _build_synthetic_artifacts(tmp_path: Path) -> Path:
    artifacts_dir = tmp_path / "artifacts"
    artifacts_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    signals = []
    for idx, smi in enumerate(SYNTHETIC_SMILES):
        mol = Chem.MolFromSmiles(smi)
        assert mol is not None
        can_smi = Chem.MolToSmiles(mol, isomericSmiles=True)
        inchikey = Chem.MolToInchiKey(mol)
        mol_id = f"MOL_{idx:05d}"
        rows.append(
            {
                "mol_id": mol_id,
                "canonical_smiles": can_smi,
                "inchikey": inchikey,
            }
        )
        # Deterministic molecular signal so classical models learn non-trivial signal.
        sig = (
            0.4 * mol.GetNumHeavyAtoms()
            + 1.5 * rdMolDescriptors.CalcNumAromaticRings(mol)
            - 0.8 * ("Cl" in can_smi or "F" in can_smi)
        )
        signals.append(sig)

    master_df = pd.DataFrame(rows)
    master_csv = artifacts_dir / "molecules_master.csv"
    master_df.to_csv(master_csv, index=False)

    signals_arr = np.asarray(signals, dtype=np.float64)
    med = float(np.median(signals_arr))
    binary_y = (signals_arr >= med).astype(int)
    reg_y = np.exp(0.15 * (signals_arr - np.min(signals_arr))) + 0.5

    n_total = len(rows)
    for seed in (1, 2, 3, 4, 5):
        rng = np.random.default_rng(seed)
        perm = rng.permutation(n_total)
        n_train = int(0.6 * n_total)
        n_valid = int(0.15 * n_total)
        split_labels = np.empty(n_total, dtype=object)
        split_labels[perm[:n_train]] = "train"
        split_labels[perm[n_train : n_train + n_valid]] = "valid"
        split_labels[perm[n_train + n_valid :]] = "test"

        for task_name, y_vals in (
            ("CYP3A4_Substrate_CarbonMangels", binary_y),
            ("CYP2C9_Substrate_CarbonMangels", binary_y),
            ("Half_Life_Obach", reg_y),
        ):
            task_df = pd.DataFrame(
                {
                    "mol_id": master_df["mol_id"],
                    "canonical_smiles": master_df["canonical_smiles"],
                    "y": y_vals,
                    "split": split_labels,
                }
            )
            task_df.to_csv(
                artifacts_dir / f"task_{task_name}_seed{seed}.csv", index=False
            )

    return artifacts_dir


def test_featurize_classical_shapes_dtypes_and_invalid_smiles(tmp_path: Path) -> None:
    artifacts_dir = _build_synthetic_artifacts(tmp_path)
    master_csv = artifacts_dir / "molecules_master.csv"
    output_npz = artifacts_dir / "classical_features.npz"

    exit_code = featurize_classical.main(
        ["--master-csv", str(master_csv), "--output-npz", str(output_npz)]
    )
    assert exit_code == 0
    assert output_npz.exists()

    m = len(SYNTHETIC_SMILES)
    with np.load(output_npz, allow_pickle=False) as data:
        assert set(data.files) == {"mol_ids", "morgan_fp", "rdkit_desc", "rdkit_names"}
        mol_ids = data["mol_ids"]
        morgan_fp = data["morgan_fp"]
        rdkit_desc = data["rdkit_desc"]
        rdkit_names = data["rdkit_names"]

        assert mol_ids.shape == (m,)
        assert mol_ids.dtype.kind == "U"
        assert morgan_fp.shape == (m, 2048)
        assert morgan_fp.dtype == np.float32
        assert rdkit_desc.shape == (m, 200)
        assert rdkit_desc.dtype == np.float32
        assert rdkit_names.shape == (200,)
        assert rdkit_names.dtype.kind == "U"

        assert np.all(np.isfinite(morgan_fp))
        assert np.all(np.isfinite(rdkit_desc))
        assert np.all((morgan_fp == 0.0) | (morgan_fp == 1.0))
        assert np.any(morgan_fp > 0.0)
        assert np.any(rdkit_desc != 0.0)

    # Verify invalid SMILES handling produces deterministic finite zero rows.
    fp_bad, desc_bad, names_bad = featurize_classical.featurize_smiles(
        ["CCO", "NOT_A_VALID_SMILES", ""]
    )
    assert fp_bad.shape == (3, 2048)
    assert desc_bad.shape == (3, 200)
    assert names_bad.shape == (200,)
    assert np.all(fp_bad[1] == 0.0)
    assert np.all(desc_bad[1] == 0.0)
    assert np.all(fp_bad[2] == 0.0)
    assert np.all(desc_bad[2] == 0.0)
    assert np.any(fp_bad[0] > 0.0)


def test_preprocess_zero_leakage_and_safe_metrics() -> None:
    rng = np.random.default_rng(42)
    m_tr = rng.integers(0, 2, size=(20, 8)).astype(np.float32)
    d_tr = rng.normal(loc=10.0, scale=2.0, size=(20, 5)).astype(np.float32)
    m_va = rng.integers(0, 2, size=(6, 8)).astype(np.float32)
    d_va = rng.normal(loc=10.0, scale=2.0, size=(6, 5)).astype(np.float32)
    m_te = rng.integers(0, 2, size=(6, 8)).astype(np.float32)
    d_te_a = rng.normal(loc=10.0, scale=2.0, size=(6, 5)).astype(np.float32)
    d_te_b = d_te_a * 1000.0 + 9999.0

    X_tr_a, X_va_a, _ = run_baselines.preprocess_features(
        m_tr, d_tr, m_va, d_va, m_te, d_te_a
    )
    X_tr_b, X_va_b, _ = run_baselines.preprocess_features(
        m_tr, d_tr, m_va, d_va, m_te, d_te_b
    )
    np.testing.assert_allclose(X_tr_a, X_tr_b)
    np.testing.assert_allclose(X_va_a, X_va_b)

    # Constant predictions in regression must return 0.0 without NaN.
    rho_const = run_baselines.compute_metric(
        np.array([1.0, 2.0, 3.0, 4.0]),
        np.array([5.0, 5.0, 5.0, 5.0]),
        "spearman",
    )
    assert rho_const == 0.0

    # Single-class binary y_true must safely return NaN rather than raising.
    auc_single = run_baselines.compute_metric(
        np.array([1, 1, 1]), np.array([0.1, 0.5, 0.9]), "auroc"
    )
    assert math.isnan(auc_single)


def test_run_baselines_end_to_end(tmp_path: Path) -> None:
    artifacts_dir = _build_synthetic_artifacts(tmp_path)
    master_csv = artifacts_dir / "molecules_master.csv"
    features_npz = artifacts_dir / "classical_features.npz"
    output_json = artifacts_dir / "classical_baselines.json"

    featurize_classical.featurize_master_csv(master_csv, features_npz)

    argv = [
        "--artifacts-dir",
        str(artifacts_dir),
        "--output-json",
        str(output_json),
        "--tasks",
        "CYP3A4_Substrate_CarbonMangels",
        "CYP2C9_Substrate_CarbonMangels",
        "Half_Life_Obach",
        "--seeds",
        "1",
        "2",
        "3",
        "4",
        "5",
        "--fractions",
        "0.25",
        "0.50",
        "0.75",
        "1.00",
        "--allow-lgbm-fallback",
    ]
    exit_code = run_baselines.main(argv)
    assert exit_code == 0
    assert output_json.exists()

    report: Dict = json.loads(output_json.read_text(encoding="utf-8"))
    meta = report["metadata"]
    assert meta["seeds"] == [1, 2, 3, 4, 5]
    assert meta["fractions"] == [0.25, 0.5, 0.75, 1.0]
    assert meta["models"] == ["LightGBM", "RandomForest", "Ridge", "MLP"]
    assert meta["feature_dim"] == 2248

    expected_tasks = {
        "CYP3A4_Substrate_CarbonMangels": ("binary", "auroc"),
        "CYP2C9_Substrate_CarbonMangels": ("binary", "auprc"),
        "Half_Life_Obach": ("regression", "spearman"),
    }
    assert set(report["tasks"].keys()) == set(expected_tasks.keys())

    for task_name, (task_type, metric) in expected_tasks.items():
        t_entry = report["tasks"][task_name]
        assert t_entry["task_type"] == task_type
        assert t_entry["metric"] == metric
        assert t_entry["available_seeds"] == [1, 2, 3, 4, 5]

        for model_name in ("LightGBM", "RandomForest", "Ridge", "MLP"):
            m_entry = t_entry["models"][model_name]
            assert m_entry["full_test_mean"] is not None
            assert m_entry["full_test_std"] is not None

            prev_n_train = 0
            for frac_key in ("0.25", "0.50", "0.75", "1.00"):
                f_entry = m_entry["fractions"][frac_key]
                assert math.isfinite(f_entry["test_mean"])
                assert math.isfinite(f_entry["test_std"])
                assert math.isfinite(f_entry["valid_mean"])
                assert math.isfinite(f_entry["valid_std"])

                if task_type == "binary":
                    assert 0.0 <= f_entry["test_mean"] <= 1.0
                else:
                    assert -1.0 <= f_entry["test_mean"] <= 1.0

                assert set(f_entry["per_seed"].keys()) == {"1", "2", "3", "4", "5"}
                n_train_s1 = f_entry["per_seed"]["1"]["n_train"]
                assert n_train_s1 >= prev_n_train
                prev_n_train = n_train_s1
