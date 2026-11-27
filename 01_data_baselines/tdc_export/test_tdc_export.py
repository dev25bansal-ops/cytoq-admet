"""Offline unit tests for CytoQ-ADMET TDC export pipeline (no network required)."""

from __future__ import annotations

import math
from pathlib import Path

import pandas as pd
import pytest

from export_tdc import (
    DEFAULT_SEEDS,
    TASKS,
    canonicalize_smiles,
    compute_murcko_scaffold,
    main,
    process_and_export,
    scaffold_split,
)

# Synthetic drug-like SMILES spanning multiple distinct Murcko scaffolds
SYNTHETIC_SMILES_POOL: list[str] = [
    "c1ccccc1",                     # benzene
    "Cc1ccccc1",                    # toluene (benzene scaffold)
    "c1ccc(O)cc1",                  # phenol (benzene scaffold)
    "c1cccnc1",                     # pyridine
    "Cc1cccnc1",                    # methylpyridine (pyridine scaffold)
    "c1ccc2ccccc2c1",               # naphthalene
    "c1ccc2[nH]ccc2c1",             # indole
    "O=C1CCCCN1",                   # valerolactam
    "C1CCCCC1",                     # cyclohexane
    "CC(=O)Oc1ccccc1C(=O)O",        # aspirin
    "CC(=O)Nc1ccc(O)cc1",           # acetaminophen
    "CN1C=NC2=C1C(=O)N(C(=O)N2C)C", # caffeine
    "CC(C)Cc1ccc(C(C)C(=O)O)cc1",   # ibuprofen
    "c1cnc2ccccc2n1",               # quinoxaline
    "O=c1[nH]c(=O)n(C)c2nc[nH]c12", # theobromine
    "COc1ccc2nc(S(=O)Cc3ncc(C)c(OC)c3C)[nH]c2c1",  # omeprazole-like
]


def test_task_and_seed_contract() -> None:
    # The original six-task scope has since expanded to the full 30-endpoint
    # TDC ADMET set used by the pursuit batteries and hardness screen. The
    # contract checked here is: the original six remain present with their
    # declared types and metrics, and every task carries a well-formed spec.
    core_tasks = {
        "CYP3A4_Substrate_CarbonMangels": ("binary", "auroc"),
        "CYP2C9_Substrate_CarbonMangels": ("binary", "auprc"),
        "CYP2D6_Substrate_CarbonMangels": ("binary", "auprc"),
        "Half_Life_Obach": ("regression", "spearman"),
        "Clearance_Hepatocyte_AZ": ("regression", "spearman"),
        "Clearance_Microsome_AZ": ("regression", "spearman"),
    }
    for name, (t_type, metric) in core_tasks.items():
        assert name in TASKS, f"core task {name} missing from TASKS"
        assert TASKS[name]["task_type"] == t_type
        assert TASKS[name]["metric"] == metric
    assert set(TASKS.keys()) >= set(core_tasks.keys())
    for name, spec in TASKS.items():
        assert spec["task_type"] in {"binary", "regression"}, name
        assert isinstance(spec["metric"], str) and spec["metric"], name
    assert len(TASKS) >= 30, f"TASKS shrank to {len(TASKS)}"
    assert DEFAULT_SEEDS == [1, 2, 3, 4, 5]


def test_canonicalize_smiles_variants_and_inchikey() -> None:
    res1 = canonicalize_smiles("C(C)O")
    res2 = canonicalize_smiles("OCC")
    res3 = canonicalize_smiles(" CCO ")
    assert res1 is not None and res1 == res2 == res3
    assert res1[0] == "CCO"
    assert len(res1[1]) == 27 and res1[1].count("-") == 2


def test_canonicalize_smiles_salt_stripping_and_isomers() -> None:
    salted = canonicalize_smiles("CC(=O)Oc1ccccc1C(=O)O.[Na+]")
    parent = canonicalize_smiles("CC(=O)Oc1ccccc1C(=O)O")
    assert salted is not None and parent is not None
    assert salted == parent

    kept = canonicalize_smiles("CC(=O)O.[Na+]", strip_salts=False)
    assert kept is not None and "." in kept[0]

    iso_r = canonicalize_smiles("C[C@H](O)F")
    iso_s = canonicalize_smiles("C[C@@H](O)F")
    assert iso_r is not None and iso_s is not None
    assert iso_r[0] != iso_s[0]


@pytest.mark.parametrize(
    "bad_smiles",
    ["not_a_smiles", "C1CCC", "", "   ", None, float("nan"), 12345],
)
def test_canonicalize_smiles_invalid_returns_none(bad_smiles: object) -> None:
    assert canonicalize_smiles(bad_smiles) is None


def test_scaffold_split_no_leakage_and_seed_determinism() -> None:
    canon_rows = []
    for i, smi in enumerate(SYNTHETIC_SMILES_POOL):
        canon = canonicalize_smiles(smi)
        assert canon is not None
        canon_rows.append({"canonical_smiles": canon[0], "y": float(i)})
    df = pd.DataFrame(canon_rows)

    split_s1_a = scaffold_split(df, smiles_col="canonical_smiles", seed=1)
    split_s1_b = scaffold_split(df, smiles_col="canonical_smiles", seed=1)
    split_s2 = scaffold_split(df, smiles_col="canonical_smiles", seed=2)

    assert set(split_s1_a.keys()) == {"train", "valid", "test"}
    for name in ("train", "valid", "test"):
        pd.testing.assert_frame_equal(split_s1_a[name], split_s1_b[name])
        assert len(split_s1_a[name]) > 0

    # Verify total rows preserved
    total = sum(len(split_s1_a[s]) for s in ("train", "valid", "test"))
    assert total == len(df)

    # Verify zero Murcko scaffold overlap between splits
    scaffolds_by_split = {
        s: {compute_murcko_scaffold(smi) for smi in split_s1_a[s]["canonical_smiles"]}
        for s in ("train", "valid", "test")
    }
    assert scaffolds_by_split["train"].isdisjoint(scaffolds_by_split["valid"])
    assert scaffolds_by_split["train"].isdisjoint(scaffolds_by_split["test"])
    assert scaffolds_by_split["valid"].isdisjoint(scaffolds_by_split["test"])

    # Verify different seed alters assignment
    assert (
        split_s1_a["test"]["canonical_smiles"].tolist()
        != split_s2["test"]["canonical_smiles"].tolist()
    )


def test_process_and_export_schema_dedup_and_determinism(tmp_path: Path) -> None:
    # Build synthetic splits across all 6 tasks and 5 seeds, with shared molecules,
    # non-canonical variants, salts, invalid SMILES, NaN labels, and duplicates.
    base_canon = [canonicalize_smiles(s)[0] for s in SYNTHETIC_SMILES_POOL]  # type: ignore[index]

    raw_task_splits_a: dict[str, dict[int, dict[str, pd.DataFrame]]] = {}
    task_names = list(TASKS.keys())

    for t_idx, task_name in enumerate(task_names):
        is_binary = TASKS[task_name]["task_type"] == "binary"
        raw_task_splits_a[task_name] = {}

        # Include overlapping subset of molecules + invalid/duplicate edge cases
        subset = SYNTHETIC_SMILES_POOL[t_idx : t_idx + 10]
        if len(subset) < 10:
            subset = SYNTHETIC_SMILES_POOL[-10:]

        for seed in DEFAULT_SEEDS:
            rows = []
            for j, smi in enumerate(subset):
                y_val: float | int = (j + t_idx) % 2 if is_binary else round(1.5 + 0.3 * j + 0.1 * t_idx, 3)
                rows.append({"Drug": smi, "Y": y_val})
            df_task = pd.DataFrame(rows)
            # Canonicalize temporarily for scaffold_split, then inject edge cases on task 0 seed 1
            df_for_split = df_task.copy()
            df_for_split["canonical_smiles"] = [canonicalize_smiles(s)[0] for s in df_for_split["Drug"]]  # type: ignore[index]
            splits = scaffold_split(df_for_split, smiles_col="canonical_smiles", seed=seed)

            if t_idx == 0 and seed == 1:
                # Inject invalid SMILES, NaN label, and non-canonical salt duplicate in train
                extra = pd.DataFrame(
                    [
                        {"Drug": "INVALID_SMILES_###", "Y": 1, "canonical_smiles": "INVALID_SMILES_###"},
                        {"Drug": base_canon[0], "Y": math.nan, "canonical_smiles": base_canon[0]},
                        {"Drug": f" {splits['train'].iloc[0]['Drug']}.[Na+] ", "Y": splits["train"].iloc[0]["Y"], "canonical_smiles": splits["train"].iloc[0]["canonical_smiles"]},
                    ]
                )
                splits["train"] = pd.concat([splits["train"], extra], ignore_index=True)

            # Drop helper column to ensure _extract_smiles_and_y handles raw TDC columns (Drug, Y)
            raw_task_splits_a[task_name][seed] = {
                s: df[["Drug", "Y"]].copy() for s, df in splits.items()
            }

    out_a = tmp_path / "run_a"
    summary_a = process_and_export(raw_task_splits_a, output_dir=out_a)

    assert summary_a["dropped_invalid_smiles"] == 1
    assert summary_a["dropped_invalid_y"] == 1

    master_path = out_a / "molecules_master.csv"
    assert master_path.exists()
    master_df = pd.read_csv(master_path)
    assert list(master_df.columns) == ["mol_id", "canonical_smiles", "inchikey"]
    assert master_df["mol_id"].tolist() == [f"MOL_{i:05d}" for i in range(len(master_df))]
    assert master_df["canonical_smiles"].is_unique
    assert master_df["inchikey"].is_unique

    # Verify deterministic mol_id assignment even if task insertion order is reversed
    raw_task_splits_b = {k: raw_task_splits_a[k] for k in reversed(task_names)}
    out_b = tmp_path / "run_b"
    process_and_export(raw_task_splits_b, output_dir=out_b)
    master_df_b = pd.read_csv(out_b / "molecules_master.csv")
    pd.testing.assert_frame_equal(master_df, master_df_b)

    master_map = dict(zip(master_df["canonical_smiles"], master_df["mol_id"]))

    # Verify all 30 task-seed CSVs match exact SHARED_CONTRACT.md schema
    for task_name in task_names:
        task_type = TASKS[task_name]["task_type"]
        for seed in DEFAULT_SEEDS:
            csv_path = out_a / f"task_{task_name}_seed{seed}.csv"
            assert csv_path.exists(), f"Missing {csv_path}"
            df = pd.read_csv(csv_path)
            assert list(df.columns) == ["mol_id", "canonical_smiles", "y", "split"]
            assert set(df["split"]).issubset({"train", "valid", "test"})
            assert df["mol_id"].is_unique
            assert df["y"].notna().all()

            for row in df.itertuples(index=False):
                assert master_map[row.canonical_smiles] == row.mol_id
                if task_type == "binary":
                    assert row.y in (0, 1)


def test_cross_split_dedup_prefers_test_over_train(tmp_path: Path) -> None:
    # Same molecule appears in both train (salted) and test (unsalted)
    raw = {
        "Half_Life_Obach": {
            1: {
                "train": pd.DataFrame([{"Drug": "c1ccccc1.[Na+]", "Y": 10.0}, {"Drug": "c1cccnc1", "Y": 2.0}]),
                "valid": pd.DataFrame([{"Drug": "C1CCCCC1", "Y": 5.0}]),
                "test": pd.DataFrame([{"Drug": "c1ccccc1", "Y": 10.0}]),
            }
        }
    }
    process_and_export(raw, output_dir=tmp_path)
    df = pd.read_csv(tmp_path / "task_Half_Life_Obach_seed1.csv")
    benzene_rows = df[df["canonical_smiles"] == "c1ccccc1"]
    assert len(benzene_rows) == 1
    assert benzene_rows.iloc[0]["split"] == "test"


def test_cli_dry_run_makes_no_writes(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    out_dir = tmp_path / "dry_run_artifacts"
    rc = main(["--output-dir", str(out_dir)])
    assert rc == 0
    assert not out_dir.exists()
    captured = capsys.readouterr()
    assert "dry-run" in captured.out
    assert "CYP3A4_Substrate_CarbonMangels" in captured.out
