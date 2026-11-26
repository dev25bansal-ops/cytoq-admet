"""TDC ADMET dataset export, RDKit canonicalization, and scaffold splitting for CytoQ-ADMET.

Environment: Env A (Python 3.11, numpy < 2.0.0, PyTDC == 1.1.15, rdkit, pandas).
Usage:
    python export_tdc.py                    # Dry-run configuration summary (no network)
    python export_tdc.py --run-fetch        # Fetch 6 TDC ADMET tasks x 5 seeds and export CSVs
"""

from __future__ import annotations

import argparse
import io
import logging
import random
import sys
from pathlib import Path
from typing import Any

import pandas as pd
import requests
from rdkit import Chem, RDLogger
from rdkit.Chem.Scaffolds import MurckoScaffold

logger = logging.getLogger("cytoq_tdc_export")

TASKS: dict[str, dict[str, str]] = {
    "CYP3A4_Substrate_CarbonMangels": {
        "task_type": "binary",
        "metric": "auroc",
        "dataverse_names": "cyp3a4_substrate_carbonmangels,CYP3A4_Substrate_CarbonMangels",
    },
    "CYP2C9_Substrate_CarbonMangels": {
        "task_type": "binary",
        "metric": "auprc",
        "dataverse_names": "cyp2c9_substrate_carbonmangels,CYP2C9_Substrate_CarbonMangels",
    },
    "CYP2D6_Substrate_CarbonMangels": {
        "task_type": "binary",
        "metric": "auprc",
        "dataverse_names": "cyp2d6_substrate_carbonmangels,CYP2D6_Substrate_CarbonMangels",
    },
    "Half_Life_Obach": {
        "task_type": "regression",
        "metric": "spearman",
        "dataverse_names": "half_life_obach,Half_Life_Obach",
    },
    "Clearance_Hepatocyte_AZ": {
        "task_type": "regression",
        "metric": "spearman",
        "dataverse_names": "clearance_hepatocyte_az,Clearance_Hepatocyte_AZ",
    },
    "Clearance_Microsome_AZ": {
        "task_type": "regression",
        "metric": "spearman",
        "dataverse_names": "clearance_microsome_az,Clearance_Microsome_AZ",
    },
    # --- Remaining ADMET Benchmark Group endpoints (extension study) ---
    "Caco2_Wang": {
        "task_type": "regression",
        "metric": "mae",
        "dataverse_names": "caco2_wang,Caco2_Wang",
    },
    "HIA_Hou": {
        "task_type": "binary",
        "metric": "auroc",
        "dataverse_names": "hia_hou,HIA_Hou",
    },
    "Pgp_Broccatelli": {
        "task_type": "binary",
        "metric": "auroc",
        "dataverse_names": "pgp_broccatelli,Pgp_Broccatelli",
    },
    "Bioavailability_Ma": {
        "task_type": "binary",
        "metric": "auroc",
        "dataverse_names": "bioavailability_ma,Bioavailability_Ma",
    },
    "Lipophilicity_AstraZeneca": {
        "task_type": "regression",
        "metric": "mae",
        "dataverse_names": "lipophilicity_astrazeneca,Lipophilicity_AstraZeneca",
    },
    "Solubility_AqSolDB": {
        "task_type": "regression",
        "metric": "mae",
        "dataverse_names": "solubility_aqsoldb,Solubility_AqSolDB",
    },
    "BBB_Martins": {
        "task_type": "binary",
        "metric": "auroc",
        "dataverse_names": "bbb_martins,BBB_Martins",
    },
    "PPBR_AZ": {
        "task_type": "regression",
        "metric": "mae",
        "dataverse_names": "ppbr_az,PPBR_AZ",
    },
    "VDss_Lombardo": {
        "task_type": "regression",
        "metric": "spearman",
        "dataverse_names": "vdss_lombardo,VDss_Lombardo",
    },
    "CYP2C9_Veith": {
        "task_type": "binary",
        "metric": "auprc",
        "dataverse_names": "cyp2c9_veith,CYP2C9_Veith",
    },
    "CYP2D6_Veith": {
        "task_type": "binary",
        "metric": "auprc",
        "dataverse_names": "cyp2d6_veith,CYP2D6_Veith",
    },
    "CYP3A4_Veith": {
        "task_type": "binary",
        "metric": "auprc",
        "dataverse_names": "cyp3a4_veith,CYP3A4_Veith",
    },
    "LD50_Zhu": {
        "task_type": "regression",
        "metric": "mae",
        "dataverse_names": "ld50_zhu,LD50_Zhu",
    },
    "hERG": {
        "task_type": "binary",
        "metric": "auroc",
        "dataverse_names": "herg,hERG",
    },
    "AMES": {
        "task_type": "binary",
        "metric": "auroc",
        "dataverse_names": "ames,AMES",
    },
    "DILI": {
        "task_type": "binary",
        "metric": "auroc",
        "dataverse_names": "dili,DILI",
    },
    # --- Extended study: remaining ADME + toxicity endpoints ---
    # NOT registered: CYP2C19_Veith and CYP1A2_Veith. Neither is a member of the
    # TDC admet_group benchmark (22 datasets only), and TDC fuzzy-matches an
    # unknown name instead of failing -- asking for CYP2C19_Veith returns
    # CYP2C9_Veith rows, and CYP1A2_Veith returns CYP2D6_Veith. Registering them
    # produced byte-identical duplicate endpoints that inflated a CYP450 claim
    # from three assays to five. fetch_from_admet_group now refuses non-members,
    # and these stay out of the registry entirely.
    "PAMPA_NCATS": {
        "task_type": "binary", "metric": "auroc",
        "dataverse_names": "pampa_ncats,PAMPA_NCATS",
    },
    "HydrationFreeEnergy_FreeSolv": {
        "task_type": "regression", "metric": "mae",
        "dataverse_names": "hydrationfreeenergy_freesolv,HydrationFreeEnergy_FreeSolv",
    },
    "B3DB_Classification": {
        "task_type": "binary", "metric": "auroc",
        "dataverse_names": "b3db_classification,B3DB_Classification",
    },
    "hERG_Karim": {
        "task_type": "binary", "metric": "auroc",
        "dataverse_names": "herg_karim,hERG_Karim",
    },
    # NOT registered: hERG_Central. It exposes three label columns
    # (hERG_at_1uM, hERG_at_10uM, hERG_inhib); TDC requires an explicit label
    # name, the Dataverse fallback cannot find a SMILES column, and its presence
    # aborted an entire export before skipping was added. Omit it rather than
    # register an endpoint that can never resolve.
    "Skin_Reaction": {
        "task_type": "binary", "metric": "auroc",
        "dataverse_names": "skin_reaction,Skin_Reaction",
    },
    "Carcinogens_Lagunin": {
        "task_type": "binary", "metric": "auroc",
        "dataverse_names": "carcinogens_lagunin,Carcinogens_Lagunin",
    },
    "HLM": {
        "task_type": "regression", "metric": "spearman",
        "dataverse_names": "hlm,HLM",
    },
    "RLM": {
        "task_type": "regression", "metric": "spearman",
        "dataverse_names": "rlm,RLM",
    },
}

DEFAULT_SEEDS: list[int] = [1, 2, 3, 4, 5]
SPLIT_ORDER: tuple[str, ...] = ("train", "valid", "test")
DEFAULT_OUTPUT_DIR: Path = Path(__file__).resolve().parent.parent / "artifacts"
DEFAULT_DATA_DIR: Path = Path(__file__).resolve().parent / "tdc_cache"

# Harvard Dataverse persistent DOI for TDC ADME / ADMET benchmark datasets
TDC_DATAVERSE_API_BASE = "https://dataverse.harvard.edu/api"
TDC_ADMET_DOIS: tuple[str, ...] = (
    "doi:10.7910/DVN/21BW3V",
    "doi:10.7910/DVN/6YJQ7K",
)


def canonicalize_smiles(
    smiles: Any,
    strip_salts: bool = True,
) -> tuple[str, str] | None:
    """Canonicalize a SMILES string and compute its InChIKey using RDKit.

    Parameters
    ----------
    smiles:
        Input SMILES string. Non-string, empty, or invalid inputs return None.
    strip_salts:
        If True and multiple disconnected fragments are present, retain the
        largest fragment (by heavy atom count, total atom count, then canonical
        SMILES tie-break).

    Returns
    -------
    tuple[str, str] | None
        ``(canonical_smiles, inchikey)`` or ``None`` if invalid.
    """
    if not isinstance(smiles, str):
        logger.warning("Dropping non-string SMILES value: %r", smiles)
        return None
    raw = smiles.strip()
    if not raw:
        logger.warning("Dropping empty SMILES string.")
        return None

    RDLogger.DisableLog("rdApp.*")
    try:
        mol = Chem.MolFromSmiles(raw)
        if mol is None:
            logger.warning("Dropping invalid SMILES: %r", raw)
            return None

        if strip_salts and "." in raw:
            frags = Chem.GetMolFrags(mol, asMols=True, sanitizeFrags=True)
            if len(frags) > 1:
                mol = max(
                    frags,
                    key=lambda m: (
                        m.GetNumHeavyAtoms(),
                        m.GetNumAtoms(),
                        Chem.MolToSmiles(m, canonical=True, isomericSmiles=True),
                    ),
                )

        canonical_smiles = Chem.MolToSmiles(mol, canonical=True, isomericSmiles=True)
        canon_mol = Chem.MolFromSmiles(canonical_smiles)
        if canon_mol is None:
            canon_mol = mol

        inchikey = Chem.MolToInchiKey(canon_mol)
        if not inchikey:
            logger.warning("Failed to compute InChIKey for SMILES: %r", raw)
            return None

        return canonical_smiles, inchikey
    except Exception as exc:  # pragma: no cover - defensive guard
        logger.warning("Exception canonicalizing SMILES %r: %s", raw, exc)
        return None
    finally:
        RDLogger.EnableLog("rdApp.*")


def compute_murcko_scaffold(smiles: str, include_chirality: bool = False) -> str:
    """Compute the Bemis-Murcko scaffold SMILES for a valid SMILES string."""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError(f"Invalid SMILES for scaffold computation: {smiles!r}")
    return MurckoScaffold.MurckoScaffoldSmiles(mol=mol, includeChirality=include_chirality)


def scaffold_split(
    df: pd.DataFrame,
    smiles_col: str = "canonical_smiles",
    frac: tuple[float, float, float] = (0.7, 0.1, 0.2),
    seed: int = 1,
) -> dict[str, pd.DataFrame]:
    """Deterministically split a DataFrame by Bemis-Murcko scaffold.

    All molecules sharing the same Bemis-Murcko scaffold are assigned to the same
    split (``train``, ``valid``, or ``test``).
    """
    if len(frac) != 3 or any(f < 0 for f in frac) or abs(sum(frac) - 1.0) > 1e-6:
        raise ValueError(f"frac must be a 3-tuple summing to 1.0, got {frac}")

    if df.empty:
        empty = df.copy()
        return {"train": empty.copy(), "valid": empty.copy(), "test": empty.copy()}

    scaffold_to_indices: dict[str, list[int]] = {}
    for pos, smi in enumerate(df[smiles_col].tolist()):
        try:
            scaf = compute_murcko_scaffold(str(smi))
        except ValueError:
            scaf = f"__INVALID_{pos}"
        scaffold_to_indices.setdefault(scaf, []).append(pos)

    groups: list[tuple[str, list[int]]] = sorted(
        scaffold_to_indices.items(), key=lambda kv: kv[0]
    )
    rng = random.Random(seed)
    rng.shuffle(groups)

    n_total = len(df)
    train_target = frac[0] * n_total
    valid_target = frac[1] * n_total
    test_target = frac[2] * n_total

    train_idx: list[int] = []
    valid_idx: list[int] = []
    test_idx: list[int] = []

    n_groups = len(groups)
    for g_idx, (_, idxs) in enumerate(groups):
        remaining_groups = n_groups - g_idx
        empty_val_test = int(len(valid_idx) == 0 and valid_target > 0) + int(
            len(test_idx) == 0 and test_target > 0
        )

        if len(train_idx) < train_target and (remaining_groups - 1) >= empty_val_test:
            train_idx.extend(idxs)
        elif len(valid_idx) < valid_target and (
            remaining_groups - 1 >= int(len(test_idx) == 0 and test_target > 0)
        ):
            valid_idx.extend(idxs)
        elif len(test_idx) < test_target or len(test_idx) == 0:
            test_idx.extend(idxs)
        elif len(valid_idx) == 0 and valid_target > 0:
            valid_idx.extend(idxs)
        else:
            train_idx.extend(idxs)

    return {
        "train": df.iloc[train_idx].reset_index(drop=True),
        "valid": df.iloc[valid_idx].reset_index(drop=True),
        "test": df.iloc[test_idx].reset_index(drop=True),
    }


def _find_column(columns: list[str], candidates: tuple[str, ...]) -> str:
    """Find a column name matching one of the candidate names (case-insensitive)."""
    lower_map = {c.lower(): c for c in columns}
    for cand in candidates:
        if cand in columns:
            return cand
        if cand.lower() in lower_map:
            return lower_map[cand.lower()]
    raise KeyError(f"Could not find any of columns {candidates} in {columns}")


def _extract_smiles_and_y(df: pd.DataFrame) -> pd.DataFrame:
    """Normalize arbitrary TDC / CSV dataframe to columns ``smiles`` and ``y``."""
    cols = list(df.columns)
    smiles_col = _find_column(cols, ("canonical_smiles", "Drug", "SMILES", "smiles", "mol"))
    y_col = _find_column(cols, ("y", "Y", "target", "label"))
    out = pd.DataFrame(
        {
            "smiles": df[smiles_col].tolist(),
            "y": df[y_col].tolist(),
        }
    )
    return out


def fetch_from_admet_group(
    task_name: str,
    seeds: list[int],
    data_dir: Path,
) -> dict[int, dict[str, pd.DataFrame]]:
    """Fetch official TDC ADMET benchmark group splits."""
    from tdc.benchmark_group import admet_group  # type: ignore[import-not-found]

    data_dir.mkdir(parents=True, exist_ok=True)
    group = admet_group(path=str(data_dir))

    # TDC's admet_group contains only 22 datasets and silently resolves an
    # unknown name to a fuzzy match. Asking for "CYP2C19_Veith" therefore returns
    # CYP2C9_Veith's rows, which produced byte-identical duplicate task files.
    # Verify the group actually has this benchmark before trusting what it hands
    # back, and fail loudly so the caller falls through to another backend.
    available = {str(n).lower() for n in getattr(group, "dataset_names", [])}
    lowered = task_name.lower()
    if lowered not in available:
        raise ValueError(
            f"{task_name!r} is not a member of the TDC admet_group benchmark "
            f"({len(available)} datasets). TDC would fuzzy-match it to a "
            f"different endpoint, so this backend is refused."
        )

    benchmark_name = task_name
    try:
        benchmark = group.get(benchmark_name)
    except Exception:
        benchmark_name = task_name.lower()
        benchmark = group.get(benchmark_name)

    test_df = benchmark["test"].copy()
    result: dict[int, dict[str, pd.DataFrame]] = {}
    for seed in seeds:
        train_df, valid_df = group.get_train_valid_split(
            benchmark=benchmark_name,
            split_type="default",
            seed=seed,
        )
        result[seed] = {
            "train": train_df.copy(),
            "valid": valid_df.copy(),
            "test": test_df.copy(),
        }
    return result


def fetch_from_single_pred_adme(
    task_name: str,
    seeds: list[int],
    data_dir: Path,
) -> dict[int, dict[str, pd.DataFrame]]:
    """Fetch dataset via ``tdc.single_pred.ADME`` and official scaffold split."""
    from tdc.single_pred import ADME  # type: ignore[import-not-found]

    data_dir.mkdir(parents=True, exist_ok=True)
    data = ADME(name=task_name, path=str(data_dir))
    result: dict[int, dict[str, pd.DataFrame]] = {}
    for seed in seeds:
        splits = data.get_split(method="scaffold", seed=seed, frac=[0.7, 0.1, 0.2])
        result[seed] = {
            "train": splits["train"].copy(),
            "valid": splits["valid"].copy(),
            "test": splits["test"].copy(),
        }
    return result


def _read_tabular_bytes(content: bytes, filename: str) -> pd.DataFrame:
    """Parse tab- or comma-separated dataset bytes into a DataFrame."""
    sep = "\t" if filename.lower().endswith(".tab") or "\t" in content[:1024].decode("utf-8", errors="ignore") else ","
    return pd.read_csv(io.BytesIO(content), sep=sep)


def _download_dataverse_table(task_name: str, data_dir: Path, timeout: int = 30) -> pd.DataFrame:
    """Download a TDC dataset directly from local cache or Harvard Dataverse API."""
    data_dir.mkdir(parents=True, exist_ok=True)
    candidates = [
        task_name,
        task_name.lower(),
    ]
    if task_name in TASKS:
        candidates.extend(TASKS[task_name]["dataverse_names"].split(","))

    # Check local cache first
    for cand in candidates:
        for ext in (".tab", ".csv"):
            cached = data_dir / f"{cand}{ext}"
            if cached.exists():
                logger.info("Loading cached dataset from %s", cached)
                return _read_tabular_bytes(cached.read_bytes(), cached.name)

    # Query Harvard Dataverse search API for matching datafile
    search_queries = [f"{task_name}.tab", f"{task_name.lower()}.tab", task_name]
    for query in search_queries:
        resp = requests.get(
            f"{TDC_DATAVERSE_API_BASE}/search",
            params={"q": query, "type": "file", "per_page": 10},
            timeout=timeout,
        )
        resp.raise_for_status()
        items = resp.json().get("data", {}).get("items", [])
        for item in items:
            fname = str(item.get("name", ""))
            stem = Path(fname).stem.lower()
            if stem in {c.lower() for c in candidates} and Path(fname).suffix.lower() in {".tab", ".csv"}:
                file_id = item.get("file_id")
                if file_id is None:
                    continue
                dl = requests.get(
                    f"{TDC_DATAVERSE_API_BASE}/access/datafile/{file_id}",
                    timeout=timeout,
                )
                dl.raise_for_status()
                cache_path = data_dir / f"{task_name.lower()}{Path(fname).suffix.lower()}"
                cache_path.write_bytes(dl.content)
                logger.info("Downloaded %s from Harvard Dataverse (file_id=%s)", fname, file_id)
                return _read_tabular_bytes(dl.content, fname)

    # Fallback: scan known TDC ADMET dataset DOIs
    for doi in TDC_ADMET_DOIS:
        resp = requests.get(
            f"{TDC_DATAVERSE_API_BASE}/datasets/:persistentId/",
            params={"persistentId": doi},
            timeout=timeout,
        )
        if not resp.ok:
            continue
        files = resp.json().get("data", {}).get("latestVersion", {}).get("files", [])
        for fmeta in files:
            df_meta = fmeta.get("dataFile", {})
            fname = str(df_meta.get("filename", ""))
            stem = Path(fname).stem.lower()
            if stem in {c.lower() for c in candidates}:
                file_id = df_meta.get("id")
                dl = requests.get(
                    f"{TDC_DATAVERSE_API_BASE}/access/datafile/{file_id}",
                    timeout=timeout,
                )
                dl.raise_for_status()
                cache_path = data_dir / f"{task_name.lower()}{Path(fname).suffix.lower()}"
                cache_path.write_bytes(dl.content)
                logger.info("Downloaded %s from DOI %s (file_id=%s)", fname, doi, file_id)
                return _read_tabular_bytes(dl.content, fname)

    raise RuntimeError(
        f"Unable to locate dataset {task_name!r} via PyTDC or Harvard Dataverse fallback."
    )


def fetch_from_dataverse_fallback(
    task_name: str,
    seeds: list[int],
    data_dir: Path,
    strip_salts: bool = True,
) -> dict[int, dict[str, pd.DataFrame]]:
    """Download raw dataset via Harvard Dataverse and generate RDKit Murcko scaffold splits."""
    raw_df = _download_dataverse_table(task_name, data_dir=data_dir)
    norm_df = _extract_smiles_and_y(raw_df)

    valid_rows: list[dict[str, Any]] = []
    for row in norm_df.itertuples(index=False):
        canon = canonicalize_smiles(row.smiles, strip_salts=strip_salts)
        if canon is None:
            continue
        if pd.isna(row.y):
            continue
        valid_rows.append({"canonical_smiles": canon[0], "y": row.y})

    clean_df = pd.DataFrame(valid_rows)
    result: dict[int, dict[str, pd.DataFrame]] = {}
    for seed in seeds:
        result[seed] = scaffold_split(clean_df, smiles_col="canonical_smiles", seed=seed)
    return result


def fetch_task_splits(
    task_name: str,
    seeds: list[int],
    data_dir: Path,
    backend: str = "auto",
    strip_salts: bool = True,
) -> dict[int, dict[str, pd.DataFrame]]:
    """Fetch train/valid/test splits for one task across all requested seeds."""
    backends = (
        ["admet_group", "single_pred", "dataverse"]
        if backend == "auto"
        else [backend]
    )

    errors: list[str] = []
    for choice in backends:
        try:
            if choice == "admet_group":
                splits = fetch_from_admet_group(task_name, seeds, data_dir)
            elif choice == "single_pred":
                splits = fetch_from_single_pred_adme(task_name, seeds, data_dir)
            elif choice == "dataverse":
                splits = fetch_from_dataverse_fallback(
                    task_name, seeds, data_dir, strip_salts=strip_salts
                )
            else:
                raise ValueError(f"Unknown backend: {choice!r}")
            logger.info("Fetched %s using backend=%s", task_name, choice)
            return splits
        except Exception as exc:
            errors.append(f"{choice}: {exc}")
            logger.warning("Backend %s failed for %s: %s", choice, task_name, exc)

    raise RuntimeError(
        f"All backends failed for task {task_name!r}: " + "; ".join(errors)
    )


def _aggregate_y(values: list[float], task_type: str, mol_id: str, split_name: str, task_name: str) -> int | float:
    """Aggregate duplicate target values within a single split."""
    if len(values) > 1:
        unique_vals = sorted(set(values))
        if len(unique_vals) > 1:
            logger.warning(
                "Conflicting duplicate labels for %s in %s/%s: %s (aggregating by mean)",
                mol_id,
                task_name,
                split_name,
                unique_vals,
            )
        else:
            logger.info(
                "Deduplicating %d identical rows for %s in %s/%s",
                len(values),
                mol_id,
                task_name,
                split_name,
            )
    mean_val = sum(values) / len(values)
    if task_type == "binary":
        return 1 if mean_val >= 0.5 else 0
    return float(mean_val)


def process_and_export(
    raw_task_splits: dict[str, dict[int, dict[str, pd.DataFrame]]],
    output_dir: Path,
    strip_salts: bool = True,
    task_configs: dict[str, dict[str, str]] | None = None,
) -> dict[str, Any]:
    """Canonicalize, deduplicate across tasks, assign deterministic ``mol_id``, and export CSVs.

    Parameters
    ----------
    raw_task_splits:
        Nested mapping ``{task_name: {seed: {"train": df, "valid": df, "test": df}}}``.
    output_dir:
        Destination directory for ``molecules_master.csv`` and ``task_<name>_seed<s>.csv``.
    strip_salts:
        Whether to retain only the largest fragment when SMILES contains salts.
    task_configs:
        Optional task metadata mapping; defaults to ``TASKS``.

    Returns
    -------
    dict[str, Any]
        Export summary statistics and written file paths.
    """
    cfg_map = task_configs or TASKS
    output_dir.mkdir(parents=True, exist_ok=True)

    dropped_invalid_smiles = 0
    dropped_invalid_y = 0

    # Canonicalized records: task -> seed -> split -> list of (canon_smiles, inchikey, y_float)
    cleaned: dict[str, dict[int, dict[str, list[tuple[str, str, float]]]]] = {}
    unique_molecules: set[tuple[str, str]] = set()

    for task_name, seed_map in raw_task_splits.items():
        cleaned[task_name] = {}
        for seed, split_map in seed_map.items():
            cleaned[task_name][seed] = {}
            for split_name in SPLIT_ORDER:
                if split_name not in split_map:
                    raise KeyError(
                        f"Missing split {split_name!r} for task={task_name}, seed={seed}"
                    )
                raw_df = _extract_smiles_and_y(split_map[split_name])
                records: list[tuple[str, str, float]] = []
                for row in raw_df.itertuples(index=False):
                    canon = canonicalize_smiles(row.smiles, strip_salts=strip_salts)
                    if canon is None:
                        dropped_invalid_smiles += 1
                        continue
                    try:
                        y_num = float(row.y)
                    except (TypeError, ValueError):
                        logger.warning("Dropping non-numeric label %r in %s", row.y, task_name)
                        dropped_invalid_y += 1
                        continue
                    if pd.isna(y_num):
                        logger.warning("Dropping NaN label in %s for SMILES %r", task_name, canon[0])
                        dropped_invalid_y += 1
                        continue
                    canon_smiles, inchikey = canon
                    unique_molecules.add((canon_smiles, inchikey))
                    records.append((canon_smiles, inchikey, y_num))
                cleaned[task_name][seed][split_name] = records

    # Build deterministic master molecule table sorted by (canonical_smiles, inchikey)
    sorted_mols = sorted(unique_molecules, key=lambda pair: (pair[0], pair[1]))
    mol_lookup: dict[tuple[str, str], str] = {}
    master_rows: list[dict[str, str]] = []
    for idx, (canon_smiles, inchikey) in enumerate(sorted_mols):
        mol_id = f"MOL_{idx:05d}"
        mol_lookup[(canon_smiles, inchikey)] = mol_id
        master_rows.append(
            {
                "mol_id": mol_id,
                "canonical_smiles": canon_smiles,
                "inchikey": inchikey,
            }
        )

    master_df = pd.DataFrame(master_rows, columns=["mol_id", "canonical_smiles", "inchikey"])
    master_path = output_dir / "molecules_master.csv"
    master_df.to_csv(master_path, index=False)

    files_written: list[str] = [str(master_path)]
    task_row_counts: dict[str, dict[int, dict[str, int]]] = {}

    # Export task_<task_name>_seed<seed>.csv with intra-split deduplication and cross-split leak guard
    for task_name, seed_map in cleaned.items():
        task_type = cfg_map.get(task_name, {}).get("task_type", "regression")
        task_row_counts[task_name] = {}

        for seed, split_map in sorted(seed_map.items()):
            # Collect per-split mol_id -> (canonical_smiles, list[y])
            per_split_grouped: dict[str, dict[str, tuple[str, list[float]]]] = {}
            for split_name in SPLIT_ORDER:
                grouped: dict[str, tuple[str, list[float]]] = {}
                for canon_smiles, inchikey, y_num in split_map[split_name]:
                    mol_id = mol_lookup[(canon_smiles, inchikey)]
                    if mol_id not in grouped:
                        grouped[mol_id] = (canon_smiles, [y_num])
                    else:
                        grouped[mol_id][1].append(y_num)
                per_split_grouped[split_name] = grouped

            # Cross-split deduplication priority: test > valid > train
            seen_mol_ids: set[str] = set()
            final_rows_by_split: dict[str, list[dict[str, Any]]] = {s: [] for s in SPLIT_ORDER}
            for split_name in ("test", "valid", "train"):
                for mol_id in sorted(per_split_grouped[split_name].keys()):
                    if mol_id in seen_mol_ids:
                        logger.warning(
                            "Cross-split duplicate %s in %s seed=%d removed from %s",
                            mol_id,
                            task_name,
                            seed,
                            split_name,
                        )
                        continue
                    seen_mol_ids.add(mol_id)
                    canon_smiles, y_vals = per_split_grouped[split_name][mol_id]
                    y_agg = _aggregate_y(y_vals, task_type, mol_id, split_name, task_name)
                    final_rows_by_split[split_name].append(
                        {
                            "mol_id": mol_id,
                            "canonical_smiles": canon_smiles,
                            "y": y_agg,
                            "split": split_name,
                        }
                    )

            ordered_rows: list[dict[str, Any]] = []
            counts: dict[str, int] = {}
            for split_name in SPLIT_ORDER:
                rows_s = final_rows_by_split[split_name]
                counts[split_name] = len(rows_s)
                ordered_rows.extend(rows_s)

            task_row_counts[task_name][seed] = counts
            task_df = pd.DataFrame(
                ordered_rows, columns=["mol_id", "canonical_smiles", "y", "split"]
            )
            if task_type == "binary" and not task_df.empty:
                task_df["y"] = task_df["y"].astype(int)
            elif not task_df.empty:
                task_df["y"] = task_df["y"].astype(float)

            out_path = output_dir / f"task_{task_name}_seed{seed}.csv"
            task_df.to_csv(out_path, index=False)
            files_written.append(str(out_path))

    return {
        "num_molecules": len(master_df),
        "tasks_exported": list(cleaned.keys()),
        "files_written": files_written,
        "dropped_invalid_smiles": dropped_invalid_smiles,
        "dropped_invalid_y": dropped_invalid_y,
        "task_row_counts": task_row_counts,
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for TDC export."""
    parser = argparse.ArgumentParser(
        description="CytoQ-ADMET TDC ADMET dataset exporter (Env A)."
    )
    parser.add_argument(
        "--run-fetch",
        action="store_true",
        help="Execute network fetch from PyTDC / Dataverse and write output CSVs.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help=f"Output artifacts directory (default: {DEFAULT_OUTPUT_DIR})",
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=DEFAULT_DATA_DIR,
        help=f"Local TDC/Dataverse download cache directory (default: {DEFAULT_DATA_DIR})",
    )
    parser.add_argument(
        "--tasks",
        nargs="+",
        default=list(TASKS.keys()),
        choices=list(TASKS.keys()),
        help="Subset of TDC ADMET tasks to export.",
    )
    parser.add_argument(
        "--seeds",
        nargs="+",
        type=int,
        default=DEFAULT_SEEDS,
        help="Random seeds for scaffold splits (default: 1 2 3 4 5).",
    )
    parser.add_argument(
        "--backend",
        choices=["auto", "admet_group", "single_pred", "dataverse"],
        default="auto",
        help="Data fetch backend (default: auto).",
    )
    parser.add_argument(
        "--keep-salts",
        action="store_true",
        help="Keep counter-ions/salts instead of selecting the largest fragment.",
    )
    parser.add_argument(
        "--log-level",
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        help="Logging verbosity.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint."""
    args = parse_args(argv)
    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

    if not args.run_fetch:
        print("CytoQ-ADMET TDC Exporter (dry-run; pass --run-fetch to download and export)")
        print(f"  Tasks ({len(args.tasks)}): {', '.join(args.tasks)}")
        print(f"  Seeds: {args.seeds}")
        print(f"  Backend: {args.backend}")
        print(f"  Strip salts: {not args.keep_salts}")
        print(f"  Data cache dir: {args.data_dir}")
        print(f"  Output dir: {args.output_dir}")
        return 0

    strip_salts = not args.keep_salts
    raw_task_splits: dict[str, dict[int, dict[str, pd.DataFrame]]] = {}
    # Some endpoints expose several label columns (hERG_Central, Tox21 panels) and
    # cannot be fetched without choosing one. Skip those rather than aborting the
    # whole export, so one unsupported task cannot discard the other 30.
    skipped_tasks: list[str] = []
    for task_name in args.tasks:
        try:
            raw_task_splits[task_name] = fetch_task_splits(
                task_name=task_name,
                seeds=args.seeds,
                data_dir=args.data_dir,
                backend=args.backend,
                strip_salts=strip_salts,
            )
        except RuntimeError as exc:
            logger.warning("SKIPPING task %s: %s", task_name, exc)
            skipped_tasks.append(task_name)

    if skipped_tasks:
        logger.warning("Skipped %d task(s): %s", len(skipped_tasks), skipped_tasks)
    if not raw_task_splits:
        raise RuntimeError("No tasks could be fetched; nothing to export.")

    summary = process_and_export(
        raw_task_splits=raw_task_splits,
        output_dir=args.output_dir,
        strip_salts=strip_salts,
    )
    logger.info(
        "Export complete: %d unique molecules, %d files written (dropped_invalid_smiles=%d, dropped_invalid_y=%d)",
        summary["num_molecules"],
        len(summary["files_written"]),
        summary["dropped_invalid_smiles"],
        summary["dropped_invalid_y"],
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
