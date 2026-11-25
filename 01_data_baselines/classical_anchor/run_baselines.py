"""Classical ADMET baseline models and low-data learning curves for CytoQ-ADMET.

Loads ``classical_features.npz`` and ``task_<task_name>_seed<seed>.csv`` from
``--artifacts-dir``, performs zero-leakage train-only imputation & scaling on
RDKit 2D descriptors concatenated with Morgan fingerprints, evaluates 4 classical
model families (LightGBM, RandomForest, Ridge/LogisticRegression, MLP) across
seeds 1..5 and train fractions [0.25, 0.50, 0.75, 1.00], and writes
``classical_baselines.json``.
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import warnings
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.ensemble import (
    HistGradientBoostingClassifier,
    HistGradientBoostingRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.exceptions import ConvergenceWarning
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.neural_network import MLPClassifier, MLPRegressor
from sklearn.preprocessing import StandardScaler

try:
    from lightgbm import LGBMClassifier, LGBMRegressor

    _HAS_LIGHTGBM = True
except (ImportError, OSError):
    LGBMClassifier = None
    LGBMRegressor = None
    _HAS_LIGHTGBM = False

logger = logging.getLogger(__name__)

DEFAULT_ARTIFACTS_DIR = Path(__file__).resolve().parent.parent / "artifacts"
DEFAULT_OUTPUT_JSON = DEFAULT_ARTIFACTS_DIR / "classical_baselines.json"

TASKS: Dict[str, Dict[str, str]] = {
    "CYP3A4_Substrate_CarbonMangels": {"task_type": "binary", "metric": "auroc"},
    "CYP2C9_Substrate_CarbonMangels": {"task_type": "binary", "metric": "auprc"},
    "CYP2D6_Substrate_CarbonMangels": {"task_type": "binary", "metric": "auprc"},
    "Half_Life_Obach": {"task_type": "regression", "metric": "spearman"},
    "Clearance_Hepatocyte_AZ": {"task_type": "regression", "metric": "spearman"},
    "Clearance_Microsome_AZ": {"task_type": "regression", "metric": "spearman"},
}

DEFAULT_SEEDS: List[int] = [1, 2, 3, 4, 5]
DEFAULT_FRACTIONS: List[float] = [0.25, 0.50, 0.75, 1.00]
DEFAULT_MODELS: List[str] = ["LightGBM", "RandomForest", "Ridge", "MLP"]

_MODEL_ALIASES: Dict[str, str] = {
    "lightgbm": "LightGBM",
    "lgbm": "LightGBM",
    "randomforest": "RandomForest",
    "rf": "RandomForest",
    "ridge": "Ridge",
    "logisticregression": "Ridge",
    "logreg": "Ridge",
    "mlp": "MLP",
}


def canonicalize_model_name(name: str) -> str:
    key = name.strip().lower().replace("_", "").replace("-", "")
    if key in _MODEL_ALIASES:
        return _MODEL_ALIASES[key]
    raise ValueError(
        f"Unknown model {name!r}. Supported models: {', '.join(DEFAULT_MODELS)}"
    )


def load_classical_features(
    features_npz: Path,
) -> Tuple[Dict[str, int], np.ndarray, np.ndarray]:
    """Load ``classical_features.npz`` and return (mol_id_to_idx, morgan_fp, rdkit_desc)."""
    features_npz = Path(features_npz)
    if not features_npz.exists():
        raise FileNotFoundError(f"Classical features NPZ not found: {features_npz}")

    with np.load(features_npz, allow_pickle=False) as data:
        mol_ids = data["mol_ids"]
        morgan_fp = np.asarray(data["morgan_fp"], dtype=np.float32)
        rdkit_desc = np.asarray(data["rdkit_desc"], dtype=np.float32)

    id_to_idx = {str(mid): idx for idx, mid in enumerate(mol_ids)}
    return id_to_idx, morgan_fp, rdkit_desc


def load_task_split(
    task_csv: Path,
    id_to_idx: Dict[str, int],
    morgan_fp: np.ndarray,
    rdkit_desc: np.ndarray,
    task_type: str,
) -> Dict[str, Tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Load a task seed CSV and align splits to feature arrays by ``mol_id``."""
    if not task_csv.exists():
        raise FileNotFoundError(f"Task split CSV not found: {task_csv}")

    df = pd.read_csv(task_csv)
    required = {"mol_id", "y", "split"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing columns in {task_csv}: {sorted(missing)}")

    splits: Dict[str, Tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    for split_name in ("train", "valid", "test"):
        sub = df[df["split"].astype(str).str.lower() == split_name].copy()
        sub = sub[sub["y"].notna()]
        indices: List[int] = []
        targets: List[float] = []
        for mid, y_val in zip(sub["mol_id"].astype(str), sub["y"]):
            if mid not in id_to_idx:
                raise KeyError(
                    f"mol_id {mid!r} from {task_csv} not found in classical_features.npz"
                )
            indices.append(id_to_idx[mid])
            targets.append(float(y_val))

        idx_arr = np.asarray(indices, dtype=np.int64)
        y_dtype = np.int64 if task_type == "binary" else np.float64
        y_arr = np.asarray(targets, dtype=y_dtype)
        splits[split_name] = (
            morgan_fp[idx_arr],
            rdkit_desc[idx_arr],
            y_arr,
        )
    return splits


def subsample_train(
    morgan_tr: np.ndarray,
    desc_tr: np.ndarray,
    y_tr: np.ndarray,
    task_type: str,
    fraction: float,
    seed: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Deterministically subsample the training split for low-data learning curves."""
    n = len(y_tr)
    if n == 0 or fraction >= 1.0 - 1e-12:
        return morgan_tr, desc_tr, y_tr

    if not (0.0 < fraction <= 1.0):
        raise ValueError(f"Fraction must be in (0, 1], got {fraction}")

    min_n = 2 if task_type == "binary" else 1
    n_sub = max(min_n, int(round(n * fraction)))
    n_sub = min(n_sub, n)
    if n_sub >= n:
        return morgan_tr, desc_tr, y_tr

    sub_seed = int(seed) * 1000 + int(round(fraction * 100))

    if task_type == "binary":
        classes, counts = np.unique(y_tr, return_counts=True)
        if len(classes) >= 2 and np.min(counts) >= 2 and n_sub >= len(classes):
            splitter = StratifiedShuffleSplit(
                n_splits=1, train_size=n_sub, random_state=sub_seed
            )
            sub_idx, _ = next(splitter.split(np.zeros(n), y_tr))
            sub_idx = np.sort(sub_idx)
            return morgan_tr[sub_idx], desc_tr[sub_idx], y_tr[sub_idx]

    rng = np.random.default_rng(sub_seed)
    sub_idx = np.sort(rng.choice(n, size=n_sub, replace=False))
    return morgan_tr[sub_idx], desc_tr[sub_idx], y_tr[sub_idx]


def preprocess_features(
    morgan_tr: np.ndarray,
    desc_tr: np.ndarray,
    morgan_va: np.ndarray,
    desc_va: np.ndarray,
    morgan_te: np.ndarray,
    desc_te: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Fit median imputer and StandardScaler strictly on train descriptors, then concat."""
    desc_tr_clean = np.nan_to_num(desc_tr, nan=0.0, posinf=0.0, neginf=0.0).astype(
        np.float64, copy=False
    )
    desc_va_clean = np.nan_to_num(desc_va, nan=0.0, posinf=0.0, neginf=0.0).astype(
        np.float64, copy=False
    )
    desc_te_clean = np.nan_to_num(desc_te, nan=0.0, posinf=0.0, neginf=0.0).astype(
        np.float64, copy=False
    )

    imputer = SimpleImputer(strategy="median")
    scaler = StandardScaler()

    desc_tr_scaled = scaler.fit_transform(imputer.fit_transform(desc_tr_clean))
    desc_va_scaled = (
        scaler.transform(imputer.transform(desc_va_clean))
        if len(desc_va_clean) > 0
        else np.empty((0, desc_tr_scaled.shape[1]), dtype=np.float64)
    )
    desc_te_scaled = (
        scaler.transform(imputer.transform(desc_te_clean))
        if len(desc_te_clean) > 0
        else np.empty((0, desc_tr_scaled.shape[1]), dtype=np.float64)
    )

    X_tr = np.hstack([morgan_tr.astype(np.float32), desc_tr_scaled.astype(np.float32)])
    X_va = np.hstack([morgan_va.astype(np.float32), desc_va_scaled.astype(np.float32)])
    X_te = np.hstack([morgan_te.astype(np.float32), desc_te_scaled.astype(np.float32)])
    return X_tr, X_va, X_te


def build_estimator(
    model_name: str,
    task_type: str,
    seed: int,
    n_train: int,
    y_train: np.ndarray,
    n_jobs: int = 1,
    allow_lgbm_fallback: bool = False,
) -> Tuple[Any, str]:
    """Instantiate a classical estimator for the requested model family and task type."""
    if model_name == "LightGBM":
        if _HAS_LIGHTGBM:
            if task_type == "binary":
                return (
                    LGBMClassifier(
                        n_estimators=300,
                        learning_rate=0.05,
                        num_leaves=31,
                        subsample_for_bin=50000,
                        random_state=seed,
                        n_jobs=n_jobs,
                        verbose=-1,
                    ),
                    "lightgbm",
                )
            return (
                LGBMRegressor(
                    n_estimators=300,
                    learning_rate=0.05,
                    num_leaves=31,
                    subsample_for_bin=50000,
                    random_state=seed,
                    n_jobs=n_jobs,
                    verbose=-1,
                ),
                "lightgbm",
            )
        if allow_lgbm_fallback:
            logger.warning(
                "lightgbm not installed; falling back to HistGradientBoosting for LightGBM"
            )
            if task_type == "binary":
                return (
                    HistGradientBoostingClassifier(
                        max_iter=200, learning_rate=0.05, random_state=seed
                    ),
                    "HistGradientBoosting",
                )
            return (
                HistGradientBoostingRegressor(
                    max_iter=200, learning_rate=0.05, random_state=seed
                ),
                "HistGradientBoosting",
            )
        raise ImportError(
            "lightgbm is not installed. Install lightgbm in this environment or pass --allow-lgbm-fallback."
        )

    if model_name == "RandomForest":
        if task_type == "binary":
            return (
                RandomForestClassifier(
                    n_estimators=300, random_state=seed, n_jobs=n_jobs
                ),
                "sklearn",
            )
        return (
            RandomForestRegressor(n_estimators=300, random_state=seed, n_jobs=n_jobs),
            "sklearn",
        )

    if model_name == "Ridge":
        if task_type == "binary":
            return (
                LogisticRegression(C=1.0, max_iter=1000, random_state=seed),
                "sklearn",
            )
        return Ridge(alpha=1.0, random_state=seed), "sklearn"

    if model_name == "MLP":
        use_early_stopping = n_train >= 50
        if task_type == "binary" and use_early_stopping:
            _, counts = np.unique(y_train, return_counts=True)
            if len(counts) < 2 or int(np.min(counts)) < 10:
                use_early_stopping = False

        if task_type == "binary":
            return (
                MLPClassifier(
                    hidden_layer_sizes=(256, 64),
                    max_iter=400,
                    early_stopping=use_early_stopping,
                    random_state=seed,
                ),
                "sklearn",
            )
        return (
            MLPRegressor(
                hidden_layer_sizes=(256, 64),
                max_iter=400,
                early_stopping=use_early_stopping,
                random_state=seed,
            ),
            "sklearn",
        )

    raise ValueError(f"Unsupported model: {model_name}")


def compute_metric(y_true: np.ndarray, y_pred: np.ndarray, metric: str) -> float:
    """Compute exact task metric, safely handling degenerate/constant edge cases."""
    if len(y_true) == 0:
        return float("nan")

    if metric == "auroc":
        if len(np.unique(y_true)) < 2:
            return float("nan")
        return float(roc_auc_score(y_true, y_pred))

    if metric == "auprc":
        if len(np.unique(y_true)) < 2:
            return float("nan")
        return float(average_precision_score(y_true, y_pred))

    if metric == "spearman":
        if len(y_true) < 2:
            return float("nan")
        if np.std(y_true) == 0.0 or np.std(y_pred) == 0.0:
            return 0.0
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            res = spearmanr(y_true, y_pred)
        rho = float(res[0])
        return 0.0 if not np.isfinite(rho) else rho

    raise ValueError(f"Unknown metric: {metric}")


def fit_and_evaluate(
    model_name: str,
    task_type: str,
    metric: str,
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_va: np.ndarray,
    y_va: np.ndarray,
    X_te: np.ndarray,
    y_te: np.ndarray,
    seed: int,
    n_jobs: int = 1,
    log1p_regression: bool = True,
    allow_lgbm_fallback: bool = False,
) -> Tuple[float, float, str]:
    """Fit one classical model and return (valid_score, test_score, backend_tag)."""
    if task_type == "binary" and len(np.unique(y_tr)) < 2:
        const_prob = float(y_tr[0])
        pred_va = np.full(len(y_va), const_prob, dtype=np.float64)
        pred_te = np.full(len(y_te), const_prob, dtype=np.float64)
        return (
            compute_metric(y_va, pred_va, metric),
            compute_metric(y_te, pred_te, metric),
            "constant_fallback",
        )

    estimator, backend = build_estimator(
        model_name=model_name,
        task_type=task_type,
        seed=seed,
        n_train=len(y_tr),
        y_train=y_tr,
        n_jobs=n_jobs,
        allow_lgbm_fallback=allow_lgbm_fallback,
    )

    use_log1p = (
        task_type == "regression"
        and log1p_regression
        and bool(np.all(y_tr > -1.0))
    )
    y_fit = np.log1p(y_tr) if use_log1p else y_tr

    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=ConvergenceWarning)
        estimator.fit(X_tr, y_fit)

    def _predict(X: np.ndarray) -> np.ndarray:
        if len(X) == 0:
            return np.empty((0,), dtype=np.float64)
        if task_type == "binary":
            if hasattr(estimator, "predict_proba"):
                proba = estimator.predict_proba(X)
                return np.asarray(proba[:, 1], dtype=np.float64)
            return np.asarray(estimator.decision_function(X), dtype=np.float64)

        raw_pred = np.asarray(estimator.predict(X), dtype=np.float64)
        if use_log1p:
            raw_pred = np.expm1(np.clip(raw_pred, -20.0, 50.0))
        return np.nan_to_num(raw_pred, nan=0.0, posinf=1e15, neginf=-1e15)

    pred_va = _predict(X_va)
    pred_te = _predict(X_te)

    valid_score = compute_metric(y_va, pred_va, metric)
    test_score = compute_metric(y_te, pred_te, metric)
    return valid_score, test_score, backend


def _json_float(val: float) -> Optional[float]:
    if val is None or not math.isfinite(float(val)):
        return None
    return float(val)


def _mean_std(values: Sequence[float]) -> Tuple[Optional[float], Optional[float]]:
    finite = [float(v) for v in values if v is not None and math.isfinite(float(v))]
    if not finite:
        return None, None
    arr = np.asarray(finite, dtype=np.float64)
    mean_val = float(np.mean(arr))
    std_val = float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0
    return mean_val, std_val


def run_all_baselines(
    artifacts_dir: Path,
    features_npz: Optional[Path] = None,
    output_json: Optional[Path] = None,
    tasks: Optional[Sequence[str]] = None,
    seeds: Sequence[int] = DEFAULT_SEEDS,
    fractions: Sequence[float] = DEFAULT_FRACTIONS,
    models: Sequence[str] = DEFAULT_MODELS,
    n_jobs: int = 1,
    log1p_regression: bool = True,
    allow_lgbm_fallback: bool = False,
    skip_missing_models: bool = False,
) -> Dict[str, Any]:
    """Run all requested classical baselines across tasks, seeds, and train fractions."""
    artifacts_dir = Path(artifacts_dir)
    features_path = (
        Path(features_npz)
        if features_npz is not None
        else artifacts_dir / "classical_features.npz"
    )
    out_path = (
        Path(output_json)
        if output_json is not None
        else artifacts_dir / "classical_baselines.json"
    )

    selected_tasks = list(tasks) if tasks else list(TASKS.keys())
    for t in selected_tasks:
        if t not in TASKS:
            raise ValueError(f"Unknown task {t!r}. Known tasks: {list(TASKS.keys())}")

    canonical_models: List[str] = []
    for m in models:
        cm = canonicalize_model_name(m)
        if cm not in canonical_models:
            canonical_models.append(cm)

    if "LightGBM" in canonical_models and not _HAS_LIGHTGBM and not allow_lgbm_fallback:
        if skip_missing_models:
            logger.warning("Skipping LightGBM because lightgbm is not installed")
            canonical_models = [m for m in canonical_models if m != "LightGBM"]
        else:
            raise ImportError(
                "lightgbm is not installed. Install lightgbm, pass --allow-lgbm-fallback, or pass --skip-missing-models."
            )

    sorted_fractions = sorted(float(f) for f in fractions)
    id_to_idx, morgan_fp, rdkit_desc = load_classical_features(features_path)

    results: Dict[str, Any] = {
        "metadata": {
            "schema_version": "1.0",
            "artifacts_dir": str(artifacts_dir),
            "features_npz": str(features_path),
            "seeds": [int(s) for s in seeds],
            "fractions": sorted_fractions,
            "models": canonical_models,
            "log1p_regression": bool(log1p_regression),
            "lightgbm_installed": bool(_HAS_LIGHTGBM),
            "allow_lgbm_fallback": bool(allow_lgbm_fallback),
            "morgan_bits": int(morgan_fp.shape[1]),
            "rdkit_desc_dim": int(rdkit_desc.shape[1]),
            "feature_dim": int(morgan_fp.shape[1] + rdkit_desc.shape[1]),
            "model_backends": {},
        },
        "tasks": {},
    }

    for task_name in selected_tasks:
        task_cfg = TASKS[task_name]
        task_type = task_cfg["task_type"]
        metric = task_cfg["metric"]

        seed_splits: Dict[int, Dict[str, Tuple[np.ndarray, np.ndarray, np.ndarray]]] = {}
        for seed in seeds:
            csv_path = artifacts_dir / f"task_{task_name}_seed{seed}.csv"
            if not csv_path.exists():
                logger.warning("Missing split CSV %s; skipping seed %d", csv_path, seed)
                continue
            seed_splits[int(seed)] = load_task_split(
                csv_path, id_to_idx, morgan_fp, rdkit_desc, task_type=task_type
            )

        if not seed_splits:
            logger.warning("No split CSVs found for task %s; skipping task", task_name)
            continue

        task_entry: Dict[str, Any] = {
            "task_type": task_type,
            "metric": metric,
            "available_seeds": sorted(seed_splits.keys()),
            "models": {},
        }

        for model_name in canonical_models:
            frac_dict: Dict[str, Any] = {}

            for frac in sorted_fractions:
                frac_key = f"{frac:.2f}"
                per_seed: Dict[str, Any] = {}
                test_scores: List[float] = []
                valid_scores: List[float] = []

                for seed, splits in sorted(seed_splits.items()):
                    m_tr, d_tr, y_tr = splits["train"]
                    m_va, d_va, y_va = splits["valid"]
                    m_te, d_te, y_te = splits["test"]

                    m_sub, d_sub, y_sub = subsample_train(
                        m_tr, d_tr, y_tr, task_type=task_type, fraction=frac, seed=seed
                    )
                    X_tr, X_va, X_te = preprocess_features(
                        m_sub, d_sub, m_va, d_va, m_te, d_te
                    )

                    valid_score, test_score, backend = fit_and_evaluate(
                        model_name=model_name,
                        task_type=task_type,
                        metric=metric,
                        X_tr=X_tr,
                        y_tr=y_sub,
                        X_va=X_va,
                        y_va=y_va,
                        X_te=X_te,
                        y_te=y_te,
                        seed=seed,
                        n_jobs=n_jobs,
                        log1p_regression=log1p_regression,
                        allow_lgbm_fallback=allow_lgbm_fallback,
                    )
                    results["metadata"]["model_backends"][model_name] = backend

                    per_seed[str(seed)] = {
                        "test": _json_float(test_score),
                        "valid": _json_float(valid_score),
                        "n_train": int(len(y_sub)),
                        "n_valid": int(len(y_va)),
                        "n_test": int(len(y_te)),
                    }
                    test_scores.append(test_score)
                    valid_scores.append(valid_score)

                test_mean, test_std = _mean_std(test_scores)
                valid_mean, valid_std = _mean_std(valid_scores)
                frac_dict[frac_key] = {
                    "test_mean": test_mean,
                    "test_std": test_std,
                    "valid_mean": valid_mean,
                    "valid_std": valid_std,
                    "per_seed": per_seed,
                }
                logger.info(
                    "%s | %s | frac=%s | test_%s=%.4f +/- %.4f",
                    task_name,
                    model_name,
                    frac_key,
                    metric,
                    test_mean if test_mean is not None else float("nan"),
                    test_std if test_std is not None else float("nan"),
                )

            full_key = f"{sorted_fractions[-1]:.2f}"
            task_entry["models"][model_name] = {
                "fractions": frac_dict,
                "full_test_mean": frac_dict[full_key]["test_mean"],
                "full_test_std": frac_dict[full_key]["test_std"],
            }

        results["tasks"][task_name] = task_entry

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as fh:
        json.dump(results, fh, indent=2)
    logger.info("Wrote classical baselines report to %s", out_path)
    return results


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run classical ADMET anchor baselines and low-data learning curves."
    )
    parser.add_argument(
        "--artifacts-dir",
        type=Path,
        default=DEFAULT_ARTIFACTS_DIR,
        help=f"Directory with classical_features.npz and task_*.csv (default: {DEFAULT_ARTIFACTS_DIR})",
    )
    parser.add_argument(
        "--features-npz",
        type=Path,
        default=None,
        help="Optional override path to classical_features.npz",
    )
    parser.add_argument(
        "--output-json",
        type=Path,
        default=None,
        help=f"Output JSON path (default: <artifacts-dir>/classical_baselines.json)",
    )
    parser.add_argument(
        "--tasks",
        nargs="+",
        default=None,
        help="Subset of task names to evaluate (default: all 6 TDC tasks)",
    )
    parser.add_argument(
        "--seeds",
        nargs="+",
        type=int,
        default=DEFAULT_SEEDS,
        help="Seed list (default: 1 2 3 4 5)",
    )
    parser.add_argument(
        "--fractions",
        nargs="+",
        type=float,
        default=DEFAULT_FRACTIONS,
        help="Train set fractions for learning curves (default: 0.25 0.50 0.75 1.00)",
    )
    parser.add_argument(
        "--models",
        nargs="+",
        default=DEFAULT_MODELS,
        help="Model families to run (default: LightGBM RandomForest Ridge MLP)",
    )
    parser.add_argument(
        "--n-jobs",
        type=int,
        default=1,
        help="Parallel worker count for LightGBM/RandomForest (default: 1)",
    )
    parser.add_argument(
        "--no-log1p-regression",
        action="store_true",
        help="Disable log1p target transform for non-negative regression tasks",
    )
    parser.add_argument(
        "--allow-lgbm-fallback",
        action="store_true",
        help="Fall back to sklearn HistGradientBoosting if lightgbm is not installed",
    )
    parser.add_argument(
        "--skip-missing-models",
        action="store_true",
        help="Skip model families whose optional dependency is missing",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s"
    )
    args = parse_args(argv)
    run_all_baselines(
        artifacts_dir=args.artifacts_dir,
        features_npz=args.features_npz,
        output_json=args.output_json,
        tasks=args.tasks,
        seeds=args.seeds,
        fractions=args.fractions,
        models=args.models,
        n_jobs=args.n_jobs,
        log1p_regression=not args.no_log1p_regression,
        allow_lgbm_fallback=args.allow_lgbm_fallback,
        skip_missing_models=args.skip_missing_models,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
