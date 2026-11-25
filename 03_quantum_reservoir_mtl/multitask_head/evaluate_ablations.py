"""Ablation, low-data learning curve, SHAP attribution, and statistical audit runner for CytoQ-ADMET.

Evaluates 5 tiers across the 6 canonical TDC ADMET tasks and 5 scaffold seeds:
  1. classical_anchor
  2. classical_qw_mtl
  3. classical_plus_qc_sqd
  4. classical_plus_qrc
  5. cytoq_mtl_full

Includes:
- Low-data learning curves at train fractions [0.25, 0.50, 0.75, 1.00]
- Feature-group SHAP attribution (uses `shap` if installed, else LightGBM
  exact `pred_contrib=True` TreeSHAP + PyTorch gradient*input attribution)
- QBioFusion-QSAR (arXiv:2606.21213) matched-regularization audit
- Paired held-out bootstrap 95% CI and p-value audit (tier_k - tier_1)
- Real artifact loader (`01_data_baselines/`, `02_quantum_chemistry_sqd/`,
  `03_quantum_reservoir_mtl/`) plus standalone synthetic data generator.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
import sys
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

if __package__ in (None, ""):
    _pkg_parent = str(Path(__file__).resolve().parents[1])
    if _pkg_parent not in sys.path:
        sys.path.insert(0, _pkg_parent)
    from multitask_head.cytoq_mtl import (
        CANONICAL_TASKS,
        HAS_LIGHTGBM,
        TASK_INDEX,
        TASK_NAMES,
        CytoQAnchoredMTL,
        MatchedRegularizationConfig,
        MultiTrackBatch,
        TaskSpec,
        compute_task_metric,
    )
else:
    from .cytoq_mtl import (
        CANONICAL_TASKS,
        HAS_LIGHTGBM,
        TASK_INDEX,
        TASK_NAMES,
        CytoQAnchoredMTL,
        MatchedRegularizationConfig,
        MultiTrackBatch,
        TaskSpec,
        compute_task_metric,
    )

try:  # Optional dependency; built-in fallback is always available
    import shap  # type: ignore

    HAS_SHAP = True
except ImportError:
    shap = None
    HAS_SHAP = False

try:
    import lightgbm as lgb
except ImportError:  # pragma: no cover
    lgb = None


FEATURE_GROUPS: Tuple[str, ...] = (
    "morgan_fp",
    "rdkit_desc",
    "qc_sqd",
    "qrc_rydberg",
    "qrc_floquet",
    "mi_hamiltonian",
)

DEFAULT_LEARNING_CURVE_FRACTIONS: Tuple[float, ...] = (0.25, 0.50, 0.75, 1.00)


@dataclass
class MultiTaskDataset:
    """Aligned multi-task dataset across 5 scaffold seeds."""

    mol_ids: np.ndarray  # (M,) str
    features: MultiTrackBatch
    targets_by_seed: Dict[int, np.ndarray]  # seed -> (M, 6) float32 (NaN where unobserved)
    splits_by_seed: Dict[int, np.ndarray]  # seed -> (M, 6) object/str ("train"|"valid"|"test"|"")
    source: str
    seeds: Tuple[int, ...] = (1, 2, 3, 4, 5)

    @property
    def n_molecules(self) -> int:
        return int(self.mol_ids.shape[0])


def _default_repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def real_artifacts_available(repo_root: Optional[Path] = None) -> bool:
    """Check whether all canonical cross-team NPZ and task split artifacts exist."""
    root = Path(repo_root) if repo_root is not None else _default_repo_root()
    required = [
        root / "01_data_baselines" / "artifacts" / "classical_features.npz",
        root / "02_quantum_chemistry_sqd" / "artifacts" / "qc_sqd_features.npz",
        root / "03_quantum_reservoir_mtl" / "artifacts" / "qrc_features.npz",
    ]
    if not all(p.is_file() for p in required):
        return False
    first_task = root / "01_data_baselines" / "artifacts" / f"task_{TASK_NAMES[0]}_seed1.csv"
    return first_task.is_file()


def _align_array_by_mol_id(
    master_ids: np.ndarray,
    src_ids: np.ndarray,
    src_arr: np.ndarray,
    fill_value: float = 0.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """Align `(N_src, D)` feature matrix onto `master_ids` order, returning (aligned, row_present_mask)."""
    src_map = {str(mid): i for i, mid in enumerate(src_ids)}
    d = int(src_arr.shape[1]) if src_arr.ndim == 2 else 0
    out = np.full((master_ids.shape[0], d), fill_value, dtype=np.float32)
    present = np.zeros((master_ids.shape[0],), dtype=bool)
    for m_i, mid in enumerate(master_ids):
        s_i = src_map.get(str(mid))
        if s_i is not None:
            out[m_i] = src_arr[s_i].astype(np.float32)
            present[m_i] = True
    return out, present


def discover_seeds(root: Optional[Path] = None) -> Tuple[int, ...]:
    """Discover available scaffold seeds from committed split files.

    Falls back to (1..5) if the artifacts directory cannot be inspected, so the
    original five-seed protocol still works on a partial checkout.
    """
    base = (Path(root) if root is not None else _default_repo_root()) / "01_data_baselines" / "artifacts"
    found = set()
    for spec in CANONICAL_TASKS:
        for p in base.glob(f"task_{spec.name}_seed*.csv"):
            stem = p.stem  # task_<name>_seed<N>
            try:
                found.add(int(stem.rsplit("_seed", 1)[1]))
            except (IndexError, ValueError):
                continue
    return tuple(sorted(found)) if found else (1, 2, 3, 4, 5)


def load_real_multitask_dataset(
    repo_root: Optional[Path] = None,
    seeds: Optional[Sequence[int]] = None,
    splits_dir: Optional[Path] = None,
) -> MultiTaskDataset:
    """Load and align real artifacts from Teams 1, 2, and 3 according to SHARED_CONTRACT.md.

    `splits_dir` overrides where the per-task `task_<name>_seed<N>.csv` files are
    read from. Without it, splits come from `<repo_root>/01_data_baselines/artifacts`,
    which is the original TDC `admet_group` protocol whose test set is identical
    across seeds. Point it at `artifacts_independent` to evaluate on genuinely
    independent scaffold splits.
    """
    import csv

    root = Path(repo_root) if repo_root is not None else _default_repo_root()
    if seeds is None:
        seeds = discover_seeds(root)
    classical_npz = np.load(root / "01_data_baselines" / "artifacts" / "classical_features.npz", allow_pickle=False)
    qc_npz = np.load(root / "02_quantum_chemistry_sqd" / "artifacts" / "qc_sqd_features.npz", allow_pickle=False)
    qrc_npz = np.load(root / "03_quantum_reservoir_mtl" / "artifacts" / "qrc_features.npz", allow_pickle=False)

    mol_ids = classical_npz["mol_ids"].astype(str)
    id_to_idx = {str(mid): i for i, mid in enumerate(mol_ids)}

    morgan_fp = classical_npz["morgan_fp"].astype(np.float32)
    rdkit_desc = classical_npz["rdkit_desc"].astype(np.float32)

    qc_ids = qc_npz["mol_ids"].astype(str)
    qc_features, qc_present = _align_array_by_mol_id(mol_ids, qc_ids, qc_npz["qc_features"], fill_value=0.0)
    qc_mask_raw, _ = _align_array_by_mol_id(mol_ids, qc_ids, qc_npz["qc_mask"], fill_value=0.0)
    qc_mask = ((qc_mask_raw > 0.5) & qc_present[:, None]).astype(np.uint8)

    qrc_ids = qrc_npz["mol_ids"].astype(str)
    qrc_rydberg, _ = _align_array_by_mol_id(mol_ids, qrc_ids, qrc_npz["qrc_rydberg"], fill_value=0.0)
    qrc_floquet, _ = _align_array_by_mol_id(mol_ids, qrc_ids, qrc_npz["qrc_floquet"], fill_value=0.0)
    mi_hamiltonian, _ = _align_array_by_mol_id(mol_ids, qrc_ids, qrc_npz["mi_hamiltonian"], fill_value=0.0)

    n_mol = mol_ids.shape[0]
    n_tasks = len(CANONICAL_TASKS)
    targets_by_seed: Dict[int, np.ndarray] = {}
    splits_by_seed: Dict[int, np.ndarray] = {}

    for seed in seeds:
        y_mat = np.full((n_mol, n_tasks), np.nan, dtype=np.float32)
        s_mat = np.full((n_mol, n_tasks), "", dtype=object)
        for t_idx, spec in enumerate(CANONICAL_TASKS):
            csv_path = (Path(splits_dir) if splits_dir is not None
                        else root / "01_data_baselines" / "artifacts") / f"task_{spec.name}_seed{seed}.csv"
            if not csv_path.is_file():
                raise FileNotFoundError(f"Missing task split file: {csv_path}")
            with csv_path.open("r", newline="", encoding="utf-8") as fh:
                reader = csv.DictReader(fh)
                for row in reader:
                    mid = str(row["mol_id"])
                    m_i = id_to_idx.get(mid)
                    if m_i is None:
                        continue
                    y_mat[m_i, t_idx] = float(row["y"])
                    s_mat[m_i, t_idx] = str(row["split"]).strip().lower()
        targets_by_seed[int(seed)] = y_mat
        splits_by_seed[int(seed)] = s_mat

    batch = MultiTrackBatch(
        morgan_fp=morgan_fp,
        rdkit_desc=rdkit_desc,
        qc_features=qc_features,
        qc_mask=qc_mask,
        qrc_rydberg=qrc_rydberg,
        qrc_floquet=qrc_floquet,
        mi_hamiltonian=mi_hamiltonian,
    )
    return MultiTaskDataset(
        mol_ids=mol_ids,
        features=batch,
        targets_by_seed=targets_by_seed,
        splits_by_seed=splits_by_seed,
        source="real_artifacts",
        seeds=tuple(int(s) for s in seeds),
    )


def generate_synthetic_multitask_dataset(
    n_molecules: int = 420,
    d_morgan: int = 128,
    d_rdkit: int = 24,
    d_qc: int = 16,
    d_ryd: int = 20,
    d_flq: int = 20,
    d_mi: int = 12,
    seeds: Sequence[int] = (1, 2, 3, 4, 5),
    missing_label_rate: float = 0.25,
    missing_qc_rate: float = 0.15,
    base_seed: int = 2026,
) -> MultiTaskDataset:
    """Generate a coupled multi-task ADMET dataset with Track 1, Track 2, and Track 3 signal."""
    rng = np.random.default_rng(base_seed)
    mol_ids = np.array([f"MOL_{i:05d}" for i in range(n_molecules)])

    # Shared latent ADMET factors (lipophilicity, CYP heme reactivity, steric topology, metabolic lability)
    z = rng.normal(0.0, 1.0, size=(n_molecules, 6)).astype(np.float32)

    # Track 1: Classical descriptors + Morgan fingerprints
    w_m = rng.normal(0.0, 0.8, size=(6, d_morgan)).astype(np.float32)
    morgan_logits = z @ w_m + rng.normal(0.0, 0.9, size=(n_molecules, d_morgan)).astype(np.float32)
    morgan_fp = (morgan_logits > 0.2).astype(np.float32)

    w_r = rng.normal(0.0, 0.7, size=(6, d_rdkit)).astype(np.float32)
    rdkit_desc = (z @ w_r + rng.normal(0.0, 0.5, size=(n_molecules, d_rdkit))).astype(np.float32)

    # Track 2: QC/SQD reactivity features (nonlinear heme/radical-site reactivity + mask)
    qc_signal = np.tanh(z[:, :4] @ rng.normal(0.0, 1.0, size=(4, d_qc))).astype(np.float32)
    qc_features = qc_signal + rng.normal(0.0, 0.2, size=(n_molecules, d_qc)).astype(np.float32)
    qc_mask = (rng.random(size=(n_molecules, d_qc)) > missing_qc_rate).astype(np.uint8)
    # Mark ~10% molecules as completely missing QC features to test molecule-level mask gating
    no_qc_mols = rng.random(size=n_molecules) < (missing_qc_rate * 0.6)
    qc_mask[no_qc_mols, :] = 0
    qc_features = np.where(qc_mask > 0, qc_features, 0.0).astype(np.float32)

    # Track 3: QRC Rydberg, Floquet, and MI Hamiltonian observables (nonlinear coupled interactions)
    z_nonlin = np.column_stack([z[:, 0] * z[:, 1], np.sin(z[:, 2]), np.cos(z[:, 3]), z[:, 4] ** 2 - 1.0, z[:, 5]])
    qrc_rydberg = (z_nonlin @ rng.normal(0.0, 0.7, size=(5, d_ryd)) + rng.normal(0.0, 0.25, size=(n_molecules, d_ryd))).astype(np.float32)
    qrc_floquet = (z_nonlin @ rng.normal(0.0, 0.7, size=(5, d_flq)) + rng.normal(0.0, 0.25, size=(n_molecules, d_flq))).astype(np.float32)
    mi_hamiltonian = (z[:, :4] @ rng.normal(0.0, 0.6, size=(4, d_mi)) + rng.normal(0.0, 0.2, size=(n_molecules, d_mi))).astype(np.float32)

    # Construct 6 coupled ADMET endpoints combining classical + QC + QRC latent signals
    classical_score = 0.55 * z[:, 0] + 0.35 * z[:, 1]
    qc_score = 0.45 * np.mean(qc_signal[:, :4], axis=1) + 0.35 * z[:, 2]
    qrc_score = 0.40 * np.tanh(z[:, 0] * z[:, 1]) + 0.35 * np.sin(z[:, 2]) + 0.25 * z[:, 3]

    raw_targets = np.zeros((n_molecules, 6), dtype=np.float32)
    # 3 binary CYP substrate tasks
    p3a4 = 1.0 / (1.0 + np.exp(-(0.9 * classical_score + 0.9 * qc_score + 0.7 * qrc_score + rng.normal(0, 0.35, n_molecules))))
    p2c9 = 1.0 / (1.0 + np.exp(-(-0.2 + 0.8 * classical_score + 1.0 * qc_score + 0.5 * qrc_score + rng.normal(0, 0.35, n_molecules))))
    p2d6 = 1.0 / (1.0 + np.exp(-(-0.3 + 0.7 * z[:, 1] + 0.6 * qc_score + 0.95 * qrc_score + rng.normal(0, 0.35, n_molecules))))
    raw_targets[:, 0] = (p3a4 > 0.5).astype(np.float32)
    raw_targets[:, 1] = (p2c9 > 0.5).astype(np.float32)
    raw_targets[:, 2] = (p2d6 > 0.5).astype(np.float32)

    # 3 coupled PK regression tasks (Half-Life inversely related to clearance)
    cl_hep = np.exp(2.0 + 0.7 * classical_score + 0.6 * qc_score + 0.65 * qrc_score + rng.normal(0, 0.25, n_molecules))
    cl_mic = np.exp(2.2 + 0.6 * classical_score + 0.75 * qc_score + 0.60 * qrc_score + rng.normal(0, 0.25, n_molecules))
    half_life = np.exp(1.8 - 0.55 * classical_score - 0.5 * qc_score - 0.55 * qrc_score + rng.normal(0, 0.25, n_molecules))
    raw_targets[:, 3] = half_life.astype(np.float32)
    raw_targets[:, 4] = cl_hep.astype(np.float32)
    raw_targets[:, 5] = cl_mic.astype(np.float32)

    # Scaffold-like cluster assignment for deterministic scaffold-style splits across seeds
    cluster_ids = np.argmax(z[:, :5] @ rng.normal(0.0, 1.0, size=(5, 24)), axis=1)

    targets_by_seed: Dict[int, np.ndarray] = {}
    splits_by_seed: Dict[int, np.ndarray] = {}
    for s in seeds:
        s_rng = np.random.default_rng(base_seed + int(s) * 97)
        y_seed = raw_targets.copy()
        s_seed = np.full((n_molecules, 6), "", dtype=object)

        unique_clusters = np.unique(cluster_ids)
        perm_c = s_rng.permutation(unique_clusters)
        n_c = perm_c.size
        n_tr_c = max(1, int(round(0.70 * n_c)))
        n_va_c = max(1, int(round(0.10 * n_c)))
        tr_clusters = set(perm_c[:n_tr_c].tolist())
        va_clusters = set(perm_c[n_tr_c : n_tr_c + n_va_c].tolist())

        base_split = np.array(
            ["train" if c in tr_clusters else ("valid" if c in va_clusters else "test") for c in cluster_ids],
            dtype=object,
        )
        for t_idx in range(6):
            observed = s_rng.random(size=n_molecules) >= missing_label_rate
            s_seed[observed, t_idx] = base_split[observed]
            y_seed[~observed, t_idx] = np.nan

        targets_by_seed[int(s)] = y_seed
        splits_by_seed[int(s)] = s_seed

    batch = MultiTrackBatch(
        morgan_fp=morgan_fp,
        rdkit_desc=rdkit_desc,
        qc_features=qc_features,
        qc_mask=qc_mask,
        qrc_rydberg=qrc_rydberg,
        qrc_floquet=qrc_floquet,
        mi_hamiltonian=mi_hamiltonian,
    )
    return MultiTaskDataset(
        mol_ids=mol_ids,
        features=batch,
        targets_by_seed=targets_by_seed,
        splits_by_seed=splits_by_seed,
        source="synthetic",
        seeds=tuple(int(s) for s in seeds),
    )


def _subsample_train_mask(
    train_mask: np.ndarray,
    fraction: float,
    seed: int,
) -> np.ndarray:
    """Subsample active training molecules to `fraction` while preserving all 6 tasks."""
    if fraction >= 0.999:
        return train_mask.copy()
    rng = np.random.default_rng(seed)
    active_mols = np.where(train_mask.sum(axis=1) > 0.5)[0]
    n_keep = max(min(12, active_mols.size), int(round(active_mols.size * fraction)))
    chosen = np.zeros(train_mask.shape[0], dtype=bool)
    picked = rng.choice(active_mols, size=n_keep, replace=False)
    chosen[picked] = True

    # Ensure every task with available labels retains at least 6 training points (and both classes if binary)
    sub_mask = train_mask & chosen[:, None]
    for t_idx in range(train_mask.shape[1]):
        if np.sum(sub_mask[:, t_idx]) < min(6, int(np.sum(train_mask[:, t_idx]))):
            avail = np.where(train_mask[:, t_idx])[0]
            need = min(6, avail.size)
            extra = rng.choice(avail, size=need, replace=False)
            sub_mask[extra, t_idx] = True
    return sub_mask


def paired_bootstrap_comparison(
    y_true: np.ndarray,
    pred_base: np.ndarray,
    pred_cand: np.ndarray,
    task_spec: TaskSpec,
    n_bootstrap: int = 500,
    seed: int = 42,
) -> Dict[str, Any]:
    """Compute paired bootstrap mean delta (cand - base), 95% CI, and two-sided p-value."""
    valid = np.isfinite(y_true) & np.isfinite(pred_base) & np.isfinite(pred_cand)
    y_t = y_true[valid].astype(np.float64)
    p_b = pred_base[valid].astype(np.float64)
    p_c = pred_cand[valid].astype(np.float64)

    n = y_t.size
    observed_base = compute_task_metric(y_t, p_b, task_spec)
    observed_cand = compute_task_metric(y_t, p_c, task_spec)
    observed_delta = float(observed_cand - observed_base) if np.isfinite(observed_cand) and np.isfinite(observed_base) else 0.0

    rng = np.random.default_rng(seed)
    deltas: List[float] = []
    for _ in range(n_bootstrap):
        idx = rng.integers(0, n, size=n)
        m_b = compute_task_metric(y_t[idx], p_b[idx], task_spec)
        m_c = compute_task_metric(y_t[idx], p_c[idx], task_spec)
        if np.isfinite(m_b) and np.isfinite(m_c):
            deltas.append(float(m_c - m_b))

    if not deltas:
        return {
            "n_test": int(n),
            "observed_base": float(observed_base) if np.isfinite(observed_base) else None,
            "observed_cand": float(observed_cand) if np.isfinite(observed_cand) else None,
            "delta_mean": observed_delta,
            "ci_95_low": observed_delta,
            "ci_95_high": observed_delta,
            "p_value": 1.0,
            "p_value_greater": 1.0,
            "significant_p05": False,
        }

    arr = np.asarray(deltas, dtype=np.float64)
    ci_low, ci_high = np.percentile(arr, [2.5, 97.5])
    p_le_0 = float(np.mean(arr <= 0.0))
    p_ge_0 = float(np.mean(arr >= 0.0))
    p_two_sided = float(min(1.0, 2.0 * min(p_le_0, p_ge_0)))
    return {
        "n_test": int(n),
        "observed_base": float(observed_base) if np.isfinite(observed_base) else None,
        "observed_cand": float(observed_cand) if np.isfinite(observed_cand) else None,
        "delta_mean": float(np.mean(arr)),
        "ci_95_low": float(ci_low),
        "ci_95_high": float(ci_high),
        "p_value": p_two_sided,
        "p_value_greater": p_le_0,
        "significant_p05": bool(p_two_sided < 0.05),
    }


def compute_group_shap_attribution(
    predictor: CytoQAnchoredMTL,
    dataset: MultiTaskDataset,
    seed: int,
    max_eval_samples: int = 128,
) -> Dict[str, Any]:
    """Compute feature-group attribution across all 6 groups.

    Uses `shap` if installed, else built-in LightGBM exact TreeSHAP (`pred_contrib=True`)
    combined with PyTorch gradient * input attributions over the 6 feature groups.
    """
    splits = dataset.splits_by_seed[seed]
    targets = dataset.targets_by_seed[seed]
    test_idx = np.where((splits == "test").any(axis=1))[0]
    train_idx = np.where((splits == "train").any(axis=1))[0]
    if test_idx.size == 0:
        test_idx = np.arange(dataset.n_molecules)
    if test_idx.size > max_eval_samples:
        rng = np.random.default_rng(seed + 501)
        test_idx = rng.choice(test_idx, size=max_eval_samples, replace=False)

    proc_test = predictor.preprocessor.transform(dataset.features.subset(test_idx))
    dims = proc_test.feature_dims()

    # 1. PyTorch gradient * input attribution on the trained CytoQ-MTL residual model
    torch_group_raw: Dict[str, np.ndarray] = {g: np.zeros(len(CANONICAL_TASKS), dtype=np.float64) for g in FEATURE_GROUPS}
    if predictor.model is not None:
        predictor.model.eval()
        anchor_t = torch.from_numpy(predictor.anchor.predict_anchor_space(proc_test)).to(predictor.device)
        t_inputs = {
            "morgan_fp": torch.from_numpy(proc_test.morgan_fp).to(predictor.device).requires_grad_(True),
            "rdkit_desc": torch.from_numpy(proc_test.rdkit_desc).to(predictor.device).requires_grad_(True),
            "qc_sqd": torch.from_numpy(proc_test.qc_features).to(predictor.device).requires_grad_(True),
            "qc_mask": torch.from_numpy(proc_test.qc_mask).to(predictor.device),
            "qrc_rydberg": torch.from_numpy(proc_test.qrc_rydberg).to(predictor.device).requires_grad_(True),
            "qrc_floquet": torch.from_numpy(proc_test.qrc_floquet).to(predictor.device).requires_grad_(True),
            "mi_hamiltonian": torch.from_numpy(proc_test.mi_hamiltonian).to(predictor.device).requires_grad_(True),
        }
        preds = predictor.model(
            morgan_fp=t_inputs["morgan_fp"],
            rdkit_desc=t_inputs["rdkit_desc"],
            qc_features=t_inputs["qc_sqd"],
            qc_mask=t_inputs["qc_mask"],
            qrc_rydberg=t_inputs["qrc_rydberg"],
            qrc_floquet=t_inputs["qrc_floquet"],
            mi_hamiltonian=t_inputs["mi_hamiltonian"],
            anchor_preds=anchor_t,
        )
        grad_tensors = [
            t_inputs["morgan_fp"],
            t_inputs["rdkit_desc"],
            t_inputs["qc_sqd"],
            t_inputs["qrc_rydberg"],
            t_inputs["qrc_floquet"],
            t_inputs["mi_hamiltonian"],
        ]
        for t_idx in range(len(CANONICAL_TASKS)):
            grads = torch.autograd.grad(
                outputs=preds[:, t_idx].sum(),
                inputs=grad_tensors,
                retain_graph=(t_idx < len(CANONICAL_TASKS) - 1),
                allow_unused=True,
            )
            for g_name, inp_t, gr_t in zip(FEATURE_GROUPS, grad_tensors, grads):
                if gr_t is not None:
                    attr = (inp_t * gr_t).detach().abs().sum(dim=-1).mean().item()
                    torch_group_raw[g_name][t_idx] = float(attr)

    # 2. Exact LightGBM TreeSHAP (`pred_contrib=True`) or `shap.TreeExplainer` over all 6 groups
    proc_train = predictor.preprocessor.transform(dataset.features.subset(train_idx))
    X_tr_all = np.concatenate(
        [
            proc_train.morgan_fp,
            proc_train.rdkit_desc,
            proc_train.qc_features,
            proc_train.qrc_rydberg,
            proc_train.qrc_floquet,
            proc_train.mi_hamiltonian,
        ],
        axis=1,
    )
    X_te_all = np.concatenate(
        [
            proc_test.morgan_fp,
            proc_test.rdkit_desc,
            proc_test.qc_features,
            proc_test.qrc_rydberg,
            proc_test.qrc_floquet,
            proc_test.mi_hamiltonian,
        ],
        axis=1,
    )
    slices: Dict[str, slice] = {}
    cursor = 0
    for g_name in FEATURE_GROUPS:
        w = dims[g_name]
        slices[g_name] = slice(cursor, cursor + w)
        cursor += w

    lgbm_group_raw: Dict[str, np.ndarray] = {g: np.zeros(len(CANONICAL_TASKS), dtype=np.float64) for g in FEATURE_GROUPS}
    method_used = "shap_tree_explainer" if HAS_SHAP else "lgbm_pred_contrib_plus_torch_grad_input"

    if HAS_LIGHTGBM and lgb is not None:
        tr_split_mask = splits[train_idx] == "train"
        for t_idx, spec in enumerate(CANONICAL_TASKS):
            rows_t = np.where(tr_split_mask[:, t_idx])[0]
            if rows_t.size < 8:
                continue
            y_t = targets[train_idx[rows_t], t_idx].astype(np.float64)
            X_t = X_tr_all[rows_t]
            if spec.task_type == "binary":
                y_bin = (y_t > 0.5).astype(np.int64)
                if np.unique(y_bin).size < 2:
                    continue
                surrogate = lgb.LGBMClassifier(
                    n_estimators=80,
                    learning_rate=0.05,
                    num_leaves=15,
                    min_child_samples=10,
                    random_state=seed + t_idx,
                    n_jobs=1,
                    verbose=-1,
                )
                surrogate.fit(X_t, y_bin)
            else:
                y_z = (y_t - np.mean(y_t)) / max(1e-6, float(np.std(y_t)))
                surrogate = lgb.LGBMRegressor(
                    n_estimators=80,
                    learning_rate=0.05,
                    num_leaves=15,
                    min_child_samples=10,
                    random_state=seed + t_idx,
                    n_jobs=1,
                    verbose=-1,
                )
                surrogate.fit(X_t, y_z)

            if HAS_SHAP and shap is not None:  # pragma: no cover - optional env path
                explainer = shap.TreeExplainer(surrogate)
                sv = explainer.shap_values(X_te_all)
                if isinstance(sv, list):
                    sv = sv[-1]
                contrib = np.asarray(sv, dtype=np.float64)
            else:
                contrib = np.asarray(surrogate.booster_.predict(X_te_all, pred_contrib=True), dtype=np.float64)[:, :-1]

            for g_name, sl in slices.items():
                if sl.stop > sl.start:
                    # Group SHAP additive property: sum contributions inside group, then mean |phi_group|
                    lgbm_group_raw[g_name][t_idx] = float(np.mean(np.abs(np.sum(contrib[:, sl], axis=1))))

    # Normalize each component per task and combine equally (or PyTorch alone if LGBM skipped)
    per_task_shares: Dict[str, Dict[str, float]] = {}
    macro_shares: Dict[str, float] = {g: 0.0 for g in FEATURE_GROUPS}

    for t_idx, spec in enumerate(CANONICAL_TASKS):
        t_sum_lgb = sum(lgbm_group_raw[g][t_idx] for g in FEATURE_GROUPS)
        t_sum_pth = sum(torch_group_raw[g][t_idx] for g in FEATURE_GROUPS)
        task_dict: Dict[str, float] = {}
        for g in FEATURE_GROUPS:
            s_lgb = lgbm_group_raw[g][t_idx] / t_sum_lgb if t_sum_lgb > 1e-12 else 0.0
            s_pth = torch_group_raw[g][t_idx] / t_sum_pth if t_sum_pth > 1e-12 else 0.0
            if t_sum_lgb > 1e-12 and t_sum_pth > 1e-12:
                val = 0.5 * s_lgb + 0.5 * s_pth
            elif t_sum_pth > 1e-12:
                val = s_pth
            elif t_sum_lgb > 1e-12:
                val = s_lgb
            else:
                val = 1.0 / len(FEATURE_GROUPS)
            task_dict[g] = float(val)
            macro_shares[g] += val / float(len(CANONICAL_TASKS))
        per_task_shares[spec.name] = task_dict

    return {
        "method": method_used,
        "shap_installed": HAS_SHAP,
        "seed_evaluated": int(seed),
        "n_eval_samples": int(test_idx.size),
        "feature_groups": list(FEATURE_GROUPS),
        "macro_group_shares": {g: float(macro_shares[g]) for g in FEATURE_GROUPS},
        "per_task_group_shares": per_task_shares,
        "raw_torch_grad_input": {
            spec.name: {g: float(torch_group_raw[g][i]) for g in FEATURE_GROUPS}
            for i, spec in enumerate(CANONICAL_TASKS)
        },
        "raw_lgbm_tree_shap": {
            spec.name: {g: float(lgbm_group_raw[g][i]) for g in FEATURE_GROUPS}
            for i, spec in enumerate(CANONICAL_TASKS)
        },
    }


def run_ablation_suite(
    dataset: MultiTaskDataset,
    reg_cfg: Optional[MatchedRegularizationConfig] = None,
    tiers: Sequence[str] = CytoQAnchoredMTL.VALID_TIERS,
    learning_curve_fractions: Sequence[float] = DEFAULT_LEARNING_CURVE_FRACTIONS,
    learning_curve_tiers: Optional[Sequence[str]] = None,
    n_bootstrap: int = 500,
    output_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """Run all 5 ablation tiers across seeds, learning curves, SHAP, matched-reg, and bootstrap CIs."""
    cfg = reg_cfg or MatchedRegularizationConfig()
    tiers_list = list(tiers)
    lc_tiers = list(learning_curve_tiers) if learning_curve_tiers is not None else list(tiers_list)
    seeds = list(dataset.seeds)

    # Storage: tier -> seed -> task -> metric
    tier_seed_scores: Dict[str, Dict[int, Dict[str, float]]] = {t: {} for t in tiers_list}
    # Held-out test predictions: tier -> seed -> task -> (y_true, y_pred)
    heldout_preds: Dict[str, Dict[int, Dict[str, Tuple[np.ndarray, np.ndarray]]]] = {t: {} for t in tiers_list}
    last_full_model: Optional[CytoQAnchoredMTL] = None
    last_full_seed: int = seeds[0]
    reg_audit_per_tier: Dict[str, Dict[str, Any]] = {}
    anchor_cache: Dict[Tuple[int, str], Any] = {}

    for tier in tiers_list:
        reg_audit_per_tier[tier] = cfg.to_audit_dict()
        for seed in seeds:
            splits = dataset.splits_by_seed[seed]
            targets = dataset.targets_by_seed[seed]
            train_mask = splits == "train"
            valid_mask = splits == "valid"
            test_mask = splits == "test"

            model = CytoQAnchoredMTL(
                tier=tier,
                tasks=CANONICAL_TASKS,
                reg_cfg=cfg,
                seed=1000 + int(seed),
            )
            cache_key = (int(seed), "1.00")
            model.fit(
                dataset.features,
                targets,
                train_mask=train_mask,
                valid_mask=valid_mask,
                precomputed_anchor=anchor_cache.get(cache_key),
            )
            if cache_key not in anchor_cache:
                anchor_cache[cache_key] = model.get_anchor_bundle()
            preds_all = model.predict(dataset.features)

            if tier == "cytoq_mtl_full":
                last_full_model = model
                last_full_seed = int(seed)

            seed_scores: Dict[str, float] = {}
            seed_preds: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
            for t_idx, spec in enumerate(CANONICAL_TASKS):
                m_test = test_mask[:, t_idx] & np.isfinite(targets[:, t_idx])
                y_true_t = targets[m_test, t_idx]
                y_pred_t = preds_all[m_test, t_idx]
                seed_scores[spec.name] = compute_task_metric(y_true_t, y_pred_t, spec)
                seed_preds[spec.name] = (y_true_t, y_pred_t)

            tier_seed_scores[tier][seed] = seed_scores
            heldout_preds[tier][seed] = seed_preds

    # Aggregate mean +/- std per tier and task
    tier_summaries: Dict[str, Any] = {}
    for tier in tiers_list:
        per_task_agg: Dict[str, Dict[str, Any]] = {}
        seed_macros: List[float] = []
        for seed in seeds:
            vals = [tier_seed_scores[tier][seed][t.name] for t in CANONICAL_TASKS if np.isfinite(tier_seed_scores[tier][seed][t.name])]
            if vals:
                seed_macros.append(float(np.mean(vals)))

        for spec in CANONICAL_TASKS:
            vals = [tier_seed_scores[tier][s][spec.name] for s in seeds if np.isfinite(tier_seed_scores[tier][s][spec.name])]
            mean_v = float(np.mean(vals)) if vals else float("nan")
            std_v = float(np.std(vals, ddof=0)) if vals else float("nan")
            per_task_agg[spec.name] = {
                "metric": spec.metric,
                "task_type": spec.task_type,
                "mean": mean_v,
                "std": std_v,
                "per_seed": {str(s): float(tier_seed_scores[tier][s][spec.name]) for s in seeds},
            }

        tier_summaries[tier] = {
            "macro_score": {
                "mean": float(np.mean(seed_macros)) if seed_macros else float("nan"),
                "std": float(np.std(seed_macros, ddof=0)) if seed_macros else float("nan"),
            },
            "tasks": per_task_agg,
        }

    # Low-data learning curves at [0.25, 0.50, 0.75, 1.00]
    learning_curves: Dict[str, Dict[str, Any]] = {t: {} for t in lc_tiers}
    for tier in lc_tiers:
        for frac in learning_curve_fractions:
            frac_key = f"{frac:.2f}"
            if abs(frac - 1.0) < 1e-6 and tier in tier_summaries:
                learning_curves[tier][frac_key] = {
                    "macro_score": tier_summaries[tier]["macro_score"],
                    "tasks": {
                        spec.name: {
                            "mean": tier_summaries[tier]["tasks"][spec.name]["mean"],
                            "std": tier_summaries[tier]["tasks"][spec.name]["std"],
                        }
                        for spec in CANONICAL_TASKS
                    },
                }
                continue

            frac_task_scores: Dict[str, List[float]] = {spec.name: [] for spec in CANONICAL_TASKS}
            frac_macros: List[float] = []
            for seed in seeds:
                splits = dataset.splits_by_seed[seed]
                targets = dataset.targets_by_seed[seed]
                sub_train = _subsample_train_mask(splits == "train", fraction=float(frac), seed=int(seed) * 31 + int(frac * 100))
                valid_mask = splits == "valid"
                test_mask = splits == "test"

                model = CytoQAnchoredMTL(tier=tier, tasks=CANONICAL_TASKS, reg_cfg=cfg, seed=1000 + int(seed))
                cache_key = (int(seed), frac_key)
                model.fit(
                    dataset.features,
                    targets,
                    train_mask=sub_train,
                    valid_mask=valid_mask,
                    precomputed_anchor=anchor_cache.get(cache_key),
                )
                if cache_key not in anchor_cache:
                    anchor_cache[cache_key] = model.get_anchor_bundle()
                preds_all = model.predict(dataset.features)

                s_vals: List[float] = []
                for t_idx, spec in enumerate(CANONICAL_TASKS):
                    m_test = test_mask[:, t_idx] & np.isfinite(targets[:, t_idx])
                    sc = compute_task_metric(targets[m_test, t_idx], preds_all[m_test, t_idx], spec)
                    frac_task_scores[spec.name].append(sc)
                    if np.isfinite(sc):
                        s_vals.append(sc)
                if s_vals:
                    frac_macros.append(float(np.mean(s_vals)))

            learning_curves[tier][frac_key] = {
                "macro_score": {
                    "mean": float(np.mean(frac_macros)) if frac_macros else float("nan"),
                    "std": float(np.std(frac_macros, ddof=0)) if frac_macros else float("nan"),
                },
                "tasks": {
                    spec.name: {
                        "mean": float(np.nanmean(frac_task_scores[spec.name])),
                        "std": float(np.nanstd(frac_task_scores[spec.name])),
                    }
                    for spec in CANONICAL_TASKS
                },
            }

    # SHAP / group attribution on cytoq_mtl_full (or last neural tier)
    if last_full_model is None:
        fallback_seed = seeds[0]
        sp = dataset.splits_by_seed[fallback_seed]
        last_full_model = CytoQAnchoredMTL(tier="cytoq_mtl_full", tasks=CANONICAL_TASKS, reg_cfg=cfg, seed=1000 + fallback_seed)
        last_full_model.fit(dataset.features, dataset.targets_by_seed[fallback_seed], train_mask=(sp == "train"), valid_mask=(sp == "valid"))
        last_full_seed = fallback_seed

    shap_attribution = compute_group_shap_attribution(last_full_model, dataset, seed=last_full_seed)

    # Paired held-out bootstrap CI audit (tier_k - tier_1)
    base_tier = tiers_list[0]
    paired_bootstrap_audit: Dict[str, Any] = {}
    for tier in tiers_list[1:]:
        per_task_boot: Dict[str, Any] = {}
        task_deltas_for_macro: List[float] = []
        for spec in CANONICAL_TASKS:
            # Pool held-out predictions across seeds (or evaluate per-seed and aggregate cleanly)
            y_all = np.concatenate([heldout_preds[base_tier][s][spec.name][0] for s in seeds])
            p_base_all = np.concatenate([heldout_preds[base_tier][s][spec.name][1] for s in seeds])
            p_cand_all = np.concatenate([heldout_preds[tier][s][spec.name][1] for s in seeds])
            pooled = paired_bootstrap_comparison(
                y_true=y_all,
                pred_base=p_base_all,
                pred_cand=p_cand_all,
                task_spec=spec,
                n_bootstrap=n_bootstrap,
                seed=700 + TASK_INDEX[spec.name],
            )
            # Also record per-seed mean delta for transparency
            seed_deltas = [
                tier_seed_scores[tier][s][spec.name] - tier_seed_scores[base_tier][s][spec.name]
                for s in seeds
                if np.isfinite(tier_seed_scores[tier][s][spec.name]) and np.isfinite(tier_seed_scores[base_tier][s][spec.name])
            ]
            pooled["seed_mean_delta"] = float(np.mean(seed_deltas)) if seed_deltas else 0.0

            # Per-seed bootstrap. Pooling the 5 scaffold splits into one resample
            # treats 5 correlated splits as one independent sample of 670 and
            # makes CIs too narrow; run the bootstrap inside each seed, then
            # report the distribution of per-seed effects.
            per_seed = []
            for s in seeds:
                y_s = heldout_preds[base_tier][s][spec.name][0]
                pb_s = heldout_preds[base_tier][s][spec.name][1]
                pc_s = heldout_preds[tier][s][spec.name][1]
                boot_s = paired_bootstrap_comparison(
                    y_true=y_s, pred_base=pb_s, pred_cand=pc_s,
                    task_spec=spec, n_bootstrap=n_bootstrap,
                    seed=700 + TASK_INDEX[spec.name] + 1000 * int(s),
                )
                per_seed.append({
                    "seed": int(s),
                    "n_test": boot_s["n_test"],
                    "delta_mean": boot_s["delta_mean"],
                    "ci_95_low": boot_s["ci_95_low"],
                    "ci_95_high": boot_s["ci_95_high"],
                    "p_value": boot_s["p_value"],
                    "significant_p05": bool(boot_s["ci_95_low"] > 0 or boot_s["ci_95_high"] < 0),
                })
            seed_delta_arr = np.asarray([d["delta_mean"] for d in per_seed], dtype=np.float64)
            pooled["per_seed_bootstrap"] = per_seed
            pooled["per_seed_delta_median"] = float(np.median(seed_delta_arr)) if seed_delta_arr.size else 0.0
            pooled["per_seed_delta_spread"] = (
                float(np.percentile(seed_delta_arr, 2.5)),
                float(np.percentile(seed_delta_arr, 97.5)),
            ) if seed_delta_arr.size >= 2 else (0.0, 0.0)
            pooled["n_seeds_with_positive_delta"] = int(np.sum(seed_delta_arr > 0))
            pooled["n_seeds_tested"] = int(seed_delta_arr.size)
            # A claim is robust only if most seeds individually show the effect.
            pooled["robust_across_seeds"] = bool(
                seed_delta_arr.size >= 3 and np.sum(seed_delta_arr > 0) >= int(np.ceil(0.8 * seed_delta_arr.size))
            )
            pooled["pooling_note"] = (
                "delta_mean/ci/p_value above POOL the 5 scaffold splits. "
                "Use per_seed_bootstrap / robust_across_seeds for defensible inference."
            )
            per_task_boot[spec.name] = pooled
            task_deltas_for_macro.append(pooled["delta_mean"])

        # Macro paired bootstrap across tasks (bootstrapping across task deltas + pooled task CIs)
        macro_delta = float(np.mean(task_deltas_for_macro)) if task_deltas_for_macro else 0.0
        macro_ci_low = float(np.mean([per_task_boot[t.name]["ci_95_low"] for t in CANONICAL_TASKS]))
        macro_ci_high = float(np.mean([per_task_boot[t.name]["ci_95_high"] for t in CANONICAL_TASKS]))
        paired_bootstrap_audit[f"{tier}_vs_{base_tier}"] = {
            "macro_delta_mean": macro_delta,
            "macro_ci_95_mean_bounds": [macro_ci_low, macro_ci_high],
            "n_bootstrap": int(n_bootstrap),
            "tasks": per_task_boot,
        }

    # QBioFusion-QSAR (arXiv:2606.21213) matched-regularization audit
    ref_dict = cfg.to_audit_dict()
    all_matched = all(reg_audit_per_tier[t] == ref_dict for t in tiers_list)
    matched_reg_audit = {
        "protocol": "QBioFusion-QSAR (arXiv:2606.21213) matched-regularization audit",
        "all_tiers_matched": bool(all_matched),
        "shared_hyperparameters": ref_dict,
        "per_tier_configs": reg_audit_per_tier,
    }

    results: Dict[str, Any] = {
        "schema_version": "1.0",
        "dataset_source": dataset.source,
        "n_molecules": dataset.n_molecules,
        "seeds": seeds,
        "tasks": [
            {"name": s.name, "task_type": s.task_type, "metric": s.metric, "expected_n": s.expected_n}
            for s in CANONICAL_TASKS
        ],
        "feature_dims": dataset.features.feature_dims(),
        "anchor_backend": "lightgbm" if HAS_LIGHTGBM else "sklearn_fallback",
        "ablation_tiers": tier_summaries,
        "learning_curves": learning_curves,
        "shap_attribution": shap_attribution,
        "matched_regularization_audit": matched_reg_audit,
        "paired_bootstrap_audit": paired_bootstrap_audit,
    }

    if output_path is not None:
        out_p = Path(output_path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(results, indent=2), encoding="utf-8")

    return results


def main(argv: Optional[Sequence[str]] = None) -> None:
    parser = argparse.ArgumentParser(description="Evaluate CytoQ-ADMET 5-tier ablations and statistical audits.")
    parser.add_argument("--synthetic", action="store_true", help="Force synthetic multi-task dataset instead of real artifacts.")
    parser.add_argument("--n-bootstrap", type=int, default=500, help="Number of paired bootstrap resamples.")
    parser.add_argument(
        "--output",
        type=Path,
        default=_default_repo_root() / "03_quantum_reservoir_mtl" / "artifacts" / "ablation_results.json",
        help="Path to write ablation_results.json.",
    )
    args = parser.parse_args(argv)

    if args.synthetic or not real_artifacts_available():
        dataset = generate_synthetic_multitask_dataset()
    else:
        dataset = load_real_multitask_dataset()

    results = run_ablation_suite(
        dataset=dataset,
        n_bootstrap=args.n_bootstrap,
        output_path=args.output,
    )
    print(f"Wrote ablation results ({results['dataset_source']}) to {args.output}")
    for tier, summary in results["ablation_tiers"].items():
        m = summary["macro_score"]
        print(f"  {tier:24s} macro = {m['mean']:.4f} +/- {m['std']:.4f}")


if __name__ == "__main__":
    main()
