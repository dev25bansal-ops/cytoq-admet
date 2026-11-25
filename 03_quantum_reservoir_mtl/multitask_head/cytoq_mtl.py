"""CytoQ-ADMET multi-task head with LightGBM classical anchor and QW-MTL residual fusion.

Implements:
- Canonical 6-task TDC ADMET schema (3 binary CYP substrates + 3 PK regression tasks).
- QW-MTL (arXiv:2509.04601) exponential task weighting:
    w_t = r_t ** softplus(log_beta_t), where r_t = n_t / sum_i n_i.
- Mixed masked multi-task loss:
    BCEWithLogitsLoss for binary tasks;
    SmoothL1Loss + differentiable pairwise/soft-Spearman rank loss for regression tasks.
- Mask-aware Track 2 (QC/SQD) and Track 3 (QRC: Rydberg, Floquet, MI Hamiltonian)
  gated residual fusion on top of a leak-free per-task LightGBM classical anchor
  (with Ridge/LogisticRegression fallback if LightGBM is unavailable).
- QBioFusion-QSAR (arXiv:2606.21213) matched-regularization configuration.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import math
from typing import Any, Dict, List, Literal, Mapping, Optional, Sequence, Tuple

import numpy as np
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import KFold, StratifiedKFold
import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    import lightgbm as lgb

    HAS_LIGHTGBM = True
except ImportError:  # pragma: no cover - fallback tested separately if needed
    lgb = None
    HAS_LIGHTGBM = False


TaskType = Literal["binary", "regression"]
MetricName = Literal["auroc", "auprc", "spearman"]


@dataclass(frozen=True)
class TaskSpec:
    """Canonical specification for one ADMET prediction task."""

    name: str
    task_type: TaskType
    metric: MetricName
    expected_n: int


CANONICAL_TASKS: Tuple[TaskSpec, ...] = (
    TaskSpec("CYP3A4_Substrate_CarbonMangels", "binary", "auroc", 667),
    TaskSpec("CYP2C9_Substrate_CarbonMangels", "binary", "auprc", 666),
    TaskSpec("CYP2D6_Substrate_CarbonMangels", "binary", "auprc", 664),
    TaskSpec("Half_Life_Obach", "regression", "spearman", 667),
    TaskSpec("Clearance_Hepatocyte_AZ", "regression", "spearman", 1020),
    TaskSpec("Clearance_Microsome_AZ", "regression", "spearman", 1102),
)

TASK_NAMES: Tuple[str, ...] = tuple(t.name for t in CANONICAL_TASKS)
TASK_INDEX: Dict[str, int] = {t.name: i for i, t in enumerate(CANONICAL_TASKS)}


def set_global_seed(seed: int, include_cuda: bool = False) -> None:
    """Set deterministic RNG seeds across NumPy and PyTorch."""
    np.random.seed(seed)
    torch.manual_seed(seed)
    if include_cuda and torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def compute_task_metric(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    task_spec: TaskSpec,
) -> float:
    """Compute canonical TDC metric (`auroc`, `auprc`, or `spearman`) safely."""
    y_true = np.asarray(y_true, dtype=np.float64).ravel()
    y_pred = np.asarray(y_pred, dtype=np.float64).ravel()
    valid = np.isfinite(y_true) & np.isfinite(y_pred)
    y_true = y_true[valid]
    y_pred = y_pred[valid]
    if y_true.size < 2:
        return float("nan")

    if task_spec.task_type == "binary":
        y_bin = (y_true > 0.5).astype(np.int64)
        if np.unique(y_bin).size < 2:
            return float("nan")
        if task_spec.metric == "auroc":
            return float(roc_auc_score(y_bin, y_pred))
        if task_spec.metric == "auprc":
            return float(average_precision_score(y_bin, y_pred))
        raise ValueError(f"Unsupported binary metric: {task_spec.metric}")

    # Regression -> Spearman rank correlation
    if np.std(y_true) < 1e-12 or np.std(y_pred) < 1e-12:
        return 0.0
    corr = spearmanr(y_true, y_pred).statistic
    if corr is None or not np.isfinite(corr):
        return 0.0
    return float(corr)


@dataclass
class MatchedRegularizationConfig:
    """Matched-regularization audit config following QBioFusion-QSAR (arXiv:2606.21213)."""

    hidden_dim: int = 128
    track_dim: int = 64
    dropout: float = 0.25
    weight_decay: float = 1e-3
    lr: float = 3e-3
    batch_size: int = 128
    max_epochs: int = 40
    early_stopping_patience: int = 8
    # Classical LightGBM anchor matched parameters
    lgbm_n_estimators: int = 120
    lgbm_learning_rate: float = 0.05
    lgbm_num_leaves: int = 23
    lgbm_min_child_samples: int = 15
    lgbm_subsample: float = 0.8
    lgbm_colsample_bytree: float = 0.7
    lgbm_reg_alpha: float = 0.5
    lgbm_reg_lambda: float = 1.0
    # Loss hyperparameters
    rank_loss_weight: float = 0.5
    qw_reg_weight: float = 0.05
    n_oof_folds: int = 3

    def to_audit_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class MultiTrackBatch:
    """Container for aligned multi-track molecular features."""

    morgan_fp: np.ndarray  # (N, d_morgan)
    rdkit_desc: np.ndarray  # (N, d_rdkit)
    qc_features: np.ndarray  # (N, d_qc)
    qc_mask: np.ndarray  # (N, d_qc), 1=valid, 0=missing/imputed
    qrc_rydberg: np.ndarray  # (N, d_ryd)
    qrc_floquet: np.ndarray  # (N, d_flq)
    mi_hamiltonian: np.ndarray  # (N, d_mi)

    @property
    def n_samples(self) -> int:
        return int(self.morgan_fp.shape[0])

    def subset(self, indices: np.ndarray) -> "MultiTrackBatch":
        return MultiTrackBatch(
            morgan_fp=self.morgan_fp[indices],
            rdkit_desc=self.rdkit_desc[indices],
            qc_features=self.qc_features[indices],
            qc_mask=self.qc_mask[indices],
            qrc_rydberg=self.qrc_rydberg[indices],
            qrc_floquet=self.qrc_floquet[indices],
            mi_hamiltonian=self.mi_hamiltonian[indices],
        )

    def feature_dims(self) -> Dict[str, int]:
        return {
            "morgan_fp": int(self.morgan_fp.shape[1]),
            "rdkit_desc": int(self.rdkit_desc.shape[1]),
            "qc_sqd": int(self.qc_features.shape[1]),
            "qrc_rydberg": int(self.qrc_rydberg.shape[1]),
            "qrc_floquet": int(self.qrc_floquet.shape[1]),
            "mi_hamiltonian": int(self.mi_hamiltonian.shape[1]),
        }


class _TrackPreprocessor:
    """Fit-on-train standardization and mask-safe imputation across all 3 tracks."""

    def __init__(self) -> None:
        self.rdkit_mean: Optional[np.ndarray] = None
        self.rdkit_std: Optional[np.ndarray] = None
        self.qc_mean: Optional[np.ndarray] = None
        self.qc_std: Optional[np.ndarray] = None
        self.ryd_mean: Optional[np.ndarray] = None
        self.ryd_std: Optional[np.ndarray] = None
        self.flq_mean: Optional[np.ndarray] = None
        self.flq_std: Optional[np.ndarray] = None
        self.mi_mean: Optional[np.ndarray] = None
        self.mi_std: Optional[np.ndarray] = None

    @staticmethod
    def _fit_stats(x: np.ndarray, mask: Optional[np.ndarray] = None) -> Tuple[np.ndarray, np.ndarray]:
        x = np.asarray(x, dtype=np.float32)
        if x.shape[1] == 0:
            return np.zeros((0,), dtype=np.float32), np.ones((0,), dtype=np.float32)
        if mask is None:
            valid = np.isfinite(x)
        else:
            valid = (mask > 0.5) & np.isfinite(x)
        mean = np.zeros(x.shape[1], dtype=np.float32)
        std = np.ones(x.shape[1], dtype=np.float32)
        for j in range(x.shape[1]):
            vals = x[valid[:, j], j]
            if vals.size > 0:
                mean[j] = float(np.mean(vals))
                s = float(np.std(vals))
                std[j] = s if s > 1e-6 else 1.0
        return mean, std

    @staticmethod
    def _apply_stats(
        x: np.ndarray,
        mean: np.ndarray,
        std: np.ndarray,
        mask: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        x = np.asarray(x, dtype=np.float32)
        if x.shape[1] == 0:
            return np.zeros((x.shape[0], 0), dtype=np.float32)
        out = np.where(np.isfinite(x), x, mean[None, :])
        out = (out - mean[None, :]) / std[None, :]
        out = np.clip(out, -10.0, 10.0)
        if mask is not None:
            m = (mask > 0.5).astype(np.float32)
            out = out * m
        return out.astype(np.float32)

    def fit(self, batch: MultiTrackBatch, fit_indices: Optional[np.ndarray] = None) -> "_TrackPreprocessor":
        b = batch.subset(fit_indices) if fit_indices is not None else batch
        self.rdkit_mean, self.rdkit_std = self._fit_stats(b.rdkit_desc)
        self.qc_mean, self.qc_std = self._fit_stats(b.qc_features, b.qc_mask)
        self.ryd_mean, self.ryd_std = self._fit_stats(b.qrc_rydberg)
        self.flq_mean, self.flq_std = self._fit_stats(b.qrc_floquet)
        self.mi_mean, self.mi_std = self._fit_stats(b.mi_hamiltonian)
        return self

    def transform(self, batch: MultiTrackBatch) -> MultiTrackBatch:
        if self.rdkit_mean is None:
            raise RuntimeError("Preprocessor must be fitted before transform().")
        morgan = np.nan_to_num(batch.morgan_fp, nan=0.0, posinf=1.0, neginf=0.0).astype(np.float32)
        qc_mask = (np.nan_to_num(batch.qc_mask, nan=0.0) > 0.5).astype(np.float32)
        return MultiTrackBatch(
            morgan_fp=morgan,
            rdkit_desc=self._apply_stats(batch.rdkit_desc, self.rdkit_mean, self.rdkit_std),
            qc_features=self._apply_stats(batch.qc_features, self.qc_mean, self.qc_std, qc_mask),
            qc_mask=qc_mask,
            qrc_rydberg=self._apply_stats(batch.qrc_rydberg, self.ryd_mean, self.ryd_std),
            qrc_floquet=self._apply_stats(batch.qrc_floquet, self.flq_mean, self.flq_std),
            mi_hamiltonian=self._apply_stats(batch.mi_hamiltonian, self.mi_mean, self.mi_std),
        )


def differentiable_rank_loss(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Differentiable rank-aligned loss (soft Spearman correlation + pairwise margin)."""
    n = pred.shape[0]
    if n < 2:
        return pred.sum() * 0.0

    # 1. Centered cosine / Pearson on z-scored values within batch
    p_centered = pred - pred.mean()
    t_centered = target - target.mean()
    p_norm = torch.sqrt((p_centered ** 2).sum() + 1e-8)
    t_norm = torch.sqrt((t_centered ** 2).sum() + 1e-8)
    pearson_loss = 1.0 - (p_centered * t_centered).sum() / (p_norm * t_norm)

    # 2. Pairwise ranking consistency loss (smooth logistic over ordered pairs)
    diff_t = target.unsqueeze(1) - target.unsqueeze(0)
    diff_p = pred.unsqueeze(1) - pred.unsqueeze(0)
    pair_mask = (diff_t.abs() > 1e-4).float()
    pair_count = pair_mask.sum()
    if pair_count > 0:
        sign_t = torch.sign(diff_t)
        pairwise_loss = (F.softplus(-sign_t * diff_p) * pair_mask).sum() / pair_count
    else:
        pairwise_loss = pred.sum() * 0.0

    return 0.5 * pearson_loss + 0.5 * pairwise_loss


class CytoQMTLModel(nn.Module):
    """PyTorch multi-track gated residual multi-task network with QW-MTL weights.

    Combines:
    - Track 1 encoder: morgan_fp + rdkit_desc
    - Track 2 mask-aware encoder: qc_features + qc_mask (gated residual)
    - Track 3 encoder: qrc_rydberg + qrc_floquet + mi_hamiltonian (gated residual)
    - Shared multi-task trunk + 6 task-specific residual heads
    - QW-MTL learnable log_beta parameters: w_t = r_t ** softplus(log_beta_t)
    """

    def __init__(
        self,
        d_morgan: int,
        d_rdkit: int,
        d_qc: int,
        d_ryd: int,
        d_flq: int,
        d_mi: int,
        tasks: Sequence[TaskSpec] = CANONICAL_TASKS,
        hidden_dim: int = 128,
        track_dim: int = 64,
        dropout: float = 0.25,
        enable_track2: bool = True,
        enable_track3: bool = True,
    ) -> None:
        super().__init__()
        self.tasks = tuple(tasks)
        self.num_tasks = len(self.tasks)
        self.d_morgan = int(d_morgan)
        self.d_rdkit = int(d_rdkit)
        self.d_qc = int(d_qc)
        self.d_ryd = int(d_ryd)
        self.d_flq = int(d_flq)
        self.d_mi = int(d_mi)
        self.hidden_dim = int(hidden_dim)
        self.track_dim = int(track_dim)
        self.enable_track2 = bool(enable_track2) and (self.d_qc > 0)
        self.enable_track3 = bool(enable_track3) and ((self.d_ryd + self.d_flq + self.d_mi) > 0)

        # Track 1: Classical encoders (separate Morgan & RDKit projections before fusion)
        self.morgan_enc = nn.Sequential(
            nn.Linear(max(1, self.d_morgan), track_dim),
            nn.LayerNorm(track_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
        )
        self.rdkit_enc = nn.Sequential(
            nn.Linear(max(1, self.d_rdkit), track_dim),
            nn.LayerNorm(track_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
        )
        self.track1_proj = nn.Sequential(
            nn.Linear(track_dim * 2, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
        )

        # Track 2: Mask-aware Quantum Chemistry / SQD encoder (values + mask)
        qc_in = max(1, self.d_qc * 2)
        self.track2_enc = nn.Sequential(
            nn.Linear(qc_in, track_dim),
            nn.LayerNorm(track_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(track_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
        )
        self.track2_gate = nn.Sequential(
            nn.Linear(hidden_dim * 2 + 1, hidden_dim),
            nn.Sigmoid(),
        )

        # Track 3: QRC sub-stream encoders (Rydberg, Floquet, MI Hamiltonian)
        self.ryd_enc = nn.Sequential(
            nn.Linear(max(1, self.d_ryd), track_dim // 2),
            nn.LayerNorm(track_dim // 2),
            nn.SiLU(),
        )
        self.flq_enc = nn.Sequential(
            nn.Linear(max(1, self.d_flq), track_dim // 2),
            nn.LayerNorm(track_dim // 2),
            nn.SiLU(),
        )
        self.mi_enc = nn.Sequential(
            nn.Linear(max(1, self.d_mi), track_dim // 2),
            nn.LayerNorm(track_dim // 2),
            nn.SiLU(),
        )
        qrc_cat_dim = (track_dim // 2) * 3
        self.track3_proj = nn.Sequential(
            nn.Linear(qrc_cat_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
        )
        self.track3_gate = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.Sigmoid(),
        )

        # Shared multi-task trunk
        self.trunk = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
        )

        # Per-task residual heads + learnable residual scales (small init preserves anchor stability)
        self.task_heads = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Linear(hidden_dim + 1, hidden_dim // 2),
                    nn.SiLU(),
                    nn.Dropout(dropout * 0.5),
                    nn.Linear(hidden_dim // 2, 1),
                )
                for _ in range(self.num_tasks)
            ]
        )
        for head in self.task_heads:
            nn.init.normal_(head[-1].weight, mean=0.0, std=0.02)
            nn.init.zeros_(head[-1].bias)
        self.residual_scale = nn.Parameter(torch.full((self.num_tasks,), 0.25))

        # QW-MTL (arXiv:2509.04601) learnable log_beta_t parameters
        self.log_beta = nn.Parameter(torch.zeros(self.num_tasks))

    def compute_qw_weights(self, task_ratios: torch.Tensor) -> torch.Tensor:
        """Compute QW-MTL task weights: w_t = r_t ** softplus(log_beta_t)."""
        ratios = torch.clamp(task_ratios.to(self.log_beta.device, dtype=self.log_beta.dtype), min=1e-6, max=1.0)
        beta = F.softplus(self.log_beta)
        return torch.pow(ratios, beta)

    def encode_tracks(
        self,
        morgan_fp: torch.Tensor,
        rdkit_desc: torch.Tensor,
        qc_features: torch.Tensor,
        qc_mask: torch.Tensor,
        qrc_rydberg: torch.Tensor,
        qrc_floquet: torch.Tensor,
        mi_hamiltonian: torch.Tensor,
    ) -> torch.Tensor:
        """Encode and fuse enabled feature tracks into a shared representation."""
        bsz = morgan_fp.shape[0]
        m_in = morgan_fp if self.d_morgan > 0 else morgan_fp.new_zeros((bsz, 1))
        r_in = rdkit_desc if self.d_rdkit > 0 else rdkit_desc.new_zeros((bsz, 1))
        h1 = self.track1_proj(torch.cat([self.morgan_enc(m_in), self.rdkit_enc(r_in)], dim=-1))

        h = h1

        if self.enable_track2:
            q_val = qc_features * qc_mask
            qc_in = torch.cat([q_val, qc_mask], dim=-1)
            h2 = self.track2_enc(qc_in)
            coverage = qc_mask.mean(dim=-1, keepdim=True)
            has_qc = (qc_mask.sum(dim=-1, keepdim=True) > 0).float()
            g2 = self.track2_gate(torch.cat([h1, h2, coverage], dim=-1)) * has_qc
            h = h + g2 * h2

        if self.enable_track3:
            ryd_in = qrc_rydberg if self.d_ryd > 0 else morgan_fp.new_zeros((bsz, 1))
            flq_in = qrc_floquet if self.d_flq > 0 else morgan_fp.new_zeros((bsz, 1))
            mi_in = mi_hamiltonian if self.d_mi > 0 else morgan_fp.new_zeros((bsz, 1))
            h3_cat = torch.cat([self.ryd_enc(ryd_in), self.flq_enc(flq_in), self.mi_enc(mi_in)], dim=-1)
            h3 = self.track3_proj(h3_cat)
            g3 = self.track3_gate(torch.cat([h1, h3], dim=-1))
            h = h + g3 * h3

        return self.trunk(h) + h1

    def forward(
        self,
        morgan_fp: torch.Tensor,
        rdkit_desc: torch.Tensor,
        qc_features: torch.Tensor,
        qc_mask: torch.Tensor,
        qrc_rydberg: torch.Tensor,
        qrc_floquet: torch.Tensor,
        mi_hamiltonian: torch.Tensor,
        anchor_preds: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Return (B, num_tasks) predictions (logits for binary, standardized values for regression)."""
        h = self.encode_tracks(
            morgan_fp=morgan_fp,
            rdkit_desc=rdkit_desc,
            qc_features=qc_features,
            qc_mask=qc_mask,
            qrc_rydberg=qrc_rydberg,
            qrc_floquet=qrc_floquet,
            mi_hamiltonian=mi_hamiltonian,
        )
        if anchor_preds is None:
            anchor_preds = h.new_zeros((h.shape[0], self.num_tasks))

        outputs: List[torch.Tensor] = []
        for t_idx, head in enumerate(self.task_heads):
            a_t = anchor_preds[:, t_idx : t_idx + 1]
            res_t = head(torch.cat([h, a_t], dim=-1))
            outputs.append(a_t + self.residual_scale[t_idx] * res_t)
        return torch.cat(outputs, dim=-1)

    def compute_qw_mtl_loss(
        self,
        preds: torch.Tensor,
        targets: torch.Tensor,
        target_mask: torch.Tensor,
        task_ratios: Optional[torch.Tensor] = None,
        rank_loss_weight: float = 0.5,
        qw_reg_weight: float = 0.05,
    ) -> Tuple[torch.Tensor, Dict[str, Any]]:
        """Compute masked mixed binary + regression loss weighted by QW-MTL weights."""
        device = preds.device
        mask_bool = target_mask > 0.5

        if task_ratios is None:
            counts = mask_bool.sum(dim=0).float()
            total = counts.sum().clamp(min=1.0)
            task_ratios = counts / total

        weights = self.compute_qw_weights(task_ratios)

        per_task_losses: List[torch.Tensor] = []
        active_indices: List[int] = []
        for t_idx, spec in enumerate(self.tasks):
            m_t = mask_bool[:, t_idx]
            if not torch.any(m_t):
                per_task_losses.append(preds.sum() * 0.0)
                continue
            active_indices.append(t_idx)
            p_t = preds[m_t, t_idx]
            y_t = targets[m_t, t_idx]
            if spec.task_type == "binary":
                loss_t = F.binary_cross_entropy_with_logits(p_t, y_t)
            else:
                smooth = F.smooth_l1_loss(p_t, y_t, beta=0.5)
                rank_l = differentiable_rank_loss(p_t, y_t)
                loss_t = smooth + rank_loss_weight * rank_l
            per_task_losses.append(loss_t)

        if not active_indices:
            zero = preds.sum() * 0.0
            return zero, {"weights": weights.detach().cpu().tolist(), "per_task_losses": [0.0] * self.num_tasks}

        total_loss = preds.sum() * 0.0
        beta = F.softplus(self.log_beta)
        for t_idx in active_indices:
            w_t = weights[t_idx]
            l_t = per_task_losses[t_idx]
            # Regularize w_t against collapsing to 0 while keeping exact w_t = r_t ** softplus(log_beta_t)
            reg_t = qw_reg_weight * (-torch.log(w_t + 1e-6) + 0.01 * (beta[t_idx] ** 2))
            total_loss = total_loss + w_t * l_t + reg_t

        total_loss = total_loss / float(len(active_indices))
        info = {
            "weights": [float(w) for w in weights.detach().cpu().tolist()],
            "beta": [float(b) for b in beta.detach().cpu().tolist()],
            "per_task_losses": [float(l.detach().cpu()) for l in per_task_losses],
        }
        return total_loss, info


class _ClassicalAnchorEnsemble:
    """Per-task LightGBM anchor on Track 1 features (with sklearn Ridge/LogReg fallback)."""

    def __init__(
        self,
        tasks: Sequence[TaskSpec],
        reg_cfg: MatchedRegularizationConfig,
        seed: int = 42,
    ) -> None:
        self.tasks = tuple(tasks)
        self.reg_cfg = reg_cfg
        self.seed = int(seed)
        self.models: List[Any] = [None] * len(self.tasks)
        self.y_mean: np.ndarray = np.zeros(len(self.tasks), dtype=np.float32)
        self.y_std: np.ndarray = np.ones(len(self.tasks), dtype=np.float32)
        self.constant_fallback: List[Optional[float]] = [None] * len(self.tasks)
        self.backend_name: str = "lightgbm" if HAS_LIGHTGBM else "sklearn_fallback"

    @staticmethod
    def _build_track1_matrix(batch: MultiTrackBatch) -> np.ndarray:
        return np.concatenate([batch.morgan_fp, batch.rdkit_desc], axis=1).astype(np.float32)

    def _make_estimator(self, task_spec: TaskSpec, seed_offset: int) -> Any:
        rs = self.seed + seed_offset
        if HAS_LIGHTGBM:
            common = dict(
                n_estimators=self.reg_cfg.lgbm_n_estimators,
                learning_rate=self.reg_cfg.lgbm_learning_rate,
                num_leaves=self.reg_cfg.lgbm_num_leaves,
                min_child_samples=self.reg_cfg.lgbm_min_child_samples,
                subsample=self.reg_cfg.lgbm_subsample,
                subsample_freq=1,
                colsample_bytree=self.reg_cfg.lgbm_colsample_bytree,
                reg_alpha=self.reg_cfg.lgbm_reg_alpha,
                reg_lambda=self.reg_cfg.lgbm_reg_lambda,
                random_state=rs,
                n_jobs=1,
                verbose=-1,
            )
            if task_spec.task_type == "binary":
                return lgb.LGBMClassifier(objective="binary", **common)
            return lgb.LGBMRegressor(objective="regression", **common)

        if task_spec.task_type == "binary":
            return LogisticRegression(C=1.0 / max(1e-3, self.reg_cfg.lgbm_reg_lambda), max_iter=500, random_state=rs)
        return Ridge(alpha=max(1e-2, self.reg_cfg.lgbm_reg_lambda), random_state=rs)

    @staticmethod
    def _predict_anchor_space(model: Any, X: np.ndarray, task_spec: TaskSpec, constant_val: Optional[float]) -> np.ndarray:
        if constant_val is not None:
            return np.full((X.shape[0],), constant_val, dtype=np.float32)
        if task_spec.task_type == "binary":
            probs = model.predict_proba(X)[:, 1]
            probs = np.clip(probs, 1e-4, 1.0 - 1e-4)
            return np.log(probs / (1.0 - probs)).astype(np.float32)
        return np.asarray(model.predict(X), dtype=np.float32)

    def fit_oof_and_full(
        self,
        batch: MultiTrackBatch,
        targets: np.ndarray,
        train_mask: np.ndarray,
    ) -> np.ndarray:
        """Fit per-task OOF anchors for leak-free training and full models for inference."""
        X_full = self._build_track1_matrix(batch)
        n_samples = X_full.shape[0]
        n_tasks = len(self.tasks)
        oof_preds = np.zeros((n_samples, n_tasks), dtype=np.float32)

        for t_idx, spec in enumerate(self.tasks):
            idx = np.where(train_mask[:, t_idx] > 0.5)[0]
            if idx.size < 4:
                self.constant_fallback[t_idx] = 0.0
                continue

            X_t = X_full[idx]
            y_t = targets[idx, t_idx].astype(np.float64)

            if spec.task_type == "binary":
                y_bin = (y_t > 0.5).astype(np.int64)
                uniq = np.unique(y_bin)
                if uniq.size < 2:
                    p = float(uniq[0]) * 0.98 + 0.01
                    self.constant_fallback[t_idx] = float(math.log(p / (1.0 - p)))
                    oof_preds[:, t_idx] = self.constant_fallback[t_idx]
                    continue

                n_splits = min(self.reg_cfg.n_oof_folds, int(np.bincount(y_bin).min()))
                if n_splits >= 2:
                    splitter = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=self.seed + t_idx)
                    oof_t = np.zeros(idx.size, dtype=np.float32)
                    for f_i, (tr_f, va_f) in enumerate(splitter.split(X_t, y_bin)):
                        est = self._make_estimator(spec, t_idx * 100 + f_i)
                        est.fit(X_t[tr_f], y_bin[tr_f])
                        oof_t[va_f] = self._predict_anchor_space(est, X_t[va_f], spec, None)
                    oof_preds[idx, t_idx] = oof_t

                full_est = self._make_estimator(spec, t_idx * 100 + 99)
                full_est.fit(X_t, y_bin)
                self.models[t_idx] = full_est
                non_train = np.setdiff1d(np.arange(n_samples), idx)
                if non_train.size > 0:
                    oof_preds[non_train, t_idx] = self._predict_anchor_space(full_est, X_full[non_train], spec, None)
                if n_splits < 2:
                    oof_preds[idx, t_idx] = self._predict_anchor_space(full_est, X_t, spec, None)
            else:
                mu = float(np.mean(y_t))
                sd = float(np.std(y_t))
                if sd < 1e-6:
                    sd = 1.0
                self.y_mean[t_idx] = mu
                self.y_std[t_idx] = sd
                y_z = (y_t - mu) / sd

                n_splits = min(self.reg_cfg.n_oof_folds, idx.size)
                if n_splits >= 2:
                    splitter = KFold(n_splits=n_splits, shuffle=True, random_state=self.seed + t_idx)
                    oof_t = np.zeros(idx.size, dtype=np.float32)
                    for f_i, (tr_f, va_f) in enumerate(splitter.split(X_t)):
                        est = self._make_estimator(spec, t_idx * 100 + f_i)
                        est.fit(X_t[tr_f], y_z[tr_f])
                        oof_t[va_f] = self._predict_anchor_space(est, X_t[va_f], spec, None)
                    oof_preds[idx, t_idx] = oof_t

                full_est = self._make_estimator(spec, t_idx * 100 + 99)
                full_est.fit(X_t, y_z)
                self.models[t_idx] = full_est
                non_train = np.setdiff1d(np.arange(n_samples), idx)
                if non_train.size > 0:
                    oof_preds[non_train, t_idx] = self._predict_anchor_space(full_est, X_full[non_train], spec, None)
                if n_splits < 2:
                    oof_preds[idx, t_idx] = self._predict_anchor_space(full_est, X_t, spec, None)

        return oof_preds

    def predict_anchor_space(self, batch: MultiTrackBatch) -> np.ndarray:
        """Predict per-task classical anchor logits (binary) or standardized targets (regression)."""
        X_full = self._build_track1_matrix(batch)
        out = np.zeros((X_full.shape[0], len(self.tasks)), dtype=np.float32)
        for t_idx, spec in enumerate(self.tasks):
            out[:, t_idx] = self._predict_anchor_space(
                self.models[t_idx], X_full, spec, self.constant_fallback[t_idx]
            )
        return out

    def predict_natural_space(self, batch: MultiTrackBatch) -> np.ndarray:
        """Predict probabilities (binary) and raw-scale regression outputs."""
        anchor = self.predict_anchor_space(batch)
        out = anchor.copy()
        for t_idx, spec in enumerate(self.tasks):
            if spec.task_type == "binary":
                out[:, t_idx] = 1.0 / (1.0 + np.exp(-np.clip(anchor[:, t_idx], -30.0, 30.0)))
            else:
                out[:, t_idx] = anchor[:, t_idx] * self.y_std[t_idx] + self.y_mean[t_idx]
        return out


class CytoQAnchoredMTL:
    """End-to-end anchored LightGBM + PyTorch QW-MTL predictor across all 5 ablation tiers.

    Tiers:
    - `classical_anchor`: Track 1 single-task LightGBM anchor only (no neural MTL).
    - `classical_qw_mtl`: Track 1 LightGBM anchor + Track 1 PyTorch QW-MTL.
    - `classical_plus_qc_sqd`: Track 1 + Track 2 (QC/SQD) PyTorch QW-MTL.
    - `classical_plus_qrc`: Track 1 + Track 3 (QRC) PyTorch QW-MTL.
    - `cytoq_mtl_full`: Track 1 + Track 2 + Track 3 full CytoQ-MTL.
    """

    VALID_TIERS = (
        "classical_anchor",
        "classical_qw_mtl",
        "classical_plus_qc_sqd",
        "classical_plus_qrc",
        "cytoq_mtl_full",
    )

    def __init__(
        self,
        tier: str = "cytoq_mtl_full",
        tasks: Sequence[TaskSpec] = CANONICAL_TASKS,
        reg_cfg: Optional[MatchedRegularizationConfig] = None,
        seed: int = 42,
        device: Optional[str] = None,
    ) -> None:
        if tier not in self.VALID_TIERS:
            raise ValueError(f"Unknown tier '{tier}'. Expected one of {self.VALID_TIERS}.")
        self.tier = tier
        self.tasks = tuple(tasks)
        self.reg_cfg = reg_cfg or MatchedRegularizationConfig()
        self.seed = int(seed)
        self.device = torch.device(device or "cpu")

        self.preprocessor = _TrackPreprocessor()
        self.anchor = _ClassicalAnchorEnsemble(self.tasks, self.reg_cfg, seed=self.seed)
        self.model: Optional[CytoQMTLModel] = None
        self.training_history: Dict[str, Any] = {}
        self._oof_anchor_cache: Optional[np.ndarray] = None

    def get_anchor_bundle(self) -> Tuple[_TrackPreprocessor, _ClassicalAnchorEnsemble, np.ndarray]:
        """Return fitted preprocessor, classical anchor ensemble, and OOF anchor predictions."""
        if self._oof_anchor_cache is None:
            raise RuntimeError("Anchor bundle is only available after fit().")
        return self.preprocessor, self.anchor, self._oof_anchor_cache

    def _standardize_targets(self, targets: np.ndarray) -> np.ndarray:
        out = np.nan_to_num(targets, nan=0.0).astype(np.float32).copy()
        for t_idx, spec in enumerate(self.tasks):
            if spec.task_type == "binary":
                out[:, t_idx] = (out[:, t_idx] > 0.5).astype(np.float32)
            else:
                out[:, t_idx] = (out[:, t_idx] - self.anchor.y_mean[t_idx]) / self.anchor.y_std[t_idx]
        return out

    def _to_tensors(
        self,
        batch: MultiTrackBatch,
        anchor_preds: np.ndarray,
    ) -> Dict[str, torch.Tensor]:
        return {
            "morgan_fp": torch.from_numpy(batch.morgan_fp).to(self.device),
            "rdkit_desc": torch.from_numpy(batch.rdkit_desc).to(self.device),
            "qc_features": torch.from_numpy(batch.qc_features).to(self.device),
            "qc_mask": torch.from_numpy(batch.qc_mask).to(self.device),
            "qrc_rydberg": torch.from_numpy(batch.qrc_rydberg).to(self.device),
            "qrc_floquet": torch.from_numpy(batch.qrc_floquet).to(self.device),
            "mi_hamiltonian": torch.from_numpy(batch.mi_hamiltonian).to(self.device),
            "anchor_preds": torch.from_numpy(anchor_preds).to(self.device),
        }

    def fit(
        self,
        batch: MultiTrackBatch,
        targets: np.ndarray,
        train_mask: np.ndarray,
        valid_mask: Optional[np.ndarray] = None,
        precomputed_anchor: Optional[Tuple[_TrackPreprocessor, _ClassicalAnchorEnsemble, np.ndarray]] = None,
    ) -> "CytoQAnchoredMTL":
        """Fit classical LightGBM anchor and (for tiers 2..5) PyTorch QW-MTL residual network."""
        set_global_seed(self.seed, include_cuda=(self.device.type == "cuda"))
        train_idx = np.where(train_mask.sum(axis=1) > 0.5)[0]
        if train_idx.size == 0:
            raise ValueError("train_mask contains zero active training samples.")

        if precomputed_anchor is not None:
            self.preprocessor, self.anchor, oof_anchor = precomputed_anchor
            proc_batch = self.preprocessor.transform(batch)
        else:
            self.preprocessor.fit(batch, fit_indices=train_idx)
            proc_batch = self.preprocessor.transform(batch)
            oof_anchor = self.anchor.fit_oof_and_full(proc_batch, targets, train_mask)
        self._oof_anchor_cache = oof_anchor
        if self.tier == "classical_anchor":
            self.training_history = {"tier": self.tier, "epochs_trained": 0, "anchor_backend": self.anchor.backend_name}
            return self

        enable_t2 = self.tier in ("classical_plus_qc_sqd", "cytoq_mtl_full")
        enable_t3 = self.tier in ("classical_plus_qrc", "cytoq_mtl_full")
        dims = proc_batch.feature_dims()

        self.model = CytoQMTLModel(
            d_morgan=dims["morgan_fp"],
            d_rdkit=dims["rdkit_desc"],
            d_qc=dims["qc_sqd"],
            d_ryd=dims["qrc_rydberg"],
            d_flq=dims["qrc_floquet"],
            d_mi=dims["mi_hamiltonian"],
            tasks=self.tasks,
            hidden_dim=self.reg_cfg.hidden_dim,
            track_dim=self.reg_cfg.track_dim,
            dropout=self.reg_cfg.dropout,
            enable_track2=enable_t2,
            enable_track3=enable_t3,
        ).to(self.device)

        y_std = self._standardize_targets(targets)
        task_counts = (train_mask > 0.5).sum(axis=0).astype(np.float32)
        task_ratios_np = task_counts / max(1.0, float(task_counts.sum()))
        task_ratios = torch.from_numpy(task_ratios_np).to(self.device)

        tr_batch = proc_batch.subset(train_idx)
        tr_tensors = self._to_tensors(tr_batch, oof_anchor[train_idx])
        tr_y = torch.from_numpy(y_std[train_idx]).to(self.device)
        tr_m = torch.from_numpy(train_mask[train_idx].astype(np.float32)).to(self.device)

        has_valid = valid_mask is not None and bool(np.any(valid_mask > 0.5))
        if has_valid:
            assert valid_mask is not None
            val_idx = np.where(valid_mask.sum(axis=1) > 0.5)[0]
            val_batch = proc_batch.subset(val_idx)
            val_tensors = self._to_tensors(val_batch, self.anchor.predict_anchor_space(val_batch))
            val_y_raw = targets[val_idx]
            val_m_bool = valid_mask[val_idx] > 0.5

        optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=self.reg_cfg.lr,
            weight_decay=self.reg_cfg.weight_decay,
            foreach=(self.device.type == "cuda"),
        )

        best_score = -float("inf")
        best_state: Optional[Dict[str, torch.Tensor]] = None
        stale_epochs = 0
        rng = np.random.default_rng(self.seed)
        n_tr = train_idx.size
        batch_size = min(self.reg_cfg.batch_size, n_tr)
        last_info: Dict[str, Any] = {}
        epochs_trained = 0

        prev_threads = torch.get_num_threads()
        if self.device.type == "cpu" and prev_threads > 2:
            torch.set_num_threads(1)

        try:
            for epoch in range(1, self.reg_cfg.max_epochs + 1):
                epochs_trained = epoch
                self.model.train()
                perm = rng.permutation(n_tr)
                for start in range(0, n_tr, batch_size):
                    b_idx = torch.from_numpy(perm[start : start + batch_size]).long()
                    optimizer.zero_grad()
                    preds = self.model(
                        morgan_fp=tr_tensors["morgan_fp"][b_idx],
                        rdkit_desc=tr_tensors["rdkit_desc"][b_idx],
                        qc_features=tr_tensors["qc_features"][b_idx],
                        qc_mask=tr_tensors["qc_mask"][b_idx],
                        qrc_rydberg=tr_tensors["qrc_rydberg"][b_idx],
                        qrc_floquet=tr_tensors["qrc_floquet"][b_idx],
                        mi_hamiltonian=tr_tensors["mi_hamiltonian"][b_idx],
                        anchor_preds=tr_tensors["anchor_preds"][b_idx],
                    )
                    loss, last_info = self.model.compute_qw_mtl_loss(
                        preds=preds,
                        targets=tr_y[b_idx],
                        target_mask=tr_m[b_idx],
                        task_ratios=task_ratios,
                        rank_loss_weight=self.reg_cfg.rank_loss_weight,
                        qw_reg_weight=self.reg_cfg.qw_reg_weight,
                    )
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=2.0)
                    optimizer.step()

                if has_valid:
                    self.model.eval()
                    with torch.no_grad():
                        val_out = self.model(**val_tensors).cpu().numpy()
                    val_nat = self._to_natural_space(val_out)
                    scores: List[float] = []
                    for t_idx, spec in enumerate(self.tasks):
                        m_t = val_m_bool[:, t_idx]
                        if np.sum(m_t) >= 3:
                            s_t = compute_task_metric(val_y_raw[m_t, t_idx], val_nat[m_t, t_idx], spec)
                            if np.isfinite(s_t):
                                scores.append(s_t)
                    macro_val = float(np.mean(scores)) if scores else -float("inf")
                    if macro_val > best_score + 1e-5:
                        best_score = macro_val
                        best_state = {k: v.detach().cpu().clone() for k, v in self.model.state_dict().items()}
                        stale_epochs = 0
                    else:
                        stale_epochs += 1
                        if stale_epochs >= self.reg_cfg.early_stopping_patience:
                            break
        finally:
            if self.device.type == "cpu" and prev_threads > 2:
                torch.set_num_threads(prev_threads)

        if best_state is not None:
            self.model.load_state_dict(best_state)

        self.training_history = {
            "tier": self.tier,
            "epochs_trained": epochs_trained,
            "best_valid_macro": float(best_score) if np.isfinite(best_score) else None,
            "anchor_backend": self.anchor.backend_name,
            "qw_mtl": last_info,
        }
        return self

    def _to_natural_space(self, raw_preds: np.ndarray) -> np.ndarray:
        out = raw_preds.copy()
        for t_idx, spec in enumerate(self.tasks):
            if spec.task_type == "binary":
                out[:, t_idx] = 1.0 / (1.0 + np.exp(-np.clip(raw_preds[:, t_idx], -30.0, 30.0)))
            else:
                out[:, t_idx] = raw_preds[:, t_idx] * self.anchor.y_std[t_idx] + self.anchor.y_mean[t_idx]
        return out

    def predict(self, batch: MultiTrackBatch) -> np.ndarray:
        """Predict probabilities (binary) and natural-scale values (regression) for all 6 tasks."""
        proc_batch = self.preprocessor.transform(batch)
        if self.tier == "classical_anchor" or self.model is None:
            return self.anchor.predict_natural_space(proc_batch)

        anchor_preds = self.anchor.predict_anchor_space(proc_batch)
        tensors = self._to_tensors(proc_batch, anchor_preds)
        self.model.eval()
        with torch.no_grad():
            raw_out = self.model(**tensors).cpu().numpy()
        return self._to_natural_space(raw_out)
