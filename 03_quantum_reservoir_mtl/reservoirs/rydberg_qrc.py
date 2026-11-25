"""Neutral-atom Rydberg Quantum Reservoir Computing (QRC) encoder.

Implements the QuEra + Merck neutral-atom Rydberg QRC protocol
(arXiv:2412.06758):
- 1D atomic chain with lattice spacing a = 10.0 um
- Global Rabi drive Omega = 2 * pi rad/us
- Global detuning Delta_l = 6.0 rad/us
- Evolution duration T = 4.3 us
- Rb-87 van der Waals C6 = 2 * pi * 862690.0 rad/us * um^6
  (nearest-neighbor V_nn = C6 / 10^6 ~= 5.42044 rad/us)
- SHAP / LightGBM TreeSHAP / MI / variance top-K feature selection
  with leakage-free train-only scaling into local detuning modulation f_j in [-1, 1]
- Backend support: "auto" | "numpy" | "bloqade"
- Readout of <Z_i> and <Z_i Z_j> (all i and pairs i < j)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal, Optional, Sequence
import importlib.util

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import expm_multiply


BackendType = Literal["auto", "numpy", "bloqade"]
ScalingType = Literal["tanh", "minmax_clip"]


def _is_package_available(name: str) -> bool:
    return importlib.util.find_spec(name) is not None


_SHAP_CHECKED = False
_SHAP_MODULE = None


def _get_shap_module():
    global _SHAP_CHECKED, _SHAP_MODULE
    if not _SHAP_CHECKED:
        _SHAP_CHECKED = True
        if _is_package_available("shap"):
            try:
                import shap as _shap

                _SHAP_MODULE = _shap
            except Exception:
                _SHAP_MODULE = None
    return _SHAP_MODULE


def check_probability_conservation(
    statevector: np.ndarray,
    atol: float = 1e-9,
) -> tuple[bool, float]:
    """Return (is_conserved, max_abs_deviation_from_one) for 1D or 2D statevectors."""
    psi = np.asarray(statevector)
    if psi.ndim == 1:
        norms = np.array([float(np.real(np.vdot(psi, psi)))])
    elif psi.ndim == 2:
        norms = np.sum(np.abs(psi) ** 2, axis=1)
    else:
        raise ValueError(f"Expected 1D or 2D statevector array, got shape {psi.shape}")
    max_dev = float(np.max(np.abs(norms - 1.0)))
    return bool(max_dev <= atol), max_dev


def select_top_k_features(
    X: np.ndarray,
    y: Optional[np.ndarray] = None,
    k: int = 10,
    feature_names: Optional[Sequence[str]] = None,
    random_state: int = 42,
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Select top-K features using SHAP, LightGBM TreeSHAP, MI, or variance.

    Priority when y is provided:
      1. `shap` TreeExplainer on LightGBM (when `shap` and `lightgbm` are installed)
      2. `lightgbm` exact TreeSHAP via `predict(..., pred_contrib=True)`
      3. `sklearn.feature_selection` mutual information
    When y is None:
      Ranks non-constant features by variance after dropping zero-variance columns.

    Returns:
      selected_indices: 1D int64 array of length min(k, n_features)
      scores: 1D float64 importance scores for all features
      selected_names: list of feature names for selected_indices
    """
    X_arr = np.asarray(X, dtype=np.float64)
    if X_arr.ndim != 2:
        raise ValueError(f"X must be 2D, got shape {X_arr.shape}")
    n_samples, n_features = X_arr.shape
    k_eff = min(int(k), n_features)
    if k_eff <= 0:
        raise ValueError(f"k must be positive, got {k}")

    names = (
        [str(n) for n in feature_names]
        if feature_names is not None
        else [f"f_{i}" for i in range(n_features)]
    )
    if len(names) != n_features:
        raise ValueError(
            f"feature_names length ({len(names)}) != X.shape[1] ({n_features})"
        )

    # Sanitize non-finite entries for ranking only
    X_clean = np.where(np.isfinite(X_arr), X_arr, 0.0)
    variances = np.var(X_clean, axis=0)

    scores: Optional[np.ndarray] = None

    if y is not None:
        y_arr = np.asarray(y)
        if y_arr.ndim > 1:
            # Multi-task labels: average normalized importance across tasks or use first finite
            y_arr = y_arr[:, 0]
        valid_mask = np.isfinite(y_arr)
        X_fit = X_clean[valid_mask]
        y_fit = y_arr[valid_mask]

        if len(y_fit) >= 8 and np.unique(y_fit).size >= 2:
            unique_vals = np.unique(y_fit)
            is_binary = (
                unique_vals.size == 2
                and np.all(np.isin(unique_vals, [0, 1, 0.0, 1.0]))
            )

            # 1. Try lightgbm + shap or lightgbm pred_contrib=True (exact TreeSHAP)
            if _is_package_available("lightgbm"):
                try:
                    import lightgbm as lgb

                    common_kw = dict(
                        n_estimators=60,
                        max_depth=4,
                        num_leaves=15,
                        min_child_samples=max(2, min(20, len(X_fit) // 5)),
                        learning_rate=0.08,
                        subsample=0.85,
                        colsample_bytree=0.8,
                        random_state=random_state,
                        n_jobs=1,
                        verbose=-1,
                    )
                    if is_binary:
                        model = lgb.LGBMClassifier(**common_kw)
                        model.fit(X_fit, y_fit.astype(np.int64))
                    else:
                        model = lgb.LGBMRegressor(**common_kw)
                        model.fit(X_fit, y_fit.astype(np.float64))

                    sub_n = min(len(X_fit), 256)
                    X_sub = X_fit[:sub_n]

                    shap_mod = _get_shap_module()
                    if shap_mod is not None:
                        try:
                            explainer = shap_mod.TreeExplainer(model)
                            shap_vals = explainer.shap_values(X_sub)
                            if isinstance(shap_vals, list):
                                shap_vals = shap_vals[-1]
                            scores = np.mean(np.abs(shap_vals), axis=0)
                        except Exception:
                            scores = None

                    if scores is None:
                        # LightGBM native exact TreeSHAP: last column is bias
                        contrib = np.asarray(model.predict(X_sub, pred_contrib=True))
                        if contrib.ndim == 3:
                            contrib = contrib[:, -1, :]
                        scores = np.mean(np.abs(contrib[:, :n_features]), axis=0)
                except Exception:
                    scores = None

            # 2. Fallback to sklearn mutual information
            if scores is None:
                try:
                    from sklearn.feature_selection import (
                        mutual_info_classif,
                        mutual_info_regression,
                    )

                    if is_binary:
                        scores = mutual_info_classif(
                            X_fit, y_fit.astype(np.int64), random_state=random_state
                        )
                    else:
                        scores = mutual_info_regression(
                            X_fit, y_fit.astype(np.float64), random_state=random_state
                        )
                except Exception:
                    scores = None

    if scores is None or np.all(scores <= 0.0):
        # Unsupervised / degenerate fallback: variance with deterministic tie-breaking
        scores = variances.copy()

    # Deterministic tie-breaking: primary by descending score, secondary by descending variance,
    # tertiary by ascending feature index
    order = sorted(
        range(n_features),
        key=lambda idx: (-float(scores[idx]), -float(variances[idx]), idx),
    )
    selected_indices = np.asarray(order[:k_eff], dtype=np.int64)
    selected_names = [names[i] for i in selected_indices]
    return selected_indices, np.asarray(scores, dtype=np.float64), selected_names


@dataclass
class RydbergQRCEncoder:
    """Neutral-atom Rydberg QRC feature extractor (arXiv:2412.06758).

    Parameters match the QuEra + Merck neutral-atom reservoir specification:
    - spacing_um = 10.0 um
    - omega = 2 * pi rad/us
    - delta_global = 6.0 rad/us
    - evolution_time_us = 4.3 us
    - c6 = 2 * pi * 862690.0 rad/us * um^6
    """

    n_qubits: int = 10
    spacing_um: float = 10.0
    omega: float = float(2.0 * np.pi)
    delta_global: float = 6.0
    local_detuning_scale: float = 6.0
    evolution_time_us: float = 4.3
    c6: float = float(2.0 * np.pi * 862690.0)
    backend: BackendType = "auto"
    scaling: ScalingType = "tanh"
    tanh_divisor: float = 2.0
    random_state: int = 42
    bloqade_shots: int = 1000

    # Fitted state
    selected_indices_: Optional[np.ndarray] = field(default=None, init=False, repr=False)
    selected_input_names_: Optional[list[str]] = field(default=None, init=False, repr=False)
    importance_scores_: Optional[np.ndarray] = field(default=None, init=False, repr=False)
    impute_medians_: Optional[np.ndarray] = field(default=None, init=False, repr=False)
    feature_mean_: Optional[np.ndarray] = field(default=None, init=False, repr=False)
    feature_scale_: Optional[np.ndarray] = field(default=None, init=False, repr=False)
    feature_min_: Optional[np.ndarray] = field(default=None, init=False, repr=False)
    feature_max_: Optional[np.ndarray] = field(default=None, init=False, repr=False)
    last_statevectors_: Optional[np.ndarray] = field(default=None, init=False, repr=False)
    resolved_backend_: Optional[str] = field(default=None, init=False, repr=False)

    # Cached simulator structures
    _sim_n_qubits: int = field(default=-1, init=False, repr=False)
    _H_base_csr: Optional[sp.csr_matrix] = field(default=None, init=False, repr=False)
    _diag_positions: Optional[np.ndarray] = field(default=None, init=False, repr=False)
    _base_diag: Optional[np.ndarray] = field(default=None, init=False, repr=False)
    _n_occ_bits: Optional[np.ndarray] = field(default=None, init=False, repr=False)
    _z_signs: Optional[np.ndarray] = field(default=None, init=False, repr=False)
    _zz_pairs: Optional[list[tuple[int, int]]] = field(default=None, init=False, repr=False)
    _zz_signs: Optional[np.ndarray] = field(default=None, init=False, repr=False)

    def __post_init__(self) -> None:
        if not (2 <= self.n_qubits <= 18):
            raise ValueError(f"n_qubits must be in [2, 18], got {self.n_qubits}")
        if self.backend not in ("auto", "numpy", "bloqade"):
            raise ValueError(f"Unknown backend: {self.backend}")
        if self.scaling not in ("tanh", "minmax_clip"):
            raise ValueError(f"Unknown scaling: {self.scaling}")

    @property
    def nearest_neighbor_interaction(self) -> float:
        """V_nn = C6 / a^6 in rad/us (~5.42044 for Rb-87 at 10 um)."""
        return float(self.c6 / (self.spacing_um ** 6))

    @property
    def output_dim(self) -> int:
        return self.n_qubits + (self.n_qubits * (self.n_qubits - 1)) // 2

    @property
    def feature_names_out_(self) -> list[str]:
        names = [f"ryd_Z_{i}" for i in range(self.n_qubits)]
        for i in range(self.n_qubits):
            for j in range(i + 1, self.n_qubits):
                names.append(f"ryd_ZZ_{i}_{j}")
        return names

    def _resolve_backend(self) -> str:
        has_bloqade = _is_package_available("bloqade")
        if self.backend == "bloqade":
            if not has_bloqade:
                raise ImportError(
                    "backend='bloqade' requested, but 'bloqade' (bloqade-analog) is not installed."
                )
            return "bloqade"
        if self.backend == "auto" and has_bloqade:
            return "bloqade"
        return "numpy"

    def fit(
        self,
        X: np.ndarray,
        y: Optional[np.ndarray] = None,
        feature_names: Optional[Sequence[str]] = None,
    ) -> "RydbergQRCEncoder":
        """Fit top-K feature selection and train-only normalization parameters."""
        X_arr = np.asarray(X, dtype=np.float64)
        if X_arr.ndim != 2:
            raise ValueError(f"X must be 2D, got {X_arr.shape}")

        # Train-only imputation medians
        medians = np.nanmedian(np.where(np.isfinite(X_arr), X_arr, np.nan), axis=0)
        medians = np.where(np.isfinite(medians), medians, 0.0)
        X_imp = np.where(np.isfinite(X_arr), X_arr, medians)

        selected_idx, scores, selected_names = select_top_k_features(
            X_imp,
            y=y,
            k=self.n_qubits,
            feature_names=feature_names,
            random_state=self.random_state,
        )

        X_sel = X_imp[:, selected_idx]
        mean = np.mean(X_sel, axis=0)
        std = np.std(X_sel, axis=0)
        std = np.where(std > 1e-8, std, 1.0)

        f_min = np.min(X_sel, axis=0)
        f_max = np.max(X_sel, axis=0)

        self.selected_indices_ = selected_idx
        self.selected_input_names_ = selected_names
        self.importance_scores_ = scores
        self.impute_medians_ = medians
        self.feature_mean_ = mean
        self.feature_scale_ = std
        self.feature_min_ = f_min
        self.feature_max_ = f_max
        self.resolved_backend_ = self._resolve_backend()
        return self

    def encode_detuning_modulation(self, X: np.ndarray) -> np.ndarray:
        """Transform raw feature matrix X into local detuning modulations f in [-1, 1]."""
        if self.selected_indices_ is None or self.impute_medians_ is None:
            raise RuntimeError("RydbergQRCEncoder must be fitted before transform().")

        X_arr = np.asarray(X, dtype=np.float64)
        if X_arr.ndim != 2:
            raise ValueError(f"X must be 2D, got {X_arr.shape}")
        if X_arr.shape[1] != len(self.impute_medians_):
            raise ValueError(
                f"Expected {len(self.impute_medians_)} input features, got {X_arr.shape[1]}"
            )

        X_imp = np.where(np.isfinite(X_arr), X_arr, self.impute_medians_)
        X_sel = X_imp[:, self.selected_indices_]

        if self.scaling == "tanh":
            z = (X_sel - self.feature_mean_) / self.feature_scale_
            f = np.tanh(z / self.tanh_divisor)
        else:
            span = np.where((self.feature_max_ - self.feature_min_) > 1e-8, self.feature_max_ - self.feature_min_, 1.0)
            f = 2.0 * (X_sel - self.feature_min_) / span - 1.0
            f = np.clip(f, -1.0, 1.0)

        # Pad if input feature count < n_qubits
        if f.shape[1] < self.n_qubits:
            pad = np.zeros((f.shape[0], self.n_qubits - f.shape[1]), dtype=np.float64)
            f = np.hstack([f, pad])
        return np.clip(f, -1.0, 1.0)

    def _ensure_numpy_operators(self) -> None:
        n = self.n_qubits
        if self._sim_n_qubits == n and self._H_base_csr is not None:
            return
        if n > 14:
            raise MemoryError(
                f"Exact NumPy statevector simulation for {n} qubits requires 2^{n} amplitudes; use <= 14 qubits or Bloqade backend."
            )

        dim = 1 << n
        states = np.arange(dim, dtype=np.int64)

        # Occupation bits n_i in {0, 1} and Z_i = 1 - 2*n_i in {+1, -1}
        n_occ = np.empty((n, dim), dtype=np.float64)
        z_signs = np.empty((n, dim), dtype=np.float64)
        for q in range(n):
            occ = ((states >> q) & 1).astype(np.float64)
            n_occ[q] = occ
            z_signs[q] = 1.0 - 2.0 * occ

        # Precompute ZZ pair signs for i < j
        pairs: list[tuple[int, int]] = []
        zz_list: list[np.ndarray] = []
        for i in range(n):
            for j in range(i + 1, n):
                pairs.append((i, j))
                zz_list.append(z_signs[i] * z_signs[j])
        zz_signs = np.vstack(zz_list) if zz_list else np.empty((0, dim), dtype=np.float64)

        # Long-range van der Waals diagonal sum_{i<j} (C6 / r_ij^6) n_i n_j
        vdw_diag = np.zeros(dim, dtype=np.float64)
        for i in range(n):
            for j in range(i + 1, n):
                dist = abs(j - i) * self.spacing_um
                v_ij = self.c6 / (dist ** 6)
                vdw_diag += v_ij * n_occ[i] * n_occ[j]

        # Global detuning term -Delta_l * sum_i n_i
        base_diag = vdw_diag - self.delta_global * np.sum(n_occ, axis=0)

        # Off-diagonal Rabi drive (Omega / 2) * sum_i X_i + explicit diagonal slot
        row_parts = [states]
        col_parts = [states]
        data_parts = [base_diag.astype(np.complex128)]

        half_omega = 0.5 * self.omega
        for q in range(n):
            row_parts.append(states)
            col_parts.append(states ^ (1 << q))
            data_parts.append(np.full(dim, half_omega, dtype=np.complex128))

        rows = np.concatenate(row_parts)
        cols = np.concatenate(col_parts)
        data = np.concatenate(data_parts)

        H_csr = sp.csr_matrix((data, (rows, cols)), shape=(dim, dim), dtype=np.complex128)
        H_csr.sum_duplicates()
        H_csr.sort_indices()

        # Find CSR positions of diagonal entries (row == col) for O(dim) in-place update
        diag_pos = np.empty(dim, dtype=np.int64)
        indptr = H_csr.indptr
        indices = H_csr.indices
        for r in range(dim):
            start, end = indptr[r], indptr[r + 1]
            row_cols = indices[start:end]
            pos = start + int(np.searchsorted(row_cols, r))
            diag_pos[r] = pos

        self._sim_n_qubits = n
        self._H_base_csr = H_csr
        self._diag_positions = diag_pos
        self._base_diag = base_diag
        self._n_occ_bits = n_occ
        self._z_signs = z_signs
        self._zz_pairs = pairs
        self._zz_signs = zz_signs

    def _transform_numpy(self, f_mod: np.ndarray) -> np.ndarray:
        self._ensure_numpy_operators()
        assert self._H_base_csr is not None
        assert self._diag_positions is not None
        assert self._base_diag is not None
        assert self._n_occ_bits is not None
        assert self._z_signs is not None
        assert self._zz_signs is not None

        n_samples = f_mod.shape[0]
        dim = 1 << self.n_qubits
        psi0 = np.zeros(dim, dtype=np.complex128)
        psi0[0] = 1.0  # |g...g> = |0...0>

        out = np.empty((n_samples, self.output_dim), dtype=np.float32)
        statevectors = np.empty((n_samples, dim), dtype=np.complex128)

        H_work = self._H_base_csr.copy()
        diag_pos = self._diag_positions
        base_diag = self._base_diag
        n_occ = self._n_occ_bits
        z_signs = self._z_signs
        zz_signs = self._zz_signs
        n = self.n_qubits

        for idx in range(n_samples):
            # H_det_local = -sum_j (local_detuning_scale * f_j) * n_j
            local_shifts = -(self.local_detuning_scale * f_mod[idx]) @ n_occ
            H_work.data[diag_pos] = (base_diag + local_shifts).astype(np.complex128)

            psi_t = expm_multiply(-1j * self.evolution_time_us * H_work, psi0)
            # Guard against tiny numerical drift while preserving exact check
            probs = np.real(psi_t * np.conj(psi_t))
            probs_sum = float(np.sum(probs))
            if abs(probs_sum - 1.0) > 1e-6:
                raise FloatingPointError(
                    f"Rydberg statevector norm drifted to {probs_sum:.12f}"
                )
            statevectors[idx] = psi_t

            z_exp = z_signs @ probs
            zz_exp = zz_signs @ probs
            out[idx, :n] = np.clip(z_exp, -1.0, 1.0).astype(np.float32)
            out[idx, n:] = np.clip(zz_exp, -1.0, 1.0).astype(np.float32)

        self.last_statevectors_ = statevectors
        return out

    def _transform_bloqade(self, f_mod: np.ndarray) -> np.ndarray:
        """Run 1D Rydberg chain using bloqade.analog when installed."""
        from bloqade.analog import var
        from bloqade.analog.atom_arrangement import Chain

        n = self.n_qubits
        n_samples = f_mod.shape[0]
        out = np.empty((n_samples, self.output_dim), dtype=np.float32)

        geometry = Chain(n, lattice_spacing=self.spacing_um)
        t_dur = self.evolution_time_us

        for idx in range(n_samples):
            weights = [float(f_mod[idx, j]) for j in range(n)]
            program = (
                geometry.rydberg.rabi.amplitude.uniform.constant(
                    duration=t_dur, value=self.omega
                )
                .detuning.uniform.constant(duration=t_dur, value=self.delta_global)
                .location(weights)
                .constant(duration=t_dur, value=self.local_detuning_scale)
            )
            result = program.bloqade.python().run(shots=self.bloqade_shots)
            counts = result.report().counts()[0]
            total = sum(counts.values())
            probs_z = np.zeros(n, dtype=np.float64)
            probs_zz = np.zeros((n * (n - 1)) // 2, dtype=np.float64)

            for bitstring, cnt in counts.items():
                w = cnt / float(total)
                # Bloqade bitstrings: '0' = ground, '1' = rydberg
                spins = [1.0 if ch == "0" else -1.0 for ch in bitstring]
                for i in range(n):
                    probs_z[i] += w * spins[i]
                p_idx = 0
                for i in range(n):
                    for j in range(i + 1, n):
                        probs_zz[p_idx] += w * spins[i] * spins[j]
                        p_idx += 1

            out[idx, :n] = np.clip(probs_z, -1.0, 1.0).astype(np.float32)
            out[idx, n:] = np.clip(probs_zz, -1.0, 1.0).astype(np.float32)

        return out

    def transform(self, X: np.ndarray) -> np.ndarray:
        """Extract Rydberg QRC expectation values <Z_i>, <Z_i Z_j> as float32 (N, D_ryd)."""
        f_mod = self.encode_detuning_modulation(X)
        backend = self.resolved_backend_ or self._resolve_backend()
        if backend == "bloqade":
            return self._transform_bloqade(f_mod)
        return self._transform_numpy(f_mod)

    def fit_transform(
        self,
        X: np.ndarray,
        y: Optional[np.ndarray] = None,
        feature_names: Optional[Sequence[str]] = None,
    ) -> np.ndarray:
        return self.fit(X, y=y, feature_names=feature_names).transform(X)
