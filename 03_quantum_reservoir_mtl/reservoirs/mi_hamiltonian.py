"""Mutual-information-guided Ising/Hamiltonian observable extractor.

Implements MI-guided compact Hamiltonian feature extraction (arXiv:2603.03109):
- Fits on training Morgan/RDKit features (and optional training labels y;
  unsupervised mRMR entropy/variance-redundancy fallback if y is None)
- Selects top informative, low-redundancy spin sites via greedy mRMR
- Constructs compact 2-body (Z_a Z_b) and 3-body (Z_a Z_b Z_c) Ising
  interaction terms guided by empirical/target mutual information
- Evolves a transverse-field 2/3-body Ising Hamiltonian using exact sparse
  statevector propagation and extracts bounded expectation values in [-1, 1]:
  optional 1-body <Z_a>, compact 2-body <Z_a Z_b>, compact 3-body <Z_a Z_b Z_c>
"""

from __future__ import annotations

from dataclasses import dataclass, field
from itertools import combinations
from typing import Optional, Sequence

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import expm_multiply
from sklearn.feature_selection import mutual_info_classif, mutual_info_regression

from .rydberg_qrc import check_probability_conservation


def _safe_abs_corr(a: np.ndarray, b: np.ndarray) -> float:
    a_c = a - np.mean(a)
    b_c = b - np.mean(b)
    denom = float(np.sqrt(np.sum(a_c * a_c) * np.sum(b_c * b_c)))
    if denom <= 1e-12:
        return 0.0
    return float(abs(np.dot(a_c, b_c) / denom))


def _safe_signed_corr(a: np.ndarray, b: np.ndarray) -> float:
    a_c = a - np.mean(a)
    b_c = b - np.mean(b)
    denom = float(np.sqrt(np.sum(a_c * a_c) * np.sum(b_c * b_c)))
    if denom <= 1e-12:
        return 0.0
    return float(np.dot(a_c, b_c) / denom)


def _binary_entropy(x: np.ndarray) -> float:
    p = float(np.mean(x))
    p = min(max(p, 1e-9), 1.0 - 1e-9)
    return float(-p * np.log2(p) - (1.0 - p) * np.log2(1.0 - p))


@dataclass
class MIHamiltonianEncoder:
    """MI-guided compact 2-body & 3-body Ising Hamiltonian observable extractor."""

    n_sites: int = 8
    n_2body: int = 20
    n_3body: int = 16
    include_1body: bool = True
    transverse_field: float = 1.25
    evolution_time: float = 2.0
    coupling_scale_2body: float = 0.75
    coupling_scale_3body: float = 0.50
    redundancy_weight: float = 0.35
    candidate_pool: int = 256
    random_state: int = 42

    # Fitted state
    selected_indices_: Optional[np.ndarray] = field(default=None, init=False, repr=False)
    selected_input_names_: Optional[list[str]] = field(default=None, init=False, repr=False)
    is_binary_site_: Optional[np.ndarray] = field(default=None, init=False, repr=False)
    impute_medians_: Optional[np.ndarray] = field(default=None, init=False, repr=False)
    site_mean_: Optional[np.ndarray] = field(default=None, init=False, repr=False)
    site_scale_: Optional[np.ndarray] = field(default=None, init=False, repr=False)
    pairs_2body_: Optional[list[tuple[int, int]]] = field(default=None, init=False, repr=False)
    couplings_2body_: Optional[np.ndarray] = field(default=None, init=False, repr=False)
    triples_3body_: Optional[list[tuple[int, int, int]]] = field(default=None, init=False, repr=False)
    couplings_3body_: Optional[np.ndarray] = field(default=None, init=False, repr=False)
    last_statevectors_: Optional[np.ndarray] = field(default=None, init=False, repr=False)

    # Cached Hamiltonian structures
    _cached_key: Optional[tuple[int, int, int]] = field(default=None, init=False, repr=False)
    _H_base_csr: Optional[sp.csr_matrix] = field(default=None, init=False, repr=False)
    _diag_positions: Optional[np.ndarray] = field(default=None, init=False, repr=False)
    _base_diag: Optional[np.ndarray] = field(default=None, init=False, repr=False)
    _z_signs: Optional[np.ndarray] = field(default=None, init=False, repr=False)
    _zz_signs: Optional[np.ndarray] = field(default=None, init=False, repr=False)
    _zzz_signs: Optional[np.ndarray] = field(default=None, init=False, repr=False)

    def __post_init__(self) -> None:
        if not (3 <= self.n_sites <= 12):
            raise ValueError(f"n_sites must be in [3, 12], got {self.n_sites}")
        if self.n_2body < 0 or self.n_3body < 0:
            raise ValueError("n_2body and n_3body must be non-negative")

    @property
    def effective_n_sites(self) -> int:
        if self.selected_indices_ is not None:
            return int(len(self.selected_indices_))
        return self.n_sites

    @property
    def output_dim(self) -> int:
        n1 = self.effective_n_sites if self.include_1body else 0
        n2 = len(self.pairs_2body_) if self.pairs_2body_ is not None else min(
            self.n_2body, (self.n_sites * (self.n_sites - 1)) // 2
        )
        n3 = len(self.triples_3body_) if self.triples_3body_ is not None else min(
            self.n_3body,
            (self.n_sites * (self.n_sites - 1) * (self.n_sites - 2)) // 6,
        )
        return n1 + n2 + n3

    @property
    def feature_names_out_(self) -> list[str]:
        n_eff = self.effective_n_sites
        names: list[str] = []
        if self.include_1body:
            names.extend([f"mi_Z_{a}" for a in range(n_eff)])
        pairs = self.pairs_2body_ if self.pairs_2body_ is not None else list(
            combinations(range(n_eff), 2)
        )[: self.n_2body]
        triples = self.triples_3body_ if self.triples_3body_ is not None else list(
            combinations(range(n_eff), 3)
        )[: self.n_3body]
        for a, b in pairs:
            names.append(f"mi_ZZ_{a}_{b}")
        for a, b, c in triples:
            names.append(f"mi_ZZZ_{a}_{b}_{c}")
        return names

    def _compute_relevance_scores(
        self, X_imp: np.ndarray, y: Optional[np.ndarray]
    ) -> np.ndarray:
        n_samples, n_features = X_imp.shape
        variances = np.var(X_imp, axis=0)
        non_const = np.where(variances > 1e-12)[0]
        if len(non_const) == 0:
            return np.ones(n_features, dtype=np.float64)

        # Prefilter top candidate pool by variance/corr for speed on wide matrices
        if len(non_const) > self.candidate_pool:
            if y is not None:
                y_1d = y[:, 0] if np.asarray(y).ndim > 1 else np.asarray(y)
                mask = np.isfinite(y_1d)
                if np.sum(mask) >= 4:
                    y_sub = y_1d[mask]
                    corrs = np.array(
                        [_safe_abs_corr(X_imp[mask, j], y_sub) for j in non_const],
                        dtype=np.float64,
                    )
                    top_local = np.argsort(-corrs, kind="mergesort")[: self.candidate_pool]
                    pool_idx = non_const[top_local]
                else:
                    top_local = np.argsort(-variances[non_const], kind="mergesort")[
                        : self.candidate_pool
                    ]
                    pool_idx = non_const[top_local]
            else:
                top_local = np.argsort(-variances[non_const], kind="mergesort")[
                    : self.candidate_pool
                ]
                pool_idx = non_const[top_local]
        else:
            pool_idx = non_const

        scores = np.zeros(n_features, dtype=np.float64)

        if y is not None:
            y_arr = np.asarray(y)
            if y_arr.ndim > 1:
                y_arr = y_arr[:, 0]
            valid = np.isfinite(y_arr)
            if np.sum(valid) >= 8 and np.unique(y_arr[valid]).size >= 2:
                y_fit = y_arr[valid]
                X_pool = X_imp[valid][:, pool_idx]
                unique_vals = np.unique(y_fit)
                is_binary = (
                    unique_vals.size == 2
                    and np.all(np.isin(unique_vals, [0, 1, 0.0, 1.0]))
                )
                try:
                    if is_binary:
                        mi = mutual_info_classif(
                            X_pool, y_fit.astype(np.int64), random_state=self.random_state
                        )
                    else:
                        mi = mutual_info_regression(
                            X_pool, y_fit.astype(np.float64), random_state=self.random_state
                        )
                    scores[pool_idx] = np.maximum(mi, 0.0)
                except Exception:
                    scores[pool_idx] = variances[pool_idx]

        if np.all(scores <= 0.0):
            # Unsupervised informativeness: Bernoulli entropy for binary cols,
            # normalized variance for continuous cols
            max_var = max(float(np.max(variances[pool_idx])), 1e-12)
            for j in pool_idx:
                col = X_imp[:, j]
                u = np.unique(col)
                if u.size <= 2 and np.all(np.isin(u, [0.0, 1.0])):
                    scores[j] = _binary_entropy(col)
                else:
                    scores[j] = float(variances[j] / max_var)

        return scores

    def _mrmr_select(
        self, X_imp: np.ndarray, relevance: np.ndarray, k: int
    ) -> np.ndarray:
        n_features = X_imp.shape[1]
        k_eff = min(k, n_features)
        variances = np.var(X_imp, axis=0)

        # Restrict candidate search to top pool by relevance/variance
        order = sorted(
            range(n_features),
            key=lambda idx: (-float(relevance[idx]), -float(variances[idx]), idx),
        )
        candidates = order[: min(len(order), max(k_eff * 6, 64))]

        max_rel = max(float(np.max(relevance[candidates])), 1e-12)
        norm_rel = relevance / max_rel

        selected: list[int] = [candidates[0]]
        remaining = candidates[1:]

        while len(selected) < k_eff and remaining:
            best_idx = remaining[0]
            best_score = -np.inf
            for cand in remaining:
                redundancy = float(
                    np.mean(
                        [_safe_abs_corr(X_imp[:, cand], X_imp[:, s]) for s in selected]
                    )
                )
                mrmr = float(norm_rel[cand]) - self.redundancy_weight * redundancy
                if mrmr > best_score:
                    best_score = mrmr
                    best_idx = cand
            selected.append(best_idx)
            remaining.remove(best_idx)

        return np.asarray(selected, dtype=np.int64)

    def _encode_spin_fields(self, X_imp: np.ndarray) -> np.ndarray:
        assert self.selected_indices_ is not None
        assert self.is_binary_site_ is not None
        assert self.site_mean_ is not None
        assert self.site_scale_ is not None

        X_sel = X_imp[:, self.selected_indices_]
        spins = np.empty_like(X_sel, dtype=np.float64)
        for a in range(X_sel.shape[1]):
            if self.is_binary_site_[a]:
                # 0 -> +1, 1 -> -1
                spins[:, a] = np.clip(1.0 - 2.0 * X_sel[:, a], -1.0, 1.0)
            else:
                z = (X_sel[:, a] - self.site_mean_[a]) / self.site_scale_[a]
                spins[:, a] = -np.tanh(0.5 * z)
        return spins

    def fit(
        self,
        X: np.ndarray,
        y: Optional[np.ndarray] = None,
        feature_names: Optional[Sequence[str]] = None,
    ) -> "MIHamiltonianEncoder":
        """Fit MI-guided site selection and 2-body / 3-body Ising interaction terms."""
        X_arr = np.asarray(X, dtype=np.float64)
        if X_arr.ndim != 2:
            raise ValueError(f"X must be 2D, got {X_arr.shape}")
        n_samples, n_features = X_arr.shape
        names = (
            [str(n) for n in feature_names]
            if feature_names is not None
            else [f"f_{i}" for i in range(n_features)]
        )
        if len(names) != n_features:
            raise ValueError(
                f"feature_names length ({len(names)}) != X.shape[1] ({n_features})"
            )

        medians = np.nanmedian(np.where(np.isfinite(X_arr), X_arr, np.nan), axis=0)
        medians = np.where(np.isfinite(medians), medians, 0.0)
        X_imp = np.where(np.isfinite(X_arr), X_arr, medians)

        relevance = self._compute_relevance_scores(X_imp, y=y)
        selected_idx = self._mrmr_select(X_imp, relevance, k=self.n_sites)
        n_eff = len(selected_idx)

        X_sel = X_imp[:, selected_idx]
        is_binary = np.zeros(n_eff, dtype=bool)
        for a in range(n_eff):
            u = np.unique(X_sel[:, a])
            if u.size <= 2 and np.all(np.isin(u, [0.0, 1.0])):
                is_binary[a] = True

        site_mean = np.mean(X_sel, axis=0)
        site_scale = np.std(X_sel, axis=0)
        site_scale = np.where(site_scale > 1e-8, site_scale, 1.0)

        self.selected_indices_ = selected_idx
        self.selected_input_names_ = [names[i] for i in selected_idx]
        self.is_binary_site_ = is_binary
        self.impute_medians_ = medians
        self.site_mean_ = site_mean
        self.site_scale_ = site_scale

        # Construct spin variables on train set to score 2-body and 3-body terms
        spins = self._encode_spin_fields(X_imp)

        y_valid: Optional[np.ndarray] = None
        y_mask: Optional[np.ndarray] = None
        if y is not None:
            y_arr = np.asarray(y)
            if y_arr.ndim > 1:
                y_arr = y_arr[:, 0]
            mask = np.isfinite(y_arr)
            if np.sum(mask) >= 8 and np.unique(y_arr[mask]).size >= 2:
                y_valid = y_arr[mask]
                y_mask = mask

        # Score all 2-body pairs (a, b)
        all_pairs = list(combinations(range(n_eff), 2))
        pair_scores: list[tuple[float, float, tuple[int, int]]] = []
        for a, b in all_pairs:
            prod_ab = spins[:, a] * spins[:, b]
            pair_corr = _safe_signed_corr(spins[:, a], spins[:, b])
            if y_valid is not None and y_mask is not None:
                target_corr = _safe_abs_corr(prod_ab[y_mask], y_valid)
                score = 0.65 * target_corr + 0.35 * abs(pair_corr)
            else:
                # Covariance strength + non-trivial joint variance
                joint_cov = float(abs(np.mean(prod_ab) - np.mean(spins[:, a]) * np.mean(spins[:, b])))
                score = 0.6 * abs(pair_corr) + 0.4 * joint_cov
            pair_scores.append((score, pair_corr, (a, b)))

        pair_scores.sort(key=lambda item: (-item[0], item[2]))
        kept_2 = pair_scores[: min(self.n_2body, len(pair_scores))]
        self.pairs_2body_ = [item[2] for item in kept_2]
        self.couplings_2body_ = np.array(
            [self.coupling_scale_2body * item[1] for item in kept_2], dtype=np.float64
        )

        # Score all 3-body triples (a, b, c)
        all_triples = list(combinations(range(n_eff), 3))
        triple_scores: list[tuple[float, float, tuple[int, int, int]]] = []
        mean_spins = np.mean(spins, axis=0)
        for a, b, c in all_triples:
            prod_abc = spins[:, a] * spins[:, b] * spins[:, c]
            signed_cumulant = float(
                np.mean(prod_abc) - mean_spins[a] * mean_spins[b] * mean_spins[c]
            )
            if y_valid is not None and y_mask is not None:
                target_corr = _safe_abs_corr(prod_abc[y_mask], y_valid)
                score = 0.70 * target_corr + 0.30 * abs(signed_cumulant)
            else:
                score = float(abs(signed_cumulant) + 0.1 * np.std(prod_abc))
            triple_scores.append((score, signed_cumulant, (a, b, c)))

        triple_scores.sort(key=lambda item: (-item[0], item[2]))
        kept_3 = triple_scores[: min(self.n_3body, len(triple_scores))]
        self.triples_3body_ = [item[2] for item in kept_3]
        self.couplings_3body_ = np.array(
            [self.coupling_scale_3body * np.tanh(2.0 * item[1]) for item in kept_3],
            dtype=np.float64,
        )

        self._cached_key = None
        return self

    def _ensure_hamiltonian_cache(self) -> None:
        assert self.pairs_2body_ is not None and self.couplings_2body_ is not None
        assert self.triples_3body_ is not None and self.couplings_3body_ is not None
        n = self.effective_n_sites
        key = (n, len(self.pairs_2body_), len(self.triples_3body_))
        if self._cached_key == key and self._H_base_csr is not None:
            return

        dim = 1 << n
        states = np.arange(dim, dtype=np.int64)
        z_signs = np.empty((n, dim), dtype=np.float64)
        for a in range(n):
            bits = ((states >> a) & 1).astype(np.float64)
            z_signs[a] = 1.0 - 2.0 * bits

        zz_list = [z_signs[a] * z_signs[b] for a, b in self.pairs_2body_]
        zz_signs = np.vstack(zz_list) if zz_list else np.empty((0, dim), dtype=np.float64)

        zzz_list = [z_signs[a] * z_signs[b] * z_signs[c] for a, b, c in self.triples_3body_]
        zzz_signs = np.vstack(zzz_list) if zzz_list else np.empty((0, dim), dtype=np.float64)

        base_diag = np.zeros(dim, dtype=np.float64)
        if len(self.pairs_2body_) > 0:
            base_diag -= self.couplings_2body_ @ zz_signs
        if len(self.triples_3body_) > 0:
            base_diag -= self.couplings_3body_ @ zzz_signs

        row_parts = [states]
        col_parts = [states]
        data_parts = [base_diag.astype(np.complex128)]

        for a in range(n):
            row_parts.append(states)
            col_parts.append(states ^ (1 << a))
            data_parts.append(np.full(dim, self.transverse_field, dtype=np.complex128))

        H_csr = sp.csr_matrix(
            (
                np.concatenate(data_parts),
                (np.concatenate(row_parts), np.concatenate(col_parts)),
            ),
            shape=(dim, dim),
            dtype=np.complex128,
        )
        H_csr.sum_duplicates()
        H_csr.sort_indices()

        diag_pos = np.empty(dim, dtype=np.int64)
        indptr = H_csr.indptr
        indices = H_csr.indices
        for r in range(dim):
            start, end = indptr[r], indptr[r + 1]
            pos = start + int(np.searchsorted(indices[start:end], r))
            diag_pos[r] = pos

        self._H_base_csr = H_csr
        self._diag_positions = diag_pos
        self._base_diag = base_diag
        self._z_signs = z_signs
        self._zz_signs = zz_signs
        self._zzz_signs = zzz_signs
        self._cached_key = key

    def transform(self, X: np.ndarray) -> np.ndarray:
        """Extract MI-guided 1/2/3-body Ising expectation values as float32 (N, D_mi)."""
        if self.selected_indices_ is None or self.impute_medians_ is None:
            raise RuntimeError("MIHamiltonianEncoder must be fitted before transform().")

        X_arr = np.asarray(X, dtype=np.float64)
        if X_arr.ndim != 2:
            raise ValueError(f"X must be 2D, got {X_arr.shape}")
        if X_arr.shape[1] != len(self.impute_medians_):
            raise ValueError(
                f"Expected {len(self.impute_medians_)} input features, got {X_arr.shape[1]}"
            )

        X_imp = np.where(np.isfinite(X_arr), X_arr, self.impute_medians_)
        spins = self._encode_spin_fields(X_imp)

        self._ensure_hamiltonian_cache()
        assert self._H_base_csr is not None
        assert self._diag_positions is not None
        assert self._base_diag is not None
        assert self._z_signs is not None
        assert self._zz_signs is not None
        assert self._zzz_signs is not None

        n_eff = self.effective_n_sites
        dim = 1 << n_eff
        n_samples = spins.shape[0]
        # Start from |+>^{\otimes n} so transverse & longitudinal/multi-body terms interfere
        psi0 = np.full(dim, 1.0 / np.sqrt(dim), dtype=np.complex128)

        H_work = self._H_base_csr.copy()
        diag_pos = self._diag_positions
        base_diag = self._base_diag
        z_signs = self._z_signs
        zz_signs = self._zz_signs
        zzz_signs = self._zzz_signs

        out = np.empty((n_samples, self.output_dim), dtype=np.float32)
        statevectors = np.empty((n_samples, dim), dtype=np.complex128)

        for idx in range(n_samples):
            local_diag = -(spins[idx] @ z_signs)
            H_work.data[diag_pos] = (base_diag + local_diag).astype(np.complex128)

            psi_t = expm_multiply(-1j * self.evolution_time * H_work, psi0)
            ok, dev = check_probability_conservation(psi_t, atol=1e-6)
            if not ok:
                raise FloatingPointError(f"MI-Hamiltonian statevector norm drifted by {dev:.3e}")
            statevectors[idx] = psi_t

            probs = np.real(psi_t * np.conj(psi_t))
            parts: list[np.ndarray] = []
            if self.include_1body:
                parts.append(np.clip(z_signs @ probs, -1.0, 1.0))
            if zz_signs.shape[0] > 0:
                parts.append(np.clip(zz_signs @ probs, -1.0, 1.0))
            if zzz_signs.shape[0] > 0:
                parts.append(np.clip(zzz_signs @ probs, -1.0, 1.0))
            out[idx] = np.concatenate(parts).astype(np.float32)

        self.last_statevectors_ = statevectors
        return out

    def fit_transform(
        self,
        X: np.ndarray,
        y: Optional[np.ndarray] = None,
        feature_names: Optional[Sequence[str]] = None,
    ) -> np.ndarray:
        return self.fit(X, y=y, feature_names=feature_names).transform(X)
