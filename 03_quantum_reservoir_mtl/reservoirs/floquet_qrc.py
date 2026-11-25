"""Coherent Floquet Quantum Reservoir Computing (QRC) encoder.

Implements the driven-dissipative Floquet QRC architecture (arXiv:2609.11071v2):
- Q in 6..10 qubits (default n_qubits = 8)
- L = 3 Floquet cycles of U_F = U_{J,h}(W) @ U_X(g)
  with transverse kick g = 0.84, disorder width W = 0.50, and reset prob p = 0.10
- Simulation modes:
    * "density_matrix": exact CPTP Kraus reset channel (default for Q <= 8)
    * "trajectories": deterministic seeded Kraus Monte Carlo trajectories (for Q = 9, 10)
    * "statevector": pure coherent Floquet evolution (p = 0)
    * "auto": density_matrix for Q <= 8 with p > 0, trajectories for Q > 8, else statevector
- Exporters: `to_qiskit_circuit(...)` (Qiskit 2.x) and `to_openqasm3(...)`
  (with pure-Python OpenQASM 3.0 fallback)
- Readout: <Z_i>, <Z_i Z_j>, and connected pair correlations
  C_ij^{ZZ} = <Z_i Z_j> - <Z_i><Z_j>
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal, Optional, Sequence
import importlib.util

import numpy as np

from .rydberg_qrc import check_probability_conservation, select_top_k_features


FloquetSimMode = Literal["auto", "density_matrix", "trajectories", "statevector"]


def _is_package_available(name: str) -> bool:
    return importlib.util.find_spec(name) is not None


def check_density_matrix_validity(
    rho: np.ndarray,
    atol: float = 1e-8,
) -> tuple[bool, float, float]:
    """Verify Tr(rho) == 1, Hermiticity, and PSD.

    Returns:
      (is_valid, abs_trace_deviation, min_eigenvalue)
    """
    rho_arr = np.asarray(rho, dtype=np.complex128)
    trace_dev = float(np.abs(np.trace(rho_arr) - 1.0))
    herm_err = float(np.max(np.abs(rho_arr - rho_arr.conj().T)))
    eigvals = np.linalg.eigvalsh(0.5 * (rho_arr + rho_arr.conj().T))
    min_eig = float(np.min(eigvals))
    is_valid = (trace_dev <= atol) and (herm_err <= atol) and (min_eig >= -atol)
    return is_valid, trace_dev, min_eig


def _rx_matrix(theta: float) -> np.ndarray:
    c = np.cos(0.5 * theta)
    s = -1j * np.sin(0.5 * theta)
    return np.array([[c, s], [s, c]], dtype=np.complex128)


def _ry_matrix(theta: float) -> np.ndarray:
    c = np.cos(0.5 * theta)
    s = np.sin(0.5 * theta)
    return np.array([[c, -s], [s, c]], dtype=np.complex128)


def _kron_list(mats: Sequence[np.ndarray]) -> np.ndarray:
    out = mats[0]
    for m in mats[1:]:
        out = np.kron(out, m)
    return out


@dataclass
class FloquetQRCEncoder:
    """Coherent Floquet QRC feature extractor (arXiv:2609.11071v2)."""

    n_qubits: int = 8
    n_cycles: int = 3
    g: float = 0.84
    w_disorder: float = 0.50
    j_base: float = 1.0
    reset_prob: float = 0.10
    reencode_each_cycle: bool = True
    simulation_mode: FloquetSimMode = "auto"
    n_shots: int = 256
    tanh_divisor: float = 2.0
    angle_scale: float = float(np.pi)
    random_state: int = 42

    # Fitted / initialized attributes
    j_couplings_: Optional[np.ndarray] = field(default=None, init=False, repr=False)
    h_fields_: Optional[np.ndarray] = field(default=None, init=False, repr=False)
    selected_indices_: Optional[np.ndarray] = field(default=None, init=False, repr=False)
    selected_input_names_: Optional[list[str]] = field(default=None, init=False, repr=False)
    importance_scores_: Optional[np.ndarray] = field(default=None, init=False, repr=False)
    impute_medians_: Optional[np.ndarray] = field(default=None, init=False, repr=False)
    feature_mean_: Optional[np.ndarray] = field(default=None, init=False, repr=False)
    feature_scale_: Optional[np.ndarray] = field(default=None, init=False, repr=False)
    last_density_matrices_: Optional[np.ndarray] = field(default=None, init=False, repr=False)
    last_statevectors_: Optional[np.ndarray] = field(default=None, init=False, repr=False)

    # Cached simulation matrices
    _cached_q: int = field(default=-1, init=False, repr=False)
    _U_F: Optional[np.ndarray] = field(default=None, init=False, repr=False)
    _U_F_dag: Optional[np.ndarray] = field(default=None, init=False, repr=False)
    _zz_phase_diag: Optional[np.ndarray] = field(default=None, init=False, repr=False)
    _z_signs: Optional[np.ndarray] = field(default=None, init=False, repr=False)
    _zz_signs: Optional[np.ndarray] = field(default=None, init=False, repr=False)
    _reset_masks_0: Optional[list[np.ndarray]] = field(default=None, init=False, repr=False)
    _reset_masks_1: Optional[list[np.ndarray]] = field(default=None, init=False, repr=False)

    def __post_init__(self) -> None:
        if not (2 <= self.n_qubits <= 12):
            raise ValueError(f"n_qubits must be in [2, 12], got {self.n_qubits}")
        if self.n_cycles < 1:
            raise ValueError(f"n_cycles must be >= 1, got {self.n_cycles}")
        if not (0.0 <= self.reset_prob <= 1.0):
            raise ValueError(f"reset_prob must be in [0, 1], got {self.reset_prob}")
        if self.simulation_mode not in ("auto", "density_matrix", "trajectories", "statevector"):
            raise ValueError(f"Unknown simulation_mode: {self.simulation_mode}")
        self._init_disorder_parameters()

    def _init_disorder_parameters(self) -> None:
        rng = np.random.default_rng(self.random_state)
        self.j_couplings_ = self.j_base + rng.uniform(
            -self.w_disorder, self.w_disorder, size=max(0, self.n_qubits - 1)
        )
        self.h_fields_ = rng.uniform(
            -self.w_disorder, self.w_disorder, size=self.n_qubits
        )
        self._cached_q = -1

    @property
    def n_pairs(self) -> int:
        return (self.n_qubits * (self.n_qubits - 1)) // 2

    @property
    def output_dim(self) -> int:
        # <Z_i> (Q) + <Z_i Z_j> (Q*(Q-1)/2) + C_ij^{ZZ} (Q*(Q-1)/2) = Q^2
        return self.n_qubits + 2 * self.n_pairs

    @property
    def feature_names_out_(self) -> list[str]:
        names = [f"flq_Z_{i}" for i in range(self.n_qubits)]
        for i in range(self.n_qubits):
            for j in range(i + 1, self.n_qubits):
                names.append(f"flq_ZZ_{i}_{j}")
        for i in range(self.n_qubits):
            for j in range(i + 1, self.n_qubits):
                names.append(f"flq_Czz_{i}_{j}")
        return names

    def _resolve_simulation_mode(self) -> str:
        if self.simulation_mode != "auto":
            return self.simulation_mode
        if self.reset_prob <= 0.0:
            return "statevector"
        if self.n_qubits <= 8:
            return "density_matrix"
        return "trajectories"

    def fit(
        self,
        X: np.ndarray,
        y: Optional[np.ndarray] = None,
        feature_names: Optional[Sequence[str]] = None,
    ) -> "FloquetQRCEncoder":
        """Fit top-Q feature selection and train-only angle scaling."""
        X_arr = np.asarray(X, dtype=np.float64)
        if X_arr.ndim != 2:
            raise ValueError(f"X must be 2D, got {X_arr.shape}")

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

        self.selected_indices_ = selected_idx
        self.selected_input_names_ = selected_names
        self.importance_scores_ = scores
        self.impute_medians_ = medians
        self.feature_mean_ = mean
        self.feature_scale_ = std
        return self

    def encode_angles(self, X: np.ndarray) -> np.ndarray:
        """Transform raw features X into Ry rotation angles in (-angle_scale, angle_scale)."""
        if self.selected_indices_ is None or self.impute_medians_ is None:
            raise RuntimeError("FloquetQRCEncoder must be fitted before transform().")

        X_arr = np.asarray(X, dtype=np.float64)
        if X_arr.ndim != 2:
            raise ValueError(f"X must be 2D, got {X_arr.shape}")
        if X_arr.shape[1] != len(self.impute_medians_):
            raise ValueError(
                f"Expected {len(self.impute_medians_)} input features, got {X_arr.shape[1]}"
            )

        X_imp = np.where(np.isfinite(X_arr), X_arr, self.impute_medians_)
        X_sel = X_imp[:, self.selected_indices_]
        z = (X_sel - self.feature_mean_) / self.feature_scale_
        angles = self.angle_scale * np.tanh(z / self.tanh_divisor)

        if angles.shape[1] < self.n_qubits:
            pad = np.zeros((angles.shape[0], self.n_qubits - angles.shape[1]), dtype=np.float64)
            angles = np.hstack([angles, pad])
        return angles

    def _ensure_sim_cache(self, build_unitary: bool = True) -> None:
        q = self.n_qubits
        if self._cached_q == q and (not build_unitary or self._U_F is not None):
            return

        assert self.j_couplings_ is not None and self.h_fields_ is not None
        dim = 1 << q
        states = np.arange(dim, dtype=np.int64)

        # Qubit 0 is LSB in indexing convention; Z_i = 1 - 2*bit_i
        z_signs = np.empty((q, dim), dtype=np.float64)
        for i in range(q):
            bits = ((states >> i) & 1).astype(np.float64)
            z_signs[i] = 1.0 - 2.0 * bits

        zz_list: list[np.ndarray] = []
        for i in range(q):
            for j in range(i + 1, q):
                zz_list.append(z_signs[i] * z_signs[j])
        zz_signs = np.vstack(zz_list) if zz_list else np.empty((0, dim), dtype=np.float64)

        # Diagonal energy E_{J,h} = sum_i J_i Z_i Z_{i+1} + sum_i h_i Z_i
        e_diag = np.zeros(dim, dtype=np.float64)
        for i in range(q - 1):
            e_diag += self.j_couplings_[i] * z_signs[i] * z_signs[i + 1]
        for i in range(q):
            e_diag += self.h_fields_[i] * z_signs[i]
        zz_phase_diag = np.exp(-1j * e_diag)

        # Boolean masks for reset channel on each qubit i
        reset_0 = [((states >> i) & 1) == 0 for i in range(q)]
        reset_1 = [~m for m in reset_0]

        self._z_signs = z_signs
        self._zz_signs = zz_signs
        self._zz_phase_diag = zz_phase_diag
        self._reset_masks_0 = reset_0
        self._reset_masks_1 = reset_1

        if build_unitary and q <= 10:
            # Note: Kronecker order has qubit 0 as MSB in kron([m0, ..., m_{q-1}]),
            # whereas bit-shift (states >> i) has qubit 0 as LSB.
            # Reverse order in _kron_list so bit position `i` corresponds identically to qubit `i`!
            rx_single = _rx_matrix(np.pi * self.g)
            u_x = _kron_list([rx_single] * q)
            u_f = zz_phase_diag[:, None] * u_x
            self._U_F = u_f
            self._U_F_dag = u_f.conj().T
        else:
            self._U_F = None
            self._U_F_dag = None

        self._cached_q = q

    def _apply_reset_channel_dm(self, rho: np.ndarray, qubit: int) -> np.ndarray:
        """Apply single-qubit CPTP reset channel R_q^(p)(rho) on density matrix rho."""
        p = self.reset_prob
        if p <= 0.0:
            return rho
        q = self.n_qubits
        dim = 1 << q
        stride = 1 << qubit
        # Reshape into (high, 2, low) for ket and bra
        high = 1 << (q - 1 - qubit)
        rho_6d = rho.reshape(high, 2, stride, high, 2, stride)
        # |0><0|_q rho |0><0|_q + |0><1|_q rho |1><0|_q places Tr_q(rho) into (0, 0) block
        reduced_00 = rho_6d[:, 0, :, :, 0, :] + rho_6d[:, 1, :, :, 1, :]
        rho_reset = np.zeros_like(rho_6d)
        rho_reset[:, 0, :, :, 0, :] = reduced_00
        return (1.0 - p) * rho + p * rho_reset.reshape(dim, dim)

    def _apply_single_qubit_gates_sv_batch(
        self, psi_batch: np.ndarray, gates: Sequence[np.ndarray]
    ) -> np.ndarray:
        """Apply sequence of 2x2 gates (one per qubit i=0..q-1) to batched statevectors (B, dim)."""
        q = self.n_qubits
        batch = psi_batch.shape[0]
        out = psi_batch
        for i in range(q):
            high = 1 << (q - 1 - i)
            low = 1 << i
            view = out.reshape(batch, high, 2, low)
            g_i = gates[i]
            b0 = g_i[0, 0] * view[:, :, 0, :] + g_i[0, 1] * view[:, :, 1, :]
            b1 = g_i[1, 0] * view[:, :, 0, :] + g_i[1, 1] * view[:, :, 1, :]
            out = np.stack([b0, b1], axis=2).reshape(batch, -1)
        return out

    def _observables_from_probs(self, probs: np.ndarray) -> np.ndarray:
        assert self._z_signs is not None and self._zz_signs is not None
        z_exp = np.clip(self._z_signs @ probs, -1.0, 1.0)
        zz_exp = np.clip(self._zz_signs @ probs, -1.0, 1.0)

        q = self.n_qubits
        czz = np.empty_like(zz_exp)
        idx = 0
        for i in range(q):
            for j in range(i + 1, q):
                czz[idx] = zz_exp[idx] - z_exp[i] * z_exp[j]
                idx += 1

        return np.concatenate([z_exp, zz_exp, czz]).astype(np.float32)

    def _run_density_matrix(self, angles: np.ndarray) -> np.ndarray:
        self._ensure_sim_cache(build_unitary=True)
        assert self._U_F is not None and self._U_F_dag is not None

        q = self.n_qubits
        dim = 1 << q
        n_samples = angles.shape[0]
        out = np.empty((n_samples, self.output_dim), dtype=np.float32)
        dms = np.empty((n_samples, dim, dim), dtype=np.complex128)

        rho0 = np.zeros((dim, dim), dtype=np.complex128)
        rho0[0, 0] = 1.0

        for s_idx in range(n_samples):
            # Reverse list so qubit 0 maps to LSB
            ry_mats = [_ry_matrix(float(angles[s_idx, i])) for i in range(q - 1, -1, -1)]
            u_enc = _kron_list(ry_mats)
            u_enc_dag = u_enc.conj().T

            rho = rho0.copy()
            for cycle in range(self.n_cycles):
                if cycle > 0 and self.reset_prob > 0.0:
                    for qb in range(q):
                        rho = self._apply_reset_channel_dm(rho, qb)
                if cycle == 0 or self.reencode_each_cycle:
                    rho = u_enc @ rho @ u_enc_dag
                rho = self._U_F @ rho @ self._U_F_dag

            # Hermitize slightly against roundoff and verify trace
            rho = 0.5 * (rho + rho.conj().T)
            tr = float(np.real(np.trace(rho)))
            if abs(tr - 1.0) > 1e-6:
                raise FloatingPointError(f"Density matrix trace drifted to {tr:.12f}")
            dms[s_idx] = rho

            probs = np.real(np.diag(rho))
            probs = np.maximum(probs, 0.0)
            probs /= np.sum(probs)
            out[s_idx] = self._observables_from_probs(probs)

        self.last_density_matrices_ = dms
        self.last_statevectors_ = None
        return out

    def _run_statevector_or_trajectories(
        self, angles: np.ndarray, stochastic_reset: bool
    ) -> np.ndarray:
        self._ensure_sim_cache(build_unitary=False)
        assert self._zz_phase_diag is not None

        q = self.n_qubits
        dim = 1 << q
        n_samples = angles.shape[0]
        rx_gates = [_rx_matrix(np.pi * self.g)] * q
        zz_phase = self._zz_phase_diag[None, :]

        out = np.empty((n_samples, self.output_dim), dtype=np.float32)
        n_traj = self.n_shots if stochastic_reset else 1
        last_svs = np.empty((n_samples, dim), dtype=np.complex128)

        for s_idx in range(n_samples):
            ry_gates = [_ry_matrix(float(angles[s_idx, i])) for i in range(q)]
            rng = np.random.default_rng(self.random_state + 1009 * s_idx)

            psi = np.zeros((n_traj, dim), dtype=np.complex128)
            psi[:, 0] = 1.0

            for cycle in range(self.n_cycles):
                if stochastic_reset and cycle > 0 and self.reset_prob > 0.0:
                    for qb in range(q):
                        reset_flags = rng.random(n_traj) < self.reset_prob
                        if np.any(reset_flags):
                            idx_reset = np.flatnonzero(reset_flags)
                            high = 1 << (q - 1 - qb)
                            low = 1 << qb
                            sub = psi[idx_reset].reshape(len(idx_reset), high, 2, low)
                            p0 = np.sum(np.abs(sub[:, :, 0, :]) ** 2, axis=(1, 2))
                            p1 = np.sum(np.abs(sub[:, :, 1, :]) ** 2, axis=(1, 2))
                            choose_0 = rng.random(len(idx_reset)) < p0
                            new_sub = np.zeros_like(sub)
                            if np.any(choose_0):
                                norm0 = np.sqrt(np.maximum(p0[choose_0], 1e-18))[:, None, None]
                                new_sub[choose_0, :, 0, :] = sub[choose_0, :, 0, :] / norm0
                            choose_1 = ~choose_0
                            if np.any(choose_1):
                                norm1 = np.sqrt(np.maximum(p1[choose_1], 1e-18))[:, None, None]
                                new_sub[choose_1, :, 0, :] = sub[choose_1, :, 1, :] / norm1
                            psi[idx_reset] = new_sub.reshape(len(idx_reset), dim)

                if cycle == 0 or self.reencode_each_cycle:
                    psi = self._apply_single_qubit_gates_sv_batch(psi, ry_gates)
                psi = self._apply_single_qubit_gates_sv_batch(psi, rx_gates)
                psi = zz_phase * psi

            ok, dev = check_probability_conservation(psi, atol=1e-6)
            if not ok:
                raise FloatingPointError(f"Statevector norm drifted by {dev:.3e}")
            probs_avg = np.mean(np.real(psi * np.conj(psi)), axis=0)
            probs_avg /= np.sum(probs_avg)
            last_svs[s_idx] = psi[-1]
            out[s_idx] = self._observables_from_probs(probs_avg)

        self.last_statevectors_ = last_svs
        self.last_density_matrices_ = None
        return out

    def transform(self, X: np.ndarray) -> np.ndarray:
        """Extract Floquet QRC observables (<Z_i>, <Z_i Z_j>, C_ij^{ZZ}) as float32."""
        angles = self.encode_angles(X)
        mode = self._resolve_simulation_mode()
        if mode == "density_matrix":
            return self._run_density_matrix(angles)
        if mode == "trajectories":
            return self._run_statevector_or_trajectories(angles, stochastic_reset=True)
        return self._run_statevector_or_trajectories(angles, stochastic_reset=False)

    def fit_transform(
        self,
        X: np.ndarray,
        y: Optional[np.ndarray] = None,
        feature_names: Optional[Sequence[str]] = None,
    ) -> np.ndarray:
        return self.fit(X, y=y, feature_names=feature_names).transform(X)

    def _sample_to_angles(self, x_sample: np.ndarray, already_encoded: bool = False) -> np.ndarray:
        arr = np.asarray(x_sample, dtype=np.float64)
        if arr.ndim == 2:
            if arr.shape[0] != 1:
                raise ValueError(f"Expected single sample, got shape {arr.shape}")
            arr = arr[0]
        if already_encoded:
            if len(arr) != self.n_qubits:
                raise ValueError(f"Expected {self.n_qubits} angles, got {len(arr)}")
            return arr
        return self.encode_angles(arr.reshape(1, -1))[0]

    def to_qiskit_circuit(
        self,
        x_sample: np.ndarray,
        already_encoded: bool = False,
        include_resets: bool = True,
        include_measurements: bool = False,
        seed: Optional[int] = None,
    ):
        """Export a single molecule's Floquet QRC circuit as a Qiskit 2.x QuantumCircuit."""
        from qiskit import QuantumCircuit

        angles = self._sample_to_angles(x_sample, already_encoded=already_encoded)
        assert self.j_couplings_ is not None and self.h_fields_ is not None

        q = self.n_qubits
        qc = QuantumCircuit(q, q if include_measurements else 0)
        rng = np.random.default_rng(self.random_state if seed is None else seed)

        for cycle in range(self.n_cycles):
            if include_resets and cycle > 0 and self.reset_prob > 0.0:
                for qb in range(q):
                    if rng.random() < self.reset_prob:
                        qc.reset(qb)
            if cycle == 0 or self.reencode_each_cycle:
                for qb in range(q):
                    qc.ry(float(angles[qb]), qb)
            for qb in range(q):
                qc.rx(float(np.pi * self.g), qb)
            for qb in range(q - 1):
                qc.rzz(float(2.0 * self.j_couplings_[qb]), qb, qb + 1)
            for qb in range(q):
                qc.rz(float(2.0 * self.h_fields_[qb]), qb)
            if cycle < self.n_cycles - 1:
                qc.barrier()

        if include_measurements:
            qc.measure(range(q), range(q))
        return qc

    def to_openqasm3(
        self,
        x_sample: np.ndarray,
        already_encoded: bool = False,
        include_resets: bool = True,
        include_measurements: bool = False,
        seed: Optional[int] = None,
    ) -> str:
        """Export a single molecule's Floquet QRC circuit to an OpenQASM 3.0 string."""
        if _is_package_available("qiskit"):
            from qiskit import qasm3

            qc = self.to_qiskit_circuit(
                x_sample,
                already_encoded=already_encoded,
                include_resets=include_resets,
                include_measurements=include_measurements,
                seed=seed,
            )
            return str(qasm3.dumps(qc))

        # Pure-Python OpenQASM 3.0 fallback
        angles = self._sample_to_angles(x_sample, already_encoded=already_encoded)
        assert self.j_couplings_ is not None and self.h_fields_ is not None
        q = self.n_qubits
        rng = np.random.default_rng(self.random_state if seed is None else seed)

        lines = [
            "OPENQASM 3.0;",
            'include "stdgates.inc";',
            f"qubit[{q}] q;",
        ]
        if include_measurements:
            lines.append(f"bit[{q}] c;")

        for cycle in range(self.n_cycles):
            if include_resets and cycle > 0 and self.reset_prob > 0.0:
                for qb in range(q):
                    if rng.random() < self.reset_prob:
                        lines.append(f"reset q[{qb}];")
            if cycle == 0 or self.reencode_each_cycle:
                for qb in range(q):
                    lines.append(f"ry({float(angles[qb]):.8f}) q[{qb}];")
            for qb in range(q):
                lines.append(f"rx({float(np.pi * self.g):.8f}) q[{qb}];")
            for qb in range(q - 1):
                lines.append(f"rzz({float(2.0 * self.j_couplings_[qb]):.8f}) q[{qb}], q[{qb + 1}];")
            for qb in range(q):
                lines.append(f"rz({float(2.0 * self.h_fields_[qb]):.8f}) q[{qb}];")

        if include_measurements:
            lines.append("c = measure q;")
        return "\n".join(lines) + "\n"
