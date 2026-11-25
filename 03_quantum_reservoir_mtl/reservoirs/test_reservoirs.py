"""Unit tests for CytoQ-ADMET Team 3 Quantum Reservoir Computing encoders."""

from __future__ import annotations

import csv
import importlib.util
from pathlib import Path
import sys

import numpy as np
import pytest

_TEAM3_ROOT = Path(__file__).resolve().parent.parent
if str(_TEAM3_ROOT) not in sys.path:
    sys.path.insert(0, str(_TEAM3_ROOT))

from reservoirs import (
    FloquetQRCEncoder,
    MIHamiltonianEncoder,
    RydbergQRCEncoder,
    check_density_matrix_validity,
    check_probability_conservation,
    extract_and_save_qrc_features,
    generate_synthetic_classical_features,
)


def _make_synthetic_dataset(
    n_train: int = 24,
    n_test: int = 8,
    n_features: int = 64,
    seed: int = 123,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, list[str]]:
    rng = np.random.default_rng(seed)
    X_train = np.hstack(
        [
            (rng.random((n_train, n_features // 2)) < 0.2).astype(np.float32),
            rng.normal(0.0, 2.0, size=(n_train, n_features - n_features // 2)).astype(
                np.float32
            ),
        ]
    )
    X_test = np.hstack(
        [
            (rng.random((n_test, n_features // 2)) < 0.2).astype(np.float32),
            rng.normal(0.0, 2.0, size=(n_test, n_features - n_features // 2)).astype(
                np.float32
            ),
        ]
    )
    signal = 1.5 * X_train[:, 0] - 0.8 * X_train[:, -1] + 0.5 * X_train[:, 3]
    y_train_bin = (signal > np.median(signal)).astype(np.int64)
    y_train_reg = signal.astype(np.float32)
    names = [f"feat_{i}" for i in range(n_features)]
    return X_train, X_test, y_train_bin, y_train_reg, names


def test_rydberg_constants_and_observables() -> None:
    X_train, X_test, y_bin, y_reg, names = _make_synthetic_dataset()
    enc = RydbergQRCEncoder(n_qubits=8, backend="numpy", random_state=42)
    assert np.isclose(enc.spacing_um, 10.0)
    assert np.isclose(enc.omega, 2.0 * np.pi)
    assert np.isclose(enc.delta_global, 6.0)
    assert np.isclose(enc.evolution_time_us, 4.3)
    assert np.isclose(enc.nearest_neighbor_interaction, 5.4204411, atol=1e-4)

    enc.fit(X_train, y=y_bin, feature_names=names)
    # Test extreme OOD + NaN handling in test features
    X_test_bad = X_test.copy()
    X_test_bad[0, 0] = np.nan
    X_test_bad[1, -1] = 1e6

    f_mod = enc.encode_detuning_modulation(X_test_bad)
    assert f_mod.shape == (len(X_test_bad), 8)
    assert np.all(f_mod >= -1.0) and np.all(f_mod <= 1.0)

    out_bin = enc.transform(X_test_bad)
    expected_dim = 8 + 8 * 7 // 2  # 36
    assert out_bin.shape == (len(X_test_bad), expected_dim)
    assert out_bin.dtype == np.float32
    assert np.all(np.isfinite(out_bin))
    assert np.all(out_bin >= -1.0) and np.all(out_bin <= 1.0)
    assert len(enc.feature_names_out_) == expected_dim

    assert enc.last_statevectors_ is not None
    ok, max_dev = check_probability_conservation(enc.last_statevectors_, atol=1e-9)
    assert ok, f"Rydberg statevector probability conservation failed: {max_dev}"

    # Unsupervised and continuous regression modes
    enc_reg = RydbergQRCEncoder(n_qubits=6, backend="auto", random_state=42)
    out_reg = enc_reg.fit_transform(X_train, y=y_reg, feature_names=names)
    assert out_reg.shape == (len(X_train), 6 + 15)
    assert out_reg.dtype == np.float32

    enc_unsup = RydbergQRCEncoder(n_qubits=6, backend="numpy", random_state=42)
    out_unsup = enc_unsup.fit_transform(X_train, y=None, feature_names=names)
    assert out_unsup.shape == (len(X_train), 21)
    assert out_unsup.dtype == np.float32


def test_rydberg_determinism_and_leakage_free() -> None:
    X_train, X_test, y_bin, _, names = _make_synthetic_dataset()
    enc1 = RydbergQRCEncoder(n_qubits=6, backend="numpy", random_state=7).fit(
        X_train, y=y_bin, feature_names=names
    )
    enc2 = RydbergQRCEncoder(n_qubits=6, backend="numpy", random_state=7).fit(
        X_train, y=y_bin, feature_names=names
    )
    out1 = enc1.transform(X_test)
    out2 = enc2.transform(X_test)
    assert np.allclose(out1, out2, atol=1e-7)

    # Leakage check: permuting or shifting unseen test data does not affect fitted params
    X_test_shifted = X_test.copy()
    X_test_shifted[0] += 50.0
    assert np.allclose(enc1.transform(X_test_shifted[1:]), out1[1:], atol=1e-7)

    if importlib.util.find_spec("bloqade") is None:
        with pytest.raises(ImportError):
            RydbergQRCEncoder(n_qubits=6, backend="bloqade").fit_transform(X_train)


def test_floquet_density_matrix_and_connected_correlations() -> None:
    X_train, X_test, y_bin, _, names = _make_synthetic_dataset()
    q = 6
    enc = FloquetQRCEncoder(
        n_qubits=q,
        n_cycles=3,
        g=0.84,
        w_disorder=0.50,
        reset_prob=0.10,
        simulation_mode="density_matrix",
        random_state=42,
    ).fit(X_train, y=y_bin, feature_names=names)

    out = enc.transform(X_test)
    assert out.shape == (len(X_test), q * q)
    assert out.dtype == np.float32
    assert np.all(np.isfinite(out))

    n_pairs = q * (q - 1) // 2
    z = out[:, :q]
    zz = out[:, q : q + n_pairs]
    czz = out[:, q + n_pairs :]

    assert np.all(z >= -1.0) and np.all(z <= 1.0)
    assert np.all(zz >= -1.0) and np.all(zz <= 1.0)
    assert np.all(czz >= -2.0) and np.all(czz <= 2.0)

    # Exact identity: C_ij^{ZZ} == <Z_i Z_j> - <Z_i><Z_j>
    pair_idx = 0
    for i in range(q):
        for j in range(i + 1, q):
            expected_czz = zz[:, pair_idx] - z[:, i] * z[:, j]
            assert np.allclose(czz[:, pair_idx], expected_czz, atol=1e-6)
            pair_idx += 1

    # Trace, Hermiticity, PSD check on density matrices
    assert enc.last_density_matrices_ is not None
    for rho in enc.last_density_matrices_:
        valid, tr_dev, min_eig = check_density_matrix_validity(rho, atol=1e-8)
        assert valid, f"Invalid density matrix: tr_dev={tr_dev}, min_eig={min_eig}"


def test_floquet_trajectories_statevector_and_qasm3(monkeypatch: pytest.MonkeyPatch) -> None:
    X_train, X_test, y_bin, _, names = _make_synthetic_dataset(n_train=16, n_test=3)

    # 1. Pure statevector mode (p=0)
    enc_sv = FloquetQRCEncoder(
        n_qubits=6, reset_prob=0.0, simulation_mode="statevector", random_state=11
    ).fit(X_train, y=y_bin, feature_names=names)
    out_sv = enc_sv.transform(X_test)
    assert out_sv.dtype == np.float32
    assert enc_sv.last_statevectors_ is not None
    ok_sv, dev_sv = check_probability_conservation(enc_sv.last_statevectors_, atol=1e-9)
    assert ok_sv, f"Floquet statevector norm drift: {dev_sv}"

    # 2. Trajectory mode determinism & agreement with exact density matrix at Q=6
    enc_dm = FloquetQRCEncoder(
        n_qubits=6, reset_prob=0.10, simulation_mode="density_matrix", random_state=11
    ).fit(X_train, y=y_bin, feature_names=names)
    enc_tr1 = FloquetQRCEncoder(
        n_qubits=6,
        reset_prob=0.10,
        simulation_mode="trajectories",
        n_shots=600,
        random_state=11,
    ).fit(X_train, y=y_bin, feature_names=names)
    enc_tr2 = FloquetQRCEncoder(
        n_qubits=6,
        reset_prob=0.10,
        simulation_mode="trajectories",
        n_shots=600,
        random_state=11,
    ).fit(X_train, y=y_bin, feature_names=names)

    out_dm = enc_dm.transform(X_test[:1])
    out_tr1 = enc_tr1.transform(X_test[:1])
    out_tr2 = enc_tr2.transform(X_test[:1])
    assert np.allclose(out_tr1, out_tr2, atol=1e-7)
    # Monte Carlo Kraus trajectories should track exact density matrix within ~3 sigma
    assert np.mean(np.abs(out_dm - out_tr1)) < 0.08
    assert enc_tr1.last_statevectors_ is not None
    ok_tr, _ = check_probability_conservation(enc_tr1.last_statevectors_, atol=1e-9)
    assert ok_tr

    # 3. Qiskit QuantumCircuit & OpenQASM 3 export
    qc = enc_dm.to_qiskit_circuit(X_test[0], include_measurements=True)
    assert qc.num_qubits == 6
    assert qc.num_clbits == 6
    qasm_str = enc_dm.to_openqasm3(X_test[0], include_measurements=True)
    assert "OPENQASM 3" in qasm_str
    assert "qubit[6]" in qasm_str

    # Pure-Python fallback OpenQASM 3 emitter
    monkeypatch.setattr("reservoirs.floquet_qrc._is_package_available", lambda _: False)
    qasm_fb = enc_dm.to_openqasm3(X_test[0], include_measurements=True)
    assert "OPENQASM 3.0;" in qasm_fb
    assert "qubit[6] q;" in qasm_fb
    assert "rzz(" in qasm_fb


def test_mi_hamiltonian_encoder() -> None:
    X_train, X_test, y_bin, y_reg, names = _make_synthetic_dataset()
    enc = MIHamiltonianEncoder(
        n_sites=6, n_2body=10, n_3body=8, include_1body=True, random_state=42
    ).fit(X_train, y=y_bin, feature_names=names)

    out = enc.transform(X_test)
    assert out.shape == (len(X_test), 6 + 10 + 8)
    assert out.dtype == np.float32
    assert np.all(np.isfinite(out))
    assert np.all(out >= -1.0) and np.all(out <= 1.0)
    assert len(enc.feature_names_out_) == 24

    assert enc.last_statevectors_ is not None
    ok, dev = check_probability_conservation(enc.last_statevectors_, atol=1e-9)
    assert ok, f"MI-Hamiltonian norm drifted: {dev}"

    # Determinism
    enc_dup = MIHamiltonianEncoder(
        n_sites=6, n_2body=10, n_3body=8, include_1body=True, random_state=42
    ).fit(X_train, y=y_bin, feature_names=names)
    assert np.allclose(out, enc_dup.transform(X_test), atol=1e-7)

    # Unsupervised + include_1body=False
    enc_unsup = MIHamiltonianEncoder(
        n_sites=6, n_2body=8, n_3body=6, include_1body=False, random_state=42
    ).fit(X_train, y=None, feature_names=names)
    out_unsup = enc_unsup.transform(X_test)
    assert out_unsup.shape == (len(X_test), 14)
    assert out_unsup.dtype == np.float32

    # Continuous regression y
    enc_reg = MIHamiltonianEncoder(
        n_sites=6, n_2body=8, n_3body=6, include_1body=True, random_state=42
    ).fit(X_train, y=y_reg, feature_names=names)
    assert enc_reg.transform(X_test).shape == (len(X_test), 20)


def test_extract_and_save_qrc_features_contract(tmp_path: Path) -> None:
    synth = generate_synthetic_classical_features(
        n_molecules=20, n_morgan=128, n_rdkit=32, seed=99
    )
    cf_path = tmp_path / "classical_features.npz"
    np.savez_compressed(cf_path, **synth)

    split_csv = tmp_path / "task_CYP3A4_Substrate_CarbonMangels_seed1.csv"
    with open(split_csv, "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["mol_id", "canonical_smiles", "y", "split"])
        for i, mid in enumerate(synth["mol_ids"]):
            sp = "train" if i < 14 else ("valid" if i < 17 else "test")
            writer.writerow([str(mid), "CCO", int(i % 2), sp])

    out_path = tmp_path / "qrc_features.npz"
    res = extract_and_save_qrc_features(
        classical_features_path=cf_path,
        output_path=out_path,
        splits_dir=tmp_path,
        split_seed=1,
        rydberg_qubits=8,
        floquet_qubits=6,
        mi_sites=6,
        random_state=42,
    )

    assert out_path.exists()
    with np.load(out_path, allow_pickle=False) as loaded:
        expected_keys = {
            "mol_ids",
            "qrc_rydberg",
            "qrc_floquet",
            "mi_hamiltonian",
            "rydberg_names",
            "floquet_names",
            "mi_names",
        }
        assert expected_keys.issubset(set(loaded.files))
        assert len(loaded["mol_ids"]) == 20
        assert loaded["qrc_rydberg"].shape == (20, 8 + 28)
        assert loaded["qrc_floquet"].shape == (20, 36)
        assert loaded["mi_hamiltonian"].shape == (20, 6 + 15 + 16)  # C(6,2)=15, min(16,C(6,3))=16

        for key in ("qrc_rydberg", "qrc_floquet", "mi_hamiltonian"):
            arr = loaded[key]
            assert arr.dtype == np.float32
            assert np.all(np.isfinite(arr))
            assert np.allclose(arr, res[key], atol=1e-7)
