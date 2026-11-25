"""Active-space Sample-based Quantum Diagonalization (SQD) for CYP450 Fe-complexes and substrates.

Methods grounded in:
- arXiv:2202.01244: Active-space quantum chemistry for transition-metal bioinorganic complexes
- arXiv:2607.05786: Maekawa et al., CYP450 Fe-complex CAS(8e,6o) spin-state modeling
- arXiv:2611.04496: Kumar et al., Broken-symmetry BS-UHF + SQD for open-shell systems
- arXiv:2611.19049: Quantum-classical ADMET descriptor pipelines
- arXiv:2509.04601: Configuration recovery and Trim SQD subspace screening
"""

from __future__ import annotations

import json
import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Literal

import numpy as np
from pyscf import ao2mo, fci, gto, mcscf, scf
from qiskit import QuantumCircuit, transpile
from qiskit.circuit.library import XXPlusYYGate
from qiskit.primitives import BitArray, StatevectorSampler
from qiskit_addon_sqd.fermion import (
    SCIResult,
    diagonalize_fermionic_hamiltonian,
)
from qiskit_addon_sqd.trim import TrimPolicy
from qiskit_aer import AerSimulator
from qiskit_aer.noise import NoiseModel, depolarizing_error
from qiskit_aer.primitives import SamplerV2 as AerSamplerV2

HARTREE_TO_KCAL_MOL: float = 627.5094740631

LITERATURE_REFERENCES: list[str] = [
    "arXiv:2202.01244",
    "arXiv:2607.05786",
    "arXiv:2611.04496",
    "arXiv:2611.19049",
    "arXiv:2509.04601",
]


@dataclass
class ActiveSpaceHamiltonian:
    """PySCF active-space fermionic Hamiltonian and reference electronic-structure data."""

    name: str
    spin_label: str
    reference_method: str
    norb: int
    nelec: tuple[int, int]
    charge: int
    spin_2s: int
    basis: str
    h1e: np.ndarray
    h2e: np.ndarray
    ecore: float
    e_hf_scf: float
    e_hf_active: float
    e_casci: float
    e_fci: float | None
    s2_scf: float
    s2_ideal: float
    spin_contamination: float
    scf_converged: bool
    uno_occupancies: list[float] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class SQDSamplerConfig:
    """Configuration for sampling an excitation-preserving ansatz circuit."""

    shots: int = 4096
    reps: int = 3
    backend_mode: Literal["aer", "statevector", "qbraid"] = "aer"
    qbraid_device_id: str | None = None
    depolarizing_noise: float = 0.0
    seed: int = 42


@dataclass
class SQDSolveResult:
    """Result of Sample-based Quantum Diagonalization on an active-space Hamiltonian."""

    name: str
    spin_label: str
    reference_method: str
    norb: int
    nelec: tuple[int, int]
    e_hf_scf: float
    e_hf_active: float
    e_casci: float
    e_fci: float | None
    e_sqd: float
    e_corr: float
    e_corr_vs_scf: float
    error_vs_casci: float
    s2_scf: float
    spin_contamination: float
    s2_sqd: float
    orbital_occupancies_alpha: list[float]
    orbital_occupancies_beta: list[float]
    subspace_dim_alpha: int
    subspace_dim_beta: int
    subspace_dim_total: int
    num_unique_sampled_bitstrings: int
    num_valid_sector_bitstrings: int
    num_iterations: int
    converged: bool
    iteration_energies_total: list[float]
    trim_policy_config: dict[str, Any]
    backend_metadata: dict[str, Any]
    runtime_seconds: float
    uno_occupancies: list[float] = field(default_factory=list)


def _compute_uno(mf: scf.uhf.UHF) -> tuple[np.ndarray, np.ndarray]:
    """Compute Pulay-Hamilton UHF natural orbitals (UNO) and occupation numbers."""
    dm_a, dm_b = mf.make_rdm1()
    dm_tot = np.asarray(dm_a) + np.asarray(dm_b)
    ovlp = np.asarray(mf.get_ovlp())
    evals, evecs = np.linalg.eigh(ovlp)
    evals = np.clip(evals, 1e-12, None)
    s_half = evecs @ np.diag(np.sqrt(evals)) @ evecs.T
    s_inv_half = evecs @ np.diag(1.0 / np.sqrt(evals)) @ evecs.T
    dm_orth = 0.5 * (s_half @ dm_tot @ s_half + (s_half @ dm_tot @ s_half).T)
    occ, u_mat = np.linalg.eigh(dm_orth)
    order = np.argsort(occ)[::-1]
    occ_sorted = occ[order]
    uno_coeff = s_inv_half @ u_mat[:, order]
    return occ_sorted, uno_coeff


def _compute_hf_active_energy(
    h1e: np.ndarray,
    h2e: np.ndarray,
    ecore: float,
    nelec: tuple[int, int],
) -> float:
    """Compute exact expectation value of the lowest-orbital determinant |HF> in chemist notation."""
    n_a, n_b = nelec
    occ_a = list(range(n_a))
    occ_b = list(range(n_b))
    e1 = sum(float(h1e[i, i]) for i in occ_a) + sum(float(h1e[i, i]) for i in occ_b)
    e2_aa = 0.5 * sum(float(h2e[i, i, j, j] - h2e[i, j, j, i]) for i in occ_a for j in occ_a)
    e2_bb = 0.5 * sum(float(h2e[i, i, j, j] - h2e[i, j, j, i]) for i in occ_b for j in occ_b)
    e2_ab = sum(float(h2e[i, i, j, j]) for i in occ_a for j in occ_b)
    return float(ecore + e1 + e2_aa + e2_bb + e2_ab)


def _run_uhf_with_fallback(
    mol: gto.Mole,
    *,
    dm0: Any = None,
    level_shift: float = 0.2,
    max_cycle: int = 200,
) -> scf.uhf.UHF:
    """Run PySCF UHF with DIIS + level shift and Newton second-order fallback."""
    mf = scf.UHF(mol)
    mf.max_cycle = max_cycle
    mf.diis_space = 12
    mf.level_shift = level_shift
    mf.conv_tol = 1e-8
    mf.kernel(dm0) if dm0 is not None else mf.kernel()
    if not mf.converged:
        mf_newton = mf.newton()
        mf_newton.conv_tol = 1e-8
        mf_newton.max_cycle = max(50, max_cycle // 2)
        mf_newton.kernel()
        if mf_newton.converged or mf_newton.e_tot < mf.e_tot:
            mf = mf_newton
    return mf


def _run_broken_symmetry_uhf(
    mol: gto.Mole,
    *,
    bs_mix_angle: float = 0.45,
    level_shift: float = 0.15,
    max_cycle: int = 200,
) -> scf.uhf.UHF:
    """Construct Broken-Symmetry BS-UHF via HOMO-LUMO orbital mixing and stability check."""
    mf = _run_uhf_with_fallback(mol, level_shift=level_shift, max_cycle=max_cycle)

    # Apply alpha/beta opposite-phase HOMO-LUMO mixing to break spatial/spin symmetry
    mo_a = mf.mo_coeff[0].copy()
    mo_b = mf.mo_coeff[1].copy()
    n_a, n_b = mol.nelec
    candidates = [mf]

    for theta in (bs_mix_angle, 0.7853981633974483):  # user angle and pi/4 maximal mixing
        if 0 < n_a < mo_a.shape[1] and 0 < n_b < mo_b.shape[1]:
            ma = mo_a.copy()
            mb = mo_b.copy()
            c, s = np.cos(theta), np.sin(theta)
            ha, la = ma[:, n_a - 1].copy(), ma[:, n_a].copy()
            ma[:, n_a - 1] = c * ha + s * la
            ma[:, n_a] = -s * ha + c * la
            hb, lb = mb[:, n_b - 1].copy(), mb[:, n_b].copy()
            mb[:, n_b - 1] = c * hb - s * lb
            mb[:, n_b] = s * hb + c * lb
            dm_mix = mf.make_rdm1((ma, mb), mf.mo_occ)
            mf_bs = _run_uhf_with_fallback(
                mol, dm0=dm_mix, level_shift=max(0.05, level_shift * 0.5), max_cycle=max_cycle
            )
            candidates.append(mf_bs)

    # Also test PySCF internal stability check if spin==0 still has zero <S^2>
    best = min(candidates, key=lambda m: (not m.converged, float(m.e_tot)))
    if mol.spin == 0 and best.spin_square()[0] < 1e-3:
        try:
            mo_stab, _, stable, _ = best.stability(return_status=True)
            if not stable:
                dm_stab = best.make_rdm1(mo_stab, best.mo_occ)
                mf_stab = _run_uhf_with_fallback(
                    mol, dm0=dm_stab, level_shift=0.05, max_cycle=max_cycle
                )
                if mf_stab.e_tot < best.e_tot + 1e-6:
                    best = mf_stab
        except Exception:
            pass

    return best


def build_active_space_hamiltonian(
    *,
    name: str,
    atom: str,
    charge: int,
    spin: int,
    basis: str,
    ncas: int,
    nelecas: tuple[int, int],
    method: Literal["RHF", "ROHF", "UHF", "BS-UHF"] = "RHF",
    spin_label: str | None = None,
    bs_mix_angle: float = 0.45,
    level_shift: float = 0.2,
    max_cycle: int = 200,
    compute_full_fci: bool = False,
) -> ActiveSpaceHamiltonian:
    """Build a PySCF active-space fermionic Hamiltonian (h1e, h2e, ecore) for SQD.

    Supports RHF, ROHF, UHF, and Broken-Symmetry BS-UHF (with Pulay-Hamilton natural
    orbitals) followed by PySCF CASCI active-space integral extraction.
    """
    mol = gto.M(atom=atom, charge=charge, spin=spin, basis=basis, verbose=0)
    if sum(nelecas) > mol.nelectron:
        raise ValueError(f"Active electrons {nelecas} exceed total electrons {mol.nelectron}")
    if (mol.nelectron - sum(nelecas)) % 2 != 0:
        raise ValueError(
            f"Core electron count must be even; got mol.nelectron={mol.nelectron}, nelecas={nelecas}"
        )
    if ncas > mol.nao:
        raise ValueError(f"Active orbitals ncas={ncas} exceed AO count {mol.nao}")

    s_val = 0.5 * spin
    s2_ideal = float(s_val * (s_val + 1.0))
    if spin_label is None:
        spin_names = {0: "singlet", 1: "doublet", 2: "triplet", 3: "quartet", 4: "quintet"}
        spin_label = spin_names.get(spin, f"2S={spin}")

    uno_occ: list[float] = []
    n_core = (mol.nelectron - sum(nelecas)) // 2

    if method == "RHF":
        if spin != 0:
            raise ValueError("RHF requires spin=0; use ROHF, UHF, or BS-UHF for open-shell states.")
        mf = scf.RHF(mol)
        mf.max_cycle = max_cycle
        mf.level_shift = level_shift
        mf.kernel()
        if not mf.converged:
            mf = mf.newton().run()
        s2_scf = 0.0
        mc = mcscf.CASCI(mf, ncas, nelecas)
        mc.kernel()
        cas_mo = mc.mo_coeff
    elif method == "ROHF":
        mf = scf.ROHF(mol)
        mf.max_cycle = max_cycle
        mf.level_shift = level_shift
        mf.kernel()
        if not mf.converged:
            mf = mf.newton().run()
        s2_scf = float(mf.spin_square()[0])
        mc = mcscf.CASCI(mf, ncas, nelecas)
        mc.kernel()
        cas_mo = mc.mo_coeff
    elif method in ("UHF", "BS-UHF"):
        if method == "BS-UHF":
            mf = _run_broken_symmetry_uhf(
                mol, bs_mix_angle=bs_mix_angle, level_shift=level_shift, max_cycle=max_cycle
            )
        else:
            mf = _run_uhf_with_fallback(mol, level_shift=level_shift, max_cycle=max_cycle)
        s2_scf = float(mf.spin_square()[0])
        occ_sorted, uno_coeff = _compute_uno(mf)
        uno_occ = [float(x) for x in occ_sorted[n_core : n_core + ncas]]
        # Embed UNO spatial orbitals in a spin-restricted CASCI container
        rohf_ref = scf.ROHF(mol) if spin > 0 else scf.RHF(mol)
        rohf_ref.mo_coeff = uno_coeff
        mc = mcscf.CASCI(rohf_ref, ncas, nelecas)
        mc.kernel(uno_coeff)
        cas_mo = uno_coeff
    else:
        raise ValueError(f"Unsupported SCF method: {method}")

    h1e, ecore = mc.get_h1eff()
    h2e_compact = mc.get_h2eff()
    h2e = ao2mo.restore(1, h2e_compact, ncas)
    h1e = np.asarray(h1e, dtype=np.float64)
    h2e = np.asarray(h2e, dtype=np.float64)
    ecore_f = float(ecore)

    e_hf_active = _compute_hf_active_energy(h1e, h2e, ecore_f, nelecas)
    e_casci = float(mc.e_tot)

    e_fci: float | None = None
    if compute_full_fci and ncas == mol.nao:
        cisolver = fci.FCI(mol, cas_mo)
        e_fci_val, _ = cisolver.kernel()
        e_fci = float(e_fci_val)

    return ActiveSpaceHamiltonian(
        name=name,
        spin_label=spin_label,
        reference_method=method,
        norb=ncas,
        nelec=nelecas,
        charge=charge,
        spin_2s=spin,
        basis=basis,
        h1e=h1e,
        h2e=h2e,
        ecore=ecore_f,
        e_hf_scf=float(mf.e_tot),
        e_hf_active=e_hf_active,
        e_casci=e_casci,
        e_fci=e_fci,
        s2_scf=s2_scf,
        s2_ideal=s2_ideal,
        spin_contamination=float(s2_scf - s2_ideal),
        scf_converged=bool(mf.converged),
        uno_occupancies=uno_occ,
        metadata={
            "nao": int(mol.nao),
            "total_electrons": int(mol.nelectron),
            "n_core_orbitals": int(n_core),
        },
    )


def build_ansatz_circuit(
    norb: int,
    nelec: tuple[int, int],
    *,
    reps: int = 3,
    seed: int = 42,
    include_measurements: bool = True,
) -> QuantumCircuit:
    """Build a particle-conserving Jordan-Wigner excitation ansatz on 2 * norb qubits.

    Qubit layout matches qiskit-addon-sqd bitstring convention [b_{N-1}..b_0, a_{N-1}..a_0]:
    - Qubits [0 .. norb - 1]: alpha spin-orbitals
    - Qubits [norb .. 2 * norb - 1]: beta spin-orbitals
    """
    n_a, n_b = nelec
    if not (0 <= n_a <= norb and 0 <= n_b <= norb):
        raise ValueError(f"Invalid electron count {nelec} for norb={norb}")

    rng = np.random.default_rng(seed)
    qc = QuantumCircuit(2 * norb)

    for i in range(n_a):
        qc.x(i)
    for i in range(n_b):
        qc.x(norb + i)

    for _ in range(reps):
        # Intra-spin Givens single-excitation network (XXPlusYY preserves N_alpha, N_beta)
        for i in range(norb - 1):
            theta_a = float(rng.uniform(0.30, 0.95))
            theta_b = float(rng.uniform(0.30, 0.95))
            qc.append(XXPlusYYGate(theta_a), [i, i + 1])
            qc.append(XXPlusYYGate(theta_b), [norb + i, norb + i + 1])

        # Frontier occupied-to-virtual excitation couplings
        for k in range(min(n_a, norb - n_a)):
            theta = float(rng.uniform(0.25, 0.85))
            qc.append(XXPlusYYGate(theta), [n_a - 1 - k, n_a + k])
        for k in range(min(n_b, norb - n_b)):
            theta = float(rng.uniform(0.25, 0.85))
            qc.append(XXPlusYYGate(theta), [norb + n_b - 1 - k, norb + n_b + k])

        # Long-range skip-1 couplings for richer multi-reference orbital mixing
        for i in range(0, norb - 2, 2):
            qc.append(XXPlusYYGate(float(rng.uniform(0.20, 0.70))), [i, i + 2])
            qc.append(XXPlusYYGate(float(rng.uniform(0.20, 0.70))), [norb + i, norb + i + 2])

        # Opposite-spin correlation phases
        for i in range(norb):
            qc.cz(i, norb + i)

    if include_measurements:
        qc.measure_all()

    return qc


def sample_bit_array(
    circuit: QuantumCircuit,
    config: SQDSamplerConfig | None = None,
) -> tuple[BitArray, dict[str, Any]]:
    """Sample bitstrings via Qiskit Aer, StatevectorSampler, or optional qBraid hook."""
    cfg = config or SQDSamplerConfig()
    backend_meta: dict[str, Any] = {
        "requested_backend": cfg.backend_mode,
        "shots": int(cfg.shots),
        "reps": int(cfg.reps),
        "depolarizing_noise": float(cfg.depolarizing_noise),
        "seed": int(cfg.seed),
    }

    if cfg.backend_mode == "qbraid":
        # Clean qBraid runtime hook with graceful fallback to local AerSimulator
        qbraid_api_key = os.environ.get("QBRAID_API_KEY")
        try:
            import qbraid  # type: ignore[import-not-found]
            from qbraid.runtime import QbraidProvider  # type: ignore[import-not-found]

            if not qbraid_api_key:
                raise RuntimeError("QBRAID_API_KEY not set in environment.")
            provider = QbraidProvider(api_key=qbraid_api_key)
            device_id = cfg.qbraid_device_id or "qbraid_qir_simulator"
            device = provider.get_device(device_id)
            transpiled = qbraid.transpile(circuit, device.scheme.conversion_graph)
            job = device.run(transpiled, shots=cfg.shots)
            counts = job.result().data.get_counts()
            bit_array = BitArray.from_counts(counts)
            backend_meta["executed_backend"] = f"qbraid:{device_id}"
            backend_meta["fallback_used"] = False
            return bit_array, backend_meta
        except Exception as exc:
            backend_meta["fallback_used"] = True
            backend_meta["fallback_reason"] = str(exc)
            backend_meta["executed_backend"] = "aer_fallback"
    elif cfg.backend_mode == "statevector":
        sampler = StatevectorSampler(default_shots=cfg.shots, seed=cfg.seed)
        pub_result = sampler.run([circuit]).result()[0]
        bit_array = pub_result.data.meas
        backend_meta["executed_backend"] = "statevector_sampler"
        backend_meta["fallback_used"] = False
        return bit_array, backend_meta
    else:
        backend_meta["executed_backend"] = "aer_sampler_v2"
        backend_meta["fallback_used"] = False

    sim = AerSimulator()
    transpiled = transpile(circuit, sim, optimization_level=1, seed_transpiler=cfg.seed)

    options: dict[str, Any] = {"backend_options": {"max_parallel_threads": 1}}
    if cfg.depolarizing_noise > 0.0:
        noise_model = NoiseModel()
        err1 = depolarizing_error(cfg.depolarizing_noise, 1)
        err2 = depolarizing_error(min(1.0, 2.0 * cfg.depolarizing_noise), 2)
        noise_model.add_all_qubit_quantum_error(err1, ["rx", "ry", "rz", "sx", "x", "u"])
        noise_model.add_all_qubit_quantum_error(err2, ["cx", "cz"])
        options["backend_options"]["noise_model"] = noise_model

    aer_sampler = AerSamplerV2(default_shots=cfg.shots, seed=cfg.seed, options=options)
    pub_result = aer_sampler.run([transpiled]).result()[0]
    bit_array = pub_result.data.meas
    return bit_array, backend_meta


def _count_valid_sector_bitstrings(
    bit_array: BitArray,
    norb: int,
    nelec: tuple[int, int],
) -> tuple[int, int]:
    """Count total unique sampled bitstrings and unique bitstrings matching (n_alpha, n_beta)."""
    counts = bit_array.get_counts()
    n_a, n_b = nelec
    n_valid = 0
    for bitstr in counts:
        # Qiskit bitstring string is MSB-first: [b_{norb-1}..b_0, a_{norb-1}..a_0]
        beta_part = bitstr[:norb]
        alpha_part = bitstr[norb:]
        if alpha_part.count("1") == n_a and beta_part.count("1") == n_b:
            n_valid += 1
    return len(counts), n_valid


def solve_active_space_sqd(
    ham: ActiveSpaceHamiltonian,
    *,
    sampler_config: SQDSamplerConfig | None = None,
    bit_array: BitArray | None = None,
    samples_per_batch: int = 128,
    num_batches: int = 4,
    max_iterations: int = 12,
    energy_tol: float = 1e-7,
    occupancies_tol: float = 1e-4,
    trim_ratio: float = 0.6,
    carryover_threshold: float = 1e-4,
    carryover_ratio: float = 0.8,
    max_strings_per_trim: int | None = None,
    max_carryover: int | None = None,
    max_dim: int | tuple[int, int] | None = None,
    symmetrize_spin: bool = False,
    seed: int = 42,
) -> SQDSolveResult:
    """Solve an active-space fermionic Hamiltonian using Qiskit SQD with TrimPolicy."""
    t0 = time.perf_counter()
    cfg = sampler_config or SQDSamplerConfig(seed=seed)

    if bit_array is None:
        qc = build_ansatz_circuit(ham.norb, ham.nelec, reps=cfg.reps, seed=cfg.seed)
        bit_array, backend_meta = sample_bit_array(qc, cfg)
    else:
        backend_meta = {"executed_backend": "external_bit_array", "shots": int(bit_array.num_shots)}

    n_unique, n_valid = _count_valid_sector_bitstrings(bit_array, ham.norb, ham.nelec)

    # Guard TrimPolicy partition_subsample against empty batches when valid subspace is tiny
    effective_num_batches = min(num_batches, max(1, n_valid))
    if effective_num_batches == 1:
        effective_trim_ratio = 1.0
        effective_carryover_ratio = 1.0
    else:
        effective_trim_ratio = trim_ratio
        effective_carryover_ratio = carryover_ratio

    policy = TrimPolicy(
        trim_ratio=effective_trim_ratio,
        carryover_threshold=carryover_threshold,
        carryover_ratio=effective_carryover_ratio,
        max_strings_per_trim=max_strings_per_trim,
        max_carryover=max_carryover,
    )

    hf_str_a = (1 << ham.nelec[0]) - 1
    hf_str_b = (1 << ham.nelec[1]) - 1

    iteration_energies: list[float] = []

    def _callback(results: list[SCIResult]) -> None:
        if results:
            best_e = min(float(r.energy) for r in results)
            iteration_energies.append(best_e + ham.ecore)

    effective_symmetrize = symmetrize_spin and (ham.nelec[0] == ham.nelec[1])

    sci_result = diagonalize_fermionic_hamiltonian(
        ham.h1e,
        ham.h2e,
        bit_array,
        samples_per_batch=samples_per_batch,
        norb=ham.norb,
        nelec=ham.nelec,
        num_batches=effective_num_batches,
        energy_tol=energy_tol,
        occupancies_tol=occupancies_tol,
        max_iterations=max_iterations,
        policy=policy,
        symmetrize_spin=effective_symmetrize,
        max_dim=max_dim,
        include_configurations=([hf_str_a], [hf_str_b]),
        callback=_callback,
        seed=seed,
    )

    e_sqd = float(sci_result.energy + ham.ecore)
    e_corr = float(e_sqd - ham.e_hf_active)
    e_corr_vs_scf = float(e_sqd - ham.e_hf_scf)
    err_casci = float(e_sqd - ham.e_casci)

    occ_a, occ_b = sci_result.orbital_occupancies
    sci_state = sci_result.sci_state
    if sci_state is not None:
        dim_a = int(len(sci_state.ci_strs_a))
        dim_b = int(len(sci_state.ci_strs_b))
        s2_sqd = float(sci_state.spin_square())
    else:
        dim_a, dim_b = 0, 0
        s2_sqd = float("nan")

    converged = len(iteration_energies) < max_iterations or (
        len(iteration_energies) >= 2
        and abs(iteration_energies[-1] - iteration_energies[-2]) <= energy_tol
    )

    runtime_s = float(time.perf_counter() - t0)

    return SQDSolveResult(
        name=ham.name,
        spin_label=ham.spin_label,
        reference_method=ham.reference_method,
        norb=ham.norb,
        nelec=ham.nelec,
        e_hf_scf=ham.e_hf_scf,
        e_hf_active=ham.e_hf_active,
        e_casci=ham.e_casci,
        e_fci=ham.e_fci,
        e_sqd=e_sqd,
        e_corr=e_corr,
        e_corr_vs_scf=e_corr_vs_scf,
        error_vs_casci=err_casci,
        s2_scf=ham.s2_scf,
        spin_contamination=ham.spin_contamination,
        s2_sqd=s2_sqd,
        orbital_occupancies_alpha=[float(x) for x in occ_a],
        orbital_occupancies_beta=[float(x) for x in occ_b],
        subspace_dim_alpha=dim_a,
        subspace_dim_beta=dim_b,
        subspace_dim_total=dim_a * dim_b,
        num_unique_sampled_bitstrings=n_unique,
        num_valid_sector_bitstrings=n_valid,
        num_iterations=len(iteration_energies),
        converged=bool(converged),
        iteration_energies_total=iteration_energies,
        trim_policy_config={
            "trim_ratio": effective_trim_ratio,
            "carryover_threshold": carryover_threshold,
            "carryover_ratio": effective_carryover_ratio,
            "num_batches": effective_num_batches,
            "samples_per_batch": samples_per_batch,
            "max_strings_per_trim": max_strings_per_trim,
            "max_carryover": max_carryover,
        },
        backend_metadata=backend_meta,
        runtime_seconds=runtime_s,
        uno_occupancies=ham.uno_occupancies,
    )


def compute_spin_gap(
    low_spin: SQDSolveResult,
    high_spin: SQDSolveResult,
) -> dict[str, Any]:
    """Compute spin-state energy gaps (E_high - E_low) in Hartree and kcal/mol."""
    delta_sqd_ha = float(high_spin.e_sqd - low_spin.e_sqd)
    delta_casci_ha = float(high_spin.e_casci - low_spin.e_casci)
    delta_hf_ha = float(high_spin.e_hf_scf - low_spin.e_hf_scf)
    return {
        "system": low_spin.name,
        "transition": f"{high_spin.spin_label} ({high_spin.reference_method}) - {low_spin.spin_label} ({low_spin.reference_method})",
        "delta_e_sqd_ha": delta_sqd_ha,
        "delta_e_sqd_kcal_mol": float(delta_sqd_ha * HARTREE_TO_KCAL_MOL),
        "delta_e_casci_ha": delta_casci_ha,
        "delta_e_casci_kcal_mol": float(delta_casci_ha * HARTREE_TO_KCAL_MOL),
        "delta_e_hf_ha": delta_hf_ha,
        "delta_e_hf_kcal_mol": float(delta_hf_ha * HARTREE_TO_KCAL_MOL),
        "sqd_gap_error_kcal_mol": float((delta_sqd_ha - delta_casci_ha) * HARTREE_TO_KCAL_MOL),
    }


def summarize_sqd_descriptors(result: SQDSolveResult) -> dict[str, Any]:
    """Extract compact quantum-chemistry descriptors suitable for ADMET ML fusion."""
    occ_tot = np.asarray(result.orbital_occupancies_alpha) + np.asarray(
        result.orbital_occupancies_beta
    )
    # Fractional occupancy entropy / multireference indicator: sum n_i (2 - n_i)
    radical_index = float(np.sum(occ_tot * (2.0 - occ_tot)))
    return {
        "name": result.name,
        "spin_label": result.spin_label,
        "reference_method": result.reference_method,
        "active_space": f"CAS({sum(result.nelec)}e,{result.norb}o)",
        "e_hf_ha": result.e_hf_active,
        "e_sqd_ha": result.e_sqd,
        "e_corr_ha": result.e_corr,
        "e_corr_kcal_mol": float(result.e_corr * HARTREE_TO_KCAL_MOL),
        "s2_scf": result.s2_scf,
        "spin_contamination": result.spin_contamination,
        "s2_sqd": result.s2_sqd,
        "sqd_radical_index": radical_index,
        "subspace_dim_total": result.subspace_dim_total,
    }


def run_cyp_sqd_benchmarks(
    output_path: Path | str | None = None,
    *,
    backend_mode: Literal["aer", "statevector", "qbraid"] = "aer",
    seed: int = 42,
) -> dict[str, Any]:
    """Run the full validation, Fe-complex CAS(8e,6o), and CYP substrate SQD benchmark suite."""
    t_suite = time.perf_counter()
    results: list[SQDSolveResult] = []
    by_key: dict[str, SQDSolveResult] = {}

    def _run_case(
        key: str,
        *,
        name: str,
        atom: str,
        charge: int,
        spin: int,
        basis: str,
        ncas: int,
        nelecas: tuple[int, int],
        method: Literal["RHF", "ROHF", "UHF", "BS-UHF"],
        spin_label: str,
        shots: int = 4096,
        reps: int = 3,
        num_batches: int = 4,
        samples_per_batch: int = 128,
        trim_ratio: float = 0.6,
        compute_full_fci: bool = False,
    ) -> SQDSolveResult:
        ham = build_active_space_hamiltonian(
            name=name,
            atom=atom,
            charge=charge,
            spin=spin,
            basis=basis,
            ncas=ncas,
            nelecas=nelecas,
            method=method,
            spin_label=spin_label,
            compute_full_fci=compute_full_fci,
        )
        res = solve_active_space_sqd(
            ham,
            sampler_config=SQDSamplerConfig(
                shots=shots, reps=reps, backend_mode=backend_mode, seed=seed
            ),
            samples_per_batch=samples_per_batch,
            num_batches=num_batches,
            trim_ratio=trim_ratio,
            seed=seed,
        )
        results.append(res)
        by_key[key] = res
        return res

    # 1. Validation benchmarks: H2 eq, H2 stretched (BS-UHF), LiH CAS(4e,4o)
    _run_case(
        "h2_eq",
        name="H2_eq",
        atom="H 0 0 0; H 0 0 0.735",
        charge=0,
        spin=0,
        basis="sto-3g",
        ncas=2,
        nelecas=(1, 1),
        method="RHF",
        spin_label="singlet",
        shots=2048,
        reps=2,
        num_batches=1,
        samples_per_batch=32,
        trim_ratio=1.0,
        compute_full_fci=True,
    )
    _run_case(
        "h2_stretched_rhf",
        name="H2_stretched_2.0A",
        atom="H 0 0 0; H 0 0 2.0",
        charge=0,
        spin=0,
        basis="sto-3g",
        ncas=2,
        nelecas=(1, 1),
        method="RHF",
        spin_label="singlet",
        shots=2048,
        reps=2,
        num_batches=1,
        samples_per_batch=32,
        trim_ratio=1.0,
        compute_full_fci=True,
    )
    _run_case(
        "h2_stretched_bsuhf",
        name="H2_stretched_2.0A",
        atom="H 0 0 0; H 0 0 2.0",
        charge=0,
        spin=0,
        basis="sto-3g",
        ncas=2,
        nelecas=(1, 1),
        method="BS-UHF",
        spin_label="singlet",
        shots=2048,
        reps=2,
        num_batches=1,
        samples_per_batch=32,
        trim_ratio=1.0,
        compute_full_fci=True,
    )
    _run_case(
        "lih",
        name="LiH",
        atom="Li 0 0 0; H 0 0 1.595",
        charge=0,
        spin=0,
        basis="sto-3g",
        ncas=4,
        nelecas=(2, 2),
        method="RHF",
        spin_label="singlet",
        shots=4096,
        reps=3,
        num_batches=2,
        samples_per_batch=16,
        trim_ratio=0.8,
    )
    _run_case(
        "lih_full",
        name="LiH_full",
        atom="Li 0 0 0; H 0 0 1.595",
        charge=0,
        spin=0,
        basis="sto-3g",
        ncas=6,
        nelecas=(2, 2),
        method="RHF",
        spin_label="singlet",
        shots=4096,
        reps=4,
        num_batches=4,
        samples_per_batch=64,
        trim_ratio=0.75,
        compute_full_fci=True,
    )

    # 2. Maekawa et al. (arXiv:2607.05786) & Kumar et al. (arXiv:2611.04496)
    #    CYP450 Fe-oxo core [FeO]2+ in CAS(8e,6o) across singlet (RHF & BS-UHF), triplet, quintet
    feo_geom = "Fe 0 0 0; O 0 0 1.65"
    _run_case(
        "feo_singlet_rhf",
        name="[FeO]2+",
        atom=feo_geom,
        charge=2,
        spin=0,
        basis="6-31g",
        ncas=6,
        nelecas=(4, 4),
        method="RHF",
        spin_label="singlet",
        shots=4096,
        reps=4,
        num_batches=4,
        samples_per_batch=64,
        trim_ratio=0.75,
    )
    _run_case(
        "feo_singlet_bsuhf",
        name="[FeO]2+",
        atom=feo_geom,
        charge=2,
        spin=0,
        basis="6-31g",
        ncas=6,
        nelecas=(4, 4),
        method="BS-UHF",
        spin_label="singlet",
        shots=4096,
        reps=4,
        num_batches=4,
        samples_per_batch=64,
        trim_ratio=0.75,
    )
    _run_case(
        "feo_triplet_rohf",
        name="[FeO]2+",
        atom=feo_geom,
        charge=2,
        spin=2,
        basis="6-31g",
        ncas=6,
        nelecas=(5, 3),
        method="ROHF",
        spin_label="triplet",
        shots=4096,
        reps=4,
        num_batches=4,
        samples_per_batch=48,
        trim_ratio=0.75,
    )
    _run_case(
        "feo_quintet_rohf",
        name="[FeO]2+",
        atom=feo_geom,
        charge=2,
        spin=4,
        basis="6-31g",
        ncas=6,
        nelecas=(6, 2),
        method="ROHF",
        spin_label="quintet",
        shots=4096,
        reps=4,
        num_batches=2,
        samples_per_batch=16,
        trim_ratio=0.8,
    )

    # 3. Minimal thiolate-ligated Compound I core [Fe(SH)(O)]2+ doublet vs quartet (CAS(7e,6o))
    fesho_geom = "Fe 0 0 0; O 0 0 1.65; S 0 0 -2.30; H 0.9 0 -2.80"
    _run_case(
        "fesho_doublet",
        name="[Fe(SH)(O)]2+",
        atom=fesho_geom,
        charge=2,
        spin=1,
        basis="sto-3g",
        ncas=6,
        nelecas=(4, 3),
        method="UHF",
        spin_label="doublet",
        shots=4096,
        reps=4,
        num_batches=4,
        samples_per_batch=64,
        trim_ratio=0.75,
    )
    _run_case(
        "fesho_quartet",
        name="[Fe(SH)(O)]2+",
        atom=fesho_geom,
        charge=2,
        spin=3,
        basis="sto-3g",
        ncas=6,
        nelecas=(5, 2),
        method="UHF",
        spin_label="quartet",
        shots=4096,
        reps=4,
        num_batches=4,
        samples_per_batch=48,
        trim_ratio=0.75,
    )

    # 4. Representative CYP substrate / ligand organic active-space benchmarks CAS(6e,6o)
    imidazole_geom = """
    N  0.0000  1.1500  0.0000
    C  1.1000  0.3500  0.0000
    N  0.6800 -0.9200  0.0000
    C -0.6800 -0.9200  0.0000
    C -1.1000  0.3500  0.0000
    H  0.0000  2.1600  0.0000
    H  2.1300  0.6800  0.0000
    H -1.3300 -1.7800  0.0000
    H -2.1300  0.6800  0.0000
    """
    _run_case(
        "imidazole",
        name="Imidazole_CYP_ligand",
        atom=imidazole_geom,
        charge=0,
        spin=0,
        basis="sto-3g",
        ncas=6,
        nelecas=(3, 3),
        method="RHF",
        spin_label="singlet",
        shots=4096,
        reps=4,
        num_batches=4,
        samples_per_batch=64,
        trim_ratio=0.75,
    )

    phenol_geom = """
    C  0.0000  1.3960  0.0000
    C  1.2090  0.6980  0.0000
    C  1.2090 -0.6980  0.0000
    C  0.0000 -1.3960  0.0000
    C -1.2090 -0.6980  0.0000
    C -1.2090  0.6980  0.0000
    O  0.0000  2.7600  0.0000
    H  0.9000  3.1000  0.0000
    H  2.1480  1.2400  0.0000
    H  2.1480 -1.2400  0.0000
    H  0.0000 -2.4800  0.0000
    H -2.1480 -1.2400  0.0000
    H -2.1480  1.2400  0.0000
    """
    _run_case(
        "phenol",
        name="Phenol_CYP_substrate",
        atom=phenol_geom,
        charge=0,
        spin=0,
        basis="sto-3g",
        ncas=6,
        nelecas=(3, 3),
        method="RHF",
        spin_label="singlet",
        shots=4096,
        reps=4,
        num_batches=4,
        samples_per_batch=64,
        trim_ratio=0.75,
    )

    spin_gaps = [
        compute_spin_gap(by_key["feo_singlet_bsuhf"], by_key["feo_triplet_rohf"]),
        compute_spin_gap(by_key["feo_singlet_bsuhf"], by_key["feo_quintet_rohf"]),
        compute_spin_gap(by_key["feo_triplet_rohf"], by_key["feo_quintet_rohf"]),
        compute_spin_gap(by_key["fesho_doublet"], by_key["fesho_quartet"]),
    ]

    payload: dict[str, Any] = {
        "metadata": {
            "pipeline": "CytoQ-ADMET Active-Space SQD",
            "literature_references": LITERATURE_REFERENCES,
            "backend_mode": backend_mode,
            "seed": seed,
            "hartree_to_kcal_mol": HARTREE_TO_KCAL_MOL,
            "total_runtime_seconds": float(time.perf_counter() - t_suite),
        },
        "benchmarks": [asdict(r) for r in results],
        "spin_gaps": spin_gaps,
        "descriptors": [summarize_sqd_descriptors(r) for r in results],
    }

    if output_path is not None:
        out_file = Path(output_path)
        out_file.parent.mkdir(parents=True, exist_ok=True)
        out_file.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    return payload


if __name__ == "__main__":
    default_out = (
        Path(__file__).resolve().parent.parent / "artifacts" / "sqd_benchmarks.json"
    )
    summary = run_cyp_sqd_benchmarks(output_path=default_out, backend_mode="aer", seed=42)
    print(f"Wrote {default_out} in {summary['metadata']['total_runtime_seconds']:.2f}s")
    for item in summary["descriptors"]:
        print(
            f"  {item['name']:22s} | {item['spin_label']:8s} | {item['reference_method']:6s} | "
            f"{item['active_space']:10s} | E_HF={item['e_hf_ha']:12.6f} | "
            f"E_SQD={item['e_sqd_ha']:12.6f} | E_corr={item['e_corr_ha']:10.6f} Ha"
        )
    print("Spin gaps:")
    for gap in summary["spin_gaps"]:
        print(
            f"  {gap['system']:15s} | {gap['transition']:38s} | "
            f"dE_SQD={gap['delta_e_sqd_kcal_mol']:8.3f} kcal/mol "
            f"(CASCI={gap['delta_e_casci_kcal_mol']:8.3f})"
        )
