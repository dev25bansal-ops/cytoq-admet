"""Active-space Sample-based Quantum Diagonalization (SQD) for CYP450 spin-state and substrate modeling."""

from .sqd_cyp_solver import (
    HARTREE_TO_KCAL_MOL,
    ActiveSpaceHamiltonian,
    SQDSamplerConfig,
    SQDSolveResult,
    build_active_space_hamiltonian,
    build_ansatz_circuit,
    compute_spin_gap,
    run_cyp_sqd_benchmarks,
    sample_bit_array,
    solve_active_space_sqd,
    summarize_sqd_descriptors,
)

__all__ = [
    "HARTREE_TO_KCAL_MOL",
    "ActiveSpaceHamiltonian",
    "SQDSamplerConfig",
    "SQDSolveResult",
    "build_active_space_hamiltonian",
    "build_ansatz_circuit",
    "compute_spin_gap",
    "run_cyp_sqd_benchmarks",
    "sample_bit_array",
    "solve_active_space_sqd",
    "summarize_sqd_descriptors",
]
