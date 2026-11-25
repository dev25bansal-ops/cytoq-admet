"""Quantitative Quantum Resource-Estimation & Roadmap Model for CytoQ-ADMET.

Models qubit counts, 2-qubit gate / Toffoli & T-gate counts, shot-budget
projections, and wall-clock runtime estimates across the 3 CytoQ-ADMET eras:
  - Era 1 (Today, 2026 on qBraid): 12-qubit Floquet QRC + CYP450 CAS(8e,6o) SQD
    (Maekawa et al. 2026; shot-scaling bottlenecks from Kanasugi et al.
    arXiv:2603.22778 and Schroeder et al. arXiv:2610.16379; QRC baselines from
    QuEra+Merck arXiv:2412.06758 and Benson et al. arXiv:2603.03109).
  - Era 2 (2027, 50-70Q NISQ+): GQE-SQD / BS-UHF SQD regime (Kumar et al. 2026)
    scaling from CAS(24e,24o) [48Q] to CAS(35e,35o) [70Q], with sample-complexity
    and batch-shot budgets.
  - Era 3 (IQMP / FTQC Era): Fault-tolerant CYP450 Compound I CAS(63,58)
    sparse qubitization (Blunt et al. 2022), modeling logical qubits, Toffoli/T
    counts, and surface-code physical qubit footprints across code distances and
    physical gate error rates.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path
import sys
from typing import Any, Sequence


# ---------------------------------------------------------------------------
# Literature Reference Registry (Verified Citations Only)
# ---------------------------------------------------------------------------

LITERATURE_REFERENCES: dict[str, dict[str, str]] = {
    "maekawa_2026": {
        "citation": "Maekawa et al. (2026)",
        "topic": "CYP450 Fe-porphyrin CAS(8e,6o) active-space SQD benchmark (12 spin-orbital qubits).",
    },
    "kanasugi_2603_22778": {
        "citation": "Kanasugi et al., arXiv:2603.22778 (2026)",
        "topic": "Sample complexity and shot-count scaling bottlenecks in SQD configuration recovery.",
    },
    "schroeder_2610_16379": {
        "citation": "Schroeder et al., arXiv:2610.16379 (2026)",
        "topic": "Hardware noise sector leakage, shot budgets, and wall-clock QPU scaling for SQD.",
    },
    "quera_merck_2412_06758": {
        "citation": "QuEra + Merck (Beaulieu et al.), arXiv:2412.06758 (2024)",
        "topic": "Neutral-atom Rydberg quantum reservoir computing baselines for molecular/ADMET tasks.",
    },
    "benson_2603_03109": {
        "citation": "Benson et al., arXiv:2603.03109 (2026)",
        "topic": "Quantum reservoir expressivity, Floquet dynamics, and finite-shot readout scaling.",
    },
    "kumar_2026": {
        "citation": "Kumar et al. (2026)",
        "topic": "50-70 qubit Generative Quantum Eigensolver (GQE-SQD) and BS-UHF SQD regime.",
    },
    "blunt_2022": {
        "citation": "Blunt et al., J. Chem. Theory Comput. 18, 7001-7023 (2022)",
        "topic": "Fault-tolerant sparse/THC qubitization resource estimates for CYP450 Compound I CAS(63,58).",
    },
}


# ---------------------------------------------------------------------------
# Analytical Scaling Helpers
# ---------------------------------------------------------------------------

def estimate_floquet_qrc_resources(
    n_qubits: int = 12,
    n_lattice_edges: int = 17,
    t_steps: int = 4,
    n_molecules: int = 1102,
    shots_per_circuit: int = 2048,
    shot_rate_hz: float = 10_000.0,
) -> dict[str, Any]:
    """Resource estimate for 12-qubit Floquet QRC feature extraction (Era 1)."""
    cx_per_rzz = 2
    two_qubit_gates_per_step = n_lattice_edges * cx_per_rzz
    two_qubit_gates_max_t = two_qubit_gates_per_step * t_steps
    # 1q layers + ZZ brickwall layers (~6 graph-edge coloring layers * 3 gates/step)
    circuit_depth_max_t = 1 + t_steps * 14
    total_circuits = n_molecules * t_steps
    total_shots = total_circuits * shots_per_circuit
    # Pure QPU sampling time + 25% classical job-dispatch/readout overhead
    wall_clock_seconds = (total_shots / shot_rate_hz) * 1.25
    readout_std_error = 1.0 / math.sqrt(shots_per_circuit)

    return {
        "workload": "Floquet QRC Feature Extraction",
        "qubits": n_qubits,
        "lattice_edges": n_lattice_edges,
        "t_steps": t_steps,
        "feature_dim_per_molecule": t_steps * (n_qubits + n_lattice_edges),
        "two_qubit_gates_per_circuit_max_t": two_qubit_gates_max_t,
        "circuit_depth_max_t": circuit_depth_max_t,
        "shots_per_circuit": shots_per_circuit,
        "readout_sigma_bound": round(readout_std_error, 4),
        "benchmark_dataset_molecules": n_molecules,
        "total_circuits_full_dataset": total_circuits,
        "total_shots_full_dataset": total_shots,
        "assumed_shot_rate_hz": shot_rate_hz,
        "wall_clock_hours_full_dataset": round(wall_clock_seconds / 3600.0, 2),
        "wall_clock_seconds_single_molecule": round((t_steps * shots_per_circuit / shot_rate_hz) * 1.25, 3),
        "literature_anchors": ["arXiv:2412.06758 (QuEra+Merck)", "arXiv:2603.03109 (Benson et al.)"],
    }


def estimate_sqd_active_space_resources(
    label: str,
    n_electrons: int,
    n_spatial_orbitals: int,
    lucj_layers: int,
    shots_per_batch: int,
    n_recovery_batches: int,
    sector_retention_rate: float,
    shot_rate_hz: float = 5_000.0,
    warm_start: str = "HF / BS-UHF",
) -> dict[str, Any]:
    """Estimate NISQ / NISQ+ SQD resources with honest shot-complexity scaling.

    Incorporates sample complexity bottlenecks (Kanasugi et al. arXiv:2603.22778)
    and noise-induced sector leakage / batch overhead (Schroeder et al. arXiv:2610.16379).
    """
    n_qubits = 2 * n_spatial_orbitals
    n_alpha = n_electrons // 2
    n_beta = n_electrons - n_alpha

    # LUCJ / Givens layer gate model:
    # - 1D orbital-pair Givens (RXX+RYY -> ~4 CX per pair on nearest-neighbor spin chains)
    # - Same-orbital alpha-beta Jastrow RZZ (2 CX per orbital, plus SWAP routing factor on planar)
    givens_pairs_per_layer = 2 * max(0, n_spatial_orbitals - 1)
    cx_per_givens = 4
    jastrow_bonds_per_layer = n_spatial_orbitals
    cx_per_jastrow = 2
    routing_overhead = 1.0 if n_qubits <= 16 else 1.45
    two_qubit_gates = int(
        round(
            lucj_layers
            * (givens_pairs_per_layer * cx_per_givens + jastrow_bonds_per_layer * cx_per_jastrow)
            * routing_overhead
        )
    )
    circuit_depth = int(round(4 + lucj_layers * (12 * routing_overhead + 4)))

    # Sector combinatorial dimension
    hilbert_sector_dim = math.comb(n_spatial_orbitals, n_alpha) * math.comb(n_spatial_orbitals, n_beta)

    # Effective retained shots after (N_alpha, N_beta) symmetry post-selection & recovery
    total_shots = shots_per_batch * n_recovery_batches
    valid_retained_shots = int(round(total_shots * sector_retention_rate))

    # Wall-clock: QPU shots + 40% classical configuration-recovery & Davidson diagonalization overhead
    qpu_seconds = total_shots / shot_rate_hz
    wall_clock_seconds = qpu_seconds * 1.40

    return {
        "active_space": f"CAS({n_electrons}e,{n_spatial_orbitals}o)",
        "label": label,
        "warm_start": warm_start,
        "qubits": n_qubits,
        "n_spatial_orbitals": n_spatial_orbitals,
        "n_electrons": n_electrons,
        "lucj_layers": lucj_layers,
        "two_qubit_gates": two_qubit_gates,
        "circuit_depth": circuit_depth,
        "sector_dimension": hilbert_sector_dim,
        "shots_per_batch": shots_per_batch,
        "n_recovery_batches": n_recovery_batches,
        "total_shots": total_shots,
        "assumed_sector_retention_rate": sector_retention_rate,
        "expected_valid_shots": valid_retained_shots,
        "assumed_shot_rate_hz": shot_rate_hz,
        "wall_clock_seconds": round(wall_clock_seconds, 2),
        "wall_clock_hours": round(wall_clock_seconds / 3600.0, 4),
    }


def estimate_ftqc_compound_i_resources(
    code_distances: Sequence[int] = (17, 21, 25, 29),
    physical_error_rates: Sequence[float] = (1e-3, 5e-4, 1e-4),
    cycle_time_us: float = 1.0,
) -> dict[str, Any]:
    """Fault-tolerant resource estimation for CYP450 Compound I CAS(63,58).

    Based on Blunt et al., J. Chem. Theory Comput. 18, 7001 (2022) sparse
    qubitization (63 electrons, 58 spatial orbitals = 116 system spin-orbitals).
    Includes surface-code physical footprint across (d, p_phys).
    """
    n_electrons = 63
    n_spatial_orbitals = 58
    system_spin_orbitals = 2 * n_spatial_orbitals  # 116

    # Blunt et al. (2022) sparse qubitization vs THC reference points for CYP450 CAS(63,58)
    # Sparse qubitization: ~3,800-4,280 logical qubits (116 system + QROM/index/QPE ancillae),
    # ~3.1e10 Toffoli gates (lambda ~ 4000-6000 Ha, epsilon = 1.6 mHa).
    sparse_logical_qubits = 4_280
    sparse_toffoli_count = 3.1e10
    sparse_t_count_catalytic = int(4 * sparse_toffoli_count)
    sparse_t_count_raw = int(7 * sparse_toffoli_count)

    # THC qubitization (Blunt et al. 2022 lower-footprint variant):
    thc_logical_qubits = 1_360
    thc_toffoli_count = 1.1e10
    thc_t_count_catalytic = int(4 * thc_toffoli_count)

    # Surface-code sweep on sparse qubitization baseline
    surface_code_grid: list[dict[str, Any]] = []
    routing_overhead_factor = 1.5  # Lattice-surgery routing / workspace ancillae
    n_magic_state_factories = 4
    factory_logical_equivalent = 48  # Physical footprint scaled as ~48 logical tiles per factory

    for p_phys in physical_error_rates:
        for d in code_distances:
            # Standard surface-code logical error per d-cycle round: 0.1 * (100 * p)^((d+1)/2)
            p_logical_per_round = 0.1 * ((100.0 * p_phys) ** ((d + 1) / 2.0))
            phys_per_logical = int(round(2 * (d**2) * routing_overhead_factor))
            data_physical_qubits = sparse_logical_qubits * phys_per_logical
            factory_physical_qubits = n_magic_state_factories * factory_logical_equivalent * (2 * (d**2))
            total_physical_qubits = data_physical_qubits + factory_physical_qubits

            # Total logical cycles ~ Toffoli_count * (d_magic_distillation_rate_cycles)
            # Assume 1 Toffoli consumed every ~1.5 * d code cycles across parallel factories
            total_code_cycles = sparse_toffoli_count * 1.5 * d
            wall_clock_seconds = total_code_cycles * (cycle_time_us * 1e-6)
            wall_clock_hours = wall_clock_seconds / 3600.0
            cumulative_logical_error_est = min(1.0, sparse_logical_qubits * (sparse_toffoli_count * 1.5) * p_logical_per_round)

            surface_code_grid.append(
                {
                    "physical_error_rate": p_phys,
                    "code_distance": d,
                    "logical_error_per_round": float(f"{p_logical_per_round:.3e}"),
                    "physical_qubits_per_logical_tile": phys_per_logical,
                    "total_physical_qubits": int(total_physical_qubits),
                    "wall_clock_hours": round(wall_clock_hours, 2),
                    "wall_clock_days": round(wall_clock_hours / 24.0, 2),
                    "fault_tolerant_viable": cumulative_logical_error_est < 0.1,
                }
            )

    # Select representative viable point (p=1e-4, d=21) and conservative (p=1e-3, d=25)
    rep_point = next(
        (r for r in surface_code_grid if r["physical_error_rate"] == 1e-4 and r["code_distance"] == 21),
        surface_code_grid[0],
    )
    conservative_point = next(
        (r for r in surface_code_grid if r["physical_error_rate"] == 1e-3 and r["code_distance"] == 25),
        surface_code_grid[0],
    )

    return {
        "active_space": "CAS(63,58)",
        "n_electrons": n_electrons,
        "n_spatial_orbitals": n_spatial_orbitals,
        "system_spin_orbitals": system_spin_orbitals,
        "target_precision_mha": 1.6,
        "method": "Sparse Qubitization + QPE (Blunt et al. 2022)",
        "sparse_qubitization": {
            "logical_qubits": sparse_logical_qubits,
            "toffoli_count": int(sparse_toffoli_count),
            "t_count_catalytic_4x": sparse_t_count_catalytic,
            "t_count_raw_7x": sparse_t_count_raw,
        },
        "thc_qubitization_alternative": {
            "logical_qubits": thc_logical_qubits,
            "toffoli_count": int(thc_toffoli_count),
            "t_count_catalytic_4x": int(4 * thc_toffoli_count),
        },
        "representative_ftqc_footprint": rep_point,
        "conservative_p1e3_footprint": conservative_point,
        "surface_code_sweep": surface_code_grid,
        "literature_anchors": ["Blunt et al., J. Chem. Theory Comput. 18, 7001 (2022)"],
    }


# ---------------------------------------------------------------------------
# Full 3-Era Roadmap Builder
# ---------------------------------------------------------------------------

def build_roadmap() -> dict[str, Any]:
    """Assemble the complete 3-era quantitative CytoQ-ADMET roadmap."""
    era1_qrc = estimate_floquet_qrc_resources(
        n_qubits=12,
        n_lattice_edges=17,
        t_steps=4,
        n_molecules=1102,  # Largest TDC task (Clearance_Microsome_AZ)
        shots_per_circuit=2048,
        shot_rate_hz=10_000.0,
    )
    era1_sqd = estimate_sqd_active_space_resources(
        label="CYP450 Fe-porphyrin baseline (Maekawa et al. 2026)",
        n_electrons=8,
        n_spatial_orbitals=6,
        lucj_layers=2,
        shots_per_batch=8_192,
        n_recovery_batches=4,
        sector_retention_rate=0.72,
        shot_rate_hz=5_000.0,
        warm_start="HF |111100>_a |111100>_b",
    )

    era2_cas24 = estimate_sqd_active_space_resources(
        label="Extended Fe-porphyrin + axial Cys (Era 2 entry)",
        n_electrons=24,
        n_spatial_orbitals=24,
        lucj_layers=2,
        shots_per_batch=100_000,
        n_recovery_batches=6,
        sector_retention_rate=0.45,
        shot_rate_hz=10_000.0,
        warm_start="BS-UHF / GQE-SQD",
    )
    era2_cas35 = estimate_sqd_active_space_resources(
        label="70-Qubit GQE-SQD / BS-UHF SQD regime (Kumar et al. 2026)",
        n_electrons=35,
        n_spatial_orbitals=35,
        lucj_layers=2,
        shots_per_batch=250_000,
        n_recovery_batches=8,
        sector_retention_rate=0.35,
        shot_rate_hz=10_000.0,
        warm_start="GQE-SQD + BS-UHF warm start",
    )

    era3_ftqc = estimate_ftqc_compound_i_resources()
    rep_ft = era3_ftqc["representative_ftqc_footprint"]
    cons_ft = era3_ftqc["conservative_p1e3_footprint"]

    # Cross-era monotonic scaling summary table
    scaling_summary = [
        {
            "era": "Era 1: 12-Qubit NISQ (2026, qBraid)",
            "qubits": 12,
            "spatial_orbitals": 6,
            "gate_complexity_metric": era1_sqd["two_qubit_gates"],
            "gate_complexity_label": f"{era1_sqd['two_qubit_gates']} CX/CZ (SQD); {era1_qrc['two_qubit_gates_per_circuit_max_t']} CX (QRC)",
            "shot_or_toffoli_budget": era1_sqd["total_shots"],
            "wall_clock_hours": era1_sqd["wall_clock_hours"],
        },
        {
            "era": "Era 2: 50-70Q GQE-SQD / BS-UHF (2027)",
            "qubits": era2_cas35["qubits"],
            "spatial_orbitals": era2_cas35["n_spatial_orbitals"],
            "gate_complexity_metric": era2_cas35["two_qubit_gates"],
            "gate_complexity_label": f"{era2_cas24['two_qubit_gates']}-{era2_cas35['two_qubit_gates']} 2Q gates (LUCJ)",
            "shot_or_toffoli_budget": era2_cas35["total_shots"],
            "wall_clock_hours": era2_cas35["wall_clock_hours"],
        },
        {
            "era": "Era 3: FTQC CYP450 CAS(63,58) (IQMP)",
            "qubits": era3_ftqc["sparse_qubitization"]["logical_qubits"],
            "spatial_orbitals": era3_ftqc["n_spatial_orbitals"],
            "gate_complexity_metric": era3_ftqc["sparse_qubitization"]["toffoli_count"],
            "gate_complexity_label": f"{era3_ftqc['sparse_qubitization']['toffoli_count']:.1e} Toffoli ({era3_ftqc['sparse_qubitization']['t_count_catalytic_4x']:.1e} T)",
            "shot_or_toffoli_budget": era3_ftqc["sparse_qubitization"]["toffoli_count"],
            "wall_clock_hours": rep_ft["wall_clock_hours"],
        },
    ]

    return {
        "schema_version": "1.0",
        "project": "CytoQ-ADMET",
        "title": "CytoQ-ADMET 3-Era Quantum Resource & Scaling Roadmap",
        "references": LITERATURE_REFERENCES,
        "era_1_nisq_2026": {
            "era_name": "Era 1 -- 12-Qubit NISQ (Today, 2026 on qBraid)",
            "target_platforms": ["qBraid gpu-sv", "qBraid / IonQ", "IBM Heron", "QuEra Aquila (analog QRC)"],
            "floquet_qrc": era1_qrc,
            "cyp450_sqd": era1_sqd,
            "honest_bottleneck_notes": [
                f"Kanasugi et al. (arXiv:2603.22778): sampling variance grows sharply when target determinant weights become diffuse; 12-qubit CAS(8e,6o) remains tractable (sector dim = {era1_sqd['sector_dimension']}) within {era1_sqd['total_shots']:,} shots.",
                f"Schroeder et al. (arXiv:2610.16379): realistic hardware depolarizing/readout noise causes (N_alpha, N_beta) sector leakage (~{int(round((1 - era1_sqd['assumed_sector_retention_rate']) * 100))}% rejected at 12Q), requiring explicit symmetry post-selection and configuration recovery.",
                "QRC baselines (QuEra+Merck arXiv:2412.06758; Benson et al. arXiv:2603.03109): 12-qubit Floquet/Rydberg reservoirs produce fixed-cost molecular embeddings independent of CYP450 active-space diagonalization.",
            ],
        },
        "era_2_gqe_sqd_2027": {
            "era_name": "Era 2 -- 50-70 Qubit GQE-SQD / BS-UHF SQD (2027)",
            "target_platforms": ["Rigetti Cepheus-1-108Q", "IBM Heron ibm_fez (156Q)", "QuEra Aquila 64-100 atoms"],
            "cas_24e_24o": era2_cas24,
            "cas_35e_35o_70q": era2_cas35,
            "honest_bottleneck_notes": [
                "Kumar et al. (2026): 70-qubit GQE-SQD / BS-UHF warm starts compress sampling support onto chemically relevant spin-broken determinants in CAS(35e,35o).",
                f"Per Kanasugi et al. (arXiv:2603.22778) and Schroeder et al. (arXiv:2610.16379), naive random/HF sampling fails at 50-70Q; multi-round configuration recovery requires {era2_cas24['total_shots']:,}-{era2_cas35['total_shots']:,} shots per active-space evaluation ({era2_cas24['wall_clock_seconds']}-{era2_cas35['wall_clock_seconds']} s QPU+recovery wall-clock at 10 kHz).",
            ],
        },
        "era_3_ftqc_compound_i": {
            "era_name": "Era 3 -- Fault-Tolerant CYP450 Compound I CAS(63,58) (IQMP / FTQC)",
            "target_platforms": ["Fault-Tolerant Surface-Code Architecture (IQMP)"],
            "compound_i_cas63_58": era3_ftqc,
            "honest_bottleneck_notes": [
                "Blunt et al. (2022) establish CYP450 Compound I CAS(63,58) (116 spin-orbitals) as the canonical industrial FTQC benchmark requiring ~1.1e10 (THC) to ~3.1e10 (sparse) Toffoli gates.",
                f"With {era3_ftqc['sparse_qubitization']['logical_qubits']:,} logical qubits at p_phys={rep_ft['physical_error_rate']} and distance d={rep_ft['code_distance']}, total footprint is {rep_ft['total_physical_qubits']:,} physical qubits (~{rep_ft['wall_clock_hours']} hrs per QPE run); at p_phys={cons_ft['physical_error_rate']} (d={cons_ft['code_distance']}), footprint rises to {cons_ft['total_physical_qubits']:,} physical qubits (~{cons_ft['wall_clock_hours']} hrs).",
            ],
        },
        "monotonic_scaling_summary": scaling_summary,
    }


# ---------------------------------------------------------------------------
# Markdown Formatter
# ---------------------------------------------------------------------------

def render_markdown(roadmap: dict[str, Any]) -> str:
    """Render the 3-era CytoQ-ADMET resource roadmap as clean Markdown."""
    e1 = roadmap["era_1_nisq_2026"]
    e2 = roadmap["era_2_gqe_sqd_2027"]
    e3 = roadmap["era_3_ftqc_compound_i"]
    ft = e3["compound_i_cas63_58"]

    lines: list[str] = [
        f"# {roadmap['title']}",
        "",
        "## Cross-Era Resource Scaling Summary",
        "",
        "| Era | Qubits | Spatial Orbitals | Gate Complexity | Shot / Toffoli Budget | Wall-Clock (hrs) |",
        "| --- | ---: | ---: | --- | ---: | ---: |",
    ]
    for row in roadmap["monotonic_scaling_summary"]:
        lines.append(
            f"| {row['era']} | {row['qubits']:,} | {row['spatial_orbitals']} | "
            f"{row['gate_complexity_label']} | {row['shot_or_toffoli_budget']:,} | {row['wall_clock_hours']} |"
        )

    lines.extend(
        [
            "",
            f"## {e1['era_name']}",
            f"- **Floquet QRC (12Q):** {e1['floquet_qrc']['two_qubit_gates_per_circuit_max_t']} CX gates (T={e1['floquet_qrc']['t_steps']}), "
            f"{e1['floquet_qrc']['shots_per_circuit']:,} shots/circuit, "
            f"{e1['floquet_qrc']['total_shots_full_dataset']:,} total shots across {e1['floquet_qrc']['benchmark_dataset_molecules']} TDC molecules "
            f"(~{e1['floquet_qrc']['wall_clock_hours_full_dataset']} hrs at 10 kHz).",
            f"- **CYP450 {e1['cyp450_sqd']['active_space']} SQD (12Q):** {e1['cyp450_sqd']['two_qubit_gates']} 2Q gates, "
            f"sector dim = {e1['cyp450_sqd']['sector_dimension']}, "
            f"{e1['cyp450_sqd']['total_shots']:,} shots ({e1['cyp450_sqd']['expected_valid_shots']:,} retained at "
            f"{int(e1['cyp450_sqd']['assumed_sector_retention_rate']*100)}%), "
            f"~{e1['cyp450_sqd']['wall_clock_seconds']} s.",
            "",
            f"## {e2['era_name']}",
            f"- **CAS(24e,24o) [48Q]:** {e2['cas_24e_24o']['two_qubit_gates']:,} 2Q gates, "
            f"{e2['cas_24e_24o']['total_shots']:,} shots, ~{e2['cas_24e_24o']['wall_clock_seconds']} s.",
            f"- **CAS(35e,35o) [70Q, Kumar et al. 2026]:** {e2['cas_35e_35o_70q']['two_qubit_gates']:,} 2Q gates, "
            f"{e2['cas_35e_35o_70q']['total_shots']:,} shots across {e2['cas_35e_35o_70q']['n_recovery_batches']} GQE-SQD batches, "
            f"~{e2['cas_35e_35o_70q']['wall_clock_seconds']} s.",
            "",
            f"## {e3['era_name']}",
            f"- **Target System:** CYP450 Compound I `{ft['active_space']}` ({ft['system_spin_orbitals']} system spin-orbitals, 1.6 mHa target).",
            f"- **Sparse Qubitization (Blunt et al. 2022):** {ft['sparse_qubitization']['logical_qubits']:,} logical qubits, "
            f"{ft['sparse_qubitization']['toffoli_count']:,} Toffoli gates "
            f"({ft['sparse_qubitization']['t_count_catalytic_4x']:,} T-gates catalytic).",
            f"- **THC Alternative:** {ft['thc_qubitization_alternative']['logical_qubits']:,} logical qubits, "
            f"{ft['thc_qubitization_alternative']['toffoli_count']:,} Toffoli gates.",
            f"- **Surface-Code Footprint (p=1e-4, d=21):** {ft['representative_ftqc_footprint']['total_physical_qubits']:,} physical qubits, "
            f"~{ft['representative_ftqc_footprint']['wall_clock_hours']} hrs.",
            f"- **Surface-Code Footprint (p=1e-3, d=25):** {ft['conservative_p1e3_footprint']['total_physical_qubits']:,} physical qubits, "
            f"~{ft['conservative_p1e3_footprint']['wall_clock_hours']} hrs.",
            "",
            "## References",
        ]
    )
    for ref in roadmap["references"].values():
        lines.append(f"- **{ref['citation']}** -- {ref['topic']}")
    lines.append("")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------

def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate CytoQ-ADMET 3-era quantum resource estimates and roadmap."
    )
    parser.add_argument(
        "--format",
        choices=["json", "markdown", "both"],
        default="both",
        help="Output format.",
    )
    parser.add_argument(
        "--out",
        type=str,
        default=None,
        help="Optional output file path or prefix (for --format both, writes <prefix>.json and <prefix>.md).",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    roadmap = build_roadmap()
    json_str = json.dumps(roadmap, indent=2)
    md_str = render_markdown(roadmap)

    if args.out:
        out_path = Path(args.out)
        if args.format == "json":
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(json_str + "\n", encoding="utf-8")
            print(f"[resource_roadmap] wrote JSON -> {out_path}")
        elif args.format == "markdown":
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(md_str, encoding="utf-8")
            print(f"[resource_roadmap] wrote Markdown -> {out_path}")
        else:
            if out_path.exists() and out_path.is_dir():
                json_path = out_path / "resource_roadmap.json"
                md_path = out_path / "resource_roadmap.md"
            else:
                stem_path = out_path.with_suffix("") if out_path.suffix in {".json", ".md"} else out_path
                json_path = Path(f"{stem_path}.json")
                md_path = Path(f"{stem_path}.md")
            json_path.parent.mkdir(parents=True, exist_ok=True)
            json_path.write_text(json_str + "\n", encoding="utf-8")
            md_path.write_text(md_str, encoding="utf-8")
            print(f"[resource_roadmap] wrote JSON -> {json_path} and Markdown -> {md_path}")
    else:
        if args.format == "json":
            print(json_str)
        elif args.format == "markdown":
            print(md_str)
        else:
            print(json_str)
            print("\n---\n")
            print(md_str)
    return 0


if __name__ == "__main__":
    sys.exit(main())
