# CytoQ-ADMET 3-Era Quantum Resource & Scaling Roadmap

## Cross-Era Resource Scaling Summary

| Era | Qubits | Spatial Orbitals | Gate Complexity | Shot / Toffoli Budget | Wall-Clock (hrs) |
| --- | ---: | ---: | --- | ---: | ---: |
| Era 1: 12-Qubit NISQ (2026, qBraid) | 12 | 6 | 104 CX/CZ (SQD); 136 CX (QRC) | 32,768 | 0.0025 |
| Era 2: 50-70Q GQE-SQD / BS-UHF (2027) | 70 | 35 | 673-992 2Q gates (LUCJ) | 2,000,000 | 0.0778 |
| Era 3: FTQC CYP450 CAS(63,58) (IQMP) | 4,280 | 58 | 3.1e+10 Toffoli (1.2e+11 T) | 31,000,000,000 | 271.25 |

## Era 1 -- 12-Qubit NISQ (Today, 2026 on qBraid)
- **Floquet QRC (12Q):** 136 CX gates (T=4), 2,048 shots/circuit, 9,027,584 total shots across 1102 TDC molecules (~0.31 hrs at 10 kHz). *(Audit note: QRC gain was reproduced by a matched random-width control; see `QRC_DIAGNOSIS.md`.)*
- **CYP450 CAS(8e,6o) SQD (12Q):** 104 2Q gates, sector dim = 225, 32,768 shots (23,593 retained at 72%), ~9.18 s. *(Audit note: sector retention is 1.0 by gate construction; at 3,072 shots the rotated XX+YY circuit has 488.8 kcal/mol error while uniform random sampling over the 225-state sector hits 0.00 kcal/mol — see `05_leader_integration/CUDAQ_GPU_TOOLCHAIN.md` and `sqd_ansatz_audit.py`.)*

## Era 2 -- 50-70 Qubit GQE-SQD / BS-UHF SQD (2027)
- **CAS(24e,24o) [48Q]:** 673 2Q gates, 600,000 shots, ~84.0 s.
- **CAS(35e,35o) [70Q, Kumar et al. 2026]:** 992 2Q gates, 2,000,000 shots across 8 GQE-SQD batches, ~280.0 s.

## Era 3 -- Fault-Tolerant CYP450 Compound I CAS(63,58) (IQMP / FTQC)

> **PROVENANCE (audited 2026-11-29, updated).** The citation **is real and correct**:
> Blunt, Camps, Crawford, Izsák, Leontica, Mirani, Moylett, Scivier, Sünderhauf,
> Schopf, Taylor & Holzmann, *"Perspective on the Current State-of-the-Art of Quantum
> Computing for Drug Discovery Applications,"* **J. Chem. Theory Comput. 18, 7001-7023
> (2022)** — verified by volume and page against Crossref. It is a drug-discovery
> perspective, i.e. exactly the right kind of source for a P450 benchmark.
>
> What remains **unverified** is whether the specific numbers below appear in it. The
> full text is paywalled (pubs.acs.org returns 403) and the paper is not in arxiv's
> abstract index, so they could not be checked. An arxiv search across ten independent
> P450 resource-estimate papers (Deka & Zak 2412.01338, Rocca 2403.03502, Caesura
> 2501.06165, Kanasugi 2603.22778, Schroeder 2610.16379, Hennefarth 2611.19728, Koh
> 2611.34889, Rubin 2308.12352) found none reporting a `CAS(63,58)` or an absolute P450
> Toffoli count. The **orbital count is confirmed** by Lee et al., *"Accelerating
> Quantum Computations of Chemistry Through Regularized Compressed Double
> Factorization"* (**arXiv:2212.07957**), which states: *"We demonstrate the
> scalability of our approach by performing RC-DF on the CpdI species of cytochrome
> P450 with 58 orbitals."* That is 58 orbitals for CpdI specifically -- the electron
> count (63) and every gate total remain unsupported by any source found.
>
> **Before quoting any gate or qubit figure below in a submission, open the JCTC paper
> and confirm it.** The orbital count is independently supported; these totals are not.

- **Target System:** CYP450 Compound I `CAS(63,58)` (116 system spin-orbitals, 1.6 mHa target).
- **Sparse Qubitization (Blunt et al. 2022 — citation verified, figures not):** 4,280 logical qubits, 31,000,000,000 Toffoli gates (124,000,000,000 T-gates catalytic).
- **THC Alternative:** 1,360 logical qubits, 11,000,000,000 Toffoli gates.
- **Surface-Code Footprint (p=1e-4, d=21):** 5,831,784 physical qubits, ~271.25 hrs.
- **Surface-Code Footprint (p=1e-3, d=25):** 8,265,000 physical qubits, ~322.92 hrs.

## References
- **Maekawa et al. (2026)** -- CYP450 Fe-porphyrin CAS(8e,6o) active-space SQD benchmark (12 spin-orbital qubits).
- **Kanasugi et al., arXiv:2603.22778 (2026)** -- Sample complexity and shot-count scaling bottlenecks in SQD configuration recovery.
- **Schroeder et al., arXiv:2610.16379 (2026)** -- Hardware noise sector leakage, shot budgets, and wall-clock QPU scaling for SQD.
- **QuEra + Merck (Beaulieu et al.), arXiv:2412.06758 (2024)** -- Neutral-atom Rydberg quantum reservoir computing baselines for molecular/ADMET tasks.
- **Benson et al., arXiv:2603.03109 (2026)** -- Quantum reservoir expressivity, Floquet dynamics, and finite-shot readout scaling.
- **Kumar et al. (2026)** -- 50-70 qubit Generative Quantum Eigensolver (GQE-SQD) and BS-UHF SQD regime.
- **Blunt et al., J. Chem. Theory Comput. 18, 7001-7023 (2022)** -- Fault-tolerant sparse/THC qubitization resource estimates for CYP450 Compound I CAS(63,58).
