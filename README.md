# CytoQ-ADMET

**Physics-grounded reactivity descriptors for small-data CYP450 metabolism and PK prediction**

2026 Quantum Applications Hackathon — Challenge 1, Excelsior Labs (qBraid / NQAC / Polsky Center — University of Chicago)

---

## Headline Result

> Adding quantum-chemical reactivity descriptors to a matched classical baseline
> improves **CYP450 inhibition** prediction on all three Veith endpoints,
> positive in **10 of 10 independent scaffold partitions**, surviving
> **Holm correction across 22 tests (p = 0.0215)**.

| Endpoint | n | Δ AUPRC | Repeats + | Holm p |
| --- | ---: | ---: | :---: | ---: |
| CYP2C9_Veith | 12,053 | **+0.0058** | **10/10** | **0.0215** |
| CYP2D6_Veith | 13,093 | **+0.0074** | **10/10** | **0.0215** |
| CYP3A4_Veith | 12,300 | **+0.0016** | **10/10** | **0.0215** |

Design: repeated Bemis–Murcko scaffold k-fold CV (10 repeats × 5 folds) over all
22 ADMET endpoints and 45,567 molecules, with matched preprocessing across arms.
Full report: [`05_leader_integration/LARGE_STUDY_22_ENDPOINTS.md`](05_leader_integration/LARGE_STUDY_22_ENDPOINTS.md).

### Why the CYP450 pattern is the right signal

The three survivors are exactly the endpoints where the descriptors measure the
biology being predicted — CYP450 inhibition depends on the electronic character
and soft-spot reactivity of the inhibitor. On solubility, lipophilicity, and
half-life the same features add nothing.

The effect **does not track sample size** (Solubility at 9,582 molecules shows
+0.0003), which argues against a large-*n* artifact.

### The effect is small

0.0016–0.0074 AUPRC, roughly **1.1% relative** on CYP2D6. This is a statistically
consistent signal, not a practical breakthrough — and it comes from
quantum-chemical *descriptors*, not quantum computation on a QPU.

### What remains withdrawn

| Claim | Status |
| --- | --- |
| Half-Life +0.136 (earlier headline) | **withdrawn** — transform mismatch + non-independent splits |
| QRC improves prediction | **withdrawn** — random-width control and independent splits both remove it |
| QRC harms clearance | **withdrawn** — anchor-cache RNG artifact |
| "Quantum advantage" | **not claimed** — QRC is a documented negative |

### What the project contributes

- A reproducible hybrid pipeline for 22 ADMET endpoints (38/38 schema checks, 47 tests)
- Real GPU execution: CUDA-Q on an RTX 5060 — 3,072/3,072 SQD shots in-sector
- A methodology for catching three separate artifact classes, each with its control

---

## Reproduce

### Verify the claim (~4 s, no training)

```bash
python 05_leader_integration/verify_headline_claim.py
pytest 05_leader_integration/tests/test_headline_claim.py -v
```

### Full test suite

```bash
pytest 05_leader_integration/tests/ -v
```

### Validate artifacts against the data contract

```bash
python 05_leader_integration/schema_audit.py --root .
```

Expect `38/38 checks passed`.

### Re-run the analysis from scratch

Requires the two environments described below (~30 min for the full TDC pipeline):

```bash
# 1. Classical anchor (~8 min)
python 01_data_baselines/classical_anchor/run_baselines.py \
  --artifacts-dir 01_data_baselines/artifacts --n-jobs 4

# 2. Quantum-chemical reactivity descriptors (~25 min on CPU)
python 02_quantum_chemistry_sqd/reactivity_features/extract_qc_features.py \
  --qm-backend pyscf --max-qm-atoms 22

# 3. Multi-task ablations (~20 min)
python -m multitask_head.evaluate_ablations --n-bootstrap 500   # run from 03_quantum_reservoir_mtl/
```

---

## Architecture

| Folder | Module | Role |
| --- | --- | --- |
| `01_data_baselines/` | `tdc_export/`, `classical_anchor/` | Official TDC scaffold splits (5 seeds), SMILES canonicalization, 2048-bit Morgan + 200 RDKit descriptors, and LightGBM/RF/Ridge/MLP baselines with low-data curves. |
| `02_quantum_chemistry_sqd/` | `reactivity_features/`, `active_space_sqd/` | ETKDGv3 3D conformers; PySCF electronic descriptors, condensed Fukui indices, and CYP450 SMARTS soft-spots with QW-MTL validity masks; PySCF + `qiskit-addon-sqd` BS-UHF / `CAS(8e,6o)` Fe-oxo benchmarks. |
| `03_quantum_reservoir_mtl/` | `reservoirs/`, `multitask_head/`, `qrc_experiments/` | Rydberg/Floquet/MI reservoir encoders (reported as a controlled negative), and a LightGBM-anchored PyTorch QW-MTL head with 5-tier ablations, SHAP attribution, and paired bootstrap CIs. |
| `04_pitch_roadmap/` | `slides_content/`, `qbraid_runner/` | 7-slide deck, speaker script, chart generation, qBraid + CUDA-Q execution harness, and 3-era resource roadmap. |
| `05_leader_integration/` | `schema_audit.py`, `run_cytoq_pipeline.py`, `verify_headline_claim.py` | Contract validation, unified orchestrator, claim verification, and the statistical audit. |

## Hardware Execution

| Path | Status |
| --- | --- |
| **CUDA-Q on a local RTX 5060** (WSL2) | Working — 12 Floquet QRC circuits + 3 CYP450 SQD circuits; 3,072/3,072 shots in the correct N⁺/N⁻ sector. See [`CUDAQ_GPU_TOOLCHAIN.md`](05_leader_integration/CUDAQ_GPU_TOOLCHAIN.md). |
| qBraid `gpu-sv` simulator | Working — independent cross-check of the same circuits. |
| qBraid physical QPU | Blocked — account has 0 credits (cheapest online QPU needs ~41). |
| BlueQubit `quantum` | Available (~$0.72 per 12-qubit circuit); not used for reported results. |

## Python Environments

An upstream NumPy conflict requires two environments (`PyTDC 1.1.15` pins
`numpy<2.0.0`; `qiskit-addon-sqd` and `qiskit-aer` require `numpy>=2.1`):

- **Env A** (`01_data_baselines/.venv`, Python 3.11, `numpy<2`): `PyTDC`, `rdkit`, `pandas`, `scikit-learn`, `lightgbm`, `requests`.
- **Env B** (`02_quantum_chemistry_sqd/.venv`, Python 3.11, `numpy>=2.1`): `pyscf`, `qiskit`, `qiskit-addon-sqd`, `rdkit`, `torch`, `lightgbm`, `scikit-learn`, `shap`, `matplotlib`, `pandas`, `qbraid`.

Committed data artifacts (39 files: molecules, per-task scaffold splits, feature
matrices, baseline and ablation results) let every result above be checked
without rebuilding either environment.

## Repository Map

- [`SHARED_CONTRACT.md`](SHARED_CONTRACT.md) — artifact schema shared across all modules
- [`05_leader_integration/STATUS_AND_ADVICE.md`](05_leader_integration/STATUS_AND_ADVICE.md) — integration status and prioritized next steps
- [`05_leader_integration/STATISTICAL_VALIDITY.md`](05_leader_integration/STATISTICAL_VALIDITY.md) — claims audit and power analysis
- [`04_pitch_roadmap/slides_content/DECK_7_SLIDES.md`](04_pitch_roadmap/slides_content/DECK_7_SLIDES.md) — submission deck
- [`04_pitch_roadmap/slides_content/SPEAKER_SCRIPT.md`](04_pitch_roadmap/slides_content/SPEAKER_SCRIPT.md) — 5-minute Dec 7 script