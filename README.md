# CytoQ-ADMET

**Physics-grounded reactivity descriptors for small-data CYP450 metabolism and PK prediction**

2026 Quantum Applications Hackathon — Challenge 1, Excelsior Labs (qBraid / NQAC / Polsky Center — University of Chicago)

---

## Headline Result — a controlled negative

> We built a reproducible hybrid quantum-classical pipeline for six coupled
> ADMET endpoints and tested rigorously whether the quantum components earn
> their place. **They do not, on this data and at this sample size.**
> Matched controls remove both the QRC gain (random-width reservoir) and the
> quantum-chemical descriptor gain (matched target preprocessing).

This repository previously claimed a significant Half-Life improvement
(Δ +0.136, Holm p = 0.009). **That claim is withdrawn** — it was an artifact of
comparing arms trained on differently transformed regression targets.
See [`05_leader_integration/FINAL_FINDINGS.md`](05_leader_integration/FINAL_FINDINGS.md).

### Fair comparison (matched preprocessing, 5 seeds)

| Task | Classical | + QC/SQD | Δ | sd(Δ) |
| --- | ---: | ---: | ---: | ---: |
| Half-Life | 0.451 | 0.448 | −0.004 | 0.026 |
| CYP3A4 | 0.634 | 0.627 | −0.007 | 0.005 |
| CYP2C9 | 0.339 | 0.359 | +0.020 | 0.023 |
| CYP2D6 | 0.639 | 0.642 | +0.004 | 0.033 |
| Clearance Hepatocyte | 0.495 | 0.511 | +0.016 | 0.026 |
| Clearance Microsome | 0.523 | 0.512 | −0.012 | 0.025 |

**No delta is a positive gain larger than its own seed-to-seed standard
deviation.** (CYP3A4 shows a small negative shift, −0.007, sd 0.005, that does
exceed its noise.)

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