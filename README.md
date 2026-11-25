# CytoQ-ADMET

**Physics-grounded reactivity descriptors for small-data CYP450 metabolism and PK prediction**

2026 Quantum Applications Hackathon — Challenge 1, Excelsior Labs (qBraid / NQAC / Polsky Center — University of Chicago)

---

## Headline Result — no effect survives matched controls

> Across **20 independent scaffold splits** with matched preprocessing, **no
> quantum-derived feature block produces an improvement exceeding seed-to-seed
> variation on any of the six ADMET endpoints.**

| Task | Δ | sd(Δ) | Seeds + | Gain above noise? |
| --- | ---: | ---: | :---: | --- |
| Half-Life | +0.017 | 0.019 | 17/20 | no |
| CYP3A4 Substrate | +0.003 | 0.010 | 14/20 | no |
| CYP2C9 Substrate | +0.006 | 0.032 | 11/20 | no |
| CYP2D6 Substrate | −0.009 | 0.025 | 6/20 | no |
| Clearance Hepatocyte | +0.006 | 0.014 | 11/20 | no |
| Clearance Microsome | −0.002 | 0.008 | 9/20 | no |

Half-Life keeps a positive sign in 17 of 20 splits — consistent with a small real
effect — but at +0.017 against sd 0.019 the magnitude is indistinguishable from
noise at this sample size.

### How this number was reached

Every intermediate result in this repository was tested against a matched control
and failed:

| Claim | Peak | Outcome | Killed by |
| --- | ---: | --- | --- |
| QC/SQD → Half-Life | +0.136 | withdrawn → +0.029 → **+0.017 (null)** | target-transform mismatch, then non-independent splits, then a larger split sample |
| QRC → Half-Life | +0.117 | **withdrawn** | random-width control (+0.0176 random vs +0.0162 quantum) and independent splits (+0.0025) |
| QRC harms clearance | −0.030 | **withdrawn** | anchor-cache RNG reuse across tiers |

### What the project does contribute

- A reproducible hybrid pipeline for six coupled ADMET endpoints (38/38 schema
  checks, 47 tests).
- Real hardware execution: CUDA-Q on an RTX 5060 — 12 QRC circuits plus 3 CYP450
  SQD circuits, 3,072/3,072 shots in the correct particle-number sector.
- A documented methodology for why three plausible-looking quantum-ADMET results
  were artifacts, with a control for each failure mode.

Full account: [`05_leader_integration/FINAL_FINDINGS.md`](05_leader_integration/FINAL_FINDINGS.md).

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