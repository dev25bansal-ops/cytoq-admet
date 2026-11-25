# CytoQ-ADMET

**Quantum-Enhanced Multi-Task Metabolism & Pharmacokinetics (PK) Engine for Early Drug Discovery Hit-ID and Lead Selection**

2026 Quantum Applications Hackathon (qBraid / NQAC / Polsky Center — Challenge 1: Excelsior Labs).

---

## Architecture Overview

CytoQ-ADMET models **6 coupled TDC ADMET endpoints** jointly using a 3-track hybrid classical-quantum architecture anchored by `SHARED_CONTRACT.md`:

| Folder | Module | Role |
| --- | --- | --- |
| `01_data_baselines/` | `tdc_export/`, `classical_anchor/` | Official TDC scaffold splits (`seeds 1..5`), SMILES canonicalization, 2048-bit Morgan + 200 RDKit 2D descriptors (`classical_features.npz`), LightGBM/RF/Ridge/MLP baselines (`classical_baselines.json`). |
| `02_quantum_chemistry_sqd/` | `reactivity_features/`, `active_space_sqd/` | ETKDGv3 3D conformers, PySCF / GFN2-xTB electronic & condensed Fukui reactivity + CYP450 SMARTS soft-spots with QW-MTL validity masks (`qc_sqd_features.npz`), and PySCF + `qiskit-addon-sqd` BS-UHF / `CAS(8e,6o)` Fe-oxo SQD benchmarks (`sqd_benchmarks.json`). |
| `03_quantum_reservoir_mtl/` | `reservoirs/`, `multitask_head/` | Neutral-atom Rydberg QRC (`arXiv:2412.06758`), driven-dissipative Floquet QRC (`arXiv:2609.11071v2`), MI-guided 2/3-body Ising Hamiltonian (`arXiv:2603.03109`) -> `qrc_features.npz`; LightGBM-anchored PyTorch QW-MTL (`arXiv:2509.04601`) 5-tier ablation suite, TreeSHAP + grad*input attributions, and paired bootstrap CIs (`ablation_results.json`). |
| `04_pitch_roadmap/` | `slides_content/`, `qbraid_runner/` | 7-slide pitch deck (`DECK_7_SLIDES.md`), speaker script, publication charts (`generate_charts.py`), 12-qubit qBraid QRC+SQD execution harness (`qbraid_execute.py`), and 3-era resource scaling roadmap (`resource_roadmap.py`). |
| `05_leader_integration/` | `schema_audit.py`, `run_cytoq_pipeline.py`, `tests/` | Cross-team artifact contract validator, unified `--mode synthetic` / `--mode live` orchestrator, chart schema adapter, integration tests, and strategic roadmap (`STATUS_AND_ADVICE.md`). |

## Python Environment Separation

Due to an upstream NumPy constraint (`PyTDC 1.1.15` pins `numpy<2.0.0`, while `qiskit-addon-sqd 0.14.1` and `bloqade-analog 0.16.9` require `numpy>=2.1`), data export and quantum execution use isolated environments:

- **Env A (`01_data_baselines/.venv`, Python 3.11, `numpy<2.0`)**: `PyTDC==1.1.15`, `rdkit`, `pandas`, `scikit-learn`, `lightgbm`, `requests`.
- **Env B (`02_quantum_chemistry_sqd/.venv`, Python 3.11, `numpy>=2.1`)**: `pyscf`, `qiskit>=2.0`, `qiskit-addon-sqd`, `qiskit-aer`, `rdkit`, `torch`, `lightgbm`, `scikit-learn`, `shap`, `matplotlib`, `pandas`, `qbraid`, `bloqade-analog`.

## Quickstart

### 1. Run Cross-Team Integration Verification (Synthetic Mode)

Runs all 4 teams end-to-end on a compact 48-molecule multi-task TDC-format workspace inside `05_leader_integration/integration_artifacts/synthetic_run/` without overwriting live artifacts:

```bash
python 05_leader_integration/run_cytoq_pipeline.py --mode synthetic
pytest 05_leader_integration/tests/test_integration.py -v
```

### 2. Validate Existing Artifacts Against `SHARED_CONTRACT.md`

```bash
python 05_leader_integration/schema_audit.py --root E:\qbraid_hackathon
```

### 3. Run Live TDC Benchmarks & qBraid Execution

See `05_leader_integration/STATUS_AND_ADVICE.md` for step-by-step commands to bootstrap Env A (`PyTDC`), complete Env B packages (`torch`, `lightgbm`, `shap`, `matplotlib`, `qbraid`, `bloqade-analog`), run the full 6-task TDC pipeline (`--mode live`), and submit 12-qubit circuits to qBraid.
