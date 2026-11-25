# CytoQ-ADMET Shared Engineering Contract

**Hackathon:** 2026 Quantum Applications Hackathon (qBraid / NQAC / Polsky Center — Challenge 1: Excelsior Labs)
**Deadline:** Dec 2, 2026 (11:59 PM CT)
**Working Root:** `E:\qbraid_hackathon`

## 1. Strict Folder Ownership (No Overlapping Writes)

| Team Folder | Team Lead Agent | Subagent 1 Scope | Subagent 2 Scope |
| --- | --- | --- | --- |
| `01_data_baselines/` | `team1-data-lead` | `01_data_baselines/tdc_export/` | `01_data_baselines/classical_anchor/` |
| `02_quantum_chemistry_sqd/` | `team2-qchem-lead` | `02_quantum_chemistry_sqd/reactivity_features/` | `02_quantum_chemistry_sqd/active_space_sqd/` |
| `03_quantum_reservoir_mtl/` | `team3-qrc-mtl-lead` | `03_quantum_reservoir_mtl/reservoirs/` | `03_quantum_reservoir_mtl/multitask_head/` |
| `04_pitch_roadmap/` | `team4-pitch-lead` | `04_pitch_roadmap/slides_content/` | `04_pitch_roadmap/qbraid_runner/` |
| `05_leader_integration/` | `leader-integrator` | Merges & integrates into `05_leader_integration/`, root `README.md`, tests, and writes `STATUS_AND_ADVICE.md` | — |

## 2. Python Environment Separation (Critical PyPI Constraint)

`PyTDC 1.1.15` pins `numpy<2.0.0`, while `qiskit-addon-sqd 0.14.1` and `bloqade-analog 0.16.9` require `numpy>=2.0` / `>=2.1.0`.
- **Env A (`01_data_baselines/.venv`, Python 3.11):** Data export & classical anchor baselines (`PyTDC`, `rdkit`, `lightgbm`, `scikit-learn`, `pandas`, `numpy<2`).
- **Env B (`02_quantum_chemistry_sqd/.venv` or shared `quantum_env`, Python 3.11):** Quantum chemistry, SQD, QRC, PyTorch/Multi-Task head (`qiskit>=2.0`, `qiskit-addon-sqd`, `pyscf`, `bloqade-analog`, `qbraid`, `torch`, `scikit-learn`, `shap`, `rdkit`, `numpy>=2.1`).

## 3. Canonical Data & Feature Schema

### Target TDC ADMET Tasks (Coupled Metabolism & PK Cluster)
1. `CYP3A4_Substrate_CarbonMangels` (N=667, binary, metric: `auroc`)
2. `CYP2C9_Substrate_CarbonMangels` (N=666, binary, metric: `auprc`)
3. `CYP2D6_Substrate_CarbonMangels` (N=664, binary, metric: `auprc`)
4. `Half_Life_Obach` (N=667, regression, metric: `spearman`)
5. `Clearance_Hepatocyte_AZ` (N=1,020, regression, metric: `spearman`)
6. `Clearance_Microsome_AZ` (N=1,102, regression, metric: `spearman`)

### Shared Artifacts Format
1. **Master Molecules & Splits (`01_data_baselines/artifacts/`):**
   - `molecules_master.csv`: columns `mol_id` (`MOL_00000`...), `canonical_smiles`, `inchikey` (deduplicated across all 6 tasks).
   - `task_<task_name>_seed<1..5>.csv`: columns `mol_id`, `canonical_smiles`, `y` (float/int), `split` (`train` | `valid` | `test`), following official TDC scaffold split (`get_train_valid_split(seed=s, split_type='default')`).
   - `classical_baselines.json`: benchmark scores per task (mean ± std across seeds 1–5) for LightGBM / RandomForest / Ridge / MLP + low-data curves (`0.25`, `0.50`, `0.75`, `1.00` of train).
2. **Classical Feature Matrix (`01_data_baselines/artifacts/classical_features.npz`):**
   - `mol_ids` `(M,)`, `morgan_fp` `(M, 2048)` float32, `rdkit_desc` `(M, 200)` float32, `rdkit_names` `(200,)` str.
3. **Quantum Chemistry & SQD Feature Matrix (`02_quantum_chemistry_sqd/artifacts/qc_sqd_features.npz`):**
   - `mol_ids` `(M,)`, `qc_features` `(M, F_qc)` float32, `qc_mask` `(M, F_qc)` uint8 (1=valid, 0=missing/imputed), `qc_names` `(F_qc,)` str.
   - `sqd_benchmarks.json`: Maekawa-style CYP450 Fe-complex `CAS(8e,6o)` / `BS-UHF` SQD + representative substrate active-space SQD results.
4. **Quantum Reservoir Feature Matrix (`03_quantum_reservoir_mtl/artifacts/qrc_features.npz`):**
   - `mol_ids` `(M,)`, `qrc_rydberg` `(M, D_ryd)` float32, `qrc_floquet` `(M, D_flq)` float32, `mi_hamiltonian` `(M, D_mi)` float32.
5. **Multi-Task Evaluation Outputs (`03_quantum_reservoir_mtl/artifacts/ablation_results.json`):**
   - Strictly comparable TDC scaffold-split scores (5 seeds, mean ± std) across Ablations 1–5 + SHAP attribution + paired bootstrap CIs.
