# CytoQ-ADMET Integration Status & Leader Advice

**Date:** 2026-11-25
**Deadline:** Dec 2, 2026 (11:59 PM CT)
**Integration Root:** `E:\qbraid_hackathon\05_leader_integration\`

---

## 0. Live Run Completed (2026-11-25)

The full pipeline has now been executed on **real TDC data**, not synthetic
fixtures. Current state:

| Item | Result |
| --- | --- |
| TDC export | 6 tasks × 5 scaffold seeds, **2,477 unique molecules** |
| Classical features | Morgan-2048 + RDKit-200, shape `(2477, 2248)` |
| QC/SQD reactivity | 54 descriptors per molecule (PySCF HF/STO-3G, ≤22 heavy atoms) |
| QRC observables | Rydberg 55 + Floquet 64 + MI 44 per molecule |
| Ablations | 5 tiers × 6 tasks × 5 seeds complete |
| Schema audit | **38/38 checks passed** |
| Test suite | **46/46 passing** |
| Git | committed as `a8f0e78` (142 files) |

### ⛔ WITHDRAWN — these deltas are not valid

The table that stood here reported +0.036 / +0.052 / +0.024 / **+0.106** for the
four CYP and half-life endpoints and concluded that "quantum-chemical reactivity
features help on the CYP substrate and half-life endpoints."

**That conclusion is retracted.** Every row came from the ablation run in which the
two arms were trained on differently transformed targets, so the gaps measure the
transform rather than chemistry. Ablation 4 (identical head, no quantum features)
reaches 0.2511 on Half-Life against Ablation 5's 0.2505, so the lift is the neural
head. Under matched preprocessing and repeated scaffold folds the deltas are:

| Task | Metric | Δ | Repeats + |
| --- | --- | ---: | :---: |
| CYP3A4 Substrate | auroc | −0.001 | 3/10 |
| CYP2C9 Substrate | auprc | +0.011 | 9/10 |
| CYP2D6 Substrate | auprc | +0.002 | 6/10 |
| Half-Life | spearman | **+0.004** | 6/10 |
| Clearance Hepatocyte | spearman | +0.003 | 8/10 |
| Clearance Microsome | spearman | −0.000 | 5/10 |

Source: `repeated_cv_full.json`. None exceeds its own repeat-to-repeat variation,
none survives Holm across 30 endpoints, and the low-data hypothesis was tested
separately and is negative at every training size (H1, 116 cells). The full record
of what was tested and what killed each claim is `EVERY_ATTEMPT_VERDICT.md`.


### Hardware execution

| Path | Status |
| --- | --- |
| **CUDA-Q, local RTX 5060** | **Working.** 12 Floquet QRC circuits + 3 CYP450 SQD circuits at 1,024 shots; **3,072/3,072** shots landed in the N_α=N_β=4 sector. See `CUDAQ_GPU_TOOLCHAIN.md`. |
| qBraid `gpu-sv` simulator | Working (`qbraid_gpu_sv_live.json`) — independent cross-check |
| qBraid real QPU | **Blocked:** account has 0 credits; cheapest online QPU needs ~41, IonQ ~2,078 |
| BlueQubit `quantum` | Available at ~$0.72 per 12-qubit circuit; not used |

---

## 1. Cross-Team Verification Summary

All four domain modules and the cross-team integration layer pass their test suites:

| Team / Layer | Test Suite | Environment Used | Result |
| --- | --- | --- | --- |
| Team 1 (`01_data_baselines/`) | `test_tdc_export.py` + `test_classical_anchor.py` | `C:\Python314\python.exe` | **17 passed** |
| Team 2 (`02_quantum_chemistry_sqd/`) | `test_reactivity_features.py` + `test_active_space_sqd.py` | `02_quantum_chemistry_sqd\.venv` | **14 passed** |
| Team 3 (`03_quantum_reservoir_mtl/`) | `test_reservoirs.py` + `test_multitask_head.py` | `C:\Python314\python.exe` | **11 passed** |
| Team 4 (`04_pitch_roadmap/`) | `test_charts.py` + `test_qbraid_runner.py` | `C:\Python314\python.exe` | **15 passed** |
| Integration (`05_leader_integration/`) | `tests/test_integration.py` | `C:\Python314\python.exe` + Team 2 `.venv` | **3 passed** |
| End-to-End Synthetic Orchestrator | `run_cytoq_pipeline.py --mode synthetic` | Cross-env (`py314` + `02_.venv`) | **38/38 schema checks passed** (151.51s) |

**Total verified tests passing:** **60 / 60**.

### Integration Deliverables Created
- `E:\qbraid_hackathon\05_leader_integration\schema_audit.py` — Enforces `SHARED_CONTRACT.md` across all CSV, `.npz`, `.json`, and PNG artifacts (shapes, `float32`/`uint8`/`str` dtypes, finite values, matching `mol_id` alignment, binary `qc_mask`, zero cross-split `mol_id` leakage, and Murcko scaffold overlap diagnostics).
- `E:\qbraid_hackathon\05_leader_integration\run_cytoq_pipeline.py` — Unified orchestrator supporting `--mode synthetic` (isolated run into `05_leader_integration/integration_artifacts/synthetic_run/`) and `--mode live` (bridges Env A `numpy<2` and Env B `numpy>=2.1`).
- `E:\qbraid_hackathon\05_leader_integration\tests\test_integration.py` — Contract failure tests, chart schema adapter tests, and full 4-team synthetic pipeline end-to-end test.
- `E:\qbraid_hackathon\README.md` & `E:\qbraid_hackathon\.gitignore`.

---

## 2. Schema Mismatches & Environment Gaps Detected

### A. JSON Schema Mismatch Between Teams 1 & 3 and Team 4 (`generate_charts.py`)
`04_pitch_roadmap/slides_content/generate_charts.py` was written before Team 1's `run_baselines.py` and Team 3's `evaluate_ablations.py` finalized their JSON schemas, causing four parser mismatches if run directly:

1. **Classical Anchor Scores (`classical_baselines.json`):** Team 1 writes `tasks.<task>.models.<model>.full_test_mean` / `full_test_std`, whereas `generate_charts.py` `_parse_score()` checks `mean` / `std` / `test_mean` / `test_std`.
2. **Classical Low-Data Curves (`classical_baselines.json`):** Team 1 nests low-data fractions under `tasks.<task>.models.<model>.fractions.<frac>.test_mean`, whereas `generate_charts.py` looks for `tasks.<task>.low_data`.
3. **Ablation Tiers & Learning Curves (`ablation_results.json`):** Team 3 writes top-level `ablation_tiers.<tier>.tasks.<task>` (with keys `classical_anchor`, `classical_qw_mtl`, `classical_plus_qc_sqd`, `classical_plus_qrc`, `cytoq_mtl_full`) and `learning_curves.<tier>.<frac>.tasks.<task>`. `generate_charts.py` checks `ablations` (not `ablation_tiers`), expects `"ablation_1"` / `"ablation_4"` naming for tier 1/4 normalization, and expects `learning_curves` indexed by `[container][task][frac]` rather than `[tier][frac]["tasks"][task]`.
4. **SHAP Attributions (`ablation_results.json`):** Team 3 writes `shap_attribution` (singular) with `per_task_group_shares` and `raw_lgbm_tree_shap` over the 6 feature groups (`morgan_fp`, `rdkit_desc`, `qc_sqd`, `qrc_rydberg`, `qrc_floquet`, `mi_hamiltonian`), whereas `generate_charts.py` checks `shap` / `shap_attributions` with `feature_groups` and `top_quantum_descriptors`.

**Resolution:** Implemented cleanly inside `05_leader_integration/run_cytoq_pipeline.py` via `adapt_baselines_for_charts()` and `adapt_ablation_for_charts()`, preserving `01_`–`04_` untouched while producing accurate non-mock charts from live/synthetic outputs.

### B. Python Environment & Package Gaps Observed on This Machine
- **`01_data_baselines/.venv` (Env A) does not exist yet:** `PyTDC==1.1.15` (`numpy<2.0.0`) is not currently installed in any environment on this machine. (`export_tdc.py` includes a Harvard Dataverse HTTP fallback that works without `PyTDC`, but official `tdc.benchmark_group.admet_group` splits require Env A with `PyTDC==1.1.15`.)
- **`02_quantum_chemistry_sqd/.venv` (Env B, Python 3.11.9, `numpy 2.4.6`):** Has `pyscf 2.15.1`, `qiskit 2.6.2`, `qiskit-addon-sqd 0.14.1`, `qiskit-aer 0.18.4`, `rdkit 2026.9.2`, `scipy 1.17.1`, `jax 0.10.2`. **Missing in Env B:** `torch`, `lightgbm`, `scikit-learn`, `shap`, `matplotlib`, `pandas`, `qbraid`, `bloqade-analog`.
- **`C:\Python314\python.exe` (Python 3.14.4, `numpy 2.5.4`):** Has `torch`, `lightgbm`, `scikit-learn`, `shap`, `matplotlib`, `pandas`, `rdkit`, `qiskit`, `qiskit-aer`, `pytest`. **Missing:** `pyscf`, `qiskit-addon-sqd`, `qbraid`, `bloqade-analog`, `PyTDC`.
- **`run_cytoq_pipeline.py` bridges this automatically today** by routing Team 2 to `02_quantum_chemistry_sqd/.venv` and Teams 1/3/4 to `C:\Python314\python.exe` (or Env B once unified).

### C. Live Artifact Status (`01_`–`04_`)
- `01_data_baselines/artifacts/`: Empty (`.gitkeep` only) — live TDC export has not been executed yet.
- `02_quantum_chemistry_sqd/artifacts/`: Contains demo `qc_sqd_features.npz` (only 7 demo `MOL_DEMO_*` substrates) and `sqd_benchmarks.json` (full 13-case SQD suite, already ran cleanly in 72.28s!).
- `03_quantum_reservoir_mtl/artifacts/`: Contains `ablation_results.json` from synthetic fallback (`dataset_source: "synthetic"`, `n_molecules: 420`); `qrc_features.npz` has not been generated for live TDC molecules yet.
- `04_pitch_roadmap/slides_content/DECK_7_SLIDES.md`: Contains `[TBD: from ...]` placeholders awaiting live TDC metrics; `charts/` currently holds mock-watermarked previews.

---

## 3. Runtime Scaling Bottlenecks & Strategic Advice (Before Dec 2)

1. **PySCF QM Extraction Across ~2,500–3,000 Unique TDC Molecules:**
   - The 6 TDC tasks total ~4,786 rows (~2,500–3,000 unique canonical molecules after deduplication).
   - Running `extract_qc_features.py --qm-backend pyscf --basis sto-3g` sequentially on all molecules up to 35 heavy atoms takes ~2–8 seconds/molecule (~1.5–6 hours single-threaded), and molecules >28 heavy atoms with `sto-3g` SCF can stall or fail convergence.
   - **Recommendation:**
     - **Option A (Fastest for full coverage):** Install `tblite` (GFN2-xTB) inside WSL2/Linux or conda-forge (`conda install -c conda-forge tblite-python xtb`), which computes HOMO/LUMO/dipole/Fukui in ~50–150 ms/molecule (~3–7 minutes for 2,500 molecules).
     - **Option B (Windows native with existing PySCF):** Set `--max-qm-atoms 22` (or `24`) and `--qm-method hf --basis sto-3g`, or shard `molecules_master.csv` into 4–8 chunks across CPU cores and merge `.npz` rows by `mol_id`. Molecules above `max_qm_atoms` cleanly receive `qc_mask=0` on QM columns while retaining 100% of RDKit 3D shape, Gasteiger, and CYP450 SMARTS soft-spot features (`qc_mask=1`), which the QW-MTL residual gate is explicitly designed to handle.
2. **Classical Baseline Wall-Clock (`run_baselines.py`):**
   - 6 tasks x 5 seeds x 4 fractions x 4 models = **480 model fits**. On Windows, LightGBM/RandomForest with high thread counts can cause OpenMP contention when `MLP` or nested threads run. Use `--n-jobs 2` (or `1`) and expect ~5–8 minutes on full TDC data.
3. **QRC & Multi-Task Head (`extract_qrc_features.py` + `evaluate_ablations.py`):**
   - Exact 10-qubit Rydberg `expm_multiply` + 8-qubit Floquet density matrix propagation on ~2,500 molecules takes ~2–4 minutes (linear in `M`).
   - 5-tier ablation suite across 5 seeds x 4 fractions + 500 bootstrap resamples takes ~5–10 minutes on CPU; it already caches the LightGBM anchor per `(seed, fraction)` across tiers.
4. **qBraid Live Hardware Execution & Pitch Credibility:**
   - Keep `qbraid_execute.py` shots modest (`shots=1024`) and run on `gpu-sv` + at least one real/emulated QPU (`qbraid_ionq` or `ibm_fez`) plus `quera_aquila` AHS spec validation so Slide 6 shows actual qBraid job IDs and bitstring retention rates (`~70–100%` sector retention on 12Q `CAS(8e,6o)`).
   - Once `classical_baselines.json` and `ablation_results.json` are generated from `--mode live`, immediately replace all `[TBD]` cells in `04_pitch_roadmap/slides_content/DECK_7_SLIDES.md` and `SPEAKER_SCRIPT.md`, and regenerate unwatermarked PNGs via `run_cytoq_pipeline.py` (or `generate_charts.py`).

---

## 4. Prioritized Action Plan (Exact Commands)

### Step 1: Bootstrap Env A (`PyTDC`) and Complete Env B (`qbraid` + `bloqade-analog` + ML/Charts)
```bash
# Env A (Python 3.11 with numpy < 2.0 for PyTDC)
uv venv E:\qbraid_hackathon\01_data_baselines\.venv --python 3.11
uv pip install --python E:\qbraid_hackathon\01_data_baselines\.venv\Scripts\python.exe ^
  "numpy>=1.26,<2.0.0" "PyTDC==1.1.15" "rdkit>=2023.9.1" "pandas>=2.0.0,<3.0.0" ^
  "scikit-learn>=1.3.0" "lightgbm>=4.0.0" "scipy>=1.11.0" "requests>=2.31.0"

# Complete Env B (Python 3.11 with numpy >= 2.1) for unified quantum + ML + qBraid execution
uv pip install --python E:\qbraid_hackathon\02_quantum_chemistry_sqd\.venv\Scripts\python.exe ^
  torch scikit-learn lightgbm shap matplotlib pandas qbraid bloqade-analog
```

### Step 2: Run the Live 6-Task TDC Pipeline (End-to-End)
```bash
# Full live run (PyTDC fetch -> classical baselines -> PySCF QC + SQD -> QRC + 5-tier MTL -> Charts -> Schema Audit)
C:\Python314\python.exe E:\qbraid_hackathon\05_leader_integration\run_cytoq_pipeline.py ^
  --mode live ^
  --qm-backend pyscf ^
  --max-qm-atoms 22 ^
  --dry-run-qbraid
```
*(Tip: if PySCF over all ~2,500 molecules is too slow for an initial check, first run `--max-qm-atoms 16` to get a fast live baseline + full QRC/MTL numbers in ~15 minutes, then widen `--max-qm-atoms 24` overnight.)*

### Step 3: Execute Live 12-Qubit Jobs on qBraid
Set `QBRAID_API_KEY` (or `~/.qbraid/qbraidrc`) and run:
```bash
E:\qbraid_hackathon\02_quantum_chemistry_sqd\.venv\Scripts\python.exe ^
  E:\qbraid_hackathon\04_pitch_roadmap\qbraid_runner\qbraid_execute.py ^
  --mode all --backend gpu-sv --shots 1024 ^
  --out E:\qbraid_hackathon\04_pitch_roadmap\qbraid_runner\qbraid_gpu_sv_live.json

E:\qbraid_hackathon\02_quantum_chemistry_sqd\.venv\Scripts\python.exe ^
  E:\qbraid_hackathon\04_pitch_roadmap\qbraid_runner\qbraid_execute.py ^
  --mode sqd --backend qbraid_ionq --shots 1024 ^
  --out E:\qbraid_hackathon\04_pitch_roadmap\qbraid_runner\qbraid_ionq_sqd.json
```

### Step 4: Final Contract Audit & Deck Sync
```bash
C:\Python314\python.exe E:\qbraid_hackathon\05_leader_integration\schema_audit.py ^
  --root E:\qbraid_hackathon ^
  --out-json E:\qbraid_hackathon\05_leader_integration\live_schema_audit_report.json
```
Then populate the `[TBD]` cells in `04_pitch_roadmap/slides_content/DECK_7_SLIDES.md` and `SPEAKER_SCRIPT.md` directly from `01_data_baselines/artifacts/classical_baselines.json`, `03_quantum_reservoir_mtl/artifacts/ablation_results.json`, and `02_quantum_chemistry_sqd/artifacts/sqd_benchmarks.json`.
