# CytoQ-ADMET

**Physics-grounded reactivity descriptors for small-data CYP450 metabolism and PK prediction**

2026 Quantum Applications Hackathon — Challenge 1, Excelsior Labs (qBraid / NQAC / Polsky Center — University of Chicago)

---

## Headline Result

> On **independent scaffold splits** with **matched preprocessing**, adding
> quantum-chemical reactivity descriptors improves **Half-Life Spearman by
> +0.029** (sd 0.013, **5/5 seeds positive**), and **Clearance Hepatocyte by
> +0.012** (sd 0.011, 4/5 seeds). The other four endpoints show no gain above
> seed noise.

| Task | Δ | sd(Δ) | Seeds + | Verdict |
| --- | ---: | ---: | :---: | --- |
| **Half-Life** | **+0.029** | 0.013 | **5/5** | **gain above noise** |
| Clearance Hepatocyte | +0.012 | 0.011 | 4/5 | **gain above noise (marginal)** |
| CYP2C9 Substrate | +0.022 | 0.031 | 3/5 | no |
| CYP2D6 Substrate | +0.005 | 0.010 | 4/5 | no |
| CYP3A4 Substrate | +0.005 | 0.012 | 4/5 | no |
| Clearance Microsome | +0.001 | 0.005 | 3/5 | no |

Per-seed Half-Life deltas: +0.013, +0.021, +0.031, +0.031, +0.049.

### Two corrections this result depends on

1. **The TDC `admet_group` protocol ships one fixed test set per task**, so the
   original "5 seeds" evaluated the same molecules five times. We regenerate
   independent Bemis–Murcko splits per seed
   ([`resplit_independent_seeds.py`](05_leader_integration/resplit_independent_seeds.py)).
2. **The arms were originally trained on differently transformed targets**
   (`log1p` vs z-scored). The corrected comparison uses `log1p` in both
   ([`fair_comparison_independent.py`](05_leader_integration/fair_comparison_independent.py)).

An earlier revision of this repository claimed +0.136 with Holm p = 0.009. That
figure was inflated roughly 4× by these two defects and is **withdrawn**. The
controlled effect is **+0.029**.

### Mechanistic support

The QC features most correlated with Half-Life are CYP450 soft-spot descriptors,
not size proxies — `cyp_s_oxidation_score` ρ=−0.221,
`cyp_n_dealkylation_score` ρ=+0.200, `rdkit_gasteiger_q_std` ρ=−0.249 — with
chemically sensible signs.

**Caveat that travels with the number:** +0.029 is far below the minimum
detectable effect (0.24) for a single split. It is visible only because it
replicates across five independent splits. This is not a quantum-advantage claim.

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