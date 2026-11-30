# CytoQ-ADMET

**A falsification-first protocol for quantum advantage in ADMET prediction**

2026 Quantum Applications Hackathon — Challenge 1, Excelsior Labs (qBraid / NQAC / Polsky Center — University of Chicago)

---

## The proposal

> **Advantage has to come from correlated electronic structure** — Compound I C–H
> abstraction barriers and spin-state energetics a 2D graph cannot express — not
> from re-weighting a fingerprint. We propose that path, ship the five controls any
> claim must pass, and report that every cheaper avenue is already exhausted.

## What we measured, and why it is credible

**1,370 measured cells across 46 artifact-backed rows (45 unique files; 1370 measured cells total).** Of these, 315 are pre-registered. No quantum component beats the classical state of practice on the tested ADMET endpoints. On DYRK1A, fixed-grid PQK exceeds the best of Laplacian, polynomial-3 and RBF by +0.0230 AUC in all 20 partition seeds. Under fully nested family and hyperparameter selection, however, the mean shrinks to +0.0031 on scaffold seeds (9/10, p=0.0107) and +0.00075 on stratified seeds (7/10, p=0.172), failing the pre-registered two-protocol significance rule. A whole-assay holdout is also mixed: PQK is positive on only 7 of 12 eligible assays against either the best classical MKL or tuned LightGBM (descriptive p=0.39). On four ADMET endpoints, the earlier +0.043-vs-RBF result dissolves into kernel diversity: Laplacian recovers 85%, leaving +0.0024 (39 positive seeds of 80, p=0.63). DYRK1A is one ChEMBL QSAR reconstruction, not an ADMET advantage. A whole-assay holdout is also mixed: PQK is positive on only 7/12 eligible assays against either nested comparator, and assay groups share compounds. The separate synthetic QRC positive still fails transfer to real endpoints (10/45 folds, 0/15 on DILI).

### What the project ships

| Contribution | Status |
| --- | --- |
| TDC export, descriptor extraction, SQD benchmarks | Working — 30 endpoints, 70,319 molecules |
| CUDA-Q GPU execution | Working — 3,072 shots from 3 SQD circuits on an RTX 5060 (in-sector by construction, not a validation) |
| Schema validation | 38/38 checks pass |
| QRC as a controlled negative | **Holds** — random-width control (+0.0176) matches the quantum config (+0.0162) |
| Quantum-chemical descriptors improve CYP450 | **Withdrawn** — coverage artifact |
| Quantum kernel (product-state and entangling IQP, depths 1–5) | **No advantage** — see below |
| "Quantum advantage" | **Not claimed** |

### Exhausted search for any quantum advantage

Every cell is counted into a per-battery correction. The 315-cell pre-registered core plus 1,023 later cells give **1,370 total** across 46 artifact-backed rows (45 unique artifact files; QRC fair-tuning and replication are separate rows). No quantum component beats the classical state of practice on the ADMET endpoints. Two bounded positive results remain off that ground. First: an equally tuned 7-qubit reservoir beats classical reservoirs on synthetic nonlinear targets, then **fails transfer** to real endpoints (10/45 folds, 0/15 on DILI). Second: on DYRK1A QSAR, PQK beats the best of Laplacian, polynomial-3 and RBF by +0.0230 AUC in all 20 partition seeds, under fixed-grid selection. With kernel family and hyperparameters both selected inside nested training folds, scaffold mode remains small (+0.0031, 9/10 seeds, p=0.0107) and stratified mode is not significant (+0.00075, 7/10, p=0.172). A whole-assay holdout is mixed: positive on 7/12 assays against both the best classical MKL and tuned LightGBM (descriptive sign p=0.39), with 27/216 multi-assay molecules crossing the active threshold. On four ADMET endpoints, the earlier +0.043-vs-RBF result dissolves into kernel diversity: Laplacian recovers 85%, leaving +0.0024 (39 positive seeds of 80, p=0.63). DYRK1A is one ChEMBL reconstruction, not an ADMET result; whole-assay holdout is positive on only 7/12 assays against the best classical MKL and LightGBM:

| Avenue | Outcome |
| --- | --- |
| QC/SQD reactivity descriptors | null under matched transform — but see `QC_BLOCK_AUDIT.md`: the large artifact's 26 `qm_*` columns are empty |
| Quantum reservoir (Rydberg, Floquet, MI) | null; random-width control removes the gain |
| Real PySCF MP2 correlation energy (324 mols) | **−0.034 to −0.047** |
| H1 low-data inductive bias (116 cells, n=40…640) | negative at every n |
| H2 residual correction | **−0.030**, 7% of cells positive |
| H3 per-feature efficiency | **−0.211**, 0% of cells positive |
| LightGBM / Ridge model families | coin flip |
| Real HF/STO-3G values (6 endpoints, 777 mols) | **−0.018** |
| Quantum kernel, non-entangling | 0 of 17 binary endpoints positive |
| Quantum kernel, **entangling IQP at depths 1–5** | no advantage on any learnable target |

The entangling kernel was tested exactly, not deferred: an IQP circuit is
diagonal after the Hadamards, so its fidelity kernel is computable in
O(samples·2<sup>q</sup>) with no statevector simulation — verified against
Qiskit to 5×10<sup>−15</sup>. Depth is *destructive* on simple targets (−0.11 at
depth 1 to −0.44 at depth 5 on a linear target), and on the one target
learnable at n=600 every depth is negative. Apparent separations at higher
target degree were floor artifacts, caught by a learnability gate and a
random-angle control.

### Reproducing the published positive — and not finding it

The strongest published counter-claim (Benson et al., [arXiv:2603.03109](https://arxiv.org/abs/2603.03109))
reports MI-guided Hamiltonian features beating classical baselines on 8 of 10
TDC ADMET tasks. We reconstructed that method and ran it on 5 repeats × 5
stacked Bemis–Murcko scaffold folds against a matched `Morgan + RBF` baseline:
**0 of 9 tasks improved, mean Δ = −0.0175**, including `CYP3A4` substrate where the
paper reports `0.673` and our reconstruction gives `0.552` alone / `0.684` blended
against a classical `0.699`. Script: `05_leader_integration/quantum_mi_hamiltonian_features.py`.

Authoritative record: [`05_leader_integration/EVERY_ATTEMPT_VERDICT.md`](05_leader_integration/EVERY_ATTEMPT_VERDICT.md).
COMPLETE counted record of all forty-six artifact-backed rows (1370 cells, per-battery table,
what was varied, and what would overturn the negative):
[`05_leader_integration/NEGATIVE_RECORD.md`](05_leader_integration/NEGATIVE_RECORD.md).

### The final experiment: we went looking for where quantum *should* win

The obvious objection to a negative result is "you looked in the wrong place." So
we built a validated predictor of correlation hardness and went to the molecules
where correlated physics dominates.

| Step | Result |
| --- | --- |
| Screen 49,115 molecules for correlation hardness | **sp3 fraction predicts it, ρ = 0.798 held out** on 187 molecules |
| Real HF+MP2 on the top 373 | hardness is a **saturation** effect, not a heteroatom effect |
| C–H barriers, mean-field vs DFT, 26 molecules | **24 kcal/mol**, stable across STO-3G / 6-31G\* / cc-pVDZ |
| Does that disagreement reach the ADMET prediction? | **Not detectable — ρ = 0.03 at n = 40, floor \|r\| ≥ 0.43** |

A property can be computed far more accurately and still be irrelevant to the
endpoint. Molecules where correlated and mean-field theory disagree by 24 kcal/mol
are predicted **no worse** than those where they agree, and molecules where
mean-field fails outright are predicted slightly *better* (Mann–Whitney p = 0.53,
0.68, 0.08).

Full analysis: [`05_leader_integration/HARDNESS_SEARCH.md`](05_leader_integration/HARDNESS_SEARCH.md).

### What was withdrawn

An earlier revision reported three CYP450 inhibition endpoints surviving Holm
correction (CYP2C9 +0.0058, CYP2D6 +0.0074, CYP3A4 +0.0016, all 10/10 repeats).
Those results **reversed sign** when the QC descriptor coverage was completed:

| Endpoint | Δ at 64.9% coverage | Δ at 96.8% coverage |
| --- | ---: | ---: |
| CYP2C9_Veith | +0.0058 (10/10) | **−0.0011** (3/10) |
| CYP2D6_Veith | +0.0074 (10/10) | **−0.0027** (0/10) |
| CYP3A4_Veith | +0.0016 (10/10) | **−0.0014** (2/10) |

The cause: the CV aligns QC features by molecule ID and **silently zero-fills**
any molecule absent from the feature matrix. At 64.9% coverage, roughly a third
of each Veith dataset entered the quantum arm with an all-zero reactivity block,
so the reported "gain" measured coverage asymmetry, not chemistry.

Full analysis: [`05_leader_integration/COVERAGE_CORRECTION.md`](05_leader_integration/COVERAGE_CORRECTION.md).

### Five methodological failures found and documented

Each was caught by a specific control, and each would have produced a false
positive if left unchecked:

1. **Silent endpoint substitution** — TDC's `admet_group` returns CYP2C9 data for
   CYP2C19, and CYP2D6 for CYP1A2, without raising. Detected by suspiciously
   equal row counts.
2. **Pooled-seed bootstrap** — five correlated scaffold splits treated as one
   independent sample, narrowing every CI.
3. **Target-transform mismatch** — one arm trained on `log1p`, the other on raw
   targets; the transform alone moved Half-Life Spearman 0.244 → 0.479.
4. **Feature-coverage asymmetry** — zero-filled missing descriptors made one arm
   half-empty. This one recurred during the pursuit phase as a +0.024 cell at
   25/30 repeats that flipped to −0.012 once the zero-filled molecules were
   dropped.
5. **Small-n subsampling** — a +0.028, 15/15-repeat, Holm-significant cell that
   was an artifact of a training-set cap. Both of the pursuit-phase artifacts
   have runnable verifiers (`verify_h3_artifact.py`,
   `verify_coverage_artifact.py`) that exit 0 only when the artifact is
   confirmed.

`repeated_scaffold_cv.py` refuses any task whose QC coverage is below 95%, and
the pursuit battery drops zero-fill molecules for both arms rather than imputing
them, so failures 4 and 5 cannot recur silently.

---

## Reproduce

### Verify the claim (~4 s, no training)

```bash
python 05_leader_integration/verify_headline_claim.py
python 05_leader_integration/verify_headline_numbers.py   # recompute all 21 figures
python 05_leader_integration/check_doc_claims.py
python 05_leader_integration/check_deck_geometry.py
python 05_leader_integration/smoke_test_batteries.py      # re-run 9 fast batteries (~2 min)
pytest 05_leader_integration/tests/test_headline_claim.py -v
```

### Full test suite (80 tests across all modules)

```bash
# Env B has pytest; it can run every module's tests including Env A's
02_quantum_chemistry_sqd/.venv/Scripts/python.exe -m pytest \
  01_data_baselines/tdc_export/test_tdc_export.py \
  01_data_baselines/classical_anchor/test_classical_anchor.py \
  02_quantum_chemistry_sqd/active_space_sqd/test_active_space_sqd.py \
  02_quantum_chemistry_sqd/reactivity_features/test_reactivity_features.py \
  03_quantum_reservoir_mtl/multitask_head/test_multitask_head.py \
  03_quantum_reservoir_mtl/reservoirs/test_reservoirs.py \
  04_pitch_roadmap/qbraid_runner/test_qbraid_runner.py \
  04_pitch_roadmap/slides_content/test_charts.py \
  05_leader_integration/tests/ -q
```

Expect `80 passed`. (Env A's venv has no pytest, so those two files are run with
the Env B interpreter; they are written to be numpy-version-agnostic.)

### Validate artifacts against the data contract

```bash
python 05_leader_integration/schema_audit.py --root .
```

Expect `38/38 checks passed`.

### Run the demo first (~6 seconds)

One command re-derives every headline number from the committed artifacts, checks
each document against them, and re-measures the project's central negative live.

**Use one of the project's two environments.** A bare `python` may lack numpy and
pandas, and the demo will say so clearly rather than fail silently:

```powershell
01_data_baselines/.venv/Scripts/python.exe 05_leader_integration/demo.py
```

```powershell
02_quantum_chemistry_sqd/.venv/Scripts/python.exe 05_leader_integration/demo.py
```

Either works and both give the same result. Verified on four interpreters: the two
venvs and a system Python 3.14 with the scientific stack; the two bare interpreters
without it print the setup message above.

### Re-run the analysis from scratch

Requires the two environments described below. **Budget about an hour**: the three
steps below take roughly 8 + 25 + 20 minutes on CPU. (An earlier version of this
file said ~30 min, which did not add up -- the step estimates alone sum to 53.)

```bash
# 1. Classical anchor (~8 min)
python 01_data_baselines/classical_anchor/run_baselines.py \
  --artifacts-dir 01_data_baselines/artifacts --n-jobs 4

# 2. Quantum-chemical reactivity descriptors (~25 min on CPU)
python 02_quantum_chemistry_sqd/reactivity_features/extract_qc_features.py \
  --qm-backend pyscf --max-qm-atoms 22

# 3. Multi-task ablations (~15 min measured on CPU, n-bootstrap 500)
python -m multitask_head.evaluate_ablations --n-bootstrap 500   # run from 03_quantum_reservoir_mtl/

# 4. Hardness search (~2 min screen, ~27 min confirm, ~30 min barriers)
python 05_leader_integration/hardness_screen.py      # 49,115 molecules, RDKit only
python 05_leader_integration/hardness_confirm.py     # 373 molecules, real HF+MP2
python 05_leader_integration/hardness_ranked_fit.py  # fit + apply the predictor
python 05_leader_integration/barrier_batch.py        # 26 endpoint molecules, UHF vs B3LYP
python 05_leader_integration/gap_vs_error.py         # does the gap reach the target?
python 05_leader_integration/scf_failure_test.py     # were SCF failures predicted worse?

# 5. SQD ansatz finite-shot audit (~1 min, Env B)
python 05_leader_integration/sqd_ansatz_audit.py     # 225-dim tautology control + 3072-shot SQD

# 6. The quantum battery (26 scripts, ~25 min total; each writes one JSON)
#    Grouped by the question each answers. Any subset can be run alone.
python 05_leader_integration/quantum_pqk_nonlinear.py            # PQK + bandwidth scaling
python 05_leader_integration/quantum_pqk_allin_real.py           # non-oracle baselines + real ADMET MKL
python 05_leader_integration/quantum_cliff_and_qrc_nonlinear.py  # activity cliffs + QRC
python 05_leader_integration/quantum_rydberg_and_mp2_nonlinear.py # analog Rydberg + MP2 regression
python 05_leader_integration/quantum_trainable_vqc_qka.py        # trainable VQC / QKA
python 05_leader_integration/quantum_trig_control_v3.py          # trig-family scaling control
python 05_leader_integration/quantum_lowdata_pqk.py              # low-data regime (n=40..240)
python 05_leader_integration/quantum_residual_boost.py           # cross-fitted residual correction
python 05_leader_integration/quantum_selective_triage.py         # abstention gating
python 05_leader_integration/quantum_active_learning.py          # query strategies
python 05_leader_integration/quantum_mi_hamiltonian_features.py  # reconstruction of arXiv:2603.03109
python 05_leader_integration/quantum_atom_som.py                 # per-atom site of metabolism
python 05_leader_integration/quantum_daft_bbb_nonlinear.py       # 10-qubit DAFT (arXiv:2609.03220)
python 05_leader_integration/quantum_nonunitary_lcu_channel.py   # non-unitary LCU / Kraus
python 05_leader_integration/quantum_graph_attention_qgat.py     # edge-aware QGAT
python 05_leader_integration/quantum_geometric_difference_scan.py # g_CQ across 20 endpoints
python 05_leader_integration/quantum_ensemble_diversity.py       # quantum-in-ensemble diversity
python 05_leader_integration/quantum_property_alignment.py       # property-alignment scan
python 05_leader_integration/quantum_cliff_qm.py                 # cliff test on real QM
```

The hardness pipeline is the newest and least obvious: step 4 will regenerate
`hardness_screen.json`, `hardness_confirm.json`, `hardness_ranked.json`,
`barrier_endpoints.json`, `gap_vs_error.json` and `scf_failure_test.json` in that
order. Timings are measured, not estimated. The barrier step is the slow one — it
runs four SCF calculations per molecule at 6-31G\*.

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
| **CUDA-Q on a local RTX 5060** (WSL2) | Working — 12 Floquet QRC circuits + 3 CYP450 SQD circuits. All 3,072 shots land in the target N+/N- sector, but the circuit uses only particle-number-conserving gates, so this confirms the gate set was applied correctly rather than validating the chemistry. See [`CUDAQ_GPU_TOOLCHAIN.md`](05_leader_integration/CUDAQ_GPU_TOOLCHAIN.md). |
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