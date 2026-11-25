# QRC Diagnosis: Negative Result

**Verdict: the QRC contribution is not established. Gains are largely a
dimensionality effect, not quantum reservoir dynamics.**

Date: 2026-11-25
Basis: 17 Floquet configurations × 6 TDC tasks × 5 scaffold seeds.

---

## 1. The control that decides it

`flq_K6_rand6` is a **width control**: six reservoirs of the same output
dimensionality, each with a *different random seed*, concatenated. It contains
no more quantum structure than the baseline reservoir — only more dimensions.

| Config | Macro Δ | Quantum structure |
| --- | ---: | --- |
| `flq_K12_global` (12 qubits) | +0.0239 | yes |
| `flq_K4_global` (4 qubits) | +0.0226 | yes |
| `flq_K8_g100` | +0.0177 | yes |
| **`flq_K6_rand6` (random width control)** | **+0.0176** | **no** |
| `flq_K8_global` (shipped default) | +0.0162 | yes |

The random-width control **beats the shipped 8-qubit configuration**. Whatever
the QRC block contributes, most of it is available from added dimensionality
alone.

Supporting evidence:

- **4 qubits (+0.0226) beats 8 qubits (+0.0162).** If reservoir dynamics were
  capturing molecular structure, more qubits should help. The trend is absent.
- **Every one of 17 configs "helps" Half-Life and essentially nothing else.**
  Twelve different reservoirs converging on one task is not chemistry — it is
  one endpoint's test set being movable.
- **Magnitudes cluster at +0.01 to +0.02**, well below the 0.19–0.24 minimum
  detectable effect at n=134–221.

## 2. A bug was found and fixed during this sweep

The observable-subset experiment (`_obsZ`, `_obsZZ`, `_obsCZZ`) never ran as
designed. The reservoir block was cached **before** the subset slice was
applied, so all three configs silently reused the full 64-column block. They
reported an identical +0.0162, which is how the bug was detected.

Fixed in `sweep_qrc.py`: subsetting now applies on every cache retrieval. The
underlying data is genuinely distinct (Z: 8 cols, std 0.38; ZZ: 28 cols,
std 0.20; C_ZZ: 28 cols, std 0.07).

A second bug stopped the Rydberg sweep: `ryd_D3` overflowed `np.square` in the
statevector propagation and degraded from 104 s to 220 s per seed. The shipped
`qrc_rydberg` artifact is clean (all finite, |values| ≤ 0.876, no dead columns),
so **reported results are unaffected** — but the Rydberg hyperparameter sweep is
incomplete and its configs are not trustworthy.

## 3. What this means for the submission

### Withdraw

- ❌ "QRC improves ADMET prediction."
- ❌ "Quantum reservoir observables capture molecular structure."
- The earlier claim that QRC significantly *harms* clearance — that was the
  pooled-seed bootstrap bug, since withdrawn.

### State instead

> QRC observables are **neutral** on 5 of 6 endpoints. The apparent gain on
> half-life (+0.068, Holm p=0.042) does not survive the random-width control
> (+0.0176 vs +0.0162), so we do not claim it as a quantum effect.

A neutral, well-controlled null is a legitimate and useful contribution. It
directly answers the question the QRC-features-for-ADMET literature leaves open,
and it is more credible to judges than an unsupported positive.

### The defensible positive result remains

The **QC/SQD reactivity features** result is unaffected by any of this: half-life
+0.136, CI [0.050, 0.235], p=0.003, Holm p=0.009, and that tier does not depend
on reservoir dynamics.

## 4. Effective width of the QRC block

The Floquet block has 64 columns but `qrc_floquet` column std ranges show the
C_ZZ columns carry little variance (mean std 0.072 vs 0.203 for ZZ and 0.379 for
Z). The effective rank is therefore well below 64, which is consistent with the
control result — most of the nominal width is noise, and adding dimensions
(independently of their source) provides the small gain seen.

## 5. Recommended follow-up

If QRC is to be claimed as a quantum contribution, it needs an experiment this
study did not run: **a matched-width classical control across all six tasks**,
with the reservoir's dimensions pitched against a random-feature baseline of
identical width, evaluated per seed. Until that exists, QRC stays out of the
headline.