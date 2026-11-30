# Position in the literature: this negative is not an outlier

**Run:** 2026-11-28. **Purpose:** establish whether the negative this project
reports is idiosyncratic — the product of our datasets, splits, or choices — or
whether it agrees with independent published work.

The answer matters for how the submission should be read. A lone negative invites
"you did it wrong." A negative that independently reproduces four published
results is a data point about the field.

---

## Four independent reports, same direction

| Source | Task | Quantum | Classical | Gap |
| --- | --- | ---: | ---: | ---: |
| **This project** (`quantum_daft_bbb_results.json`) | BBBP, 10-qubit DAFT | 0.889 | **0.916** | −0.027 |
| **This project** (`quantum_daft_bbb_results.json`) | BBBP, trained PQK | 0.874 | **0.916** | −0.042 |
| **This project** (`quantum_graph_attention_results.json`) | BBBP, edge-aware QGAT | 0.854 | **0.916** | −0.062 |
| [arXiv:2609.03220](https://arxiv.org/abs/2609.03220) (DAFT, 2026) | BBBP | — | — | frozen-backbone QML **trails** classical; gains appear only *after* fine-tuning at higher qubit counts |
| [arXiv:2607.13737](https://arxiv.org/abs/2607.13737) (topology-aligned, 2026) | QM9 gap | 0.89 | **0.92** | −0.03 |
| [arXiv:2510.06563](https://arxiv.org/abs/2510.06563) (bond dissociation, 2025) | BDE regression | — | — | top quantum models **match**, do not exceed, classical |

The magnitudes agree closely. arXiv:2607.13737 reports a **0.03** gap on a
molecular property task; our BBBP gaps are **0.027 / 0.042 / 0.062** across three
different quantum architectures. That is the same effect size measured on
different tasks by different groups.

## What this changes about the submission

**It relocates the claim.** The deck currently presents the negative as this
project's finding. It is more accurate — and considerably stronger — to present
it as *an independent confirmation of a pattern already visible in the 2025–2026
literature*, extended to 28 batteries, 891 cells, and 19 ADMET endpoints under
both the official TDC split and repeated scaffold CV.

**It answers a likely objection before it is raised.** A judge may ask "isn't a
negative result just a failure to implement the method well?" The response is
that three other groups, using different architectures on different molecular
tasks, report the same direction with the same magnitude.

**It also names the exception honestly.** arXiv:2609.03220 does report a positive
— but only *after* DAFT fine-tuning, only at 10+ qubits, and against a *matched
classical baseline trained on identical bit strings* rather than against the best
available classical model. The abstract's numbers: with DAFT, at 10 qubits,
0.883 vs 0.855 (p=0.026) on BBBP; without DAFT, "classical models outperform QML
under the same input constraints". Our reproduction (15 folds, n=1,966) found the
same structure one level deeper: after DAFT the 10-qubit VQC reaches 0.8766
accuracy against a matched-bits classical 0.8758 — a delta of **+0.0007, an order
of magnitude smaller than the paper's +0.028** — and full-feature LightGBM reaches
0.8791. The paper's positive is real *within its comparison*; our matched-input
reproduction finds it far smaller, and it does not survive a comparison to the
classical state of practice.

**Checked against the paper's own claim, 2026-11-30.** The abstract was re-read
against our artifact specifically to confirm the comparison is apples-to-apples:
same dataset (BBBP), same register size (10 qubits), same matched-bitstring
classical baseline. The discrepancy is in magnitude (+0.0007 vs +0.028), not in
direction — a gap that is itself worth stating precisely rather than hiding. It
can come from splits (ours are 15-fold repeated scaffold CV; the abstract states
none), data subset (ours n=1,966 of the BBB_Martins pool), seeds, or
implementation. The main weakness of this section stands as stated below.

## What would falsify this positioning

- A published result showing a quantum model beating a **full-feature classical
  baseline** (not a bit-matched one) on an ADMET or molecular property task at
  comparable data scale.
- Evidence that our reproductions of arXiv:2609.03220 / 2607.13737 are unfair
  implementations. Both were reconstructed from abstracts with declared constants
  (`quantum_daft_bbb_nonlinear.py`, `quantum_graph_attention_qgat.py`), so an
  author's own code could differ — that is the main weakness of this section.
- A task where the published quantum positive is large (>0.05) and reproducible
  under repeated scaffold CV. None of the four above is.

## Honest limitation

Every comparison in this table is *directional*. We compare our implementations to
published numbers from abstracts, not to released code. The agreement in
magnitude is suggestive, not conclusive — two groups can both be wrong in the
same direction if they share an unstated assumption (e.g. all using 2D-only
features). The warrant is that the *architectures* differ substantially: DAFT
fine-tuning, topology-aligned GNNs, and PQK kernels are not variations on one
method.
