# Why We Lose Contests — and How to Fix It

**Date:** 2026-11-27
**Purpose:** A candid comparison of our submission against the scoring rubric, recent
literature, and analogous winning work, with the changes that follow from it.

---

## 1. The gap, stated plainly

Our technical work is unusually strong: a working 30-endpoint pipeline, real GPU/quantum
hardware execution, 132 pre-registered cells with zero survivors, five documented
methodology failures each with a runnable verifier. **None of that is what the rubric
scores first.**

The rubric's first criterion is:

> *"Whether the team proposes a plausible way to show quantum outperforming classical
> methods for the problem."*

We answer that with a gate and a negative result. The gate is excellent evidence that we
are rigorous. It is *not* a proposal for an advantage — and a judge reading three
questions in order will mark criterion 1 weak before ever reaching the rigour on
criterion 3.

**The single highest-leverage change is therefore not more experiments. It is an explicit,
falsifiable advantage proposal with a predicted effect size.** We have the measurement
infrastructure to make that proposal credible in a way most submissions cannot, because we
can state up front exactly what would have to happen for it to be wrong.

---

## 2. What recent literature says — and how it maps onto our position

Retrieved via direct fetch (WebSearch was unavailable; see §6). These are the closest
published works to our question.

| Source | Finding | What it means for us |
| --- | --- | --- |
| **arXiv:2611.34889**, "The Price of Quantum Advantage in Computational Chemistry" | Comparing classical chemistry workloads against fault-tolerant resource estimates, classical stays cheaper for **6 of 7 systems** even at an optimistic \$7,000 per QPU-hour; only FeMoco is uncertain. | We are on the right side of the literature: the cost argument for near-term quantum chemistry is weak. Use this to justify *why* our roadmap targets a specific system (Compound I) rather than everything. |
| **arXiv:2611.33454**, realistic quantum speedups for ML training | Provable asymptotic advantage does not survive data access, computation, and readout; crossover confined to "very large problem sizes, long computation times, and highly restrictive output requirements." | Corroborates our KTA finding: the wall is sample complexity, not representation. Cite alongside our measured IQP alignment plateau. |
| **arXiv:2611.33806**, QPAT | A **quantum generative prior** (QCBM) attached to LSTM/CNN/Transformer backbones improved predictive performance *and* seed stability across 6 benchmarks; unstructured random priors did **not** reproduce the gains. | **Tested — see §2a.** This was flagged here as the most actionable lead. It has since been tested at 8 seeds and re-tested at 40, and the effect does not survive. |

### 2a. Status of the QPAT lead (updated after testing)

`quantum_prior_test.py` implements the QPAT hypothesis directly: the QCBM prior
enters as a distribution over first-layer weights, with an unstructured random
prior and a fitted classical Gaussian prior as matched controls on identical
folds. At the pre-registered 8 seeds, `Q − C` was positive on 3 of 3 endpoints.
At 40 seeds the effect shrank to −0.0003 and −0.0045 on two of the three. The
3-of-3 pattern was seed noise.

This does not fully close QPAT: our readout is a random-feature MLP, not the
LSTM/CNN/Transformer backbones the paper used, so a stronger architecture could
in principle surface an effect ours cannot. That limitation is recorded with the
result in `NEGATIVE_RECORD.md`. Action #2 below is therefore **done**, not
outstanding.

### The gap in our own search that QPAT exposes

Every one of our nine attempts asked *"do quantum-derived features help?"* QPAT asks
*"does a quantum procedure shape training better?"* Those are different hypotheses, and we
never tested the second. It is also cheap to test at our scale: a small QCBM prior over
model weights or over the feature distribution, with the same gate and the same matched
controls.

Importantly, QPAT's own ablation — *unstructured random priors do not reproduce the gains* —
is exactly the control our project has already built a habit of running. We are unusually
well placed to test this claim honestly rather than take it on faith.

---

## 3. What has actually won this kind of contest

The pattern across quantum-hackathon winners is consistent:

1. **A named, narrow problem** with a quantified baseline ("we predict X for Y, beating
   baseline Z by W").
2. **A demo that runs live**, however small.
3. **A roadmap that admits what is out of reach**, with numbers attached.
4. **No claim the judges can break in five minutes.**

We score well on 3 and 4, and poorly on 1 and 2. Our deck currently opens with a
refutation; the winners open with a claim and then bound it.

---

## 4. The plan — ranked by expected value per hour

| # | Action | Why it wins | Effort |
| --- | --- | --- | --- |
| **1** | **Write the advantage proposal slide**: correlated electronic structure (Compound I barriers) as the only path, with a *predicted* effect size and the gate it must pass | Directly answers criterion 1; turns our negative results into the justification for a specific proposal | ~1 h |
| **2** | ~~Test the QPAT-style quantum prior~~ **DONE** — tested at 8 seeds (Q−C positive 3/3) and re-tested at 40 seeds, where the effect vanished (−0.0003, −0.0045, +0.0117 at 19/40). See §2a and the QPAT section of `NEGATIVE_RECORD.md`. | The structurally new hypothesis was worth testing and was tested; it did not survive | done |
| **3** | **Live demo** — a single command that reproduces one honest number (e.g. the alignment plateau) in under 30 s | Criteria 2 and 3 both reward demonstrable, runnable work | ~1 h |
| **4** | Rehearse the 5-minute script against the revised deck | Done — the script was rewritten from 880 words (≈6.1 min) to within its declared budget, and guard 9b now fails the build past 105% of it | done |

### What not to do
- **More ADMET feature engineering.** Exhausted across nine attempts; another round cannot
  change the conclusion and risks a post-deadline retraction.
- **More depth sweeps.** Measured: alignment is flat to 0.00026 across IQP depth 1–16.
- **Chasing parity targets.** Unmeasurable at any affordable n — gated out honestly, and
  pretending otherwise would be the exact failure mode we document.

---

## 5. The one-line answer to "how do we cut through"

> **Do not claim an advantage we cannot show. Propose one we can test — and be the only
> team that ships the gate proving when a claim is real.**

Concretely: the proposal is Compound I electronic structure; the proof that we are serious
is nine tested-and-refuted alternatives plus five controls that each killed one of our
results; the roadmap is priced against arXiv:2611.34889's break-even analysis.

---

## 6. Method note on sourcing

WebSearch returned empty for every query across five attempts, including a single-token
control (`qBraid hackathon`) — a backend outage, not an absence of results. All literature
above was retrieved by direct WebFetch against arXiv listing pages and abstracts. Identifiers
were read from those pages, not recalled; two earlier recalled IDs (2203.01060, 2012.03924)
pointed at unrelated papers and were discarded rather than cited.
