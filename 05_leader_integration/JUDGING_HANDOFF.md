# The judging room: what to say, and what to concede

**Purpose.** Thirty-three rounds of auditing produced a submission whose claim is much
narrower than the one it started with. This page exists because a narrow claim is only
an asset if the person presenting it knows exactly where it stands and concedes the rest
before a judge finds it.

Read this the morning of judging. It is deliberately short.

---

## 1. The claim, in one sentence

> **Nobody has tested whether correlated electronic-structure descriptors beat
> mean-field descriptors for molecular property prediction. We built the machinery to
> test it, and our own data says the premise is weaker than we assumed — which is why
> the test matters and why we are not promising it will succeed.**

If asked for one number: **2D structure predicts MP2 correlation energy at R² 0.745**
(278 molecules). That is the finding that most changes the story, and it is ours.

---

## 2. The five numbers to have ready

| # | Number | What it is | Why a judge will ask |
| --- | --- | --- | --- |
| 1 | **0.5855 / 0.6148 / 0.7368** | Morgan fingerprint alone, AUC on CYP2C9/3A4/2D6 substrate | "Isn't 2D good enough already?" — Yes, partly. Say so first. |
| 2 | **+0.0021, p = 0.86** | A cheap electronic proxy (Gasteiger) added to Morgan, on 2,661 hERG test molecules | "Could electronics add a little?" — We tested it at adequate power; it added ~nothing. |
| 3 | **R² 0.745, ρ 0.914** | 2D predicting MP2 correlation energy, 278 molecules | The strongest thing we found, and it argues *against* our own proposal. Lead with it. |
| 4 | **1,358 cells / 45 artifact-backed rows** | The negative record | Say "effort, not independent evidence — corrections are within-battery" before anyone asks. |
| 5 | **+0.0031 scaffold; +0.00075 stratified** | Fully nested DYRK1A PQK-vs-best-classical selection | The fixed-grid +0.0230 shrinks when family, bandwidth, and C are selected inside training folds; the two-protocol significance rule is not met. On ADMET, diversity-corrected Δ is +0.0024 (39/80, p=0.63). |

---

## 3. The concession that buys credibility

Every judge who understands the area will ask some version of: *"so is any of this
actually quantum?"*

The answer that works:

> "No. Every circuit here is small enough to simulate exactly on a CPU — no quantum
> hardware was needed for any number in the record. What we built is the evaluation
> apparatus, and the apparatus is what says the obvious versions of the idea don't work."

Do not defend that. Claiming a quantum result we simulated classically is the fastest
way to lose the room.

---

## 4. The three questions you will be asked, and the honest answers

**"Could you have missed a real effect?"**
> "Yes. Across 14 ADMET endpoints the minimum detectable effect ranges 0.014 to 0.082
> AUC, median 0.027. So the accurate claim is that no quantum component produced a gain
> larger than about 0.03 AUC. A real +0.02 would have been invisible to every battery we
> ran."

**"Isn't your baseline weaker than published SOTA?"**
> "For CYP2C9 by about two standard deviations — our seeds span 0.320 to 0.440. The other
> three gaps are several sd wide. A weaker anchor gives the quantum arm more room, not
> less, so this strengthens the negative if anything."

**"Hasn't someone already done this?"**
> "The nearest is SpinAware (arXiv:2611.19049) — it predicts DMRG entropies from UHF at
> 0.027 MAE and runs SQD on IBM hardware to 0.10 kcal/mol spin gaps. That is close to our
> target and it is why our comparison must beat it, not a HOMO–LUMO baseline. The
> specific correlated-vs-mean-field comparison for property prediction is what two arxiv
> sweeps failed to find."

---

## 5. What not to say

- **Do not say "quantum advantage."** The record contains no instance of it, and the one
  positive result fails its transfer test (10/45 folds, 0/15 on DILI).
- **Do not say "2D is blind to reactivity."** We measured the opposite (0.5855, 0.6148, 0.7368).
- **Do not quote the FTQC gate counts** (4,280 qubits, 3.1×10¹⁰ Toffoli). The citation is
  real but the figures could not be verified; they are marked unverified in the roadmap.
- **Do not claim the gate is novel.** Six 2026 papers prescribe the same standard — which
  is better for us: our gate is the field's consensus, implemented.

---

## 6. The live demo

```
01_data_baselines/.venv/Scripts/python.exe 05_leader_integration/demo.py
```

Six seconds. It re-derives 24 headline figures, checks every document against them, and
re-measures the DILI negative on 475 real molecules. If it fails, it says which input is
missing and states "nothing has been measured" — it will not silently print a pass.

Run it once before you walk in, on the machine you will present from.

---

## 7. The one-line close

> "We set out to find quantum advantage in ADMET. We built the apparatus to test it, ran
> 1,358 cells, found nothing that survives matched controls, and then found that the
> premise behind the whole idea — that electronic structure carries what 2D cannot — is
> itself largely false on the only data we could get. That is the result. The proposal is
> the one question the data leaves open."

If a judge pushes on "so you failed?" — that is the answer. The apparatus is the
contribution; the negative is the finding; the narrowed proposal is what remains.
