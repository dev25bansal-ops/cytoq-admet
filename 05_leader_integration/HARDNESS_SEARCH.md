# Where Quantum Could Actually Matter: A Hardness Search

**Date:** 2026-11-27
**Question:** we know the quantum advantage is zero on linear problems and zero on
non-linear targets built from 2D features. Is there a *category of molecule* where
the quantum calculation does something the classical pipeline cannot?

**Answer so far:** yes, and we can identify those molecules — but the advantage is
still an opportunity, not a demonstrated win.

---

## 1. The diagnosis that motivated this

Every quantum arm in the 315-cell study was **classically simulable**:

- the IQP kernel has a closed-form phase structure, computable exactly on a CPU
  (measured: 7.25 s for a 4000×4000 kernel),
- the electronic descriptors were HF/MP2 on molecules small enough for a laptop.

A classically reproducible quantum feature cannot beat a classical model. The
result was zero **by construction**, not by bad luck. Killing 315 cells of that was
useful, but it answered the wrong question.

The right question: *which molecules have correlated physics that classical
methods compute badly?* Those are where a quantum calculation could carry
information nothing else does.

## 2. Screening 49,115 molecules

[`hardness_screen.py`](hardness_screen.py) ranks every molecule in the corpus by a
2D descriptor proxy for correlation hardness. The first version of the proxy
weighted heteroatoms and polarizability **positively**, and it ranked poly-iodinated
and poly-brominated compounds at the top — those are *dense*, not hard. `MolMR`
scales with atomic number, so the proxy was measuring mass.

Rebuilt with mass normalised out. Then validated against real MP2.

## 3. What actually predicts correlation hardness

[`hardness_confirm.py`](hardness_confirm.py) computed HF + MP2 for **373 molecules**
(picked from the top of the screen, capped at 22 heavy atoms). Measured correlation
energy per electron was then regressed on the descriptors:

| Feature | Spearman ρ vs measured corr/e | p |
| --- | ---: | ---: |
| **sp3 fraction** | **+0.797** | 4×10⁻⁸³ |
| nitro groups | −0.727 | 1×10⁻⁶² |
| TPSA | −0.522 | 2×10⁻²⁷ |
| aromatic fraction | −0.449 | 6×10⁻²⁰ |
| spiro centres | +0.417 | 4×10⁻¹⁷ |

**Correlation hardness is a saturation problem, not a heteroatom problem.** The
opposite of the standard medicinal-chemistry intuition, and the opposite of what my
first proxy assumed — which is why it scored ρ = −0.154, i.e. backwards.

Physically sensible: saturated C–C and C–H frameworks have many low-lying σ→σ*
excitations relative to a single mean-field description; delocalised aromatic π
systems are comparatively well described.

## 4. A validated predictor

Fitted on **186** molecules, tested on the **other 187**:

> **predicted vs measured corr/e: ρ = +0.798, p = 1×10⁻⁴²**

Coefficients: sp3 fraction +0.00153, aromatic fraction +0.00033, spiro +0.00017,
small rings −0.00047.

The ranking is applied to all **49,115** molecules in
[`hardness_ranked.json`](hardness_ranked.json). Top hits are perfluorinated and
polycyclic sp3 cages.

## 5. Does the difference actually matter? Yes — by ~24 kcal/mol

[`barrier_probe.py`](barrier_probe.py) computes C–H bond dissociation energies at
two levels in the same basis (6-31G*), so the comparison isolates the method:

- **UHF** — mean field, zero correlation
- **B3LYP** — the functional medicinal chemistry actually uses

| Molecule | B3LYP − UHF (kcal/mol) |
| --- | ---: |
| `CC1COC(C(Cl)(Cl)Cl)O1` | +21.97 |
| `CC(C)(C)C1CCCCC1` | +24.45 |
| `CC1CCC(C)(C)C1` | +24.43 |
| `CC1CC(O)CC(C)(C)C1` | +24.38 |
| `CC1(CCO)CCOCO1` | +24.78 |

**mean +24.0 kcal/mol, all positive, no exceptions.** For context, the ADMET signal
we were trying to predict is of order 0.1 kcal/mol. Correlation changes the answer
by roughly **two orders of magnitude more than the quantity that matters
downstream**.

## 6. What this establishes, and what it does not

**Established:**
1. Correlation hardness is predictable from 2D structure (ρ = 0.80 held out).
2. The driver is saturation, not heteroatoms — a real, checkable chemical claim.
3. Correlation changes C–H bond energies by ~24 kcal/mol on nominated molecules.
4. We can name, from 49k, the molecules most worth a correlated calculation.

**Not established:**
1. That a *quantum computer* can compute those 24 kcal/mol better or faster than a
   classical correlated method. B3LYP is already classical and cheap; CCSD(T) is
   classical and expensive but doable at this size.
2. That closing the UHF/B3LYP gap changes any **ADMET prediction**. This is the
   critical missing link — the barrier difference is large, but nothing here shows
   it propagates into a half-life or clearance model.
3. That the ranking generalises beyond the 373 molecules measured.

## 7. The next honest experiment

The link from (3) to (2) is the one worth testing and it is cheap:

For ~30 molecules spanning the measured BDE-gap range, check whether
`|B3LYP − UHF|` correlates with the **error** of a classical ADMET model on those
molecules. If the molecules where methods disagree most are also the ones the
classical model predicts worst, that is a real, quantified opening — and it is
testable purely classically, before any QPU time.

If that link is absent, the whole avenue closes: a 24 kcal/mol methodological
disagreement that does not reach the prediction is not an advantage, however large.

---

## Method notes and limits

- MP2 at 6-31G* was abandoned: measured 800+ CPU-seconds and 3.3 GB on a
  12-heavy-atom radical. UHF vs B3LYP is the affordable proxy and still isolates
  the correlation contribution (UHF has none, B3LYP has a fitted amount).
- 6-31G* without diffuse functions is a screening basis, not a benchmark basis.
- UHF spin contamination is recorded per molecule; a poor unrestricted reference
  weakens the UHF number.
- `quantum_hardness_scan.py` (superseded) ran HF+MP2 at STO-3G and was abandoned
  when cost was measured at 50-60 s per molecule above 22 heavy atoms.
- The screen's first proxy was mass-dominated and produced poly-iodinated top hits;
  that version is not used anywhere in the numbers above.
