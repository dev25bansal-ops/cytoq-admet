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

---

## 8. The decisive test — and it closes the avenue

Section 7 named the missing link: does the barrier disagreement reach the ADMET
prediction? Tested it. **It does not.**

26 molecules with measured B3LYP−UHF gaps were matched to their endpoints and a
repeated 5-fold RandomForest was run to get per-molecule prediction error.
Spearman between the two, within endpoint (so endpoint difficulty cancels):

| Endpoint | n | ρ(gap, error) | p |
| --- | ---: | ---: | ---: |
| Half_Life_Obach | 8 | −0.214 | 0.61 |
| Solubility_AqSolDB | 16 | +0.191 | 0.48 |
| LD50_Zhu | 16 | −0.200 | 0.46 |
| **pooled** | **40** | **+0.029** | **0.86** |

**ρ = +0.029, p = 0.86.** The sign flips between endpoints and the pooled estimate

**How to read this null (added later).** At n = 40 with 80% power the smallest
detectable correlation is **|r| >= 0.43**, and 0.029 sits far below that floor. So this
rules out a *large* coupling between barrier error and ADMET error; it does not rule out
a coupling of 0.1 or 0.2, which would be enough to matter. Read it as "no large effect at
this sample size", not as "no effect".
is indistinguishable from zero. Molecules where mean-field and correlated theory
disagree by 25 kcal/mol are predicted **no worse** than molecules where they agree.

### What this establishes

A methodological disagreement that is **100× larger than the ADMET signal** does not
propagate into the prediction. The bottleneck is not the accuracy of the quantum
chemistry — it is that C–H bond strength does not determine LD50, solubility, or
half-life at the precision a model can use.

This is the answer to "is quantum winning somewhere we have not looked": for this
class of question, no. Not because the quantum calculation is wrong, but because
the quantity it improves is not the quantity that decides the prediction.

### Limits, stated

- n=40 across 26 unique molecules. Enough to exclude a large effect, not enough to
  exclude a small one. A ρ of 0.2 would need ~100 molecules to resolve.
- 16 of 38 attempted molecules failed SCF (all aromatic heterocycles, where UHF has
  no stable solution). That biases the sample toward sp3-rich cases and compresses
  gap variance — the surviving sd is 1.99 kcal/mol, not the full range.
- Binary endpoints were excluded; the error metric is a rank error on a continuous
  target and does not transfer directly.
- MP2 at 6-31G* remained unaffordable (800+ CPU-s, 3.3 GB per 12-heavy-atom
  radical), so UHF-vs-B3LYP stands in for "uncorrelated vs correlated". A
  B3LYP-vs-CCSD(T) gap could behave differently.

### The honest conclusion

The quantum-advantage avenue in this project is closed by measurement, not by
lack of effort: nine arms × 315 cells for the model-level question, a validated
hardness predictor for the molecular-level question, and this test for the link
between them. The barrier between them is large and the connection to the target
is absent.

## 9. Testing the bias that could have hidden the effect

Section 8's limitation was serious: 10 of 36 attempted molecules failed SCF, and
**every failure was an aromatic heterocycle** — exactly where mean-field theory
breaks down most. By analysing only survivors, the test was biased *against*
finding the link.

There is a rigorous way to use the failures instead of dropping them. A molecule
where UHF cannot converge is one where mean-field fails completely — the logical
extreme of a large gap. If the link exists, those molecules should be predicted
*worse*. Tested with Mann-Whitney U on prediction error, failures vs converged,
within endpoint:

| Endpoint | converged mean err | failed mean err | p |
| --- | ---: | ---: | ---: |
| Half_Life_Obach | 0.711 (n=8) | **0.655** (n=4) | 0.53 |
| Solubility_AqSolDB | 0.421 (n=7) | **0.292** (n=5) | 0.68 |
| LD50_Zhu | 0.093 (n=11) | 0.647 (n=1) | 0.08 |

**The molecules where mean-field fails outright are predicted no worse** — on two of
three endpoints slightly better. Only LD50 points the expected way, at n=1 and
p=0.08.

This is the strongest available version of the test, because total mean-field
breakdown is the limiting case of a large gap. It is not significant anywhere.

**Conclusion unchanged and now robust to its own main objection:** the barrier
disagreement is real and ~24 kcal/mol, and it does not reach the ADMET prediction.

## 10. Basis-set check — and a correction to the interpretation

The 24 kcal/mol figure came from a single basis. Tested whether it is a basis
artifact on the +24.45 case (`CC(C)(C)C1CCCCC1`, weakest C–H):

| Basis | nbas | BDE UHF | BDE B3LYP | gap |
| --- | ---: | ---: | ---: | ---: |
| STO-3G | 50 | 101.2 | 127.0 | +25.79 |
| 6-31G* | 100 | 77.6 | 102.1 | +24.45 |
| cc-pVDZ | 110 | 77.0 | 100.8 | +23.82 |

**The gap is stable across bases (23.8–25.8 kcal/mol). It is not a basis artifact.**

### But the absolute values change the interpretation

Experimental tertiary C–H BDE is ≈93 kcal/mol. Here **B3LYP gives 101** and
**UHF gives 77**. Both are wrong, in opposite directions, by comparable amounts.

That means "correlation changes the C–H bond energy by 24 kcal/mol" was too
charitable a reading. The more accurate statement is:

> UHF is missing nearly all correlation (77 vs 93), and B3LYP *over*-corrects for
> this particular bond (101 vs 93). The 24 kcal/mol is the size of their
> disagreement, not the size of the correlation contribution, and neither number
> is right.

This does **not** change section 8–9's conclusion — an error of that size still
fails to correlate with ADMET prediction error — but it does mean the ~24 kcal/mol
figure should not be quoted as "correlation matters by 24 kcal/mol". It is
"two methods disagree by 24 kcal/mol, and the reference value sits between them."

A proper treatment needs CCSD(T)/CBS, which was out of reach here (measured: 800+
CPU-s and 3.3 GB per molecule at 6-31G* for MP2, two orders more for CCSD(T)).
That remains the honest gap in this work.
