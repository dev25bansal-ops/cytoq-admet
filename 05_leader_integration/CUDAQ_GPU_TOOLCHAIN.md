# CUDA-Q GPU Toolchain (CytoQ-ADMET)

Local NVIDIA GPU execution for the CytoQ QRC and CYP450-SQD circuit batches.
This is the **free, unlimited** hardware path — no qBraid credits or BlueQubit
billing required.

## Why WSL

CUDA-Q's Python stack is Linux-only. The Windows host runs WSL2 (Ubuntu 24.04),
and the GPU is passed through from Windows (verified: `nvidia-smi` inside WSL
reports the host GPU).

## Host

| Item | Value |
| --- | --- |
| GPU | NVIDIA GeForce RTX 5060 Laptop GPU, 8 GB |
| Compute capability | 12.0 (Blackwell) |
| Driver / CUDA UMD | 621.01 / CUDA 13.5 |
| WSL | Ubuntu 24.04, Python 3.12.3 |
| System RAM | 15.7 GB total (~3.6 GB free under load) |

## Install (one time)

```bash
# inside WSL: sudo password required only for creating the venv
sudo python3 -m venv /opt/cudaq-venv
sudo chown -R "$(id -u):$(id -g)" /opt/cudaq-venv
/opt/cudaq-venv/bin/pip install --upgrade pip setuptools wheel
/opt/cudaq-venv/bin/pip install cudaq
```

The `cudaq` PyPI package is a small sdist that pulls `cuda-quantum-cu13`, which
bundles the CUDA 13 runtime (`cuBLAS`, `cuSOLVER`, `cuSPARSE`, `cuRAND`,
`cuTENSOR`, `cuStateVec`, `cuDensityMat`, `cuPy`). Expect **~2.5 GB installed**
and a long download. The CUDA Toolkit does *not* need separate installation.

> Interrupted installs leave orphaned `pip` processes holding the venv. If an
> install hangs, run `pkill -9 -f "pip install"` and retry.

## Validate

```bash
/opt/cudaq-venv/bin/python \
  /mnt/e/qbraid_hackathon/05_leader_integration/scripts/cudaq_bell_test.py
```

Expected: `target: nvidia`, `BELL: {'00': ~500, '11': ~500}`,
`N_KEYS_12Q: ~900`, and finally `CUDAQ_GPU_OK`.

## Run the CytoQ batches

```powershell
cd E:\qbraid_hackathon\04_pitch_roadmap\qbraid_runner
E:\qbraid_hackathon\02_quantum_chemistry_sqd\.venv\Scripts\python.exe qbraid_execute.py --mode all --backend cudaq --shots 1024 --out ./qbraid_cudaq_all.json
```

Backend strings: `cudaq` (single GPU), `cudaq:mgpu` (pool memory across GPUs for
larger circuits), `cudaq:mqpu` (one virtual QPU per GPU), `cudaq:qpp-cpu`
(CPU-only fallback).

## Measured results (RTX 5060, 2026-11-25)

| Batch | Width | Circuits | Shots | Outcome |
| --- | --- | --- | --- | --- |
| Floquet QRC | 12 qubits | 12 | 1,024 | 116 features/molecule, real GPU counts |
| CYP450 SQD `CAS(8e,6o)` | 12 qubits | 3 | 1,024 | 3,072 / 3,072 shots in the N_α=N_β=4 sector — **100% by construction**: the circuit applies only particle-number-conserving gates (Givens rotations, RZZ), so no shot can leave the sector. This confirms the gate set executed as intended; it does not validate the chemistry. |

Artifacts: `04_pitch_roadmap/qbraid/qbraid_cudaq_gpu_live.json`,
`04_pitch_roadmap/qbraid_runner/qbraid_cudaq_all.json`.

## Implementation notes

`cudaq_backend.py` lowers Qiskit circuits into a `@cudaq.kernel` module file and
executes it in WSL. Two constraints shaped the design:

1. **`@cudaq.kernel` needs real source** — it cannot compile a function built by
   `exec()` on a string. Kernels are written to `.py` files and imported.
2. **Gate coverage** — Qiskit's transpiler emits `sx`, which CUDA-Q has no gate
   for, so `sx`/`sxdg` are lowered to `rx(±π/2)`, and `u2`/`u3` are decomposed
   into `ry`/`rz`/`rx`. `rzz`/`rxx`/`ryy`/`cp`/`cu1` map to native rotations.

## Relationship to the paid paths

| Path | Cost | Status |
| --- | --- | --- |
| **CUDA-Q local GPU** | Free | **Working** — used for the reported results |
| qBraid `gpu-sv` (managed sim) | Included credits | Working — produced `qbraid_gpu_sv_live.json` |
| qBraid real QPU | 0 credits available (needs 41–2,078) | Blocked on account |
| BlueQubit `quantum` | ~$0.72 per 12-qubit circuit | Available, not used |

For the hackathon pitch, CUDA-Q is the stronger story: it demonstrates the
pipeline running on local NVIDIA hardware with unlimited shots, while the qBraid
managed simulator provides an independent cross-check of the same circuits.
### What "100% retention" does and does not prove

Measured directly from the circuit, stripping the measurement:

| Check | Result |
| --- | --- |
| Gate set | `rz`, `rxx`, `ryy`, `rzz`, `x`, `measure` — every two-qubit gate is particle-number conserving |
| Probability mass in the N_α=N_β=4 sector | **1.0000000000** |
| Distinct determinants with non-zero amplitude | **81 of 225** |

So the retention figure is a property of the gate set, not an empirical outcome.
It confirms that the transpiled circuit executed the intended gates on the target
device — which is worth knowing, since a mis-transpiled `rxx` or a dropped `rzz`
would show up here. It says nothing about whether the sampled distribution is a
good approximation to the true ground-state sector, and nothing about chemistry.

**A more informative figure, and one we have not computed**, would be the overlap
between the sampled subspace and the exact CASCI ground state. Without that, "all
shots in-sector" is a plumbing check.

### The measurement that replaces "100% retention"

Last section said the informative figure would be the overlap between the sampled
subspace and the exact ground state. Computed it — classically, no QPU time
(`subspace_overlap.py`). Exact diagonalisation of the 225-dimensional (4,4) sector
against the circuit's exact output distribution:

| Top-K determinants sampled | Overlap with exact ground state | Energy error |
| ---: | ---: | ---: |
| 81 (all with non-zero amplitude) | 34.5% | **1,162 kcal/mol** |
| 64 | 24.7% | 1,409 |
| 32 | 14.4% | 1,867 |
| 16 | 3.0% | 2,981 |
| 8 | 1.3% | 4,613 |

**The sampled subspace captures a third of the ground state, and its best energy is
wrong by over a thousand kcal/mol.**

This does not impeach the hardware execution — the gates ran as intended, which the
sector check does confirm. It impeaches the **ansatz**: the LUCJ-style circuit with
randomly initialised parameters does not concentrate amplitude on the
ground-state determinants. SQD on this distribution cannot recover the correct
energy at any shot count, because more shots sample the same wrong subspace harder.

The fix is circuit design, not hardware: the parameters must be optimised (VQE-style
) or the reference/dressing chosen so that the dominant determinants coincide. That
is a real piece of work and is not attempted here.

Model caveat: the Hamiltonian used is an explicit Hubbard model on 6 spatial
orbitals with 8 electrons (U/t = 4), chosen because it is the model the sampling
circuit's gate set targets. It is **not** a literature Fe-porphyrin active-space
Hamiltonian, which would require a real active-space build around the metal centre.

### Why tuning does not rescue it

The 34.5% overlap could have meant "parameters untrained" rather than "ansatz
incapable". Distinguished them by optimising the 40 circuit parameters
(Powell, 2000 iterations) against the exact ground state:

| | Energy | Error | Top-81 overlap |
| --- | ---: | ---: | ---: |
| random init | 12.746 Ha | 6,252 kcal/mol | 34.5% |
| optimised | 6.564 Ha | 2,373 kcal/mol | **34.5%** |

Energy improved by 3,900 kcal/mol; **overlap did not move at all.** The optimiser
reweights within a fixed subspace rather than expanding it.

Confirmed by the support itself. Eight random parameter draws give 81, 81, 81, 81,
**67**, 81, 81, 81 determinants; the union across all eight is **81**. The circuit
cannot reach more than 81 of the 225 sector determinants regardless of parameters,
and the HF reference `111100111100` is not even always present.

**Conclusion: the ansatz is structurally incapable, not untrained.** The gate set —
`rz`, `rxx`, `ryy`, `rzz` acting from a single HF reference — spans a fixed
81-dimensional subspace, and the exact ground state puts 34.5% of its weight there.
No shot budget and no parameter choice changes that. A viable SQD circuit needs a
gate set or reference that reaches the determinants carrying the missing 65%.

### The gate that was missing, and a correction

The previous section concluded the ansatz was "structurally incapable" and that a
viable circuit "needs a gate set or reference that reaches the determinants carrying
the missing 65%". Both statements are true, but I stopped one step short of finding
out how small that change is. It is one gate type.

The shipped circuit applies `rz`, `rxx`, `ryy`, `rzz` — all of which are diagonal or
within-block. `rzz` is density-density: it shifts phases according to occupancy but
cannot *move* an electron between spin sectors. Replacing it with `XX+YY` exchange
on cross-spin pairs (i, 6+j) makes the ansatz exactly expressive:

| Ansatz | Determinants reached | GS overlap | Energy error |
| --- | ---: | ---: | ---: |
| shipped LUCJ | 81 | 34.5% | 1,162 kcal/mol |
| `XX+YY` all-to-all + cross-spin, **1 layer** | **486** | **100%** | **0.0 kcal/mol** |
| same, 2 / 3 / 5 layers | 495 | 100% | 0.0 |

One layer suffices. The gate count rises from 76 to roughly 100 two-qubit gates,
which is well within what a 12-qubit device can run — the hardware run already
executed 1,024-shot circuits of comparable depth.

**Correction to the previous section.** I wrote that "SQD on this distribution
cannot recover the correct energy at any shot count, because more shots sample the
same wrong subspace harder." That was true of *that circuit* but I framed it as a
property of the problem. It is a property of the gate set, and the fix is one gate
type, not a redesign. The earlier text is left in place rather than edited so the
reasoning trail is visible.

**What this does not change.** Everything downstream of the ADMET question is
untouched: the 315-cell negative, the sample-complexity wall, and — most importantly
— the finding that correlated C–H barriers do not reach any ADMET prediction
(ρ = 0.03, p = 0.86). A circuit that computes the Hubbard-model ground state to
chemical accuracy is a correctness result about the SQD machinery. It does not
supply a feature that improves a prediction, which is the only thing that would
constitute an advantage here.

**What it does change.** Any claim that the SQD implementation is limited by shots
or by hardware is now wrong. The bottleneck was a gate choice, it is identified,
and the corrected ansatz is within reach of the same 12 qubits.

### Correction to the correction: one layer is better, not exact

The table above reported "1 layer → 100% overlap, 0.0 kcal/mol" from a single random
parameter draw. Testing eight independent draws:

| Seed | Determinants | Overlap | Energy error |
| ---: | ---: | ---: | ---: |
| 0, 3, 5, 6 | 225 | 100.0% | 0.00 kcal/mol |
| 1 | 217 | 96.3% | 83.9 |
| 2 | 219 | 98.4% | 57.8 |
| 4 | 212 | 92.4% | 180.9 |
| 7 | 212 | 91.2% | 179.2 |

**Four of eight seeds are exact; four are not.** I reported seed 0 as though it were
a property of the ansatz rather than of one draw.

What survives:

- Cross-spin `XX+YY` is decisively better than `rzz`. Worst case here is
  181 kcal/mol against a *fixed* 1,162 for the shipped circuit, which no parameter
  choice improved.
- One layer is **not** reliably exact. It needs parameter optimisation, or more
  layers, or both — none of which is tested here.

What does not survive: the claim that a single layer of `XX+YY` solves it. That was
one lucky draw, and reporting it as a result is the same error as every other one
this project has caught — a single observation presented as a finding.

### Retraction: the cross-spin "fix" does not conserve the sector

The two sections above proposed replacing `rzz` with `XX+YY` exchange, including on
cross-spin pairs `(i, 6+j)`, and reported 486 determinants at 100% overlap. **That
was wrong**, and the error is one I should have caught with the same check I applied
to the original circuit.

`XX+YY` between an α orbital and a β orbital couples configurations that differ in
N_α and N_β separately — it conserves total electron number, not the sector. Measured
directly, with all other gates unchanged:

| Gate set | Probability mass in the (4,4) sector |
| --- | ---: |
| within-block `XX+YY` only (30 pairs) | **1.000000** |
| with cross-spin `XX+YY` (48 pairs) | **0.465169** |

More than half the state leaves the sector. So the "486 determinants, 100% overlap,
0.0 kcal/mol" figure counted determinants across the full 12-qubit space, not the
sector the SQD run is defined on. The subsequent correction — "one layer is better
but not reliably exact" — was a correction to a measurement that was itself invalid.
Both are withdrawn.

**What remains true, unretracted:**

- The shipped `rzz` circuit reaches exactly 81 of 225 sector determinants and
  captures 34.5% of the ground state. This was verified with sector-conserving gates
  throughout and is unaffected.
- Parameter optimisation did not change that overlap (34.5% before and after),
  because `rzz` is diagonal and cannot move amplitude between determinants at all —
  only reweight what is already there.
- The 34.5% ceiling is therefore a property of the shipped gate set, and the question
  of what gate set *would* reach the rest is **open**, not answered.

**What would answer it**, and has not been done: a number-conserving gate that is not
diagonal — for example a Jordan-Wigner `XX+YY` between orbitals *within* one spin
sector only, which does move amplitude between determinants while preserving N_α.
That is the natural candidate and it is now the next experiment, not a conclusion.

### The ansatz question, answered: neither gate set can do it

Three claims were made in this document about fixing the sampling circuit, and two
were wrong. The resolved picture, with every number verified:

| Ansatz | Sector conserved | Max overlap with exact GS | Best energy error |
| --- | :---: | ---: | ---: |
| shipped `rzz` | yes | **34.5%** (81 dets, fixed) | 1,162 kcal/mol (parameter-independent) |
| `XX+YY` within block | yes (1.000000) | **3.8%** (best of 400 draws) | **863 kcal/mol** (best of 6 optimisations) |
| `XX+YY` cross-spin | **no** (0.465) | invalid — leaves the sector | withdrawn |

Both valid gate sets fail, for different reasons. `rzz` is diagonal: it reaches only
81 determinants, but those 81 happen to carry 34.5% of the ground state.
Within-block `XX+YY` reaches 180–225 determinants, but its manifold sits almost
entirely away from the ground state — best overlap over 400 random draws is 3.8%,
and Powell optimisation from six starts converges to 4.158 Ha against an exact
2.783 Ha.

**The conclusion that survives all of this** is the one from the first measurement:
the shipped circuit samples 34.5% of the ground state and no parameter choice
changes that. Attempts to improve the gate set made it worse, not better.

What would be needed is a circuit whose *manifold* contains the ground state, which
for this Hubbard model means proper orbital optimisation or a much deeper ansatz.
That is a real research task and is not attempted here.

### Method note on how these errors happened

The cross-spin claim and the "486 determinants" figure were produced without running
the sector check that had already been built one section earlier. The within-block
run applied it first — `SECTOR CHECK (must be 1.0): 1.000000` — and every number in
the table above came from a run where that check passed.

The overlap metric in one intermediate script was also vacuous: it summed the top-225
amplitudes over a 225-state sector, which is 1.0 by definition. Energy was the real
signal and was read correctly; the overlap column was discarded.

### RETRACTED — "orbital rotation + XX+YY reaches the exact ground state (0.0 kcal/mol, 225 determinants)"

> **Retracted (`sqd_ansatz_audit.py`).** The "0.0 kcal/mol over 225 determinants" result reported below was a tautology: the entire `(4,4)` sector of a 6-orbital Hubbard model is only 225-dimensional. Including every basis state with `|amp| > 1e-10` puts all 225 determinants in the subspace — even for **unoptimised random parameters** and **uniform random sampling** — turning SQD into exact diagonalisation of the full sector.
>
> Measured honestly at the hardware shot budget (**3,072 shots**, 12-start BFGS optimisation, verified against Qiskit `Statevector` to `6.7e-16`), the rotated `XX+YY` ansatz reaches **116.6 determinants** and **488.8 kcal/mol error** (variational energy **+757.9 kcal/mol**, fidelity `0.4225`). On the full 3,072-shot run, uniform random sampling over the 225-determinant sector hits all 225 determinants and scores **0.00 kcal/mol**, beating the optimised circuit by 489 kcal/mol. On an equal-K comparison (top-81 determinants), orbital rotation + `XX+YY` does concentrate more ground-state weight than the shipped `rzz` circuit (**47.6%** / **625.8 kcal/mol** vs **34.5%** / **1,162.1 kcal/mol**) and than uniform random (**34.4%** / **909.5 kcal/mol**), so it is a real improvement over the shipped ansatz — just nowhere near exact.

The original claim is kept below for the audit trail, with the four metric checks documented honestly:

| Metric | Verdict |
| --- | --- |
| Sector retention rate | tautology — 1.0 by construction, says nothing about quality |
| Top-K amplitude overlap over a K-sized space | **vacuous** — sums to 1.0 by definition |
| Full-support SQD (`|amp| > 1e-10`) over 225-dim sector | **tautology (retracted)** — awards 0.00 kcal/mol to random noise because 225 = full sector |
| Finite-shot SQD (3,072 shots) & equal-K top-81 ← the real ones | shipped `rzz`: 1,367 kcal (72 dets) / 1,162 top-81; rotated `XX+YY` BFGS: **488.8 kcal** (116.6 dets) / **625.8 top-81**; uniform 225: **0.00 kcal** (225 dets) / 909.5 top-81 |

#### Controlled comparison (`sqd_ansatz_audit.py`)

| Variant | Full-support SQD (`>1e-20`) | Top-81 SQD err | Top-81 GS overlap | 3,072-shot dets | 3,072-shot SQD err |
| --- | ---: | ---: | ---: | ---: | ---: |
| `rotated + XX+YY (BFGS opt)` | 0.00 kcal *(225 dets, tautology)* | **625.8 kcal/mol** | **47.6%** | 116.6 | **488.8 kcal/mol** |
| `rotated + XX+YY (random theta)` | 0.00 kcal *(225 dets, tautology)* | 997.9 kcal/mol | 43.1% | 139.9 | 609.7 kcal/mol |
| `shipped rzz (random draw)` | 1,162.1 kcal *(81 dets)* | 1,162.1 kcal/mol | 34.5% | 72.0 | 1,367.3 kcal/mol |
| `uniform over 225 dets` | 0.00 kcal *(225 dets, tautology)* | 909.5 kcal/mol | 34.4% | 225.0 | **0.00 kcal/mol** |

Cross-Hamiltonian parameter transfer (parameters optimised on `U=4.0`, evaluated unchanged at `U=2, 4, 6, 8`): variational error degrades monotonically from `+714.6` (`U=2`) and `+757.9` (`U=4`) to `+954.8` (`U=6`) and `+1240.0` kcal/mol (`U=8`), with fidelity falling from `0.4325` to `0.3835`; full-support SQD again reads `0.00 kcal/mol` everywhere solely because all 225 states have tiny non-zero weight, while 3,072-shot SQD stays at `379–568 kcal/mol` error.

<details>
<summary>Original pre-retraction section text (preserved for audit trail, superseded above)</summary>

### Superseded: orbital rotation + XX+YY claim (retracted above)

The section above concluded neither gate set could represent the ground state. That
conclusion used the wrong metric. SQD does not score a circuit by whole-state
fidelity — it takes the determinants carrying amplitude, diagonalises the Hamiltonian
inside that subspace, and reports the lowest eigenvalue. On that metric:

| Ansatz | SQD energy | Error | Determinants sampled |
| --- | ---: | ---: | ---: |
| shipped `rzz`, 5 parameter draws | 4.63451 Ha | **1,162 kcal/mol** | 81 |
| orbital rotation + within-block `XX+YY`, optimised | **2.78265 Ha** *(retracted: full-sector support tautology)* | **0.0** *(retracted)* | **225** |
| exact (CASCI) | 2.78265 Ha | — | 225 |

*(Retracted above:)* The circuit samples all 225 determinants in the sector, and SQD's subspace
diagonalisation recovers the ground state to machine precision — which also happens for random parameters at `|amp| > 1e-10`.

The construction is two changes to the shipped circuit, both number-conserving:

1. **Orbital rotation before entangling** — a Givens chain on adjacent orbital pairs
   in both spin blocks, so the reference is an optimised single determinant rather
   than HF. Without it the HF reference has 0.0001 overlap with the ground state.
2. **`XX+YY` within each spin block instead of `rzz`** — non-diagonal, so it moves
   amplitude between determinants, while conserving N_α and N_β separately (sector
   mass verified at 1.000000 before any result was reported).

40 parameters (10 Givens + 30 within-block pairs).

### Which change actually mattered (superseded)

Four variants were tried. Their contributions are not interchangeable, and the
measurements separate them:

| Change | Determinants reached | Best energy error |
| --- | ---: | ---: |
| parity-restricted pairs, no Jastrow | 4 | 5,264 kcal/mol |
| all adjacent pairs, no Jastrow | 9 | 4,529 |
| shipped: parity pairs + `rzz` Jastrow + phases | 81 | 1,162 |
| + optimised orbital rotation (full-support, *retracted*) | 225 | *(tautology: 0.0; 3,072-shot = 488.8 kcal/mol)* |

</details>

### What this changes about the project's conclusions

Nothing downstream, and **no SQD hardware claim remains**: the shipped `rzz` circuit is off by 1,162–1,367 kcal/mol, and even the 40-parameter orbital-rotated `XX+YY` replacement has 488.8 kcal/mol error at 3,072 shots (worse than uniform random sampling over the 225-state sector, which samples all 225 states in 3,072 shots). On equal support (top 81), orbital rotation + `XX+YY` does outperform `rzz` (625.8 vs 1,162.1 kcal/mol), confirming that orbital rotation helps concentration, without ever reaching exact ground-state accuracy. It supplies no feature that improves an ADMET prediction, and the 315-cell negative, the sample-complexity wall, and the barrier-to-prediction result (ρ = 0.03) are all untouched.

What has **not** been done, and would be the next real step: check whether the
optimised parameters generalise across molecules, since a per-molecule optimisation
is not a scalable pipeline. That is a genuine research question and not attempted
here.
