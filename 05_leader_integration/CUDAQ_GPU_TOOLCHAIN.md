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
| CYP450 SQD `CAS(8e,6o)` | 12 qubits | 3 | 1,024 | **3,072 / 3,072 shots** in the N_α=N_β=4 sector (100% retention) |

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