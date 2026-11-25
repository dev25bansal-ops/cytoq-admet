"""CUDA-Q execution backend for the CytoQ-ADMET circuit runner.

CUDA-Q's Python stack is Linux-only, so circuits are lowered to a
`@cudaq.kernel` source file on the Windows side and executed through WSL2 on the
local NVIDIA GPU (`cudaq.set_target("nvidia")`).

Supported device strings in `qbraid_execute.py`:
    cudaq           -> single GPU statevector
    cudaq:mgpu      -> pool memory across GPUs (large circuits)
    cudaq:mqpu      -> one virtual QPU per GPU (many circuits at once)
    cudaq:qpp-cpu   -> CPU-only fallback (no GPU required)
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
from pathlib import Path
from typing import Any, Iterable

WSL_DISTRO = os.environ.get("CYTOQ_WSL_DISTRO", "Ubuntu")
WSL_VENV_PY = os.environ.get("CYTOQ_CUDAQ_PY", "/opt/cudaq-venv/bin/python")

# Qiskit gate name -> CUDA-Q lowering kind
_SIMPLE = {
    "h": "h", "x": "x", "y": "y", "z": "z", "s": "s", "t": "t",
    "sdg": "sdg", "tdg": "tdg",
}
_ROT = {"rx": "rx", "ry": "ry", "rz": "rz", "p": "rz", "u1": "rz"}
_TWO_Q = {
    "cx": "x.ctrl", "cnot": "x.ctrl", "cz": "z.ctrl", "cy": "y.ctrl",
    "ch": "h.ctrl", "swap": "swap",
    "rzz": "rzz", "rxx": "rxx", "ryy": "ryy",
    "cp": "rzz", "cu1": "rzz",
}


def _wsl_path(win_path: Path) -> str:
    drive = win_path.drive.rstrip(":").lower()
    rest = str(win_path).split(":", 1)[1].replace("\\", "/")
    return f"/mnt/{drive}{rest}"


def cudaq_available(timeout: int = 300) -> bool:
    """True when WSL + CUDA-Q venv + a usable GPU target are present."""
    if shutil.which("wsl") is None:
        return False
    probe = (
        f"test -x {WSL_VENV_PY} && {WSL_VENV_PY} -c "
        "\"import cudaq; cudaq.set_target('nvidia'); "
        "print('CUDAQ_GPU_OK', cudaq.get_target().name)\""
    )
    try:
        proc = subprocess.run(
            ["wsl", "-d", WSL_DISTRO, "--", "bash", "-lc", probe],
            capture_output=True, text=True, timeout=timeout,
        )
    except Exception:
        return False
    return proc.returncode == 0 and "CUDAQ_GPU_OK" in proc.stdout


def lower_circuit(qc: Any) -> tuple[int, list[tuple]]:
    """Lower a Qiskit circuit to (n_qubits, gate tuples) for CUDA-Q emission."""
    gates: list[tuple] = []
    for instruction in qc.data:
        op = instruction.operation
        name = op.name.lower()
        qargs = [qc.find_bit(q).index for q in instruction.qubits]
        params = [float(p) for p in op.params]

        if name in ("measure", "barrier", "id"):
            continue
        if name in _SIMPLE and len(qargs) == 1:
            gates.append((_SIMPLE[name], qargs[0]))
        elif name in _ROT and len(qargs) == 1 and params:
            gates.append((_ROT[name], qargs[0], params[0]))
        elif name == "u2" and len(qargs) == 1 and len(params) == 2:
            phi, lam = params
            gates.append(("ry", qargs[0], 3.141592653589793 / 2))
            gates.append(("rz", qargs[0], lam))
            gates.append(("rx", qargs[0], 3.141592653589793 / 2))
            gates.append(("rz", qargs[0], phi))
        elif name in ("sx", "sxdg") and len(qargs) == 1:
            # sx = rx(pi/2) up to a global phase; sxdg = rx(-pi/2)
            gates.append(("rx", qargs[0], 3.141592653589793 / 2 if name == "sx" else -3.141592653589793 / 2))
        elif name == "u3" and len(qargs) == 1 and len(params) == 3:
            theta, phi, lam = params
            gates.append(("ry", qargs[0], theta / 2))
            gates.append(("rz", qargs[0], lam))
            gates.append(("ry", qargs[0], -theta / 2))
            gates.append(("rz", qargs[0], phi))
        elif name in _TWO_Q and len(qargs) == 2:
            if name == "swap":
                gates.append(("x.ctrl", qargs[0], qargs[1]))
                gates.append(("x.ctrl", qargs[1], qargs[0]))
                gates.append(("x.ctrl", qargs[0], qargs[1]))
            elif name in ("rzz", "rxx", "ryy", "cp", "cu1"):
                if not params:
                    raise ValueError(f"Gate '{name}' requires a rotation angle.")
                gates.append((_TWO_Q[name], qargs[0], qargs[1], params[0]))
            else:
                gates.append((_TWO_Q[name], qargs[0], qargs[1]))
        else:
            raise ValueError(f"Gate '{name}' is not supported by the CUDA-Q lowering.")
    return qc.num_qubits, gates


def emit_kernel_source(n_qubits: int, gates: Iterable[tuple], kernel_name: str = "cytoq_kernel") -> str:
    """Emit @cudaq.kernel Python source for a lowered gate list."""
    out = ["import cudaq", "", "@cudaq.kernel", f"def {kernel_name}():"]
    out.append(f"    q = cudaq.qvector({n_qubits})")
    for g in gates:
        kind = g[0]
        if kind in _SIMPLE.values():
            out.append(f"    {kind}(q[{g[1]}])")
        elif kind in ("rx", "ry", "rz"):
            out.append(f"    {kind}({g[2]!r}, q[{g[1]}])")
        elif kind in ("x.ctrl", "z.ctrl", "y.ctrl", "h.ctrl"):
            out.append(f"    {kind}(q[{g[1]}], q[{g[2]}])")
        elif kind in ("rzz", "rxx", "ryy"):
            out.append(f"    {kind}({g[3]!r}, q[{g[1]}], q[{g[2]}])")
        else:
            raise ValueError(f"Unsupported emission for {kind}")
    out.append("    mz(q)")
    return "\n".join(out) + "\n"


_DRIVER = r'''
import cudaq
import importlib.util
import json
import sys

spec = json.load(open(sys.argv[1]))
target, option = spec["target"], spec.get("option")
if option:
    cudaq.set_target(target, option=option)
else:
    cudaq.set_target(target)

# @cudaq.kernel needs real, inspect-able source, so each kernel is written to a
# module file and imported rather than exec'd from a string.
mod_spec = importlib.util.spec_from_file_location("cytoq_kernel_mod", spec["kernel_path"])
mod = importlib.util.module_from_spec(mod_spec)
mod_spec.loader.exec_module(mod)
kernel = mod.cytoq_kernel

results = []
for _ in range(spec["n_circuits"]):
    counts = cudaq.sample(kernel, shots_count=spec["shots"])
    results.append({str(k): int(v) for k, v in counts.items()})

json.dump({"target": cudaq.get_target().name, "counts": results},
          open(sys.argv[2], "w"))
'''


def run_circuits(
    qiskit_circuits: list[Any],
    shots: int,
    device: str = "cudaq",
) -> list[dict[str, int]]:
    """Execute Qiskit circuits on CUDA-Q inside WSL. Returns one counts dict each."""
    _, _, spec = device.partition(":")
    target, _, option = spec.partition(":") if spec else ("nvidia", "", "")
    if not target:
        target = "nvidia"
    if target == "qpp-cpu":
        option = ""

    # All circuits in a CytoQ batch share a structure; emit one kernel per shape.
    programs = []
    for qc in qiskit_circuits:
        n_qubits, gates = lower_circuit(qc)
        programs.append(emit_kernel_source(n_qubits, gates))

    workdir = Path(os.environ.get("CYTOQ_CUDAQ_WORKDIR", Path.cwd() / "_cudaq_jobs"))
    workdir.mkdir(parents=True, exist_ok=True)
    driver_path = workdir / "cudaq_driver.py"
    driver_path.write_text(_DRIVER, encoding="utf-8")
    all_counts: list[dict[str, int]] = []

    for idx, source in enumerate(programs):
        spec_path = workdir / f"spec_{idx}.json"
        out_path = workdir / f"counts_{idx}.json"
        kernel_path = workdir / f"cytoq_kernel_{idx}.py"
        kernel_path.write_text(source, encoding="utf-8")
        spec_path.write_text(json.dumps({
            "target": target, "option": option or None,
            "shots": shots, "n_circuits": 1,
            "kernel_path": _wsl_path(kernel_path),
        }), encoding="utf-8")

        proc = subprocess.run(
            ["wsl", "-d", WSL_DISTRO, "--", WSL_VENV_PY,
             _wsl_path(driver_path), _wsl_path(spec_path), _wsl_path(out_path)],
            capture_output=True, text=True, timeout=3600,
        )
        if proc.returncode != 0:
            raise RuntimeError(
                f"CUDA-Q execution failed (exit {proc.returncode}).\n"
                f"STDERR:\n{proc.stderr[-4000:]}"
            )
        payload = json.loads(out_path.read_text(encoding="utf-8"))
        all_counts.extend(payload["counts"])
    return all_counts