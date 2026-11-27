"""Audit the SQD ansatz 'exact ground state, 225 determinants' claim.

WHY THIS EXISTS
---------------
Commit e4d731e ("SQD reaches exact energy once orbital rotation is added")
reported that adding a Givens orbital-rotation chain and within-block XX+YY
gates recovered the exact ground state (2.78265 Ha, 0.0 kcal/mol error) over
225 determinants.

That figure had a tautology control missing: the (4,4) sector of a 6-orbital
Hubbard model is itself 225-dimensional. Any circuit whose amplitudes exceed
1e-10 on all 225 basis states — including an unoptimised random draw — puts
every determinant in the support, so diagonalising H inside that support is
exact diagonalisation of the full sector and awards 0.00 kcal/mol to noise.

WHAT THIS COMPUTES
------------------
1. Builds the exact 225-dim (4,4) Hubbard sector (U=4, t=1, 6 orbitals).
2. Verifies a fast 225-dim sector simulator against Qiskit Statevector (<1e-12).
3. Optimises the 40-parameter rotated + within-block XX+YY ansatz (12-start BFGS)
   on variational energy <psi|H|psi>.
4. Evaluates:
   (a) Full-support (>1e-10) SQD energy for optimised, random, and uniform draws
       (demonstrating the 225/225 tautology).
   (b) Finite-shot SQD energy (3,072 shots x 20 Monte Carlo trials) and top-K
       subspace error (K=16,32,64,81,128) against random-parameter, shipped-rzz,
       and uniform-225 baselines.
   (c) Cross-Hamiltonian parameter transfer from U=4 to U=2, 6, 8 on both
       variational energy and finite-shot SQD error.

Usage:
    02_quantum_chemistry_sqd/.venv/Scripts/python.exe 05_leader_integration/sqd_ansatz_audit.py
Writes: 05_leader_integration/sqd_ansatz_audit.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from qiskit import QuantumCircuit
from qiskit.circuit.library import RXXGate, RYYGate
from qiskit.quantum_info import Statevector
from scipy.optimize import minimize

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "04_pitch_roadmap" / "qbraid_runner"))
from qbraid_execute import build_cyp450_sqd_circuit  # noqa: E402

OUT = REPO / "05_leader_integration" / "sqd_ansatz_audit.json"
N_ORB = 6
N_ALPHA = N_BETA = 4
KCAL = 627.5094740631
SHOTS = 3072


def make_basis() -> tuple[list[int], dict[int, int]]:
    basis = [
        i for i in range(1 << 12)
        if format(i, "012b")[:6].count("1") == N_ALPHA
        and format(i, "012b")[6:].count("1") == N_BETA
    ]
    return basis, {b: k for k, b in enumerate(basis)}


def make_hubbard(basis: list[int], pos: dict[int, int], U: float) -> np.ndarray:
    dim = len(basis)
    H = np.zeros((dim, dim), dtype=np.float64)
    for a, ia in enumerate(basis):
        bits = [int(c) for c in format(ia, "012b")]
        H[a, a] = U * sum(1 for o in range(N_ORB) if bits[o] and bits[6 + o])
        for so in (0, 6):
            for o in range(N_ORB):
                p = so + o
                q = so + (o + 1) % N_ORB
                if bits[p] != bits[q]:
                    jb = bits.copy()
                    jb[p], jb[q] = jb[q], jb[p]
                    j = int("".join(map(str, jb)), 2)
                    if j in pos:
                        H[a, pos[j]] = -1.0
    return H


def _pair_index(basis: list[int], pos: dict[int, int], a: int, b: int):
    p01, p10 = [], []
    ma, mb = 1 << a, 1 << b
    for idx, s in enumerate(basis):
        ba = (s & ma) != 0
        bb = (s & mb) != 0
        if ba != bb and not ba:
            p01.append(idx)
            p10.append(pos[s ^ ma ^ mb])
    return np.array(p01, dtype=int), np.array(p10, dtype=int)


def main() -> int:
    basis, pos = make_basis()
    dim = len(basis)
    givens = [(so + k, so + k + 1) for so in (0, 6) for k in range(N_ORB - 1)]
    pairs = [(so + i, so + j) for so in (0, 6) for i in range(N_ORB) for j in range(i + 1, N_ORB)]
    gates = [(a, b, 2.0) for a, b in givens] + [(a, b, 1.0) for a, b in pairs]
    couples = [_pair_index(basis, pos, a, b) for a, b, _ in gates]
    hf_idx = pos[sum(1 << q for q in (0, 1, 2, 3, 6, 7, 8, 9))]

    def amps_fast(th: np.ndarray) -> np.ndarray:
        v = np.zeros(dim, dtype=np.complex128)
        v[hf_idx] = 1.0
        for k, ((_, _, scale), (i0, i1)) in enumerate(zip(gates, couples)):
            t = scale * th[k]
            c = np.cos(t)
            s = -1j * np.sin(t)
            v0, v1 = v[i0], v[i1]
            v[i0] = c * v0 + s * v1
            v[i1] = s * v0 + c * v1
        return v

    # Cross-check fast simulator against Qiskit Statevector
    th_chk = np.random.default_rng(123).uniform(-np.pi, np.pi, len(gates))
    qc_chk = QuantumCircuit(12)
    for q in (0, 1, 2, 3, 6, 7, 8, 9):
        qc_chk.x(q)
    for k, (a, b, sc) in enumerate(gates):
        qc_chk.append(RXXGate(sc * th_chk[k]), [a, b])
        qc_chk.append(RYYGate(sc * th_chk[k]), [a, b])
    sv_chk = np.asarray(Statevector(qc_chk).data)
    qiskit_diff = float(np.max(np.abs(np.array([sv_chk[b] for b in basis]) - amps_fast(th_chk))))
    assert qiskit_diff < 1e-12, f"simulator mismatch vs Qiskit: {qiskit_diff}"
    print(f"simulator vs Qiskit max diff: {qiskit_diff:.2e}")

    H4 = make_hubbard(basis, pos, U=4.0)
    ev4, evec4 = np.linalg.eigh(H4)
    e0_4 = float(ev4[0])
    gs_4 = evec4[:, 0]

    def var_energy(th: np.ndarray, H: np.ndarray) -> float:
        a = amps_fast(th)
        return float(np.real(a.conj() @ (H @ a)))

    best = (1e9, None)
    for s in range(12):
        x0 = np.random.default_rng(s).uniform(-np.pi, np.pi, len(gates))
        res = minimize(lambda t: var_energy(t, H4), x0, method="BFGS",
                       options={"maxiter": 400, "gtol": 1e-6})
        if res.fun < best[0]:
            best = (float(res.fun), res.x)
    th_opt = best[1]
    a_opt = amps_fast(th_opt)
    fid_opt = float(np.abs(np.vdot(gs_4, a_opt)) ** 2)
    print(f"U=4.0 12-start BFGS variational: {best[0]:.6f} Ha "
          f"(err {(best[0] - e0_4) * KCAL:+.2f} kcal/mol, fid {fid_opt:.4f})")

    def eval_variant(label: str, probs: np.ndarray) -> dict:
        probs = probs / np.sum(probs)
        nz = np.nonzero(probs > 1e-20)[0]
        full_err = (float(np.linalg.eigvalsh(H4[np.ix_(nz, nz)])[0]) - e0_4) * KCAL

        order = np.argsort(-probs)
        topk = {}
        for K in (16, 32, 64, 81, 128):
            sel = order[:K]
            e_k = float(np.linalg.eigvalsh(H4[np.ix_(sel, sel)])[0])
            topk[str(K)] = {
                "err_kcal": float((e_k - e0_4) * KCAL),
                "gs_overlap": float(np.sum(np.abs(gs_4[sel]) ** 2)),
            }

        rng = np.random.default_rng(0)
        shot_errs, shot_dets = [], []
        for _ in range(20):
            counts = rng.multinomial(SHOTS, probs)
            sel = np.nonzero(counts > 0)[0]
            shot_dets.append(len(sel))
            e_s = float(np.linalg.eigvalsh(H4[np.ix_(sel, sel)])[0])
            shot_errs.append(float((e_s - e0_4) * KCAL))

        print(f"  {label:30s} | full({len(nz):3d})={full_err:6.2f} | "
              f"top81={topk['81']['err_kcal']:6.1f} (ov={topk['81']['gs_overlap']:5.1%}) | "
              f"3072-shot: {np.mean(shot_dets):5.1f} dets, err={np.mean(shot_errs):7.2f} kcal")
        return {
            "label": label,
            "full_support_count": int(len(nz)),
            "full_support_sqd_err_kcal": float(full_err),
            "topk": topk,
            "shots_mean_dets": float(np.mean(shot_dets)),
            "shots_mean_err_kcal": float(np.mean(shot_errs)),
            "shots_max_err_kcal": float(np.max(shot_errs)),
        }

    rng_draw = np.random.default_rng(42)
    a_rnd = amps_fast(rng_draw.uniform(-np.pi, np.pi, len(gates)))

    qc_rzz = build_cyp450_sqd_circuit(
        rng_draw.uniform(0, 2 * np.pi, 20),
        rng_draw.uniform(0, 2 * np.pi, 20),
    )
    qc_nm = QuantumCircuit(qc_rzz.num_qubits)
    for inst in qc_rzz.data:
        if inst.operation.name != "measure":
            qc_nm.append(inst.operation, inst.qubits)
    sv_rzz = np.abs(np.asarray(Statevector(qc_nm).data)) ** 2
    p_rzz = np.array([sv_rzz[b] for b in basis])

    print("\n--- U=4.0 variants ---")
    variants = [
        eval_variant("rotated + XX+YY (BFGS opt)", np.abs(a_opt) ** 2),
        eval_variant("rotated + XX+YY (random th)", np.abs(a_rnd) ** 2),
        eval_variant("shipped rzz (random draw)", p_rzz),
        eval_variant("uniform over 225 dets", np.ones(dim) / dim),
    ]

    # Cross-U transferability of th_opt (honest variational + 3072-shot SQD + tautological full-support)
    print("\n--- Cross-U transfer (parameters fit on U=4.0) ---")
    transfer = {}
    p_opt = np.abs(a_opt) ** 2
    p_opt = p_opt / np.sum(p_opt)
    for U in (2.0, 4.0, 6.0, 8.0):
        HU = make_hubbard(basis, pos, U=U)
        evU, evecU = np.linalg.eigh(HU)
        e0_U = float(evU[0])
        gs_U = evecU[:, 0]
        var_tr = (var_energy(th_opt, HU) - e0_U) * KCAL
        fid_tr = float(np.abs(np.vdot(gs_U, a_opt)) ** 2)
        nz_tr = np.nonzero(p_opt > 1e-20)[0]
        full_sqd = (float(np.linalg.eigvalsh(HU[np.ix_(nz_tr, nz_tr)])[0]) - e0_U) * KCAL
        rng_u = np.random.default_rng(0)
        s_errs = []
        for _ in range(20):
            sel = np.nonzero(rng_u.multinomial(SHOTS, p_opt) > 0)[0]
            s_errs.append(float((np.linalg.eigvalsh(HU[np.ix_(sel, sel)])[0] - e0_U) * KCAL))
        print(f"  U={U:<4.1f}  var_err={var_tr:+7.2f} kcal  fid={fid_tr:.4f}  "
              f"full_sqd({len(nz_tr)})={full_sqd:5.2f}  3072-shot_err={np.mean(s_errs):6.2f} kcal")
        transfer[str(U)] = {
            "exact_ha": e0_U,
            "transferred_var_err_kcal": float(var_tr),
            "transferred_fidelity": fid_tr,
            "full_support_sqd_err_kcal": float(full_sqd),
            "shots_mean_err_kcal": float(np.mean(s_errs)),
        }

    payload = {
        "exact_u4_ha": e0_4,
        "sector_dim": dim,
        "n_params": len(gates),
        "shots": SHOTS,
        "qiskit_statevector_max_diff": qiskit_diff,
        "bfgs_u4_var_ha": best[0],
        "bfgs_u4_var_err_kcal": float((best[0] - e0_4) * KCAL),
        "bfgs_u4_fidelity": fid_opt,
        "variants": variants,
        "transfer_from_u4": transfer,
    }
    OUT.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nwrote {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
