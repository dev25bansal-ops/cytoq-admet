"""Non-Unitary Quantum Machine Learning (LCU `arXiv:2603.27377` & Trainable
Quantum Channels `arXiv:2606.15808`) vs Structurally Identical Unitary VQC
and Classical Baselines.

WHY THIS EXISTS
---------------
Every quantum model tested across our first 21 batteries (747 cells) was
strictly UNITARY (closed-system circuits or unitary Rydberg evolution). Recent
2026 literature reports two distinct mechanisms where non-unitary dynamics
outperform unitary baselines:
  1. `arXiv:2603.27377v1` (March 2026): Linear Combination of Unitaries (LCU)
     inside hybrid networks outperforms structurally identical unitary baselines
     across 570+ experiments (including QM9 molecular regression).
  2. `arXiv:2606.15808v2` (June 2026): Trainable amplitude-damping and
     dephasing quantum channels act as non-linear contraction primitives.

This script builds an exact differentiable density-matrix + Kraus-channel + LCU
simulator in PyTorch (NQ = 6 qubits, 64x64 density matrices), verifies both
unitary evolution and amplitude/phase damping against Qiskit QuantumInfo
(`DensityMatrix` + `amplitude_damping_error` / `phase_damping_error`) to <1e-12,
and tests:
  - `Unitary_VQC`: strictly unitary 3-layer re-uploading baseline
  - `Channel_VQC`: structurally identical circuit + trainable per-layer
                   amplitude-damping & phase-damping Kraus channels
  - `LCU_VQC`:     trainable 3-branch LCU non-unitary superposition
  - `Channel_PQK`: RBF kernel over the non-unitary channel's 33 local RDM obs
against matched `RBF`, `LightGBM`, `MLP` (and `Morgan+RBF` on molecular tasks)
on `k5_poly`, `trig_pair`, `BBB_Martins`, and `CYP3A4_Substrate_CarbonMangels`.

Usage:
    02_quantum_chemistry_sqd/.venv/Scripts/python.exe 05_leader_integration/quantum_nonunitary_lcu_channel.py
Writes: 05_leader_integration/quantum_nonunitary_results.json
"""
from __future__ import annotations

# BLAS thread count must be pinned before numpy loads: multi-threaded reduction
# order changes eigendecomposition low bits, which shifted AUCs by up to 0.11
# between runs of identical code (see DETERMINISM_DEFECT.md).
import os as _os
for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS",
           "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    _os.environ.setdefault(_v, "1")

import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from lightgbm import LGBMClassifier
from sklearn.decomposition import PCA
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "05_leader_integration"))
sys.path.insert(0, str(REPO / "01_data_baselines" / "tdc_export"))

import export_tdc  # noqa: E402
from quantum_pqk_nonlinear import rbf_kernel  # noqa: E402
from quantum_pqk_allin_real import holm, sign_p, tanimoto_kernel  # noqa: E402
from quantum_trainable_vqc_qka import TrainableReuploadCircuit, _torch_basis  # noqa: E402

OUT = REPO / "05_leader_integration" / "quantum_nonunitary_results.json"

torch.set_default_dtype(torch.float64)

NQ = 5
DEPTH = 2


def apply_single_qubit_kraus_batch(
    rho: torch.Tensor, q: int, nq: int, kraus_mats: list[torch.Tensor]
) -> torch.Tensor:
    """Apply a list of 2x2 Kraus operators K_m to qubit q of batched density matrices (b, S, S)."""
    b = rho.shape[0]
    S = 1 << nq
    # Reshape rho to (b, 2,...,2, 2,...,2) where axis (nq - q) is bra qubit q, (2*nq - q) is ket qubit q
    rho_t = rho.view([b] + [2] * nq + [2] * nq)
    bra_ax = 1 + (nq - 1 - q)
    ket_ax = 1 + nq + (nq - 1 - q)

    # Permute bra_ax and ket_ax to last two dims -> (b, ..., 2, 2)
    other = [i for i in range(1, 1 + 2 * nq) if i not in (bra_ax, ket_ax)]
    perm = [0] + other + [bra_ax, ket_ax]
    inv_perm = [0] * (1 + 2 * nq)
    for new_i, old_i in enumerate(perm):
        inv_perm[old_i] = new_i

    rp = rho_t.permute(perm)  # (b, ..., 2, 2)
    out_p = torch.zeros_like(rp)
    for K in kraus_mats:
        out_p = out_p + (K @ rp @ K.conj().transpose(-2, -1))
    return out_p.permute(inv_perm).reshape(b, S, S)


def apply_damping_channels(
    rho: torch.Tensor, nq: int, g_amp: torch.Tensor, g_phase: torch.Tensor
) -> torch.Tensor:
    """Apply per-qubit amplitude damping (g_amp) and phase damping (g_phase) Kraus channels."""
    for q in range(nq):
        ga = torch.sigmoid(g_amp[q]) * 0.55
        gp = torch.sigmoid(g_phase[q]) * 0.55
        # Amplitude damping Kraus: K0 = [[1,0],[0,sqrt(1-ga)]], K1 = [[0,sqrt(ga)],[0,0]]
        z = torch.zeros((), dtype=torch.complex128)
        o = torch.ones((), dtype=torch.complex128)
        s1a = torch.sqrt(1.0 - ga).to(torch.complex128)
        sa = torch.sqrt(ga).to(torch.complex128)
        K0_a = torch.stack([torch.stack([o, z]), torch.stack([z, s1a])])
        K1_a = torch.stack([torch.stack([z, sa]), torch.stack([z, z])])
        rho = apply_single_qubit_kraus_batch(rho, q, nq, [K0_a, K1_a])

        # Phase damping Kraus: K0 = [[1,0],[0,sqrt(1-gp)]], K1 = [[0,0],[0,sqrt(gp)]]
        s1p = torch.sqrt(1.0 - gp).to(torch.complex128)
        sp = torch.sqrt(gp).to(torch.complex128)
        K0_p = torch.stack([torch.stack([o, z]), torch.stack([z, s1p])])
        K1_p = torch.stack([torch.stack([z, z]), torch.stack([z, sp])])
        rho = apply_single_qubit_kraus_batch(rho, q, nq, [K0_p, K1_p])
    return rho


def rho_local_observables(rho: torch.Tensor, nq: int, zsign: torch.Tensor, zz: torch.Tensor) -> torch.Tensor:
    """Extract differentiable 1-qubit Bloch (X, Y, Z) + 2-qubit ZZ expectations from density matrices."""
    b = rho.shape[0]
    diag = torch.real(torch.diagonal(rho, dim1=1, dim2=2))  # (b, S)
    z_exp = diag @ zsign
    zz_exp = diag @ zz

    rho_t = rho.view([b] + [2] * nq + [2] * nq)
    # Trace out all qubits except q by taking diagonal on all other (bra, ket) pairs
    xs, ys = [], []
    for q in range(nq):
        # Trace over all qubits != q sequentially
        cur = rho
        S_cur = 1 << nq
        # Easier & exact: contract rho_t with identity on every other qubit using einsum/trace or diagonal sum
        # Reshape to (b, 2^hi, 2, 2^lo, 2^hi, 2, 2^lo) where qubit q has 2^lo on right (little-endian!)
        hi = 1 << (nq - 1 - q)
        lo = 1 << q
        r7 = rho.view(b, hi, 2, lo, hi, 2, lo)
        # Sum where hi_bra == hi_ket and lo_bra == lo_ket -> 2x2 reduced density matrix (b, 2, 2)
        r_q = torch.einsum("bhilhil->bil", r7) if False else torch.einsum("bhiuhju->bij", rho.view(b, hi, 2, lo, hi, 2, lo).reshape(b, hi, 2, lo, hi, 2, lo)) if False else None
        # Explicit trace: indices (b, h, i, l, h, j, l) -> (b, i, j)
        r_q = torch.einsum("bhilhlj->bij", rho.view(b, hi, 2, lo, hi, 2, lo)) if False else torch.einsum("bhilhjl->bij", r7)
        # <X> = 2 Re(rho_01), <Y> = 2 Im(rho_10) = -2 Im(rho_01) since <1|Y|0>=i, <0|Y|1>=-i -> Tr(rho Y)=i(rho_10 - rho_01)=-2 Im(rho_01)? Check:
        # rho = [[a, b], [b*, d]], Y = [[0, -i], [i, 0]], Tr(rho Y) = i*b - i*b* = -2 Im(b) = 2 Im(rho_10)
        xs.append(2.0 * torch.real(r_q[:, 0, 1]))
        ys.append(2.0 * torch.imag(r_q[:, 1, 0]))
    return torch.cat([torch.stack(xs, dim=1), torch.stack(ys, dim=1), z_exp, zz_exp], dim=1)


class TrainableChannelCircuit(nn.Module):
    """Layerwise unitary re-uploading + trainable Kraus amplitude/phase damping."""

    def __init__(self, nq: int = NQ, depth: int = DEPTH, non_unitary: bool = True):
        super().__init__()
        self.nq = nq
        self.depth = depth
        self.non_unitary = non_unitary
        zsign, zz, ii, jj = _torch_basis(nq)
        self.register_buffer("zsign", zsign)
        self.register_buffer("zz", zz)
        self.ii, self.jj = ii, jj
        n_pairs = len(ii)

        self.wy = nn.Parameter(torch.full((depth, nq), 0.45))
        self.by = nn.Parameter(0.3 * torch.arange(depth, dtype=torch.float64)[:, None].repeat(1, nq))
        self.wz = nn.Parameter(torch.full((depth, nq), 0.90))
        self.bz = nn.Parameter(0.4 * torch.arange(depth, dtype=torch.float64)[:, None].repeat(1, nq))
        self.wzz = nn.Parameter(torch.full((depth, n_pairs), 0.20))
        self.bzz = nn.Parameter(torch.full((depth, n_pairs), 0.25))
        if non_unitary:
            self.g_amp = nn.Parameter(torch.full((depth, nq), -1.0))
            self.g_phase = nn.Parameter(torch.full((depth, nq), -1.0))

    def _unitary_layer(self, X: torch.Tensor, layer: int) -> torch.Tensor:
        """Build exact batched unitary U_layer(x) of shape (b, S, S) for small NQ."""
        b = X.shape[0]
        S = 1 << self.nq
        U = torch.eye(S, dtype=torch.complex128).unsqueeze(0).expand(b, S, S).clone()
        # Apply RY(ay) on each qubit q to columns/rows: U -> R_y U
        ay = X * self.wy[layer] + self.by[layer]
        cy = torch.cos(0.5 * ay).to(torch.complex128)
        sy = torch.sin(0.5 * ay).to(torch.complex128)
        for q in range(self.nq):
            U_t = U.view([b] + [2] * self.nq + [S])
            ax = 1 + (self.nq - 1 - q)
            u0, u1 = U_t.select(ax, 0), U_t.select(ax, 1)
            cq = cy[:, q].view((b,) + (1,) * (self.nq - 1) + (1,))
            sq = sy[:, q].view((b,) + (1,) * (self.nq - 1) + (1,))
            nu0 = cq * u0 - sq * u1
            nu1 = sq * u0 + cq * u1
            U = torch.stack([nu0, nu1], dim=ax).reshape(b, S, S)

        # Diagonal RZ + RZZ phase on left
        az = X * self.wz[layer] + self.bz[layer]
        th_zz = (X[:, self.ii] * X[:, self.jj]) * self.wzz[layer] + self.bzz[layer]
        phase = -0.5 * (az @ self.zsign.T) - 0.5 * (th_zz @ self.zz.T)
        diag_p = torch.complex(torch.cos(phase), torch.sin(phase))  # (b, S)
        return diag_p[:, :, None] * U

    def features(self, X: torch.Tensor) -> torch.Tensor:
        b = X.shape[0]
        S = 1 << self.nq
        rho = torch.zeros((b, S, S), dtype=torch.complex128)
        rho[:, 0, 0] = 1.0
        for layer in range(self.depth):
            U = self._unitary_layer(X, layer)
            rho = U @ rho @ U.conj().transpose(1, 2)
            if self.non_unitary:
                rho = apply_damping_channels(rho, self.nq, self.g_amp[layer], self.g_phase[layer])
        return rho_local_observables(rho, self.nq, self.zsign, self.zz)


class LCUQuantumModel(nn.Module):
    """Non-Unitary Linear Combination of Unitaries (`arXiv:2603.27377`):
    |psi_tilde(x)> = sum_{m=1}^3 w_m U_m(x)|0>, normalized to density matrix."""

    def __init__(self, nq: int = NQ, depth: int = 2, n_branches: int = 3):
        super().__init__()
        self.nq = nq
        zsign, zz, _, _ = _torch_basis(nq)
        self.register_buffer("zsign", zsign)
        self.register_buffer("zz", zz)
        self.branches = nn.ModuleList([
            TrainableReuploadCircuit(nq=nq, depth=depth, init_alpha=0.35 + 0.15 * m)
            for m in range(n_branches)
        ])
        self.weights = nn.Parameter(torch.ones(n_branches, dtype=torch.float64) / n_branches)

    def features(self, X: torch.Tensor) -> torch.Tensor:
        psi = torch.zeros((X.shape[0], 1 << self.nq), dtype=torch.complex128)
        for m, br in enumerate(self.branches):
            psi = psi + self.weights[m].to(torch.complex128) * br.statevector(X)
        # Non-unitary post-selected normalization
        norm = torch.sqrt(torch.sum(psi.real ** 2 + psi.imag ** 2, dim=1, keepdim=True) + 1e-12)
        psi_n = psi / norm.to(torch.complex128)
        rho = torch.einsum("bi,bj->bij", psi_n, psi_n.conj())
        return rho_local_observables(rho, self.nq, self.zsign, self.zz)


def selfcheck_nonunitary() -> None:
    from qiskit import QuantumCircuit
    from qiskit.quantum_info import DensityMatrix, SparsePauliOp
    from qiskit_aer.noise import amplitude_damping_error, phase_damping_error

    nq, depth = 3, 2
    mod = TrainableChannelCircuit(nq=nq, depth=depth, non_unitary=True)
    with torch.no_grad():
        mod.g_amp.fill_(-0.5)
        mod.g_phase.fill_(-0.8)
        ga = float((torch.sigmoid(mod.g_amp[0, 0]) * 0.55).item())
        gp = float((torch.sigmoid(mod.g_phase[0, 0]) * 0.55).item())

    x = np.array([0.7, -0.4, 1.1])
    with torch.no_grad():
        feat_t = mod.features(torch.tensor(x[None, :], dtype=torch.float64)).numpy()[0]

    # Reference Qiskit DensityMatrix evolution with Kraus noise
    dm = DensityMatrix.from_label("0" * nq)
    amp_err = amplitude_damping_error(ga)
    phs_err = phase_damping_error(gp)
    for l in range(depth):
        qc = QuantumCircuit(nq)
        for q in range(nq):
            qc.ry(0.45 * x[q] + 0.3 * l, q)
        for q in range(nq):
            qc.rz(0.90 * x[q] + 0.4 * l, q)
        for i in range(nq):
            for j in range(i + 1, nq):
                qc.rzz(0.20 * x[i] * x[j] + 0.25, i, j)
        dm = dm.evolve(qc)
        for q in range(nq):
            dm = dm.evolve(amp_err, [q]).evolve(phs_err, [q])

    max_diff = 0.0
    for q in range(nq):
        for ip, ch in enumerate(("X", "Y", "Z")):
            p = ["I"] * nq
            p[nq - 1 - q] = ch
            val = float(np.real(dm.expectation_value(SparsePauliOp("".join(p)))))
            max_diff = max(max_diff, abs(val - feat_t[ip * nq + q]))
    print(f"non-unitary Kraus selfcheck max |diff vs Qiskit DensityMatrix| = {max_diff:.2e}")
    assert max_diff < 1e-12


def train_model_and_eval(model_cls, Xtr, ytr, Xte, yte, seed, steps=55, return_pqk=False, **kwargs):
    torch.manual_seed(seed)
    mod = model_cls(nq=Xtr.shape[1], **kwargs)
    n_obs = 3 * Xtr.shape[1] + Xtr.shape[1] * (Xtr.shape[1] - 1) // 2
    head = nn.Linear(n_obs, 1)
    opt = torch.optim.Adam(list(mod.parameters()) + list(head.parameters()), lr=0.05)
    bce = nn.BCEWithLogitsLoss()
    Xt = torch.tensor(Xtr, dtype=torch.float64)
    yt = torch.tensor(ytr[:, None], dtype=torch.float64)
    rng = np.random.default_rng(seed)
    bs = min(200, len(ytr))
    for _ in range(steps):
        idx = rng.choice(len(ytr), size=bs, replace=False) if len(ytr) > bs else np.arange(len(ytr))
        opt.zero_grad()
        loss = bce(head(mod.features(Xt[idx])), yt[idx])
        loss.backward()
        opt.step()

    with torch.no_grad():
        f_tr = mod.features(Xt).numpy()
        f_te = mod.features(torch.tensor(Xte, dtype=torch.float64)).numpy()
        p_te = torch.sigmoid(head(torch.tensor(f_te))).numpy().ravel()
    auc_vqc = float(roc_auc_score(yte, p_te))
    if not return_pqk:
        return auc_vqc
    K_tr = rbf_kernel(f_tr, f_tr, 1.0 / f_tr.shape[1])
    K_te = rbf_kernel(f_te, f_tr, 1.0 / f_tr.shape[1])
    p_pqk = SVC(kernel="precomputed", C=1.0).fit(K_tr, ytr).decision_function(K_te)
    return auc_vqc, float(roc_auc_score(yte, p_pqk))


def main() -> int:
    selfcheck_nonunitary()
    t0 = time.time()

    results = {}
    pvals = []

    # --- Part A: Non-linear synthetic targets (n=1000, 6 qubits, 5 folds) -
    for kind in ("k5_poly", "trig_pair"):
        rng = np.random.default_rng(31 + (100 if kind == "trig_pair" else 0))
        X = rng.normal(size=(1000, NQ))
        Xs = np.pi * X / np.abs(X).max(axis=0)
        f = np.random.default_rng(22).choice(NQ, size=5 if kind == "k5_poly" else 4, replace=False)
        if kind == "k5_poly":
            score = np.prod(X[:, f], axis=1)
        else:
            score = np.sin(1.8 * X[:, f[0]]) * np.cos(1.8 * X[:, f[1]]) + np.sin(1.5 * X[:, f[2]] * X[:, f[3]])
        y = (score > np.percentile(score, 20)).astype(int)

        skf = StratifiedKFold(5, shuffle=True, random_state=0)
        aucs = defaultdict(list)
        for fi, (tr, te) in enumerate(skf.split(Xs, y)):
            aucs["Unitary_VQC"].append(train_model_and_eval(
                TrainableChannelCircuit, Xs[tr], y[tr], Xs[te], y[te], fi, steps=35, non_unitary=False
            ))
            a_ch, a_pqk = train_model_and_eval(
                TrainableChannelCircuit, Xs[tr], y[tr], Xs[te], y[te], fi, steps=35, return_pqk=True, non_unitary=True
            )
            aucs["Channel_VQC"].append(a_ch)
            aucs["Channel_PQK"].append(a_pqk)
            aucs["LCU_VQC"].append(train_model_and_eval(
                LCUQuantumModel, Xs[tr], y[tr], Xs[te], y[te], fi, steps=35
            ))

            Kr = rbf_kernel(Xs, Xs, 1.0 / (2.0 * NQ))
            aucs["RBF"].append(float(roc_auc_score(
                y[te], SVC(kernel="precomputed", C=1.0).fit(Kr[np.ix_(tr, tr)], y[tr]).decision_function(Kr[np.ix_(te, tr)])
            )))
            aucs["LGBM"].append(float(roc_auc_score(
                y[te], LGBMClassifier(n_estimators=150, num_leaves=31, learning_rate=0.05,
                                      random_state=fi, n_jobs=4, verbose=-1).fit(Xs[tr], y[tr]).predict_proba(Xs[te])[:, 1]
            )))
            aucs["MLP"].append(float(roc_auc_score(
                y[te], MLPClassifier((128, 64), max_iter=250, early_stopping=True, random_state=fi).fit(Xs[tr], y[tr]).predict_proba(Xs[te])[:, 1]
            )))

        best_cl = np.max(np.vstack([aucs[k] for k in ("RBF", "LGBM", "MLP")]), axis=0)
        u_arr = np.array(aucs["Unitary_VQC"])
        for qm in ("Channel_VQC", "Channel_PQK", "LCU_VQC"):
            qf = np.array(aucs[qm])
            d_cl = qf - best_cl
            d_u = qf - u_arr
            pos_cl = int(np.sum(d_cl > 0))
            p_cl = sign_p(pos_cl, len(d_cl))
            cid = f"{kind}/{qm}"
            pvals.append((cid, p_cl))
            results[cid] = {
                "n": 1000,
                "n_folds": len(qf),
                "mean_aucs": {k: float(np.mean(v)) for k, v in aucs.items()},
                "delta_vs_unitary": float(np.mean(d_u)),
                "pos_vs_unitary": int(np.sum(d_u > 0)),
                "delta_vs_best_cl": float(np.mean(d_cl)),
                "pos_vs_best_cl": pos_cl,
                "p_raw_vs_cl": float(p_cl),
            }
        print(
            f"  {kind:14s} | cl={np.mean(best_cl):.3f} | Unit={np.mean(u_arr):.3f} "
            f"Chan={np.mean(aucs['Channel_VQC']):.3f} CPQK={np.mean(aucs['Channel_PQK']):.3f} "
            f"LCU={np.mean(aucs['LCU_VQC']):.3f} | best_d_cl={max(results[f'{kind}/{m}']['delta_vs_best_cl'] for m in ('Channel_VQC','Channel_PQK','LCU_VQC')):+.3f}  [{time.time()-t0:.0f}s]",
            flush=True,
        )

    # --- Part B: Real molecular endpoints (BBB_Martins, CYP3A4_Substrate) -
    split_dir = REPO / "01_data_baselines" / "artifacts_full"
    c = np.load(split_dir / "classical_features.npz", allow_pickle=False)
    master = pd.read_csv(split_dir / "molecules_master.csv")
    id2s = dict(zip(master.mol_id.astype(str), master.canonical_smiles.astype(str)))
    s2c = {id2s[m]: i for i, m in enumerate(c["mol_ids"].astype(str)) if m in id2s}
    morgan, rdk = c["morgan_fp"], c["rdkit_desc"]

    for task in ("BBB_Martins", "CYP3A4_Substrate_CarbonMangels"):
        df = pd.read_csv(split_dir / f"task_{task}_seed1.csv").drop_duplicates("canonical_smiles").reset_index(drop=True)
        keep = [i for i, s in enumerate(df["canonical_smiles"].astype(str)) if s in s2c]
        df = df.iloc[keep].reset_index(drop=True)
        rows = np.array([s2c[s] for s in df["canonical_smiles"].astype(str)])
        y = df["y"].to_numpy().astype(int)
        Xm = morgan[rows]
        Xr = np.nan_to_num(rdk[rows].astype(np.float64), nan=0.0, posinf=0.0, neginf=0.0)
        K_mor = tanimoto_kernel(Xm, Xm)

        scaffs = defaultdict(list)
        for idx, smi in enumerate(df["canonical_smiles"].astype(str)):
            scaffs[export_tdc.compute_murcko_scaffold(smi)].append(idx)
        gl = list(scaffs.values())

        aucs = defaultdict(list)
        for rep in range(2):
            rng = np.random.default_rng(100 + rep)
            perm = rng.permutation(len(gl))
            folds = [[] for _ in range(5)]
            for k, gi in enumerate(perm):
                folds[k % 5].extend(gl[gi])
            for fk in range(5):
                te = np.array(folds[fk], dtype=int)
                tr = np.array([i for j in range(5) if j != fk for i in folds[j]], dtype=int)
                if len(np.unique(y[te])) < 2 or len(np.unique(y[tr])) < 2:
                    continue
                sc = StandardScaler().fit(Xr[tr])
                Ztr, Zte = np.clip(sc.transform(Xr[tr]), -6, 6), np.clip(sc.transform(Xr[te]), -6, 6)
                pca = PCA(n_components=NQ, random_state=rep).fit(Ztr)
                Ptr, Pte = pca.transform(Ztr), pca.transform(Zte)
                mx = np.maximum(np.abs(Ptr).max(axis=0), 1e-6)
                Qtr = np.pi * np.clip(Ptr / mx, -1, 1)
                Qte = np.pi * np.clip(Pte / mx, -1, 1)

                seed_f = rep * 5 + fk
                aucs["Unitary_VQC"].append(train_model_and_eval(
                    TrainableChannelCircuit, Qtr, y[tr], Qte, y[te], seed_f, steps=35, non_unitary=False
                ))
                aucs["Channel_VQC"].append(train_model_and_eval(
                    TrainableChannelCircuit, Qtr, y[tr], Qte, y[te], seed_f, steps=35, non_unitary=True
                ))
                aucs["LCU_VQC"].append(train_model_and_eval(
                    LCUQuantumModel, Qtr, y[tr], Qte, y[te], seed_f, steps=35
                ))

                # Classical matched 6D RBF + full LGBM
                Kr_tr, Kr_te = rbf_kernel(Qtr, Qtr, 1.0 / (2.0 * NQ)), rbf_kernel(Qte, Qtr, 1.0 / (2.0 * NQ))
                aucs["RBF_6d"].append(float(roc_auc_score(
                    y[te], SVC(kernel="precomputed", C=1.0).fit(Kr_tr, y[tr]).decision_function(Kr_te)
                )))
                lgb = LGBMClassifier(n_estimators=200, num_leaves=31, learning_rate=0.05,
                                     random_state=rep, n_jobs=4, verbose=-1).fit(
                    np.hstack([Xm[tr].astype(np.float32), Ztr.astype(np.float32)]), y[tr]
                )
                aucs["LGBM_full"].append(float(roc_auc_score(
                    y[te], lgb.predict_proba(np.hstack([Xm[te].astype(np.float32), Zte.astype(np.float32)]))[:, 1]
                )))

        best_cl = np.maximum(np.array(aucs["RBF_6d"]), np.array(aucs["LGBM_full"]))
        u_arr = np.array(aucs["Unitary_VQC"])
        for qm in ("Channel_VQC", "LCU_VQC"):
            qf = np.array(aucs[qm])
            d_cl = qf - best_cl
            d_u = qf - u_arr
            pos_cl = int(np.sum(d_cl > 0))
            p_cl = sign_p(pos_cl, len(d_cl))
            cid = f"{task}/{qm}"
            pvals.append((cid, p_cl))
            results[cid] = {
                "n": int(len(y)),
                "n_folds": len(qf),
                "mean_aucs": {k: float(np.mean(v)) for k, v in aucs.items()},
                "delta_vs_unitary": float(np.mean(d_u)),
                "pos_vs_unitary": int(np.sum(d_u > 0)),
                "delta_vs_best_cl": float(np.mean(d_cl)),
                "pos_vs_best_cl": pos_cl,
                "p_raw_vs_cl": float(p_cl),
            }
        print(
            f"  {task:20s} | FullLGB={np.mean(aucs['LGBM_full']):.3f} RBF6={np.mean(aucs['RBF_6d']):.3f} | "
            f"Unit={np.mean(u_arr):.3f} Chan={np.mean(aucs['Channel_VQC']):.3f} LCU={np.mean(aucs['LCU_VQC']):.3f} | "
            f"best_d_cl={max(results[f'{task}/{m}']['delta_vs_best_cl'] for m in ('Channel_VQC','LCU_VQC')):+.3f}  [{time.time()-t0:.0f}s]",
            flush=True,
        )

    hadj = holm(pvals)
    survivors = []
    for cid, p in hadj.items():
        results[cid]["p_holm"] = float(p)
        if results[cid]["delta_vs_best_cl"] > 0 and p < 0.05:
            survivors.append(cid)

    print(f"\nDone in {time.time()-t0:.1f}s | Non-Unitary cells: {len(results)} | Holm survivors vs classical: {len(survivors)}")
    OUT.write_text(json.dumps({
        "design": {"nq": NQ, "depth": DEPTH, "models": ["Unitary_VQC", "Channel_VQC", "Channel_PQK", "LCU_VQC"]},
        "cells": results,
        "survivors": survivors,
    }, indent=2), encoding="utf-8")
    print(f"wrote {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
