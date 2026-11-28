"""Edge-Aware Variational Quantum Graph Attention (QGAT, arXiv:2610.04588v1)
vs Structurally Matched Classical GATv2 and LightGBM on Molecular Graphs.

WHY THIS EXISTS
---------------
Every model tested across our first 22 batteries (757 cells) operated on fixed
tabular vectors (Morgan/RDKit/PCA) or isolated atoms. None performed graph
message passing over molecular bonds.

`arXiv:2610.04588v1` ("Variational Quantum Attention for Molecular Graph
Learning", Oct 2026) proposes an edge-aware quantum attention mechanism (`QGAT`)
where the receiving atom, neighboring atom, and connecting bond jointly
parameterize a variational quantum circuit that outputs attention weights,
reporting steady gains over `GATv2` on `BBBP` across six circuit designs.

This script builds a batched molecular-graph message-passing benchmark from
RDKit molecular graphs and tests:
  1. `QGAT_4q`: 2-layer graph attention network where edge attention logits
     come from a 4-qubit data-reuploading quantum circuit fed by
     (h_dst, h_src, e_bond) -> Bloch+ZZ observables (18 dims) -> scalar logit.
  2. `GATv2_Matched`: structurally identical 2-layer graph attention network
     (identical atom/bond encoders, identical 4-dim bottleneck, identical
     hidden width and readout) replacing ONLY the quantum circuit with a
     parameter-matched classical GELU MLP (`GATv2` edge scorer).
  3. `LGBM_Full`: 2048-bit Morgan + 200 RDKit anchor on identical folds.

Evaluated via 5-fold Bemis-Murcko scaffold CV on `BBB_Martins` (BBBP) and
`CYP3A4_Substrate_CarbonMangels`. Self-check verifies the 4-qubit edge circuit
against Qiskit Statevector (<1e-12) before training.

Usage:
    02_quantum_chemistry_sqd/.venv/Scripts/python.exe 05_leader_integration/quantum_graph_attention_qgat.py
Writes: 05_leader_integration/quantum_graph_attention_results.json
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
from rdkit import Chem, RDLogger
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

RDLogger.DisableLog("rdApp.*")

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "05_leader_integration"))
sys.path.insert(0, str(REPO / "01_data_baselines" / "tdc_export"))

import export_tdc  # noqa: E402
from quantum_pqk_allin_real import holm, sign_p  # noqa: E402
from quantum_trainable_vqc_qka import TrainableReuploadCircuit  # noqa: E402

OUT = REPO / "05_leader_integration" / "quantum_graph_attention_results.json"

torch.set_default_dtype(torch.float64)

NQ = 4
DEPTH = 2
ATOM_DIM = 15
BOND_DIM = 6
HID_DIM = 32


def featurize_mol(smi: str):
    mol = Chem.MolFromSmiles(smi)
    if mol is None or mol.GetNumAtoms() < 2:
        return None
    hyb_list = [
        Chem.HybridizationType.SP,
        Chem.HybridizationType.SP2,
        Chem.HybridizationType.SP3,
        Chem.HybridizationType.SP3D,
    ]
    anum_list = [6, 7, 8, 9, 15, 16, 17, 35]
    nodes = []
    for a in mol.GetAtoms():
        an = a.GetAtomicNum()
        oh_an = [1.0 if an == z else 0.0 for z in anum_list] + [1.0 if an not in anum_list else 0.0]
        oh_hyb = [1.0 if a.GetHybridization() == h else 0.0 for h in hyb_list]
        nodes.append(
            oh_an
            + oh_hyb
            + [float(a.GetDegree()) / 4.0, float(a.GetIsAromatic())]
        )
    X_node = np.asarray(nodes, dtype=np.float64)

    src, dst, edges = [], [], []
    btypes = [
        Chem.BondType.SINGLE,
        Chem.BondType.DOUBLE,
        Chem.BondType.TRIPLE,
        Chem.BondType.AROMATIC,
    ]
    for b in mol.GetBonds():
        u, v = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
        bt = [1.0 if b.GetBondType() == t else 0.0 for t in btypes]
        ef = bt + [float(b.GetIsConjugated()), float(b.IsInRing())]
        src.extend([u, v])
        dst.extend([v, u])
        edges.extend([ef, ef])
    if not src:
        return None
    return (
        X_node,
        np.asarray(src, dtype=np.int64),
        np.asarray(dst, dtype=np.int64),
        np.asarray(edges, dtype=np.float64),
    )


def batch_graphs(graphs: list[tuple], device=None):
    """Pack a list of (X_node, src, dst, E_edge) into one disjoint super-graph."""
    xs, srcs, dsts, es, mol_idx = [], [], [], [], []
    offset = 0
    for gi, (xn, s, d, e) in enumerate(graphs):
        n_a = xn.shape[0]
        xs.append(xn)
        srcs.append(s + offset)
        dsts.append(d + offset)
        es.append(e)
        mol_idx.append(np.full(n_a, gi, dtype=np.int64))
        offset += n_a
    return (
        torch.tensor(np.vstack(xs), dtype=torch.float64, device=device),
        torch.tensor(np.concatenate(srcs), dtype=torch.long, device=device),
        torch.tensor(np.concatenate(dsts), dtype=torch.long, device=device),
        torch.tensor(np.vstack(es), dtype=torch.float64, device=device),
        torch.tensor(np.concatenate(mol_idx), dtype=torch.long, device=device),
        len(graphs),
    )


def edge_softmax(logits: torch.Tensor, dst: torch.Tensor, n_nodes: int) -> torch.Tensor:
    """Numerically stable segment softmax over incoming edges per destination node."""
    # Subtract per-node max (approximated cleanly via scatter_reduce or detached max)
    mx = torch.full((n_nodes,), -1e9, dtype=logits.dtype, device=logits.device)
    mx.scatter_reduce_(0, dst, logits.detach(), reduce="amax", include_self=True)
    exp_l = torch.exp(torch.clamp(logits - mx[dst], -20.0, 20.0))
    denom = torch.zeros((n_nodes,), dtype=logits.dtype, device=logits.device)
    denom.index_add_(0, dst, exp_l)
    return exp_l / (denom[dst] + 1e-12)


class EdgeGATLayer(nn.Module):
    """Single message-passing layer with either QGAT (4-qubit circuit) or GATv2 scorer."""

    def __init__(self, hid: int, bond_dim: int, use_quantum: bool):
        super().__init__()
        self.use_quantum = use_quantum
        self.proj_edge = nn.Linear(2 * hid + bond_dim, NQ)
        self.val_net = nn.Linear(hid + bond_dim, hid)
        if use_quantum:
            self.qcirc = TrainableReuploadCircuit(nq=NQ, depth=DEPTH, init_alpha=0.45)
            n_obs = 3 * NQ + NQ * (NQ - 1) // 2  # 18 for NQ=4
            self.attn_head = nn.Linear(n_obs, 1)
        else:
            # Parameter-matched classical GATv2-style scorer on the same 4-dim bottleneck
            self.c_scorer = nn.Sequential(
                nn.Linear(NQ, 18),
                nn.GELU(),
                nn.Linear(18, 1),
            )
        self.upd = nn.Sequential(nn.Linear(2 * hid, hid), nn.GELU())

    def forward(self, h: torch.Tensor, src: torch.Tensor, dst: torch.Tensor, e: torch.Tensor) -> torch.Tensor:
        edge_in = torch.cat([h[dst], h[src], e], dim=1)
        z = torch.tanh(self.proj_edge(edge_in)) * np.pi
        if self.use_quantum:
            obs = self.qcirc.features(z)
            logits = self.attn_head(obs).squeeze(1)
        else:
            logits = self.c_scorer(z).squeeze(1)
        alpha = edge_softmax(logits, dst, h.shape[0])
        msg = self.val_net(torch.cat([h[src], e], dim=1)) * alpha[:, None]
        agg = torch.zeros_like(h)
        agg.index_add_(0, dst, msg)
        return self.upd(torch.cat([h, agg], dim=1))


class MolecularGAT(nn.Module):
    def __init__(self, use_quantum: bool):
        super().__init__()
        self.enc = nn.Sequential(nn.Linear(ATOM_DIM, HID_DIM), nn.GELU())
        self.l1 = EdgeGATLayer(HID_DIM, BOND_DIM, use_quantum=use_quantum)
        self.l2 = EdgeGATLayer(HID_DIM, BOND_DIM, use_quantum=use_quantum)
        self.head = nn.Sequential(
            nn.Linear(2 * HID_DIM, HID_DIM),
            nn.GELU(),
            nn.Linear(HID_DIM, 1),
        )

    def forward(self, xn, src, dst, e, mol_idx, n_mols: int) -> torch.Tensor:
        h = self.enc(xn)
        h = h + self.l1(h, src, dst, e)
        h = h + self.l2(h, src, dst, e)
        # Mean + max pool per molecule
        mean_p = torch.zeros((n_mols, HID_DIM), dtype=h.dtype, device=h.device)
        cnt = torch.zeros((n_mols, 1), dtype=h.dtype, device=h.device)
        mean_p.index_add_(0, mol_idx, h)
        cnt.index_add_(0, mol_idx, torch.ones((h.shape[0], 1), dtype=h.dtype, device=h.device))
        mean_p = mean_p / torch.clamp(cnt, min=1.0)
        max_p = torch.full((n_mols, HID_DIM), -1e9, dtype=h.dtype, device=h.device)
        max_p.scatter_reduce_(0, mol_idx[:, None].expand_as(h), h, reduce="amax", include_self=True)
        return self.head(torch.cat([mean_p, max_p], dim=1)).squeeze(1)


def train_and_eval_gat(graphs, y, tr_idx, te_idx, use_quantum: bool, seed: int, epochs: int = 24) -> float:
    torch.manual_seed(seed)
    model = MolecularGAT(use_quantum=use_quantum)
    opt = torch.optim.Adam(model.parameters(), lr=5e-3, weight_decay=1e-4)
    bce = nn.BCEWithLogitsLoss()
    rng = np.random.default_rng(seed)

    bs = 128
    for _ in range(epochs):
        perm = rng.permutation(tr_idx)
        model.train()
        for start in range(0, len(perm), bs):
            bi = perm[start:start + bs]
            xn, src, dst, e, mi, nm = batch_graphs([graphs[i] for i in bi])
            yb = torch.tensor(y[bi], dtype=torch.float64)
            opt.zero_grad()
            loss = bce(model(xn, src, dst, e, mi, nm), yb)
            loss.backward()
            opt.step()

    model.eval()
    preds = []
    with torch.no_grad():
        for start in range(0, len(te_idx), 256):
            bi = te_idx[start:start + 256]
            xn, src, dst, e, mi, nm = batch_graphs([graphs[i] for i in bi])
            preds.append(torch.sigmoid(model(xn, src, dst, e, mi, nm)).numpy())
    return float(roc_auc_score(y[te_idx], np.concatenate(preds)))


def selfcheck_4q() -> None:
    from qiskit import QuantumCircuit
    from qiskit.quantum_info import Statevector

    circ = TrainableReuploadCircuit(nq=NQ, depth=DEPTH, init_alpha=0.45)
    x = np.array([0.4, -1.1, 0.8, -0.3])
    with torch.no_grad():
        sv_t = circ.statevector(torch.tensor(x[None, :], dtype=torch.float64)).numpy()[0]
    qc = QuantumCircuit(NQ)
    for l in range(DEPTH):
        for q in range(NQ):
            qc.ry(0.45 * x[q] + 0.3 * l, q)
        for q in range(NQ):
            qc.rz(0.90 * x[q] + 0.4 * l, q)
        for i in range(NQ):
            for j in range(i + 1, NQ):
                qc.rzz(0.2025 * x[i] * x[j] + 0.25, i, j)
    diff = float(np.max(np.abs(np.asarray(Statevector(qc).data) - sv_t)))
    print(f"4q QGAT selfcheck max |diff vs Qiskit| = {diff:.2e}")
    assert diff < 1e-12


def main() -> int:
    selfcheck_4q()
    t0 = time.time()

    split_dir = REPO / "01_data_baselines" / "artifacts_full"
    c = np.load(split_dir / "classical_features.npz", allow_pickle=False)
    master = pd.read_csv(split_dir / "molecules_master.csv")
    id2s = dict(zip(master.mol_id.astype(str), master.canonical_smiles.astype(str)))
    s2c = {id2s[m]: i for i, m in enumerate(c["mol_ids"].astype(str)) if m in id2s}
    morgan, rdk = c["morgan_fp"], c["rdkit_desc"]

    results = {}
    pvals = []

    for task, max_n, n_reps in (("BBB_Martins", 1400, 1), ("CYP3A4_Substrate_CarbonMangels", 667, 2)):
        df = pd.read_csv(split_dir / f"task_{task}_seed1.csv").drop_duplicates("canonical_smiles").reset_index(drop=True)
        keep_idx, graphs, smis = [], [], []
        for i, s in enumerate(df["canonical_smiles"].astype(str)):
            if s not in s2c:
                continue
            g = featurize_mol(s)
            if g is None:
                continue
            keep_idx.append(i)
            graphs.append(g)
            smis.append(s)
        df = df.iloc[keep_idx].reset_index(drop=True)
        if len(df) > max_n:
            sel = np.random.default_rng(42).choice(len(df), size=max_n, replace=False)
            df = df.iloc[sel].reset_index(drop=True)
            graphs = [graphs[i] for i in sel]
            smis = [smis[i] for i in sel]

        rows = np.array([s2c[s] for s in smis])
        y = df["y"].to_numpy().astype(int)
        Xm = morgan[rows]
        Xr = np.nan_to_num(rdk[rows].astype(np.float64), nan=0.0, posinf=0.0, neginf=0.0)

        scaffs = defaultdict(list)
        for idx, smi in enumerate(smis):
            scaffs[export_tdc.compute_murcko_scaffold(smi)].append(idx)
        gl = list(scaffs.values())

        aucs = defaultdict(list)
        for rep in range(n_reps):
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

                seed_f = rep * 5 + fk
                aucs["GATv2_Matched"].append(train_and_eval_gat(graphs, y, tr, te, use_quantum=False, seed=seed_f))
                aucs["QGAT_4q"].append(train_and_eval_gat(graphs, y, tr, te, use_quantum=True, seed=seed_f))

                sc = StandardScaler().fit(Xr[tr])
                Xtr_c = np.hstack([Xm[tr].astype(np.float32), np.clip(sc.transform(Xr[tr]), -6, 6).astype(np.float32)])
                Xte_c = np.hstack([Xm[te].astype(np.float32), np.clip(sc.transform(Xr[te]), -6, 6).astype(np.float32)])
                lgb = LGBMClassifier(n_estimators=200, num_leaves=31, learning_rate=0.05,
                                     random_state=seed_f, n_jobs=4, verbose=-1).fit(Xtr_c, y[tr])
                aucs["LGBM_Full"].append(float(roc_auc_score(y[te], lgb.predict_proba(Xte_c)[:, 1])))

        q_arr = np.array(aucs["QGAT_4q"])
        g_arr = np.array(aucs["GATv2_Matched"])
        l_arr = np.array(aucs["LGBM_Full"])
        best_cl = np.maximum(g_arr, l_arr)
        d_gat = q_arr - g_arr
        d_all = q_arr - best_cl
        pos_all = int(np.sum(d_all > 0))
        p_raw = sign_p(pos_all, len(d_all))
        pvals.append((task, p_raw))

        results[task] = {
            "n": int(len(y)),
            "n_folds": len(q_arr),
            "mean_aucs": {k: float(np.mean(v)) for k, v in aucs.items()},
            "delta_vs_gatv2": float(np.mean(d_gat)),
            "pos_vs_gatv2": int(np.sum(d_gat > 0)),
            "delta_vs_best_cl": float(np.mean(d_all)),
            "pos_vs_best_cl": pos_all,
            "p_raw": float(p_raw),
        }
        print(
            f"  {task:30s} (n={len(y):4d}, folds={len(q_arr):2d}) | LGBM={np.mean(l_arr):.3f} "
            f"GATv2={np.mean(g_arr):.3f} QGAT4q={np.mean(q_arr):.3f} | "
            f"d_gat={np.mean(d_gat):+.4f} ({int(np.sum(d_gat>0))}/{len(q_arr)}), "
            f"d_all={np.mean(d_all):+.4f} ({pos_all}/{len(q_arr)})  [{time.time()-t0:.0f}s]",
            flush=True,
        )

    hadj = holm(pvals)
    survivors = []
    for t, p in hadj.items():
        results[t]["p_holm"] = float(p)
        if results[t]["delta_vs_best_cl"] > 0 and p < 0.05:
            survivors.append(t)

    print(f"\nDone in {time.time()-t0:.1f}s | QGAT cells: {len(results)} | Holm survivors: {len(survivors)}")
    OUT.write_text(json.dumps({
        "design": {"nq": NQ, "depth": DEPTH, "hid_dim": HID_DIM, "epochs": 24,
                   "comparison": "QGAT_4q vs parameter-matched GATv2_Matched and LGBM_Full"},
        "cells": results,
        "survivors": survivors,
    }, indent=2), encoding="utf-8")
    print(f"wrote {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
