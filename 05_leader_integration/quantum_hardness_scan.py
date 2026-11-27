"""Find molecules where correlated physics is genuinely hard for classical methods.

WHY THIS EXISTS
---------------
Every quantum arm in this project was classically simulable: the IQP kernel has a
closed-form phase structure, and the electronic descriptors are HF/MP2 on systems
small enough for a laptop. A classically reproducible quantum feature cannot beat a
classical model, so 315 cells returned zero -- by construction, not by bad luck.

The only route to a real advantage is a molecule whose correlated physics a
classical method cannot reproduce cheaply. This script ranks molecules by
*classical hardness* proxies that are computable in seconds:

  mp2_corr_per_e      MP2 correlation energy per electron (strong correlation)
  no_occupation_spread  spread of MP2 natural-orbital occupations (0/2 = closed shell)
  homo_lumo_gap_ev    small gap -> near-degeneracy -> multireference risk
  hf_mp2_ratio        |E_MP2| / |E_HF| -- fraction of binding energy from correlation

CCSD would be a better hardness measure but needs more RAM than this machine has
(measured: a 55 MB allocation failed at 3.5 GB free), so the ranking uses MP2. That
is a real limitation, recorded rather than hidden: a molecule can be MP2-easy and
CCSD-hard.

The output is a RANKED LIST, not a claim. Being in the top decile means "worth a
quantum calculation", not "quantum will win".

Usage:
    python 05_leader_integration/quantum_hardness_scan.py --limit 40 --shard 0/1
Writes: 05_leader_integration/hardness_scan_shard<N>.json
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

# Set BLAS thread limits BEFORE numpy/pyscf import. Passing them on the command
# line does not reliably reach a Windows subprocess: this same failure
# ("Memory allocation still failed after 10 retries") killed the integration test
# at 2.9 GB free, and setting them in-process is the only reliable fix.
for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
# PySCF writes scratch ERIs to a temp directory. Several shards running at once
# on Windows collide on the same path and die with
# "PermissionError [WinError 32] ... being used by another process". Give each
# shard its own scratch root.
_scratch = Path(os.environ.get("TEMP", ".")) / f"pyscf_shard_{os.getpid()}"
_scratch.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("PYSCF_TMPDIR", str(_scratch))

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "01_data_baselines" / "tdc_export"))

SPLITS = REPO / "01_data_baselines" / "artifacts_full"
OUT_DIR = REPO / "05_leader_integration"

HARTREE_KCAL = 627.5094740631


def analyse(smiles: str, max_atoms: int = 60) -> dict | None:
    """HF + MP2 correlation diagnostics for one molecule. ~2 s when it converges."""
    from pyscf import gto, scf, mp
    from rdkit import Chem
    from rdkit.Chem import AllChem
    from rdkit import RDLogger
    RDLogger.DisableLog("rdApp.*")

    m = Chem.MolFromSmiles(smiles)
    if m is None:
        return None
    m = Chem.AddHs(m)
    natoms = m.GetNumAtoms()
    if natoms > max_atoms:
        return None
    if AllChem.EmbedMolecule(m, randomSeed=42, maxAttempts=20) < 0:
        return None

    atoms = []
    conf = m.GetConformer()
    for i in range(natoms):
        a = m.GetAtomWithIdx(i)
        p = conf.GetAtomPosition(i)
        atoms.append((a.GetSymbol(), (p.x, p.y, p.z)))

    pm = gto.Mole()
    pm.atom = atoms
    pm.basis = "sto-3g"
    pm.verbose = 0
    try:
        pm.build()
    except Exception:
        return None
    if pm.nelectron % 2:
        return None

    try:
        mf = scf.RHF(pm)
        mf.conv_tol = 1e-6
        mf.max_cycle = 60
        mf.kernel()
        if not mf.converged:
            mf = scf.newton(mf)
            mf.kernel()
        if not mf.converged:
            return None
    except Exception:
        return None

    nocc = pm.nelectron // 2
    e_hf = float(mf.e_tot)
    mo_e = np.asarray(mf.mo_energy)
    gap = float(mo_e[nocc:].min() - mo_e[:nocc].max()) if len(mo_e) > nocc else 0.0

    try:
        pt = mp.MP2(mf)
        pt.max_memory = 800
        e_corr, _ = pt.kernel()
        # MP2 natural-orbital occupations. make_rdm1() returns a bare array in
        # this PySCF version, not a (dm1, dm2) tuple -- unpacking it raised
        # ValueError, the except below swallowed it, and every molecule returned
        # None (0 of 8 succeeded). Handle both shapes.
        rdm = pt.make_rdm1()
        no = rdm if isinstance(rdm, np.ndarray) else rdm[0]
        occ = np.linalg.eigvalsh(np.asarray(no))
        spread = float(np.std(occ))
    except Exception:
        return None

    nelec = float(pm.nelectron)
    return {
        "smiles": smiles,
        "n_atoms": natoms,
        "n_basis": int(pm.nbas),
        "e_hf": e_hf,
        "e_corr": float(e_corr),
        "mp2_corr_per_e": float(e_corr) / nelec,
        "hf_mp2_ratio": float(abs(e_corr) / max(abs(e_hf), 1e-9)),
        "homo_lumo_gap_ev": gap,
        "no_occupation_spread": spread,
        "e_corr_kcal": float(e_corr) * HARTREE_KCAL,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=40)
    ap.add_argument("--shard", type=str, default="0/1", help="i/n")
    ap.add_argument("--offset", type=int, default=0)
    args = ap.parse_args()

    i, n = (int(x) for x in args.shard.split("/"))

    # pool from every task, deduplicated -- diversity matters more than per-task depth
    seen: set[str] = set()
    pool: list[str] = []
    for f in sorted(SPLITS.glob("task_*_seed1.csv")):
        df = pd.read_csv(f, usecols=["canonical_smiles"])
        for s in df["canonical_smiles"].astype(str).unique():
            if s not in seen:
                seen.add(s)
                pool.append(s)
    # deterministic shard + slice
    mine = pool[i::n][args.offset:args.offset + args.limit]

    rows, t0 = [], time.time()
    for k, smi in enumerate(mine):
        r = analyse(smi)
        if r is not None:
            rows.append(r)
        if (k + 1) % 10 == 0:
            el = time.time() - t0
            print(f"  shard {i}: {k+1}/{len(mine)} ok={len(rows)} "
                  f"{el:.0f}s ({el/(k+1):.2f}s/mol)", flush=True)

    out = OUT_DIR / f"hardness_scan_shard{i}.json"
    out.write_text(json.dumps({"shard": args.shard, "pool_size": len(pool),
                               "tested": len(mine), "rows": rows}, indent=2),
                   encoding="utf-8")
    print(f"shard {i}: {len(rows)} molecules in {time.time()-t0:.0f}s -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())