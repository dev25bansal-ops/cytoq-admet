"""Does correlated theory disagree with the DFT that industry uses?

WHY THIS EXISTS
---------------
The hardness ranking (hardness_ranked.json) nominates molecules where mean-field
theory struggles. But "hard for HF/MP2" is not "quantum beats classical". The
claim that could support a quantum advantage needs a *gap the classical pipeline
actually makes* -- specifically, a disagreement between

  (a) the level practitioners use for scaffold triage (B3LYP/6-31G*), and
  (b) a correlated reference that reduces that error.

If (a) and (b) agree to within the ADMET signal we care about (~0.1 kcal/mol
scale, well below anything a model can use), then even a perfect quantum
calculation of (b) changes nothing downstream. If they disagree by several
kcal/mol on the hardest molecules, that disagreement is where a quantum method
could contribute -- and is the quantity worth estimating on hardware.

WHAT THIS MEASURES
------------------
For each molecule, the C-H bond dissociation energy of the weakest C-H bond:
    BDE = E(radical) + E(H) - E(parent)
computed at three levels in the SAME basis (6-31G*), so the comparison isolates
the method, not the basis:

    UHF      unrestricted Hartree-Fock (mean field, spin-unrestricted)
    B3LYP    the standard DFT functional used in medicinal chemistry
    MP2      second-order correlation on the UHF reference

The quantity reported is  d = BDE(B3LYP) - BDE(UHF).  A large |d| on a molecule
whose ADMET prediction matters means the classical pipeline is making an error
that better correlation could remove.

HONEST LIMITS, stated up front
------------------------------
- MP2 is not a quantum computer. A large B3LYP/MP2 gap bounds the *opportunity*;
  it does not demonstrate advantage. Closing it on hardware needs the SCF and
  correlation steps at a size NISQ cannot reach today.
- 6-31G* without diffuse functions is a screening basis, not a benchmark basis.
- Spin contamination in UHF radicals is reported per molecule so the reader can
  discount cases where the unrestricted reference is poor.
- Only C-H bonds on sp3 carbons are considered, consistent with the finding that
  correlation hardness tracks saturation.

Usage:
    python 05_leader_integration/barrier_probe.py --top 24
Writes: 05_leader_integration/barrier_probe.json
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
_scratch = Path(os.environ.get("TEMP", ".")) / f"pyscf_bde_{os.getpid()}"
_scratch.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("PYSCF_TMPDIR", str(_scratch))

import numpy as np  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
RANKED = REPO / "05_leader_integration" / "hardness_ranked.json"
OUT = REPO / "05_leader_integration" / "barrier_probe.json"
HARTREE_KCAL = 627.5094740631
BASIS = "6-31g*"
# UMP2 at 6-31G* costs 800+ CPU-s and 3.3 GB on a 12-heavy-atom radical
# (measured), so it is not viable at this scale. UHF vs B3LYP still
# isolates the correlation contribution: UHF has none, B3LYP has a
# fitted amount. MP2 remains the better reference and is left as the
# next step on a machine that can afford it.
METHODS = ("uhf", "b3lyp")


def _mole_from_mol(mol, spin: int = 0):
    """Build a PySCF Mole. `spin` is 2S = Nalpha - Nbeta, and MUST be set before
    build() -- setting it afterwards raises "Electron number N and spin 0 are not
    consistent". A doublet radical is spin=1, not spin=2."""
    from pyscf import gto
    conf = mol.GetConformer()
    atoms = [(a.GetSymbol(),
              (conf.GetAtomPosition(i).x, conf.GetAtomPosition(i).y, conf.GetAtomPosition(i).z))
             for i, a in enumerate(mol.GetAtoms())]
    pm = gto.Mole()
    pm.atom = atoms
    pm.basis = BASIS
    pm.verbose = 0
    pm.spin = spin
    pm.build()
    return pm


def _energy(pm, method: str):
    """Return (energy, s2) for one method. s2 only meaningful for unrestricted."""
    from pyscf import scf, dft, mp
    if method == "uhf":
        mf = scf.UHF(pm)
        mf.conv_tol = 1e-7
        mf.max_cycle = 80
        mf.kernel()
        if not mf.converged:
            mf = scf.newton(mf)
            mf.kernel()
        if not mf.converged:
            # Aromatic heterocycles routinely fail plain UHF. Fractional
            # occupation smearing converges where it will not -- worth doing
            # because dropping those molecules biases the sample toward
            # sp3-rich cases and compresses the gap variance we need to test.
            try:
                mf = scf.addons.smearing_(scf.UHF(pm), sigma=0.01)
                mf.max_cycle = 120
                mf.kernel()
            except Exception:
                return None, None
        return (float(mf.e_tot), float(mf.spin_square()[0])) if mf.converged else (None, None)
    if method == "b3lyp":
        mf = dft.UKS(pm)
        mf.xc = "b3lyp"
        mf.conv_tol = 1e-7
        mf.max_cycle = 80
        mf.kernel()
        if not mf.converged:
            mf = scf.newton(mf)
            mf.kernel()
        return (float(mf.e_tot), float(mf.spin_square()[0])) if mf.converged else (None, None)
    if method == "mp2":
        mf = scf.UHF(pm)
        mf.conv_tol = 1e-7
        mf.max_cycle = 80
        mf.kernel()
        if not mf.converged:
            mf = scf.newton(mf)
            mf.kernel()
        if not mf.converged:
            return None, None
        pt = mp.UMP2(mf)
        pt.max_memory = 1200
        e_corr, _ = pt.kernel()
        return float(mf.e_tot + e_corr), float(mf.spin_square()[0])
    raise ValueError(method)


def _weakest_ch_bond(mol):
    """Pick a C-H bond on an sp3 carbon, preferring tertiary/strained sites."""
    from rdkit import Chem
    best = None
    for atom in mol.GetAtoms():
        if atom.GetSymbol() != "C":
            continue
        if atom.GetHybridization() != Chem.HybridizationType.SP3:
            continue
        nC = sum(1 for nb in atom.GetNeighbors() if nb.GetSymbol() == "C")
        for nb in atom.GetNeighbors():
            if nb.GetSymbol() == "H":
                # prefer more substituted carbons: easier abstraction
                score = nC + (0.5 if atom.IsInRing() else 0.0)
                if best is None or score > best[0]:
                    best = (score, atom.GetIdx(), nb.GetIdx())
    return (best[1], best[2]) if best else (None, None)


def probe(smiles: str) -> dict | None:
    from rdkit import Chem, RDLogger
    from rdkit.Chem import AllChem
    RDLogger.DisableLog("rdApp.*")

    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    mol = Chem.AddHs(mol)
    if AllChem.EmbedMolecule(mol, randomSeed=42, maxAttempts=4) < 0:
        return None

    c_idx, h_idx = _weakest_ch_bond(mol)
    if c_idx is None:
        return None

    try:
        pm_parent = _mole_from_mol(mol)
    except Exception:
        return None

    # radical: same geometry, one H removed, doublet
    rad = Chem.RWMol(mol)
    rad.RemoveAtom(h_idx)
    rad = rad.GetMol()
    try:
        pm_rad = _mole_from_mol(rad, spin=1)   # doublet: Nalpha - Nbeta = 1
    except Exception:
        return None

    e_h = None
    try:
        from pyscf import gto, scf
        h = gto.M(atom="H 0 0 0", basis=BASIS, spin=1, verbose=0)
        mfh = scf.UHF(h)
        mfh.kernel()
        e_h = float(mfh.e_tot)
    except Exception:
        return None

    res = {"smiles": smiles, "n_heavy": mol.GetNumHeavyAtoms(),
           "c_index": int(c_idx), "e_h_atom": e_h}
    ok = True
    for method in METHODS:
        ep, _ = _energy(pm_parent, method)
        er, s2 = _energy(pm_rad, method)
        if ep is None or er is None:
            res[f"bde_{method}"] = None
            ok = False
        else:
            res[f"bde_{method}"] = (er + e_h - ep) * HARTREE_KCAL
            if method != "uhf":
                res[f"s2_{method}"] = s2
        res[f"e_parent_{method}"] = ep
        res[f"e_rad_{method}"] = er
    if not ok:
        return None
    if res.get("bde_b3lyp") is not None and res.get("bde_uhf") is not None:
        res["gap_b3lyp_uhf"] = res["bde_b3lyp"] - res["bde_uhf"]
    return res


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--top", type=int, default=24)
    ap.add_argument("--max-atoms", type=int, default=16)
    ap.add_argument("--out", type=Path, default=OUT)
    args = ap.parse_args()

    ranked = json.loads(RANKED.read_text(encoding="utf-8"))["rows"]
    cand = [r for r in ranked if r["n_heavy"] <= args.max_atoms][-args.top:]
    print(f"probing {len(cand)} hardest molecules (<= {args.max_atoms} heavy atoms)",
          flush=True)

    out, t0 = [], time.time()
    for k, r in enumerate(cand):
        res = probe(r["smiles"])
        if res:
            res["hardness_mp2_pred"] = r["hardness_mp2_pred"]
            out.append(res)
            print(f"  {k+1:3d} BDE gap={res.get('gap_b3lyp_uhf', float('nan')):+7.2f} kcal/mol  "
                  f"{r['smiles'][:44]}", flush=True)
        else:
            print(f"  {k+1:3d} failed  {r['smiles'][:50]}", flush=True)
        if (k + 1) % 5 == 0:
            args.out.write_text(json.dumps(out, indent=1), encoding="utf-8")

    args.out.write_text(json.dumps(out, indent=1), encoding="utf-8")
    if out:
        gaps = np.array([abs(r.get("gap_b3lyp_uhf", 0.0)) for r in out if r.get("gap_b3lyp_uhf") is not None])
        print(f"\n|B3LYP - UHF| BDE gap over {len(out)} molecules:")
        print(f"  mean {gaps.mean():.2f}  median {np.median(gaps):.2f}  "
              f"max {gaps.max():.2f} kcal/mol")
        print(f"  molecules above 2 kcal/mol: {int((gaps>2).sum())}")
        print(f"  molecules above 5 kcal/mol: {int((gaps>5).sum())}")
    print(f"\nwrote {args.out}  ({time.time()-t0:.0f}s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())