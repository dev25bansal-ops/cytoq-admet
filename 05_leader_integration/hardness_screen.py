"""Stage A: cheap screen for correlation-hardness across the whole corpus.

WHY THIS EXISTS
---------------
Running HF+MP2 on 43,629 molecules costs ~15 days (measured: 3 s at 10 heavy
atoms, 50-60 s at 22-24). Screening by a cheap proxy and computing MP2 only on the
top candidates makes the expensive step land where it can matter.

The proxy must correlate with *correlated hardness* -- how badly a single-reference
mean-field description fails. The physical drivers are:

  polarizability        correlation energy scales roughly with alpha^2
  low-lying gap         near-degeneracy -> multireference character
  heteroatom density    lone pairs, n->pi* and sigma* -> sigma* excitations
  weak bonds            N-O, N-N, O-O, S-S dissociate with large correlation
  ring strain           small/spiro/bridged rings raise correlation
  conjugation extent    extended pi systems need more correlation

No quantum chemistry is run here. This stage is a ranking, nothing more.

Usage:
    python 05_leader_integration/hardness_screen.py
Writes: 05_leader_integration/hardness_screen.json
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import Crippen, Descriptors, Lipinski, rdMolDescriptors

RDLogger.DisableLog("rdApp.*")

REPO = Path(__file__).resolve().parents[1]
SPLITS = REPO / "01_data_baselines" / "artifacts_full"
OUT = REPO / "05_leader_integration" / "hardness_screen.json"

# bonds whose breaking is dominated by correlation
WEAK_BOND = re.compile(r"\[(N|O|S)\]-\[(N|O|S)\]")


def score(mol) -> dict | None:
    try:
        nheavy = mol.GetNumHeavyAtoms()
        if nheavy < 8 or nheavy > 30:
            return None
        smi = Chem.MolToSmiles(mol)

        # NOT MolMR: it is dominated by atomic number, so it ranks poly-iodinated
        # and poly-brominated compounds at the top. Those are dense, not
        # correlation-hard. Correlation energy scales with (a) polarizability per
        # *volume* and (b) how many low-lying excitations exist -- heavy halogens
        # contribute neither, they are just massive. Use heavy-atom count as the
        # size normaliser and drop MolMR from the score entirely.
        mr = Crippen.MolMR(mol)                      # kept for reference only
        n_C = sum(1 for a in mol.GetAtoms() if a.GetSymbol() == "C")
        # fraction of the skeleton that is carbon/heteroatom in a conjugated or
        # lone-pair-bearing context -- the real drivers
        het = sum(1 for a in mol.GetAtoms() if a.GetSymbol() not in ("C", "H"))
        # first-row heteroatoms only: N, O, F carry true lone-pair / n->pi* physics
        first_row = sum(1 for a in mol.GetAtoms() if a.GetSymbol() in ("N", "O", "F"))
        het_frac = het / max(nheavy, 1)
        arom = sum(1 for a in mol.GetAtoms() if a.GetIsAromatic()) / max(nheavy, 1)
        sp3 = sum(1 for a in mol.GetAtoms()
                  if a.GetHybridization() == Chem.HybridizationType.SP3) / max(nheavy, 1)

        # ring strain: small rings and spiro centres
        ri = mol.GetRingInfo()
        small = sum(1 for r in ri.AtomRings() if len(r) <= 4)
        nrings = ri.NumRings()
        spiro = sum(1 for a in mol.GetAtoms()
                    if a.GetHybridization() == Chem.HybridizationType.SP3
                    and sum(1 for _ in a.GetBonds()) == 4
                    and len(ri.AtomRings()) >= 1)

        weak = len(WEAK_BOND.findall(smi))
        nitro = len(re.findall(r"\[N\+\]\(=O\)", smi))
        n_rad_bonds = len(re.findall(r"=N-|N=N|\[N\]=N", smi))

        # conjugation: longest alternating path proxy
        conj = len(re.findall(r"=[A-Za-z]-[A-Za-z]=", smi))

        # composite: standardized-ish weights chosen a priori, not fitted
        # Weights chosen a priori from the physics of correlation, not fitted.
        # Everything is a FRACTION of the skeleton, so molecular size and atomic
        # mass cannot dominate.
        first_row_frac = first_row / max(nheavy, 1)
        s = (0.34 * first_row_frac                # lone pairs -> n->pi*, sigma->sigma*
             + 0.22 * (small / max(nrings, 1))    # ring strain -> sigma-bond correlation
             + 0.18 * het_frac                    # heteroatom density overall
             + 0.14 * min((weak + nitro) / 3.0, 1.0)   # weak N-O/N-N/O-O bonds
             + 0.07 * min(conj / 4.0, 1.0)        # extended conjugation
             + 0.05 * min(spiro / 2.0, 1.0))      # spiro/bridged centres

        return {
            "smiles": smi,
            "n_heavy": nheavy,
            "mr": float(mr),
            "mr_per_atom": float(mr / nheavy),
            "first_row_frac": float(first_row_frac),
            "het_frac": float(het_frac),
            "arom_frac": float(arom),
            "sp3_frac": float(sp3),
            "small_rings": int(small),
            "n_rings": int(nrings),
            "spiro": int(spiro),
            "weak_bonds": int(weak),
            "nitro": int(nitro),
            "conj": int(conj),
            "hardness_proxy": float(s),
            # keep a few real descriptors for downstream feature use
            "tpsa": float(rdMolDescriptors.CalcTPSA(mol)),
            "mw": float(Descriptors.MolWt(mol)),
            "logp": float(Crippen.MolLogP(mol)),
            "hbd": int(Lipinski.NumHDonors(mol)),
            "hba": int(Lipinski.NumHAcceptors(mol)),
            "rotb": int(Lipinski.NumRotatableBonds(mol)),
        }
    except Exception:
        return None


def main() -> int:
    seen: set[str] = set()
    pool: list[str] = []
    for f in sorted(SPLITS.glob("task_*_seed1.csv")):
        for s in pd.read_csv(f, usecols=["canonical_smiles"]).canonical_smiles.astype(str).unique():
            if s not in seen:
                seen.add(s)
                pool.append(s)
    print(f"unique molecules across endpoints: {len(pool)}", flush=True)

    rows = []
    for k, smi in enumerate(pool):
        m = Chem.MolFromSmiles(smi)
        if m is None:
            continue
        r = score(m)
        if r is not None:
            rows.append(r)
        if (k + 1) % 10000 == 0:
            print(f"  {k+1}/{len(pool)} kept={len(rows)}", flush=True)

    rows.sort(key=lambda r: -r["hardness_proxy"])
    print(f"\nscreened: {len(rows)} molecules in range 8-30 heavy atoms")
    print("\ntop 12 by hardness proxy:")
    for r in rows[:12]:
        print(f"  {r['hardness_proxy']:.3f}  het={r['het_frac']:.2f} "
              f"rings={r['n_rings']} mr/at={r['mr_per_atom']:.2f}  {r['smiles'][:52]}")

    # quantiles for the confirm stage
    vals = np.array([r["hardness_proxy"] for r in rows])
    print(f"\nproxy quantiles: p50={np.percentile(vals,50):.3f} "
          f"p90={np.percentile(vals,90):.3f} p99={np.percentile(vals,99):.3f}")

    OUT.write_text(json.dumps({"n_screened": len(rows), "rows": rows}, indent=1),
                   encoding="utf-8")
    print(f"\nwrote {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())