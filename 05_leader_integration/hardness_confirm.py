"""Stage B: confirm the cheap hardness proxy with real HF + MP2.

WHY THIS EXISTS
---------------
The screen ranks 49,115 molecules by a descriptor proxy. This stage computes the
real correlated-physics quantities on the top slice, so we learn whether the proxy
predicts anything and get a physically grounded ranking.

Measured cost drives the size cap: HF+MP2 is ~3 s at 10 heavy atoms and ~60 s at
24. The cap is 22 heavy atoms and 400 molecules, ~2 h on this machine.

WHAT IT DOES AND DOES NOT SHOW
------------------------------
Produces: a ranked list of molecules by measured correlation strength
          (mp2_corr_per_e, natural-orbital spread, HF/MP2 ratio).
Does NOT show: that a quantum computer beats a classical one on them. That needs
          a barrier/spin-gap calculation at an active space classical methods
          cannot handle, plus the five controls in the pursuit battery.

Usage:
    python 05_leader_integration/hardness_confirm.py --top 400 --max-atoms 22
Writes: 05_leader_integration/hardness_confirm.json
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
_scratch = Path(os.environ.get("TEMP", ".")) / f"pyscf_confirm_{os.getpid()}"
_scratch.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("PYSCF_TMPDIR", str(_scratch))

import numpy as np  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "05_leader_integration"))

SCREEN = REPO / "05_leader_integration" / "hardness_screen.json"
OUT = REPO / "05_leader_integration" / "hardness_confirm.json"
HARTREE_KCAL = 627.5094740631


def analyse(smiles: str) -> dict | None:
    from pyscf import gto, scf, mp
    from rdkit import Chem, RDLogger
    from rdkit.Chem import AllChem
    RDLogger.DisableLog("rdApp.*")

    m = Chem.MolFromSmiles(smiles)
    if m is None:
        return None
    m = Chem.AddHs(m)
    if AllChem.EmbedMolecule(m, randomSeed=42, maxAttempts=4) < 0:
        return None

    conf = m.GetConformer()
    atoms = [(a.GetSymbol(),
              (conf.GetAtomPosition(i).x, conf.GetAtomPosition(i).y, conf.GetAtomPosition(i).z))
             for i, a in enumerate(m.GetAtoms())]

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
        mf.max_cycle = 40
        mf.kernel()
        if not mf.converged:
            return None            # do NOT spend minutes on a Newton fallback here
    except Exception:
        return None

    nocc = pm.nelectron // 2
    mo_e = np.asarray(mf.mo_energy)
    gap = float(mo_e[nocc:].min() - mo_e[:nocc].max()) if len(mo_e) > nocc else 0.0
    e_hf = float(mf.e_tot)

    try:
        pt = mp.MP2(mf)
        pt.max_memory = 600
        e_corr, _ = pt.kernel()
        rdm = pt.make_rdm1()
        no = rdm if isinstance(rdm, np.ndarray) else rdm[0]
        occ = np.linalg.eigvalsh(np.asarray(no))
        spread = float(np.std(occ))
    except Exception:
        return None

    nelec = float(pm.nelectron)
    return {
        "smiles": smiles,
        "n_heavy": m.GetNumHeavyAtoms(),
        "e_hf": e_hf,
        "e_corr": float(e_corr),
        "mp2_corr_per_e": float(e_corr) / nelec,
        "hf_mp2_ratio": float(abs(e_corr) / max(abs(e_hf), 1e-9)),
        "homo_lumo_gap_ev": gap,
        "no_spread": spread,
        "e_corr_kcal": float(e_corr) * HARTREE_KCAL,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--top", type=int, default=400)
    ap.add_argument("--max-atoms", type=int, default=22)
    ap.add_argument("--out", type=Path, default=OUT)
    args = ap.parse_args()

    scr = json.loads(SCREEN.read_text(encoding="utf-8"))
    rows = [r for r in scr["rows"] if r["n_heavy"] <= args.max_atoms][:args.top]
    print(f"screened pool: {scr['n_screened']}, taking top {len(rows)} "
          f"with <= {args.max_atoms} heavy atoms", flush=True)

    out, t0 = [], time.time()
    for k, r in enumerate(rows):
        res = analyse(r["smiles"])
        if res:
            res["screen_proxy"] = r["hardness_proxy"]
            out.append(res)
        if (k + 1) % 20 == 0:
            el = time.time() - t0
            print(f"  {k+1}/{len(rows)} ok={len(out)} {el:.0f}s "
                  f"({el/(k+1):.1f}s/mol)", flush=True)
            args.out.write_text(json.dumps(out, indent=1), encoding="utf-8")

    args.out.write_text(json.dumps(out, indent=1), encoding="utf-8")

    if out:
        from scipy.stats import spearmanr
        px = [r["screen_proxy"] for r in out]
        py = [r["mp2_corr_per_e"] for r in out]
        rho, p = spearmanr(px, py)
        print(f"\nproxy vs measured corr/e: spearman rho={rho:+.3f} p={p:.2e}")
        out_sorted = sorted(out, key=lambda r: r["mp2_corr_per_e"])
        print("\nmost correlation-hard by MEASUREMENT:")
        for r in out_sorted[:10]:
            print(f"  {r['mp2_corr_per_e']:+.5f} Ha/e  gap={r['homo_lumo_gap_ev']:.2f} "
                  f"spread={r['no_spread']:.3f}  {r['smiles'][:46]}")
        print(f"\ntotal: {len(out)} molecules in {time.time()-t0:.0f}s")
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())