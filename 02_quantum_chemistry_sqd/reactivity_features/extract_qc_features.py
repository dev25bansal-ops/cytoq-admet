"""Quantum-chemical reactivity and CYP450 metabolic soft-spot feature extractor.

Grounded in:
- QW-MTL missingness / binary availability masking (`qc_mask`): arXiv:2509.04601
- Quantum-chemical electronic reactivity & condensed Fukui descriptors for
  CYP450 metabolism / ADMET prediction: arXiv:2607.05786, arXiv:2611.04496,
  arXiv:2611.19049, arXiv:2202.01244
"""

from __future__ import annotations

import argparse
import csv
import math
import os
import re
import shutil
import subprocess
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional, Sequence, Tuple

import numpy as np
from rdkit import Chem
from rdkit.Chem import AllChem, rdMolDescriptors
from scipy import linalg

HARTREE_TO_EV = 27.211386245988
AU_TO_DEBYE = 2.541746473

# Repo-relative defaults. An earlier version hardcoded an absolute E:\... path, which
# only works on the machine that wrote it -- and after the repository was made public it
# also published the author's directory layout.
_REPO = Path(__file__).resolve().parents[2]
DEFAULT_MOLECULES_CSV = _REPO / "01_data_baselines" / "artifacts" / "molecules_master.csv"
DEFAULT_OUTPUT_NPZ = _REPO / "02_quantum_chemistry_sqd" / "artifacts" / "qc_sqd_features.npz"

# Representative CYP450 probe substrates spanning CYP3A4, CYP2C9, CYP2D6, CYP1A2
BENCHMARK_CYP_SUBSTRATES: List[Tuple[str, str, str]] = [
    ("MOL_DEMO_MIDAZOLAM", "midazolam", "Cc1ncc2n1-c1ccc(Cl)cc1C(c1ccccc1F)=NC2"),
    ("MOL_DEMO_WARFARIN", "warfarin", "CC(=O)CC(c1ccccc1)c1c(O)c2ccccc2oc1=O"),
    (
        "MOL_DEMO_DEXTROMETHORPHAN",
        "dextromethorphan",
        "COc1ccc2c(c1)[C@]13CCCC[C@@H]1[C@@H](C2)N(C)CC3",
    ),
    ("MOL_DEMO_CAFFEINE", "caffeine", "Cn1cnc2c1c(=O)n(C)c(=O)n2C"),
    ("MOL_DEMO_PHENACETIN", "phenacetin", "CCOc1ccc(NC(C)=O)cc1"),
    (
        "MOL_DEMO_VERAPAMIL",
        "verapamil",
        "COc1ccc(CCN(C)CCCC(C#N)(c2ccc(OC)c(OC)c2)C(C)C)cc1OC",
    ),
    ("MOL_DEMO_ACETAMINOPHEN", "acetaminophen", "CC(=O)Nc1ccc(O)cc1"),
]


@dataclass(frozen=True)
class SoftSpotRule:
    """SMARTS-based CYP450 metabolic soft-spot motif."""

    name: str
    smarts: str
    reactivity_weight: float
    description: str


CYP_SOFTSPOT_RULES: Tuple[SoftSpotRule, ...] = (
    SoftSpotRule(
        name="benzylic_ch",
        smarts="[CX4;!H0]-a",
        reactivity_weight=0.90,
        description="Benzylic or heterobenzylic sp3 C-H oxidation site",
    ),
    SoftSpotRule(
        name="allylic_ch",
        smarts="[CX4;!H0]-[CX3]=[CX3]",
        reactivity_weight=0.85,
        description="Allylic sp3 C-H oxidation site",
    ),
    SoftSpotRule(
        name="alpha_hetero_ch",
        smarts="[CX4;!H0]-[#7X2,#7X3,#8X2,#16X2]",
        reactivity_weight=0.80,
        description="Alpha-N/O/S sp3 C-H H-atom abstraction site",
    ),
    SoftSpotRule(
        name="n_dealkylation",
        smarts="[CX4;!H0]-[#7X3;!$([#7]-[CX3]=O)]",
        reactivity_weight=0.95,
        description="N-methyl / N-alkyl oxidative dealkylation site",
    ),
    SoftSpotRule(
        name="o_dealkylation",
        smarts="[CX4;!H0]-[OX2;!$(O-[CX3]=O)]",
        reactivity_weight=0.85,
        description="O-alkyl ether oxidative dealkylation site",
    ),
    SoftSpotRule(
        name="activated_arom_ch",
        smarts="[cH1;$(c:c(-[OX2,NX3,SX2])),$(c:c:c:c(-[OX2,NX3,SX2]))]",
        reactivity_weight=0.70,
        description="Electron-rich ortho/para-activated aromatic C-H hydroxylation site",
    ),
    SoftSpotRule(
        name="s_oxidation",
        smarts="[#16X2;H0]",
        reactivity_weight=0.90,
        description="Thioether / divalent sulfur S-oxidation site",
    ),
    SoftSpotRule(
        name="tert_amine_nox",
        smarts="[NX3;H0;!$(N=*);!$(N-[CX3]=O);!$([N+])]([#6])([#6])[#6]",
        reactivity_weight=0.80,
        description="Tertiary amine N-oxidation site",
    ),
)

_COMPILED_SOFTSPOT_RULES: Tuple[Tuple[SoftSpotRule, Chem.Mol], ...] = tuple(
    (rule, Chem.MolFromSmarts(rule.smarts)) for rule in CYP_SOFTSPOT_RULES
)
for _rule, _pat in _COMPILED_SOFTSPOT_RULES:
    if _pat is None:  # pragma: no cover - static sanity guard
        raise ValueError(f"Invalid SMARTS in soft-spot rule {_rule.name}: {_rule.smarts}")

QM_FEATURE_NAMES: Tuple[str, ...] = (
    "qm_homo_ev",
    "qm_lumo_ev",
    "qm_homo_lumo_gap_ev",
    "qm_dipole_debye",
    "qm_total_electrons",
    "qm_total_energy_eh",
    "qm_chemical_hardness_ev",
    "qm_electrophilicity_ev",
    "qm_mulliken_q_min",
    "qm_mulliken_q_max",
    "qm_mulliken_q_std",
    "qm_fukui_f0_max",
    "qm_fukui_f0_mean",
    "qm_fukui_f0_std",
    "qm_fukui_fminus_max",
    "qm_fukui_fminus_mean",
    "qm_fukui_fminus_std",
    "qm_fukui_fplus_max",
    "qm_fukui_fplus_mean",
    "qm_fukui_fplus_std",
)

QM_SOFTSPOT_INTERACTION_NAMES: Tuple[str, ...] = (
    "qm_softspot_f0_weighted_sum",
    "qm_softspot_f0_max",
    "qm_softspot_fminus_weighted_sum",
    "qm_softspot_fminus_max",
    "qm_softspot_mulliken_span",
    "qm_softspot_reactivity_x_inv_gap",
)

RDKIT_GASTEIGER_NAMES: Tuple[str, ...] = (
    "rdkit_gasteiger_q_min",
    "rdkit_gasteiger_q_max",
    "rdkit_gasteiger_q_std",
    "rdkit_gasteiger_q_abs_max",
)

RDKIT_3D_NAMES: Tuple[str, ...] = (
    "rdkit_3d_rog",
    "rdkit_3d_asphericity",
    "rdkit_3d_spherocity",
)

CYP_SOFTSPOT_NAMES: Tuple[str, ...] = tuple(
    name
    for rule in CYP_SOFTSPOT_RULES
    for name in (f"cyp_{rule.name}_count", f"cyp_{rule.name}_score")
) + (
    "cyp_softspot_total_count",
    "cyp_softspot_reactivity_sum",
    "cyp_softspot_reactivity_max",
    "cyp_softspot_atom_frac",
    "rdkit_heavy_atom_count",
)

QC_FEATURE_NAMES: Tuple[str, ...] = (
    QM_FEATURE_NAMES
    + QM_SOFTSPOT_INTERACTION_NAMES
    + RDKIT_GASTEIGER_NAMES
    + RDKIT_3D_NAMES
    + CYP_SOFTSPOT_NAMES
)


@dataclass
class ConformerResult:
    """Container for RDKit 2D/3D conformer preparation."""

    smiles: str
    mol_2d: Optional[Chem.Mol]
    mol_3d: Optional[Chem.Mol]
    conf_id: int = -1
    symbols: List[str] = field(default_factory=list)
    coords_angstrom: Optional[np.ndarray] = None
    charge: int = 0
    multiplicity: int = 1
    heavy_atom_count: int = 0
    ff_energy: Optional[float] = None
    success_2d: bool = False
    success_3d: bool = False
    error: Optional[str] = None


@dataclass
class QMResult:
    """Normalized quantum-chemical output across xTB and PySCF backends."""

    backend: str
    converged: bool
    homo_ev: float = 0.0
    lumo_ev: float = 0.0
    homo_lumo_gap_ev: float = 0.0
    dipole_debye: float = 0.0
    total_electrons: float = 0.0
    total_energy_eh: float = 0.0
    chemical_hardness_ev: float = 0.0
    electrophilicity_ev: float = 0.0
    atomic_charges: Optional[np.ndarray] = None
    fukui_f0: Optional[np.ndarray] = None
    fukui_fminus: Optional[np.ndarray] = None
    fukui_fplus: Optional[np.ndarray] = None
    error: Optional[str] = None


def _select_largest_fragment(mol: Chem.Mol) -> Chem.Mol:
    """Keep the largest connected fragment (strips counterions/salts)."""
    frags = Chem.GetMolFrags(mol, asMols=True, sanitizeFrags=True)
    if len(frags) <= 1:
        return mol
    return max(frags, key=lambda m: (m.GetNumHeavyAtoms(), m.GetNumAtoms()))


def generate_3d_conformer(
    smiles: str,
    seed: int = 42,
    num_confs: int = 1,
    optimize_ff: Literal["mmff94", "uff", "none"] = "mmff94",
    max_iters: int = 200,
) -> ConformerResult:
    """Parse SMILES and generate a deterministic 3D ETKDGv3 conformer.

    Supports single-conformer embedding or multi-conformer lowest-energy
    selection via MMFF94/UFF force-field minimization.
    """
    if not isinstance(smiles, str) or not smiles.strip():
        return ConformerResult(
            smiles=str(smiles),
            mol_2d=None,
            mol_3d=None,
            success_2d=False,
            success_3d=False,
            error="empty_smiles",
        )

    mol = Chem.MolFromSmiles(smiles.strip())
    if mol is None:
        return ConformerResult(
            smiles=smiles,
            mol_2d=None,
            mol_3d=None,
            success_2d=False,
            success_3d=False,
            error="invalid_smiles",
        )

    try:
        mol_2d = _select_largest_fragment(mol)
        mol_2d = Chem.RemoveHs(mol_2d)
        Chem.SanitizeMol(mol_2d)
    except Exception as exc:  # pragma: no cover - defensive RDKit guard
        return ConformerResult(
            smiles=smiles,
            mol_2d=None,
            mol_3d=None,
            success_2d=False,
            success_3d=False,
            error=f"sanitize_failed: {exc}",
        )

    heavy_count = int(mol_2d.GetNumHeavyAtoms())
    charge = int(Chem.GetFormalCharge(mol_2d))
    num_radicals = sum(int(atom.GetNumRadicalElectrons()) for atom in mol_2d.GetAtoms())
    multiplicity = 1 + num_radicals

    mol_h = Chem.AddHs(mol_2d)
    if mol_h.GetNumAtoms() == 0:
        return ConformerResult(
            smiles=smiles,
            mol_2d=mol_2d,
            mol_3d=None,
            charge=charge,
            multiplicity=multiplicity,
            heavy_atom_count=heavy_count,
            success_2d=True,
            success_3d=False,
            error="zero_atoms",
        )

    def _embed(use_random_coords: bool) -> List[int]:
        params = AllChem.ETKDGv3()
        params.randomSeed = int(seed)
        params.useRandomCoords = use_random_coords
        # ETKDG can grind for minutes on strained or highly fused systems,
        # retrying embeddings internally. A small attempt cap plus a short
        # timeout makes those molecules fail fast into the retry/fallback path
        # instead of stalling the whole batch (observed 60-83 s per molecule on
        # ordinary 81-85 character SMILES).
        params.maxIterations = 50
        params.timeout = 2
        if num_confs <= 1:
            cid = AllChem.EmbedMolecule(mol_h, params)
            return [int(cid)] if cid >= 0 else []
        cids = list(AllChem.EmbedMultipleConfs(mol_h, numConfs=int(num_confs), params=params))
        return [int(c) for c in cids if c >= 0]

    conf_ids = _embed(use_random_coords=False)
    if not conf_ids:
        conf_ids = _embed(use_random_coords=True)

    if not conf_ids:
        return ConformerResult(
            smiles=smiles,
            mol_2d=mol_2d,
            mol_3d=None,
            charge=charge,
            multiplicity=multiplicity,
            heavy_atom_count=heavy_count,
            success_2d=True,
            success_3d=False,
            error="etkdg_embedding_failed",
        )

    best_cid = conf_ids[0]
    best_energy: Optional[float] = None

    if optimize_ff != "none":
        mmff_props = (
            AllChem.MMFFGetMoleculeProperties(mol_h, mmffVariant="MMFF94")
            if optimize_ff == "mmff94"
            else None
        )
        energies: List[Tuple[int, float]] = []
        for cid in conf_ids:
            ff = None
            if mmff_props is not None:
                ff = AllChem.MMFFGetMoleculeForceField(mol_h, mmff_props, confId=cid)
            if ff is None:
                ff = AllChem.UFFGetMoleculeForceField(mol_h, confId=cid)
            if ff is not None:
                try:
                    ff.Minimize(maxIts=int(max_iters))
                    energies.append((cid, float(ff.CalcEnergy())))
                except Exception:
                    continue
        if energies:
            best_cid, best_energy = min(energies, key=lambda pair: pair[1])

    conf = mol_h.GetConformer(best_cid)
    n_atoms = mol_h.GetNumAtoms()
    symbols = [mol_h.GetAtomWithIdx(i).GetSymbol() for i in range(n_atoms)]
    coords = np.array(
        [
            [conf.GetAtomPosition(i).x, conf.GetAtomPosition(i).y, conf.GetAtomPosition(i).z]
            for i in range(n_atoms)
        ],
        dtype=np.float64,
    )

    return ConformerResult(
        smiles=smiles,
        mol_2d=mol_2d,
        mol_3d=mol_h,
        conf_id=int(best_cid),
        symbols=symbols,
        coords_angstrom=coords,
        charge=charge,
        multiplicity=multiplicity,
        heavy_atom_count=heavy_count,
        ff_energy=best_energy,
        success_2d=True,
        success_3d=True,
        error=None,
    )


class QMBackend:
    """Abstract quantum-chemical backend interface."""

    name: str = "base"

    def is_available(self) -> bool:
        return False

    def run(self, conf: ConformerResult) -> QMResult:  # pragma: no cover - interface
        raise NotImplementedError


def _normalize_density_vector(vec: np.ndarray) -> np.ndarray:
    """Clip tiny numerical negatives and normalize to unit sum if positive."""
    arr = np.maximum(np.asarray(vec, dtype=np.float64), 0.0)
    total = float(arr.sum())
    if total > 1e-12:
        arr = arr / total
    return arr


class XTBBackend(QMBackend):
    """GFN2-xTB backend via optional `tblite` Python API or `xtb` CLI."""

    name = "xtb"

    def __init__(self, max_qm_atoms: int = 80, timeout_sec: int = 120) -> None:
        self.max_qm_atoms = int(max_qm_atoms)
        self.timeout_sec = int(timeout_sec)

    @staticmethod
    def _has_tblite() -> bool:
        try:
            import tblite.interface  # noqa: F401

            return True
        except ImportError:
            return False

    @staticmethod
    def _xtb_executable() -> Optional[str]:
        return shutil.which("xtb")

    def is_available(self) -> bool:
        return self._has_tblite() or (self._xtb_executable() is not None)

    def run(self, conf: ConformerResult) -> QMResult:
        if not conf.success_3d or conf.coords_angstrom is None:
            return QMResult(backend=self.name, converged=False, error="missing_3d_conformer")
        if conf.heavy_atom_count > self.max_qm_atoms:
            return QMResult(backend=self.name, converged=False, error="exceeds_max_qm_atoms")

        if self._has_tblite():
            return self._run_tblite(conf)
        exe = self._xtb_executable()
        if exe is not None:
            return self._run_xtb_cli(conf, exe)
        return QMResult(backend=self.name, converged=False, error="xtb_unavailable")

    def _run_tblite(self, conf: ConformerResult) -> QMResult:
        from tblite.interface import Calculator

        bohr_per_angstrom = 1.8897261246257702
        atomic_numbers = np.array(
            [conf.mol_3d.GetAtomWithIdx(i).GetAtomicNum() for i in range(len(conf.symbols))],
            dtype=np.int32,
        )
        positions_bohr = conf.coords_angstrom * bohr_per_angstrom
        uhf = max(0, conf.multiplicity - 1)

        try:
            calc_n = Calculator("GFN2-xTB", atomic_numbers, positions_bohr, charge=float(conf.charge), uhf=uhf)
            calc_n.set("verbosity", 0)
            res_n = calc_n.singlepoint()

            energy_eh = float(res_n.get("energy"))
            charges_n = np.asarray(res_n.get("charges"), dtype=np.float64)
            dipole_au = np.asarray(res_n.get("dipole"), dtype=np.float64)
            dipole_debye = float(np.linalg.norm(dipole_au) * AU_TO_DEBYE)

            occ = np.asarray(res_n.get("orbital-occupations"), dtype=np.float64)
            eps_eh = np.asarray(res_n.get("orbital-energies"), dtype=np.float64)
            occ_idx = np.where(occ > 0.5)[0]
            virt_idx = np.where(occ <= 0.5)[0]
            homo_ev = float(eps_eh[occ_idx[-1]] * HARTREE_TO_EV) if len(occ_idx) else 0.0
            lumo_ev = float(eps_eh[virt_idx[0]] * HARTREE_TO_EV) if len(virt_idx) else homo_ev
            gap_ev = max(0.0, lumo_ev - homo_ev)
            eta_ev = 0.5 * gap_ev
            mu_ev = 0.5 * (homo_ev + lumo_ev)
            omega_ev = (mu_ev ** 2) / (2.0 * max(eta_ev, 1e-6))

            # Finite-difference condensed Fukui via N-1 and N+1 single points
            calc_cat = Calculator("GFN2-xTB", atomic_numbers, positions_bohr, charge=float(conf.charge + 1), uhf=uhf + 1)
            calc_cat.set("verbosity", 0)
            charges_cat = np.asarray(calc_cat.singlepoint().get("charges"), dtype=np.float64)

            calc_an = Calculator("GFN2-xTB", atomic_numbers, positions_bohr, charge=float(conf.charge - 1), uhf=uhf + 1)
            calc_an.set("verbosity", 0)
            charges_an = np.asarray(calc_an.singlepoint().get("charges"), dtype=np.float64)

            f_minus = _normalize_density_vector(charges_cat - charges_n)
            f_plus = _normalize_density_vector(charges_n - charges_an)
            f_0 = _normalize_density_vector(0.5 * (f_minus + f_plus))
            total_electrons = float(np.sum(atomic_numbers) - conf.charge)

            return QMResult(
                backend="tblite",
                converged=True,
                homo_ev=homo_ev,
                lumo_ev=lumo_ev,
                homo_lumo_gap_ev=gap_ev,
                dipole_debye=dipole_debye,
                total_electrons=total_electrons,
                total_energy_eh=energy_eh,
                chemical_hardness_ev=eta_ev,
                electrophilicity_ev=omega_ev,
                atomic_charges=charges_n,
                fukui_f0=f_0,
                fukui_fminus=f_minus,
                fukui_fplus=f_plus,
            )
        except Exception as exc:
            return QMResult(backend="tblite", converged=False, error=f"tblite_failed: {exc}")

    def _run_xtb_cli(self, conf: ConformerResult, exe: str) -> QMResult:
        n_atoms = len(conf.symbols)
        uhf = max(0, conf.multiplicity - 1)
        lines = [str(n_atoms), conf.smiles]
        for sym, xyz in zip(conf.symbols, conf.coords_angstrom):
            lines.append(f"{sym:2s} {xyz[0]:15.8f} {xyz[1]:15.8f} {xyz[2]:15.8f}")
        xyz_text = "\n".join(lines) + "\n"

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_path = Path(tmpdir)
            xyz_file = tmp_path / "mol.xyz"
            xyz_file.write_text(xyz_text, encoding="utf-8")

            cmd = [
                exe,
                str(xyz_file),
                "--gfn",
                "2",
                "--chrg",
                str(conf.charge),
                "--uhf",
                str(uhf),
                "--fukui",
            ]
            try:
                proc = subprocess.run(
                    cmd,
                    cwd=str(tmp_path),
                    capture_output=True,
                    text=True,
                    timeout=self.timeout_sec,
                    check=False,
                )
            except Exception as exc:
                return QMResult(backend=self.name, converged=False, error=f"xtb_exec_failed: {exc}")

            if proc.returncode != 0:
                return QMResult(
                    backend=self.name,
                    converged=False,
                    error=f"xtb_nonzero_exit_{proc.returncode}",
                )

            stdout = proc.stdout
            energy_m = re.search(r"TOTAL ENERGY\s+([-+]?\d+\.\d+)", stdout)
            gap_m = re.search(r"HOMO-LUMO GAP\s+([-+]?\d+\.\d+)", stdout)
            homo_m = re.findall(r"\(HOMO\)\s+([-+]?\d+\.\d+)\s+Eh\s+([-+]?\d+\.\d+)\s+eV", stdout)
            lumo_m = re.findall(r"\(LUMO\)\s+([-+]?\d+\.\d+)\s+Eh\s+([-+]?\d+\.\d+)\s+eV", stdout)
            dip_m = re.search(
                r"molecular dipole:.*?full:\s+[-+]?\d+\.\d+\s+[-+]?\d+\.\d+\s+[-+]?\d+\.\d+\s+([-+]?\d+\.\d+)",
                stdout,
                re.DOTALL,
            )

            charges_file = tmp_path / "charges"
            if charges_file.exists():
                charges = np.loadtxt(charges_file, dtype=np.float64)
                charges = np.atleast_1d(charges)
            else:
                charges = np.zeros(n_atoms, dtype=np.float64)

            # Parse Fukui table if printed by --fukui
            f_plus = np.zeros(n_atoms, dtype=np.float64)
            f_minus = np.zeros(n_atoms, dtype=np.float64)
            f_0 = np.zeros(n_atoms, dtype=np.float64)
            fukui_rows = re.findall(
                r"^\s*(\d+)[A-Za-z]+\s+([-+]?\d+\.\d+)\s+([-+]?\d+\.\d+)\s+([-+]?\d+\.\d+)",
                stdout,
                re.MULTILINE,
            )
            if len(fukui_rows) == n_atoms:
                for row in fukui_rows:
                    idx = int(row[0]) - 1
                    f_plus[idx] = float(row[1])
                    f_minus[idx] = float(row[2])
                    f_0[idx] = float(row[3])
                f_plus = _normalize_density_vector(f_plus)
                f_minus = _normalize_density_vector(f_minus)
                f_0 = _normalize_density_vector(f_0)
            else:
                uniform = np.full(n_atoms, 1.0 / max(n_atoms, 1), dtype=np.float64)
                f_plus, f_minus, f_0 = uniform, uniform, uniform

            homo_ev = float(homo_m[-1][1]) if homo_m else 0.0
            lumo_ev = float(lumo_m[-1][1]) if lumo_m else homo_ev
            gap_ev = float(gap_m.group(1)) if gap_m else max(0.0, lumo_ev - homo_ev)
            eta_ev = 0.5 * gap_ev
            mu_ev = 0.5 * (homo_ev + lumo_ev)
            omega_ev = (mu_ev ** 2) / (2.0 * max(eta_ev, 1e-6))
            total_electrons = float(
                sum(conf.mol_3d.GetAtomWithIdx(i).GetAtomicNum() for i in range(n_atoms))
                - conf.charge
            )

            return QMResult(
                backend=self.name,
                converged=bool(energy_m),
                homo_ev=homo_ev,
                lumo_ev=lumo_ev,
                homo_lumo_gap_ev=gap_ev,
                dipole_debye=float(dip_m.group(1)) if dip_m else 0.0,
                total_electrons=total_electrons,
                total_energy_eh=float(energy_m.group(1)) if energy_m else 0.0,
                chemical_hardness_ev=eta_ev,
                electrophilicity_ev=omega_ev,
                atomic_charges=charges,
                fukui_f0=f_0,
                fukui_fminus=f_minus,
                fukui_fplus=f_plus,
                error=None if energy_m else "xtb_parse_failed",
            )


def _atomic_lowdin_orbital_populations(
    mol_pyscf: Any, mo_coeff: np.ndarray, overlap_s: np.ndarray
) -> np.ndarray:
    """Compute Lowdin-orthogonalized per-atom populations for every MO.

    Returns array ``P`` of shape ``(natm, nmo)`` with ``P >= 0`` and
    ``P.sum(axis=0) == 1.0`` for orthonormal MOs (``C^T S C = I``).
    """
    evals, evecs = linalg.eigh(overlap_s)
    evals_clipped = np.maximum(evals, 1e-12)
    s_half = (evecs * np.sqrt(evals_clipped)) @ evecs.T
    c_tilde = s_half @ mo_coeff  # shape (nao, nmo)
    density_ao_mo = np.square(c_tilde)

    aoslices = mol_pyscf.aoslice_by_atom()
    natm = mol_pyscf.natm
    nmo = mo_coeff.shape[1]
    pop_atom_mo = np.zeros((natm, nmo), dtype=np.float64)
    for atm_idx in range(natm):
        p0, p1 = int(aoslices[atm_idx, 2]), int(aoslices[atm_idx, 3])
        if p1 > p0:
            pop_atom_mo[atm_idx] = density_ao_mo[p0:p1].sum(axis=0)
    return pop_atom_mo


def compute_pyscf_fukui(
    mol_pyscf: Any,
    mf: Any,
    delta_hartree: float = 0.05,
) -> Dict[str, np.ndarray]:
    """Compute orbital-weighted Lowdin condensed Fukui indices from a converged SCF.

    Uses Gaussian orbital weighting around HOMO and LUMO (Pino-Rios et al. 2017)
    over Lowdin-orthogonalized atomic orbital populations so that:
    1. Every atomic Fukui value is strictly non-negative (``>= 0``).
    2. Atomic Fukui vectors ``f_minus``, ``f_plus``, ``f_0`` sum to ``1.0``
       across all atoms in the molecule.
    3. Near-degenerate frontier orbitals (e.g. aromatic pi systems) are smoothly
       averaged rather than arbitrarily broken.
    """
    overlap_s = mol_pyscf.intor("int1e_ovlp")
    delta = max(float(delta_hartree), 1e-4)

    def _channel_fukui(mo_energy: np.ndarray, mo_occ: np.ndarray, mo_coeff: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        pop_atom_mo = _atomic_lowdin_orbital_populations(mol_pyscf, mo_coeff, overlap_s)
        occ_mask = mo_occ > 1e-6
        virt_mask = ~occ_mask

        if np.any(occ_mask):
            e_occ = mo_energy[occ_mask]
            e_homo = float(np.max(e_occ))
            w_occ = np.exp(-0.5 * ((e_homo - e_occ) / delta) ** 2)
            w_occ = w_occ / float(np.sum(w_occ))
            f_minus = pop_atom_mo[:, occ_mask] @ w_occ
        else:
            f_minus = np.full(mol_pyscf.natm, 1.0 / max(mol_pyscf.natm, 1), dtype=np.float64)

        if np.any(virt_mask):
            e_virt = mo_energy[virt_mask]
            e_lumo = float(np.min(e_virt))
            w_virt = np.exp(-0.5 * ((e_virt - e_lumo) / delta) ** 2)
            w_virt = w_virt / float(np.sum(w_virt))
            f_plus = pop_atom_mo[:, virt_mask] @ w_virt
        else:
            f_plus = f_minus.copy()

        return _normalize_density_vector(f_minus), _normalize_density_vector(f_plus)

    if isinstance(mf.mo_coeff, tuple) or (
        isinstance(mf.mo_coeff, np.ndarray) and mf.mo_coeff.ndim == 3
    ):
        f_m_a, f_p_a = _channel_fukui(mf.mo_energy[0], mf.mo_occ[0], mf.mo_coeff[0])
        f_m_b, f_p_b = _channel_fukui(mf.mo_energy[1], mf.mo_occ[1], mf.mo_coeff[1])
        f_minus = _normalize_density_vector(0.5 * (f_m_a + f_m_b))
        f_plus = _normalize_density_vector(0.5 * (f_p_a + f_p_b))
    else:
        f_minus, f_plus = _channel_fukui(mf.mo_energy, mf.mo_occ, mf.mo_coeff)

    f_0 = _normalize_density_vector(0.5 * (f_minus + f_plus))
    return {"f0": f_0, "f_minus": f_minus, "f_plus": f_plus}


class PySCFBackend(QMBackend):
    """PySCF HF / DFT (B3LYP) quantum-chemical descriptor backend."""

    name = "pyscf"

    def __init__(
        self,
        method: Literal["hf", "b3lyp"] = "hf",
        basis: str = "sto-3g",
        max_qm_atoms: int = 35,
        conv_tol: float = 1e-6,
        max_cycle: int = 100,
        delta_hartree: float = 0.05,
        fukui_mode: Literal["orbital_weighted", "finite_diff"] = "orbital_weighted",
    ) -> None:
        self.method = method
        self.basis = basis
        self.max_qm_atoms = int(max_qm_atoms)
        self.conv_tol = float(conv_tol)
        self.max_cycle = int(max_cycle)
        self.delta_hartree = float(delta_hartree)
        self.fukui_mode = fukui_mode

    def is_available(self) -> bool:
        try:
            import pyscf  # noqa: F401

            return True
        except ImportError:
            return False

    def _build_and_run_scf(
        self,
        atoms: List[Tuple[str, Tuple[float, float, float]]],
        charge: int,
        spin: int,
    ) -> Tuple[Any, Any]:
        from pyscf import dft, gto, scf

        pm = gto.Mole()
        pm.atom = atoms
        pm.basis = self.basis
        pm.charge = int(charge)
        pm.spin = int(spin)
        pm.verbose = 0
        pm.build()

        if self.method == "b3lyp":
            mf = dft.RKS(pm) if spin == 0 else dft.UKS(pm)
            mf.xc = "b3lyp"
        else:
            mf = scf.RHF(pm) if spin == 0 else scf.UHF(pm)

        mf.conv_tol = self.conv_tol
        mf.max_cycle = self.max_cycle
        mf.kernel()
        if not mf.converged:
            mf = scf.newton(mf)
            mf.kernel()
        return pm, mf

    @staticmethod
    def _extract_homo_lumo_ev(mf: Any) -> Tuple[float, float]:
        def _single_spin(mo_energy: np.ndarray, mo_occ: np.ndarray) -> Tuple[float, float]:
            occ_idx = np.where(mo_occ > 1e-6)[0]
            virt_idx = np.where(mo_occ <= 1e-6)[0]
            homo_eh = float(np.max(mo_energy[occ_idx])) if len(occ_idx) else 0.0
            lumo_eh = float(np.min(mo_energy[virt_idx])) if len(virt_idx) else homo_eh
            return homo_eh * HARTREE_TO_EV, lumo_eh * HARTREE_TO_EV

        if isinstance(mf.mo_coeff, tuple) or (
            isinstance(mf.mo_coeff, np.ndarray) and mf.mo_coeff.ndim == 3
        ):
            h_a, l_a = _single_spin(mf.mo_energy[0], mf.mo_occ[0])
            h_b, l_b = _single_spin(mf.mo_energy[1], mf.mo_occ[1])
            return max(h_a, h_b), min(l_a, l_b)
        return _single_spin(mf.mo_energy, mf.mo_occ)

    def run(self, conf: ConformerResult) -> QMResult:
        if not conf.success_3d or conf.coords_angstrom is None:
            return QMResult(backend=self.name, converged=False, error="missing_3d_conformer")
        if conf.heavy_atom_count > self.max_qm_atoms:
            return QMResult(backend=self.name, converged=False, error="exceeds_max_qm_atoms")

        atoms = [
            (sym, (float(xyz[0]), float(xyz[1]), float(xyz[2])))
            for sym, xyz in zip(conf.symbols, conf.coords_angstrom)
        ]
        spin = max(0, conf.multiplicity - 1)

        try:
            pm, mf = self._build_and_run_scf(atoms, charge=conf.charge, spin=spin)
        except Exception as exc:
            return QMResult(backend=self.name, converged=False, error=f"pyscf_failed: {exc}")

        if not mf.converged:
            return QMResult(backend=self.name, converged=False, error="scf_not_converged")

        homo_ev, lumo_ev = self._extract_homo_lumo_ev(mf)
        gap_ev = max(0.0, lumo_ev - homo_ev)
        eta_ev = 0.5 * gap_ev
        mu_ev = 0.5 * (homo_ev + lumo_ev)
        omega_ev = (mu_ev ** 2) / (2.0 * max(eta_ev, 1e-6))

        try:
            dip = mf.dip_moment(unit="Debye", verbose=0)
            dipole_debye = float(np.linalg.norm(dip))
        except Exception:
            dipole_debye = 0.0

        _, mulliken_q = mf.mulliken_pop(verbose=0)
        mulliken_q = np.asarray(mulliken_q, dtype=np.float64)

        if self.fukui_mode == "finite_diff":
            try:
                _, mf_cat = self._build_and_run_scf(atoms, charge=conf.charge + 1, spin=spin + 1)
                _, mf_an = self._build_and_run_scf(atoms, charge=conf.charge - 1, spin=spin + 1)
                if mf_cat.converged and mf_an.converged:
                    _, q_cat = mf_cat.mulliken_pop(verbose=0)
                    _, q_an = mf_an.mulliken_pop(verbose=0)
                    f_minus = _normalize_density_vector(np.asarray(q_cat) - mulliken_q)
                    f_plus = _normalize_density_vector(mulliken_q - np.asarray(q_an))
                    f_0 = _normalize_density_vector(0.5 * (f_minus + f_plus))
                else:
                    fukui = compute_pyscf_fukui(pm, mf, delta_hartree=self.delta_hartree)
                    f_0, f_minus, f_plus = fukui["f0"], fukui["f_minus"], fukui["f_plus"]
            except Exception:
                fukui = compute_pyscf_fukui(pm, mf, delta_hartree=self.delta_hartree)
                f_0, f_minus, f_plus = fukui["f0"], fukui["f_minus"], fukui["f_plus"]
        else:
            fukui = compute_pyscf_fukui(pm, mf, delta_hartree=self.delta_hartree)
            f_0, f_minus, f_plus = fukui["f0"], fukui["f_minus"], fukui["f_plus"]

        return QMResult(
            backend=self.name,
            converged=True,
            homo_ev=homo_ev,
            lumo_ev=lumo_ev,
            homo_lumo_gap_ev=gap_ev,
            dipole_debye=dipole_debye,
            total_electrons=float(pm.nelectron),
            total_energy_eh=float(mf.e_tot),
            chemical_hardness_ev=eta_ev,
            electrophilicity_ev=omega_ev,
            atomic_charges=mulliken_q,
            fukui_f0=f_0,
            fukui_fminus=f_minus,
            fukui_fplus=f_plus,
        )


class NullQMBackend(QMBackend):
    """Explicit no-QM backend producing masked-out QM descriptors (qc_mask=0)."""

    name = "none"

    def is_available(self) -> bool:
        return True

    def run(self, conf: ConformerResult) -> QMResult:
        return QMResult(backend=self.name, converged=False, error="qm_disabled")


def resolve_qm_backend(
    qm_backend: Literal["auto", "xtb", "pyscf", "none"] = "auto",
    qm_method: Literal["hf", "b3lyp"] = "hf",
    basis: str = "sto-3g",
    max_qm_atoms: int = 35,
    fukui_mode: Literal["orbital_weighted", "finite_diff"] = "orbital_weighted",
) -> QMBackend:
    """Resolve requested quantum-chemical backend with clean fallback."""
    if qm_backend == "none":
        return NullQMBackend()
    if qm_backend == "xtb":
        return XTBBackend(max_qm_atoms=max_qm_atoms)
    if qm_backend == "pyscf":
        return PySCFBackend(
            method=qm_method,
            basis=basis,
            max_qm_atoms=max_qm_atoms,
            fukui_mode=fukui_mode,
        )
    if qm_backend == "auto":
        xtb = XTBBackend(max_qm_atoms=max_qm_atoms)
        if xtb.is_available():
            return xtb
        pyscf_be = PySCFBackend(
            method=qm_method,
            basis=basis,
            max_qm_atoms=max_qm_atoms,
            fukui_mode=fukui_mode,
        )
        if pyscf_be.is_available():
            return pyscf_be
        return NullQMBackend()
    raise ValueError(f"Unknown qm_backend: {qm_backend}")


def extract_rdkit_softspot_features(
    conf: ConformerResult,
) -> Dict[str, Any]:
    """Compute Gasteiger charge extremes, 3D shape, and CYP450 SMARTS soft spots.

    Always succeeds whenever ``conf.mol_2d`` is valid, independent of QM.
    """
    if not conf.success_2d or conf.mol_2d is None:
        return {
            "gasteiger_valid": False,
            "shape3d_valid": False,
            "softspot_valid": False,
            "values": {},
            "atom_reactivity": {},
        }

    mol_2d = conf.mol_2d
    n_heavy = max(1, int(mol_2d.GetNumHeavyAtoms()))

    # 1. Gasteiger partial charges (computed on H-explicit copy when possible)
    mol_gast = Chem.AddHs(mol_2d)
    gasteiger_valid = False
    g_vals = {"rdkit_gasteiger_q_min": 0.0, "rdkit_gasteiger_q_max": 0.0, "rdkit_gasteiger_q_std": 0.0, "rdkit_gasteiger_q_abs_max": 0.0}
    try:
        AllChem.ComputeGasteigerCharges(mol_gast)
        q_list: List[float] = []
        for atom in mol_gast.GetAtoms():
            if atom.HasProp("_GasteigerCharge"):
                val = float(atom.GetProp("_GasteigerCharge"))
                if math.isfinite(val):
                    q_list.append(val)
        if q_list:
            q_arr = np.asarray(q_list, dtype=np.float64)
            g_vals = {
                "rdkit_gasteiger_q_min": float(np.min(q_arr)),
                "rdkit_gasteiger_q_max": float(np.max(q_arr)),
                "rdkit_gasteiger_q_std": float(np.std(q_arr)),
                "rdkit_gasteiger_q_abs_max": float(np.max(np.abs(q_arr))),
            }
            gasteiger_valid = True
    except Exception:
        gasteiger_valid = False

    # 2. 3D conformer geometry descriptors
    shape3d_valid = False
    s3_vals = {"rdkit_3d_rog": 0.0, "rdkit_3d_asphericity": 0.0, "rdkit_3d_spherocity": 0.0}
    if conf.success_3d and conf.mol_3d is not None and conf.conf_id >= 0:
        try:
            rog = float(rdMolDescriptors.CalcRadiusOfGyration(conf.mol_3d, confId=conf.conf_id))
            asp = float(rdMolDescriptors.CalcAsphericity(conf.mol_3d, confId=conf.conf_id))
            sph = float(rdMolDescriptors.CalcSpherocityIndex(conf.mol_3d, confId=conf.conf_id))
            if all(math.isfinite(x) for x in (rog, asp, sph)):
                s3_vals = {
                    "rdkit_3d_rog": rog,
                    "rdkit_3d_asphericity": asp,
                    "rdkit_3d_spherocity": sph,
                }
                shape3d_valid = True
        except Exception:
            shape3d_valid = False

    # 3. CYP450 SMARTS metabolic soft-spot motif counts and reactivity scores
    cyp_vals: Dict[str, float] = {}
    atom_reactivity: Dict[int, float] = {}
    total_count = 0
    reactivity_sum = 0.0
    reactivity_max = 0.0

    for rule, pat in _COMPILED_SOFTSPOT_RULES:
        matches = mol_2d.GetSubstructMatches(pat)
        unique_target_atoms = sorted({int(m[0]) for m in matches})
        count = len(unique_target_atoms)
        score = float(count) * rule.reactivity_weight
        cyp_vals[f"cyp_{rule.name}_count"] = float(count)
        cyp_vals[f"cyp_{rule.name}_score"] = score
        total_count += count
        reactivity_sum += score
        if count > 0:
            reactivity_max = max(reactivity_max, rule.reactivity_weight)
        for atom_idx in unique_target_atoms:
            prev = atom_reactivity.get(atom_idx, 0.0)
            if rule.reactivity_weight > prev:
                atom_reactivity[atom_idx] = rule.reactivity_weight

    cyp_vals["cyp_softspot_total_count"] = float(total_count)
    cyp_vals["cyp_softspot_reactivity_sum"] = float(reactivity_sum)
    cyp_vals["cyp_softspot_reactivity_max"] = float(reactivity_max)
    cyp_vals["cyp_softspot_atom_frac"] = float(len(atom_reactivity) / n_heavy)
    cyp_vals["rdkit_heavy_atom_count"] = float(conf.heavy_atom_count)

    values = {**g_vals, **s3_vals, **cyp_vals}
    return {
        "gasteiger_valid": gasteiger_valid,
        "shape3d_valid": shape3d_valid,
        "softspot_valid": True,
        "values": values,
        "atom_reactivity": atom_reactivity,
    }


def _site_fukui_with_attached_h(
    mol_3d: Chem.Mol, heavy_idx: int, fukui_vec: np.ndarray
) -> float:
    """Sum atomic Fukui density on a reactive heavy atom and its attached hydrogens."""
    total = float(fukui_vec[heavy_idx])
    atom = mol_3d.GetAtomWithIdx(heavy_idx)
    for nbr in atom.GetNeighbors():
        if nbr.GetAtomicNum() == 1:
            total += float(fukui_vec[nbr.GetIdx()])
    return total


def extract_molecule_qc_features(
    smiles: str,
    qm_backend: Optional[QMBackend] = None,
    seed: int = 42,
    num_confs: int = 1,
    optimize_ff: Literal["mmff94", "uff", "none"] = "mmff94",
) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
    """Extract the full feature vector and QW-MTL availability mask for one SMILES.

    Returns
    -------
    features : np.ndarray of shape (F_qc,), dtype np.float32 (NaN where mask==0 before imputation)
    mask : np.ndarray of shape (F_qc,), dtype np.uint8 (1=valid, 0=missing)
    meta : dict with diagnostic info (`conformer_error`, `qm_backend`, `qm_error`, ...)
    """
    n_feat = len(QC_FEATURE_NAMES)
    features = np.full(n_feat, np.nan, dtype=np.float64)
    mask = np.zeros(n_feat, dtype=np.uint8)
    name_to_idx = {name: i for i, name in enumerate(QC_FEATURE_NAMES)}

    conf = generate_3d_conformer(
        smiles=smiles,
        seed=seed,
        num_confs=num_confs,
        optimize_ff=optimize_ff,
    )
    rdkit_info = extract_rdkit_softspot_features(conf)

    # Populate RDKit Gasteiger features
    if rdkit_info["gasteiger_valid"]:
        for name in RDKIT_GASTEIGER_NAMES:
            features[name_to_idx[name]] = rdkit_info["values"][name]
            mask[name_to_idx[name]] = 1

    # Populate RDKit 3D shape features
    if rdkit_info["shape3d_valid"]:
        for name in RDKIT_3D_NAMES:
            features[name_to_idx[name]] = rdkit_info["values"][name]
            mask[name_to_idx[name]] = 1

    # Populate CYP450 SMARTS soft-spot features
    if rdkit_info["softspot_valid"]:
        for name in CYP_SOFTSPOT_NAMES:
            features[name_to_idx[name]] = rdkit_info["values"][name]
            mask[name_to_idx[name]] = 1

    backend = qm_backend if qm_backend is not None else resolve_qm_backend("auto")
    qm_res = backend.run(conf) if conf.success_3d else QMResult(
        backend=backend.name, converged=False, error=conf.error or "conformer_failed"
    )

    if qm_res.converged and qm_res.atomic_charges is not None and qm_res.fukui_f0 is not None:
        q_arr = np.asarray(qm_res.atomic_charges, dtype=np.float64)
        f0 = np.asarray(qm_res.fukui_f0, dtype=np.float64)
        fm = np.asarray(qm_res.fukui_fminus, dtype=np.float64)
        fp = np.asarray(qm_res.fukui_fplus, dtype=np.float64)

        qm_vals = {
            "qm_homo_ev": qm_res.homo_ev,
            "qm_lumo_ev": qm_res.lumo_ev,
            "qm_homo_lumo_gap_ev": qm_res.homo_lumo_gap_ev,
            "qm_dipole_debye": qm_res.dipole_debye,
            "qm_total_electrons": qm_res.total_electrons,
            "qm_total_energy_eh": qm_res.total_energy_eh,
            "qm_chemical_hardness_ev": qm_res.chemical_hardness_ev,
            "qm_electrophilicity_ev": qm_res.electrophilicity_ev,
            "qm_mulliken_q_min": float(np.min(q_arr)),
            "qm_mulliken_q_max": float(np.max(q_arr)),
            "qm_mulliken_q_std": float(np.std(q_arr)),
            "qm_fukui_f0_max": float(np.max(f0)),
            "qm_fukui_f0_mean": float(np.mean(f0)),
            "qm_fukui_f0_std": float(np.std(f0)),
            "qm_fukui_fminus_max": float(np.max(fm)),
            "qm_fukui_fminus_mean": float(np.mean(fm)),
            "qm_fukui_fminus_std": float(np.std(fm)),
            "qm_fukui_fplus_max": float(np.max(fp)),
            "qm_fukui_fplus_mean": float(np.mean(fp)),
            "qm_fukui_fplus_std": float(np.std(fp)),
        }
        for name, val in qm_vals.items():
            if math.isfinite(val):
                features[name_to_idx[name]] = val
                mask[name_to_idx[name]] = 1

        # Combined soft-spot QM x SMARTS interaction descriptors
        if rdkit_info["softspot_valid"] and conf.mol_3d is not None:
            atom_react: Dict[int, float] = rdkit_info["atom_reactivity"]
            if atom_react:
                f0_sites = [
                    (w, _site_fukui_with_attached_h(conf.mol_3d, idx, f0))
                    for idx, w in atom_react.items()
                ]
                fm_sites = [
                    (w, _site_fukui_with_attached_h(conf.mol_3d, idx, fm))
                    for idx, w in atom_react.items()
                ]
                q_sites = [float(q_arr[idx]) for idx in atom_react]
                f0_w_sum = sum(w * val for w, val in f0_sites)
                f0_s_max = max(val for _, val in f0_sites)
                fm_w_sum = sum(w * val for w, val in fm_sites)
                fm_s_max = max(val for _, val in fm_sites)
                q_span = float(max(q_sites) - min(q_sites)) if len(q_sites) >= 2 else 0.0
            else:
                f0_w_sum = f0_s_max = fm_w_sum = fm_s_max = q_span = 0.0

            react_sum = float(rdkit_info["values"]["cyp_softspot_reactivity_sum"])
            inv_gap = react_sum / max(qm_res.homo_lumo_gap_ev, 0.5)
            inter_vals = {
                "qm_softspot_f0_weighted_sum": float(f0_w_sum),
                "qm_softspot_f0_max": float(f0_s_max),
                "qm_softspot_fminus_weighted_sum": float(fm_w_sum),
                "qm_softspot_fminus_max": float(fm_s_max),
                "qm_softspot_mulliken_span": float(q_span),
                "qm_softspot_reactivity_x_inv_gap": float(inv_gap),
            }
            for name, val in inter_vals.items():
                if math.isfinite(val):
                    features[name_to_idx[name]] = val
                    mask[name_to_idx[name]] = 1

    meta = {
        "conformer_success_2d": conf.success_2d,
        "conformer_success_3d": conf.success_3d,
        "conformer_error": conf.error,
        "heavy_atom_count": conf.heavy_atom_count,
        "qm_backend": qm_res.backend,
        "qm_converged": qm_res.converged,
        "qm_error": qm_res.error,
    }
    return features.astype(np.float32), mask, meta


def extract_qc_feature_matrix(
    molecules: Sequence[Tuple[str, str]],
    qm_backend: Optional[QMBackend] = None,
    seed: int = 42,
    num_confs: int = 1,
    optimize_ff: Literal["mmff94", "uff", "none"] = "mmff94",
    impute_strategy: Literal["mean", "zero"] = "mean",
) -> Dict[str, Any]:
    """Extract and impute the full `(M, F_qc)` matrix + `qc_mask` for a dataset."""
    m_count = len(molecules)
    f_count = len(QC_FEATURE_NAMES)
    raw_features = np.full((m_count, f_count), np.nan, dtype=np.float64)
    qc_mask = np.zeros((m_count, f_count), dtype=np.uint8)
    mol_ids: List[str] = []
    records_meta: List[Dict[str, Any]] = []

    backend = qm_backend if qm_backend is not None else resolve_qm_backend("auto")

    for row_idx, (mol_id, smiles) in enumerate(molecules):
        mol_ids.append(str(mol_id))
        vec, mask_vec, meta = extract_molecule_qc_features(
            smiles=smiles,
            qm_backend=backend,
            seed=seed,
            num_confs=num_confs,
            optimize_ff=optimize_ff,
        )
        raw_features[row_idx] = vec.astype(np.float64)
        qc_mask[row_idx] = mask_vec
        records_meta.append({"mol_id": str(mol_id), **meta})

    # Impute missing entries (where qc_mask == 0) so qc_features has zero NaNs/Infs
    imputed = np.zeros((m_count, f_count), dtype=np.float64)
    for col_idx in range(f_count):
        valid_rows = qc_mask[:, col_idx] == 1
        if np.any(valid_rows):
            col_vals = raw_features[valid_rows, col_idx]
            fill_val = float(np.mean(col_vals)) if impute_strategy == "mean" else 0.0
            if not math.isfinite(fill_val):
                fill_val = 0.0
            imputed[:, col_idx] = np.where(valid_rows, raw_features[:, col_idx], fill_val)
        else:
            imputed[:, col_idx] = 0.0

    qc_features = np.nan_to_num(imputed, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)

    return {
        "mol_ids": np.asarray(mol_ids, dtype=str),
        "qc_features": qc_features,
        "qc_mask": qc_mask,
        "qc_names": np.asarray(QC_FEATURE_NAMES, dtype=str),
        "meta": records_meta,
    }


def save_qc_features_npz(output_path: Path | str, dataset: Dict[str, Any]) -> Path:
    """Save extracted QC features and mask matching SHARED_CONTRACT.md."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out,
        mol_ids=np.asarray(dataset["mol_ids"], dtype=str),
        qc_features=np.asarray(dataset["qc_features"], dtype=np.float32),
        qc_mask=np.asarray(dataset["qc_mask"], dtype=np.uint8),
        qc_names=np.asarray(dataset["qc_names"], dtype=str),
    )
    return out


def load_qc_features_npz(npz_path: Path | str) -> Dict[str, np.ndarray]:
    """Load `.npz` artifact into memory."""
    with np.load(Path(npz_path), allow_pickle=False) as data:
        return {
            "mol_ids": np.asarray(data["mol_ids"], dtype=str),
            "qc_features": np.asarray(data["qc_features"], dtype=np.float32),
            "qc_mask": np.asarray(data["qc_mask"], dtype=np.uint8),
            "qc_names": np.asarray(data["qc_names"], dtype=str),
        }


def validate_qc_npz(npz_path: Path | str) -> Dict[str, Any]:
    """Validate `.npz` schema against CytoQ-ADMET SHARED_CONTRACT.md."""
    with np.load(Path(npz_path), allow_pickle=False) as data:
        required_keys = {"mol_ids", "qc_features", "qc_mask", "qc_names"}
        missing = required_keys - set(data.files)
        if missing:
            raise AssertionError(f"Missing required keys in {npz_path}: {sorted(missing)}")

        mol_ids = data["mol_ids"]
        qc_features = data["qc_features"]
        qc_mask = data["qc_mask"]
        qc_names = data["qc_names"]

        if mol_ids.ndim != 1:
            raise AssertionError(f"mol_ids must be 1D, got shape {mol_ids.shape}")
        if qc_names.ndim != 1:
            raise AssertionError(f"qc_names must be 1D, got shape {qc_names.shape}")
        m_count, f_count = len(mol_ids), len(qc_names)

        if qc_features.shape != (m_count, f_count):
            raise AssertionError(
                f"qc_features shape {qc_features.shape} != expected {(m_count, f_count)}"
            )
        if qc_mask.shape != (m_count, f_count):
            raise AssertionError(
                f"qc_mask shape {qc_mask.shape} != expected {(m_count, f_count)}"
            )
        if qc_features.dtype != np.float32:
            raise AssertionError(f"qc_features dtype {qc_features.dtype} != float32")
        if qc_mask.dtype != np.uint8:
            raise AssertionError(f"qc_mask dtype {qc_mask.dtype} != uint8")
        if not np.issubdtype(mol_ids.dtype, np.str_):
            raise AssertionError(f"mol_ids dtype {mol_ids.dtype} is not string")
        if not np.issubdtype(qc_names.dtype, np.str_):
            raise AssertionError(f"qc_names dtype {qc_names.dtype} is not string")
        if not np.all(np.isfinite(qc_features)):
            raise AssertionError("qc_features contains NaN or Inf values")
        unique_mask = set(np.unique(qc_mask).tolist())
        if not unique_mask.issubset({0, 1}):
            raise AssertionError(f"qc_mask contains non-binary values: {unique_mask}")

        return {
            "num_molecules": m_count,
            "num_features": f_count,
            "valid_fraction": float(np.mean(qc_mask)) if qc_mask.size else 0.0,
        }


def load_molecules_csv(csv_path: Path | str, limit: Optional[int] = None) -> List[Tuple[str, str]]:
    """Read `(mol_id, canonical_smiles)` pairs from `molecules_master.csv`."""
    rows: List[Tuple[str, str]] = []
    with Path(csv_path).open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None:
            raise ValueError(f"Empty CSV file: {csv_path}")
        smiles_col = (
            "canonical_smiles"
            if "canonical_smiles" in reader.fieldnames
            else "smiles"
        )
        if "mol_id" not in reader.fieldnames or smiles_col not in reader.fieldnames:
            raise ValueError(
                f"CSV {csv_path} must contain 'mol_id' and 'canonical_smiles' columns"
            )
        for row in reader:
            rows.append((str(row["mol_id"]), str(row[smiles_col])))
            if limit is not None and len(rows) >= int(limit):
                break
    return rows


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Extract quantum-chemical & CYP450 soft-spot features to qc_sqd_features.npz"
    )
    parser.add_argument(
        "--molecules-csv",
        type=Path,
        default=DEFAULT_MOLECULES_CSV,
        help="Path to molecules_master.csv (columns: mol_id, canonical_smiles)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT_NPZ,
        help="Output .npz path",
    )
    parser.add_argument(
        "--demo",
        action="store_true",
        help="Use built-in benchmark CYP substrates instead of reading CSV",
    )
    parser.add_argument(
        "--qm-backend",
        choices=("auto", "xtb", "pyscf", "none"),
        default="auto",
        help="Quantum chemistry backend selection",
    )
    parser.add_argument(
        "--qm-method",
        choices=("hf", "b3lyp"),
        default="hf",
        help="PySCF SCF method when PySCF backend is active",
    )
    parser.add_argument(
        "--basis",
        type=str,
        default="sto-3g",
        help="PySCF Gaussian basis set",
    )
    parser.add_argument(
        "--max-qm-atoms",
        type=int,
        default=35,
        help="Maximum heavy atoms for running QM backend (larger molecules get qc_mask=0 on QM)",
    )
    parser.add_argument(
        "--num-confs",
        type=int,
        default=1,
        help="Number of ETKDGv3 conformers to generate (lowest-energy kept when > 1)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Deterministic random seed for ETKDGv3",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Optional cap on number of molecules processed",
    )
    parser.add_argument(
        "--impute",
        choices=("mean", "zero"),
        default="mean",
        help="Imputation strategy where qc_mask == 0",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    use_demo = args.demo or (not args.molecules_csv.exists())
    if use_demo:
        molecules = [(mid, smi) for mid, _name, smi in BENCHMARK_CYP_SUBSTRATES]
        if args.limit is not None:
            molecules = molecules[: int(args.limit)]
        source_label = "built-in benchmark CYP substrates"
    else:
        molecules = load_molecules_csv(args.molecules_csv, limit=args.limit)
        source_label = str(args.molecules_csv)

    backend = resolve_qm_backend(
        qm_backend=args.qm_backend,
        qm_method=args.qm_method,
        basis=args.basis,
        max_qm_atoms=args.max_qm_atoms,
    )
    dataset = extract_qc_feature_matrix(
        molecules=molecules,
        qm_backend=backend,
        seed=args.seed,
        num_confs=args.num_confs,
        impute_strategy=args.impute,
    )
    out_path = save_qc_features_npz(args.output, dataset)
    summary = validate_qc_npz(out_path)
    qm_conv = sum(1 for m in dataset["meta"] if m["qm_converged"])
    print(
        f"Saved {summary['num_molecules']} molecules x {summary['num_features']} features "
        f"from {source_label} -> {out_path} "
        f"(backend={backend.name}, qm_converged={qm_conv}/{len(molecules)}, "
        f"mask_valid={summary['valid_fraction']:.3f})"
    )
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
