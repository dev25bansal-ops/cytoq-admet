"""Quantum-chemical and metabolic soft-spot reactivity feature extraction.

Implements 3D ETKDG conformer generation, pluggable GFN2-xTB / PySCF electronic
structure backends, condensed Fukui indices, CYP450 soft-spot SMARTS descriptors,
and QW-MTL availability masking (``qc_mask``) for CytoQ-ADMET.
"""

from .extract_qc_features import (
    BENCHMARK_CYP_SUBSTRATES,
    QC_FEATURE_NAMES,
    ConformerResult,
    PySCFBackend,
    QMBackend,
    QMResult,
    SoftSpotRule,
    XTBBackend,
    compute_pyscf_fukui,
    extract_molecule_qc_features,
    extract_qc_feature_matrix,
    extract_rdkit_softspot_features,
    generate_3d_conformer,
    load_molecules_csv,
    load_qc_features_npz,
    main,
    resolve_qm_backend,
    save_qc_features_npz,
    validate_qc_npz,
)

__all__ = [
    "BENCHMARK_CYP_SUBSTRATES",
    "QC_FEATURE_NAMES",
    "ConformerResult",
    "PySCFBackend",
    "QMBackend",
    "QMResult",
    "SoftSpotRule",
    "XTBBackend",
    "compute_pyscf_fukui",
    "extract_molecule_qc_features",
    "extract_qc_feature_matrix",
    "extract_rdkit_softspot_features",
    "generate_3d_conformer",
    "load_molecules_csv",
    "load_qc_features_npz",
    "main",
    "resolve_qm_backend",
    "save_qc_features_npz",
    "validate_qc_npz",
]
