"""Fully nested DYRK1A audit: does PQK beat the best classical kernel family?

WHY THIS EXISTS
---------------
The diversity audit found DYRK1A PQK > RBF/Laplacian/poly3 by +0.0230 in
20/20 outer cells, but the ``best classical`` in each cell was the maximum of
three OUTER-TEST scores. That is an oracle-selected comparator: the test labels
helped choose which classical family PQK had to beat. This audit removes that
bias. In every outer fold it selects BOTH the quantum and classical arm using
only a three-fold inner CV on the outer training data, then scores each selected
configuration once on the untouched outer fold.

The outcome decides whether the DYRK1A bounded positive stands. If the result
vanishes under fully nested family selection, withdraw it. If it remains, report
it as the first held-out DYRK1A increment after equal-budget, train-only search
of both sides -- still a single ChEMBL reconstruction, not ADMET or a claim
about undisclosed Q2SAR data.

PRE-REGISTERED DESIGN
---------------------
Data: cached ChEMBL DYRK1A IC50 reconstruction, 2,046 unique molecules, label
median pIC50 >= 6.0, same committed Morgan(2048)+RDKit(200) featurizer.
Outer CV: 10 seeds x 5 folds, scaffold (primary) and stratified (secondary),
with the same seed/QCAP subsampling as the prior diversity battery.

Equal-size inner search budgets (27 configurations per arm):
  PQK: alpha {0.20,0.40,0.70} x depth {1,3,5} x C {0.1,1,10}
  Classical MKL: family {RBF,Laplacian,poly} x family parameter {3 values}
                   x C {0.1,1,10}
    RBF/Laplacian parameter = bandwidth scale {0.5,1,2} times train-only
    median-distance bandwidth; poly parameter = degree {2,3,4}.
Both combine their kernel with Morgan/Tanimoto using training-kernel means
for normalization. In every inner split: scaler + PCA fit on inner-train only;
PQK input scaling fit on inner-train only. In outer refit, all transforms fit
on outer-train only. Outer test labels select nothing.

Primary statistic: paired outer-test AUC delta (selected PQK-MKL minus
selected classical-MKL), averaged over the five outer folds to yield one
independent partition-seed cell. Sign test over ten seeds PER MODE.
Success: mean delta > 0 and one-sided sign p < .05 in BOTH scaffold and
stratified modes. Report both; scaffold is the primary generalization result.

WHAT THIS CANNOT SHOW
---------------------
- It uses a reconstructed ChEMBL label and threshold, not the Q2SAR authors'
  unpublished dataset or preprocessing.
- The classical search covers three kernel families and the listed parameters;
  other classical kernels may do better.
- A positive is still one kinase QSAR target, not an ADMET endpoint.

Usage:
    02_quantum_chemistry_sqd/.venv/Scripts/python.exe 05_leader_integration/quantum_mkl_nested_selection.py
Writes: 05_leader_integration/quantum_mkl_nested_selection_results.json
"""
from __future__ import annotations

import os as _os
for _v in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS",
           "VECLIB_MAXIMUM_THREADS"):
    _os.environ.setdefault(_v, "1")
_os.environ.setdefault("OMP_NUM_THREADS", "4")

import json
import sys
import time
from collections import defaultdict
from math import comb
from pathlib import Path

import numpy as np
from sklearn.decomposition import PCA
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "05_leader_integration"))
sys.path.insert(0, str(REPO / "01_data_baselines" / "tdc_export"))
sys.path.insert(0, str(REPO / "01_data_baselines" / "classical_anchor"))

import export_tdc  # noqa: E402
from quantum_pqk_nonlinear import rdm_features, reupload_statevectors  # noqa: E402
from featurize_classical import featurize_smiles  # noqa: E402
from quantum_mkl_diversity import (
    ACTIVE_PIC50, CS, MODES, N_FOLDS, N_SEEDS, NQ, QCAP, DYRK_CACHE,
    sign_p, tanimoto, rbf, laplacian,
)

L = REPO / "05_leader_integration"
OUT = L / "quantum_mkl_nested_selection_results.json"
Q_ALPHAS = (0.20, 0.40, 0.70)
Q_DEPTHS = (1, 3, 5)
SCALES = (0.5, 1.0, 2.0)
CLASSICAL_FAMILIES = ("rbf", "lap", "poly")
POLY_DEGREES = (2, 3, 4)


def poly_kernel(A: np.ndarray, B: np.ndarray, degree: int) -> np.ndarray:
    raw = (1.0 + (A @ B.T) / A.shape[1]) ** degree
    da = np.sqrt(np.maximum((1.0 + np.sum(A*A, axis=1) / A.shape[1]) ** degree, 1e-12))
    db = np.sqrt(np.maximum((1.0 + np.sum(B*B, axis=1) / B.shape[1]) ** degree, 1e-12))
    return raw / np.outer(da, db)


def median_gamma(Z: np.ndarray, family: str, scale: float) -> float:
    sample = Z[:min(len(Z), 400)]
    d2 = np.maximum(np.sum(sample**2, axis=1)[:,None] +
                    np.sum(sample**2, axis=1)[None,:] - 2*sample@sample.T, 0)
    iu = np.triu_indices(len(sample), 1)
    if family == "lap":
        d = np.abs(sample[:,None,:]-sample[None,:,:]).sum(axis=2)[iu]
        med = max(float(np.median(d)), 1e-8)
        return scale / med
    med = max(float(np.median(np.sqrt(d2[iu]))), 1e-8)
    return scale / (med*med)


def classical_feature_kernel(Ztr: np.ndarray, Zother: np.ndarray,
                             family: str, param: float) -> tuple[np.ndarray,np.ndarray]:
    if family == "rbf":
        gamma = median_gamma(Ztr, family, param)
        return rbf(Ztr,Ztr,gamma), rbf(Zother,Ztr,gamma)
    if family == "lap":
        gamma = median_gamma(Ztr, family, param)
        return laplacian(Ztr,Ztr,gamma), laplacian(Zother,Ztr,gamma)
    degree = int(param)
    return poly_kernel(Ztr,Ztr,degree), poly_kernel(Zother,Ztr,degree)


def quantum_feature_kernel(Ztr: np.ndarray, Zother: np.ndarray,
                           alpha: float, depth: int) -> tuple[np.ndarray,np.ndarray]:
    scale = np.maximum(np.abs(Ztr).max(axis=0), 1e-9)
    Str = np.pi*np.clip(Ztr/scale,-1,1)
    So = np.pi*np.clip(Zother/scale,-1,1)
    ptr = reupload_statevectors(Str,depth=depth,alpha=alpha,nq=NQ)
    po = reupload_statevectors(So,depth=depth,alpha=alpha,nq=NQ)
    bt,zt=rdm_features(ptr,nq=NQ); bo,zo=rdm_features(po,nq=NQ)
    Ft=np.hstack([bt,zt]); Fo=np.hstack([bo,zo])
    gamma=1.0/(3*NQ+NQ*(NQ-1)//2)
    return rbf(Ft,Ft,gamma),rbf(Fo,Ft,gamma)


def normalize_mkl(Km_train: np.ndarray, Kx_train: np.ndarray,
                  Km_other: np.ndarray, Kx_other: np.ndarray) -> tuple[np.ndarray,np.ndarray]:
    sm=max(float(Km_train.mean()),1e-9)
    sx=max(float(Kx_train.mean()),1e-9)
    return (0.5*(Km_train/sm+Kx_train/sx),
            0.5*(Km_other/sm+Kx_other/sx))


def fit_score(Ktrain: np.ndarray, Kother: np.ndarray,
              ytrain: np.ndarray, yother: np.ndarray, C: float) -> float:
    model=SVC(kernel="precomputed",C=C).fit(Ktrain,ytrain)
    return float(roc_auc_score(yother,model.decision_function(Kother)))


def load_data():
    d=json.loads(DYRK_CACHE.read_text(encoding="utf-8"))
    by=defaultdict(list)
    from rdkit import Chem,RDLogger
    RDLogger.DisableLog("rdApp.*")
    for a in d["activities"]:
        val,smi=a.get("standard_value"),a.get("canonical_smiles")
        if not val or not smi or a.get("standard_units")!="nM": continue
        try: val=float(val)
        except (TypeError,ValueError): continue
        if val<=0: continue
        mol=Chem.MolFromSmiles(smi)
        if mol is not None: by[Chem.MolToSmiles(mol)].append(-np.log10(val*1e-9))
    smiles=sorted(by)
    y=np.array([int(np.median(by[s])>=ACTIVE_PIC50) for s in smiles],dtype=np.int64)
    morg,rdk,_=featurize_smiles(smiles,n_desc=200)
    morg=morg.astype(np.float64); X=np.hstack([rdk.astype(np.float64),morg])
    scaff=np.array([export_tdc.compute_murcko_scaffold(s) for s in smiles])
    return smiles,y,X,morg,scaff


def make_outer_folds(scaff,y,X,mode,seed):
    rng=np.random.default_rng(seed)
    if mode=="scaffold":
        groups=defaultdict(list)
        for i,s in enumerate(scaff): groups[str(s)].append(i)
        vals=list(groups.values()); order=rng.permutation(len(vals))
        folds=[[] for _ in range(N_FOLDS)]
        for k,gi in enumerate(order): folds[k%N_FOLDS].extend(vals[gi])
        folds=[np.asarray(f,dtype=np.int64) for f in folds]
    else:
        skf=StratifiedKFold(N_FOLDS,shuffle=True,random_state=seed)
        folds=[te.astype(np.int64) for _,te in skf.split(X,y)]
    keep=np.sort(rng.choice(len(y),QCAP,replace=False)).astype(np.int64) if len(y)>QCAP else np.arange(len(y),dtype=np.int64)
    pos=-np.ones(len(y),dtype=np.int64); pos[keep]=np.arange(len(keep),dtype=np.int64)
    return [pos[np.intersect1d(f,keep)] for f in folds],keep


def build_inner_views(Xouter: np.ndarray, Mouter: np.ndarray, youter: np.ndarray,
                      seed: int):
    """Yield train/validation representations fit separately for each inner fold."""
    skf=StratifiedKFold(3,shuffle=True,random_state=seed)
    for itr,iva in skf.split(Xouter,youter):
        scaler=StandardScaler().fit(Xouter[itr])
        pca=PCA(n_components=NQ,random_state=seed).fit(scaler.transform(Xouter[itr]))
        Zi=pca.transform(scaler.transform(Xouter[itr]))
        Zv=pca.transform(scaler.transform(Xouter[iva]))
        yield itr,iva,Zi,Zv,Mouter[itr],Mouter[iva],youter[itr],youter[iva]


def nested_outer_fold(Xtr,Mtr,Xte,Mte,ytr,yte,seed):
    q_scores=defaultdict(list); c_scores=defaultdict(list)
    for itr,iva,Zi,Zv,Mi,Mv,yi,yv in build_inner_views(Xtr,Mtr,ytr,seed):
        Kmi=tanimoto(Mi,Mi); Kmv=tanimoto(Mv,Mi)
        for alpha in Q_ALPHAS:
            for depth in Q_DEPTHS:
                Kqi,Kqv=quantum_feature_kernel(Zi,Zv,alpha,depth)
                Kti,Ktv=normalize_mkl(Kmi,Kqi,Kmv,Kqv)
                for C in CS:
                    q_scores[(alpha,depth,C)].append(fit_score(Kti,Ktv,yi,yv,C))
        for fam in CLASSICAL_FAMILIES:
            params=POLY_DEGREES if fam=="poly" else SCALES
            for param in params:
                Kci,Kcv=classical_feature_kernel(Zi,Zv,fam,param)
                Kti,Ktv=normalize_mkl(Kmi,Kci,Kmv,Kcv)
                for C in CS:
                    c_scores[(fam,param,C)].append(fit_score(Kti,Ktv,yi,yv,C))
    qbest=max(q_scores,key=lambda k:float(np.mean(q_scores[k])))
    cbest=max(c_scores,key=lambda k:float(np.mean(c_scores[k])))

    scaler=StandardScaler().fit(Xtr)
    pca=PCA(n_components=NQ,random_state=seed).fit(scaler.transform(Xtr))
    Ztr=pca.transform(scaler.transform(Xtr)); Zte=pca.transform(scaler.transform(Xte))
    Kmt=tanimoto(Mtr,Mtr); Kme=tanimoto(Mte,Mtr)
    Kqt,Kqe=quantum_feature_kernel(Ztr,Zte,qbest[0],qbest[1])
    Kt,Ke=normalize_mkl(Kmt,Kqt,Kme,Kqe)
    qauc=fit_score(Kt,Ke,ytr,yte,qbest[2])
    Kct,Kce=classical_feature_kernel(Ztr,Zte,cbest[0],cbest[1])
    Kt,Ke=normalize_mkl(Kmt,Kct,Kme,Kce)
    cauc=fit_score(Kt,Ke,ytr,yte,cbest[2])
    return {"q_auc":qauc,"classical_auc":cauc,"delta":qauc-cauc,
            "q_selected":{"alpha":qbest[0],"depth":qbest[1],"C":qbest[2]},
            "classical_selected":{"family":cbest[0],"parameter":cbest[1],"C":cbest[2]}}


def summarize_seed_deltas(cells,mode):
    per_seed=[]
    for seed in range(N_SEEDS):
        vals=[c["delta"] for c in cells if c["mode"]==mode and c["seed"]==seed]
        if vals: per_seed.append(float(np.mean(vals)))
    pos=sum(v>0 for v in per_seed)
    return {"mean_delta":float(np.mean(per_seed)),"positive_seeds":pos,
            "n_seeds":len(per_seed),"sign_p":sign_p(pos,len(per_seed)),
            "seed_deltas":per_seed}


def main():
    t0=time.time(); smiles,y,X,M,scaff=load_data(); cells=[]
    print(f"DYRK1A nested audit n={len(y)} active={int(y.sum())}",flush=True)
    for mode in MODES:
        for seed in range(N_SEEDS):
            folds,keep=make_outer_folds(scaff,y,X,mode,seed)
            yy=y[keep]; XX=X[keep]; MM=M[keep]; outer=[]
            for fk in range(N_FOLDS):
                te=folds[fk]; tr=np.concatenate([folds[j] for j in range(N_FOLDS) if j!=fk])
                if len(np.unique(yy[tr]))<2 or len(np.unique(yy[te]))<2: continue
                r=nested_outer_fold(XX[tr],MM[tr],XX[te],MM[te],yy[tr],yy[te],seed*100+fk)
                outer.append({"fold":fk,**r})
            if outer:
                row={"mode":mode,"seed":seed,"delta":float(np.mean([x["delta"] for x in outer])),"folds":outer}
                cells.append(row)
                print(f"{mode} seed {seed}: delta {row['delta']:+.4f} "
                      f"({sum(x['delta']>0 for x in outer)}/{len(outer)} outer folds) "
                      f"{time.time()-t0:.0f}s",flush=True)
    scaffold_summary=summarize_seed_deltas(cells,"scaffold")
    stratified_summary=summarize_seed_deltas(cells,"stratified")
    scaffold_pass=scaffold_summary["mean_delta"]>0 and scaffold_summary["sign_p"]<0.05
    stratified_pass=stratified_summary["mean_delta"]>0 and stratified_summary["sign_p"]<0.05
    n_cells = len(cells)
    out = {
        "run": "2026-11-30",
        "dataset": "ChEMBL DYRK1A reconstruction",
        "n_molecules": len(smiles),
        "n_active": int(y.sum()),
        "label": "median pIC50 >= 6",
        "design": {"outer_modes": list(MODES), "seeds": N_SEEDS,
                   "folds": N_FOLDS, "q_candidates": 27,
                   "classical_candidates": 27,
                   "inner_cv": "3-fold; scaler/PCA, kernel family, bandwidth and C selected on outer-train only; outer test used once"},
        "cells": cells,
        "n_cells": n_cells,
        "scaffold_summary": scaffold_summary,
        "scaffold_pass": bool(scaffold_pass),
        "stratified_summary": stratified_summary,
        "stratified_pass": bool(stratified_pass),
        "survives_nested_selection": bool(scaffold_pass and stratified_pass),
        "verdict": "fully nested PQK beats equally-budgeted nested best-classical MKL in both protocols" if scaffold_pass and stratified_pass else "the fixed-configuration diversity-control increment does not pass fully nested kernel-family and hyperparameter selection in both protocols",
        "elapsed_s": round(time.time()-t0, 1),
    }
    OUT.write_text(json.dumps(out,indent=1),encoding="utf-8")
    print(out["verdict"]); print("scaffold",scaffold_summary); print("stratified",stratified_summary); print("wrote",OUT)
    return 0

if __name__=="__main__": raise SystemExit(main())