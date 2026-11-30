"""External-assay validation for DYRK1A: does nested PQK beat nested LightGBM?

WHY THIS EXISTS
---------------
The fixed-grid PQK result and fully nested kernel-vs-kernel result were both
computed on molecule-random/scaffold partitions pooled across ChEMBL assays.
Assay protocols/labs may be a hidden source of leakage. This battery holds out
one whole ChEMBL assay at a time, removes every held-out molecule from training,
and compares PQK-MKL against both the best classical MKL and tuned LightGBM.
It is the strongest remaining nonlinear robustness check for the bounded DYRK1A
signal.

PRE-REGISTERED DESIGN
---------------------
Source: cached ChEMBL CHEMBL2292 IC50 data. Per-assay labels: median pIC50 >=6.
Eligible test assays: at least 30 unique canonical molecules, with >=10 active
and >=10 inactive. Each eligible assay is an outer test unit. Training contains
other-assay observations only, with all molecules in the held-out assay removed
entirely. Molecules may occur across two *different* held-out assays, so assay
rows are not fully independent; report counts/directions, and label sign tests as
descriptive rather than population-level inference.

For compute budget, cap training to 1,200 molecules per held-out assay using a
seeded, class-stratified sample; all model arms use the identical sample. Test
assay molecules are not subsampled.

Three arms, all with inner 3-fold selection on the same training molecules:
  PQK-MKL: alpha {0.20,0.40,0.70} x depth {1,3,5} x C {0.1,1,10} = 27
  classical MKL: family {RBF,Laplacian,poly3} x scale {0.5,1,2} x C {0.1,1,10}=27
  LightGBM: leaves {7,15,31} x learning rate {0.02,0.05,0.10} x child
            {10,20,40}=27
Each MKL arm combines its feature kernel with Morgan/Tanimoto. Scaler/PCA and
kernel scale are fit within each inner train split; selected config is refit on
all outer-train and evaluated once on the held-out assay.

Primary report: per-assay AUROC and macro mean deltas PQK−best-classical and
PQK−LightGBM. A sign test is descriptive only because assay groups can share
molecules. Do not call this a formal independent-sample p-value.

LIMITS: public ChEMBL reconstruction, not Q2SAR's unpublished dataset; assay
holdout mitigates but cannot eliminate cross-assay dependence; finite kernels/grid.

Usage:
    02_quantum_chemistry_sqd/.venv/Scripts/python.exe 05_leader_integration/quantum_dyrk1a_assay_holdout.py
Writes: 05_leader_integration/quantum_dyrk1a_assay_holdout_results.json
"""
from __future__ import annotations
import os
for v in ("OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS","VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(v,"1")
os.environ.setdefault("OMP_NUM_THREADS","4")
import json,sys,time,math,argparse
from collections import defaultdict
from pathlib import Path
import numpy as np
from rdkit import Chem,RDLogger
from lightgbm import LGBMClassifier
from sklearn.decomposition import PCA
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
REPO=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(REPO/"05_leader_integration"));sys.path.insert(0,str(REPO/"01_data_baselines"/"classical_anchor"))
from featurize_classical import featurize_smiles
from quantum_pqk_nonlinear import rdm_features,reupload_statevectors
from quantum_mkl_nested_selection import NQ,CS,Q_ALPHAS,Q_DEPTHS,quantum_feature_kernel,sign_p
L=REPO/"05_leader_integration";CACHE=L/"dyrk1a_chembl_ic50.json";OUT=Path(os.environ.get("DYRK_ASSAY_OUT",str(L/"quantum_dyrk1a_assay_holdout_results.json")))
QCAP=1200;MIN_N=30;MIN_CLASS=10;INNER=3;SEED=20261130
LEAVES=(7,15,31);LRS=(0.02,0.05,0.10);CHILD=(10,20,40);FAMS=("rbf","lap","poly");SCALES=(0.5,1.,2.);DEGREES=(2,3,4)

def tanimoto(A,B):
 A=A.astype(np.float32);B=B.astype(np.float32);ab=A@B.T;den=A.sum(1)[:,None]+B.sum(1)[None,:]-ab
 return np.where(den>0,ab/np.maximum(den,1e-9),0.).astype(float)
def rbf(A,B,g):
 d=np.sum(A*A,1)[:,None]+np.sum(B*B,1)[None,:]-2*A@B.T;return np.exp(-g*np.maximum(d,0))
def lap(A,B,g): return np.exp(-g*np.abs(A[:,None,:]-B[None,:,:]).sum(2))
def poly(A,B,degree):
 K=(1+(A@B.T)/A.shape[1])**degree; da=np.sqrt(np.maximum((1+(A*A).sum(1)/A.shape[1])**degree,1e-12));db=np.sqrt(np.maximum((1+(B*B).sum(1)/B.shape[1])**degree,1e-12));return K/np.outer(da,db)
def normmix(Km,Kx,Kmv,Kxv):
 a=max(float(Km.mean()),1e-9);b=max(float(Kx.mean()),1e-9);return .5*(Km/a+Kx/b),.5*(Kmv/a+Kxv/b)
def feature_pair(A,B,fam,param):
 sample=A[:min(400,len(A))];d2=np.maximum((sample*sample).sum(1)[:,None]+(sample*sample).sum(1)[None,:]-2*sample@sample.T,0);med=max(float(np.median(np.sqrt(d2[np.triu_indices(len(sample),1)]))),1e-6)
 if fam=='rbf':g=param/(med*med);return rbf(A,A,g),rbf(B,A,g)
 if fam=='lap':g=param/med;return lap(A,A,g),lap(B,A,g)
 return poly(A,A,int(param)),poly(B,A,int(param))
def pqk_pair(A,B,alpha,depth):
 scale=np.maximum(np.abs(A).max(0),1e-9);aa=np.pi*np.clip(A/scale,-1,1);bb=np.pi*np.clip(B/scale,-1,1)
 pa=reupload_statevectors(aa,depth=depth,alpha=alpha,nq=NQ);pb=reupload_statevectors(bb,depth=depth,alpha=alpha,nq=NQ);ba,za=rdm_features(pa,nq=NQ);bbf,zbf=rdm_features(pb,nq=NQ);fa=np.hstack([ba,za]);fb=np.hstack([bbf,zbf]);g=1/(3*NQ+NQ*(NQ-1)//2)
 return rbf(fa,fa,g),rbf(fb,fa,g)
def labels_by_assay():
 RDLogger.DisableLog('rdApp.*');raw=json.loads(CACHE.read_text(encoding='utf8'))['activities'];aa=defaultdict(lambda:defaultdict(list));allv=defaultdict(list)
 for r in raw:
  if r.get('standard_units')!='nM' or not r.get('standard_value') or not r.get('canonical_smiles'):continue
  try:v=float(r['standard_value'])
  except (TypeError,ValueError):continue
  if v<=0:continue
  m=Chem.MolFromSmiles(r['canonical_smiles'])
  if m is None:continue
  s=Chem.MolToSmiles(m);pic=-math.log10(v*1e-9);ass=r.get('assay_chembl_id');aa[ass][s].append(pic);allv[s].append(pic)
 assaylabels={a:{s:int(np.median(v)>=6.) for s,v in mol.items()} for a,mol in aa.items()}
 eligible={a:l for a,l in assaylabels.items() if len(l)>=MIN_N and sum(l.values())>=MIN_CLASS and len(l)-sum(l.values())>=MIN_CLASS}
 globaly={s:int(np.median(v)>=6.) for s,v in allv.items()}
 return aa,assaylabels,eligible,globaly

def make_features(smiles):
 m,r,_=featurize_smiles(smiles,n_desc=200);m=m.astype(float);r=r.astype(float);return m,np.hstack([r,m])
def inner_scores(Xtr,Mtr,ytr,seed):
 cv=StratifiedKFold(INNER,shuffle=True,random_state=seed);q=defaultdict(list);cl=defaultdict(list);gb=defaultdict(list)
 for itr,iva in cv.split(Xtr,ytr):
  scaler=StandardScaler().fit(Xtr[itr]);pca=PCA(n_components=NQ,random_state=seed).fit(scaler.transform(Xtr[itr]));Zi=pca.transform(scaler.transform(Xtr[itr]));Zv=pca.transform(scaler.transform(Xtr[iva]))
  Km=tanimoto(Mtr[itr],Mtr[itr]);Kmv=tanimoto(Mtr[iva],Mtr[itr])
  for alpha in Q_ALPHAS:
   for depth in Q_DEPTHS:
    Kx,Kxv=pqk_pair(Zi,Zv,alpha,depth);Kt,Kv=normmix(Km,Kx,Kmv,Kxv)
    for C in CS:
     model=SVC(kernel='precomputed',C=C).fit(Kt,ytr[itr]);q[(alpha,depth,C)].append(roc_auc_score(ytr[iva],model.decision_function(Kv)))
  for fam in FAMS:
   params=DEGREES if fam=='poly' else SCALES
   for par in params:
    Kx,Kxv=feature_pair(Zi,Zv,fam,par);Kt,Kv=normmix(Km,Kx,Kmv,Kxv)
    for C in CS:
     model=SVC(kernel='precomputed',C=C).fit(Kt,ytr[itr]);cl[(fam,par,C)].append(roc_auc_score(ytr[iva],model.decision_function(Kv)))
  for nl in LEAVES:
   for lr in LRS:
    for child in CHILD:
     model=LGBMClassifier(n_estimators=300,num_leaves=nl,learning_rate=lr,min_child_samples=child,reg_lambda=1.,random_state=seed,n_jobs=4,verbose=-1,deterministic=True,force_col_wise=True).fit(Xtr[itr],ytr[itr]);gb[(nl,lr,child)].append(roc_auc_score(ytr[iva],model.predict_proba(Xtr[iva])[:,1]))
 pick=lambda dd:max(dd,key=lambda k:float(np.mean(dd[k])))
 return pick(q),pick(cl),pick(gb)
def main():
 parser=argparse.ArgumentParser();parser.add_argument('--max-assays',type=int,default=None);args=parser.parse_args()
 t0=time.time();aa,al,eligible,globaly=labels_by_assay();allsm=sorted(globaly);M,X=make_features(allsm);ix={s:i for i,s in enumerate(allsm)};results=[]
 eligible_items=list(eligible.items())
 if args.max_assays is not None: eligible_items=eligible_items[:args.max_assays]
 print('eligible assays',len(eligible_items),'of',len(eligible),'unique molecules',len(allsm),flush=True)
 for ass,test_labels in eligible_items:
  tests=sorted(test_labels);testset=set(tests)
  # Training labels aggregate non-held-out assay records, after removing every test molecule.
  trainvals=defaultdict(list)
  for other,mols in aa.items():
   if other==ass:continue
   for s,vs in mols.items():
    if s not in testset:trainvals[s].extend(vs)
  trains=sorted(trainvals);ytr0=np.array([int(np.median(trainvals[s])>=6.) for s in trains]);yte=np.array([test_labels[s] for s in tests])
  if min(ytr0.sum(),len(ytr0)-ytr0.sum())<10:continue
  # deterministic, stratified 1200 cap on train only; test assay remains intact
  rng=np.random.default_rng(SEED+sum(ord(c) for c in ass));keep=[]
  if len(trains)>QCAP:
   for cls in (0,1):
    ids=np.flatnonzero(ytr0==cls);n=int(round(QCAP*len(ids)/len(ytr0)));keep.extend(rng.choice(ids,n,replace=False).tolist())
   if len(keep)>QCAP:keep=sorted(rng.choice(keep,QCAP,replace=False).tolist())
   elif len(keep)<QCAP:
    rest=np.setdiff1d(np.arange(len(trains)),np.array(keep));keep+=rng.choice(rest,QCAP-len(keep),replace=False).tolist()
   keep=sorted(keep)
  else:keep=list(range(len(trains)))
  trains=[trains[i] for i in keep];ytr=ytr0[keep]
  Xtr=X[[ix[s] for s in trains]];Mtr=M[[ix[s] for s in trains]];Xte=X[[ix[s] for s in tests]];Mte=M[[ix[s] for s in tests]]
  if len(np.unique(yte))<2:continue
  seed=SEED+sum(ord(c) for c in ass);qcfg,ccfg,gcfg=inner_scores(Xtr,Mtr,ytr,seed)
  # fit outer transforms and score test assay once
  scaler=StandardScaler().fit(Xtr);pca=PCA(n_components=NQ,random_state=seed).fit(scaler.transform(Xtr));Ztr=pca.transform(scaler.transform(Xtr));Zte=pca.transform(scaler.transform(Xte));Kmt=tanimoto(Mtr,Mtr);Kme=tanimoto(Mte,Mtr)
  Kq,Kqe=pqk_pair(Ztr,Zte,qcfg[0],qcfg[1]);Kqt,Kqte=normmix(Kmt,Kq,Kme,Kqe);mq=SVC(kernel='precomputed',C=qcfg[2]).fit(Kqt,ytr);aq=float(roc_auc_score(yte,mq.decision_function(Kqte)))
  Kc,Kce=feature_pair(Ztr,Zte,ccfg[0],ccfg[1]);Kct,Kcte=normmix(Kmt,Kc,Kme,Kce);mc=SVC(kernel='precomputed',C=ccfg[2]).fit(Kct,ytr);ac=float(roc_auc_score(yte,mc.decision_function(Kcte)))
  nl,lr,child=gcfg;mg=LGBMClassifier(n_estimators=300,num_leaves=nl,learning_rate=lr,min_child_samples=child,reg_lambda=1.,random_state=seed,n_jobs=4,verbose=-1,deterministic=True,force_col_wise=True).fit(Xtr,ytr);ag=float(roc_auc_score(yte,mg.predict_proba(Xte)[:,1]))
  row={'assay':ass,'n_train':len(trains),'n_test':len(tests),'n_pos':int(yte.sum()),'pqk_auc':aq,'classical_mkl_auc':ac,'lgbm_auc':ag,'delta_q_minus_classical':aq-ac,'delta_q_minus_lgbm':aq-ag,'q_config':qcfg,'classical_config':ccfg,'lgbm_config':gcfg};results.append(row)
  print(f"{ass} n={len(tests)} PQK {aq:.3f} MKLc {ac:.3f} LGBM {ag:.3f} dQ-C {aq-ac:+.3f} dQ-L {aq-ag:+.3f}",flush=True)
 def summarize(key):
  vals=np.array([r[key] for r in results]);pos=int((vals>0).sum());return {'mean':float(vals.mean()),'median':float(np.median(vals)),'positive_assays':pos,'n_assays':len(vals),'sign_p_descriptive':sign_p(pos,len(vals)),'note':'assays may share molecules; sign p is descriptive'}
 n_cells=len(results)
 out={
  "run":"2026-11-30",
  "source":"cached ChEMBL CHEMBL2292 IC50 API pull",
  "design":{
   "eligible_assays":len(eligible),
   "assays_scored":len(results),
   "holdout_unit":"whole assay; held-out assay molecules removed from all training assays",
   "min_assay_molecules":MIN_N,
   "min_each_class":MIN_CLASS,
   "inner_cv":INNER,
   "outer_test_used_for_selection":False,
   "models":["nested PQK-MKL","nested best classical MKL","nested LightGBM"],
  },
  "assays":results,
  "n_cells":n_cells,
  "pqk_minus_classical":summarize("delta_q_minus_classical"),
  "pqk_minus_lgbm":summarize("delta_q_minus_lgbm"),
  "elapsed_s":round(time.time()-t0,1),
 }
 out['verdict']='PQK external-assay gain is supported against both controls' if out['pqk_minus_classical']['mean']>0 and out['pqk_minus_classical']['positive_assays']>=max(1,int(.7*len(results))) and out['pqk_minus_lgbm']['mean']>0 and out['pqk_minus_lgbm']['positive_assays']>=max(1,int(.7*len(results))) else 'assay-held-out data do not support a robust PQK gain over both nested classical controls'
 OUT.write_text(json.dumps(out,indent=1),encoding='utf8');print(out['verdict']);print(out['pqk_minus_classical']);print(out['pqk_minus_lgbm']);print('wrote',OUT,'elapsed',out['elapsed_s']);return 0
if __name__=='__main__':raise SystemExit(main())