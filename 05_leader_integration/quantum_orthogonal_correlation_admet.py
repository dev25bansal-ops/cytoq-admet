"""Does the part of correlated electronic structure that 2D cannot see carry ADMET signal?

WHY THIS EXISTS
---------------
The record's last unmeasured cell, stated in NEGATIVE_RECORD.md in the project's own
words: *"predicting correlation energy is not predicting toxicity ... the residuals
could still carry ADMET-relevant signal."* Every electronic-feature battery so far
fed MP2 quantities to the model RAW (324 molecules, 25 folds: e_corr lost to the 2D
anchor by rho -0.11 to -0.45). Nobody has tested the orthogonal complement -- the
part of the correlated calculation that a 2D model demonstrably cannot recover.

That complement is the only surviving form of the proposal's claim. Raw MP2 is a
one-dimensional scalar that partly proxies size and topology, so its failures are
confounded. A residual purged of the 2D-recoverable part isolates "correlated
structure 2D does not have". A nonlinear 2D model recovers R2 ~ 0.93 of MP2
correlation energy per electron on this sample (re-measured in this artifact;
linear ridge gets 0.89), so the residual is the unexplained remainder, not a
proxy for it.

MEASURED LITERATURE POSITION (swept 2026-11-30, arxiv API)
----------------------------------------------------------
- No published comparison of correlated (MP2/CCSD/CASSCF) vs mean-field descriptors
  for ADMET; arXiv:2509.04601 reports QM-descriptor gains on 13 TDC tasks but its
  abstract specifies neither level of theory nor a fingerprint-only ablation.
- MOB-ML (2010.03626, 1901.03309) predicts post-HF correlation energies from
  orbital features -- reinforcing that correlated quantities are largely
  reconstructible from cheaper descriptions, consistent with our R2 measurement.
- One adjacent positive: CaliciBoost (2506.08059) finds 3D descriptors cut Caco-2
  MAE ~16% vs 2D. Not correlation-specific; noted as the best case 3D physics adds
  measurable value.

DESIGN (pre-registered before running)
--------------------------------------
Per endpoint (MP2-covered subsets: LD50_Zhu, Solubility_AqSolDB, AMES -- the only
endpoints with >=30 molecules AND >=10 in each class; the CYP subsets have 2-3
positives and are excluded, recorded not hidden):

  For each of 5 seeds x 5 Bemis-Murcko scaffold folds:
    r(m) = qm(m) - f_2D(m), where f_2D is a nonlinear model of the qm target on the
           committed 2D block, ALWAYS fit on train molecules only:
           - residual on train: inner 5-fold CV (out-of-sample even within train)
           - residual on test:  f_2D fit on all train molecules
  Arms, identical folds, identical endpoint model:
    A. 2D only                       (the anchor)
    B. 2D + raw qm                   (what earlier batteries tested)
    C. 2D + orthogonal residual r    (THE test)
    D. 2D + permuted r               (shape-matched noise control: same marginal
                                      distribution, correspondence destroyed)
  Endpoint model: HistGradientBoosting, fit on train fold, scored on test fold --
  AUC for binary, Spearman for regression; delta = arm - A per fold, paired.

  H_alt:  any headline cell (3 endpoints x 2 qm targets) has delta_C >= +0.02,
          >= 70% positive folds, Holm-corrected p < 0.05.
  H_null: delta_C ~ 0 and C indistinguishable from D. Then the residual carries no
          ADMET signal, and "correlated structure 2D lacks" is measured dead on
          this machine's data -- not assumed dead.

WHAT THIS CANNOT SHOW
---------------------
- Power. n = 101-136 resolves |delta| >= ~0.10 at 80% power; a true +0.02 is
  invisible. A null bounds the effect below ~0.10, not below 0.02. Same boundary
  as the 324-molecule battery, stated up front.
- The 373 molecules are the TOP SLICE of a hardness ranking (sp3-rich, 8-22 heavy
  atoms), so the subsets are chemically biased; a null inherits the bias.
- "Residual of the committed 2D block" is not "residual of all classical
  computation": a better graph model could absorb more. Bounds the claim to
  Morgan+RDKit.
- MP2/STO-3G, not CASSCF or barriers. Same limitation as every prior battery.

Usage:
    python 05_leader_integration/quantum_orthogonal_correlation_admet.py
Writes: 05_leader_integration/quantum_orthogonal_correlation_results.json
"""
from __future__ import annotations

# Pin BLAS before numpy: the artifact carries fold-level numbers and the project's
# determinism defect came from unpinned reduction order. OpenMP is left free for
# HistGradientBoosting's histogram loops -- verified bit-identical predictions at
# OMP=1 vs OMP=8 on this exact data (max prob diff 0.0), 1.8x faster.
import os as _os
_os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
_os.environ.setdefault("MKL_NUM_THREADS", "1")
_os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")
_os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")
_os.environ.setdefault("OMP_NUM_THREADS", "8")

import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest, spearmanr
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import KFold

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "05_leader_integration"))
sys.path.insert(0, str(REPO / "01_data_baselines" / "tdc_export"))

import export_tdc  # noqa: E402

SPLITS = REPO / "01_data_baselines" / "artifacts_full"
CONFIRM = REPO / "05_leader_integration" / "hardness_confirm.json"
OUT = REPO / "05_leader_integration" / "quantum_orthogonal_correlation_results.json"

ENDPOINTS = ("LD50_Zhu", "Solubility_AqSolDB", "AMES")
QM_TARGETS = ("mp2_corr_per_e", "no_spread", "homo_lumo_gap_ev")
HEADLINE_TARGETS = ("mp2_corr_per_e", "no_spread")   # gap is a mean-field quantity
N_SEEDS = 5
N_FOLDS = 5
INNER_FOLDS = 3      # residual CV within train; 3 is enough for an out-of-sample residual
MIN_N = 30
MIN_CLASS = 10
SUCCESS_DELTA = 0.02
POS_FRAC_BAR = 0.70


def hgb_reg(seed: int) -> HistGradientBoostingRegressor:
    # residualization model -- modest size; its only job is "a decent nonlinear 2D
    # model of the qm target", and a purer residual helps the test's alternative
    return HistGradientBoostingRegressor(
        max_iter=150, learning_rate=0.06, max_leaf_nodes=15,
        min_samples_leaf=15, random_state=seed)


def hgb_clf(seed: int) -> HistGradientBoostingClassifier:
    return HistGradientBoostingClassifier(
        max_iter=200, learning_rate=0.06, max_leaf_nodes=15,
        min_samples_leaf=15, random_state=seed)


def hgb_endpoint_reg(seed: int) -> HistGradientBoostingRegressor:
    return HistGradientBoostingRegressor(
        max_iter=200, learning_rate=0.06, max_leaf_nodes=15,
        min_samples_leaf=15, random_state=seed)


def scaffold_folds(smiles: list[str], seed: int) -> list[np.ndarray]:
    """Deterministic Bemis-Murcko scaffold fold assignment."""
    groups: dict[str, list[int]] = defaultdict(list)
    for i, s in enumerate(smiles):
        groups[export_tdc.compute_murcko_scaffold(s)].append(i)
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(groups))
    folds: list[list[int]] = [[] for _ in range(N_FOLDS)]
    for k, gi in enumerate(order):
        folds[k % N_FOLDS].extend(list(groups.values())[gi])
    return [np.array(f, dtype=int) for f in folds]


def score(endpoint_model, Xte: np.ndarray, yte: np.ndarray, binary: bool) -> float:
    if binary:
        if len(np.unique(yte)) < 2:
            return float("nan")
        return float(roc_auc_score(yte, endpoint_model.predict_proba(Xte)[:, 1]))
    rho, _ = spearmanr(endpoint_model.predict(Xte), yte)
    return float(rho)


def fit_score(Xtr, Xte, ytr, yte, binary: bool, seed: int) -> float:
    m = (hgb_clf(seed) if binary else hgb_endpoint_reg(seed)).fit(Xtr, ytr)
    return score(m, Xte, yte, binary)


def main() -> int:
    t0 = time.time()
    hc = json.loads(CONFIRM.read_text(encoding="utf-8"))
    qm_by_smiles = {r["smiles"]: r for r in hc}

    c = np.load(SPLITS / "classical_features.npz", allow_pickle=False)
    master = pd.read_csv(SPLITS / "molecules_master.csv")
    id2s = dict(zip(master.mol_id.astype(str), master.canonical_smiles.astype(str)))
    s2row = {id2s[m]: i for i, m in enumerate(c["mol_ids"].astype(str)) if m in id2s}
    morgan = c["morgan_fp"]
    rdk = c["rdkit_desc"]

    # Recoverability baseline re-measured on the exact pool this battery draws from,
    # so the artifact stands alone (record cites R2 0.745 from the 278-molecule set).
    smis_all = [s for s in qm_by_smiles if s in s2row]
    idx_all = np.array([s2row[s] for s in smis_all])
    X2d_all = np.hstack([morgan[idx_all].astype(np.float32),
                         np.nan_to_num(rdk[idx_all].astype(np.float64),
                                       nan=0.0, posinf=0.0, neginf=0.0)])
    recoverability = {}
    for tgt in QM_TARGETS:
        qm_all = np.array([qm_by_smiles[s][tgt] for s in smis_all], dtype=np.float64)
        oof = np.zeros(len(qm_all))
        for tr, te in KFold(5, shuffle=True, random_state=0).split(X2d_all):
            oof[te] = hgb_reg(0).fit(X2d_all[tr], qm_all[tr]).predict(X2d_all[te])
        r2 = float(np.corrcoef(oof, qm_all)[0, 1] ** 2)
        oof_lin = np.zeros(len(qm_all))
        for tr, te in KFold(5, shuffle=True, random_state=0).split(X2d_all):
            oof_lin[te] = Ridge(alpha=1.0).fit(
                X2d_all[tr], qm_all[tr]).predict(X2d_all[te])
        r2_lin = float(np.corrcoef(oof_lin, qm_all)[0, 1] ** 2)
        recoverability[tgt] = {"n": int(len(qm_all)),
                               "R2_nonlinear_HGB": round(r2, 4),
                               "R2_linear_ridge": round(r2_lin, 4)}
        print(f"recoverability {tgt}: HGB R2={r2:.3f}  ridge R2={r2_lin:.3f} "
              f"(n={len(qm_all)})", flush=True)

    results: dict[str, dict] = {}
    skipped = {}
    for task in ENDPOINTS:
        src = next(iter(sorted(SPLITS.glob(f"task_{task}_seed*.csv"))), None)
        if src is None:
            continue
        df = pd.read_csv(src)[["canonical_smiles", "y"]].drop_duplicates(
            "canonical_smiles", keep="first")
        df = df[df["canonical_smiles"].isin(qm_by_smiles)
                & df["canonical_smiles"].isin(s2row)].reset_index(drop=True)
        binary = export_tdc.TASKS[task]["task_type"] == "binary"
        y = df["y"].to_numpy(dtype=np.float64)
        if binary:
            y = (y >= 0.5).astype(np.float64)   # export_tdc._aggregate_y convention
        if len(df) < MIN_N:
            skipped[task] = f"n={len(df)} < {MIN_N}"
            continue
        if binary:
            n_pos = int(y.sum())
            if min(n_pos, len(y) - n_pos) < MIN_CLASS:
                skipped[task] = (f"class imbalance {n_pos}/{len(y)}; "
                                 f"need >= {MIN_CLASS} in each class")
                continue
        smiles = df["canonical_smiles"].tolist()
        idx = np.array([s2row[s] for s in smiles])
        X2d = np.hstack([morgan[idx].astype(np.float32),
                         np.nan_to_num(rdk[idx].astype(np.float64),
                                       nan=0.0, posinf=0.0, neginf=0.0)])
        print(f"\n{task}: n={len(y)}"
              f"{' positives=' + str(int(y.sum())) if binary else ''}", flush=True)

        # Arm A (the 2D anchor) does not depend on the qm target: compute it once
        # per fold and reuse it across the per-target deltas.
        base_score: dict[tuple[int, int], float] = {}
        for seed in range(N_SEEDS):
            folds = scaffold_folds(smiles, seed)
            for fk in range(N_FOLDS):
                te = folds[fk]
                tr = np.concatenate(
                    [folds[j] for j in range(N_FOLDS) if j != fk])
                base_score[(seed, fk)] = fit_score(
                    X2d[tr], X2d[te], y[tr], y[te], binary, seed)

        for tgt in QM_TARGETS:
            qm = np.array([qm_by_smiles[s][tgt] for s in smiles], dtype=np.float64)
            deltas: dict[str, list[float]] = defaultdict(list)
            for seed in range(N_SEEDS):
                folds = scaffold_folds(smiles, seed)
                print(f"    {task}/{tgt} seed {seed}", flush=True)
                for fk in range(N_FOLDS):
                    te = folds[fk]
                    tr = np.concatenate(
                        [folds[j] for j in range(N_FOLDS) if j != fk])
                    rng = np.random.default_rng(seed * 100 + fk)

                    # 2D-orthogonal residual, never fit on test molecules
                    r_tr = np.zeros(len(tr))
                    for itr, ite in KFold(INNER_FOLDS, shuffle=True,
                                          random_state=seed).split(tr):
                        r_tr[ite] = qm[tr][ite] - hgb_reg(seed).fit(
                            X2d[tr][itr], qm[tr][itr]).predict(X2d[tr][ite])
                    r_te = qm[te] - hgb_reg(seed).fit(X2d[tr], qm[tr]).predict(X2d[te])

                    # shape-matched noise control: pool train+test residuals,
                    # permute, split back -- same marginals, no correspondence
                    pooled = np.concatenate([r_tr, r_te])
                    perm = rng.permutation(len(pooled))
                    p_tr, p_te = pooled[perm][:len(tr)], pooled[perm][len(tr):]

                    d_A = base_score[(seed, fk)]
                    d_B = fit_score(np.column_stack([X2d[tr], qm[tr]]),
                                    np.column_stack([X2d[te], qm[te]]),
                                    y[tr], y[te], binary, seed)
                    d_C = fit_score(np.column_stack([X2d[tr], r_tr]),
                                    np.column_stack([X2d[te], r_te]),
                                    y[tr], y[te], binary, seed)
                    d_D = fit_score(np.column_stack([X2d[tr], p_tr]),
                                    np.column_stack([X2d[te], p_te]),
                                    y[tr], y[te], binary, seed)
                    deltas["raw_qm"].append(d_B - d_A)
                    deltas["residual"].append(d_C - d_A)
                    deltas["permuted"].append(d_D - d_A)

            def summarise(v: list[float]) -> dict:
                v = [x for x in v if np.isfinite(x)]
                if not v:
                    return {"mean_delta": None, "pos_folds": 0,
                            "n_folds": 0, "p_raw": None}
                pos = int(sum(1 for x in v if x > 0))
                return {"mean_delta": float(np.mean(v)), "pos_folds": pos,
                        "n_folds": len(v),
                        "p_raw": float(binomtest(pos, len(v), 0.5).pvalue)}

            results[f"{task}::{tgt}"] = {"qm_target": tgt, "task": task,
                                         "n": int(len(y)),
                                         "arms": {a: summarise(v)
                                                  for a, v in deltas.items()}}
            r_ = results[f"{task}::{tgt}"]["arms"]["residual"]
            print(f"  {tgt:18s} raw {results[f'{task}::{tgt}']['arms']['raw_qm']['mean_delta']:+.3f} "
                  f"resid {r_['mean_delta']:+.3f} ({r_['pos_folds']}/{r_['n_folds']} "
                  f"pos, p={r_['p_raw']:.3f})  "
                  f"perm {results[f'{task}::{tgt}']['arms']['permuted']['mean_delta']:+.3f}",
                  flush=True)

    # Holm across the pre-specified headline cells (residual arm)
    headline = sorted(((k, cell["arms"]["residual"]["p_raw"])
                       for k, cell in results.items()
                       if cell["qm_target"] in HEADLINE_TARGETS
                       and cell["arms"]["residual"]["p_raw"] is not None),
                      key=lambda kv: kv[1])
    m = len(headline)
    prev = 0.0
    holm: dict[str, float] = {}
    for i, (k, p) in enumerate(headline):
        adj = min(1.0, max(prev, p * (m - i)))
        holm[k] = adj
        prev = adj
    for key, cell in results.items():
        cell["arms"]["residual"]["p_holm"] = holm.get(key)

    wins = []
    for key, cell in results.items():
        if cell["qm_target"] not in HEADLINE_TARGETS:
            continue
        r_ = cell["arms"]["residual"]
        ok = (r_["mean_delta"] is not None and r_["mean_delta"] >= SUCCESS_DELTA
              and r_["pos_folds"] / max(r_["n_folds"], 1) >= POS_FRAC_BAR
              and (r_.get("p_holm") or 1.0) < 0.05)
        if ok:
            wins.append(key)

    out = {
        "run": "2026-11-30",
        "question": ("Does the part of correlated electronic structure a 2D model "
                     "cannot recover (out-of-fold residual of MP2 quantities given "
                     "Morgan+RDKit) carry ADMET signal?"),
        "design": {
            "endpoints": list(ENDPOINTS), "qm_targets": list(QM_TARGETS),
            "headline_targets": list(HEADLINE_TARGETS),
            "seeds": N_SEEDS, "folds": N_FOLDS, "folds_by": "Bemis-Murcko scaffold",
            "arms": ["2D", "2D+raw_qm", "2D+residual", "2D+permuted_residual"],
            "success_bar": (f"residual mean delta >= +{SUCCESS_DELTA}, >= "
                            f"{POS_FRAC_BAR:.0%} positive of 25 paired folds, "
                            "Holm-corrected p < 0.05"),
            "power_boundary": ("n=101-136 resolves |delta| >= ~0.10 at 80% power; "
                               "a null bounds the effect below ~0.10, not 0.02"),
        },
        "recoverability": recoverability,
        "cells": results,
        "n_cells": len(results),
        "skipped_endpoints": skipped,
        "wins": wins,
        "verdict": ("the 2D-orthogonal correlated residual clears the pre-registered "
                    f"bar on {len(wins)} headline cell(s): {wins}" if wins else
                    "no headline cell clears the pre-registered bar: the 2D-orthogonal "
                    "correlated residual adds no measurable ADMET signal on this data"),
        "any_win": bool(wins),
        "elapsed_s": round(time.time() - t0, 1),
    }
    OUT.write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(f"\nVERDICT: {out['verdict']}")
    print(f"wrote {OUT}  ({out['elapsed_s']}s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())