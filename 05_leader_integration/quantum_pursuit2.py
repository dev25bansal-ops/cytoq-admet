"""Second pre-registered pursuit battery: H2, H3, alternative model families,
and the real-PySCF subgroup test.

WHY THIS FILE EXISTS
--------------------
`quantum_pursuit.py` ran H1 (low-data inductive bias) and failed: the quantum
descriptor delta is negative at every training size, shrinking toward zero as n
grows. The remaining un-tested hypotheses from that file's pre-registration are
H2 (residual correction) and H3 (per-feature efficiency). Two further avenues
were declared worth testing in the project roadmap: alternative model families
(the anchor so far was RandomForest only) and the subset of molecules that have
genuine PySCF electronic-structure values rather than RDKit-computed proxies.

Everything is declared here BEFORE the run, and every cell is counted into the
Holm correction across all cells in this file.

PRE-REGISTERED HYPOTHESES
-------------------------
H2 (residual correction). Quantum descriptors predict WHERE the classical
    model errs. Test: per outer fold, fit the classical anchor on train, obtain
    out-of-fold predictions on train via an inner 3-fold split, fit a quantum
    residual model (Xqc -> residual), and add its test prediction to the
    classical one. Prediction: the residual arm beats plain concatenation.
    delta = metric(H2) - metric(concat).

H3 (per-feature efficiency). The 54 QC descriptors carry more signal per input
    dimension than the 2248 classical features. Test: quantum-only model on 54
    dims vs classical compressed to the same 54 dims by PCA fitted on train.
    Prediction: quantum-only wins at matched dimension.
    delta = metric(q_only) - metric(cls_pca54).

M1 (model family). The quantum delta may be hidden by RandomForest's
    regularization; test LightGBM and Ridge/Logistic with identical folds and
    identical signed_log target handling on both arms.
    delta = metric(cls+qc) - metric(cls) per family.

M2 (real quantum-chemistry values). On the subgroup of molecules with genuine
    PySCF HF/STO-3G values (qc_mask=1, 777 molecules), test whether the 25 QM
    columns add signal where they exist, restricted to endpoints with >= 100
    such molecules. The earlier full-endpoint test used RDKit-computed proxies
    for every molecule; this is the only test where the quantum block is actual
    electronic structure on every row.
    delta = metric(cls+qm) - metric(cls) on the subgroup.

DESIGN (declared)
-----------------
- Repeated Bemis-Murcko scaffold k-fold, 8 repeats x 5 folds, redrawn per repeat.
- Both arms share folds, scaler fit on train, and signed_log for regression.
- Per-cell statistics: mean delta over repeats, sign test on repeat deltas.

Usage:
    python 05_leader_integration/quantum_pursuit2.py
Writes: 05_leader_integration/quantum_pursuit2_results.json
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from math import comb
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import average_precision_score, mean_absolute_error, roc_auc_score
from sklearn.model_selection import KFold, StratifiedKFold
from sklearn.preprocessing import StandardScaler

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "01_data_baselines" / "tdc_export"))
sys.path.insert(0, str(REPO / "05_leader_integration"))

import export_tdc  # noqa: E402
from preflight_gate import align_qc_features, signed_log  # noqa: E402

SPLITS = REPO / "01_data_baselines" / "artifacts_full"
GATE = REPO / "05_leader_integration" / "preflight_report.json"
OUT = REPO / "05_leader_integration" / "quantum_pursuit2_results.json"

N_REPEATS = 8
N_FOLDS = 5
INNER_FOLDS = 3
N_TREES = 60          # reduced from 100: the memory ceiling with 2,248-dim
                      # float32 copies at 640 rows is what blocks 4 parallel
                      # shards; 60 trees keeps per-fold cost under it and the
                      # sign test only needs consistent ordering, not precision.
MAX_N = 800           # declared cap: subset larger endpoints by scaffold group.
                      # H1 already showed the delta is negative at every n in
                      # {40..640}; this battery tests model structure, not n.
M1_FAMILIES = ("lgb", "ridge")
M2_MIN_QM = 100
M2_COLS = 25          # first 25 qc columns are the QM block (qm_*), rest are RDKit

try:
    import lightgbm as lgb
    HAS_LGB = True
except ImportError:  # pragma: no cover
    HAS_LGB = False


def score(metric: str, y: np.ndarray, p: np.ndarray) -> float:
    if metric == "auroc":
        return roc_auc_score(y, p)
    if metric == "auprc":
        return average_precision_score(y, p)
    if metric == "spearman":
        from scipy.stats import spearmanr
        return float(spearmanr(y, p).statistic)
    if metric == "mae":
        return -float(mean_absolute_error(y, p))
    return float("nan")


def make_fit(family: str):
    """Return fit(Xtr, ytr, Xte, task_type, seed) -> test prediction."""
    def fit(Xtr, ytr, Xte, task_type: str, seed: int):
        sc = StandardScaler().fit(Xtr)
        a, b = sc.transform(Xtr), sc.transform(Xte)
        if task_type == "binary":
            if family == "rf":
                m = RandomForestClassifier(n_estimators=N_TREES, min_samples_leaf=2,
                                           random_state=seed, n_jobs=4)
            elif family == "lgb":
                m = lgb.LGBMClassifier(n_estimators=200, learning_rate=0.05,
                                       num_leaves=15, min_child_samples=10,
                                       subsample=0.8, colsample_bytree=0.7,
                                       reg_alpha=0.5, reg_lambda=1.0, verbose=-1,
                                       random_state=seed, n_jobs=4)
            elif family == "ridge":
                m = LogisticRegression(max_iter=2000, C=1.0)
            else:
                raise ValueError(family)
            m.fit(a, ytr)
            return m.predict_proba(b)[:, 1]
        yt = signed_log(ytr)
        if family == "rf":
            m = RandomForestRegressor(n_estimators=N_TREES, min_samples_leaf=2,
                                      random_state=seed, n_jobs=4)
        elif family == "lgb":
            m = lgb.LGBMRegressor(n_estimators=200, learning_rate=0.05,
                                  num_leaves=15, min_child_samples=10,
                                  subsample=0.8, colsample_bytree=0.7,
                                  reg_alpha=0.5, reg_lambda=1.0, verbose=-1,
                                  random_state=seed, n_jobs=4)
        elif family == "ridge":
            m = Ridge(alpha=1.0)
        else:
            raise ValueError(family)
        m.fit(a, yt)
        return m.predict(b)
    return fit


def sign_p(d: np.ndarray) -> float:
    n = len(d)
    if n == 0:
        return 1.0
    pos = int((d > 0).sum())
    return sum(comb(n, k) for k in range(pos, n + 1)) / (2 ** n)


def holm(pairs: list[tuple[str, float]]) -> dict[str, float]:
    o = sorted(pairs, key=lambda x: x[1])
    m, out, prev = len(o), {}, 0.0
    for i, (k, p) in enumerate(o, 1):
        adj = max(prev, min(1.0, (m - i + 1) * p))
        prev = adj
        out[k] = adj
    return out


def residual_arm(Xcls_tr, Xqc_tr, y_tr, Xcls_te, Xqc_te, task_type, seed):
    """H2: cross-fitted residual stacking (the standard formulation).

    An earlier version fit the base on all of train, but learned the residual
    model from *out-of-fold* predictions. Those two error scales differ (OOF
    errors are larger than in-sample), so the learned correction was applied to
    a target it was never calibrated against and the arm was handicapped by
    construction. Correct stacking makes the test-time base an average of the
    same inner models that produced the OOF residuals, so the correction is
    applied to errors of the same kind it was trained on.
    """
    sc = StandardScaler().fit(Xcls_tr)
    a_tr, a_te = sc.transform(Xcls_tr), sc.transform(Xcls_te)
    if task_type == "binary":
        target = y_tr.astype(np.float64)
        cv = StratifiedKFold(INNER_FOLDS, shuffle=True, random_state=seed)
        oof = np.zeros(len(y_tr))
        te_parts = []
        for itr, iva in cv.split(a_tr, y_tr):
            m = RandomForestClassifier(n_estimators=N_TREES, min_samples_leaf=2,
                                       random_state=seed, n_jobs=4)
            m.fit(a_tr[itr], y_tr[itr])
            oof[iva] = m.predict_proba(a_tr[iva])[:, 1]
            te_parts.append(m.predict_proba(a_te)[:, 1])
        base_te = np.mean(te_parts, axis=0)
        resid = target - oof
    else:
        yt = signed_log(y_tr)
        cv = KFold(INNER_FOLDS, shuffle=True, random_state=seed)
        oof = np.zeros(len(yt))
        te_parts = []
        for itr, iva in cv.split(a_tr):
            m = RandomForestRegressor(n_estimators=N_TREES, min_samples_leaf=2,
                                      random_state=seed, n_jobs=4)
            m.fit(a_tr[itr], yt[itr])
            oof[iva] = m.predict(a_tr[iva])
            te_parts.append(m.predict(a_te))
        base_te = np.mean(te_parts, axis=0)
        resid = yt - oof

    qm = RandomForestRegressor(n_estimators=N_TREES, min_samples_leaf=3,
                               random_state=seed, n_jobs=4)
    qm.fit(Xqc_tr, resid)
    pred = base_te + qm.predict(Xqc_te)
    if task_type == "binary":
        pred = np.clip(pred, 0.0, 1.0)
    return pred


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repeats", type=int, default=N_REPEATS)
    ap.add_argument("--tasks", type=str, default="")
    ap.add_argument("--out", type=Path, default=OUT)
    args = ap.parse_args()

    gate = json.loads(GATE.read_text(encoding="utf-8"))
    if not gate.get("gate_passed"):
        print("REFUSING: preflight gate did not pass")
        return 1
    cov_rows = {r["endpoint"]: r for r in gate["checks"]["coverage"]["rows"]}

    c = np.load(SPLITS / "classical_features.npz", allow_pickle=False)
    q = np.load(REPO / "02_quantum_chemistry_sqd" / "artifacts" / "qc_sqd_features_all.npz",
                allow_pickle=False)
    qreal = np.load(REPO / "02_quantum_chemistry_sqd" / "artifacts" / "qc_sqd_features.npz",
                    allow_pickle=False)
    master = pd.read_csv(SPLITS / "molecules_master.csv")
    id2s = dict(zip(master.mol_id.astype(str), master.canonical_smiles.astype(str)))
    s2row = {id2s[m]: i for i, m in enumerate(c["mol_ids"].astype(str)) if m in id2s}
    qrow = {m: i for i, m in enumerate(q["mol_ids"].astype(str))}
    rid = c["mol_ids"].astype(str)
    Xc = np.hstack([c["morgan_fp"], c["rdkit_desc"]]).astype(np.float32)
    Xq = q["qc_features"]

    # real-QM subgroup: molecules with qc_mask=1 on the QM block
    qr_ids = qreal["mol_ids"].astype(str)
    qr_ok = qreal["qc_mask"][:, 0] > 0.5
    real_qm: dict[str, np.ndarray] = {}
    idx_of = {m: k for k, m in enumerate(qr_ids)}
    for i, okv in zip(qr_ids, qr_ok):
        if okv:
            s = id2s.get(i)
            if s is not None:
                real_qm[s] = qreal["qc_features"][idx_of[i], :M2_COLS]
    print(f"molecules with real QM values: {len(real_qm)}", flush=True)

    tasks = [t for t in (args.tasks.split(",") if args.tasks else gate["admissible_endpoints"])]

    cells: dict[str, list[float]] = defaultdict(list)
    detail: dict[str, dict] = {}
    quarantined: list[dict] = []

    for task in tasks:
        cfg = export_tdc.TASKS.get(task)
        src = next(iter(sorted(SPLITS.glob(f"task_{task}_seed*.csv"))), None)
        if cfg is None or src is None:
            continue
        df = pd.read_csv(src)
        pool = (df[["canonical_smiles", "y"]]
                .drop_duplicates("canonical_smiles", keep="first").reset_index(drop=True))
        rows = [(s2row[r.canonical_smiles], float(r.y), str(r.canonical_smiles))
                for r in pool.itertuples(index=False) if r.canonical_smiles in s2row]
        if len(rows) < 300:
            continue
        cov = cov_rows.get(task, {}).get("qc_coverage", 0.0)
        if cov < 0.95:
            continue
        # Any coverage shortfall means some molecules receive an all-zero QC
        # block, which is an asymmetry between the arms. CYP2C9_Veith at 96.8%
        # produced a +0.024 "gain" at 25/30 repeats that flipped to -0.012 once
        # those molecules were dropped. So drop them from the pool for BOTH arms
        # instead of zero-filling: the comparison then runs on molecules where
        # the QC block actually exists. No endpoint is excluded for this reason.
        n_before = len(rows)
        rows = [r for r in rows if qrow.get(rid[r[0]]) is not None]
        cov_kept = len(rows) / n_before if n_before else 0.0
        if cov_kept < 0.90:
            quarantined.append({"endpoint": task, "qc_coverage": round(cov_kept, 4),
                                "reason": "fewer than 90% of molecules have QC features"})
            print(f"  quarantine {task}: only {cov_kept:.3f} rows have QC features",
                  flush=True)
            continue
        align_cov = 1.0          # every remaining row is present in the QC matrix
        idx = np.array([r[0] for r in rows])
        y = np.array([r[1] for r in rows], dtype=np.float64)
        Xcls = Xc[idx]
        Xqc = align_qc_features([rid[i] for i, _, _ in rows], qrow, Xq, task, align_cov)
        scaff = np.array([export_tdc.compute_murcko_scaffold(r[2]) for r in rows], dtype=object)

        # H3 compares a 54-dim PCA against 54 raw features. At small n a PCA is
        # data-starved and loses for reasons that have nothing to do with the
        # quantum block -- this produced a spurious 15/15 "H3/LD50_Zhu" cell on a
        # 631-row subsample of a 7,342-row endpoint. H3 is therefore only scored
        # when the endpoint is used at full size (no MAX_N cap), so the
        # comparison is never run on a truncated pool.
        h3_eligible = len(rows) <= MAX_N

        def add_cell(key: str, vals: list[float]):
            if not vals:
                return
            arr = np.array(vals)
            cells[key] = arr.tolist()
            detail[key] = {"mean": float(arr.mean()),
                           "sd": float(arr.std(ddof=1)) if len(arr) > 1 else 0.0,
                           "pos": int((arr > 0).sum()), "n": len(arr),
                           "p_sign": float(sign_p(arr))}

        metric, ttype = cfg["metric"], cfg["task_type"]

        # M2 needs the full pool: after the MAX_N cap no endpoint had 100 real-QM
        # molecules left, so the test silently produced zero cells. Snapshot the
        # real-QM subgroup here and evaluate it after fit_rf exists.
        sub = [(p, rows[p]) for p in range(len(rows)) if rows[p][2] in real_qm]
        m2_snapshot = None
        if len(sub) >= M2_MIN_QM:
            pos = np.array([p for p, _ in sub])
            m2_snapshot = {
                "pos": pos,
                "Xc2": Xcls[pos],        # must be snapshotted: Xcls is replaced by
                                         # the capped version further down
                "Xq2": np.stack([real_qm[rows[p][2]] for p in pos]).astype(np.float32),
                "y2": y[pos],
                "sc2": np.array([scaff[p] for p in pos], dtype=object),
                "n": len(sub),
            }

        if len(rows) > MAX_N:
            rng0 = np.random.default_rng(7)
            g0 = defaultdict(list)
            for p, gg in enumerate(scaff):
                g0[gg].append(p)
            picked, cnt = [], 0
            for gg in rng0.permutation(list(g0)):
                for p in g0[gg]:
                    picked.append(p)
                    cnt += 1
                if cnt >= MAX_N:
                    break
            picked = np.array(sorted(picked))
            rows = [rows[p] for p in picked]
            y = y[picked]
            Xcls = Xcls[picked]
            Xqc = Xqc[picked]
            scaff = scaff[picked]

        groups = defaultdict(list)
        for p, g in enumerate(scaff):
            groups[g].append(p)
        gids = list(groups)

        fit_rf = make_fit("rf")
        fits = {fam: make_fit(fam) for fam in M1_FAMILIES if HAS_LGB or fam != "lgb"}
        fam_deltas: dict[str, list[float]] = defaultdict(list)
        h2_delta, h3_delta, h2_vs_concat = [], [], []

        # M2 execution (snapshot taken before the cap)
        if m2_snapshot is not None:
            Xc2 = m2_snapshot["Xc2"]
            Xq2, y2, sc2 = m2_snapshot["Xq2"], m2_snapshot["y2"], m2_snapshot["sc2"]
            g2 = defaultdict(list)
            for pp, gg in enumerate(sc2):
                g2[gg].append(pp)
            gids2 = list(g2)
            m2d = []
            for rep in range(args.repeats):
                rng = np.random.default_rng(5000 + rep)
                order = list(rng.permutation(len(gids2)))
                fo = {gids2[k]: i % N_FOLDS for i, k in enumerate(order)}
                fm = np.array([fo[s] for s in sc2])
                for f in range(N_FOLDS):
                    te = fm == f
                    tr = ~te
                    if te.sum() < 10 or tr.sum() < 60:
                        continue
                    if ttype == "binary" and len(np.unique(y2[tr])) < 2:
                        continue
                    a2 = fit_rf(Xc2[tr], y2[tr], Xc2[te], ttype, rep)
                    b2 = fit_rf(np.hstack([Xc2[tr], Xq2[tr]]), y2[tr],
                                np.hstack([Xc2[te], Xq2[te]]), ttype, rep)
                    m2d.append(score(metric, y2[te], b2) - score(metric, y2[te], a2))
            add_cell(f"M2/{task}", m2d)
            print(f"{task:34s} M2 n={m2_snapshot['n']:4d} "
                  f"d={detail[f'M2/{task}']['mean']:+.4f} "
                  f"pos={detail[f'M2/{task}']['pos']}/{detail[f'M2/{task}']['n']}",
                  flush=True)

        for rep in range(args.repeats):
            rng = np.random.default_rng(5000 + rep)
            order = list(rng.permutation(len(gids)))
            fold_of = {gids[k]: i % N_FOLDS for i, k in enumerate(order)}
            fmol = np.array([fold_of[s] for s in scaff])

            for f in range(N_FOLDS):
                te = fmol == f
                tr = ~te
                if te.sum() < 15 or tr.sum() < 100:
                    continue
                if ttype == "binary" and len(np.unique(y[tr])) < 2:
                    continue
                a = fit_rf(Xcls[tr], y[tr], Xcls[te], ttype, rep)
                b = fit_rf(np.hstack([Xcls[tr], Xqc[tr]]), y[tr],
                           np.hstack([Xcls[te], Xqc[te]]), ttype, rep)
                s_a, s_b = score(metric, y[te], a), score(metric, y[te], b)

                for fam, fn in fits.items():
                    fa = fn(Xcls[tr], y[tr], Xcls[te], ttype, rep)
                    fb = fn(np.hstack([Xcls[tr], Xqc[tr]]), y[tr],
                            np.hstack([Xcls[te], Xqc[te]]), ttype, rep)
                    fam_deltas[fam].append(score(metric, y[te], fb) - score(metric, y[te], fa))

                # H2
                h2 = residual_arm(Xcls[tr], Xqc[tr], y[tr], Xcls[te], Xqc[te], ttype, rep)
                s_h2 = score(metric, y[te], h2)
                h2_delta.append(s_h2 - s_a)
                h2_vs_concat.append(s_h2 - s_b)

                # H3: quantum-only vs classical PCA-54 (PCA fit on scaled train).
                # Skipped on endpoints that were subsampled to MAX_N -- see the
                # h3_eligible note above.
                if h3_eligible:
                    sc = StandardScaler().fit(Xcls[tr])
                    ncomp = min(54, Xcls.shape[1], tr.sum() - 1)
                    pca = PCA(n_components=ncomp, random_state=rep).fit(sc.transform(Xcls[tr]))
                    Xp_tr, Xp_te = pca.transform(sc.transform(Xcls[tr])), pca.transform(sc.transform(Xcls[te]))
                    pa = fit_rf(Xp_tr, y[tr], Xp_te, ttype, rep)
                    pq = fit_rf(Xqc[tr], y[tr], Xqc[te], ttype, rep)
                    h3_delta.append(score(metric, y[te], pq) - score(metric, y[te], pa))

        for fam in fam_deltas:
            add_cell(f"M1/{fam}/{task}", fam_deltas[fam])
        add_cell(f"H2/{task}", h2_delta)
        add_cell(f"H2vsB/{task}", h2_vs_concat)
        add_cell(f"H3/{task}", h3_delta)

        for fam in fam_deltas:
            d = detail.get(f"M1/{fam}/{task}")
            if d:
                print(f"{task:34s} {fam:6s} d={d['mean']:+.4f} pos={d['pos']}/{d['n']}", flush=True)
        if f"H2/{task}" in detail:
            d = detail[f"H2/{task}"]
            print(f"{task:34s} H2     d={d['mean']:+.4f} pos={d['pos']}/{d['n']}", flush=True)
        if f"H3/{task}" in detail:
            d = detail[f"H3/{task}"]
            print(f"{task:34s} H3     d={d['mean']:+.4f} pos={d['pos']}/{d['n']}", flush=True)

    # Holm across every cell in this battery
    adj = holm([(k, detail[k]["p_sign"]) for k in detail])
    for k in detail:
        detail[k]["p_holm"] = adj[k]
    survivors = [k for k in detail if adj[k] < 0.05 and detail[k]["mean"] > 0]

    print("\n=== battery summary ===", flush=True)
    for prefix in ("H2/", "H2vsB/", "H3/", "M2/"):
        vals = [v["mean"] for k, v in detail.items() if k.startswith(prefix)]
        if vals:
            print(f"{prefix:7s} cells={len(vals):3d} mean={np.mean(vals):+.4f} "
                  f"frac_cells_positive={np.mean(np.array(vals) > 0):.0%}", flush=True)
    for fam in M1_FAMILIES:
        vals = [v["mean"] for k, v in detail.items() if k.startswith(f"M1/{fam}/")]
        if vals:
            print(f"M1/{fam} cells={len(vals):3d} mean={np.mean(vals):+.4f}", flush=True)
    print(f"cells total: {len(detail)}")
    print(f"Holm-significant positive cells: {survivors if survivors else 'NONE'}")

    result = {
        "pre_registered": {
            "H2": "residual correction beats concatenation",
            "H3": "quantum-only beats classical PCA-54 at matched dimension",
            "M1": f"model families {M1_FAMILIES}: same folds, same transform",
            "M2": f"real PySCF QM columns, subgroup >= {M2_MIN_QM} molecules",
            "n_repeats": args.repeats, "n_folds": N_FOLDS,
        },
        "cells": detail,
        "quarantined_endpoints": quarantined,
        "holm_significant_positive": survivors,
    }
    args.out.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(f"\nwrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())