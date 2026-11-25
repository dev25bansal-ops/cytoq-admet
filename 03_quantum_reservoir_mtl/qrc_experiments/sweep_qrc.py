"""QRC variant sweep for CytoQ-ADMET (Track 3 diagnosis).

Question: are the QRC observables' neutral-to-harmful contribution in the
`classical_plus_qrc` ablation tier fixable by (1) per-task input-feature
selection, (2) reservoir hyperparameters, (3) observable subset, or
(4) input dimensionality -- or is it a fundamental limitation?

Protocol (identical to `multitask_head/evaluate_ablations.py`):
  * 6 canonical TDC tasks, scaffold splits per seed (default seeds 1..5)
  * per-seed classical LightGBM anchor, cached and reused across configs
  * each config builds a Track-3-only QRC block, trains the same
    `CytoQAnchoredMTL(tier="classical_plus_qrc")` head on it, and is scored
    against the anchor with the same paired held-out bootstrap (500 resamples,
    seeds 700 + task index).

Leakage safety: every encoder is fitted only on `strict_train` molecules
(train in >=1 task, never valid/test in any task -- the same rule as
`reservoirs/extract_qrc_features.py::_load_split_train_mask`), and only on
that molecule's own task labels for per-task selection.

Encoders are imported from `../reservoirs/` unchanged. The head is imported
from `../multitask_head/` unchanged.

Cost note: `FloquetQRCEncoder` in "density_matrix" mode stores full density
matrices per sample (N * 4**Q complex128), so Q >= 8 density-matrix runs are
refused here (2.6 GB at Q=8, N=2477). Q=8 uses "trajectories" (64 shots) or
"statevector" (p=0); Q<=6 uses exact density matrices.

Usage:
  python sweep_qrc.py --family floquet --seeds 1,2,3,4,5 --out results_floquet.json
  python sweep_qrc.py --family rydberg --seeds 1,2 --out results_rydberg.json
  python sweep_qrc.py --family both --out results.json
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import traceback
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

_HERE = Path(__file__).resolve().parent
_REPO = _HERE.parents[1]
_TEAM3 = _REPO / "03_quantum_reservoir_mtl"
if str(_TEAM3) not in sys.path:
    sys.path.insert(0, str(_TEAM3))

from multitask_head.cytoq_mtl import (  # noqa: E402
    CANONICAL_TASKS,
    TASK_INDEX,
    CytoQAnchoredMTL,
    MultiTrackBatch,
    _TrackPreprocessor,
    compute_task_metric,
)
from multitask_head.evaluate_ablations import (  # noqa: E402
    _align_array_by_mol_id,
    load_real_multitask_dataset,
    paired_bootstrap_comparison,
)
from reservoirs.floquet_qrc import FloquetQRCEncoder  # noqa: E402
from reservoirs.rydberg_qrc import RydbergQRCEncoder  # noqa: E402

DEFAULT_SPLITS_DIR = _REPO / "01_data_baselines" / "artifacts"
DEFAULT_QRC_NPZ = _TEAM3 / "artifacts" / "qrc_features.npz"
N_BOOTSTRAP = 500

# Selection rules for the encoder's top-K input features.
# "global_cyp2c9" reproduces the current artifact: extract_qrc_features.py fits
# the encoders with y = the first task CSV alphabetically (CYP2C9 seed1), i.e.
# one arbitrary task's labels drive feature selection for all 6 tasks.
SEL_GLOBAL = "global_cyp2c9"
SEL_VAR = "variance"
SEL_PER_TASK = "per_task"


def _flq(**kw) -> Dict[str, Any]:
    return dict(kw)


# Ordered by diagnostic priority; the sweep stops (recording what was skipped)
# if --max-seconds is exceeded after a config finishes.
FLOQUET_CONFIGS: List[Dict[str, Any]] = [
    dict(id="precomp_all", family="floquet", kind="precomputed",
         note="deck baseline: rydberg+floquet+MI from qrc_features.npz"),
    dict(id="flq_K8_global", family="floquet", kind="encode", selection=SEL_GLOBAL,
         params=_flq(n_qubits=8, simulation_mode="trajectories", n_shots=64),
         note="current encoder config (8q, g=.84 W=.50 L=3 p=.10), affordable traj proxy"),
    dict(id="flq_K8_p0", family="floquet", kind="encode", selection=SEL_GLOBAL,
         params=_flq(n_qubits=8, reset_prob=0.0, simulation_mode="statevector"),
         note="no dissipation"),
    dict(id="flq_K8_p30", family="floquet", kind="encode", selection=SEL_GLOBAL,
         params=_flq(n_qubits=8, reset_prob=0.30, simulation_mode="trajectories", n_shots=64),
         note="stronger reset"),
    dict(id="flq_K8_g100", family="floquet", kind="encode", selection=SEL_GLOBAL,
         params=_flq(n_qubits=8, g=1.00, simulation_mode="trajectories", n_shots=64),
         note="max transverse kick"),
    dict(id="flq_K8_W025", family="floquet", kind="encode", selection=SEL_GLOBAL,
         params=_flq(n_qubits=8, w_disorder=0.25, simulation_mode="trajectories", n_shots=64),
         note="weaker disorder"),
    dict(id="flq_K8_W075", family="floquet", kind="encode", selection=SEL_GLOBAL,
         params=_flq(n_qubits=8, w_disorder=0.75, simulation_mode="trajectories", n_shots=64),
         note="stronger disorder"),
    dict(id="flq_K8_L5", family="floquet", kind="encode", selection=SEL_GLOBAL,
         params=_flq(n_qubits=8, n_cycles=5, simulation_mode="trajectories", n_shots=64),
         note="longer Floquet drive"),
    dict(id="flq_K8_global_obsZ", family="floquet", kind="encode", selection=SEL_GLOBAL,
         params=_flq(n_qubits=8, simulation_mode="trajectories", n_shots=64),
         observables="Z", note="<Z_i> only (shares reservoir with flq_K8_global)"),
    dict(id="flq_K8_global_obsZZ", family="floquet", kind="encode", selection=SEL_GLOBAL,
         params=_flq(n_qubits=8, simulation_mode="trajectories", n_shots=64),
         observables="ZZ", note="<Z_i Z_j> only"),
    dict(id="flq_K8_global_obsCZZ", family="floquet", kind="encode", selection=SEL_GLOBAL,
         params=_flq(n_qubits=8, simulation_mode="trajectories", n_shots=64),
         observables="CZZ", note="connected correlations only"),
    dict(id="flq_K4_global", family="floquet", kind="encode", selection=SEL_GLOBAL,
         params=_flq(n_qubits=4), note="K=4 input features / qubits"),
    dict(id="flq_K6_global", family="floquet", kind="encode", selection=SEL_GLOBAL,
         params=_flq(n_qubits=6), note="K=6, density matrix; selection baseline for per-task"),
    dict(id="flq_K6_var", family="floquet", kind="encode", selection=SEL_VAR,
         params=_flq(n_qubits=6), note="K=6, unsupervised variance selection"),
    dict(id="flq_K6_pertask", family="floquet", kind="encode", selection=SEL_PER_TASK,
         params=_flq(n_qubits=6), note="K=6 per task, 6 reservoirs concatenated (216 dims)"),
    dict(id="flq_K12_global", family="floquet", kind="encode", selection=SEL_GLOBAL,
         params=_flq(n_qubits=12, reset_prob=0.0, simulation_mode="statevector"),
         note="K=12, statevector (p=0)"),
    dict(id="flq_K6_rand6", family="floquet", kind="encode", selection=SEL_GLOBAL,
         params=_flq(n_qubits=6), rand_ensemble=6,
         note="width control: 6 global-selection reservoirs with seeds 42..47, concatenated"),
    dict(id="flq_union6", family="floquet", kind="encode", selection=SEL_GLOBAL,
         params_union=[
             _flq(n_qubits=8, simulation_mode="trajectories", n_shots=64),
             _flq(n_qubits=8, g=1.00, simulation_mode="trajectories", n_shots=64),
             _flq(n_qubits=8, reset_prob=0.0, simulation_mode="statevector"),
             _flq(n_qubits=8, w_disorder=0.25, simulation_mode="trajectories", n_shots=64),
             _flq(n_qubits=8, n_cycles=5, simulation_mode="trajectories", n_shots=64),
             _flq(n_qubits=4),
         ],
         note="union of the 6 non-harmful Floquet configs, blocks concatenated (336 dims)"),
]

RYDBERG_CONFIGS: List[Dict[str, Any]] = [
    dict(id="ryd_default", family="rydberg", kind="encode", selection=SEL_GLOBAL,
         params=dict(n_qubits=10), note="deck config (T=4.3us, Delta=6.0)"),
    dict(id="ryd_T2_15", family="rydberg", kind="encode", selection=SEL_GLOBAL,
         params=dict(n_qubits=10, evolution_time_us=2.15), note="half evolution time"),
    dict(id="ryd_T8_6", family="rydberg", kind="encode", selection=SEL_GLOBAL,
         params=dict(n_qubits=10, evolution_time_us=8.6), note="double evolution time"),
    dict(id="ryd_D3", family="rydberg", kind="encode", selection=SEL_GLOBAL,
         params=dict(n_qubits=10, delta_global=3.0), note="weaker global detuning"),
    dict(id="ryd_D12", family="rydberg", kind="encode", selection=SEL_GLOBAL,
         params=dict(n_qubits=10, delta_global=12.0), note="stronger global detuning"),
]


# --------------------------------------------------------------------------
# Data / anchor
# --------------------------------------------------------------------------

def _strict_train_mask(splits: np.ndarray) -> np.ndarray:
    """Train in >=1 task and never valid/test in any task (extract_qrc_features rule)."""
    any_train = (splits == "train").any(axis=1)
    any_eval = np.isin(splits, ["valid", "test"]).any(axis=1)
    return any_train & ~any_eval


def _empty(n: int) -> np.ndarray:
    return np.zeros((n, 0), dtype=np.float32)


def make_batch(
    ds,
    ryd: Optional[np.ndarray] = None,
    flq: Optional[np.ndarray] = None,
    mi: Optional[np.ndarray] = None,
) -> MultiTrackBatch:
    n = ds.n_molecules
    return MultiTrackBatch(
        morgan_fp=ds.features.morgan_fp,
        rdkit_desc=ds.features.rdkit_desc,
        qc_features=_empty(n),
        qc_mask=_empty(n),
        qrc_rydberg=ryd if ryd is not None else _empty(n),
        qrc_floquet=flq if flq is not None else _empty(n),
        mi_hamiltonian=mi if mi is not None else _empty(n),
    )


def fit_anchor(ds, seed: int):
    """Fit the classical anchor tier and return (bundle pieces, held-out preds)."""
    splits = ds.splits_by_seed[seed]
    targets = ds.targets_by_seed[seed]
    base_batch = make_batch(ds)  # Track 1 only; anchor never touches QRC columns
    model = CytoQAnchoredMTL(tier="classical_anchor", seed=1000 + seed)
    model.fit(base_batch, targets, train_mask=(splits == "train"), valid_mask=(splits == "valid"))
    preds = model.predict(base_batch)
    preproc, anchor, oof = model.get_anchor_bundle()
    return (preproc, anchor, oof), preds


# --------------------------------------------------------------------------
# Encoder fitting / block construction
# --------------------------------------------------------------------------

def _ensure_memory_safe(encoder) -> None:
    if isinstance(encoder, FloquetQRCEncoder):
        mode = encoder._resolve_simulation_mode()
        if mode == "density_matrix" and encoder.n_qubits >= 8:
            raise MemoryError(
                "Refusing Floquet density_matrix at Q>=8 (N*4**Q complex128 state buffer). "
                "Use trajectories/statevector or Q<=6."
            )


def _fit_one_encoder(encoder_cls, params: Dict[str, Any], X, y, rows) -> Any:
    enc = encoder_cls(**params)
    _ensure_memory_safe(enc)
    X_rows = X[rows]
    y_rows = None if y is None else np.asarray(y[rows], dtype=np.float64)
    enc.fit(X_rows, y=y_rows)
    return enc


def build_floquet_block(cfg: Dict[str, Any], seed: int, X, targets, splits) -> np.ndarray:
    params = dict(cfg.get("params", {}))
    selection = cfg["selection"]
    rand_ensemble = int(cfg.get("rand_ensemble", 1))
    union_params = cfg.get("params_union")

    if selection == SEL_PER_TASK:
        blocks = []
        for t_idx, _spec in enumerate(CANONICAL_TASKS):
            rows = np.where((splits[:, t_idx] == "train") & np.isfinite(targets[:, t_idx]))[0]
            enc = _fit_one_encoder(FloquetQRCEncoder, params, X, targets[:, t_idx], rows)
            blocks.append(enc.transform(X))
        out = np.hstack(blocks)
    elif union_params:
        # Union ensemble: one reservoir per parameter set, all sharing the global
        # (CYP2C9) selection rule; blocks concatenated.
        blocks = []
        rows = np.where(_strict_train_mask(splits))[0]
        t_sel = TASK_INDEX["CYP2C9_Substrate_CarbonMangels"]
        for p in union_params:
            enc = _fit_one_encoder(FloquetQRCEncoder, p, X, targets[:, t_sel], rows)
            blocks.append(enc.transform(X))
        out = np.hstack(blocks)
    elif rand_ensemble > 1:
        blocks = []
        rows = np.where(_strict_train_mask(splits))[0]
        t_sel = TASK_INDEX["CYP2C9_Substrate_CarbonMangels"]
        for r in range(rand_ensemble):
            p = dict(params)
            p["random_state"] = 42 + r
            enc = _fit_one_encoder(FloquetQRCEncoder, p, X, targets[:, t_sel], rows)
            blocks.append(enc.transform(X))
        out = np.hstack(blocks)
    else:
        rows = np.where(_strict_train_mask(splits))[0]
        if selection == SEL_GLOBAL:
            t_sel = TASK_INDEX["CYP2C9_Substrate_CarbonMangels"]
            enc = _fit_one_encoder(FloquetQRCEncoder, params, X, targets[:, t_sel], rows)
        elif selection == SEL_VAR:
            enc = _fit_one_encoder(FloquetQRCEncoder, params, X, None, rows)
        else:
            raise ValueError(f"Unknown selection rule: {selection}")
        out = enc.transform(X)

    return out  # FULL observable set; observable subsetting happens once, on retrieval


def reservoir_id(cfg: Dict[str, Any]) -> str:
    """Cache id for the underlying reservoir (observable-subset configs share one)."""
    return cfg["id"].replace("_global_obs", "_global").replace("_obs", "")


def build_rydberg_block(cfg: Dict[str, Any], seed: int, X, targets, splits) -> np.ndarray:
    params = dict(cfg["params"])
    rows = np.where(_strict_train_mask(splits))[0]
    t_sel = TASK_INDEX["CYP2C9_Substrate_CarbonMangels"]
    enc = _fit_one_encoder(RydbergQRCEncoder, params, X, targets[:, t_sel], rows)
    return enc.transform(X)


def _subset_observables(block: np.ndarray, which: str, n_qubits: int) -> np.ndarray:
    """Floquet output layout: [Z_i (Q), Z_iZ_j (Q(Q-1)/2), C_ij (Q(Q-1)/2)]."""
    if which == "all":
        return block
    n_pairs = n_qubits * (n_qubits - 1) // 2
    slices = {
        "Z": slice(0, n_qubits),
        "ZZ": slice(n_qubits, n_qubits + n_pairs),
        "CZZ": slice(n_qubits + n_pairs, n_qubits + 2 * n_pairs),
    }
    return block[:, slices[which]]


def build_precomputed_blocks(ds) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    npz = np.load(DEFAULT_QRC_NPZ, allow_pickle=False)
    ids = npz["mol_ids"].astype(str)
    ryd, _ = _align_array_by_mol_id(ds.mol_ids, ids, npz["qrc_rydberg"])
    flq, _ = _align_array_by_mol_id(ds.mol_ids, ids, npz["qrc_floquet"])
    mi, _ = _align_array_by_mol_id(ds.mol_ids, ids, npz["mi_hamiltonian"])
    return ryd, flq, mi


# --------------------------------------------------------------------------
# Per-task signal probe (does the QRC block carry task-relevant information?)
# --------------------------------------------------------------------------

def signal_probe(block: np.ndarray, ds, seed: int, n_perm: int = 60) -> Dict[str, Any]:
    """Leakage-safe linear probe on a QRC block + label-permutation null.

    For each task: standardize on train, fit Ridge (regression) or LogisticRegression
    (binary) on strict-train rows, score the held-out test split with the canonical
    metric. The null permutes training labels (same model, same test rows).
    """
    from sklearn.linear_model import LogisticRegression, Ridge
    from sklearn.preprocessing import StandardScaler

    splits = ds.splits_by_seed[seed]
    targets = ds.targets_by_seed[seed]
    strict = _strict_train_mask(splits)
    rng = np.random.default_rng(10_000 + seed)
    out: Dict[str, Any] = {}

    for t_idx, spec in enumerate(CANONICAL_TASKS):
        tr = strict & np.isfinite(targets[:, t_idx])
        te = (splits[:, t_idx] == "test") & np.isfinite(targets[:, t_idx])
        if tr.sum() < 20 or te.sum() < 10:
            continue
        scaler = StandardScaler().fit(block[tr])
        Xtr, Xte = scaler.transform(block[tr]), scaler.transform(block[te])
        ytr, yte = targets[tr, t_idx].astype(np.float64), targets[te, t_idx]

        def _fit_score(y_fit):
            if spec.task_type == "binary":
                clf = LogisticRegression(C=1.0, max_iter=1000, random_state=seed)
                clf.fit(Xtr, (y_fit > 0.5).astype(int))
                return compute_task_metric(yte, clf.predict_proba(Xte)[:, 1], spec)
            reg = Ridge(alpha=1.0)
            reg.fit(Xtr, y_fit)
            return compute_task_metric(yte, reg.predict(Xte), spec)

        obs = _fit_score(ytr)
        null = np.array([_fit_score(rng.permutation(ytr)) for _ in range(n_perm)], dtype=np.float64)
        null = null[np.isfinite(null)]
        p = float((1 + np.sum(null >= obs)) / (1 + null.size)) if null.size else float("nan")
        out[spec.name] = {
            "probe_metric": float(obs),
            "null_mean": float(np.mean(null)) if null.size else None,
            "null_p95": float(np.percentile(null, 95)) if null.size else None,
            "perm_p_value": p,
            "n_train": int(tr.sum()),
            "n_test": int(te.sum()),
        }
    return out


# --------------------------------------------------------------------------
# Sweep driver
# --------------------------------------------------------------------------

def _config_to_json(cfg: Dict[str, Any]) -> Dict[str, Any]:
    return {k: (v if not isinstance(v, dict) else dict(v)) for k, v in cfg.items()}


def run_sweep(
    ds,
    configs: Sequence[Dict[str, Any]],
    X_all: np.ndarray,
    max_seconds: Optional[float] = None,
    probe: bool = True,
) -> Dict[str, Any]:
    seeds = list(ds.seeds)
    t_start = time.time()

    print(f"[anchor] fitting classical anchor for seeds {seeds}", flush=True)
    anchor_preds: Dict[int, np.ndarray] = {}
    anchor_bundles: Dict[int, Any] = {}
    anchor_scores: Dict[int, Dict[str, float]] = {}
    for seed in seeds:
        t0 = time.time()
        bundle, preds = fit_anchor(ds, seed)
        anchor_bundles[seed] = bundle
        anchor_preds[seed] = preds
        splits = ds.splits_by_seed[seed]
        targets = ds.targets_by_seed[seed]
        anchor_scores[seed] = {
            spec.name: float(compute_task_metric(
                targets[(splits == "test")[:, t] & np.isfinite(targets[:, t]), t],
                preds[(splits == "test")[:, t] & np.isfinite(targets[:, t]), t],
                spec,
            ))
            for t, spec in enumerate(CANONICAL_TASKS)
        }
        print(f"  seed {seed}: anchor fit {time.time() - t0:.1f}s", flush=True)

    precomp = build_precomputed_blocks(ds) if any(c["kind"] == "precomputed" for c in configs) else None

    results: Dict[str, Any] = {
        "meta": {
            "protocol": (
                "Track-3-only QRC block + unchanged CytoQAnchoredMTL(tier='classical_plus_qrc'); "
                "paired held-out bootstrap vs the per-seed classical LightGBM anchor, "
                "identical to evaluate_ablations.py (500 resamples, seed 700+task_idx)"
            ),
            "n_molecules": int(ds.n_molecules),
            "seeds": seeds,
            "tasks": [s.name for s in CANONICAL_TASKS],
            "n_bootstrap": N_BOOTSTRAP,
            "selection_rules": {
                SEL_GLOBAL: "y = CYP2C9 seed1 labels (reproduces extract_qrc_features.py behavior)",
                SEL_VAR: "unsupervised variance top-K",
                SEL_PER_TASK: "separate encoder per task on that task's train labels; blocks concatenated",
            },
            "encoders": "imported unchanged from ../reservoirs/",
        },
        "anchor": {
            "per_seed_scores": {str(s): anchor_scores[s] for s in seeds},
            "per_task_mean": {
                spec.name: float(np.nanmean([anchor_scores[s][spec.name] for s in seeds]))
                for spec in CANONICAL_TASKS
            },
        },
        "configs": {},
        "skipped": [],
        "signal_probe": {},
    }

    block_cache: Dict[Tuple, np.ndarray] = {}
    probed_ids: set = set()

    for cfg in configs:
        if max_seconds is not None and (time.time() - t_start) > max_seconds:
            results["skipped"].append(cfg["id"])
            print(f"[skip] {cfg['id']} (time budget reached)", flush=True)
            continue

        cid = cfg["id"]
        print(f"[config] {cid}", flush=True)
        per_seed_preds: Dict[int, np.ndarray] = {}
        per_seed_scores: Dict[int, Dict[str, float]] = {}
        encode_s: List[float] = []
        head_s: List[float] = []
        dims: Optional[Dict[str, int]] = None
        error: Optional[str] = None

        try:
            for seed in seeds:
                splits = ds.splits_by_seed[seed]
                targets = ds.targets_by_seed[seed]

                t0 = time.time()
                # Cache key is the underlying reservoir id: observable-subset configs share
                # the full block and subset once on retrieval (build_* returns FULL blocks).
                cache_key = (reservoir_id(cfg), seed)
                _obs = cfg.get("observables")
                if cfg["kind"] == "precomputed":
                    ryd, flq, mi = precomp
                elif cfg["family"] == "floquet":
                    if cache_key in block_cache:
                        flq = block_cache[cache_key]
                    else:
                        flq = build_floquet_block(cfg, seed, X_all, targets, splits)
                        block_cache[cache_key] = flq
                    if _obs:
                        flq = _subset_observables(flq, _obs, n_qubits=cfg["params"]["n_qubits"])
                    ryd, mi = None, None
                else:
                    if cache_key in block_cache:
                        ryd = block_cache[cache_key]
                    else:
                        ryd = build_rydberg_block(cfg, seed, X_all, targets, splits)
                        block_cache[cache_key] = ryd
                    if _obs:
                        ryd = _subset_observables(ryd, _obs, n_qubits=cfg["params"]["n_qubits"])
                    flq, mi = None, None
                encode_s.append(time.time() - t0)

                batch = make_batch(ds, ryd=ryd, flq=flq, mi=mi)
                dims = batch.feature_dims()

                if probe and cfg["id"] in ("flq_K8_global", "ryd_default") and cfg["id"] not in probed_ids:
                    prob_block = flq if cfg["family"] == "floquet" else ryd
                    assert prob_block is not None
                    results["signal_probe"].setdefault(cid, {})[str(seed)] = signal_probe(prob_block, ds, seed)
                    probed_ids.add(cfg["id"])

                train_idx = np.where((splits == "train").sum(axis=1) > 0)[0]
                preproc = _TrackPreprocessor().fit(batch, fit_indices=train_idx)
                model = CytoQAnchoredMTL(tier="classical_plus_qrc", seed=1000 + seed)

                t0 = time.time()
                _, anchor_obj, oof = anchor_bundles[seed]
                model.fit(
                    batch,
                    targets,
                    train_mask=(splits == "train"),
                    valid_mask=(splits == "valid"),
                    precomputed_anchor=(preproc, anchor_obj, oof),
                )
                head_s.append(time.time() - t0)

                preds = model.predict(batch)
                per_seed_preds[seed] = preds
                test_scores: Dict[str, float] = {}
                for t, spec in enumerate(CANONICAL_TASKS):
                    m = (splits == "test")[:, t] & np.isfinite(targets[:, t])
                    test_scores[spec.name] = float(compute_task_metric(targets[m, t], preds[m, t], spec))
                per_seed_scores[seed] = test_scores
                print(
                    f"  seed {seed}: enc {encode_s[-1]:.1f}s head {head_s[-1]:.1f}s "
                    f"epochs {model.training_history.get('epochs_trained')}",
                    flush=True,
                )

            boot: Dict[str, Any] = {}
            for t, spec in enumerate(CANONICAL_TASKS):
                y_all, p_base, p_cand = [], [], []
                for s in seeds:
                    m = (ds.splits_by_seed[s] == "test")[:, t] & np.isfinite(ds.targets_by_seed[s][:, t])
                    y_all.append(ds.targets_by_seed[s][m, t])
                    p_base.append(anchor_preds[s][m, t])
                    p_cand.append(per_seed_preds[s][m, t])
                y_all = np.concatenate(y_all)
                p_base = np.concatenate(p_base)
                p_cand = np.concatenate(p_cand)
                stat = paired_bootstrap_comparison(
                    y_true=y_all, pred_base=p_base, pred_cand=p_cand,
                    task_spec=spec, n_bootstrap=N_BOOTSTRAP, seed=700 + TASK_INDEX[spec.name],
                )
                seed_deltas = [
                    per_seed_scores[s][spec.name] - anchor_scores[s][spec.name] for s in seeds
                ]
                stat["seed_mean_delta"] = float(np.mean(seed_deltas))
                stat["per_seed_delta"] = {str(s): float(d) for s, d in zip(seeds, seed_deltas)}
                stat["per_seed_scores"] = {str(s): float(per_seed_scores[s][spec.name]) for s in seeds}
                stat["anchor_per_seed"] = {str(s): float(anchor_scores[s][spec.name]) for s in seeds}
                boot[spec.name] = stat

            deltas = [boot[s.name]["delta_mean"] for s in CANONICAL_TASKS]
            results["configs"][cid] = {
                "config": _config_to_json(cfg),
                "block_dims": dims,
                "encode_seconds_per_seed": float(np.mean(encode_s)),
                "head_seconds_per_seed": float(np.mean(head_s)),
                "macro_delta": float(np.mean(deltas)),
                "per_task": boot,
                "helped_tasks": [s.name for s in CANONICAL_TASKS
                                 if boot[s.name]["ci_95_low"] > 0.0],
                "harmed_tasks": [s.name for s in CANONICAL_TASKS
                                 if boot[s.name]["ci_95_high"] < 0.0],
            }
            print(
                f"  -> macro delta {np.mean(deltas):+.4f}; helped "
                f"{results['configs'][cid]['helped_tasks']}; harmed "
                f"{results['configs'][cid]['harmed_tasks']}",
                flush=True,
            )
        except Exception:
            error = traceback.format_exc()
            results["configs"][cid] = {"config": _config_to_json(cfg), "error": error}
            print(f"  [ERROR] {cid}:\n{error}", flush=True)

    results["meta"]["wall_time_s"] = float(time.time() - t_start)
    return results


def _parse_seeds(s: str) -> Tuple[int, ...]:
    return tuple(int(x) for x in s.split(",") if x.strip())


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="QRC variant sweep for CytoQ-ADMET Track 3.")
    ap.add_argument("--splits-dir", type=Path, default=DEFAULT_SPLITS_DIR)
    ap.add_argument("--family", choices=("floquet", "rydberg", "both"), default="both")
    ap.add_argument("--seeds", type=_parse_seeds, default=(1, 2, 3, 4, 5))
    ap.add_argument("--configs", type=str, default=None, help="Comma-separated config ids to run.")
    ap.add_argument("--max-seconds", type=float, default=None)
    ap.add_argument("--no-probe", action="store_true")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args(argv)

    splits_dir = Path(args.splits_dir)
    if not splits_dir.is_dir():
        raise SystemExit(f"splits dir not found: {splits_dir}")
    repo_root = splits_dir.parent.parent

    configs: List[Dict[str, Any]] = []
    if args.family in ("floquet", "both"):
        configs.extend(FLOQUET_CONFIGS)
    if args.family in ("rydberg", "both"):
        configs.extend(RYDBERG_CONFIGS)
    if args.configs:
        wanted = {c.strip() for c in args.configs.split(",")}
        unknown = wanted - {c["id"] for c in configs}
        if unknown:
            raise SystemExit(f"unknown config ids for family {args.family}: {sorted(unknown)}")
        configs = [c for c in configs if c["id"] in wanted]

    print(f"[load] splits from {splits_dir}, repo_root {repo_root}, seeds {args.seeds}", flush=True)
    ds = load_real_multitask_dataset(repo_root=repo_root, seeds=args.seeds, splits_dir=splits_dir)
    classical = np.load(repo_root / "01_data_baselines" / "artifacts" / "classical_features.npz", allow_pickle=False)
    X_all = np.hstack([classical["morgan_fp"], classical["rdkit_desc"]]).astype(np.float64)
    print(f"[load] X {X_all.shape}, {ds.n_molecules} molecules", flush=True)

    results = run_sweep(
        ds, configs, X_all,
        max_seconds=args.max_seconds,
        probe=not args.no_probe,
    )
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"[done] wrote {out} in {results['meta']['wall_time_s']:.1f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())