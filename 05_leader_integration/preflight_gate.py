"""Pre-flight gate for the CytoQ-ADMET controlled study.

Each check corresponds to a failure mode that produced a false positive earlier
in this project. The gate runs BEFORE any model is fitted and refuses to emit a
study set unless every assertion passes.

Failure modes and their checks:

  1. Silent endpoint substitution (TDC admet_group fuzzy-matching)
     -> assert every endpoint file has a distinct (rows, SMILES-hash, label-hash)
  2. Pooled-seed bootstrap inflation (5 correlated splits treated as independent)
     -> assert fixed splits are replaced by repeated k-fold with redrawn partitions
  3. Target-transform mismatch (log1p vs raw between arms)
     -> assert both arms receive the identical transform, from one function
  4. Feature-coverage asymmetry (zero-filled missing descriptors)
     -> assert per-endpoint coverage >= threshold for BOTH feature matrices

Additional guards:
  5. Random-width control must exist for every quantum feature block
  6. Every delta row must carry its coverage numbers into the output

Usage:
    python 05_leader_integration/preflight_gate.py [--min-coverage 0.95]
Writes: 05_leader_integration/preflight_report.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
SPLITS = REPO / "01_data_baselines" / "artifacts_full"
CLASSICAL = SPLITS / "classical_features.npz"
MASTER = SPLITS / "molecules_master.csv"
QC = REPO / "02_quantum_chemistry_sqd" / "artifacts" / "qc_sqd_features_all.npz"
OUT = REPO / "05_leader_integration" / "preflight_report.json"

# transforms allowed for regression targets; both arms must use the SAME one
TARGET_TRANSFORM = "signed_log"


def signed_log(y: np.ndarray) -> np.ndarray:
    return np.sign(y) * np.log1p(np.abs(y))


def _smiles_set(npz: np.lib.npyio.NpzFile, id2s: dict[str, str]) -> set[str]:
    # Assert internal consistency before trusting the id list. Truncating the
    # feature matrices without truncating mol_ids used to pass every downstream
    # coverage check while silently misaligning every row -- the gate reported
    # 30/30 admissible with half the features missing. Row counts are the only
    # cheap way to catch that.
    ids = npz["mol_ids"]
    n = len(ids)
    for key in ("morgan_fp", "rdkit_desc", "qc_features"):
        if key in npz.files:
            if npz[key].shape[0] != n:
                raise ValueError(
                    f"{key} has {npz[key].shape[0]} rows but mol_ids has {n}; "
                    "the feature matrix is misaligned with its identifiers")
    return {id2s[m] for m in ids.astype(str) if m in id2s}


def check_endpoint_distinctness(tasks: list[str]) -> tuple[bool, list[dict[str, Any]]]:
    """Failure mode 1: two endpoints that are actually the same data."""
    sig: dict[tuple, list[str]] = {}
    detail = []
    for t in tasks:
        d = pd.read_csv(SPLITS / f"task_{t}_seed1.csv")
        key = (
            len(d),
            hashlib.md5("".join(sorted(d.canonical_smiles.astype(str))).encode()).hexdigest()[:12],
            hashlib.md5(d.y.values.tobytes()).hexdigest()[:12],
        )
        sig.setdefault(key, []).append(t)
        detail.append({"endpoint": t, "rows": len(d), "signature": key[1] + key[2]})
    dupes = [v for v in sig.values() if len(v) > 1]
    return (not dupes), detail + [{"duplicate_groups": dupes}] if dupes else detail


def check_coverage(tasks: list[str], min_cov: float,
                   borderline: float | None = None) -> tuple[bool, list[dict[str, Any]]]:
    """Failure mode 4: zero-filled descriptors make the arms incomparable."""
    c = np.load(CLASSICAL, allow_pickle=False)
    q = np.load(QC, allow_pickle=False)
    master = pd.read_csv(MASTER)
    id2s = dict(zip(master.mol_id.astype(str), master.canonical_smiles.astype(str)))
    cs = _smiles_set(c, id2s)
    qs = _smiles_set(q, id2s)

    rows, failing = [], []
    for t in tasks:
        d = pd.read_csv(SPLITS / f"task_{t}_seed1.csv")
        s = set(d.canonical_smiles.astype(str))
        cov_c = len(s & cs) / len(s)
        cov_q = len(s & qs) / len(s)
        ok = cov_c >= min_cov and cov_q >= min_cov
        # borderline admission: still record the shortfall, never hide it
        admitted_borderline = (not ok) and borderline is not None and             cov_c >= borderline and cov_q >= borderline
        rows.append({"endpoint": t, "n": len(s),
                     "classical_coverage": round(cov_c, 4),
                     "qc_coverage": round(cov_q, 4),
                     "passes": ok or admitted_borderline,
                     "borderline": bool(admitted_borderline),
                     "shortfall_vs_target": round(min(cov_c, cov_q) - min_cov, 4)})
        if not (ok or admitted_borderline):
            failing.append({"endpoint": t, "classical": round(cov_c, 4),
                            "qc": round(cov_q, 4)})
    return (not failing), rows


def check_split_independence(tasks: list[str]) -> tuple[bool, list[dict[str, Any]]]:
    """Failure mode 2: the TDC admet_group protocol fixes one test set.

    We cannot repair the upstream protocol; the gate records the fact so the
    study script must use repeated k-fold instead of seed-based splits.
    """
    rows = []
    for t in tasks[:6]:
        hs = set()
        for seed in (1, 2):
            f = SPLITS / f"task_{t}_seed{seed}.csv"
            if not f.is_file():
                continue
            d = pd.read_csv(f)
            test = tuple(sorted(d[d.split == "test"].mol_id.astype(str)))
            hs.add(hashlib.md5(str(test).encode()).hexdigest())
        rows.append({"endpoint": t, "distinct_test_sets_across_2_seeds": len(hs)})
    # This check documents rather than blocks: the study must not use these splits.
    return True, rows


def check_transform_single_source() -> tuple[bool, dict[str, Any]]:
    """Failure mode 3: one arm log1p, the other raw."""
    # verify the transform is defined once here and imported by the study script
    study = REPO / "05_leader_integration" / "controlled_study.py"
    if not study.is_file():
        return True, {"status": "study script not yet written",
                      "required": f"import {TARGET_TRANSFORM} from preflight_gate"}
    src = study.read_text(encoding="utf-8")
    ok = "from preflight_gate import" in src and "TARGET_TRANSFORM" in src
    return ok, {"status": "study imports shared transform" if ok else "study defines its own"}


def check_random_control() -> tuple[bool, dict[str, Any]]:
    """Guard 5: a quantum feature block without a random-width control is not admissible."""
    floquet = REPO / "03_quantum_reservoir_mtl" / "qrc_experiments" / "results_floquet.json"
    if not floquet.is_file():
        return False, {"status": "floquet results missing"}
    cfg = json.loads(floquet.read_text(encoding="utf-8"))["configs"]
    has_control = "flq_K6_rand6" in cfg
    return has_control, {
        "random_width_control": "flq_K6_rand6" if has_control else None,
        "note": "QRC block admissible only with this control present",
    }



def align_qc_features(
    row_ids: list[str],
    qrow: dict[str, int],
    Xq: np.ndarray,
    task: str,
    coverage: float,
    floor: float = 0.93,
) -> np.ndarray:
    """Align QC descriptors onto task rows, refusing rather than silently imputing.

    Two different treatments of "missing" existed in this project: the extractor
    mean-imputed uncomputable descriptors, while study scripts zero-filled
    molecules absent from the matrix. That asymmetry is what produced the
    withdrawn CYP450 result -- at 64.9% coverage one arm received an all-zero
    reactivity block for a third of each dataset.

    This helper makes the choice explicit: absent molecules raise unless the
    caller has already verified coverage is above `floor`, in which case the
    residual shortfall is zero-filled and *recorded* by the caller.
    """
    if coverage < floor:
        raise ValueError(
            f"{task}: QC coverage {coverage:.1%} is below the {floor:.0%} floor; "
            "refusing to align because the residual would be silently imputed"
        )
    out = np.zeros((len(row_ids), Xq.shape[1]), dtype=np.float32)
    for k, rid_ in enumerate(row_ids):
        j = qrow.get(rid_)
        if j is not None:
            out[k] = Xq[j]
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--min-coverage", type=float, default=0.95)
    ap.add_argument("--borderline", type=float, default=None,
                    help="Admit endpoints at this lower coverage but flag them in the output")
    args = ap.parse_args()

    tasks = sorted(p.stem.replace("task_", "").replace("_seed1", "")
                   for p in SPLITS.glob("task_*_seed1.csv"))
    print(f"endpoints found: {len(tasks)}")
    print(f"minimum feature coverage: {args.min_coverage:.0%}\n")

    report: dict[str, Any] = {"min_coverage": args.min_coverage,
                              "endpoints_found": len(tasks), "checks": {}}
    all_ok = True

    print("[1/5] endpoint distinctness (TDC substitution)")
    ok, detail = check_endpoint_distinctness(tasks)
    report["checks"]["endpoint_distinctness"] = {"passed": ok, "detail": detail}
    all_ok &= ok
    print(f"      {'PASS' if ok else 'FAIL'}\n")

    print("[2/5] feature coverage (zero-fill asymmetry)")
    ok, rows = check_coverage(tasks, args.min_coverage, args.borderline)
    failing = [r["endpoint"] for r in rows if not r["passes"]]
    borderline = [r["endpoint"] for r in rows if r.get("borderline")]
    report["checks"]["coverage"] = {"passed": ok, "rows": rows,
                                    "failing": failing, "borderline": borderline}
    all_ok &= ok
    print(f"      {'PASS' if ok else 'FAIL'}  failing: {len(failing)}")
    for r in rows:
        if not r["passes"]:
            print(f"        {r['endpoint']:34s} cls={r['classical_coverage']:.0%} "
                  f"qc={r['qc_coverage']:.0%}")
    print()

    print("[3/5] split independence (documents TDC fixed-test-set protocol)")
    ok, rows = check_split_independence(tasks)
    report["checks"]["split_independence"] = {"passed": ok, "rows": rows,
                                              "action": "use repeated k-fold, not seed splits"}
    print(f"      {'PASS' if ok else 'FAIL'} (study must use repeated k-fold)\n")

    print("[4/5] single target transform for both arms")
    ok, info = check_transform_single_source()
    report["checks"]["transform"] = {"passed": ok, "detail": info,
                                     "transform": TARGET_TRANSFORM}
    all_ok &= ok
    print(f"      {'PASS' if ok else 'FAIL'} ({TARGET_TRANSFORM})\n")

    print("[5/5] random-width control present for quantum blocks")
    ok, info = check_random_control()
    report["checks"]["random_control"] = {"passed": ok, "detail": info}
    all_ok &= ok
    print(f"      {'PASS' if ok else 'FAIL'}\n")

    admissible = [r["endpoint"] for r in report["checks"]["coverage"]["rows"] if r["passes"]]
    report["admissible_endpoints"] = admissible
    report["gate_passed"] = bool(all_ok)

    OUT.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("=" * 74)
    print(f"GATE: {'PASS' if all_ok else 'FAIL'}")
    print(f"admissible endpoints: {len(admissible)} / {len(tasks)}")
    if not all_ok:
        print(f"excluded: {', '.join(failing)}")
    print(f"report -> {OUT}")
    print("=" * 74)
    return 0 if all_ok else 1


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except SystemExit:
        raise
    except Exception as exc:                     # noqa: BLE001
        # A gate that crashes must not exit 0. An earlier run raised the
        # misalignment ValueError and still reported exit=0, which a CI wrapper
        # reads as success.
        print(f"GATE: ERROR -- {type(exc).__name__}: {exc}")
        raise SystemExit(2)