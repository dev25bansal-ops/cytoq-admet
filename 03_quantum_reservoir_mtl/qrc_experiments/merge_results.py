"""Merge per-family sweep outputs into the single canonical results.json.

Inputs (written by sweep_qrc.py):
  results_floquet.json   -- Floquet family, all configs except observable subsets
  results_obs_fix.json   -- Floquet observable-subset configs (corrected cache key)
  results_rydberg.json   -- Rydberg family
  results_union.json     -- flq_union6 union-ensemble config

Output: results.json, with configs deduplicated by id (obs_fix wins over floquet
for the three observable-subset ids) and a `best` summary block.
"""

from __future__ import annotations

import json
from pathlib import Path

HERE = Path(__file__).resolve().parent

TASK_ORDER = [
    "CYP3A4_Substrate_CarbonMangels",
    "CYP2C9_Substrate_CarbonMangels",
    "CYP2D6_Substrate_CarbonMangels",
    "Half_Life_Obach",
    "Clearance_Hepatocyte_AZ",
    "Clearance_Microsome_AZ",
]


def main() -> None:
    merged: dict = {
        "meta": {},
        "anchor": None,
        "configs": {},
        "skipped": [],
        "signal_probe": {},
    }
    sources = [
        "results_floquet.json",
        "results_obs_fix.json",
        "results_rydberg.json",
        "results_union.json",
    ]
    for name in sources:
        p = HERE / name
        if not p.is_file():
            print(f"[warn] missing {p.name}; continuing without it")
            continue
        r = json.loads(p.read_text(encoding="utf-8"))
        merged["meta"].setdefault("sources", []).append(name)
        if merged["anchor"] is None:
            merged["anchor"] = r["anchor"]
        for cid, c in r["configs"].items():
            merged["configs"][cid] = c  # later source wins for duplicate ids
        merged["skipped"].extend(r.get("skipped", []))
        for cid, pv in r.get("signal_probe", {}).items():
            merged["signal_probe"].setdefault(cid, {}).update(pv)

    # Best config per task across all configs (by delta_mean), and best macro.
    per_task_best: dict = {}
    for task in TASK_ORDER:
        cand = [
            (c["per_task"][task]["delta_mean"], cid, c["per_task"][task])
            for cid, c in merged["configs"].items()
            if "error" not in c and task in c["per_task"]
        ]
        if not cand:
            continue
        cand.sort(key=lambda x: -x[0])
        d, cid, stat = cand[0]
        per_task_best[task] = {
            "config_id": cid,
            "delta_mean": d,
            "ci_95_low": stat["ci_95_low"],
            "ci_95_high": stat["ci_95_high"],
            "p_value": stat["p_value"],
            "ci_excludes_zero": bool(stat["ci_95_low"] > 0 or stat["ci_95_high"] < 0),
        }

    macro_cand = [
        (c["macro_delta"], cid)
        for cid, c in merged["configs"].items()
        if "error" not in c
    ]
    macro_cand.sort(key=lambda x: -x[0])

    helped = {
        cid: c["helped_tasks"]
        for cid, c in merged["configs"].items()
        if "error" not in c and c["helped_tasks"]
    }
    harmed = {
        cid: c["harmed_tasks"]
        for cid, c in merged["configs"].items()
        if "error" not in c and c["harmed_tasks"]
    }

    merged["best"] = {
        "macro_ranking": [{"config_id": cid, "macro_delta": d} for d, cid in macro_cand],
        "per_task_best": per_task_best,
        "configs_with_helped_tasks": helped,
        "configs_with_harmed_tasks": harmed,
    }
    merged["meta"]["tasks"] = TASK_ORDER
    merged["meta"]["n_configs"] = len(merged["configs"])

    out = HERE / "results.json"
    out.write_text(json.dumps(merged, indent=2), encoding="utf-8")
    print(f"wrote {out}: {len(merged['configs'])} configs, {len(merged['skipped'])} skipped")


if __name__ == "__main__":
    main()