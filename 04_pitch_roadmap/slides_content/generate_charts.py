"""Generate publication-quality CytoQ-ADMET charts from Team 1 & Team 3 JSON artifacts.

Supports ``--mock-preview`` for watermarked synthetic preview generation before
live Team 1 / Team 3 JSON files exist, and flexible JSON parsing for live runs.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

# ---------------------------------------------------------------------------
# Paths & Canonical Schema (SHARED_CONTRACT.md)
# ---------------------------------------------------------------------------

# Repo-relative defaults; see the note in extract_qc_features.py on why absolute paths
# were removed.
_REPO = Path(__file__).resolve().parents[2]
DEFAULT_BASELINES_JSON = (_REPO / "01_data_baselines" / "artifacts" /
                          "classical_baselines.json")
DEFAULT_ABLATION_JSON = (_REPO / "03_quantum_reservoir_mtl" / "artifacts" /
                         "ablation_results.json")
DEFAULT_OUT_DIR = _REPO / "04_pitch_roadmap" / "slides_content" / "charts"

MOCK_WATERMARK = "MOCK PREVIEW — Replace with live Team 1/3 JSON"

TASKS: list[dict[str, Any]] = [
    {
        "key": "CYP3A4_Substrate_CarbonMangels",
        "short": "CYP3A4 Substrate",
        "cluster": "CYP",
        "metric": "auroc",
        "metric_label": "AUROC",
        "tdc_sota": 0.667,
        "sota_label": "TDC SOTA: CFA (0.667)",
    },
    {
        "key": "CYP2C9_Substrate_CarbonMangels",
        "short": "CYP2C9 Substrate",
        "cluster": "CYP",
        "metric": "auprc",
        "metric_label": "AUPRC",
        "tdc_sota": 0.474,
        "sota_label": "TDC SOTA: MiniMol (0.474)",
    },
    {
        "key": "CYP2D6_Substrate_CarbonMangels",
        "short": "CYP2D6 Substrate",
        "cluster": "CYP",
        "metric": "auprc",
        "metric_label": "AUPRC",
        "tdc_sota": None,
        "sota_label": None,
    },
    {
        "key": "Half_Life_Obach",
        "short": "Half-Life (Obach)",
        "cluster": "PK",
        "metric": "spearman",
        "metric_label": "Spearman ρ",
        "tdc_sota": 0.576,
        "sota_label": "TDC SOTA: CFA (0.576)",
    },
    {
        "key": "Clearance_Hepatocyte_AZ",
        "short": "Clearance Hepatocyte",
        "cluster": "PK",
        "metric": "spearman",
        "metric_label": "Spearman ρ",
        "tdc_sota": 0.536,
        "sota_label": "TDC SOTA: CFA (0.536)",
    },
    {
        "key": "Clearance_Microsome_AZ",
        "short": "Clearance Microsome",
        "cluster": "PK",
        "metric": "spearman",
        "metric_label": "Spearman ρ",
        "tdc_sota": None,
        "sota_label": None,
    },
]

TRAIN_FRACTIONS = [0.25, 0.50, 0.75, 1.00]

# Validated CVD-safe light palette (dataviz/references/palette.md)
PALETTE = {
    "surface": "#fcfcfb",
    "ink_primary": "#0b0b0b",
    "ink_secondary": "#52514e",
    "ink_muted": "#898781",
    "grid": "#e1e0d9",
    "axis": "#c3c2b7",
    "blue": "#2a78d6",
    "orange": "#eb6834",
    "aqua": "#1baf7a",
    "yellow": "#eda100",
    "magenta": "#e87ba4",
    "green": "#008300",
    "violet": "#6250d6",
    "red": "#e34948",
}

SERIES_COLORS = [
    PALETTE["orange"],   # Classical Anchor / Ablation 1
    PALETTE["yellow"],   # Ablation 2
    PALETTE["aqua"],     # Ablation 3
    PALETTE["violet"],   # Ablation 4
    PALETTE["blue"],     # Ablation 5 (Full CytoQ-ADMET)
    PALETTE["green"],    # Extra
]


@dataclass
class Score:
    mean: float
    std: float = 0.0


@dataclass
class ChartData:
    # task_key -> Score for best classical anchor
    classical_anchor: dict[str, Score] = field(default_factory=dict)
    # task_key -> {ablation_label -> Score}
    ablations: dict[str, dict[str, Score]] = field(default_factory=dict)
    # ordered list of ablation names
    ablation_order: list[str] = field(default_factory=list)
    # task_key -> {fraction_float -> Score}
    low_data_classical: dict[str, dict[float, Score]] = field(default_factory=dict)
    low_data_quantum: dict[str, dict[float, Score]] = field(default_factory=dict)
    # cluster_name ("CYP Substrates", "PK Clearance & Half-Life") -> {group_name -> pct}
    shap_groups: dict[str, dict[str, float]] = field(default_factory=dict)
    # list of (descriptor_name, group_tag, mean_abs_shap)
    shap_top_descriptors: list[tuple[str, str, float]] = field(default_factory=list)
    is_mock: bool = False


# ---------------------------------------------------------------------------
# Flexible JSON Parsing
# ---------------------------------------------------------------------------

def _parse_score(val: Any) -> Score | None:
    """Coerce dict, list/tuple, or scalar into a Score(mean, std)."""
    if val is None:
        return None
    if isinstance(val, (int, float)) and not isinstance(val, bool):
        if math.isnan(float(val)):
            return None
        return Score(float(val), 0.0)
    if isinstance(val, (list, tuple)) and len(val) >= 1:
        mean = float(val[0])
        std = float(val[1]) if len(val) > 1 and val[1] is not None else 0.0
        return Score(mean, std)
    if isinstance(val, dict):
        for m_key in ("mean", "mean_score", "test_mean", "score", "value", "metric_mean"):
            if m_key in val and val[m_key] is not None:
                mean = float(val[m_key])
                std = 0.0
                for s_key in ("std", "std_score", "test_std", "sd", "metric_std"):
                    if s_key in val and val[s_key] is not None:
                        std = float(val[s_key])
                        break
                return Score(mean, std)
    return None


def _parse_fraction_key(k: Any) -> float | None:
    s = str(k).strip().rstrip("%")
    try:
        v = float(s)
    except ValueError:
        return None
    if v > 1.5:
        v = v / 100.0
    return round(v, 2)


def _find_task_node(root: dict[str, Any], task_key: str) -> dict[str, Any] | None:
    if task_key in root and isinstance(root[task_key], dict):
        return root[task_key]
    for container_key in ("tasks", "baselines", "results", "per_task", "benchmarks"):
        sub = root.get(container_key)
        if isinstance(sub, dict) and task_key in sub and isinstance(sub[task_key], dict):
            return sub[task_key]
    return None


def _extract_classical_anchor(baselines_raw: dict[str, Any], task_key: str) -> Score | None:
    task_node = _find_task_node(baselines_raw, task_key)
    if not task_node:
        return None

    models_node = task_node.get("models") if isinstance(task_node.get("models"), dict) else task_node
    preferred_models = ("LightGBM", "RandomForest", "MLP", "Ridge", "best", "classical_anchor")
    candidates: list[Score] = []
    for m_name in preferred_models:
        if m_name in models_node:
            sc = _parse_score(models_node[m_name])
            if sc is not None:
                candidates.append(sc)
    if candidates:
        # Pick highest mean classical baseline if multiple present
        return max(candidates, key=lambda c: c.mean)

    # Fallback: scan all sub-entries except known metadata keys
    skip = {"metric", "low_data", "low_data_curves", "learning_curves", "n", "seed_scores"}
    for k, v in models_node.items():
        if k in skip:
            continue
        sc = _parse_score(v)
        if sc is not None:
            candidates.append(sc)
    if candidates:
        return max(candidates, key=lambda c: c.mean)
    return _parse_score(task_node)


def _extract_low_data_series(node: Any) -> dict[float, Score]:
    out: dict[float, Score] = {}
    if not isinstance(node, dict):
        return out
    # Direct fraction keys?
    for k, v in node.items():
        frac = _parse_fraction_key(k)
        if frac is not None:
            sc = _parse_score(v)
            if sc is not None:
                out[frac] = sc
    if out:
        return out
    # Nested by model name (e.g. {"LightGBM": {"0.25": ...}})
    for pref in ("LightGBM", "Quantum_MTL", "Full_MTL", "Ablation_5", "best", "RandomForest"):
        if pref in node and isinstance(node[pref], dict):
            nested = _extract_low_data_series(node[pref])
            if nested:
                return nested
    for v in node.values():
        if isinstance(v, dict):
            nested = _extract_low_data_series(v)
            if nested:
                return nested
    return out


def _normalize_ablation_label(raw_name: str) -> str:
    low = raw_name.lower().replace("-", "_").replace(" ", "_")
    if "ablation_1" in low or low in ("1", "classical", "classical_only"):
        return "Abl 1: Classical"
    if "ablation_2" in low or "qc" in low or "reactivity" in low or "sqd" in low:
        if "full" not in low and "ablation_5" not in low and "mtl" not in low:
            return "Abl 2: +QC/SQD"
    if "ablation_3" in low or "qrc" in low or "reservoir" in low:
        if "full" not in low and "ablation_5" not in low:
            return "Abl 3: +QRC"
    if "ablation_4" in low or "single_task" in low or "stl" in low:
        return "Abl 4: MTL (no Q)"
    if "ablation_5" in low or "full" in low or "cytoq" in low:
        return "Abl 5: CytoQ-ADMET"
    return raw_name.replace("_", " ")


def _extract_ablations(ablation_raw: dict[str, Any]) -> tuple[dict[str, dict[str, Score]], list[str]]:
    per_task: dict[str, dict[str, Score]] = {t["key"]: {} for t in TASKS}
    order: list[str] = []

    # Pattern A: top-level {"ablations": {abl_name: {task_key: score}}}
    for container_key in ("ablations", "results", "models"):
        container = ablation_raw.get(container_key)
        if isinstance(container, dict):
            # Check if keys are ablation names containing task dicts
            for abl_key, abl_val in container.items():
                if not isinstance(abl_val, dict):
                    continue
                task_sub = abl_val.get("tasks") if isinstance(abl_val.get("tasks"), dict) else abl_val
                matched_any = False
                label = _normalize_ablation_label(abl_key)
                for t in TASKS:
                    t_key = t["key"]
                    if t_key in task_sub:
                        sc = _parse_score(task_sub[t_key])
                        if sc is not None:
                            per_task[t_key][label] = sc
                            matched_any = True
                if matched_any and label not in order:
                    order.append(label)

    # Pattern B: per-task {"tasks": {task_key: {"ablations": {abl_name: score}}}}
    if not order:
        for t in TASKS:
            t_key = t["key"]
            t_node = _find_task_node(ablation_raw, t_key)
            if not t_node:
                continue
            abl_dict = t_node.get("ablations") if isinstance(t_node.get("ablations"), dict) else t_node
            for abl_key, abl_val in abl_dict.items():
                if abl_key in ("metric", "low_data", "learning_curves", "shap", "bootstrap_ci"):
                    continue
                sc = _parse_score(abl_val)
                if sc is not None:
                    label = _normalize_ablation_label(abl_key)
                    per_task[t_key][label] = sc
                    if label not in order:
                        order.append(label)

    return per_task, order


def _normalize_group_dict(raw: dict[str, Any]) -> dict[str, float]:
    buckets = {
        "Classical (Morgan + RDKit)": 0.0,
        "Quantum Chem & SQD": 0.0,
        "Quantum Reservoir (Rydberg/Floquet)": 0.0,
    }
    for k, v in raw.items():
        try:
            val = float(v)
        except (TypeError, ValueError):
            continue
        kl = k.lower()
        if "qrc" in kl or "reservoir" in kl or "rydberg" in kl or "floquet" in kl or "mi_" in kl:
            buckets["Quantum Reservoir (Rydberg/Floquet)"] += val
        elif "qc" in kl or "sqd" in kl or "quant" in kl or "chem" in kl or "fukui" in kl:
            buckets["Quantum Chem & SQD"] += val
        else:
            buckets["Classical (Morgan + RDKit)"] += val
    total = sum(buckets.values())
    if total > 0:
        return {k: (v / total) * 100.0 for k, v in buckets.items()}
    return buckets


def _extract_shap(ablation_raw: dict[str, Any]) -> tuple[dict[str, dict[str, float]], list[tuple[str, str, float]]]:
    shap_node = None
    for k in ("shap", "shap_attributions", "shap_summary", "interpretability"):
        if isinstance(ablation_raw.get(k), dict):
            shap_node = ablation_raw[k]
            break

    groups: dict[str, dict[str, float]] = {}
    descriptors: list[tuple[str, str, float]] = []

    if shap_node:
        fg_raw = shap_node.get("feature_groups") or shap_node.get("groups") or shap_node.get("by_cluster")
        if isinstance(fg_raw, dict):
            # Could be {cluster: {group: val}} or {task_key: {group: val}} or {group: val}
            sample_val = next(iter(fg_raw.values()), None)
            if isinstance(sample_val, dict):
                cyp_acc: dict[str, float] = {}
                pk_acc: dict[str, float] = {}
                for k, v in fg_raw.items():
                    if not isinstance(v, dict):
                        continue
                    norm = _normalize_group_dict(v)
                    kl = k.lower()
                    if "pk" in kl or "half" in kl or "clear" in kl:
                        for gk, gv in norm.items():
                            pk_acc[gk] = pk_acc.get(gk, 0.0) + gv
                    else:
                        for gk, gv in norm.items():
                            cyp_acc[gk] = cyp_acc.get(gk, 0.0) + gv
                if cyp_acc:
                    s = sum(cyp_acc.values()) or 1.0
                    groups["CYP Substrates"] = {gk: (gv / s) * 100.0 for gk, gv in cyp_acc.items()}
                if pk_acc:
                    s = sum(pk_acc.values()) or 1.0
                    groups["PK Clearance & Half-Life"] = {gk: (gv / s) * 100.0 for gk, gv in pk_acc.items()}
            else:
                norm = _normalize_group_dict(fg_raw)
                groups["All 6 ADMET Tasks"] = norm

        top_raw = (
            shap_node.get("top_quantum_descriptors")
            or shap_node.get("top_descriptors")
            or shap_node.get("quantum_descriptors")
            or shap_node.get("features")
        )
        if isinstance(top_raw, list):
            for item in top_raw:
                if isinstance(item, dict):
                    name = str(item.get("name") or item.get("feature") or item.get("descriptor") or "unknown")
                    val = item.get("importance") or item.get("mean_abs_shap") or item.get("shap") or item.get("value") or 0.0
                    tag = str(item.get("group") or item.get("channel") or ("QRC" if "qrc" in name.lower() or "ryd" in name.lower() or "flq" in name.lower() else "QC/SQD"))
                    descriptors.append((name, tag, float(val)))
        elif isinstance(top_raw, dict):
            for name, val in top_raw.items():
                tag = "QRC" if any(w in name.lower() for w in ("qrc", "ryd", "flq", "mi_")) else "QC/SQD"
                descriptors.append((str(name), tag, float(val)))

    # Fallback if SHAP was stored per-task
    if not groups:
        cyp_acc = {}
        pk_acc = {}
        for t in TASKS:
            t_node = _find_task_node(ablation_raw, t["key"])
            if t_node and isinstance(t_node.get("shap"), dict):
                t_fg = t_node["shap"].get("feature_groups") or t_node["shap"].get("groups") or t_node["shap"]
                if isinstance(t_fg, dict):
                    norm = _normalize_group_dict(t_fg)
                    target = cyp_acc if t["cluster"] == "CYP" else pk_acc
                    for gk, gv in norm.items():
                        target[gk] = target.get(gk, 0.0) + gv
        if cyp_acc:
            s = sum(cyp_acc.values()) or 1.0
            groups["CYP Substrates"] = {gk: (gv / s) * 100.0 for gk, gv in cyp_acc.items()}
        if pk_acc:
            s = sum(pk_acc.values()) or 1.0
            groups["PK Clearance & Half-Life"] = {gk: (gv / s) * 100.0 for gk, gv in pk_acc.items()}

    descriptors.sort(key=lambda x: x[2], reverse=True)
    return groups, descriptors[:10]


def load_experiment_data(baselines_path: Path, ablation_path: Path) -> ChartData:
    """Load and normalize Team 1 and Team 3 JSON files."""
    missing = [str(p) for p in (baselines_path, ablation_path) if not p.exists()]
    if missing:
        raise FileNotFoundError(
            "Required live JSON input file(s) not found: "
            + ", ".join(missing)
            + ". Run with --mock-preview to generate watermarked preview charts."
        )

    with baselines_path.open("r", encoding="utf-8") as fh:
        baselines_raw = json.load(fh)
    with ablation_path.open("r", encoding="utf-8") as fh:
        ablation_raw = json.load(fh)

    data = ChartData(is_mock=False)

    for t in TASKS:
        t_key = t["key"]
        anchor = _extract_classical_anchor(baselines_raw, t_key)
        if anchor is not None:
            data.classical_anchor[t_key] = anchor

        # Classical low-data curves
        t_base_node = _find_task_node(baselines_raw, t_key)
        ld_c = {}
        if t_base_node:
            for k in ("low_data", "low_data_curves", "learning_curves"):
                if k in t_base_node:
                    ld_c = _extract_low_data_series(t_base_node[k])
                    if ld_c:
                        break
        if not ld_c:
            for k in ("low_data", "low_data_curves", "learning_curves"):
                if isinstance(baselines_raw.get(k), dict) and t_key in baselines_raw[k]:
                    ld_c = _extract_low_data_series(baselines_raw[k][t_key])
                    if ld_c:
                        break
        if ld_c:
            data.low_data_classical[t_key] = ld_c

        # Quantum low-data curves
        t_abl_node = _find_task_node(ablation_raw, t_key)
        ld_q = {}
        if t_abl_node:
            for k in ("low_data", "low_data_curves", "learning_curves"):
                if k in t_abl_node:
                    ld_q = _extract_low_data_series(t_abl_node[k])
                    if ld_q:
                        break
        if not ld_q:
            for k in ("low_data", "low_data_curves", "learning_curves"):
                if isinstance(ablation_raw.get(k), dict):
                    container = ablation_raw[k]
                    if t_key in container:
                        ld_q = _extract_low_data_series(container[t_key])
                    else:
                        # Check nested model key like container["Quantum_MTL"][t_key]
                        for sub_key in ("Quantum_MTL", "CytoQ_ADMET", "Ablation_5", "Full_MTL"):
                            if isinstance(container.get(sub_key), dict) and t_key in container[sub_key]:
                                ld_q = _extract_low_data_series(container[sub_key][t_key])
                                break
                    if ld_q:
                        break
        if ld_q:
            data.low_data_quantum[t_key] = ld_q

    data.ablations, data.ablation_order = _extract_ablations(ablation_raw)
    data.shap_groups, data.shap_top_descriptors = _extract_shap(ablation_raw)
    return data


def build_mock_preview_data() -> ChartData:
    """Generate clearly tagged synthetic preview data for layout/visual QA only."""
    data = ChartData(is_mock=True)
    data.ablation_order = [
        "Abl 1: Classical",
        "Abl 2: +QC/SQD",
        "Abl 3: +QRC",
        "Abl 5: CytoQ-ADMET",
    ]
    mock_scores = {
        "CYP3A4_Substrate_CarbonMangels": (0.642, 0.018, [0.642, 0.659, 0.664, 0.681]),
        "CYP2C9_Substrate_CarbonMangels": (0.451, 0.022, [0.451, 0.470, 0.478, 0.496]),
        "CYP2D6_Substrate_CarbonMangels": (0.418, 0.025, [0.418, 0.438, 0.446, 0.465]),
        "Half_Life_Obach": (0.548, 0.020, [0.548, 0.568, 0.576, 0.594]),
        "Clearance_Hepatocyte_AZ": (0.512, 0.019, [0.512, 0.530, 0.539, 0.556]),
        "Clearance_Microsome_AZ": (0.538, 0.017, [0.538, 0.555, 0.562, 0.579]),
    }
    for t in TASKS:
        tk = t["key"]
        base, std, vals = mock_scores[tk]
        data.classical_anchor[tk] = Score(base, std)
        data.ablations[tk] = {
            name: Score(v, std * (0.95 - 0.05 * idx))
            for idx, (name, v) in enumerate(zip(data.ablation_order, vals))
        }
        top_q = vals[-1]
        data.low_data_classical[tk] = {
            0.25: Score(base - 0.095, std * 1.35),
            0.50: Score(base - 0.052, std * 1.15),
            0.75: Score(base - 0.021, std * 1.05),
            1.00: Score(base, std),
        }
        data.low_data_quantum[tk] = {
            0.25: Score(base - 0.055, std * 1.20),
            0.50: Score(base - 0.018, std * 1.05),
            0.75: Score(top_q - 0.014, std * 0.95),
            1.00: Score(top_q, std * 0.85),
        }

    data.shap_groups = {
        "CYP Substrates": {
            "Classical (Morgan + RDKit)": 54.0,
            "Quantum Chem & SQD": 27.0,
            "Quantum Reservoir (Rydberg/Floquet)": 19.0,
        },
        "PK Clearance & Half-Life": {
            "Classical (Morgan + RDKit)": 58.0,
            "Quantum Chem & SQD": 22.0,
            "Quantum Reservoir (Rydberg/Floquet)": 20.0,
        },
    }
    data.shap_top_descriptors = [
        ("qc_fukui_radical_max", "QC/SQD", 0.084),
        ("qrc_rydberg_z_corr_mean", "QRC", 0.071),
        ("qc_homo_lumo_gap_ev", "QC/SQD", 0.065),
        ("qc_sqd_bs_uhf_spin_gap", "QC/SQD", 0.058),
        ("qrc_floquet_zz_entropy", "QRC", 0.053),
        ("qc_ch_bde_proxy_min", "QC/SQD", 0.047),
        ("qrc_mi_hamiltonian_pc1", "QRC", 0.041),
        ("qc_dipole_polarizability", "QC/SQD", 0.036),
    ]
    return data


# ---------------------------------------------------------------------------
# Styling & Plotting Helpers
# ---------------------------------------------------------------------------

def _apply_base_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans", "Segoe UI", "Arial", "sans-serif"],
            "figure.facecolor": PALETTE["surface"],
            "axes.facecolor": PALETTE["surface"],
            "axes.edgecolor": PALETTE["axis"],
            "axes.linewidth": 0.9,
            "axes.labelcolor": PALETTE["ink_secondary"],
            "xtick.color": PALETTE["ink_secondary"],
            "ytick.color": PALETTE["ink_secondary"],
            "text.color": PALETTE["ink_primary"],
            "grid.color": PALETTE["grid"],
            "grid.linestyle": "-",
            "grid.linewidth": 0.7,
        }
    )


def _style_axis(ax: plt.Axes, grid_axis: str = "x") -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(PALETTE["axis"])
    ax.spines["bottom"].set_color(PALETTE["axis"])
    ax.set_axisbelow(True)
    ax.grid(True, axis=grid_axis, linestyle="-", color=PALETTE["grid"], linewidth=0.7)
    ax.tick_params(labelsize=8.5, length=3, color=PALETTE["axis"])


def _add_mock_watermark(fig: plt.Figure) -> None:
    fig.text(
        0.5,
        0.5,
        MOCK_WATERMARK,
        fontsize=20,
        fontweight="bold",
        color=PALETTE["red"],
        alpha=0.14,
        ha="center",
        va="center",
        rotation=22,
        zorder=100,
    )
    fig.text(
        0.99,
        0.01,
        MOCK_WATERMARK,
        fontsize=8,
        fontweight="bold",
        color=PALETTE["red"],
        alpha=0.85,
        ha="right",
        va="bottom",
    )


# ---------------------------------------------------------------------------
# Chart 1: TDC Leaderboard vs CytoQ-ADMET Ablations (2x3 Small Multiples)
# ---------------------------------------------------------------------------

def plot_tdc_leaderboard_comparison(data: ChartData, out_path: Path) -> Path:
    _apply_base_style()
    fig, axes = plt.subplots(2, 3, figsize=(13.5, 7.8), constrained_layout=False)
    fig.subplots_adjust(left=0.12, right=0.97, top=0.79, bottom=0.11, wspace=0.44, hspace=0.50)

    abl_names = data.ablation_order or ["Abl 1: Classical", "Abl 5: CytoQ-ADMET"]
    # Map consistent colors
    color_map = {
        name: SERIES_COLORS[idx % len(SERIES_COLORS)]
        for idx, name in enumerate(abl_names)
    }

    for idx, task in enumerate(TASKS):
        ax = axes[idx // 3, idx % 3]
        _style_axis(ax, grid_axis="x")
        t_key = task["key"]
        task_abls = data.ablations.get(t_key, {})

        labels: list[str] = []
        means: list[float] = []
        stds: list[float] = []
        colors: list[str] = []

        # Include Classical Anchor if not already covered cleanly
        if t_key in data.classical_anchor and "Abl 1: Classical" not in task_abls:
            labels.append("Classical Anchor")
            means.append(data.classical_anchor[t_key].mean)
            stds.append(data.classical_anchor[t_key].std)
            colors.append(PALETTE["ink_muted"])

        for name in abl_names:
            if name in task_abls:
                labels.append(name)
                means.append(task_abls[name].mean)
                stds.append(task_abls[name].std)
                colors.append(color_map[name])

        if not labels:
            labels = ["No data"]
            means = [0.0]
            stds = [0.0]
            colors = [PALETTE["ink_muted"]]

        y_pos = np.arange(len(labels))
        bars = ax.barh(
            y_pos,
            means,
            xerr=stds,
            height=0.56,
            color=colors,
            edgecolor=PALETTE["surface"],
            linewidth=1.5,
            error_kw={"ecolor": PALETTE["ink_secondary"], "elinewidth": 1.1, "capsize": 2.5},
        )
        ax.set_yticks(y_pos)
        ax.set_yticklabels(labels if idx % 3 == 0 else [""] * len(labels), fontsize=8.5)
        ax.invert_yaxis()

        # Selective direct label on top-performing bar
        best_idx = int(np.argmax(means))
        ax.text(
            means[best_idx] + stds[best_idx] + 0.008,
            y_pos[best_idx],
            f"{means[best_idx]:.3f}",
            va="center",
            ha="left",
            fontsize=8.5,
            fontweight="bold",
            color=PALETTE["ink_primary"],
        )

        # Verified external TDC SOTA line
        vals_for_xlim = [m + s for m, s in zip(means, stds)]
        if task["tdc_sota"] is not None:
            sota = float(task["tdc_sota"])
            vals_for_xlim.append(sota)
            ax.axvline(sota, color=PALETTE["ink_primary"], linestyle="-", linewidth=1.4, zorder=4)
            ax.text(
                sota,
                -0.62,
                task["sota_label"],
                fontsize=7.5,
                color=PALETTE["ink_primary"],
                ha="center",
                va="bottom",
                fontweight="bold",
            )

        min_v = min(means) if means else 0.0
        if task["tdc_sota"] is not None:
            min_v = min(min_v, float(task["tdc_sota"]))
        x_lo = max(0.0, math.floor((min_v - 0.06) * 20) / 20)
        x_hi = min(1.0, max(vals_for_xlim) + 0.065)
        ax.set_xlim(x_lo, x_hi)
        ax.set_xlabel(task["metric_label"], fontsize=8.5, fontweight="bold")
        ax.set_title(task["short"], fontsize=10, fontweight="bold", pad=22, loc="left")

    # Legend at top for ablation series
    legend_handles = [
        plt.Rectangle((0, 0), 1, 1, facecolor=color_map[name], edgecolor=PALETTE["surface"])
        for name in abl_names
    ]
    legend_labels = list(abl_names)
    legend_handles.append(plt.Line2D([0], [0], color=PALETTE["ink_primary"], linewidth=1.6))
    legend_labels.append("External TDC SOTA")

    fig.legend(
        legend_handles,
        legend_labels,
        loc="upper left",
        bbox_to_anchor=(0.12, 0.905),
        ncol=min(5, len(legend_labels)),
        frameon=False,
        fontsize=8.5,
    )
    fig.suptitle(
        "CytoQ-ADMET vs. TDC Classical SOTA Across 6 Coupled ADMET Endpoints",
        x=0.12,
        y=0.98,
        ha="left",
        fontsize=13,
        fontweight="bold",
        color=PALETTE["ink_primary"],
    )
    fig.text(
        0.12,
        0.935,
        "5-seed TDC scaffold-split mean ± std; separate panels preserve native AUROC, AUPRC, and Spearman ρ scales",
        fontsize=9,
        color=PALETTE["ink_secondary"],
        ha="left",
    )

    if data.is_mock:
        _add_mock_watermark(fig)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300, facecolor=PALETTE["surface"], bbox_inches="tight", pad_inches=0.2)
    plt.close(fig)
    return out_path


# ---------------------------------------------------------------------------
# Chart 2: Low-Data Learning Curves (2x3 Small Multiples)
# ---------------------------------------------------------------------------

def plot_low_data_learning_curves(data: ChartData, out_path: Path) -> Path:
    _apply_base_style()
    fig, axes = plt.subplots(2, 3, figsize=(13.2, 7.6), constrained_layout=False)
    fig.subplots_adjust(left=0.07, right=0.97, top=0.80, bottom=0.11, wspace=0.28, hspace=0.42)

    for idx, task in enumerate(TASKS):
        ax = axes[idx // 3, idx % 3]
        _style_axis(ax, grid_axis="y")
        tk = task["key"]

        c_curve = data.low_data_classical.get(tk, {})
        q_curve = data.low_data_quantum.get(tk, {})

        for label, curve, color, marker in (
            ("Classical Anchor", c_curve, PALETTE["orange"], "s"),
            ("Quantum-Enhanced MTL", q_curve, PALETTE["blue"], "o"),
        ):
            if not curve:
                continue
            xs = sorted(curve.keys())
            ys = np.array([curve[x].mean for x in xs], dtype=float)
            es = np.array([curve[x].std for x in xs], dtype=float)
            ax.fill_between(xs, ys - es, ys + es, color=color, alpha=0.12, linewidth=0)
            ax.plot(
                xs,
                ys,
                color=color,
                linewidth=2.2,
                marker=marker,
                markersize=6.5,
                markeredgecolor=PALETTE["surface"],
                markeredgewidth=1.4,
                label=label,
                zorder=3,
            )
            # Direct endpoint label at 1.00
            ax.text(
                xs[-1] + 0.02,
                ys[-1],
                f"{ys[-1]:.3f}",
                fontsize=8,
                fontweight="bold" if "Quantum" in label else "normal",
                color=PALETTE["ink_primary"],
                va="center",
                ha="left",
            )

        ax.set_xticks(TRAIN_FRACTIONS)
        ax.set_xticklabels(["25%", "50%", "75%", "100%"], fontsize=8.5)
        ax.set_xlim(0.20, 1.15)
        ax.set_ylabel(task["metric_label"], fontsize=8.5, fontweight="bold")
        if idx // 3 == 1:
            ax.set_xlabel("Training Scaffold Fraction", fontsize=8.5)
        ax.set_title(task["short"], fontsize=10, fontweight="bold", loc="left", pad=8)

    handles = [
        plt.Line2D([0], [0], color=PALETTE["orange"], lw=2.2, marker="s", markersize=6.5, markeredgecolor=PALETTE["surface"]),
        plt.Line2D([0], [0], color=PALETTE["blue"], lw=2.2, marker="o", markersize=6.5, markeredgecolor=PALETTE["surface"]),
    ]
    fig.legend(
        handles,
        ["Classical Anchor (Morgan + RDKit)", "CytoQ-ADMET (QC/SQD + QRC + MTL)"],
        loc="upper left",
        bbox_to_anchor=(0.07, 0.905),
        ncol=2,
        frameon=False,
        fontsize=9,
    )
    fig.suptitle(
        "Low-Data Learning Curves: Sample Efficiency Under Scaffold Subsampling",
        x=0.07,
        y=0.98,
        ha="left",
        fontsize=13,
        fontweight="bold",
        color=PALETTE["ink_primary"],
    )
    fig.text(
        0.07,
        0.935,
        "Mean ± 1 std across 5 TDC scaffold seeds at 25%, 50%, 75%, and 100% training fractions",
        fontsize=9,
        color=PALETTE["ink_secondary"],
        ha="left",
    )

    if data.is_mock:
        _add_mock_watermark(fig)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300, facecolor=PALETTE["surface"], bbox_inches="tight", pad_inches=0.2)
    plt.close(fig)
    return out_path


# ---------------------------------------------------------------------------
# Chart 3: SHAP Feature-Group & Top Quantum Descriptor Attributions
# ---------------------------------------------------------------------------

def plot_shap_quantum_attributions(data: ChartData, out_path: Path) -> Path:
    _apply_base_style()
    fig, (ax_left, ax_right) = plt.subplots(
        1, 2, figsize=(13.2, 5.8), gridspec_kw={"width_ratios": [1.0, 1.25]}
    )
    fig.subplots_adjust(left=0.08, right=0.97, top=0.80, bottom=0.22, wspace=0.48)

    # --- Left Panel: Horizontal 100% Stacked Bar by Feature Group ---
    _style_axis(ax_left, grid_axis="x")
    clusters = list(data.shap_groups.keys()) or ["CYP Substrates", "PK Clearance & Half-Life"]
    group_defs = [
        ("Classical (Morgan + RDKit)", PALETTE["ink_muted"]),
        ("Quantum Chem & SQD", PALETTE["blue"]),
        ("Quantum Reservoir (Rydberg/Floquet)", PALETTE["aqua"]),
    ]

    y_pos = np.arange(len(clusters))
    lefts = np.zeros(len(clusters), dtype=float)
    for grp_name, color in group_defs:
        vals = np.array(
            [data.shap_groups.get(c, {}).get(grp_name, 0.0) for c in clusters],
            dtype=float,
        )
        ax_left.barh(
            y_pos,
            vals,
            left=lefts,
            height=0.45,
            color=color,
            edgecolor=PALETTE["surface"],
            linewidth=2.0,
            label=grp_name,
        )
        for i, v in enumerate(vals):
            if v >= 12.0:
                txt_color = "#ffffff"
                ax_left.text(
                    lefts[i] + v / 2.0,
                    y_pos[i],
                    f"{v:.0f}%",
                    ha="center",
                    va="center",
                    fontsize=9,
                    fontweight="bold",
                    color=txt_color,
                )
        lefts += vals

    ax_left.set_yticks(y_pos)
    ax_left.set_yticklabels(clusters, fontsize=9.5, fontweight="bold")
    ax_left.invert_yaxis()
    ax_left.set_xlim(0, 100)
    ax_left.set_xlabel("Share of Mean |SHAP| Attribution (%)", fontsize=9)
    ax_left.set_title("Feature-Group Attribution Share", fontsize=10.5, fontweight="bold", loc="left", pad=10)
    ax_left.legend(loc="upper center", bbox_to_anchor=(0.48, -0.17), ncol=1, frameon=False, fontsize=8.5)

    # --- Right Panel: Top Quantum Descriptors ---
    _style_axis(ax_right, grid_axis="x")
    descs = data.shap_top_descriptors or [("No descriptor data", "QC/SQD", 0.0)]
    names = [d[0] for d in descs]
    tags = [d[1] for d in descs]
    vals = [d[2] for d in descs]
    bar_colors = [PALETTE["aqua"] if "qrc" in t.lower() else PALETTE["blue"] for t in tags]

    ry = np.arange(len(names))
    ax_right.barh(
        ry,
        vals,
        height=0.58,
        color=bar_colors,
        edgecolor=PALETTE["surface"],
        linewidth=1.5,
    )
    ax_right.set_yticks(ry)
    ax_right.set_yticklabels(names, fontsize=8.5)
    ax_right.invert_yaxis()
    max_val = max(vals) if vals else 1.0
    ax_right.set_xlim(0, max_val * 1.22 if max_val > 0 else 1.0)
    ax_right.set_xlabel("Mean |SHAP| Magnitude", fontsize=9)
    ax_right.set_title("Top Quantum Descriptors Driving Predictions", fontsize=10.5, fontweight="bold", loc="left", pad=10)

    # Direct label on top 3 descriptors
    for i in range(min(3, len(vals))):
        ax_right.text(
            vals[i] + (max_val * 0.02 if max_val > 0 else 0.02),
            ry[i],
            f"{vals[i]:.3f}",
            va="center",
            ha="left",
            fontsize=8.5,
            fontweight="bold",
            color=PALETTE["ink_primary"],
        )

    right_handles = [
        plt.Rectangle((0, 0), 1, 1, facecolor=PALETTE["blue"], edgecolor=PALETTE["surface"]),
        plt.Rectangle((0, 0), 1, 1, facecolor=PALETTE["aqua"], edgecolor=PALETTE["surface"]),
    ]
    ax_right.legend(
        right_handles,
        ["Quantum Chemistry & SQD", "Quantum Reservoir (Rydberg / Floquet)"],
        loc="upper left",
        bbox_to_anchor=(0.0, -0.17),
        ncol=2,
        frameon=False,
        fontsize=8.5,
    )

    fig.suptitle(
        "Mechanistic Interpretability: Quantum Attribution Across CYP & PK Tasks",
        x=0.08,
        y=0.96,
        ha="left",
        fontsize=13,
        fontweight="bold",
        color=PALETTE["ink_primary"],
    )
    fig.text(
        0.08,
        0.905,
        "SHAP decomposition separating 2D classical structure from electronic SQD and analog QRC observables",
        fontsize=9,
        color=PALETTE["ink_secondary"],
        ha="left",
    )

    if data.is_mock:
        _add_mock_watermark(fig)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300, facecolor=PALETTE["surface"], bbox_inches="tight", pad_inches=0.2)
    plt.close(fig)
    return out_path


# ---------------------------------------------------------------------------
# Orchestration & CLI
# ---------------------------------------------------------------------------

def generate_all_charts(
    baselines_json: Path = DEFAULT_BASELINES_JSON,
    ablation_json: Path = DEFAULT_ABLATION_JSON,
    out_dir: Path = DEFAULT_OUT_DIR,
    mock_preview: bool = False,
) -> list[Path]:
    if mock_preview:
        data = build_mock_preview_data()
    else:
        data = load_experiment_data(baselines_json, ablation_json)

    out_dir.mkdir(parents=True, exist_ok=True)
    paths = [
        plot_tdc_leaderboard_comparison(data, out_dir / "tdc_leaderboard_comparison.png"),
        plot_low_data_learning_curves(data, out_dir / "low_data_learning_curves.png"),
        plot_shap_quantum_attributions(data, out_dir / "shap_quantum_attributions.png"),
    ]
    return paths


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate CytoQ-ADMET slide charts from classical_baselines.json and ablation_results.json."
    )
    parser.add_argument(
        "--baselines-json",
        type=Path,
        default=DEFAULT_BASELINES_JSON,
        help="Path to classical_baselines.json",
    )
    parser.add_argument(
        "--ablation-json",
        type=Path,
        default=DEFAULT_ABLATION_JSON,
        help="Path to ablation_results.json",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=DEFAULT_OUT_DIR,
        help="Output directory for PNG charts",
    )
    parser.add_argument(
        "--mock-preview",
        action="store_true",
        help="Generate watermarked synthetic preview charts without reading live JSON files",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        generated = generate_all_charts(
            baselines_json=args.baselines_json,
            ablation_json=args.ablation_json,
            out_dir=args.out_dir,
            mock_preview=args.mock_preview,
        )
    except FileNotFoundError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    for p in generated:
        print(f"Generated: {p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
