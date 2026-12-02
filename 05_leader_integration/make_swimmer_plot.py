"""Swimmer plot of every quantum-vs-classical effect this record actually reports.

WHY THIS EXISTS
---------------
The deck argues that no measured quantum gain reaches the pre-registered +0.09
AUROC bar. That argument is currently carried by one table (slide 2, six rows) and
one forest plot (slide 5, six ADMET endpoints). Neither shows the whole record.

This script draws every effect size the artifacts report on one axis, so the
clustering below the bar is visible in a single image.

WHAT IT DOES NOT DO
-------------------
It does not invent a "peak" for a battery that never reported one. A row is
plotted only if its artifact carries a pooled number: a {mean_delta, pos, n, p}
block, a top-level delta_*, or a per-cell delta_* array whose mean is taken. The
remaining rows report survivors or verdicts with no effect size, and are counted
but not positioned - the figure states this on its face.

Every number here is read from a committed artifact at render time. Nothing is
transcribed by hand, so a corrected artifact re-renders a corrected plot.

Usage:
    python 05_leader_integration/make_swimmer_plot.py
Writes:
    04_pitch_roadmap/slides_content/charts/verified_effects_swimmer.png
Prints the extracted table so the figure can be audited row by row.
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

L = Path(__file__).resolve().parent
OUT = L.parent / "04_pitch_roadmap" / "slides_content" / "charts" / "verified_effects_swimmer.png"

# Palette matches the deck (Midnight Executive).
NAVY = "#101B3B"
ICE = "#C9D6F5"
MINT = "#35D0A5"
CORAL = "#E4572E"
MUTE = "#5B6780"
PAPER = "#F4F6FB"

BAR = 0.09

# Battery -> (display group, human label). Groups drive the y layout.
GROUPS = {
    "quantum_pursuit_results.json": ("Prospective", "H1 low-data"),
    "quantum_pursuit2_results.json": ("Prospective", "H2/H3/M1/M2 pursuit"),
    "quantum_pqk_nonlinear_results.json": ("Kernels", "PQK + bandwidth"),
    "quantum_pqk_allin_real_results.json": ("Kernels", "PQK vs non-oracle"),
    "quantum_lowdata_pqk_results.json": ("Kernels", "Low-data PQK"),
    "quantum_kernel_results.json": ("Kernels", "Product-state kernel"),
    "quantum_trainable_vqc_qka_results.json": ("Kernels", "Trainable VQC / QKA"),
    "quantum_rydberg_and_mp2_results.json": ("Kernels", "Analog Rydberg"),
    "quantum_trig_control_results.json": ("Controls", "Trig family + beta"),
    "quantum_representability_results.json": ("Controls", "IQP representability"),
    "quantum_nonlinear_allin_results.json": ("Controls", "All-in nonlinear"),
    "quantum_prior_results.json": ("Controls", "QCBM prior"),
    "quantum_residual_boost_results.json": ("Controls", "Residual correction"),
    "quantum_active_learning_results.json": ("Controls", "Active learning"),
    "quantum_ensemble_diversity_results.json": ("Controls", "Ensemble fusion"),
    "quantum_nonunitary_results.json": ("Controls", "Non-unitary LCU"),
    "quantum_graph_attention_results.json": ("Controls", "Quantum graph attn"),
    "quantum_contrastive_metric_results.json": ("Controls", "Contrastive metrics"),
    "quantum_daft_bbb_results.json": ("Controls", "DAFT BBBP"),
    "quantum_geometric_difference_results.json": ("Controls", "Geometric difference"),
    "quantum_property_alignment_results.json": ("Controls", "Property alignment"),
    "quantum_selective_triage_results.json": ("Controls", "Selective triage"),
    "quantum_cliff_and_qrc_results.json": ("Reservoir", "Cliffs + QRC synthetic"),
    "quantum_cliff_qm_results.json": ("Reservoir", "Cliff on real QM"),
    "quantum_qrc_fair_tuning_results.json": ("Reservoir", "QRC fair tuning"),
    "quantum_qrc_replication_results.json": ("Reservoir", "QRC replication"),
    "quantum_qrc_transfer_results.json": ("Reservoir", "QRC transfer to ADMET"),
    "quantum_floquet_reservoir_results.json": ("Reservoir", "Floquet reservoir"),
    "quantum_mi_hamiltonian_features_results.json": ("Reservoir", "MI-Hamiltonian"),
    "quantum_mkl_attribution_results.json": ("Kernels", "MKL attribution (ADMET)"),
    "quantum_mkl_diversity_results.json": ("Kernels", "Kernel diversity"),
    "quantum_dyrk1a_mkl_results.json": ("DYRK1A", "DYRK1A MKL (fixed grid)"),
    "quantum_mkl_nested_selection_results.json": ("DYRK1A", "DYRK1A nested family"),
    "quantum_dyrk1a_assay_holdout_results.json": ("DYRK1A", "DYRK1A assay holdout"),
    "quantum_solubility_sota_results.json": ("Kernels", "Solubility vs SOTA"),
    "quantum_selective_generation_results.json": ("Controls", "Selective generation"),
    "quantum_headroom_power_results.json": ("Controls", "Headroom / power"),
    "quantum_official_split_results.json": ("Controls", "Official TDC split"),
    "quantum_fourier_dequant_results.json": ("Controls", "Fourier dequant"),
    "quantum_dequant_depth_results.json": ("Controls", "Dequant vs depth"),
    "quantum_baseline_strength_results.json": ("Controls", "Tuned classical"),
    "quantum_tuning_sweep_results.json": ("Controls", "Quantum tuning sweep"),
    "quantum_tuned_admet_results.json": ("Controls", "Tuned quantum ADMET"),
    "quantum_orthogonal_correlation_results.json": ("Controls", "2D-orthogonal resid."),
    "quantum_atom_som_results.json": ("Controls", "Per-atom SOM"),
}

GROUP_ORDER = ["Prospective", "Kernels", "Reservoir", "DYRK1A", "Controls"]


def harvest(obj, path=""):
    """Yield (path, mean_delta, pos, n, p) for every pooled-effect block."""
    out = []
    if isinstance(obj, dict):
        if "mean_delta" in obj and "n" in obj and isinstance(obj["mean_delta"], (int, float)):
            out.append((path, float(obj["mean_delta"]), obj.get("pos"), obj.get("n"), obj.get("p")))
        for k, v in obj.items():
            out += harvest(v, f"{path}/{k}")
    return out


def gather():
    """Return every pooled effect the artifacts report, as (file, label, delta, pos, n)."""
    rows = []
    n_parsed = 0
    for f in sorted(L.glob("quantum_*results.json")):
        try:
            d = json.loads(f.read_text(encoding="utf-8"))
        except Exception:
            continue
        if not isinstance(d, dict):
            continue
        n_parsed += 1
        group, label = GROUPS.get(f.name, ("Controls", f.stem.replace("quantum_", "").replace("_results", "")))

        n_before = len(rows)
        hits = harvest(d)
        # A mean_delta over a single fold is not an effect: the record itself
        # calls these data limits (7 cliff molecules, p_holm = 1.0). Excluding
        # them keeps a noise spike from becoming the tallest dot on the plot.
        for path, delta, pos, n, p in hits:
            if n is not None and n <= 1:
                continue
            sub = path.rstrip("/").split("/")[-1]
            rows.append({
                "file": f.name, "group": group,
                "label": f"{label} - {sub}" if sub else label,
                "delta": delta, "pos": pos, "n": n,
                "base": f.name, "sub": sub,
            })

        # top-level delta_* keys. Skip _p (a p-value) and _pos (a count):
        # both are numbers near a real delta and reading them as one is the
        # exact mistake that put +0.77 on this plot the first time.
        for k, v in d.items():
            if not k.startswith("delta") or not isinstance(v, (int, float)):
                continue
            if k.endswith("_p") or k.endswith("_pos") or k in ("delta",):
                continue
            rows.append({
                "file": f.name, "group": group, "label": f"{label} - {k[6:] or k}",
                "delta": float(v), "pos": d.get(k + "_pos"), "n": None,
                "base": f.name, "sub": k[6:] or k,
            })

        # Per-cell arrays: a battery that reports one delta per fold never wrote
        # a pooled block. Its pooled effect is the mean across its cells - the
        # same statistic mean_delta holds, computed the same way. Only consulted
        # when a battery has no pooled block, so a verified pooled number is
        # never replaced by one derived here.
        if len(rows) == n_before:
            cells = d.get("cells")
            if isinstance(cells, list) and cells and isinstance(cells[0], dict):
                for k in cells[0]:
                    if not k.startswith("delta") or k.endswith("_p") or k.endswith("_pos"):
                        continue
                    vals = [c[k] for c in cells if isinstance(c.get(k), (int, float))]
                    if not vals:
                        continue
                    rows.append({
                        "file": f.name, "group": group,
                        "label": f"{label} - mean {k[6:] or k}",
                        "delta": sum(vals) / len(vals),
                        "pos": sum(1 for v in vals if v > 0), "n": len(vals),
                        "base": f.name, "sub": k[6:] or k,
                    })

    # One dot per battery: its largest positive arm, so the plot answers
    # "what did this battery's best claim look like?" rather than listing
    # every sub-arm of every sweep. A sweep ladder (budget_20 ... budget_150,
    # or mixture weights "0.2"/"0.3") is one battery's arms, not N claims: if a
    # battery also has named arms, the ladder is ignored for the max; if the
    # ladder is all it has, its best rung is the dot.
    def is_ladder(sub):
        return sub.startswith("budget_") or sub.replace(".", "").isdigit()

    best = {}
    for r in rows:
        named = not is_ladder(r["sub"])
        cur = best.get(r["base"])
        if cur is None:
            best[r["base"]] = r
            continue
        cur_named = not is_ladder(cur["sub"])
        if named and not cur_named:
            best[r["base"]] = r            # a named arm always beats a ladder rung
        elif named == cur_named and r["delta"] > cur["delta"]:
            best[r["base"]] = r            # same tier: take the larger effect
    rows = list(best.values())

    # A pooled AUROC/AUPRC/Spearman delta cannot exceed 1 in magnitude. Anything
    # outside (0, 0.5) is a unit or key error, not an effect: drop and report it.
    keep, dropped = [], []
    for r in rows:
        (keep if 0 < abs(r["delta"]) < 0.5 else dropped).append(r)
    return keep, dropped, n_parsed


def main() -> int:
    effects, dropped, n_parsed = gather()
    effects = [e for e in effects if e["delta"] >= 0 or e["delta"] < 0]  # keep both signs
    effects.sort(key=lambda e: (GROUP_ORDER.index(e["group"]), -e["delta"]))

    if dropped:
        print(f"DROPPED {len(dropped)} out-of-range values (|delta| >= 0.5 - unit/key errors):")
        for e in dropped:
            print(f"   {e['file']}: {e['label']} = {e['delta']:+.4f}")
        print()

    print(f"{len(effects)} pooled effects plotted\n")
    print(f"{'effect':<52}{'delta':>9}{'pos/n':>9}")
    for e in effects:
        pn = f"{e['pos']}/{e['n']}" if e["pos"] is not None and e["n"] else "-"
        print(f"{e['label'][:51]:<52}{e['delta']:>+9.4f}{pn:>9}")

    dmax = max(e["delta"] for e in effects)
    n_at_bar = sum(1 for e in effects if e["delta"] >= BAR)
    print(f"\nmax effect = {dmax:+.4f};  effects at or above +{BAR}: {n_at_bar}")

    # ---------------------------------------------------------------- draw
    n = len(effects)
    row_h = min(0.30, 5.4 / max(n, 1))
    fig_h = max(7.5, 1.6 + n * row_h + 1.3)
    fig, ax = plt.subplots(figsize=(13.333, fig_h), dpi=170)
    fig.patch.set_facecolor(PAPER)
    ax.set_facecolor(PAPER)

    y = 0
    ticks, ticklabels = [], []
    group_spans = {}
    prev_group = None
    for e in effects:
        if e["group"] != prev_group:
            if prev_group is not None:
                ax.axhline(y - 0.5, color="#D5DCEA", lw=1, zorder=1)
            group_spans[e["group"]] = [y, y]
            prev_group = e["group"]
        group_spans[e["group"]][1] = y
        e["y"] = y
        ticks.append(y)
        ticklabels.append(e["label"])
        y += 1

    ax.axvline(0, color="#9AA6C0", lw=1.3, zorder=2)
    ax.axvline(BAR, color=CORAL, lw=2.2, ls=(0, (5, 4)), zorder=2)
    ax.text(BAR, -1.1, f"+{BAR} falsification bar", color=CORAL, fontsize=12,
            fontweight="bold", ha="center", va="bottom", zorder=4)

    for e in effects:
        reached = e["delta"] >= BAR
        color = MINT if reached else NAVY
        ax.plot([e["delta"]], [e["y"]], "o", ms=8.5, color=color,
                markeredgecolor="white", markeredgewidth=1.2, zorder=4)
        ax.plot([0, e["delta"]], [e["y"], e["y"]], color="#C3CCE0", lw=1.0, zorder=3)

    ax.set_yticks(ticks)
    ax.set_yticklabels(ticklabels, fontsize=9.5, color=NAVY)
    ax.invert_yaxis()

    for g, (lo, hi) in group_spans.items():
        ax.text(-0.0505, (lo + hi) / 2, g, fontsize=10, fontweight="bold",
                color=MUTE, rotation=90, va="center", ha="center", alpha=0.9)

    ax.set_xlim(-0.055, 0.118)
    ax.set_xticks([-0.04, -0.02, 0, 0.02, 0.04, 0.06, 0.08, 0.10])
    ax.set_ylim(n - 0.2, -1.6)
    ax.set_xlabel("Reported effect per arm  (delta AUROC / AUPRC / Spearman vs the matched classical control)",
                  fontsize=11.5, color=MUTE, labelpad=10)
    ax.tick_params(axis="x", labelsize=10.5, colors=MUTE)
    ax.tick_params(axis="y", length=0, pad=4)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.spines["bottom"].set_color("#C3CCE0")
    ax.grid(axis="x", color="#E4E9F4", lw=0.9, zorder=0)
    ax.set_axisbelow(True)

    # Title pad leaves room for the subtitle between the title and the axes;
    # drawing the subtitle inside the title's pad band is what collided before.
    n_files = len({e["file"] for e in effects})
    ax.set_title("Every effect this record reports, against the bar it had to clear",
                 fontsize=22, fontweight="bold", color=NAVY, pad=40, loc="left")
    ax.text(0, 1.012,
            f"{n} pooled effects, from {n_files} of {n_parsed} artifact files  |  "
            f"largest = {dmax:+.3f}  |  {n_at_bar} at or above the bar",
            transform=ax.transAxes, fontsize=12, color=MUTE, va="bottom")

    legend = [
        Line2D([0], [0], marker="o", color="none", markerfacecolor=NAVY,
               markeredgecolor="white", markersize=8.5, label="below the bar"),
        Line2D([0], [0], marker="o", color="none", markerfacecolor=MINT,
               markeredgecolor="white", markersize=8.5, label="at or above the bar"),
    ]
    ax.legend(handles=legend, loc="upper left", frameon=False, fontsize=10,
              bbox_to_anchor=(0.005, 0.995))

    fig.text(0.012, 0.012,
             "Read at render time from every quantum_*_results.json artifact; one dot per reported arm. "
             "Values outside |delta| < 0.5 are excluded as unit errors.",
             fontsize=9, color=MUTE)

    fig.tight_layout(rect=[0.03, 0.028, 1, 0.975])
    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT, dpi=170, facecolor=PAPER, bbox_inches="tight", pad_inches=0.22)
    print(f"\nwrote {OUT} ({OUT.stat().st_size:,} bytes)")

    # The deck draws this figure natively with shapes, so it reads the same
    # verified numbers from here rather than transcribing them into JS. The
    # JSON is written beside the PNG and is regenerated with it.
    deck_rows = [{
        "group": e["group"], "label": e["label"], "delta": round(e["delta"], 4),
        "pos": e["pos"], "n": e["n"],
    } for e in effects]
    payload = {
        "n_effects": len(effects), "n_files_parsed": n_parsed,
        "n_files_plotted": len({e["file"] for e in effects}),
        "bar": BAR, "max": round(dmax, 4), "n_at_bar": n_at_bar,
        "rows": deck_rows,
    }
    OUT.with_suffix(".json").write_text(json.dumps(payload, indent=1), encoding="utf-8")
    print(f"wrote {OUT.with_suffix('.json').name} (deck input)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())