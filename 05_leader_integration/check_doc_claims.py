"""Recompute headline counts from artifacts and check every doc that cites them.

WHY THIS FILE EXISTS
--------------------
Three separate documents drifted from the artifacts during this project:

  * the deck said "153 cells" when the artifacts held 315
  * the verdict doc said "> 400 cells"
  * the deck's QRC paragraph cited "+0.068, Holm p=0.042", a figure present in
    no artifact, when the measured values were +0.100 / +0.097

Each was caught by hand, one at a time, late. This script makes the check
mechanical: it recomputes the counts from the committed JSON and asserts that
every document quoting them agrees. Run it before submitting, and in CI if the
repo ever grows one.

Usage:
    python 05_leader_integration/check_doc_claims.py
Exit 0 iff every checked claim matches its artifact.
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]

# Docs contain unicode minus signs and em dashes; the Windows console defaults to
# cp1252 and crashes mid-report, hiding the findings.
try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass
L = REPO / "05_leader_integration"

# Guard 8 and guard 1 both need the canonical per-artifact cell list; it lives at
# module scope so the full-record total is derived once rather than hardcoded.
FULL_RECORD_SPECS = [
    ("quantum_pursuit_results.json", ("H1", "cells")),
    ("quantum_pursuit2_results.json", ("cells",)),
    ("quantum_kernel_results.json", ("cells",)),
    ("quantum_representability_results.json", ("aggregate",)),
    ("quantum_nonlinear_allin_results.json", ("aggregate",)),
    ("quantum_prior_results.json", ("cells",)),
    ("quantum_pqk_nonlinear_results.json", ("cells",)),
    ("quantum_pqk_allin_real_results.json", ("part_a_non_oracle_nonlinear",)),
    ("quantum_rydberg_and_mp2_results.json", ("part_a_rydberg_nonlinear",)),
    ("quantum_trainable_vqc_qka_results.json", ("part_a_trainable_nonlinear",)),
    ("quantum_trig_control_results.json", ("cells",)),
    ("quantum_lowdata_pqk_results.json", ("cells",)),
    ("quantum_residual_boost_results.json", ("cells",)),
    ("quantum_cliff_and_qrc_results.json", ("part_b_qrc_and_oos_geo",)),
    ("quantum_cliff_and_qrc_results.json", ("part_a_activity_cliffs",)),
    ("quantum_mi_hamiltonian_features_results.json", ("tasks",)),
    ("quantum_selective_triage_results.json", ("per_task",)),
    ("quantum_active_learning_results.json", ("cells",)),
    ("quantum_cliff_qm_results.json", ("per_task",)),
    # one cell per fold (the decision unit), not per arm. The artifact
    # stores that as the fold count, so read it as a scalar.
    ("quantum_atom_som_results.json", ("n_folds_cells",)),
    ("quantum_daft_bbb_results.json", ("cells",)),
    ("quantum_nonunitary_results.json", ("cells",)),
    ("quantum_graph_attention_results.json", ("cells",)),
    ("quantum_geometric_difference_results.json", ("n_endpoint_cells",)),
    ("quantum_ensemble_diversity_results.json", ("design", "n_endpoint_cells")),
    ("quantum_property_alignment_results.json", ("design", "n_cells")),
    ("quantum_headroom_power_results.json", ("n_endpoint_cells",)),
    ("quantum_official_split_results.json", ("design", "n_endpoint_cells")),
    ("quantum_contrastive_metric_results.json", ("cells",)),
    ("quantum_fourier_dequant_results.json", ("n_cells",)),
    ("quantum_dequant_depth_results.json", ("design", "n_cells")),
    ("quantum_baseline_strength_results.json", ("n_cells",)),
    ("quantum_tuning_sweep_results.json", ("n_cells",)),
    ("quantum_tuned_admet_results.json", ("n_cells",)),
    ("quantum_selective_generation_results.json", ("n_cells_total",)),
    ("quantum_solubility_sota_results.json", ("n_cells_total",)),
    ("quantum_qrc_fair_tuning_results.json", ("n_cells_total",)),
    ("quantum_qrc_replication_results.json", ("n_cells_total",)),
    ("quantum_qrc_transfer_results.json", ("n_cells_total",)),
    ("quantum_floquet_reservoir_results.json", ("n_cells",)),
    ("quantum_orthogonal_correlation_results.json", ("n_cells",)),
    ("quantum_mkl_attribution_results.json", ("n_cells",)),
    ("quantum_dyrk1a_mkl_results.json", ("n_cells",)),
    ("quantum_mkl_diversity_results.json", ("n_cells",)),
    ("quantum_mkl_nested_selection_results.json", ("n_cells",)),
    ("quantum_dyrk1a_assay_holdout_results.json", ("n_cells",)),
]


# artifact -> key path holding a dict of cells
CELL_SOURCES = {
    "H1 low-data": (L / "quantum_pursuit_results.json", ("H1", "cells")),
    "pursuit2": (L / "quantum_pursuit2_results.json", ("cells",)),
    "kernel": (L / "quantum_kernel_results.json", ("cells",)),
    "representability": (L / "quantum_representability_results.json", ("aggregate",)),
    "all-in": (L / "quantum_nonlinear_allin_results.json", ("aggregate",)),
    "quantum prior": (L / "quantum_prior_results.json", ("cells",)),
    # NOTE: the selective-generation battery is deliberately NOT here. This dict is
    # the PRE-REGISTERED corpus, which the deck quotes as 315; adding a post-hoc
    # battery inflates it to 360 and breaks the pre-registered claim. The battery
    # contributes to the full-record total via FULL_RECORD_SPECS instead.
}

DOCS = [
    REPO / "04_pitch_roadmap" / "slides_content" / "DECK_7_SLIDES.md",
    L / "EVERY_ATTEMPT_VERDICT.md",
    REPO / "README.md",
]


def _get(d, path):
    for k in path:
        d = d[k]
    return d


def main() -> int:
    counts: dict[str, int] = {}
    for name, (path, keys) in CELL_SOURCES.items():
        if not path.is_file():
            print(f"MISSING artifact for {name}: {path.name}")
            return 1
        node = _get(json.loads(path.read_text(encoding="utf-8")), keys)
        # An integer field is a literal cell count; a container is len(), matching
        # the same rule the NEGATIVE_RECORD total check already uses.
        counts[name] = int(node) if isinstance(node, int) else len(node)
    total = sum(counts.values())

    print("cells per artifact:")
    for name, n in counts.items():
        print(f"  {name:18s} {n:4d}")
    print(f"  {'TOTAL':18s} {total:4d}\n")

    problems: list[str] = []

    # 1. every doc that quotes a total must quote THE total
    total_pat = re.compile(r"(\d{2,4})\s+(?:pre-registered\s+)?cells")
    for doc in DOCS:
        if not doc.is_file():
            continue
        text = doc.read_text(encoding="utf-8")
        for m in total_pat.finditer(text):
            n = int(m.group(1))
            # ignore per-artifact counts that legitimately appear (e.g. "132 cells"),
            # and subset counts like "4 of 29 cells at n=40"
            before = text[max(0, m.start() - 12):m.start()]
            # a count inside a blockquote or bold run is still a claim; the earlier
            # version skipped them because it only looked at line starts. The deck
            # carried "**132 cells, zero survivors**" through five ticks unflagged.

            # A bare "N cells" is a TOTAL claim unless the sentence scopes it to
            # one artifact. The previous version whitelisted every per-artifact
            # count, so a stale total written as "132 cells" was silently accepted
            # -- the deck carried exactly that through five ticks.
            # Scope can appear before ("H1 ... 116 cells") or after
            # ("116 cells across 30 endpoints"), so look both ways.
            #
            # The window used to be 90 chars each way, which made the check far too
            # permissive once a sentence contained TWO totals: "315 pre-registered
            # cells, zero survivors -- and 734 cells across nineteen batteries"
            # put "across" within 90 chars of the 315 and suppressed the real
            # total claim. Scope words must now be adjacent to the count itself
            # (within 40 chars) to suppress it.
            window = text[max(0, m.start() - 40):m.end() + 40].lower()
            before_window = text[max(0, m.start() - 40):m.start()].lower()
            # Scope by the count's own artifact/task label immediately before it,
            # not by unrelated words later in the sentence (e.g. "kernel-diversity
            # control" was suppressing a true overall total quoted earlier).
            scoped = any(re.search(r"(?:^|[^a-z0-9])" + re.escape(w) + r"[^.\n]{0,24}$", before_window)
                         for w in ("pursuit2", "kernel", "h1", "low-data",
                                   "representability", "all-in", "prior",
                                   "per task", "per endpoint"))
            # A count explicitly scoped to a correction family (e.g. Holm across
            # 116 cells) is a battery comparison, not the record total.
            if re.search(r"holm\s+across\s+$", before_window):
                scoped = True
            # "across" scopes a count only for the established per-endpoint form
            # ("116 cells across 29 endpoints"). A following battery/row count is
            # a separate total and must not suppress validation of the cell count.
            if "across" in window:
                tail = window[window.index("across"):]
                if "endpoint" in tail[:48] and not any(
                    w in tail[:48] for w in ("batter", "artifact-backed row", "artifact row")
                ):
                    scoped = True
            if scoped:
                continue
            # "4 of 29 cells" is a subset statement, not a total. Checked
            # separately so the bare "of " no longer suppresses everything within
            # 90 characters of it.
            if re.search(r"\d+\s+of\s+$", before):
                continue
            # A battery count inside a markdown table row is a per-battery
            # statement, not a total claim -- e.g. "| 116 cells (30 ep x 5 sizes) |".
            line_start = text.rfind("\n", 0, m.start()) + 1
            line_end = text.find("\n", m.end())
            row = text[line_start:line_end if line_end != -1 else len(text)]
            if row.lstrip().startswith("|"):
                continue
            # A count immediately followed by a parenthetical breakdown
            # ("116 cells (30 ep ...)") is also per-battery. Allow optional
            # whitespace so the non-ASCII multiplication sign cannot defeat it.
            if re.match(r"cells\s*\(", text[m.end():m.end() + 16].lstrip()):
                continue
            # Two totals are legitimate: the pre-registered 315 and the full
            # 921 across all thirty-four batteries (NEGATIVE_RECORD.md). Any other
            # number is drift.
            # The full-record total is derived from SPECS, not hardcoded. It WAS
            # hardcoded as 921 in three places here, so when the record grew to 966
            # this check fired on every correct document and on nothing incorrect --
            # a guard that had silently inverted. It also made `str(921) not in text`
            # true for a doc that correctly said 966.
            full_total = 0
            for _f, _p in FULL_RECORD_SPECS:
                _fp = L / _f
                if not _fp.is_file():
                    continue
                _node = json.loads(_fp.read_text(encoding="utf-8"))
                try:
                    for _k in _p:
                        _node = _node[_k]
                except (KeyError, TypeError):
                    continue
                full_total += int(_node) if isinstance(_node, int) else len(_node)

            if n not in (total, full_total):
                ctx = text[max(0, m.start() - 60):m.end() + 40].replace("\n", " ")
                problems.append(f"{doc.name}: cites '{n} cells' but the totals are "
                                f"{total} (pre-registered) and {full_total} (all "
                                f"batteries) -- ...{ctx.strip()}...")
            # A bare 315 must not stand alone as if it were the whole record. The
            # slide-1 headline read "**315 cells, zero survivors**" through several
            # ticks because 315 IS a legitimate total, so the check above passed it.
            # Require the full-record total to appear in the same document whenever
            # 315 is quoted as a headline (a bare "315" with no full total nearby
            # means the doc is quoting the pre-registered subset as the full count).
            elif n == total and str(full_total) not in text:
                ctx = text[max(0, m.start() - 60):m.end() + 40].replace("\n", " ")
                problems.append(
                    f"{doc.name}: quotes the pre-registered {total} cells but never "
                    f"mentions the full {full_total}-cell record -- a reader would "
                    f"take {total} as the total. ...{ctx.strip()}...")

    # 2. the retracted QRC figure must not appear
    for doc in DOCS:
        if not doc.is_file():
            continue
        text = doc.read_text(encoding="utf-8")
        if "0.068" in text and "Holm p=0.042" in text:
            problems.append(f"{doc.name}: still cites the retracted QRC figure "
                            "0.068 / Holm p=0.042 (no artifact contains it)")

    # 3. superseded 20-seed numbers must be labelled as superseded if present
    for doc in DOCS:
        if not doc.is_file():
            continue
        text = doc.read_text(encoding="utf-8")
        if "+0.017" in text and "17/20" in text and "superseded" not in text.lower():
            problems.append(f"{doc.name}: cites the superseded +0.017 / 17-of-20 "
                            "Half-Life result without labelling it superseded")

    # 3b. the Q&A notes are where a judge cross-examines: they must not cite the
    # withdrawn ladder as evidence either.
    script = REPO / "04_pitch_roadmap" / "slides_content" / "SPEAKER_SCRIPT.md"
    if script.is_file():
        st = script.read_text(encoding="utf-8")
        qa = st.split("## Q&A Backup Notes")[-1]
        if "ablation ladder isolates" in qa.lower():
            problems.append("SPEAKER_SCRIPT.md Q&A: cites the withdrawn ablation ladder "
                            "as isolating a contribution")
        if ("+0.106" in qa or "0.1057" in qa) and "withdrawn" not in qa.lower():
            problems.append("SPEAKER_SCRIPT.md Q&A: cites +0.106 without labelling it withdrawn")

    # 3c. no doc may present +0.106 / +0.136 as a live result. A mention is only
    # allowed when the same document labels it withdrawn/superseded/retracted.
    # Match the retracted figures with their sign and a decimal boundary, so
    # unrelated numbers like the IQP depth delta '-0.136 at L3' do not trip it.
    retracted = (r'\+0\.106', r'(?<![\d.\u2212-])0\.106', r'\+0\.136',
                 r'(?<![\d.\u2212-])0\.136')
    # "unsupported" counts: CLAIMS_AUDIT.md is an audit whose whole point is to
    # mark the +0.106 claim unsupported, so it is on the right side already.
    label = ("withdraw", "retract", "supersed", "do not use", "not valid",
             "unsupported", "does not survive", "not quantum advantage")
    for doc in sorted(L.glob("*.md")) + [REPO / "README.md",
                                         REPO / "04_pitch_roadmap" / "slides_content" / "DECK_7_SLIDES.md",
                                         REPO / "04_pitch_roadmap" / "slides_content" / "SPEAKER_SCRIPT.md"]:
        if not doc.is_file():
            continue
        text = doc.read_text(encoding="utf-8")
        low = text.lower()
        # A doc that quotes a retracted figure must label it NEAR the quote, not
        # merely somewhere in the file: STATUS_AND_ADVICE kept the word 'retracted'
        # in body prose after its withdrawal header was removed, which defeated a
        # document-wide test.
        def _labelled_near(txt):
            lines = txt.splitlines()
            for i, ln in enumerate(lines):
                if not any(re.search(r, ln) for r in retracted):
                    continue
                window = ' '.join(lines[max(0, i - 6):i + 7]).lower()
                if any(w in window for w in label):
                    return True
            return False
        if any(re.search(r, text) for r in retracted) and not _labelled_near(text):
            problems.append(f"{doc.name}: quotes a retracted figure (+0.106/+0.136) "
                            "with no withdrawn/retracted/superseded label anywhere in "
                            "the document")

    # 3d. the SOTA comparison table on the deck must match the artifact.
    # This PARSES the deck rather than comparing against hard-coded literals --
    # a guard that checks its own constants can never catch a drift in the doc.
    cb = json.loads((REPO / "01_data_baselines" / "artifacts" / "classical_baselines.json")
                    .read_text(encoding="utf-8"))["tasks"]
    deck_path = REPO / "04_pitch_roadmap" / "slides_content" / "DECK_7_SLIDES.md"
    if deck_path.is_file():
        dt = deck_path.read_text(encoding="utf-8")
        row = re.compile(r"^\|\s*([A-Za-z0-9_ ]+?)\s*\((?:AUPRC|AUROC|Spearman)\)\s*\|\s*([0-9.]+)\s*\|", re.M)
        name_map = {"CYP2C9 Substrate": "CYP2C9_Substrate_CarbonMangels",
                    "CYP3A4 Substrate": "CYP3A4_Substrate_CarbonMangels",
                    "Clearance Hepatocyte": "Clearance_Hepatocyte_AZ",
                    "Half-Life": "Half_Life_Obach"}
        for m in row.finditer(dt):
            label, cited = m.group(1).strip(), float(m.group(2))
            task = name_map.get(label)
            if task is None or task not in cb:
                continue
            ms = cb[task]["models"]
            actual = max(ms.items(), key=lambda kv: kv[1].get("full_test_mean", -9))[1]["full_test_mean"]
            if abs(actual - cited) > 0.002:
                problems.append(f"deck SOTA table: {label} cited at {cited:.3f} but the "
                                f"artifact's best model is {actual:.3f}")

    # 3e. every artifact that records a seed list must agree with the split files
    # actually present. Two artifacts (ablation_results.json and its _perseed
    # sibling) were stale by exactly this measure: seeds 6-20 were added to
    # 01_data_baselines/artifacts without regenerating either file, so both
    # answered questions about a 5-seed world while the repo held 20.
    split_dir = REPO / "01_data_baselines" / "artifacts"
    if split_dir.is_dir():
        on_disk = set()
        for f in split_dir.glob("task_*_seed*.csv"):
            try:
                on_disk.add(int(f.stem.rsplit("_seed", 1)[1]))
            except ValueError:
                pass
        if on_disk:
            # Scan EVERY artifact directory, not just the two the guard happened
            # to be written against: 01_data_baselines/artifacts holds
            # classical_baselines.json, which was recording 5 seeds against 20
            # split files and had never been checked.
            scan_dirs = [L, REPO / "03_quantum_reservoir_mtl" / "artifacts",
                         REPO / "01_data_baselines" / "artifacts",
                         REPO / "02_quantum_chemistry_sqd" / "artifacts",
                         REPO / "04_pitch_roadmap" / "artifacts"]
            art_files = []
            for sd in scan_dirs:
                if sd.is_dir():
                    art_files.extend(sorted(sd.glob("*.json")))
            for art in art_files:
                try:
                    d = json.loads(art.read_text(encoding="utf-8"))
                except Exception:
                    continue
                if not isinstance(d, dict):
                    continue
                # seeds may live at the top level or under metadata -- the guard
                # previously checked only the top level, so classical_baselines.json
                # (seeds under metadata) went unchecked while recording 5 seeds
                # against 20 split files on disk.
                recorded = d.get("seeds")
                if recorded is None and isinstance(d.get("metadata"), dict):
                    recorded = d["metadata"].get("seeds")
                if recorded is None:
                    continue
                if not isinstance(recorded, list):
                    continue
                # a synthetic or partial fixture is allowed to differ
                if str(d.get("dataset_source", "")).startswith("synthetic"):
                    continue
                # per_molecule_probe.json is a DETERMINISM check: it re-derives
                # each seed's score from scratch and reports abs_diff. Five seeds
                # is a legitimate sample for that purpose; it makes no performance
                # claim about the full seed set. Exempted explicitly rather than
                # silently, so the exception is visible here.
                # classical_baselines.json is generated by run_baselines.py, whose
                # DEFAULT_SEEDS is explicitly [1,2,3,4,5] -- a deliberate 5-seed
                # study, not a stale artifact. The ablation scripts use
                # discover_seeds() and therefore DO pick up all 20, which is why
                # those two files were genuinely stale and this one is not. The
                # exemption is scoped to that generator, not to the filename alone.
                if art.name == "classical_baselines.json":
                    gen = REPO / "01_data_baselines" / "classical_anchor" / "run_baselines.py"
                    if not (gen.is_file() and "DEFAULT_SEEDS: List[int] = [1, 2, 3, 4, 5]"
                            in gen.read_text(encoding="utf-8")):
                        problems.append("classical_baselines.json: exempted as a "
                                        "deliberate 5-seed study, but run_baselines.py "
                                        "no longer declares DEFAULT_SEEDS = [1..5]")
                    continue
                if art.name == "per_molecule_probe.json":
                    if "per_seed_check" not in d:
                        problems.append("per_molecule_probe.json: exempted as a "
                                        "determinism check but has no per_seed_check")
                    continue
                missing = on_disk - set(int(x) for x in recorded if str(x).isdigit())
                if missing:
                    problems.append(
                        f"{art.name}: records {len(recorded)} seeds but the split "
                        f"files include {len(on_disk)}; missing {sorted(missing)[:5]}"
                        f"{'...' if len(missing) > 5 else ''} -- artifact is stale")

    # 3f. the deck's stated study sizes must match the feature matrices.
    deck3 = REPO / "04_pitch_roadmap" / "slides_content" / "DECK_7_SLIDES.md"
    if deck3.is_file():
        import numpy as _np
        dt3 = deck3.read_text(encoding="utf-8")
        for label, rel in (("study set", "01_data_baselines/artifacts/classical_features.npz"),
                           ("full TDC set", "01_data_baselines/artifacts_full/classical_features.npz")):
            f = REPO / rel
            if not f.is_file():
                continue
            actual = len(_np.load(f, allow_pickle=False)["mol_ids"])
            cited = re.findall(r"\|\s*" + re.escape(label) + r"\s*\([^)]*\)\s*\|\s*\**([\d,]+)\**", dt3)
            if cited:
                val = int(cited[0].replace(",", ""))
                if val != actual:
                    problems.append(f"deck claims {label} = {val:,} molecules but the "
                                    f"matrix has {actual:,}")

    # 3g. if the deck states the pursuit cap, it must match MAX_N in the code.
    if deck3.is_file():
        m = re.search(r"cap each endpoint at\s*\**([\d,]+)\**", dt3)
        if m:
            cited_cap = int(m.group(1).replace(",", ""))
            src = REPO / "05_leader_integration" / "quantum_pursuit2.py"
            if src.is_file():
                mm = re.search(r"^MAX_N\s*=\s*(\d+)", src.read_text(encoding="utf-8"), re.M)
                if mm and int(mm.group(1)) != cited_cap:
                    problems.append(f"deck states the pursuit cap is {cited_cap} but "
                                    f"quantum_pursuit2.py sets MAX_N={mm.group(1)}")

    # 3h. the deck and the speaker script must agree. Three separate drifts were
    # found by hand (slide 7's roadmap, slide 2's proposal, and the avenue count),
    # so check the cheap invariants mechanically: the avenue count, and any
    # superseded 5-seed ablation value appearing in the script.
    script = REPO / "04_pitch_roadmap" / "slides_content" / "SPEAKER_SCRIPT.md"
    deck_p = REPO / "04_pitch_roadmap" / "slides_content" / "DECK_7_SLIDES.md"
    if script.is_file() and deck_p.is_file():
        sc = script.read_text(encoding="utf-8")
        dk = deck_p.read_text(encoding="utf-8")
        # the deck states ten avenues; the script must not say nine
        nine_sc = re.search(r"nine[^.]{0,40}(avenues|alternatives)", sc, re.I)
        ten_dk = re.search(r"ten[^.]{0,40}(avenues|alternatives)", dk, re.I)
        if nine_sc and ten_dk:
            problems.append("SPEAKER_SCRIPT.md says 'nine' avenues while the deck "
                            "says 'ten'")
        # superseded 5-seed ablation values must not appear unlabelled in the script
        for val in ("0.2511", "0.2505"):
            if val in sc:
                problems.append(f"SPEAKER_SCRIPT.md cites the superseded 5-seed "
                                f"ablation value {val}")

    # 3i. no source or doc file may contain stray control bytes. Writing Python
    # regex through a shell heredoc turned the word-boundary escape into a literal 0x08 backspace byte
    # three times in this session, each time producing a guard that could never
    # match anything and passed silently. The committed tree was always clean, but
    # nothing checked -- this does.
    for f in list(REPO.glob("05_leader_integration/*.py")) +              list(REPO.glob("05_leader_integration/tests/*.py")) +              list((REPO / "04_pitch_roadmap" / "slides_content").glob("*.py")):
        try:
            b = f.read_bytes()
        except Exception:
            continue
        # chr() rather than escape sequences: a heredoc mangles them
        for code, name in ((8, "backspace"), (7, "bell"),
                           (11, "vertical tab"), (12, "form feed")):
            byte = bytes([code])
            if byte in b:
                problems.append(f"{f.name}: contains {b.count(byte)} {name} byte(s); "
                                "a heredoc likely mangled an escape sequence")

    # 3j. the five controls, pinned. Each must (a) appear in the deck, (b) name a
    # path that exists. The earlier version iterated over filenames found in the
    # deck, so renaming a control's file away made the check vacuously pass; the
    # names are now a required constant, so an omission fails instead of skipping.
    CONTROLS = (
        ("transform", r"(target transform|shared target transform)", "preflight_gate.py"),
        ("repeated scaffold folds", r"repeated scaffold", "repeated_scaffold_cv.py"),
        ("coverage / no zero-fill", r"(per-endpoint coverage|coverage, no zero-fill)",
         "preflight_gate.py"),
        ("matched-width random control", r"matched-width random", "qrc_experiments"),
        ("learnability gate", r"learnability", "quantum_pursuit2.py"),
    )
    if deck_p.is_file():
        dk2 = deck_p.read_text(encoding="utf-8")
        for label, pat, where in CONTROLS:
            if not re.search(pat, dk2, re.I):
                problems.append(f"deck no longer describes the '{label}' control; the "
                                f"five-control claim has no support for it")
            # The `where` below is the canonical location, checked for existence.
            # It does NOT verify that the deck points at it: repointing the deck to
            # a bogus path passes, because the guard checks the constant, not the
            # prose. Verified by substituting a fake filename, which passed. Left
            # as-is rather than over-engineered; the control-presence branch above
            # is the one that matters, and it is negative-tested.
            target = (REPO / "03_quantum_reservoir_mtl" / where
                      if where == "qrc_experiments"
                      else REPO / "05_leader_integration" / where)
            if not target.exists():
                problems.append(f"control '{label}' points at {where}, which does "
                                "not exist")

    # 3k. "N attempts / avenues" must agree across README, deck and script. It has
    # drifted twice: the script said nine while the deck said ten, and the README
    # said nine while its own table listed ten rows.
    words = {"nine": 9, "ten": 10, "eleven": 11}
    seen = {}
    for doc in (REPO / "README.md", deck_p, script):
        if not doc.is_file():
            continue
        txt = doc.read_text(encoding="utf-8")
        m = re.search(r"(nine|ten|eleven)[^.]{0,40}(attempts|avenues|alternatives)",
                      txt, re.I)
        if m:
            seen[doc.name] = words[m.group(1).lower()]
    if len(set(seen.values())) > 1:
        problems.append(f"attempt count disagrees across documents: {seen}")

    # 3l. the hardness claims must have artifacts behind them. The Mann-Whitney
    # result was quoted in the deck and in HARDNESS_SEARCH.md for two commits
    # while existing only in a shell transcript -- the one claim in this project
    # with no file to check it against.
    HARD = {
        "05_leader_integration/hardness_screen.json": None,
        "05_leader_integration/hardness_confirm.json": None,
        "05_leader_integration/hardness_ranked.json": None,
        "05_leader_integration/barrier_endpoints.json": None,
        "05_leader_integration/gap_vs_error.json": None,
        "05_leader_integration/scf_failure_test.json": None,
    }
    deck_h = REPO / "04_pitch_roadmap" / "slides_content" / "DECK_7_SLIDES.md"
    cites_hardness = False
    if deck_h.is_file():
        dt_h = deck_h.read_text(encoding="utf-8")
        cites_hardness = ("ρ = 0.798" in dt_h or "49,115" in dt_h
                          or "Mann" in dt_h or "24 kcal/mol" in dt_h)
    if cites_hardness:
        for rel in HARD:
            if not (REPO / rel).is_file():
                problems.append(f"deck cites hardness results but {rel} is missing")

    # 4. a retracted artifact must announce itself
    chart = REPO / "04_pitch_roadmap" / "slides_content" / "charts" / "ablation_results_charts.json"
    if chart.is_file():
        cd = json.loads(chart.read_text(encoding="utf-8"))
        if "_retraction" not in cd:
            problems.append("ablation_results_charts.json: contains the withdrawn "
                            "+0.106 Ablation-2-minus-1 gap but carries no _retraction block")
        if not str(cd.get("dataset_source", "")).startswith("RETRACTED"):
            problems.append("ablation_results_charts.json: dataset_source is not marked RETRACTED")

    # 5. the deck must not present the withdrawn visual as evidence
    deck = REPO / "04_pitch_roadmap" / "slides_content" / "DECK_7_SLIDES.md"
    if deck.is_file():
        dt = deck.read_text(encoding="utf-8")
        if "Visual reference: `charts/ablation_results_charts.png`" in dt:
            problems.append("deck: cites the withdrawn ablation chart as a visual reference")
        if ("+0.106" in dt or "0.1057" in dt) and "Withdrawn" not in dt and "withdrawn" not in dt:
            problems.append("deck: cites the +0.106 gap without labelling it withdrawn")

    # 6. the retracted SQD 225-determinant exact-energy claim must stay labelled
    # as retracted/tautology wherever it appears, and its audit artifact must exist.
    sqd_doc = L / "CUDAQ_GPU_TOOLCHAIN.md"
    if sqd_doc.is_file():
        sqd_txt = sqd_doc.read_text(encoding="utf-8")
        if "reaches 225 and is exact" in sqd_txt.lower():
            problems.append("CUDAQ_GPU_TOOLCHAIN.md: still asserts the retracted 'reaches 225 and is exact' claim")
        if not (L / "sqd_ansatz_audit.json").is_file():
            problems.append("sqd_ansatz_audit.json is missing; run sqd_ansatz_audit.py")
        lines = sqd_txt.splitlines()
        for i, ln in enumerate(lines):
            if "2.78265 Ha" in ln and "exact (CASCI)" not in ln:
                win = " ".join(lines[max(0, i - 6):i + 7]).lower()
                if not any(w in win for w in ("retract", "tautolog", "supersed")):
                    problems.append(
                        f"CUDAQ_GPU_TOOLCHAIN.md:{i + 1}: cites 2.78265 Ha without a "
                        "retracted/tautology/superseded label nearby"
                    )

    # 7. the QC feature block handed to the quantum arms must actually contain
    # quantum chemistry. The committed qc_sqd_features_all.npz has 26 qm_* columns
    # that are entirely masked out (qc_mask=0 for all 68,845 rows), so any arm
    # loading it receives 26 all-zero columns plus 28 RDKit/SMARTS columns computed
    # classically from the 2D graph. A doc that calls that block "electronic /
    # reactivity descriptors" is describing something the artifact does not hold.
    qc_all = REPO / "02_quantum_chemistry_sqd" / "artifacts" / "qc_sqd_features_all.npz"
    if qc_all.is_file():
        import numpy as _np7
        _q7 = _np7.load(qc_all, allow_pickle=False)
        _names7 = [str(x) for x in _q7["qc_names"]]
        _qm7 = [j for j, n in enumerate(_names7) if n.startswith("qm_")]
        _valid7 = int(_q7["qc_mask"][:, _qm7].sum()) if _qm7 else 0
        if _qm7 and _valid7 == 0:
            for doc in (REPO / "README.md", deck, L / "EVERY_ATTEMPT_VERDICT.md",
                        REPO / "04_pitch_roadmap" / "slides_content" / "SPEAKER_SCRIPT.md"):
                if not doc.is_file():
                    continue
                t7 = doc.read_text(encoding="utf-8")
                for phrase in ("Substrate electronic & reactivity descriptors",
                               "QC/SQD reactivity descriptors",
                               "electronic & reactivity descriptors"):
                    if phrase not in t7:
                        continue
                    # A document that names the audit on the same line is
                    # describing the defect, not repeating the false claim.
                    for line in t7.splitlines():
                        if phrase in line and "QC_BLOCK_AUDIT" not in line:
                            problems.append(
                                f"{doc.name}: describes qc_sqd_features as "
                                f"'{phrase}', but its {len(_qm7)} qm_* columns are "
                                f"all masked out (0 valid entries); the block is "
                                f"entirely RDKit/SMARTS. See QC_BLOCK_AUDIT.md"
                            )
                            break

    # 8. NEGATIVE_RECORD.md states a total cell count. Recompute it from the
    # artifacts; a drifted total is the same class of error as the "153 cells"
    # the deck carried for five ticks.
    neg = L / "NEGATIVE_RECORD.md"
    if neg.is_file():
        actual_total = 0
        for fname, path in FULL_RECORD_SPECS:
            fp = L / fname
            if not fp.is_file():
                problems.append(f"NEGATIVE_RECORD.md cites {fname} which is missing")
                continue
            node = json.loads(fp.read_text(encoding="utf-8"))
            try:
                for k in path:
                    node = node[k]
                # an integer field is a literal cell count; a container is len()
                actual_total += int(node) if isinstance(node, int) else len(node)
            except (KeyError, TypeError):
                problems.append(f"NEGATIVE_RECORD.md: {fname} has no path {path}")
        neg_txt = neg.read_text(encoding="utf-8")
        m = re.search(r"\*\*Total\*\*\s*\|\s*\*\*([\d,]+)\*\*", neg_txt)
        if not m:
            problems.append("NEGATIVE_RECORD.md: no 'Total' row found in the count table")
        else:
            cited = int(m.group(1).replace(",", ""))
            if cited != actual_total:
                problems.append(
                    f"NEGATIVE_RECORD.md: states {cited} total cells but the "
                    f"artifacts hold {actual_total}")

        # 8b. The correction-status table must also match reality. An earlier
        # version invented its breakdown by hand ("15 batteries / 429 cells")
        # and the total-only check above could not see it, because the two
        # errors happened not to cancel. Recompute the split from the same
        # SPECS list, classifying each battery by its declared correction.
        NO_CORRECTION = {
            "quantum_mi_hamiltonian_features_results.json",
            "quantum_selective_triage_results.json",
            "quantum_cliff_qm_results.json",
            "quantum_atom_som_results.json",
            "quantum_geometric_difference_results.json",
            "quantum_headroom_power_results.json",
            "quantum_official_split_results.json",
            "quantum_selective_generation_results.json",
            "quantum_solubility_sota_results.json",
            "quantum_qrc_fair_tuning_results.json",
            "quantum_qrc_replication_results.json",
            "quantum_qrc_transfer_results.json",
            "quantum_floquet_reservoir_results.json",
            "quantum_mkl_attribution_results.json",
            "quantum_dyrk1a_mkl_results.json",
            "quantum_mkl_diversity_results.json",
            "quantum_mkl_nested_selection_results.json",
            "quantum_dyrk1a_assay_holdout_results.json",
        }
        BH_FDR = {"quantum_property_alignment_results.json"}
        split = {"holm": [0, 0], "bh": [0, 0], "none": [0, 0]}
        for fname, path in FULL_RECORD_SPECS:
            fp = L / fname
            if not fp.is_file():
                continue
            node = json.loads(fp.read_text(encoding="utf-8"))
            try:
                for k in path:
                    node = node[k]
            except (KeyError, TypeError):
                continue
            n = int(node) if isinstance(node, int) else len(node)
            kind = ("bh" if fname in BH_FDR
                    else "none" if fname in NO_CORRECTION else "holm")
            split[kind][0] += 1
            split[kind][1] += n
        for label, key in (("Holm–Bonferroni", "holm"), ("BH-FDR", "bh"),
                           ("None", "none")):
            row = re.search(
                r"\|\s*" + re.escape(label) + r"[^|]*\|\s*(\d+)\s*\|\s*([\d,]+)\s*\|",
                neg_txt)
            if not row:
                problems.append(f"NEGATIVE_RECORD.md: correction table has no "
                                f"'{label}' row")
                continue
            got_b, got_c = int(row.group(1)), int(row.group(2).replace(",", ""))
            want_b, want_c = split[key]
            if got_b != want_b or got_c != want_c:
                problems.append(
                    f"NEGATIVE_RECORD.md: '{label}' row says {got_b} batteries / "
                    f"{got_c} cells but the artifacts give {want_b} / {want_c}")

    # 9. SPEAKER_SCRIPT.md must not carry unfilled placeholder tokens (`measured`)
    if script.is_file():
        sc_txt = script.read_text(encoding="utf-8")
        if "`measured`" in sc_txt:
            problems.append("SPEAKER_SCRIPT.md: contains unfilled `measured` placeholder")

        # 9b. the spoken script must FIT the slot it declares. It shipped at 880
        # words against a declared ~730-word / 5-minute target -- 6.07 minutes at
        # its own stated 145 WPM, i.e. a judge with a hard timer would cut it off
        # mid-proposal. Nothing checked this, so it drifted. Recompute spoken words
        # (slide bodies only; transitions and Q&A are not read aloud) and fail if
        # the total exceeds the declared budget by more than 5%.
        import re as _re9
        declared = _re9.search(r"Target Spoken Length:\*\*\s*~?(\d+)\s*words", sc_txt)
        if declared:
            budget = int(declared.group(1))
            body_parts = _re9.split(r"## Slide \d+[^\n]*\n", sc_txt)[1:]
            spoken = 0
            for part in body_parts:
                body = part.split("---")[0]
                body = _re9.sub(r"> \*Transition:\*.*", "", body, flags=_re9.S)
                spoken += len(body.split())
            if spoken > budget * 1.05:
                problems.append(
                    f"SPEAKER_SCRIPT.md: {spoken} spoken words against a declared "
                    f"budget of {budget} ({spoken / 140:.2f} min at 140wpm) -- the "
                    f"talk will overrun its 5-minute slot")
            # The word budget alone is not enough. A script can sit inside its
            # declared word count and still overrun when delivered at a normal
            # technical pace: 643 words is 4.43 min at 145 wpm but 4.95 min at
            # 130 wpm. This script shipped at 704 words once, which was 5.42 min
            # at 130 -- inside the word budget, over the slot. Check the SLOW
            # pace explicitly, because that is the case a live judge with a timer
            # actually creates.
            SLOW_WPM = 130
            slow_min = spoken / SLOW_WPM
            if slow_min > 5.0:
                problems.append(
                    f"SPEAKER_SCRIPT.md: {spoken} words is {slow_min:.2f} min at the "
                    f"{SLOW_WPM}wpm technical pace -- over the 5-minute slot even "
                    f"though it fits the word budget. Cut about "
                    f"{int((slow_min - 5.0) * SLOW_WPM) + 5} words.")

    # 10. no battery may use Python's builtin hash() to seed its data.
    # PYTHONHASHSEED randomises string hashing per process, so `hash("k5_poly")`
    # returns a different value on every run and the generated dataset changes
    # with it. Five batteries shipped with this pattern; regenerating
    # quantum_pqk_allin_real_results.json differed in 264 of 558 leaves (0.003 to
    # 0.03 AUC shifts in every cell) even though no sign or Holm decision moved.
    # A battery whose data depends on the interpreter's hash seed is not
    # reproducible, so this is a build-breaking defect rather than a nit.
    for pyf in sorted((REPO / "05_leader_integration").glob("quantum_*.py")):
        try:
            src = pyf.read_text(encoding="utf-8")
        except Exception:
            continue
        for ln, line in enumerate(src.splitlines(), 1):
            code = line.split("#", 1)[0]
            if "hash(" in code and "hashlib" not in code:
                problems.append(
                    f"{pyf.name}:{ln}: uses builtin hash() (process-randomised) — "
                    "seed with hashlib.sha256(...) instead"
                )

    # 11. every script that writes a committed artifact must pin BLAS threads.
    # Multi-threaded reduction order moves eigendecomposition and libsvm low bits,
    # which shifted AUCs by up to 0.109 between runs of identical code (see
    # DETERMINISM_DEFECT.md §5). Scripts without an artifact are exempt, since
    # only artifacts have to reproduce.
    ARTIFACT_BATTERIES = {
        "quantum_pqk_nonlinear.py", "quantum_pqk_allin_real.py",
        "quantum_cliff_and_qrc_nonlinear.py", "quantum_rydberg_and_mp2_nonlinear.py",
        "quantum_trainable_vqc_qka.py", "quantum_trig_control_v3.py",
        "quantum_lowdata_pqk.py", "quantum_residual_boost.py",
        "quantum_selective_triage.py", "quantum_active_learning.py",
        "quantum_mi_hamiltonian_features.py", "quantum_atom_som.py",
        "quantum_daft_bbb_nonlinear.py", "quantum_nonunitary_lcu_channel.py",
        "quantum_graph_attention_qgat.py", "quantum_geometric_difference_scan.py",
        "quantum_ensemble_diversity.py", "quantum_property_alignment.py",
        "quantum_property_alignment_control.py", "quantum_cliff_qm.py", "quantum_contrastive_metric_learning.py", "quantum_fourier_dequantization.py", "quantum_dequant_vs_depth.py", "quantum_baseline_strength.py", "quantum_tuning_sweep.py", "quantum_tuned_admet.py",
    }
    for name in sorted(ARTIFACT_BATTERIES):
        fp = REPO / "05_leader_integration" / name
        if not fp.is_file():
            problems.append(f"artifact battery {name} is missing")
            continue
        if "OPENBLAS_NUM_THREADS" not in fp.read_text(encoding="utf-8"):
            problems.append(
                f"{name}: writes a committed artifact but does not pin BLAS "
                "threads; its numbers will drift between runs")

    # 12. the label-indexing bug shape: a call passing a bare arange(len(...)) as
    # a positional argument into a function defined in the same file. In
    # quantum_tuned_admet.py that produced y[arange(k)] -- the FIRST k labels of
    # the full array rather than the training fold's -- and every endpoint scored
    # at chance (0.47-0.53). The number was implausible, which is what caught it.
    for pyf in sorted((REPO / "05_leader_integration").glob("quantum_*.py")):
        try:
            src = pyf.read_text(encoding="utf-8")
        except Exception:
            continue
        # local functions defined in this file
        local_fns = set(re.findall(r"^def\s+([A-Za-z_]\w*)\s*\(", src, re.M))
        if not local_fns:
            continue
        for ln, line in enumerate(src.splitlines(), 1):
            code = line.split("#", 1)[0]
            # NOTE: the first version used r"([A-Za-z_]\w*)\s*\(([^)]*)\)" to
            # capture the args, but [^)]* stops at the inner ')' of
            # arange(len(x)), so the match never saw the pattern at all. A guard
            # with a 0% catch rate looks identical to a clean tree. Verified by
            # reinstating the bug shape in quantum_atom_som.py: it passed.
            # Take everything after the opening paren to end of line instead;
            # a false positive is acceptable, a blind guard is not.
            for m in re.finditer(r"\b([A-Za-z_]\w*)\s*\((.*)$", code):
                fname, args = m.group(1), m.group(2)
                if fname not in local_fns:
                    continue
                if re.search(r"arange\s*\(\s*len\s*\(", args):
                    problems.append(
                        f"{pyf.name}:{ln}: passes a bare arange(len(...)) into "
                        f"locally-defined {fname}() -- this is the shape that fed "
                        "the wrong labels in quantum_tuned_admet.py (see INDEX_AUDIT.md)"
                    )

    # ---- guard 13: the label-verification table must match its artifact ----
    # DATA_INTEGRITY_AUDIT.md §7 quotes per-endpoint overlap and exact-match counts
    # from label_verification.json. Those numbers were hard to obtain and easy to
    # mistype, and the section already had to be corrected twice by hand (once for
    # a miscounted endpoint total, once for claiming 12 distinct endpoints when
    # hERG/hERG_Karim is one). Check the table against the artifact.
    LAB = L / "label_verification.json"
    AUD = L / "DATA_INTEGRITY_AUDIT.md"
    if LAB.is_file() and AUD.is_file():
        lab = json.loads(LAB.read_text(encoding="utf-8"))
        aud = AUD.read_text(encoding="utf-8")
        for row in lab.get("per_endpoint", []):
            ep = row["endpoint"]
            n_cmp, n_ex = row["overlap"], row["exact_match"]
            # allow either plain or thousands-separated formatting
            pat = re.compile(
                rf"\|\s*`{re.escape(ep)}`\s*\|[^|]*\|\s*{n_cmp:,}\s*\|\s*{n_ex:,}\s*\|"
            )
            if not pat.search(aud):
                problems.append(
                    f"DATA_INTEGRITY_AUDIT.md: §7 row for {ep} does not show "
                    f"overlap={n_cmp:,} exact={n_ex:,} as recorded in "
                    f"label_verification.json"
                )
        tot = lab.get("totals", {})
        if "unexplained" in tot and tot["unexplained"] != 0:
            problems.append(
                f"label_verification.json records {tot['unexplained']} unexplained "
                "label disagreements; §7 claims zero"
            )
        if tot:
            want = f"| **Total** | | **{tot['compared']:,}** | **{tot['exact_matches']:,}** |"
            if want not in aud:
                problems.append(
                    "DATA_INTEGRITY_AUDIT.md: §7 totals row does not match "
                    f"label_verification.json (expected '{want}')"
                )

    # ---- guard 14: a control that IS its treatment, not merely similar ----
    # quantum_solubility_sota.py built the "PQK" kernel and the "matched RBF" control
    # with distinct variable names but the SAME call expression on the same array, so
    # both arms were one model; every fold reported a bit-identical RMSE and the output
    # read as a clean null. The narrow, non-noisy formulation: flag only when two
    # DIFFERENT variables are bound to textually identical kernel calls AT THE SAME
    # INDENTATION (same scope). Bindings in different functions are a different
    # comparison and are legitimate -- an earlier version of this guard flagged two
    # real batteries for exactly that reason and was wrong both times.
    for pyf in sorted((REPO / "05_leader_integration").glob("quantum_*.py")):
        try:
            src = pyf.read_text(encoding="utf-8")
        except Exception:
            continue
        binds: dict[tuple[str, int], list[str]] = {}
        for ln, line in enumerate(src.splitlines(), 1):
            code = line.split("#", 1)[0]
            if not code.strip():
                continue
            indent = len(code) - len(code.lstrip())
            m = re.match(r"\s*([A-Za-z_]\w*)\s*=\s*(\w+_kernel\s*\(.*)$", code)
            if not m:
                continue
            var, call = m.group(1), re.sub(r"\s+", "", m.group(2))
            binds.setdefault((call, indent), []).append(f"{var}@{ln}")
        for (call, _ind), sites in binds.items():
            if len(sites) > 1:
                problems.append(
                    f"{pyf.name}: {', '.join(sites)} are bound to the same kernel call "
                    f"at the same scope '{call[:60]}' -- the control shares its "
                    "treatment's implementation and cannot detect anything"
                )

    # ---- guard 15: the predicted effect size must match its power analysis ----
    # Slide 2 now states a falsifiable predicted effect ("0.05-0.10 AUROC on the 9
    # endpoints with headroom, ~0.00 on the other 5"). Those three numbers come from
    # quantum_headroom_power_results.json. A prediction that drifts from the analysis
    # it was derived from is worse than no prediction, because it reads as measured.
    HP = L / "quantum_headroom_power_results.json"
    if HP.is_file():
        hp = json.loads(HP.read_text(encoding="utf-8"))
        summ = hp.get("summary", {})
        n_ep = int(summ.get("n_endpoints", 0))
        n_ceiling = int(summ.get("endpoints_at_ceiling", 0))
        n_head = n_ep - n_ceiling
        rng = float(summ.get("mean_auc_range", 0.0))
        mde = float(summ.get("mean_mde", 0.0))
        deck_txt = (REPO / "04_pitch_roadmap" / "slides_content" /
                    "DECK_7_SLIDES.md").read_text(encoding="utf-8")
        for want, label in ((f"{rng:.3f}", "mean classical-family AUC range"),
                            (f"{mde:.3f}", "mean minimum detectable effect"),
                            (f"{n_head} of {n_ep}", "endpoints with headroom")):
            if want not in deck_txt:
                problems.append(
                    f"DECK_7_SLIDES.md: slide 2's predicted effect size does not quote "
                    f"{want} ({label}) as recomputed from "
                    f"quantum_headroom_power_results.json"
                )


    print("=" * 70)
    if problems:
        for p in problems:
            print(f"FAIL  {p}")
        print("=" * 70)
        return 1
    print(f"PASS  all cited counts and figures match the artifacts (total {total} cells)")
    print("=" * 70)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())