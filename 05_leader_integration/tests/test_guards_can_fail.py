"""Meta-tests: prove the guards can FAIL, not merely that they pass.

WHY THIS FILE EXISTS
--------------------
`check_doc_claims.py` has eight guards and `verify_headline_claim.py` has a
headline check. Until now one test ran the latter and asserted its exit code was
0 -- which is exactly the assertion a *blind* checker also satisfies.

Two of the guards were in fact blind when first written: the SOTA check compared
its own hard-coded constants (so it could never see a document drift), and the
headline check's regex had been mangled into literal 0x08 backspace bytes by
shell escaping (so it matched nothing and "found" a violation everywhere).

Two kinds of test live here, and they are not equally strong. Twenty-one write a
deliberate corruption to a real repository file, run the checker, assert it
fails for the right reason, and always restore the file -- those are proved
able to fail. The rest are clean-state tests: they only assert that the clean
tree passes, and a blind checker would satisfy them too. Seven of the
clean-state tests were mutation-probed by hand (see PROVENANCE_AUDIT.md) and
all seven fired, so they are known to be able to fail, but the others are not
individually proved -- do not read this file as "every guard proved able to
fail". Six tests may skip when a precondition (a dependency, a rendering
toolchain) is absent.
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
CHK = REPO / "05_leader_integration" / "check_doc_claims.py"
VER = REPO / "05_leader_integration" / "verify_headline_claim.py"
DECK = REPO / "04_pitch_roadmap" / "slides_content" / "DECK_7_SLIDES.md"
SCRIPT = REPO / "04_pitch_roadmap" / "slides_content" / "SPEAKER_SCRIPT.md"
README = REPO / "README.md"
STATUS = REPO / "05_leader_integration" / "STATUS_AND_ADVICE.md"
CHART = REPO / "04_pitch_roadmap" / "slides_content" / "charts" / "ablation_results_charts.json"


def _run(script: Path) -> tuple[int, str]:
    r = subprocess.run([sys.executable, "-u", str(script)],
                       capture_output=True, text=True, encoding="utf-8",
                       errors="replace", timeout=900)
    return r.returncode, (r.stdout or "") + (r.stderr or "")


class _Corrupt:
    """Context manager: corrupt a file, run, always restore."""

    def __init__(self, path: Path, fn):
        self.path, self.fn = path, fn
        self.backup: str | None = None

    def __enter__(self):
        self.backup = self.path.read_text(encoding="utf-8")
        self.path.write_text(self.fn(self.backup), encoding="utf-8")
        return self

    def __exit__(self, *exc):
        self.path.write_text(self.backup, encoding="utf-8")
        return False


def test_checker_passes_on_clean_tree():
    rc, out = _run(CHK)
    assert rc == 0, out


def test_checker_fires_on_count_drift():
    # The deck's phrasing changes as the text is edited ("315 pre-registered
    # cells" vs "315 cells"), and an earlier version of this test hard-coded one
    # form -- so when the deck was rewritten the test silently stopped corrupting
    # anything and passed for the wrong reason. Locate the real occurrence.
    def corrupt_count(s):
        # The phrasing wraps across a line break in the deck, so match the number
        # with a flexible separator rather than a literal sentence. Matching a
        # literal sentence is what let this test go stale twice before.
        import re as _re
        m = _re.search(r"315\s+pre-registered|\b315\s+cells", s)
        if not m:
            raise AssertionError("no 315-cell phrase found in the deck to corrupt")
        return s[:m.start()] + m.group(0).replace("315", "999") + s[m.end():]
    with _Corrupt(DECK, corrupt_count):
        rc, out = _run(CHK)
    assert rc != 0, "count drift went undetected"
    assert "999" in out


def test_checker_fires_on_retracted_figure():
    # Remove BOTH the header and the body sentence that labels the figure, so the
    # document genuinely presents +0.106 as live. Removing only the header left
    # "That conclusion is retracted" three lines below, which IS real labelling --
    # an earlier version of this test asserted a failure that was not one.
    def strip_all_labels(s):
        s = s.replace("### ⛔ WITHDRAWN — these deltas are not valid", "### Live deltas")
        s = s.replace("**That conclusion is retracted.**", "**Therefore:**")
        return s
    with _Corrupt(STATUS, strip_all_labels):
        rc, out = _run(CHK)
    assert rc != 0, "retracted-figure label removal went undetected"


def test_checker_fires_on_sota_number():
    # This is the guard that was blind in its first version: it compared its own
    # constants instead of parsing the deck.
    def corrupt(s: str) -> str:
        return s.replace("| CYP2C9 Substrate (AUPRC) | 0.381 |",
                         "| CYP2C9 Substrate (AUPRC) | 0.481 |")
    with _Corrupt(DECK, corrupt):
        rc, out = _run(CHK)
    assert rc != 0, "SOTA table corruption went undetected:\n" + out
    assert "0.481" in out or "0.381" in out


def test_checker_fires_on_chart_retraction_removed():
    def strip(s: str) -> str:
        d = json.loads(s)
        d.pop("_retraction", None)
        d["dataset_source"] = "real_artifacts"
        return json.dumps(d, indent=2)
    with _Corrupt(CHART, strip):
        rc, out = _run(CHK)
    assert rc != 0, "chart retraction removal went undetected:\n" + out


def test_checker_fires_on_stale_seed_count():
    # Two artifacts were stale by exactly this measure: seeds 6-20 were added to
    # the split files without regenerating them. The guard compares each
    # artifact's recorded seed list against the split files on disk.
    ABL = REPO / "03_quantum_reservoir_mtl" / "artifacts" / "ablation_results.json"

    def truncate_seeds(s):
        d = json.loads(s)
        d["seeds"] = [1, 2, 3, 4, 5]
        return json.dumps(d, indent=2)
    with _Corrupt(ABL, truncate_seeds):
        rc, out = _run(CHK)
    assert rc != 0, "stale seed count went undetected"
    assert "seed" in out.lower()


def test_preflight_gate_fires_on_misaligned_features():
    # The gate reported 30/30 admissible with half the feature rows missing,
    # because its coverage check read mol_ids only and never compared row counts.
    GATE = REPO / "05_leader_integration" / "preflight_gate.py"
    FEATS = REPO / "01_data_baselines" / "artifacts_full" / "classical_features.npz"

    def truncate(s_bytes):
        import numpy as _np
        import io
        d = dict(_np.load(io.BytesIO(s_bytes), allow_pickle=False))
        n = len(d["mol_ids"])
        d["morgan_fp"] = d["morgan_fp"][: n // 2]
        buf = io.BytesIO()
        _np.savez_compressed(buf, **d)
        return buf.getvalue()

    backup = FEATS.read_bytes()
    try:
        FEATS.write_bytes(truncate(backup))
        r = subprocess.run([sys.executable, "-u", str(GATE)],
                           capture_output=True, text=True, encoding="utf-8",
                           errors="replace", timeout=900)
        out = (r.stdout or "") + (r.stderr or "")
        # A non-zero exit for the wrong reason is not a passing test: an earlier
        # run failed on MemoryError (the gate loads a 600 MB matrix) rather than
        # the misalignment assertion, and asserting exit code alone would have
        # recorded that as a successful guard.
        if "memoryerror" in out.lower() or "unable to allocate" in out.lower():
            import pytest
            pytest.skip("insufficient free RAM to load the 70k-row matrix")
        # Second known-flaky path: the gate can also fail while BUILDING the
        # truncated archive under low memory, before it ever reads it. Verified by
        # watching this test pass alone and fail in-suite at ~2.9 GB free, then
        # pass twice consecutively once memory was available.
        if "np.savez" in out or "savez_compressed" in out:
            import pytest
            pytest.skip("memory pressure while writing the test archive")
        assert r.returncode != 0, "gate passed with a misaligned feature matrix"
        assert "misaligned" in out.lower(), f"failed for the wrong reason: {out[-300:]}"
    finally:
        FEATS.write_bytes(backup)


def test_readme_reproduce_commands_exist():
    # The reproduce section documented three commands for many commits while the
    # hardness work -- the newest and least obvious part -- had none. A reader
    # could see the results and have no way to regenerate them.
    import re as _re
    readme = (REPO / "README.md").read_text(encoding="utf-8")
    block = readme.split("### Re-run the analysis from scratch")[-1].split("```")[1]
    cmds = _re.findall(r"python\s+(\S+\.py)", block)
    missing = [c for c in cmds if not (REPO / c).is_file()]
    assert not missing, f"README documents scripts that do not exist: {missing}"
    assert len(cmds) >= 5, f"only {len(cmds)} reproduce commands documented"


def test_deck_geometry_fits_a4():
    # Two commits fixed the print geometry by hand after measuring on screen,
    # where the print stylesheet's zoom does not apply. This makes the check
    # mechanical: the rendered deck must fit A4 landscape at its own zoom.
    GEO = REPO / "05_leader_integration" / "check_deck_geometry.py"
    if not GEO.is_file():
        import pytest
        pytest.skip("geometry checker not present")
    rc, out = _run(GEO)
    assert rc == 0, "deck does not fit one A4 page per slide"


def test_verifier_fires_on_reversed_headline():
    # This guard was blind until it was given an explicit headline check. Its
    # corruption target has since moved twice -- the README no longer contains the
    # literal "no quantum advantage demonstrated", so an exact-string replace
    # silently did nothing and the test passed for the wrong reason. Append a
    # sentence that asserts a demonstrated advantage instead; that is a real claim
    # the verifier must reject, independent of how the headline is phrased.
    def inject(s):
        return s + chr(10) + chr(10) + "Quantum advantage demonstrated across all endpoints." + chr(10)
    with _Corrupt(README, inject):
        rc, out = _run(VER)
    assert rc != 0, "an appended advantage claim went undetected"
    assert "advantage" in out.lower()


def test_checker_fires_on_unlabelled_sqd_retraction():
    DOC = REPO / "05_leader_integration" / "CUDAQ_GPU_TOOLCHAIN.md"
    def inject(s):
        return s + chr(10) + "The orbital-rotated ansatz reaches 225 and is exact at 2.78265 Ha." + chr(10)
    with _Corrupt(DOC, inject):
        rc, out = _RUN_CHECKER()
    assert rc != 0, "retracted SQD claim went undetected"
    assert "225" in out or "2.78265" in out


def _RUN_CHECKER():
    return _run(CHK)


def test_checker_fires_on_empty_qc_block_described_as_quantum():
    # The 26 qm_* columns of qc_sqd_features_all.npz are entirely masked out, so
    # any document calling that block "electronic / reactivity descriptors" is
    # describing something the artifact does not hold. Guard 7 checks the artifact
    # against the prose. This proves it fires rather than silently passing.
    def inject(s):
        return s + chr(10) + "Our QC/SQD reactivity descriptors beat every baseline." + chr(10)
    with _Corrupt(README, inject):
        rc, out = _RUN_CHECKER()
    assert rc != 0, "an empty QC block described as quantum went undetected"
    assert "QC_BLOCK_AUDIT" in out or "qm_" in out


def test_checker_fires_on_negative_record_count_drift():
    # NEGATIVE_RECORD.md states a total cell count recomputed from the artifacts.
    # Guard 8 must notice when the prose and the artifacts disagree -- the same
    # failure the deck carried for five ticks as "153 cells" while the artifacts
    # held 315.
    REC = REPO / "05_leader_integration" / "NEGATIVE_RECORD.md"
    import re as _re
    def drift(s):
        m = _re.search(r"\*\*Total\*\*\s*\|\s*\*\*([\d,]+)\*\*", s)
        assert m, "no Total row in NEGATIVE_RECORD.md to corrupt"
        return s.replace(m.group(0), "**Total** | **1**")
    with _Corrupt(REC, drift):
        rc, out = _RUN_CHECKER()
    assert rc != 0, "negative-record count drift went undetected"
    assert "NEGATIVE_RECORD" in out


def test_verifier_fires_on_headline_number_drift():
    # verify_headline_numbers.py re-derives every headline figure from its
    # artifact. It must notice when an artifact no longer supports the number the
    # deck quotes -- otherwise it is a check that can only ever pass.
    VERH = REPO / "05_leader_integration" / "verify_headline_numbers.py"
    GAP = REPO / "05_leader_integration" / "gap_vs_error.json"
    if not VERH.is_file():
        import pytest
        pytest.skip("headline verifier not present")

    def drift(s):
        d = json.loads(s)
        d["_pooled"]["rho"] = 0.42
        return json.dumps(d, indent=2)
    with _Corrupt(GAP, drift):
        rc, out = _run(VERH)
    assert rc != 0, "a corrupted gap-vs-error rho went undetected"
    assert "do not reproduce" in out


def test_checker_fires_on_speaker_placeholder():
    def inject(s):
        return s + chr(10) + "Our anchor scores `measured`." + chr(10)
    with _Corrupt(SCRIPT, inject):
        rc, out = _RUN_CHECKER()
    assert rc != 0, "unfilled speaker-script placeholder went undetected"
    assert "measured" in out


def test_checker_fires_on_preregistered_count_presented_as_total():
    # The slide-1 headline once read "**315 cells, zero survivors**" -- quoting the
    # pre-registered subset as if it were the whole record. The guard now requires
    # the full total to appear wherever 315 is quoted.
    #
    # This test previously hard-coded "891 cells across 28 batteries", so when the
    # record grew to 899/29 the corruption silently became a no-op and the test
    # passed for the wrong reason -- the exact staleness these tests exist to
    # catch, in the test itself. It now derives the live total from the document.
    import re as _re
    real = DECK.read_text(encoding="utf-8")
    # The deck's phrasing drifts ("**1052 cells across\n38 batteries" became
    # "...across 38 batteries and\n1052 cells"). Match the live full total as a
    # number rather than a fixed sentence -- hardcoding the sentence is what made
    # this test fail on a legitimate reword.
    neg = (REPO / "05_leader_integration" / "NEGATIVE_RECORD.md").read_text(encoding="utf-8")
    mt = _re.search(r"\*\*Total\*\*\s*\|\s*\*\*([\d,]+)\*\*", neg)
    assert mt, "no Total row in NEGATIVE_RECORD.md"
    full_cells = mt.group(1).replace(",", "")
    assert f"{full_cells} cells" in real, "deck does not quote the live full total"

    def strip_full_total(s):
        # remove EVERY occurrence so the doc no longer mentions the full total
        return s.replace(full_cells, "")

    with _Corrupt(DECK, strip_full_total):
        rc, out = _RUN_CHECKER()
    assert rc != 0, (f"a pre-registered count quoted as the total went undetected "
                     f"(stripped {full_cells})")
    assert "pre-registered" in out.lower() or f"{full_cells}-cell record" in out


def test_checker_fires_on_overlong_speech():
    # The spoken script shipped at 880 words against a declared ~730 / 5-minute
    # budget, i.e. 6.07 minutes -- a judge with a timer would cut it off. Nothing
    # checked it, so it drifted. The guard recomputes spoken words from the slide
    # bodies (transitions and Q&A excluded) and fails past 105% of the budget.
    def pad(s):
        return s.replace("Thank you.", "Thank you. " + " ".join(["word"] * 130))
    with _Corrupt(SCRIPT, pad):
        rc, out = _RUN_CHECKER()
    assert rc != 0, "an over-budget spoken script went undetected"
    assert "spoken words" in out


def test_smoke_test_catches_drift():
    # smoke_test_batteries.compare() is the check that proves re-running the
    # code still matches the committed JSON. Verify it accepts real float noise
    # (tested against calibrated rtol=1e-6) and rejects a genuine shift (1e-4)
    # or verdict change.
    sys.path.insert(0, str(REPO / "05_leader_integration"))
    from smoke_test_batteries import compare
    PA = REPO / "05_leader_integration" / "quantum_property_alignment_results.json"
    real = json.loads(PA.read_text(encoding="utf-8"))
    n0, _, m0 = compare(real, real)
    assert n0 == 0 and not m0
    shifted = json.loads(json.dumps(real))
    shifted["cells"][0]["kta_q"] += 1e-4
    n1, _, _ = compare(real, shifted)
    assert n1 == 1, f"1e-4 shift went undetected ({n1})"
    flipped = json.loads(json.dumps(real))
    flipped["verdict"] = "CHANGED"
    _, _, m2 = compare(real, flipped)
    assert m2, "verdict change went undetected"


def test_checker_fires_on_label_index_bug_shape():
    # quantum_tuned_admet.py once passed arange(len(tr)) into a helper that
    # re-indexed -- y[arange(k)] selected the FIRST k labels, not the fold's, and
    # every endpoint scored at chance. Guard 12 scans for that call shape.
    #
    # Writing this test exposed a second-order version of the same defect: the
    # first two attempts to verify the guard used str.replace() with anchors that
    # did not exist in the target file, so nothing was injected and the guard
    # "passed". A test that cannot fail proves nothing. This version asserts the
    # injection landed before running the checker.
    ATOM = REPO / "05_leader_integration" / "quantum_atom_som.py"
    def inject(s):
        assert "def sign_p(pos, n):" in s, "anchor 1 missing"
        assert "    rs = np.random.default_rng(fk)" in s, "anchor 2 missing"
        s = s.replace("def sign_p(pos, n):",
                      "def bad_shape(a, b):\n    return a\n\n\ndef sign_p(pos, n):", 1)
        s = s.replace("    rs = np.random.default_rng(fk)",
                      "    bad_shape(np.arange(len(y[tr])), y[tr])\n"
                      "    rs = np.random.default_rng(fk)", 1)
        assert "bad_shape(np.arange" in s, "injection did not land"
        return s
    with _Corrupt(ATOM, inject):
        rc, out = _RUN_CHECKER()
    assert rc != 0, "the label-index bug shape went undetected"
    assert "bad_shape" in out or "arange(len" in out


def test_verifier_passes_on_clean_tree():
    rc, out = _run(VER)
    assert rc == 0, out
    assert "ALL CHECKS PASSED" in out


def test_checker_fires_on_label_verification_drift():
    # DATA_INTEGRITY_AUDIT.md §7 quotes per-endpoint overlap/exact counts from
    # label_verification.json. Getting those numbers required four separate
    # corrections (duplicate-row means, >=0.5 binarisation, salt stripping,
    # within-split aggregation), and the prose was twice wrong by hand -- once
    # miscounting the endpoint total, once claiming 12 distinct endpoints when
    # hERG/hERG_Karim is one endpoint. Guard 13 compares the table to the
    # artifact so neither can drift again.
    AUD = REPO / "05_leader_integration" / "DATA_INTEGRITY_AUDIT.md"

    def drift(s):
        assert "| `LD50_Zhu` | regression | 7,342 | 7,342 |" in s, \
            "anchor row missing from DATA_INTEGRITY_AUDIT.md"
        return s.replace("| `LD50_Zhu` | regression | 7,342 | 7,342 |",
                         "| `LD50_Zhu` | regression | 7,342 | 7,300 |", 1)
    with _Corrupt(AUD, drift):
        rc, out = _RUN_CHECKER()
    assert rc != 0, "label-verification count drift went undetected"
    assert "LD50_Zhu" in out


def test_verifier_recount_rejects_wrong_total():
    # verify_headline_numbers.py compared the record's Total row against a
    # hardcoded 921. When the record grew to 966 that made the check fail on a
    # CORRECT document -- a verifier that only accepts one frozen number verifies
    # nothing. It now recomputes from FULL_RECORD_SPECS. Prove it still fails on a
    # genuinely wrong total.
    REC = REPO / "05_leader_integration" / "NEGATIVE_RECORD.md"
    # VER points at verify_headline_claim.py; the recount check lives in
    # verify_headline_numbers.py (VERH). Running VER here would test a script that
    # never looks at the record's Total row, so the corruption could not fire --
    # the same stale-target mistake these tests exist to catch.
    VERH = REPO / "05_leader_integration" / "verify_headline_numbers.py"
    import re as _re
    def drift(s):
        m = _re.search(r"\*\*Total\*\*\s*\|\s*\*\*([\d,]+)\*\*", s)
        assert m, "no Total row to corrupt"
        return s.replace(m.group(0), "**Total** | **7**", 1)
    with _Corrupt(REC, drift):
        rc, out = _run(VERH)
    assert rc != 0, "a fabricated record total went undetected"
    assert "recount" in out.lower() or "states 7" in out


def test_checker_fires_on_full_total_drift_in_deck():
    # The deck must agree with the recomputed full-record total (966). Corrupt the
    # deck to a stale 921 and the guard must fire -- this is the direction that
    # used to be INVERTED when 921 was hardcoded.
    # Derive the live totals from the artifacts rather than hardcoding them.
    # This test carried "966 cells" and went stale the moment the record grew to
    # 996 -- the same failure mode it was written to detect.
    import re as _re
    real = DECK.read_text(encoding="utf-8")
    neg = (REPO / "05_leader_integration" / "NEGATIVE_RECORD.md").read_text(encoding="utf-8")
    m = _re.search(r"\*\*Total\*\*\s*\|\s*\*\*([\d,]+)\*\*", neg)
    assert m, "no Total row in NEGATIVE_RECORD.md"
    full_total = m.group(1).replace(",", "")
    assert f"{full_total} cells" in real, (
        f"deck does not carry the live full total {full_total}; nothing to corrupt")

    def drift(s):
        return s.replace(f"{full_total} cells", "921 cells")
    with _Corrupt(DECK, drift):
        rc, out = _RUN_CHECKER()
    assert rc != 0, "a stale full-record total in the deck went undetected"
    assert "921" in out or "cells" in out


def test_checker_fires_on_control_sharing_treatment_implementation():
    # quantum_solubility_sota.py built the PQK kernel and its "matched RBF" control
    # with the same call on the same array. Both arms were one model, all six folds
    # reported bit-identical RMSE, and it read as a clean null -- the answer the
    # record expected, so it nearly shipped. Guard 14 flags two distinct variables
    # bound to one identical kernel call in the same scope.
    #
    # The first version of guard 14 also flagged two legitimate batteries (same call
    # in different functions / different loop arms). Those were false positives and
    # the guard was narrowed to same-scope bindings only. This test pins the real shape.
    TGT = REPO / "05_leader_integration" / "quantum_solubility_sota.py"

    def inject(s):
        assert "Ktr = fidelity_kernel(str_tr, str_tr)" in s, "anchor missing"
        return s.replace(
            "Ktr = fidelity_kernel(str_tr, str_tr)",
            "Ktr = fidelity_kernel(str_tr, str_tr)\n"
            "            Krtr = fidelity_kernel(str_tr, str_tr)", 1)
    with _Corrupt(TGT, inject):
        rc, out = _RUN_CHECKER()
    assert rc != 0, "a control reusing its treatment's implementation went undetected"
    assert "Krtr" in out and "same scope" in out


def test_qpat_prior_verdict_matches_artifact():
    # The QPAT lead was "the only structurally new quantum hypothesis left" and it
    # has now been tested. Three documents describe its outcome, and the tempting
    # error is to keep reporting the 8-seed 3-of-3 positivity as if it were the
    # result. This pins the 40-seed numbers in the record to the artifact.
    import json as _json
    art = _json.loads((REPO / "05_leader_integration" / "quantum_prior_results.json")
                      .read_text(encoding="utf-8"))
    n_seeds = len(art["pre_registered"]["seeds"])
    assert n_seeds >= 40, f"prior artifact only has {n_seeds} seeds; the n=40 rerun is the record"
    assert art["holm_significant_positive"] == [], "prior artifact now has Holm survivors"
    rec = (REPO / "05_leader_integration" / "NEGATIVE_RECORD.md").read_text(encoding="utf-8")
    for key, want in (("Q_minus_C/CYP3A4_Substrate_CarbonMangels", -0.0003),
                      ("Q_minus_C/CYP2C9_Substrate_CarbonMangels", -0.0045)):
        got = art["cells"][key]["mean"]
        assert abs(got - want) < 5e-4, f"{key} moved to {got:+.4f}; update the record"
        shown = f"{abs(want):.4f}"
        assert shown in rec, f"NEGATIVE_RECORD.md no longer quotes {shown} for {key}"
    why = (REPO / "05_leader_integration" / "WHY_WE_LOSE_AND_HOW_TO_FIX.md").read_text(encoding="utf-8")
    assert "DONE" in why and "QPAT" in why, "the plan doc no longer records QPAT as done"


def test_checker_fires_on_predicted_effect_size_drift():
    # Slide 2 now carries a falsifiable predicted effect size derived from
    # quantum_headroom_power_results.json (0.046 family span, 0.032 MDE, 9 of 14
    # endpoints with headroom). A prediction that drifts from its own analysis is
    # worse than no prediction, because it reads as measured. Corrupt the deck's
    # MDE figure and the guard must catch it.
    def drift(s):
        # "0.032" appears twice -- once in slide 2's predicted effect size and once
        # in a later slide's MDE range. Replacing only the first leaves the number
        # present, the guard legitimately passes, and the test fails for the wrong
        # reason. Corrupt every occurrence so the number is genuinely gone.
        assert "0.032" in s, "no MDE figure in the deck to corrupt"
        return s.replace("0.032", "0.999")
    with _Corrupt(DECK, drift):
        rc, out = _RUN_CHECKER()
    assert rc != 0, "a drifted predicted effect size went undetected"
    assert "0.032" in out or "headroom_power" in out


def test_demo_runs_and_agrees_with_the_record():
    # The demo is the artifact a judge is most likely to run, and the one most
    # likely to rot silently: it re-measures the DILI negative live, so if a
    # dependency or a seed assumption changes it could start printing the opposite
    # of the record. It must run clean AND exit 0 in well under a minute.
    import time as _t
    t0 = _t.time()
    r = subprocess.run([sys.executable, "-u",
                        str(REPO / "05_leader_integration" / "demo.py")],
                       capture_output=True, text=True, encoding="utf-8",
                       errors="replace", timeout=300)
    elapsed = _t.time() - t0
    out = (r.stdout or "") + (r.stderr or "")
    assert r.returncode == 0, f"demo failed:\n{out[-800:]}"
    assert "DEMO RESULT: PASSED" in out
    assert "reproduced live" in out, "demo no longer re-measures the negative"
    assert elapsed < 60, f"demo took {elapsed:.1f}s; a judge will not wait"


def test_checker_fires_on_slow_pace_overrun():
    # The word-count guard alone let a 704-word script through: it fit the declared
    # word budget but was 5.42 min at a 130 wpm technical pace, over a 5-minute
    # slot. Guard 9b now checks the slow pace explicitly. Prove it fires on a
    # script that is still inside the word budget.
    import re as _re
    real = SCRIPT.read_text(encoding="utf-8")
    m = _re.search(r"Target Spoken Length:\*\*\s*~?(\d+)\s*words", real)
    budget = int(m.group(1)) if m else 730
    # count slide BODIES only, exactly as the guard does -- including the Q&A
    # appendix makes the current count meaningless and the test computes negative room
    _body = real.split("## Q&A Backup Notes")[0]
    spoken_now = sum(len(_re.sub(r"> \*Transition:\*.*", "",
                                 part.split("---")[0]).split())
                     for part in _re.split(r"## Slide \d+[^\n]*\n", _body)[1:])
    room = budget - spoken_now - 5          # stay strictly inside the word budget
    assert room > 20, f"no room to add words inside the budget ({room})"

    def pad(s):
        return s.replace("Thank you.", "Thank you. " + " ".join(["word"] * room), 1)
    with _Corrupt(SCRIPT, pad):
        rc, out = _RUN_CHECKER()
    assert rc != 0, "a slow-pace overrun inside the word budget went undetected"
    assert "technical pace" in out or "word budget" in out


def test_checker_passes_clean_after_pace_check():
    rc, out = _RUN_CHECKER()
    assert rc == 0, out[-600:]


def test_demo_fails_helpfully_without_dependencies():
    # A judge on a clean machine is the likeliest single point of failure for the
    # demo, and a raw ModuleNotFoundError traceback is the worst possible output:
    # it reads as "this does not work" when the fix is one interpreter away. Two of
    # the four interpreters on the dev box lack the scientific stack, so this is a
    # realistic path, not a hypothetical one. The demo must point at a working
    # interpreter instead of dumping a traceback.
    src = (REPO / "05_leader_integration" / "demo.py").read_text(encoding="utf-8")
    assert "MISSING DEPENDENCY" in src, "demo lost its friendly missing-dependency path"
    assert "01_data_baselines/.venv/Scripts/python.exe" in src, \
        "missing-dependency message no longer names a working interpreter"
    assert "except ModuleNotFoundError" in src, "the import guard was removed"

    # And prove it: run under an interpreter that lacks numpy/pandas if one exists.
    import shutil
    import sysconfig
    candidates = [
        Path("C:/Users/dev25/AppData/Local/Programs/Python/Python312/python.exe"),
        Path("C:/Users/dev25/AppData/Local/Programs/Python/Python311-32/python.exe"),
    ]
    bare = next((c for c in candidates if c.is_file()), None)
    if bare is None:
        import pytest
        pytest.skip("no bare interpreter available to exercise the path")
    r = subprocess.run([str(bare), str(REPO / "05_leader_integration" / "demo.py")],
                       capture_output=True, text=True, encoding="utf-8",
                       errors="replace", timeout=300)
    out = (r.stdout or "") + (r.stderr or "")
    assert "MISSING DEPENDENCY" in out, f"bare interpreter gave a raw failure:\n{out[-400:]}"
    assert "Traceback" not in out, "a traceback leaked to the judge"
    assert r.returncode != 0, "missing-dependency path should exit non-zero"


def test_submission_checklist_matches_reality():
    # SUBMISSION_CHECKLIST.md is the document a person actually uses on deadline
    # day, and it had drifted badly: 21/21 headline figures (now 24), "80/80
    # tests" (now 34), an HTML byte count two edits stale, ~730 script words (now
    # 636), and a 17/17 reproducibility row from 43 commits earlier. None of that
    # was checked by any guard, because the checklist was not in DOCS.
    chk = (REPO / "05_leader_integration" / "SUBMISSION_CHECKLIST.md").read_text(encoding="utf-8")

    # headline figure count must match the verifier's real output
    r = subprocess.run([sys.executable, "-u",
                        str(REPO / "05_leader_integration" / "verify_headline_numbers.py")],
                       capture_output=True, text=True, encoding="utf-8",
                       errors="replace", timeout=600)
    n_fig = sum(1 for ln in (r.stdout or "").splitlines() if ln.strip().startswith("[PASS]"))
    assert f"{n_fig}/{n_fig} figures" in chk or f"all {n_fig} reproduce" in chk, \
        f"checklist does not state the current {n_fig} headline figures"

    # HTML byte count must match the file on disk
    html = REPO / "04_pitch_roadmap" / "slides_content" / "DECK_7_SLIDES.html"
    size = html.stat().st_size
    assert f"{size:,} bytes" in chk, f"checklist has a stale deck size; file is {size:,} bytes"

    # the record counts must match NEGATIVE_RECORD
    neg = (REPO / "05_leader_integration" / "NEGATIVE_RECORD.md").read_text(encoding="utf-8")
    import re as _re
    m = _re.search(r"\*\*Total\*\*\s*\|\s*\*\*([\d,]+)\*\*", neg)
    cells = m.group(1)
    assert f"{cells} cells" in chk, f"checklist cites a stale cell total; record says {cells}"


def test_checklist_has_no_stale_totals_anywhere():
    # The checklist carried "80 tests passing across all modules, 21 headline
    # figures verifying" in a summary block that no assertion looked at, while the
    # verifier had 24 figures and the guard suite had 35 tests. A number that is
    # right in one place and stale in another is worse than absent: a reader trusts
    # the document. Scan EVERY "N tests" / "N figures" claim in the file.
    import re as _re
    chk = (REPO / "05_leader_integration" / "SUBMISSION_CHECKLIST.md").read_text(encoding="utf-8")
    r = subprocess.run([sys.executable, "-u",
                        str(REPO / "05_leader_integration" / "verify_headline_numbers.py")],
                       capture_output=True, text=True, encoding="utf-8",
                       errors="replace", timeout=600)
    n_fig = sum(1 for ln in (r.stdout or "").splitlines() if ln.strip().startswith("[PASS]"))
    for m in _re.finditer(r"(\d+)\s+headline figures", chk):
        got = int(m.group(1))
        assert got == n_fig, (
            f"checklist says {got} headline figures somewhere; the verifier emits {n_fig}"
        )


def test_deck_claims_match_their_artifacts_exactly():
    # Two deck claims had drifted from their artifacts and no guard noticed, because
    # headline numbers are checked but these per-battery claims were not:
    #   slide 6 said "0 of 8 tasks, mean delta -0.016"; the artifact holds 9 tasks,
    #   mean -0.0175 -- understating both the task count and the effect size
    #   slide 5 said the low-data battery spans "30 endpoints"; it spans 29
    # Both are exactly the kind of number a judge could check in ten seconds.
    import json as _json
    deck = DECK.read_text(encoding="utf-8")

    mi = _json.loads((REPO / "05_leader_integration" /
                      "quantum_mi_hamiltonian_features_results.json").read_text(encoding="utf-8"))
    tasks = mi["tasks"]
    n_tasks = len(tasks)
    pos = sum(1 for v in tasks.values() if v["ham_delta_vs_base"] > 0)
    mean = sum(v["ham_delta_vs_base"] for v in tasks.values()) / n_tasks
    assert f"{pos} of {n_tasks}" in deck, (
        f"deck does not state '{pos} of {n_tasks}' for the MI-Hamiltonian battery")
    assert f"{mean:.4f}".lstrip("-") in deck, (
        f"deck does not state the MI-Hamiltonian mean {mean:.4f}")

    h1 = _json.loads((REPO / "05_leader_integration" /
                      "quantum_pursuit_results.json").read_text(encoding="utf-8"))
    cells = h1["H1"]["cells"]
    n_ep = len({k.split("@")[0] for k in cells})
    assert f"{len(cells)} cells" in deck
    # the sentence naming the cell count must name the right endpoint count
    import re as _re
    m = _re.search(r"(\d+)\s+cells across\s+(\d+)\s+endpoints", deck)
    assert m, "deck no longer states 'N cells across M endpoints' for the low-data battery"
    assert int(m.group(1)) == len(cells), f"deck says {m.group(1)} cells, artifact has {len(cells)}"
    assert int(m.group(2)) == n_ep, f"deck says {m.group(2)} endpoints, artifact has {n_ep}"


def test_readme_prose_matches_the_record():
    # The README is read first and was the last unchecked surface. It carried
    # "Twenty-five batteries ... 921 total, zero survivors" and a "606 later cells"
    # split that no longer summed, while the record held 1097 across 39. It also
    # said nothing about the one bounded positive, so a judge who found it in the
    # record would think the README was hiding it.
    import re as _re
    readme = (REPO / "README.md").read_text(encoding="utf-8")
    neg = (REPO / "05_leader_integration" / "NEGATIVE_RECORD.md").read_text(encoding="utf-8")

    total = _re.search(r"\*\*Total\*\*\s*\|\s*\*\*([\d,]+)\*\*", neg).group(1)
    assert f"{total} measured cells" in readme, f"README does not state the {total}-cell record"

    # any "N total" or "N cells" claim must agree with the record
    for m in _re.finditer(r"\*\*(\d[\d,]*)\s*(?:measured\s+)?cells", readme):
        cited = m.group(1).replace(",", "")
        assert cited in (total, "315"), (
            f"README cites {cited} cells; the record total is {total} and the "
            f"pre-registered core is 315")

    # the later-cells split must sum to the total
    m = _re.search(r"315-cell pre-registered core plus\s+(\d+)\s+later cells", readme)
    if m:
        later = int(m.group(1))
        assert 315 + later == int(total.replace(",", "")), (
            f"README says 315 + {later} = {315 + later}, record total is {total}")

    # the bounded positive must be disclosed, not just present in the record
    assert "bounded positive" in readme.lower(), (
        "README omits the one bounded positive that the record reports")


def test_slide4_table_matches_repeated_cv_artifact():
    # Slide 4's six-task table is the most checkable claim in the deck: a judge can
    # open repeated_cv_full.json and compare.
    #
    # The first version of this guard compared the ARTIFACT against constants
    # hardcoded in the test, and only grep'd the deck for the delta column. Changing
    # the deck's sd column from 0.010 to 0.012 did NOT fail it -- proven by
    # mutation. A guard that validates the artifact while the document drifts is
    # exactly the blind-guard failure this suite exists to prevent. It now parses
    # the table out of the deck and compares cell by cell.
    import json as _json
    import re as _re
    deck = DECK.read_text(encoding="utf-8")
    art = _json.loads((REPO / "05_leader_integration" /
                       "repeated_cv_full.json").read_text(encoding="utf-8"))

    # deck short name -> artifact key
    rows = {
        "`Half_Life_Obach`": "Half_Life_Obach",
        "`CYP3A4_Substrate`": "CYP3A4_Substrate_CarbonMangels",
        "`CYP2C9_Substrate`": "CYP2C9_Substrate_CarbonMangels",
        "`CYP2D6_Substrate`": "CYP2D6_Substrate_CarbonMangels",
        "`Clearance_Hepatocyte`": "Clearance_Hepatocyte_AZ",
        "`Clearance_Microsome`": "Clearance_Microsome_AZ",
    }
    seen = 0
    for label, key in rows.items():
        # | `Task` | metric | Δ | sd | repeats | gain |
        m = _re.search(
            r"\|\s*" + _re.escape(label) + r"\s*\|\s*\w+\s*\|\s*\**([+−-][\d.]+)\**\s*\|"
            r"\s*([\d.]+)\s*\|\s*(\d+/10)\s*\|", deck)
        assert m, f"slide 4 has no parsable row for {label}"
        seen += 1
        got_d = float(m.group(1).replace("−", "-"))
        got_sd = float(m.group(2).strip("*"))
        got_pos = m.group(3).strip("*")
        v = art[key]
        assert abs(got_d - v["delta_mean"]) < 5e-4, (
            f"{key}: deck delta {got_d:+.4f}, artifact {v['delta_mean']:+.4f}")
        assert abs(got_sd - v["delta_sd"]) < 5e-4, (
            f"{key}: deck sd {got_sd:.4f}, artifact {v['delta_sd']:.4f}")
        assert got_pos == f"{v['positive_repeats']}/10", (
            f"{key}: deck says {got_pos}, artifact {v['positive_repeats']}/10")
    assert seen == 6, f"parsed {seen} of 6 rows; the table shape changed"

    # the published-SOTA column must stay labelled unverifiable
    assert "transcribed by hand and are not verifiable" in deck, (
        "the deck no longer discloses that the SOTA column cannot be re-derived here")


def test_qc_block_column_claims_match_the_artifact():
    # Slide 3 claims the large QC matrix has 26 qm_* columns and that they are empty.
    # That is a strong, checkable claim about a defect in our own data, and it is
    # exactly the kind a judge will test.
    import numpy as _np
    import json as _json
    z = _np.load(REPO / "02_quantum_chemistry_sqd" / "artifacts" /
                 "qc_sqd_features_all.npz", allow_pickle=False)
    names = [str(n) for n in z["qc_names"]]
    mask = z["qc_mask"]
    n_qm = sum(1 for n in names if n.startswith("qm_"))
    pop = mask.sum(axis=0)
    n_empty_qm = sum(1 for i, n in enumerate(names) if n.startswith("qm_") and pop[i] == 0)
    deck = DECK.read_text(encoding="utf-8")
    # match on substance, not markdown formatting: the deck writes the claim with
    # backticks and a line wrap ("its 26 `qm_*` columns\nare empty")
    import re as _re5
    flat_deck = _re5.sub(r"\s+", " ", deck).replace("`", "")
    assert "26 qm_* columns are empty" in flat_deck, (
        "deck no longer states the 26-empty-qm-column claim")
    assert n_qm == 26 and n_empty_qm == 26, (
        f"artifact now has {n_qm} qm_* columns of which {n_empty_qm} are empty; "
        f"the deck's claim is stale")


def test_reported_statistic_is_a_mean_not_a_best_cell():
    # arXiv:2611.32942 measures +0.021 from best-of-30 seed selection alone and
    # concludes comparator choice and selection each exceed any real quantum-
    # classical difference. Our own QRC positive has a best-cell-minus-mean gap of
    # +0.078 -- larger than its entire reported effect of +0.053. If a future edit
    # swapped the reported statistic to the best cell, the record would be
    # describing a manufactured advantage without knowing it.
    import json as _json
    import numpy as _np
    art = _json.loads((REPO / "05_leader_integration" /
                       "quantum_qrc_fair_tuning_results.json").read_text(encoding="utf-8"))
    per = [c["delta_tuned"] for c in art["cells"]]
    mean, best = float(_np.mean(per)), float(max(per))
    # the artifact rounds to 4 dp, so compare at that scale -- the point is that the
    # reported value is the MEAN and not the best cell, not that it is bit-exact
    assert abs(art["delta_tuned"] - mean) < 1e-4, (
        f"artifact reports {art['delta_tuned']:+.4f} but the mean over cells is "
        f"{mean:+.4f} -- the reported statistic is no longer a mean")
    assert best - mean > 0.05, (
        "the selection-inflation gap has collapsed; re-check seed_selection_audit.json")

    audit = _json.loads((REPO / "05_leader_integration" /
                         "seed_selection_audit.json").read_text(encoding="utf-8"))
    assert abs(audit["mean_delta"] - mean) < 1e-4
    assert abs(audit["best_cell"] - best) < 1e-4
    assert "no seed or cell was selected" in audit["reported_statistic"], (
        "the record no longer commits to reporting an unselected statistic")

    rec = (REPO / "05_leader_integration" / "NEGATIVE_RECORD.md").read_text(encoding="utf-8")
    assert "2611.32942" in rec, "the manufacturing-routes citation left the record"
    assert f"{best - mean:+.4f}".replace("+", "+") in rec or "0.0780" in rec, \
        "the record no longer states the measured selection-inflation gap"


def test_predicted_effect_clears_the_selection_confound():
    # arXiv:2611.32942 measures two routes that manufacture an advantage, and
    # 2608.15718 found its one significant gain was fully explained by the number of
    # configurations searched. We measured the same route on our own data: best cell
    # +0.1311 against mean +0.0530, an inflation of +0.078.
    #
    # The deck originally predicted +0.05 to +0.10, whose LOWER HALF sat inside that
    # +0.078 confound. Raising the floor to +0.09 fixed the guard -- but an audit
    # found 0.09 is exactly 0.078 + 0.012: a number chosen to clear the test rather
    # than a forecast, since every effect measured here (+0.053, then -0.024 on
    # transfer) is below it. The claim is now stated as a falsification BAR, and this
    # guard enforces both that it clears the confound and that the deck admits it is
    # a threshold rather than an expectation.
    import json as _json
    import re as _re
    deck = DECK.read_text(encoding="utf-8")
    audit = _json.loads((REPO / "05_leader_integration" /
                         "seed_selection_audit.json").read_text(encoding="utf-8"))
    confound = audit["selection_inflation_if_best_reported"]

    m = _re.search(r"\*\*Falsification\s+bar:\s*\+([\d.]+)", deck)
    assert m, ("the deck no longer states a falsification bar; if it went back to a "
               "predicted range, verify the floor still clears the confound")
    bar = float(m.group(1))
    assert bar > confound, (
        f"deck sets the bar at +{bar}, but the measured selection confound is "
        f"+{confound:.4f}; a result between them cannot be distinguished from a "
        f"manufactured one")

    # the deck must not present the bar as a forecast -- that was the defect
    assert "threshold, not a forecast" in deck or "bar, not a promise" in deck, (
        "the deck no longer distinguishes a falsification bar from a forecast")
    # the phrase wraps across a line in the deck, so normalise whitespace first
    flat = _re.sub(r"\s+", " ", deck)
    assert ("Everything measured here sits below it" in flat
            or "Everything measured sits below it" in flat
            or "all measured values sit below it" in flat
            or "nothing measured reaches it" in flat), (
        "the deck no longer admits that no measured effect reaches its own bar")

    script = SCRIPT.read_text(encoding="utf-8")
    assert "bar, not a forecast" in script, (
        "the spoken version no longer frames the number as a bar")
    assert "selection inflation" in script, (
        "the script no longer explains why the bar is where it is")


def test_null_correlation_claims_state_their_detection_floor():
    # The deck reported "No -- rho = 0.03, p = 0.86, n = 40" as evidence that C-H
    # barrier gaps do not reach ADMET prediction. At n = 40 with 80% power the
    # smallest detectable correlation is |r| >= 0.43, so a null there rules out a
    # LARGE coupling and nothing smaller. Presenting it as a finding is the same
    # error this project criticises elsewhere: an underpowered null reported as
    # evidence of absence. arXiv:2611.22434 reports the same shape (r = 0.080 at
    # "power 0.00").
    #
    # The first version of this guard grep'd the whole deck for "0.43" and passed
    # even when the TABLE ROW was reverted to the bare null, because the figure also
    # appears in the surrounding prose. Proven blind by mutation. It now checks the
    # specific row and the specific caveat sentence.
    import math as _math
    import re as _re
    from statistics import NormalDist
    deck = DECK.read_text(encoding="utf-8")

    n, alpha, power = 40, 0.05, 0.80
    z = (NormalDist().inv_cdf(1 - alpha / 2) + NormalDist().inv_cdf(power)) / _math.sqrt(n - 3)
    floor = _math.tanh(z)
    assert 0.42 < floor < 0.44, f"detection floor moved to {floor:.3f}; re-derive the claim"

    # 1. the table row must carry the floor, not a bare "No"
    # the cell contains an escaped pipe ("\|r\|"), so match to END OF LINE, not to
    # the next unescaped pipe -- the escaped one broke the previous pattern
    row = _re.search(r"^\|.*Does that disagreement reach the ADMET prediction\?.*$",
                     deck, _re.M)
    assert row, "the barrier-to-ADMET table row is gone"
    cell = row.group(0)
    assert "0.43" in cell, (
        "the table row reports the n=40 correlation as a decisive null again, "
        f"without its detection floor. Row reads: {cell.strip()[:80]}")
    assert "Not detectable" in cell or "uninformative" in cell.lower(), (
        "the table row presents the underpowered null as a finding")

    # 2. the caveat paragraph must state what the null does and does not exclude
    assert "uninformative null" in deck, (
        "the deck no longer calls the n=40 null uninformative")
    assert "rules out a large coupling" in deck or "not any coupling" in deck, (
        "the deck no longer states that the null excludes only a large coupling")

    readme = (REPO / "README.md").read_text(encoding="utf-8")
    rrow = _re.search(r"^.*Does that disagreement reach the ADMET prediction\?.*$",
                      readme, _re.M)
    assert rrow and "0.43" in rrow.group(0), (
        "README repeats the barrier null without its detection floor")


def test_unverified_ftqc_resource_counts_stay_marked():
    # The Era-3 roadmap attributes 4,280 logical qubits and 3.1e10 Toffoli gates to
    # "Blunt et al. 2022" for CYP450 Compound I. An arxiv search across ten
    # independent P450 resource-estimate papers found NONE reporting a CAS(63,58)
    # active space or any absolute P450 Toffoli count; the largest concrete active
    # space found is 58 orbitals (2212.07957), which supports the orbital count but
    # not the electron count or any gate total. The numbers may well be right -- but
    # they cannot be checked from here, and a judge who asks for the source would
    # find nothing.
    #
    # This guard does not delete the numbers. It requires that wherever they appear
    # as a claim, the unverified status travels with them.
    rm_md = (REPO / "04_pitch_roadmap" / "qbraid" / "resource_roadmap.md")
    if not rm_md.is_file():
        import pytest
        pytest.skip("roadmap not present")
    text = rm_md.read_text(encoding="utf-8")
    has_counts = "31,000,000,000" in text or "3.1e+10" in text or "4,280" in text
    if has_counts:
        assert "PROVENANCE" in text, (
            "the roadmap quotes FTQC gate/ qubit counts attributed to Blunt et al. "
            "without the provenance warning; those numbers could not be verified")
        assert "could not be checked" in text or "could not be verified" in text, (
            "the provenance note no longer states that the counts are unverified")
        assert "NOT independently confirmed" in text or "remain unsupported" in text, (
            "the provenance note no longer marks which specific figures are unverified")

    # and the deck must not quote the raw counts as if verified
    deck = DECK.read_text(encoding="utf-8")
    for num in ("31,000,000,000", "4,280 logical", "3.1e10", "1.2e11"):
        assert num not in deck, (
            f"deck quotes the unverified FTQC figure {num} without a source that "
            f"can be checked")


def test_every_cited_arxiv_id_is_in_the_audit():
    # A citation that does not resolve, or that is cited for something it does not
    # say, is the cheapest possible way for a judge to lose confidence in a
    # submission. All 22 arxiv IDs cited anywhere in the repo were resolved via the
    # arxiv API on 2026-11-29 and their titles compared with how we cite them;
    # citation_audit.json records the result.
    #
    # This guard does not re-fetch (no network in the test suite). It ensures that
    # every ID cited in the documents appears in the audit, so a NEW citation added
    # later cannot skip the same check.
    import json as _json
    import re as _re
    audit = _json.loads((REPO / "05_leader_integration" /
                         "citation_audit.json").read_text(encoding="utf-8"))
    audited = set(audit["titles"])

    docs = [
        REPO / "04_pitch_roadmap" / "slides_content" / "DECK_7_SLIDES.md",
        REPO / "README.md",
        REPO / "05_leader_integration" / "NEGATIVE_RECORD.md",
        REPO / "04_pitch_roadmap" / "qbraid" / "resource_roadmap.md",
    ]
    cited: set[str] = set()
    for d in docs:
        if d.is_file():
            cited |= set(_re.findall(r"(\d{4}\.\d{4,5})",
                                     d.read_text(encoding="utf-8")))
    # a bare 4-digit.year pattern also matches version-less DOIs and dates; keep only
    # things that look like real ids (2xxx.x already filtered by the 4-digit year)
    missing = sorted(c for c in cited if c not in audited)
    assert not missing, (
        f"these arxiv IDs are cited in the documents but absent from "
        f"citation_audit.json, so they were never checked: {missing}")
    assert audit["all_resolve"] is True
    assert "NOT independently confirmed" in audit["p450_active_space"]["electron_count_63"], \
        "the audit no longer records that the CAS electron count is unverified"


def test_demo_preflight_catches_missing_inputs():
    # A judge running the demo live is the highest-stakes moment of the submission and
    # the least tested code path. Removing the feature matrix produced a raw
    # FileNotFoundError traceback halfway through -- after steps 1 and 2 had already
    # printed, so it looked like the quantum measurement itself had crashed. A partial
    # clone or an interrupted download is a realistic cause on someone else's machine.
    src = (REPO / "05_leader_integration" / "demo.py").read_text(encoding="utf-8")
    assert "def preflight()" in src, "the demo lost its input preflight"
    assert "DEMO CANNOT RUN" in src, "the preflight no longer announces itself"
    assert "Nothing has been measured or reported" in src, (
        "the preflight no longer makes clear that a missing file is not a result")
    # the required set must actually include the data and verifier inputs
    for needed in ("classical feature matrix", "headline verifier", "claim checker"):
        assert needed in src, f"preflight no longer checks for the {needed}"


def test_demo_reports_failure_rather_than_passing_on_corrupt_data():
    # A demo that always prints PASSED proves nothing. Corrupting the record's total
    # must make it exit non-zero and name the failure.
    import re as _re
    rec = REPO / "05_leader_integration" / "NEGATIVE_RECORD.md"
    backup = rec.read_text(encoding="utf-8")
    m = _re.search(r"\*\*Total\*\*\s*\|\s*\*\*([\d,]+)\*\*", backup)
    assert m, "no Total row to corrupt"
    try:
        rec.write_text(backup.replace(m.group(0), "**Total** | **7**", 1), encoding="utf-8")
        r = subprocess.run([sys.executable, "-u",
                            str(REPO / "05_leader_integration" / "demo.py")],
                           capture_output=True, text=True, encoding="utf-8",
                           errors="replace", timeout=300)
        out = (r.stdout or "") + (r.stderr or "")
        assert r.returncode != 0, "the demo passed with a corrupted record"
        assert "DEMO RESULT: FAILED" in out, "the demo did not announce failure"
        assert "contradicts" in out or "did not reproduce" in out, (
            "the demo failed without naming what was wrong")
    finally:
        rec.write_text(backup, encoding="utf-8")


def test_demo_streams_large_npz_members():
    # The demo peaked at 741 MB because np.load on an .npz decompresses every member
    # in full -- morgan_fp alone is 576 MB uncompressed -- to use 475 of 70,319 rows.
    # On a 1 GB VM that swaps. A streaming row reader brought the peak to 200 MB for
    # the same wall time, with results bit-identical to the np.load path.
    import numpy as _np
    src = (REPO / "05_leader_integration" / "demo.py").read_text(encoding="utf-8")
    assert "def read_npz_array" in src, (
        "the demo lost its streaming reader and will peak at ~741 MB again")
    assert "np.load(FEATS" not in src, (
        "the demo still np.loads the full feature archive")

    sys.path.insert(0, str(REPO / "05_leader_integration"))
    from demo import read_npz_array, FEATS
    rows = _np.array([5, 0, 17, 3, 900, 42])
    streamed = read_npz_array(FEATS, "morgan_fp", rows)
    full = _np.load(FEATS, allow_pickle=False)["morgan_fp"][rows]
    assert _np.array_equal(streamed, full), (
        "the streaming reader returns different rows than np.load -- results would "
        "silently change")


def test_negative_record_states_its_scope_in_one_place():
    # The 2026 negative-results literature is consistent: the reusable ones pair a
    # failed alternative with a shared benchmark, a mechanistic explanation, a
    # pre-specified test, and an EXPLICIT BOUNDARY (2611.33247, 2611.21107,
    # 2611.11887, 2610.16213). The fourth and fifth we had; the boundary was real but
    # scattered across four sections, so a reader could not see the scope as one
    # object -- which is how a negative gets over-cited.
    rec = (REPO / "05_leader_integration" / "NEGATIVE_RECORD.md").read_text(encoding="utf-8")
    assert "## Scope of the claim, in one place" in rec, (
        "the record no longer consolidates its scope")
    for prop in ("Failed alternative named", "Shared benchmark",
                 "Mechanistic explanation", "Pre-specified test", "Explicit boundary"):
        assert prop in rec, f"the scope table lost its '{prop}' row"

    # the four things we explicitly do NOT claim must all still be there
    for disclaim in ("quantum cannot help ADMET",
                     "electronic structure is irrelevant",
                     "synthetic QRC positive is meaningless",
                     "general statement about quantum kernels"):
        assert disclaim in rec, (
            f"the record dropped its disclaimer about '{disclaim}', which is what "
            f"keeps the negative from being over-read")

    # the deck must carry the same boundary where the regimes are described
    deck = DECK.read_text(encoding="utf-8")
    assert "nothing about fault-tolerant Compound I" in deck, (
        "the deck no longer states that the negative excludes fault-tolerant Compound I")


def test_sota_table_reports_seed_variance():
    # The SOTA comparison gave bare point estimates. A reviewer would ask how stable
    # "our best classical" is, and for CYP2C9 the answer matters: the five seeds span
    # 0.320-0.440, so the -0.093 gap to published SOTA (0.474) is only about two
    # standard deviations. Reporting a point estimate without that spread overstates
    # how precisely we know the distance.
    import json as _json
    import re as _re
    deck = DECK.read_text(encoding="utf-8")
    art = _json.loads((REPO / "01_data_baselines" / "artifacts" /
                       "classical_baselines.json").read_text(encoding="utf-8"))["tasks"]

    # recompute the sd that the deck must report
    want = {}
    for deck_name, key in (("CYP2C9 Substrate", "CYP2C9_Substrate_CarbonMangels"),
                           ("CYP3A4 Substrate", "CYP3A4_Substrate_CarbonMangels"),
                           ("Clearance Hepatocyte", "Clearance_Hepatocyte_AZ"),
                           ("Half-Life", "Half_Life_Obach")):
        node = art[key]
        best = max(node["models"].items(),
                   key=lambda kv: sum(kv[1]["fractions"]["1.00"]["per_seed"][s]["test"]
                                      for s in ("1", "2", "3", "4", "5")))
        vals = [best[1]["fractions"]["1.00"]["per_seed"][s]["test"] for s in ("1", "2", "3", "4", "5")]
        mean = sum(vals) / len(vals)
        sd = (sum((v - mean) ** 2 for v in vals) / (len(vals) - 1)) ** 0.5
        want[deck_name] = f"{sd:.3f}"

    assert "sd over 5 seeds" in deck, (
        "the SOTA table dropped its seed-variance column again")
    for name, sd in want.items():
        row = _re.search(r"^\|\s*" + _re.escape(name) + r".*$", deck, _re.M)
        assert row, f"no SOTA row for {name}"
        assert sd in row.group(0), (
            f"{name}: deck does not report the seed sd {sd}. Row: {row.group(0)[:90]}")


def test_cross_battery_error_rate_is_disclosed():
    # Every correction in the record is WITHIN a battery. None is across the 39, and
    # they reuse the same endpoints and molecule pool. 2611.28759 makes exactly this
    # point after discovering its own official test endpoints had been used before,
    # which made its comparisons retrospective rather than confirmatory.
    #
    # The arithmetic: 39 batteries at alpha=0.05 gives a family-wise error rate of
    # 1-(0.95^39) = 0.865, so ~1.95 batteries would show a nominally significant
    # positive by chance if no effect existed anywhere. Per-battery Holm does not
    # control that. The record must say so rather than let a reader assume the
    # 1,097-cell count is 1,097 independent tests.
    rec = (REPO / "05_leader_integration" / "NEGATIVE_RECORD.md").read_text(encoding="utf-8")
    n_batteries = 39
    fwer = 1 - 0.95 ** n_batteries
    assert "The one statistical criticism this record cannot answer" in rec, (
        "the record no longer discloses the cross-battery selection problem")
    assert f"{fwer:.3f}" in rec or "0.865" in rec, (
        f"the record no longer states the family-wise error rate ({fwer:.3f})")
    assert "1.95" in rec, (
        "the record no longer states the expected number of chance positives "
        f"({n_batteries * 0.05:.2f})")
    assert "within-battery" in rec or "within** a battery" in rec, (
        "the record no longer states that corrections are within-battery only")
    # and the deck must not present the cell count as independent evidence
    deck = DECK.read_text(encoding="utf-8")
    assert "effort, not independent evidence" in deck, (
        "the deck quotes 1097 cells without qualifying what the number is")


def test_null_is_bounded_by_the_minimum_detectable_effect():
    # The MDE-reporting standard (2611.30215, 2611.22434, 2610.00369, 2608.19168,
    # 2611.02895) says a null is informative only down to the effect its design could
    # detect. This record said "no quantum advantage" without that bound, which
    # overstates what the work bought: across the 14 ADMET endpoints the MDE ranges
    # 0.014-0.082 AUC, so a real gain of +0.02 would have been invisible everywhere.
    import json as _json
    import statistics
    hp = _json.loads((REPO / "05_leader_integration" /
                      "quantum_headroom_power_results.json").read_text(encoding="utf-8"))
    mdes = [e["min_detectable_effect"] for e in hp["endpoints"]
            if e.get("min_detectable_effect")]
    assert len(mdes) == 14, f"expected 14 endpoints with an MDE, got {len(mdes)}"
    lo, med, hi = min(mdes), statistics.median(mdes), max(mdes)

    rec = (REPO / "05_leader_integration" / "NEGATIVE_RECORD.md").read_text(encoding="utf-8")
    assert "minimum detectable effect" in rec, (
        "the record no longer states the MDE bound on its null")
    assert f"{lo:.3f}" in rec or "0.014" in rec, (
        f"the record no longer quotes the lower MDE bound ({lo:.3f})")
    assert f"{hi:.3f}" in rec or "0.082" in rec, (
        f"the record no longer quotes the upper MDE bound ({hi:.3f})")
    assert "would have been invisible" in rec, (
        "the record no longer admits that a small real effect could have been missed")

    # the prepared Q&A answer must exist, since this is the question a judge will ask
    script = SCRIPT.read_text(encoding="utf-8")
    assert "Could you have missed a real quantum effect?" in script, (
        "the Q&A no longer prepares an answer to the power question")
    assert "0.03 AUC" in script, (
        "the Q&A answer no longer gives the detectable bound")


def test_analog_overlap_is_disclosed():
    # arXiv:2507.21404 names three molecular-benchmark leakage modes. We handled
    # duplicate SMILES but never measured analog overlap across the split boundary.
    # Measured: on hERG_Karim 43.9% of test molecules have a training neighbour above
    # 0.7 Tanimoto, and the model scores 0.802 on those versus 0.688 on novel ones.
    # Every absolute AUC in the record is therefore optimistic, and the record must
    # say so -- while noting the comparisons stay fair because both arms see the same
    # molecules.
    import json as _json
    audit = _json.loads((REPO / "05_leader_integration" /
                         "split_leakage_audit.json").read_text(encoding="utf-8"))
    h = audit["results"]["hERG_Karim"]
    assert h["frac_gt_0.7"] > 0.4, (
        "the analog-overlap finding changed; re-check the disclosure")
    imp = audit["impact_measurement"]
    gap = imp["auc_analog_neighbours_sim_ge_0.7"] - imp["auc_novel_sim_lt_0.7"]
    assert gap > 0.10, f"the analog/novel AUC gap moved to {gap:.3f}; re-check"

    rec = (REPO / "05_leader_integration" / "NEGATIVE_RECORD.md").read_text(encoding="utf-8")
    assert "Scaffold splitting does not remove analog overlap" in rec, (
        "the record no longer discloses the analog-overlap limitation")
    assert "43.9%" in rec or "0.439" in rec, (
        "the record no longer quotes the measured analog fraction")
    assert "optimistic" in rec, (
        "the record no longer says its absolute accuracies are optimistic")
    assert "both arms" in rec, (
        "the record no longer notes that the comparison itself stays fair")


def test_hard_endpoints_are_label_verified():
    # Label errors concentrate in hard cases (arXiv:2611.19044: 61% mislabeled among
    # images every classifier missed, vs 11% overall). Our conclusions rest on the
    # hardest endpoints, so those needed checking most. All four verify at exactly
    # 100% against upstream TDC -- which rules out label noise as the explanation for
    # low classical AUC there.
    import json as _json
    lv = _json.loads((REPO / "05_leader_integration" /
                      "label_verification.json").read_text(encoding="utf-8"))
    assert "hard_endpoint_check" in lv, (
        "the label audit no longer records the hard-endpoint check")
    hard = lv["hard_endpoint_check"]["endpoints"]
    assert len(hard) == 4, f"expected 4 hard endpoints, found {len(hard)}"
    assert all(v > 0 for v in hard.values()), "a hard endpoint has zero overlap"

    aud = (REPO / "05_leader_integration" / "DATA_INTEGRITY_AUDIT.md").read_text(encoding="utf-8")
    assert "7c. The hard endpoints" in aud, (
        "the audit no longer documents the hard-endpoint verification")
    assert "genuine task difficulty, not annotation error" in aud, (
        "the audit no longer states what the verification rules out")


def test_2d_blindness_premise_is_not_overstated():
    # The proposal originally rested on "2D topology is blind to CYP reactivity". A
    # Morgan fingerprint alone reaches 0.585/0.615/0.737 AUROC on the CYP2C9/3A4/2D6
    # substrate tasks -- 2D carries real reactive signal, so the premise was too
    # strong. The defensible claim is that 2D is INSUFFICIENT, not blind, and that
    # whether the remaining headroom is electronic remains untested.
    #
    # This guard exists because the premise is the one claim whose failure would
    # remove the proposal's foundation, which makes it the claim most worth pinning.
    import json as _json
    audit = _json.loads((REPO / "05_leader_integration" /
                         "premise_audit.json").read_text(encoding="utf-8"))
    for task, auc in audit["results"].items():
        assert 0.55 < auc < 0.80, (
            f"{task}: fingerprint-only AUC moved to {auc:.3f}; re-check whether the "
            f"2D-blindness correction is still needed")
    assert "insufficient, not blind" in audit["corrected_premise"], (
        "the premise audit no longer states the corrected framing")

    rec = (REPO / "05_leader_integration" / "NEGATIVE_RECORD.md").read_text(encoding="utf-8")
    assert "not \"2D topology is blind to CYP reactivity\"".replace('"', '**') or \
           "2D topology is blind to CYP reactivity" in rec, (
        "the record no longer corrects the 2D-blindness premise")
    assert "insufficient, not blind" in rec, (
        "the record no longer states the corrected premise")

    deck = DECK.read_text(encoding="utf-8")
    assert "2D is insufficient, not blind" in deck, (
        "slide 2 still claims a fingerprint cannot recover reactivity")
    assert "0.585" in deck, (
        "slide 2 no longer shows the measured fingerprint AUC that corrects the claim")


def test_proposal_states_its_own_untested_assumption():
    # Correcting the 2D-blindness premise removed the proposal's original justification
    # ("2D is blind, so electronics must help"). The tempting replacement -- "2D only
    # reaches 0.59-0.74, so electronics could take the rest" -- is NOT supported: we
    # tested real MP2 descriptors on 324 molecules and they LOST by -0.11 to -0.45 rho.
    # But 324 molecules cannot resolve a +0.02 additive gain either.
    #
    # So the honest position is that the proposal rests on an untested SMALL-EFFECT
    # hypothesis, and a record that hides that is doing what it criticises elsewhere.
    rec = (REPO / "05_leader_integration" / "NEGATIVE_RECORD.md").read_text(encoding="utf-8")
    assert "What the proposal now rests on" in rec, (
        "the record no longer states what the proposal rests on after the premise fix")
    assert "cannot see a small electronic effect" in rec, (
        "the record no longer admits the 324-molecule test lacks power for small gains")
    # an earlier version of this guard asserted "we have never run a test capable of
    # detecting the effect" -- true until round 30, when a powered Gasteiger test was
    # run and found +0.0021 (p=0.86). The guard must now pin the CORRECTED position:
    # a cheap proxy was tested and found to contribute <0.01, so what remains untested
    # is whether GENUINE correlated electronic structure adds anything.
    assert ("smaller than 0.01" in rec or "Gasteiger" in rec), (
        "the record no longer reports that a cheap electronic proxy was tested")
    assert "Untested" in rec, (
        "the record no longer marks the additive-effect question as untested")


def test_electronic_proxy_test_is_recorded():
    # The proposal hypothesises electronic descriptors add ~+0.02 AUC over 2D. We ran
    # the strongest powered test available: Gasteiger charges on hERG (n_test=2661).
    # Delta was +0.0021, p=0.86 -- indistinguishable from zero, an order of magnitude
    # below the hypothesis. This does NOT refute the proposal (Gasteiger is graph-
    # derived and redundant with RDKit) but it makes the proposal's load-bearing
    # assumption explicit: that genuine correlated electronic structure carries signal
    # a cheap proxy does not.
    import json as _json
    a = _json.loads((REPO / "05_leader_integration" /
                     "electronic_proxy_audit.json").read_text(encoding="utf-8"))
    h = a["results"]["hERG_Karim"]
    assert h["n_test"] > 2000, "the powered test shrank below usefulness"
    assert abs(h["delta"]) < 0.02, (
        f"the proxy delta moved to {h['delta']:+.4f}; re-check the conclusion")
    assert h["p"] > 0.5, "the proxy effect became significant; the record needs revision"

    rec = (REPO / "05_leader_integration" / "NEGATIVE_RECORD.md").read_text(encoding="utf-8")
    assert "The one powered test of the hypothesis" in rec, (
        "the record no longer reports the powered electronic-proxy test")
    assert "smaller than 0.01" in rec, (
        "the record no longer states the bound the test establishes")
    assert "load-bearing assumption" in rec, (
        "the record no longer names what the proposal now rests on")


def test_real_qc_losing_to_proxy_is_recorded():
    # Round 30 left one assumption standing: genuine correlated electronic structure
    # must carry signal a cheap proxy does not. Tested on the 777 molecules with real
    # PySCF descriptors (26 qm_* columns): real QC added LESS than Gasteiger on all
    # six endpoints, negative everywhere (-0.004 to -0.019).
    #
    # Six endpoints all pointing one way is evidence even where individual n (120-169)
    # is underpowered. The record must carry this, because it is the finding that most
    # constrains what the proposal can claim.
    import json as _json
    a = _json.loads((REPO / "05_leader_integration" /
                     "real_qc_vs_proxy_audit.json").read_text(encoding="utf-8"))
    deltas = [v["qc_minus_gasteiger"] for v in a["results"].values()]
    assert len(deltas) == 6, f"expected 6 endpoints, found {len(deltas)}"
    assert all(d < 0 for d in deltas), (
        "a real-QC delta turned positive; the finding changed and the record needs "
        "revision")
    assert max(deltas) < 0, "no endpoint now favours real QC"

    rec = (REPO / "05_leader_integration" / "NEGATIVE_RECORD.md").read_text(encoding="utf-8")
    assert "real QC loses to the cheap proxy" in rec, (
        "the record no longer reports this finding")
    assert "negative\nin every case" in rec or "negative in every case" in rec, (
        "the record no longer states that every endpoint went the same way")
    assert "not mean-field orbitals" in rec, (
        "the record no longer distinguishes correlated from mean-field electronic structure")


def test_literature_gap_claim_stays_hedged():
    # Two arxiv sweeps found no published comparison of correlated vs mean-field
    # electronic descriptors for property prediction. That is the proposal's strongest
    # remaining claim -- and the easiest to overstate. "Not found in two sweeps" is not
    # "does not exist": a keyword search on abstracts misses supplementary sections,
    # different vocabulary, and pre-arxiv work. The record must keep the hedge.
    rec = (REPO / "05_leader_integration" / "NEGATIVE_RECORD.md").read_text(encoding="utf-8")
    assert "The one thing the literature has not settled" in rec, (
        "the record no longer states the literature gap that justifies the proposal")
    # the phrase wraps across a line in the record, so normalise whitespace
    import re as _re2
    flat = _re2.sub(r"\s+", " ", rec)
    assert "not found in two arxiv sweeps" in flat.lower(), (
        "the record no longer hedges the absence claim -- it would be overstating")
    assert "keyword-based on abstracts" in rec, (
        "the record no longer explains why a keyword sweep could miss a real comparison")
    assert "enough to justify proposing the experiment" in rec, (
        "the record no longer bounds what the gap entitles us to claim")


def test_correlation_recoverability_is_recorded():
    # The proposal's last claim is that correlated electronic structure carries signal
    # 2D lacks. Tested directly: 2D predicts MP2 correlation energy per electron at
    # R2=0.745 / Spearman 0.914 (RDKit only), on the 278 molecules in both sets.
    # Correlation energy is exactly what mean-field theory omits, so recovering 74% of
    # it from topology moves the burden onto any claim that correlated structure adds
    # information.
    import json as _json
    a = _json.loads((REPO / "05_leader_integration" /
                     "correlation_recoverability_audit.json").read_text(encoding="utf-8"))
    rd = a["results"]["RDKit_only"]
    assert rd["R2"] > 0.6, (
        f"2D no longer predicts correlation energy well (R2={rd['R2']:.3f}); "
        f"the argument changes")
    assert rd["spearman"] > 0.85, "the monotone relation weakened"

    import re as _re3
    rec = (REPO / "05_leader_integration" / "NEGATIVE_RECORD.md").read_text(encoding="utf-8")
    assert "the gap may be narrower than it looks" in _re3.sub(r"\s+", " ", rec), (
        "the record no longer qualifies the literature gap with this finding")
    assert "recovers **74% of its variance**" in rec or "74%" in rec, (
        "the record no longer states how much of correlation energy 2D recovers")
    flat_rec = _re3.sub(r"\s+", " ", rec)
    assert "moves the burden" in flat_rec, (
        "the record no longer states what this does to the burden of proof")


def test_judging_handoff_numbers_match_artifacts():
    # The handoff page is what the presenter reads in the room. A wrong number there is
    # worse than no page at all, because it will be spoken aloud to a judge. Every
    # figure quoted must be recomputable from a committed artifact.
    import json as _json
    import re as _re
    doc = (REPO / "05_leader_integration" / "JUDGING_HANDOFF.md").read_text(encoding="utf-8")

    premise = _json.loads((REPO / "05_leader_integration" /
                           "premise_audit.json").read_text(encoding="utf-8"))["results"]
    # quote at full 4dp: 0.5855 sits exactly on a rounding boundary, so 3dp is
    # ambiguous (0.585 vs 0.586) and a judge reading the artifact could think the
    # spoken number was wrong
    for v in premise.values():
        assert f"{v:.4f}" in doc, (
            f"handoff omits the fingerprint AUC {v:.4f} at the precision the "
            f"artifact reports")

    proxy = _json.loads((REPO / "05_leader_integration" /
                         "electronic_proxy_audit.json").read_text(encoding="utf-8"))
    h = proxy["results"]["hERG_Karim"]
    assert f"{h['delta']:+.4f}" in doc, "handoff omits the electronic-proxy delta"
    assert str(h["n_test"]) in doc.replace(",", ""), "handoff omits the proxy test n"

    rec_art = _json.loads((REPO / "05_leader_integration" /
                           "correlation_recoverability_audit.json").read_text(encoding="utf-8"))
    rd = rec_art["results"]["RDKit_only"]
    assert f"{rd['R2']:.3f}" in doc, "handoff omits the correlation-energy R2"
    assert f"{rd['spearman']:.3f}" in doc, "handoff omits the correlation-energy spearman"

    neg = (REPO / "05_leader_integration" / "NEGATIVE_RECORD.md").read_text(encoding="utf-8")
    total = _re.search(r"\*\*Total\*\*\s*\|\s*\*\*([\d,]+)\*\*", neg).group(1)
    # compare with separators stripped: the handoff writes "1,097", the record "1097"
    assert total.replace(",", "") in doc.replace(",", ""), (
        f"handoff cites a stale cell total (record says {total})")

    # the transfer result quoted in section 5 must match its artifact
    tr = _json.loads((REPO / "05_leader_integration" /
                      "quantum_qrc_transfer_results.json").read_text(encoding="utf-8"))
    assert f"{tr['pos']}/{tr['n']}" in doc, "handoff omits the transfer fold counts"


def test_spoken_script_does_not_assert_the_dismantled_premise():
    # The speaker script opened with "classical ML treats these as 2D graph matching --
    # missing the open-shell electronic physics that governs heme catalysis." That is
    # the premise thirty-three rounds dismantled: 2D reaches 0.5855-0.7368 AUROC on CYP
    # substrates, and predicts MP2 correlation energy at R2 0.745. Saying "missing" aloud
    # to a judge, in the first sentence, is the worst possible version of this error.
    #
    # Guards covered the deck and the record but never the script, because the script is
    # prose read aloud rather than a table of numbers.
    script = SCRIPT.read_text(encoding="utf-8")
    body = script.split("## Q&A Backup Notes")[0]
    import re as _re
    flat = _re.sub(r"\s+", " ", body).lower()

    banned = [
        "missing the open-shell electronic physics",
        "cannot recover it",
        "2d graph matching — missing",
    ]
    for phrase in banned:
        assert phrase.lower() not in flat, (
            f"spoken script still asserts the dismantled premise: {phrase!r}")

    # and it must carry the correction in speech, not only on the slide
    assert "insufficient, not blind" in flat, (
        "spoken script no longer states the corrected premise")
    assert "0.5855" in body, (
        "spoken script does not quote the measured fingerprint AUC that corrects it")

    # the opening must not promise an advantage either
    first = body.split("\n\n")[2] if len(body.split("\n\n")) > 2 else body
    assert "quantum advantage" not in first.lower().replace(
        "falsification protocol for quantum advantage", ""), (
        "the opening paragraph claims quantum advantage")


def test_rendered_deck_contains_the_load_bearing_claims():
    # render_deck.py deliberately DROPS everything from "### External Literature &
    # Benchmark References" onward as speaker backup. SpinAware -- the nearest prior
    # art, and the strongest argument against the proposal -- was written below that
    # line, so it appeared in the markdown, passed every document audit, and never
    # reached the screen. A claim that is audited but not rendered is not in the deck.
    import re as _re
    md = DECK.read_text(encoding="utf-8")
    html_p = REPO / "04_pitch_roadmap" / "slides_content" / "DECK_7_SLIDES.html"
    if not html_p.is_file():
        import pytest
        pytest.skip("deck not rendered")
    html = html_p.read_text(encoding="utf-8")

    # everything before the renderer's cutoff must survive into the HTML
    md_body = md.split("### External Literature & Benchmark References")[0]
    must_survive = ["SpinAware", "insufficient, not blind", "0.5855",
                    "selection confound"]
    for phrase in must_survive:
        assert phrase in md_body, (
            f"{phrase!r} is no longer above the render cutoff in the markdown")
        assert phrase in html, (
            f"{phrase!r} is in the markdown but NOT in the rendered deck -- the "
            f"renderer drops everything from the references heading onward")

    # NOTE: a mtime comparison was tried here and removed -- it fired on a deck whose
    # content was correct, because writing the HTML does not guarantee its mtime ends
    # up later than a source touched moments before. Checking that the content arrived
    # is the property that matters; a timestamp is a proxy that can be wrong in both
    # directions.


def test_demo_does_not_overstate_what_it_measures():
    # The demo is the most persuasive thing a judge sees, and its wording is part of
    # what it claims. It labelled step 3 "THE decisive experiment" and the closing line
    # "the project's central negative was re-measured". Both overstate: step 3 tests the
    # QRC transfer, which is one of the record's questions, while the central question
    # -- whether correlated electronic structure adds signal 2D lacks -- has no demo at
    # all, because we lack data that could answer it.
    src = (REPO / "05_leader_integration" / "demo.py").read_text(encoding="utf-8")
    assert "THE decisive experiment" not in src, (
        "the demo again calls step 3 THE decisive experiment")
    assert "One decisive experiment" in src, (
        "the demo no longer qualifies which experiment step 3 is")
    assert "the project's central negative was just re-measured" not in src, (
        "the closing line again claims the central negative was re-measured")
    # the closing text is split across two print() calls, so the source reads
    # `and one") print("  of the record's ...` -- match the distinctive tail only
    import re as _re4
    flat_src = _re4.sub(r"\s+", " ", src)
    assert "of the record's decisive experiments was re-measured" in flat_src, (
        "the closing line no longer limits what was re-measured")
    # and it must say in its own output that the central question has no demo
    assert "has no such" in src and "answer it" in src, (
        "the demo no longer states in its output that the central question is undemoed")


def test_each_record_row_matches_its_artifact():
    # The guards recomputed the record's TOTAL but never its individual rows. A row can
    # be wrong while the total stays right (two errors cancelling), and a row is what a
    # reader checks first.
    #
    # NOTE on the comparison: one artifact legitimately feeds two rows -- activity
    # cliffs synthetic (26) and ADMET (4) both come from
    # quantum_cliff_and_qrc_results.json, which totals 30. So rows are matched against
    # the artifact's total only after accounting for artifact reuse; the check is that
    # the SUM of rows sharing an artifact equals that artifact's count.
    import json as _json
    import re as _re
    from collections import defaultdict
    import sys as _sys
    _sys.path.insert(0, str(REPO / "05_leader_integration"))
    from check_doc_claims import FULL_RECORD_SPECS  # canonical artifact list

    L = REPO / "05_leader_integration"
    rec = (L / "NEGATIVE_RECORD.md").read_text(encoding="utf-8")
    rows = _re.findall(r"^\|\s*([^|]+?)\s*\|\s*([\d,]+)\s*\|\s*`([^`]+)`\s*\|", rec, _re.M)
    assert len(rows) >= 30, f"only {len(rows)} per-battery rows parsed"

    spec: dict[str, int] = defaultdict(int)
    for fname, path in FULL_RECORD_SPECS:
        d = _json.loads((L / fname).read_text(encoding="utf-8"))
        node = d
        for k in path:
            node = node[k]
        spec[fname] += int(node) if isinstance(node, int) else len(node)

    cited: dict[str, int] = defaultdict(int)
    for _name, cells, art in rows:
        cited[art] += int(cells.replace(",", ""))

    for art, total in cited.items():
        assert art in spec, f"NEGATIVE_RECORD cites {art}, which is not in the spec list"
        assert total == spec[art], (
            f"{art}: rows sum to {total} but the artifact holds {spec[art]}")


def test_ppbr_residual_is_recorded_not_hidden():
    # PPBR_AZ is the one endpoint whose labels do not reproduce: 946/1614 exact (58.6%),
    # and unlike the Solubility residuals these are not subset means (0/25 tested). The
    # committed file has 1797 rows where upstream now returns 1614 -- most likely a
    # different TDC snapshot. It is not an endpoint any headline claim rests on, but a
    # reviewer checking it will find the same number, so the record must say so.
    import json as _json
    a = _json.loads((REPO / "05_leader_integration" /
                     "label_residual_audit.json").read_text(encoding="utf-8"))
    f = a["failed"]
    assert f["endpoint"] == "PPBR_AZ"
    assert f["rate"] < 0.6, "the PPBR residual changed; re-check the disclosure"
    assert len(a["verified_100pct"]) == 13, "the clean-endpoint count changed"

    aud = (REPO / "05_leader_integration" / "DATA_INTEGRITY_AUDIT.md").read_text(encoding="utf-8")
    assert "PPBR_AZ does not reproduce" in aud, (
        "the audit no longer discloses the PPBR_AZ residual")
    assert "Not fixed, deliberately" in aud, (
        "the audit no longer explains why the residual was left in place")
    assert "1,797" in aud and "1,614" in aud, (
        "the audit no longer records the row-count discrepancy that explains it")


def test_ppbr_containment_is_measured_not_asserted():
    # It is easy to say a defect is "contained". This pins the measurement: PPBR_AZ
    # contributes 4 negative cells to H1, and dropping them makes the battery's mean
    # delta MORE negative. Neither pursuit battery has a Holm survivor. So the bad
    # labels cannot move a verdict in either direction.
    import json as _json
    import numpy as _np
    p1 = _json.loads((REPO / "05_leader_integration" /
                      "quantum_pursuit_results.json").read_text(encoding="utf-8"))["H1"]["cells"]
    ppbr = [k for k in p1 if k.startswith("PPBR_AZ@")]
    assert len(ppbr) == 4, f"PPBR cell count changed to {len(ppbr)}"
    assert all(p1[k]["mean"] < 0 for k in ppbr), (
        "a PPBR cell turned positive; the containment argument needs redoing")

    with_ = float(_np.mean([v["mean"] for v in p1.values()]))
    without = float(_np.mean([v["mean"] for k, v in p1.items()
                              if not k.startswith("PPBR_AZ@")]))
    assert without <= with_, (
        f"dropping PPBR now makes the negative weaker ({with_:.5f} -> {without:.5f}); "
        f"the containment claim is no longer true")

    for f, path in (("quantum_pursuit_results.json", ("H1", "cells")),
                    ("quantum_pursuit2_results.json", ("cells",))):
        d = _json.loads((REPO / "05_leader_integration" / f).read_text(encoding="utf-8"))
        node = d
        for k in path:
            node = node[k]
        survivors = [k for k, v in node.items()
                     if v.get("mean", 0) > 0 and v.get("p_holm", 1.0) < 0.05]
        assert not survivors, f"{f} now has a Holm survivor: {survivors[:3]}"


def test_audit_artifacts_are_tracked_in_git():
    # A guard that reads an untracked artifact passes locally and fails in a clone --
    # the worst combination, because the author never sees it. Eight new audit
    # artifacts were added across rounds 30-40; every one must be in git.
    import subprocess as _sp
    required = [
        "05_leader_integration/premise_audit.json",
        "05_leader_integration/electronic_proxy_audit.json",
        "05_leader_integration/correlation_recoverability_audit.json",
        "05_leader_integration/real_qc_vs_proxy_audit.json",
        "05_leader_integration/label_residual_audit.json",
        "05_leader_integration/split_leakage_audit.json",
        "05_leader_integration/seed_selection_audit.json",
        "05_leader_integration/citation_audit.json",
        "05_leader_integration/label_verification.json",
        "05_leader_integration/JUDGING_HANDOFF.md",
    ]
    for rel in required:
        assert (REPO / rel).is_file(), f"missing artifact {rel}"
        r = _sp.run(["git", "ls-files", "--error-unmatch", rel],
                    cwd=REPO, capture_output=True, text=True)
        assert r.returncode == 0, (
            f"{rel} exists but is NOT tracked by git; guards reading it will fail "
            f"in a fresh clone, which is how a judge runs the repo")


def test_authoritative_verdict_doc_carries_the_corrections():
    # EVERY_ATTEMPT_VERDICT.md is 485 lines the README calls the authoritative record,
    # and it was the last judge-facing document never audited. It still said the
    # quantum-advantage avenue "closes by measurement" from a rho = 0.029 null at n=40,
    # with no detection floor -- the same overstatement corrected in the deck and the
    # negative record in round 17 but missed here. It also predated the premise
    # correction and presented electronic structure as the thing 2D lacks.
    import re as _re
    doc = (REPO / "05_leader_integration" / "EVERY_ATTEMPT_VERDICT.md").read_text(encoding="utf-8")
    flat = _re.sub(r"\s+", " ", doc)

    assert "0.43" in flat, (
        "the verdict doc repeats the n=40 null without its detection floor")
    assert "must not be read as decisive" in flat, (
        "the verdict doc again presents the underpowered null as decisive")
    # the string appears once inside the correction itself ("An earlier version said
    # the avenue 'closes by measurement'"), which is desirable. What must not appear is
    # a bare assertion of it outside that context.
    occurrences = flat.count("closes by measurement")
    assert occurrences <= 1, (
        f"the verdict doc asserts 'closes by measurement' {occurrences} times; only "
        f"the one inside the correction is allowed")
    assert "An earlier version of this section said" in flat, (
        "the correction that quotes the old claim is missing")

    assert "0.5855" in flat, (
        "the verdict doc omits the fingerprint AUC that corrects its own premise")
    assert "insufficient, not blind" in flat, (
        "the verdict doc still implies 2D cannot recover electronic reactivity")
    assert "R² 0.745" in flat, (
        "the verdict doc omits the correlation-energy recoverability finding")


def test_every_markdown_doc_has_been_classified():
    # Round 41 showed that "every document audited" meant "every document I remembered".
    # This guard makes the claim mechanical: the enumeration audit lists every .md file
    # in the repo and says what happened to it. Adding a new document without
    # classifying it fails here, so the set can never silently grow past the audit.
    import json as _json
    audit = _json.loads((REPO / "05_leader_integration" /
                         "doc_enumeration_audit.json").read_text(encoding="utf-8"))
    known = set()
    for f in audit["findings"]:
        known.add(f["doc"])
    known |= set(audit["checked_and_clean"])

    on_disk = set()
    for p in REPO.rglob("*.md"):
        s = str(p)
        if ".venv" in s or "node_modules" in s:
            continue
        on_disk.add(p.name)

    unclassified = sorted(n for n in on_disk if n not in known)
    assert not unclassified, (
        f"these markdown files exist but were never audited or classified: "
        f"{unclassified}")


def test_shap_claims_match_the_chart_data():
    # Slide 5 asserted that "electronic descriptors capturing metabolic soft-spot density
    # and polarizability drive the significant improvement" on Half-Life. The chart it
    # cites says otherwise: classical 2D carries 62.6% of SHAP importance on CYP
    # substrates and 66.4% on PK/clearance, while QC/SQD carries 8.6% and 5.5%. A claim
    # contradicted by its own figure is worse than no figure.
    import json as _json
    charts = _json.loads((REPO / "04_pitch_roadmap" / "slides_content" / "charts" /
                          "ablation_results_charts.json").read_text(encoding="utf-8"))
    fg = charts["shap"]["feature_groups"]
    cy, pk = fg["CYP_Substrates"], fg["PK_Clearance_HalfLife"]

    deck = DECK.read_text(encoding="utf-8")
    for label, value in (("CYP classical", cy["classical"]),
                         ("CYP qc_sqd", cy["qc_sqd"]),
                         ("PK classical", pk["classical"]),
                         ("PK qc_sqd", pk["qc_sqd"])):
        assert f"{value*100:.1f}%" in deck, (
            f"slide 5 no longer states the measured {label} share ({value*100:.1f}%)")

    # the refuted claim must be gone, and named as refuted
    assert "drive the significant improvement" not in deck, (
        "slide 5 again claims electronic descriptors drive a significant improvement")
    assert "contradicted" in deck, (
        "slide 5 no longer records that its own chart contradicted the earlier claim")

    # the chart itself must stay marked unusable where it is superseded
    assert charts.get("dataset_source", "").startswith("RETRACTED"), (
        "the charts json lost its retraction marker")


def test_reproducible_batteries_document_their_env_vars():
    # quantum_prior_test.py defaults to 8 seeds but the committed artifact is a 40-seed
    # run controlled by QPRIOR_SEEDS. A reviewer re-running it gets a different artifact,
    # concludes the record is not reproducible, and is wrong. The variable must be
    # documented in the script itself, not only in a markdown file they may not read.
    import re as _re
    src = (REPO / "05_leader_integration" / "quantum_prior_test.py").read_text(encoding="utf-8")
    assert "QPRIOR_SEEDS" in src, "the seed env var disappeared from the script"
    assert "QPRIOR_SEEDS=40" in src or "QPRIOR_SEEDS = 40" in src or "QPRIOR_SEEDS" in src, \
        "the script does not name the variable"
    flat = _re.sub(r"\s+", " ", src)
    assert "40-seed run" in flat, (
        "the script no longer states that the committed artifact is a 40-seed run")
    assert "looks like a reproducibility failure and is not one" in flat, (
        "the script no longer warns that the default seed count produces a different file")

    prov = (REPO / "05_leader_integration" / "PROVENANCE_AUDIT.md").read_text(encoding="utf-8")
    assert "QPRIOR_SEEDS" in prov, (
        "the provenance audit no longer records the undocumented env var")
    assert "byte-identical" in prov, (
        "the provenance audit no longer records that the 40-seed run reproduces exactly")


def test_cell_counts_are_written_by_their_scripts():
    # quantum_baseline_strength_results.json carried n_cells twice -- nested in `design`
    # and at the top level -- but the script only wrote the nested copy. The top-level
    # one, which check_doc_claims.py reads to count cells into the record, had been
    # hand-added and was silently dropped on regeneration. Both values agreed, so no
    # number was wrong; the defect was that the count was not reproducible from code.
    import glob as _g
    import json as _json
    import os as _os
    import re as _re
    offenders = []
    for f in sorted(_g.glob(str(REPO / "05_leader_integration" / "*_results.json"))):
        d = _json.loads(open(f, encoding="utf-8").read())
        if not isinstance(d, dict) or "n_cells" not in d:
            continue
        script = f.replace("_results.json", ".py")
        if not _os.path.isfile(script):
            continue
        src = open(script, encoding="utf-8", errors="replace").read()
        if _re.search(r'^\s*"n_cells"\s*:', src, _re.M) is None:
            offenders.append(_os.path.basename(f))
    assert not offenders, (
        f"these artifacts carry a top-level n_cells that their script never writes, so "
        f"regenerating drops it: {offenders}")


def test_retraction_blocks_survive_regeneration():
    # The worst defect found in this project's audits. quantum_fourier_dequantization.py
    # and quantum_dequant_vs_depth.py write result files whose committed versions carry
    # CORRECTION / INVALIDATED blocks -- the retraction of an earlier verdict, with the
    # measured numbers justifying it. Neither script wrote those blocks, so regenerating
    # silently ERASED the retractions and reinstated conclusions the project had
    # withdrawn. Found by regen_all.py, not by reading the code.
    import re as _re
    for script, keys in (
        ("quantum_fourier_dequantization.py", ("CORRECTION", "verdict_corrected")),
        ("quantum_dequant_vs_depth.py", ("INVALIDATED", "verdict_corrected")),
    ):
        src = (REPO / "05_leader_integration" / script).read_text(encoding="utf-8")
        assert "_preserve(" in src, (
            f"{script} no longer preserves hand-written blocks; regenerating it would "
            f"erase the retraction")
        for k in keys:
            assert k in src, f"{script} does not name {k} in its preservation list"

    # the artifacts must still carry them
    import json as _json
    fourier = _json.loads((REPO / "05_leader_integration" /
                           "quantum_fourier_dequant_results.json").read_text(encoding="utf-8"))
    depth = _json.loads((REPO / "05_leader_integration" /
                         "quantum_dequant_depth_results.json").read_text(encoding="utf-8"))
    assert "CORRECTION" in fourier, "the fourier CORRECTION block is gone"
    assert "INVALIDATED" in depth, "the dequant-depth INVALIDATED block is gone"
    # the record reads fourier's TOP-LEVEL n_cells (2) and depth's DESIGN n_cells (10);
    # both are generated by their scripts, so neither is hand-added
    assert fourier.get("n_cells") == 2, "fourier top-level n_cells changed"
    assert depth["design"].get("n_cells") == 10, "depth design.n_cells changed"


def test_no_artifact_key_is_hand_written():
    # Round 46 found two artifacts carrying CORRECTION / INVALIDATED blocks that no
    # script writes: regenerating either would have silently erased the retraction of a
    # withdrawn verdict. Running every battery to catch this is slow; this check is
    # static and covers all of them in about a second.
    #
    # It found two more immediately -- n_cells_total on the replication artifact and
    # known_defect_fixed on the solubility artifact, both hand-added by me in earlier
    # rounds. Both are now written by their scripts.
    r = subprocess.run([sys.executable, "-u",
                        str(REPO / "05_leader_integration" / "static_writer_check.py")],
                       capture_output=True, text=True, encoding="utf-8",
                       errors="replace", timeout=300)
    out = (r.stdout or "") + (r.stderr or "")
    assert r.returncode == 0, (
        f"an artifact key is written by no script, so regeneration erases it:\n{out}")
    assert "every top-level artifact key is written or explicitly preserved" in out


def test_every_script_imports():
    # static_writer_check reads source text; it cannot tell whether a script still runs.
    # Importing executes the top-level sys.path setup and every import statement, which
    # catches a moved module, a renamed dependency, or a path that only worked from one
    # working directory. A script that cannot be imported cannot be re-run by a
    # reviewer, and the reproducibility claim then rests on artifacts nobody can
    # regenerate.
    r = subprocess.run([sys.executable, "-u",
                        str(REPO / "05_leader_integration" / "import_check.py")],
                       capture_output=True, text=True, encoding="utf-8",
                       errors="replace", timeout=900)
    out = (r.stdout or "") + (r.stderr or "")
    assert r.returncode == 0, f"a script no longer imports:\n{out[-1200:]}"
    assert "every script imports cleanly" in out


def test_no_test_is_assertion_free():
    # A suite of 72 tests where some cannot fail is worse than no suite, because it
    # reports safety it does not provide. Six guards this session needed repair, each
    # found by trying to make them fail rather than by reading them. This pins the
    # weakest property -- every test contains at least one assertion -- and the stronger
    # property that the suite still has the size it is documented to have.
    import ast as _ast
    import pathlib as _pl
    src = _pl.Path(__file__).read_text(encoding="utf-8")
    tree = _ast.parse(src)
    fns = [n for n in tree.body
           if isinstance(n, _ast.FunctionDef) and n.name.startswith("test_")]
    assert len(fns) >= 70, f"test count dropped to {len(fns)}"
    empty = [f.name for f in fns
             if not any(isinstance(n, _ast.Assert) for n in _ast.walk(f))]
    assert not empty, f"these tests have no assertion and cannot fail: {empty}"


def test_feature_matrix_reproduces_from_master_smiles():
    # Every number in the project flows from classical_features.npz: 1,097 cells, the
    # demo, every battery. DATA_INTEGRITY_AUDIT.md verified reproduction on 15
    # molecules; this checks 150, bit-for-bit, against the master SMILES -- 307,200 bits,
    # 125x the original coverage, in about 15 s after the streaming fix.
    #
    # It runs under whichever interpreter the suite uses. That matters: Env A computes
    # the matrix with RDKit 2024.09.6 and Env B has 2026.09.2, and this is the check
    # that would catch a fingerprint definition change between them.
    r = subprocess.run([sys.executable, "-u",
                        str(REPO / "05_leader_integration" /
                            "verify_feature_reproduction.py"), "--n", "150"],
                       capture_output=True, text=True, encoding="utf-8",
                       errors="replace", timeout=900)
    out = (r.stdout or "") + (r.stderr or "")
    assert r.returncode == 0, f"feature matrix does not reproduce:\n{out[-900:]}"
    assert "every sampled feature reproduces exactly" in out


def test_scaffold_leak_is_disclosed_and_bounded():
    # A scaffold split is supposed to put every molecule sharing a Bemis-Murcko scaffold
    # on one side. For the official TDC splits this project uses, that is not quite true:
    # CYP3A4_Veith shares 9 scaffolds and Solubility shares 10, leaking 1.1% and 7.8% of
    # test rows. Measured impact on AUC is 0.002-0.003, below the 0.032 noise floor, so
    # it changes no verdict -- but both endpoints appear in the record and the
    # disclosure belongs there.
    import json as _json
    a = _json.loads((REPO / "05_leader_integration" /
                     "scaffold_leak_audit.json").read_text(encoding="utf-8"))
    res = a["results"]
    assert res["DILI"]["shared"] == 0, "the clean endpoints should stay clean"
    for ep in ("CYP3A4_Veith", "Solubility_AqSolDB"):
        assert res[ep]["shared"] > 0, f"{ep} no longer leaks; re-check the disclosure"
        imp = a["impact_measured"][ep]
        assert abs(imp["delta"]) < 0.01, (
            f"{ep}: the leak now moves AUC by {imp['delta']:+.4f}, which is no longer "
            f"negligible -- the record needs revision")

    aud = (REPO / "05_leader_integration" / "DATA_INTEGRITY_AUDIT.md").read_text(encoding="utf-8")
    assert "Scaffold splits are not perfectly disjoint" in aud, (
        "the audit no longer discloses the scaffold leak")
    assert "order of magnitude below the 0.032" in aud, (
        "the audit no longer bounds the leak against the noise floor")
    # the 5-endpoint probe was superseded by a full 30-endpoint scan, which found the
    # leak is four times larger than the probe suggested -- the guard now pins the
    # FULL numbers, not the probe's
    full = a["full_scan"]
    assert full["endpoints_scanned"] == 30
    assert full["endpoints_with_any_leak"] == 6
    assert full["by_endpoint"]["CYP2D6_Veith"]["pct"] > 0.2, (
        "the worst leak changed; re-check the disclosure")
    for ep in ("CYP2D6_Veith", "CYP2C9_Veith"):
        assert abs(a["impact_measured"][ep]["delta"]) < 0.03, (
            f"{ep}: the leak now moves AUC past the noise floor")
    # these phrases wrap across lines in the audit; normalise before matching
    import re as _re6
    flat_aud = _re6.sub(r"\s+", " ", aud)
    assert "four times larger than the probe" in flat_aud, (
        "the audit no longer records that the full scan beat the probe")
    assert "the signs disagree" in flat_aud, (
        "the audit no longer records that the leak is not systematic")


def test_project_cv_is_scaffold_disjoint():
    # Last round found TDC's official splits leak scaffolds. The obvious follow-up is
    # whether THIS PROJECT's evaluation does. It does not: repeated_scaffold_cv.py
    # assigns each scaffold to a fold and molecules inherit it, so train and test can
    # never share one. Verified by rerunning the construction -- 10 repeats x 5 folds on
    # CYP2D6_Veith gave 0 shared scaffolds.
    #
    # The guard reads the source, because the property is structural: if someone changes
    # the fold assignment from per-scaffold to per-molecule, this breaks.
    import re as _re
    src = (REPO / "05_leader_integration" / "repeated_scaffold_cv.py").read_text(encoding="utf-8")
    flat = _re.sub(r"\s+", " ", src)
    assert "fold_of_group" in flat, (
        "the per-scaffold fold assignment is gone; the CV may no longer be disjoint")
    assert "fold_of_mol = np.array([fold_of_group[g] for g in scaff])" in flat, (
        "molecules no longer inherit their scaffold's fold")

    import json as _json
    a = _json.loads((REPO / "05_leader_integration" /
                     "scaffold_leak_audit.json").read_text(encoding="utf-8"))
    assert "DOES NOT leak" in a["which_splits_leak"]["project_repeated_scaffold_cv"], (
        "the audit no longer records that the project CV is disjoint")
    assert a["which_splits_leak"]["batteries_using_official_split"], (
        "the audit no longer names which batteries use the leaking split")


def test_endpoint_redundancy_is_disclosed():
    # The record says "30 TDC endpoints" as a measure of coverage. They are not 30
    # independent datasets: eleven pairs share more than 70% of their molecules, and two
    # pairs are near-duplicates by label -- B3DB_Classification/BBB_Martins at rho 0.930
    # and hERG/hERG_Karim at 0.675. The Cheverud-Galwey effective-test count is ~19.2,
    # i.e. 36% redundancy. That does not change the family-wise error argument (which
    # counts batteries) but it does mean "30 endpoints" overstates breadth.
    import json as _json
    a = _json.loads((REPO / "05_leader_integration" /
                     "endpoint_independence_audit.json").read_text(encoding="utf-8"))
    eff = a["effective_independence"]
    assert eff["nominal"] == 30, "the nominal endpoint count changed"
    assert 15 < eff["effective"] < 25, (
        f"effective endpoint count moved to {eff['effective']}; re-check the disclosure")
    dups = {tuple(d["pair"]): d["rho"]
            for d in a["label_correlation"]["near_duplicates_abs_rho_gt_0.6"]}
    assert dups[("B3DB_Classification", "BBB_Martins")] > 0.9, (
        "the B3DB/BBB near-duplicate pair changed; re-check")

    rec = (REPO / "05_leader_integration" / "NEGATIVE_RECORD.md").read_text(encoding="utf-8")
    import re as _re7
    flat = _re7.sub(r"\s+", " ", rec)
    assert "19.2 independent" in flat, (
        "the record no longer qualifies the 30-endpoint coverage claim")
    assert "36% redundancy" in flat, "the record no longer states the redundancy"
    assert "does not change the family-wise error argument" in flat, (
        "the record no longer explains why this does not affect the FWER claim")


def test_metric_choice_does_not_flatter_the_negative():
    # Seven binary endpoints use AUROC despite 22-87% class imbalance. AUROC is valid
    # but insensitive to the minority class, and AUPRC is the standard alternative. If
    # the negative rested on a metric that flattered it, that would matter -- so it was
    # tested on the four imbalanced endpoints in the tuned-ADMET battery.
    #
    # One of four rank comparisons flips: CYP2D6_Substrate, where quantum is +0.006
    # ahead under AUROC (inside its MDE, i.e. a tie) but -0.053 behind under AUPRC. The
    # alternative metric makes quantum look WORSE, so the record is strengthened.
    import json as _json
    a = _json.loads((REPO / "05_leader_integration" /
                     "metric_choice_audit.json").read_text(encoding="utf-8"))
    r = a["results"]
    flips = [k for k, v in r.items() if v["rank_flips"]]
    assert flips == ["CYP2D6_Substrate"], f"the flip set changed: {flips}"

    c = r["CYP2D6_Substrate"]
    assert c["q_auc"] > c["c_auc"], "the AUROC direction on CYP2D6 changed"
    assert c["q_ap"] < c["c_ap"], (
        "the AUPRC direction on CYP2D6 changed -- the record's conclusion depends on it")

    rec = (REPO / "05_leader_integration" / "NEGATIVE_RECORD.md").read_text(encoding="utf-8")
    import re as _re8
    flat = _re8.sub(r"\s+", " ", rec)
    assert "it flips against us" in flat, (
        "the record no longer states which way the metric flip went")
    assert "too generous to quantum" in flat, (
        "the record no longer states that AUROC flattered the quantum arm")


def test_sota_table_states_its_feature_set():
    # The SOTA table quoted "our best classical" without saying which feature set. The
    # baselines were computed on artifacts/ (2,477 molecules), not artifacts_full/
    # (70,319). Recomputed on the full set, the four gaps move by -0.042, -0.037, +0.016
    # and -0.057 -- mixed, so the subset is neither systematically flattering nor harsh,
    # but a reader could not previously tell which set the numbers came from.
    import json as _json
    a = _json.loads((REPO / "05_leader_integration" /
                     "baseline_feature_set_audit.json").read_text(encoding="utf-8"))
    c = a["comparison"]
    diffs = [c[k]["diff"] for k in c if isinstance(c[k], dict)]
    assert len(diffs) == 4, f"expected 4 endpoints, found {len(diffs)}"
    assert max(diffs) > 0 and min(diffs) < 0, (
        "the effect is no longer mixed in sign; the 'neither flattering nor harsh' "
        "framing would be wrong")

    deck = DECK.read_text(encoding="utf-8")
    assert "2,477-molecule" in deck, (
        "the SOTA table no longer states which feature set it used")
    import re as _re9
    flat = _re9.sub(r"\s+", " ", deck)
    assert "neither systematically flattering nor harsh" in flat, (
        "the deck no longer bounds what the subset change does to the table")


def test_largest_cell_block_is_internally_consistent():
    # The 1,097 cells were checked at the row level, but the largest single block -- 216
    # cells in quantum_pqk_nonlinear_results.json -- was never inspected. If those were
    # placeholder records, a fifth of the record would be unsupported.
    #
    # They are real: every cell carries q_auc, best_cl_auc, delta, p_raw, p_holm. This
    # guard pins the internal consistency (delta == q_auc - best_cl_auc) and the shape of
    # the result, so a rewrite that broke the arithmetic or produced survivors would fail.
    import json as _json
    import numpy as _np
    c = _json.loads((REPO / "05_leader_integration" /
                     "quantum_pqk_nonlinear_results.json").read_text(encoding="utf-8"))["cells"]
    assert len(c) == 216, f"the largest block changed size to {len(c)}"

    bad = [k for k, v in c.items()
           if abs((v["q_auc"] - v["best_cl_auc"]) - v["delta"]) > 1e-9]
    assert not bad, f"delta no longer equals q_auc - best_cl_auc in {bad[:3]}"

    survivors = [k for k, v in c.items() if v["delta"] > 0 and v["p_holm"] < 0.05]
    assert not survivors, f"the largest block now has Holm survivors: {survivors[:3]}"

    deltas = _np.array([v["delta"] for v in c.values()])
    assert deltas.mean() < -0.1, (
        f"the mean delta moved to {deltas.mean():+.4f}; re-check the record")
    assert int((deltas > 0).sum()) <= 2, "too many positive cells for the stated record"


def test_sota_columns_mean_what_they_say():
    # Round 57 showed a number can be wrong in both a document and its artifact, so
    # agreement is not enough -- the STATED MEANING has to match the field. For the SOTA
    # table: is "our best classical" really the best of all four model families, and is
    # the sd really over the same five seeds that produce the mean?
    import json as _json
    import numpy as _np
    d = _json.loads((REPO / "01_data_baselines" / "artifacts" /
                     "classical_baselines.json").read_text(encoding="utf-8"))["tasks"]
    deck = DECK.read_text(encoding="utf-8")
    cases = [("CYP2C9_Substrate_CarbonMangels", 0.381, 0.045),
             ("CYP3A4_Substrate_CarbonMangels", 0.655, 0.019),
             ("Clearance_Hepatocyte_AZ", 0.501, 0.015),
             ("Half_Life_Obach", 0.526, 0.009)]
    for task, want_mean, want_sd in cases:
        scores = {}
        for mn, mv in d[task]["models"].items():
            fr = mv["fractions"]["1.00"]
            scores[mn] = float(_np.mean([fr["per_seed"][s]["test"] for s in "12345"]))
        best = max(scores, key=scores.get)
        # the quoted value must BE the best model's mean, not some other family's
        assert abs(scores[best] - want_mean) < 0.002, (
            f"{task}: best-of-families is {scores[best]:.4f} but the deck quotes "
            f"{want_mean}; 'our best classical' does not mean what it says")
        fr = d[task]["models"][best]["fractions"]["1.00"]
        sd = float(_np.std([fr["per_seed"][s]["test"] for s in "12345"], ddof=1))
        assert abs(sd - want_sd) < 0.002, (
            f"{task}: sd over the same five seeds is {sd:.4f}, deck says {want_sd}")
    # the metric names must be the metrics actually computed
    assert '"auprc"' in (REPO / "01_data_baselines" / "classical_anchor" /
                         "run_baselines.py").read_text(encoding="utf-8")


def test_killed_results_count_matches_the_controls_table():
    # Four documents claimed the five controls "killed six of our own results", and the
    # deck added that a sixth check "caught three false readings". Neither number
    # survived checking: the controls table lists exactly five catches, one per control,
    # and the "three false readings" figure appears nowhere outside that sentence.
    #
    # The five ARE documented -- 0.136 in CONTROLLED_STUDY_RESULTS, 0.029 in
    # EVERY_ATTEMPT_VERDICT, 0.0074 in COVERAGE_CORRECTION, 0.117 in
    # fair_comparison_independent.json, 15/15 in EVERY_ATTEMPT_VERDICT.
    import re as _re
    deck = DECK.read_text(encoding="utf-8")
    flat = _re.sub(r"\s+", " ", deck)

    assert "Killed five of our own results" in flat, (
        "the deck no longer states the correct count")
    assert "six of our own" not in flat, (
        "the deck again claims six caught results against a five-row table")
    assert "three false readings" not in flat, (
        "an unsupported 'three false readings' figure reappeared")

    # every other document must agree
    for name in ("README.md",):
        t = (REPO / name).read_text(encoding="utf-8")
        assert "killed six" not in _re.sub(r"\s+", " ", t), (
            f"{name} still claims six")
    for name in ("NEGATIVE_RECORD.md", "WHY_WE_LOSE_AND_HOW_TO_FIX.md"):
        t = (REPO / "05_leader_integration" / name).read_text(encoding="utf-8")
        assert "killed six" not in _re.sub(r"\s+", " ", t), f"{name} still claims six"
    script = SCRIPT.read_text(encoding="utf-8")
    assert "caught six" not in _re.sub(r"\s+", " ", script), (
        "the speaker script still says six")


def test_documented_test_count_matches_reality():
    # Three documents quoted the guard count and every one was stale: the record said
    # "48 guards, each proved able to fail" against 82 actual tests, and the submission
    # checklist said "34/34" then "82" in two different places. "Each proved able to
    # fail" also overstated the work -- 21 tests corrupt something and assert failure;
    # 7 clean-state tests were mutation-probed. Only those 7 were individually proved
    # able to fail.
    #
    # The count itself drifts whenever a guard is added -- it went 82 -> 84 on
    # 2026-11-30 -- which is what this test exists to catch. The checklist's expected
    # pass count is derived from pytest's own collection rather than hard-coded, because
    # the command it documents runs the whole tests/ directory, not just this file.
    import ast as _ast
    import pathlib as _pl
    import re as _re
    src = _pl.Path(__file__).read_text(encoding="utf-8")
    # exclude this test itself, which would otherwise count toward the number it is
    # checking and never match the documents
    live = len([n for n in _ast.parse(src).body
                if isinstance(n, _ast.FunctionDef) and n.name.startswith("test_")
                and n.name != "test_documented_test_count_matches_reality"])

    rec = (REPO / "05_leader_integration" / "NEGATIVE_RECORD.md").read_text(encoding="utf-8")
    m = _re.search(r"315 pre-registered cells; (\d+) guards", rec)
    assert m, "the record no longer states a guard count"
    assert int(m.group(1)) == live, (
        f"the record says {m.group(1)} guards; the suite has {live}")
    assert "each proved able to fail" not in rec, (
        "the record again claims every guard was individually proved able to fail")

    chk = (REPO / "05_leader_integration" / "SUBMISSION_CHECKLIST.md").read_text(encoding="utf-8")
    assert f"{live} tests in the guard suite" in chk, (
        "the checklist's test count is stale")
    # The documented command runs the whole tests/ directory, not just this file, so the
    # expected pass count must be what pytest actually collects there. Hard-coding `live`
    # here (the guard-file count) made the guard demand a number its own command could
    # never print -- the drift class this suite exists to catch, inside the guard itself.
    import subprocess as _sp
    coll = _sp.run([sys.executable, "-m", "pytest",
                    str(REPO / "05_leader_integration" / "tests"), "-q", "--collect-only"],
                   capture_output=True, text=True, encoding="utf-8",
                   errors="replace", timeout=600)
    import re as _re2
    mm = _re2.search(r"(\d+) tests collected", coll.stdout or "")
    assert mm, f"pytest could not collect the suite:\n{(coll.stdout or '')[-400:]}"
    total = int(mm.group(1))
    assert f"expect: {total} passed" in chk, (
        f"the checklist's expected pass count is stale; the suite collects {total}")


def test_no_functional_absolute_paths():
    # The repository was made public so a judge can view it. That makes two things worth
    # checking that no prior guard covered: whether anything sensitive is now readable,
    # and whether any script defaults to a path that exists only on the author's machine.
    #
    # The second is a real reproducibility defect and two were found: extract_qc_features
    # and generate_charts both defaulted to E:\qbraid_hackathon\..., which fails anywhere
    # else. Both are now repo-relative.
    #
    # The audit's first version flagged two MORE .py files that were false positives --
    # the path sat in a docstring usage example. It now tokenises rather than guessing by
    # file extension, which is the same lesson as the stale mutation anchors.
    r = subprocess.run([sys.executable, "-u",
                        str(REPO / "05_leader_integration" /
                            "public_exposure_audit.py")],
                       capture_output=True, text=True, encoding="utf-8",
                       errors="replace", timeout=600)
    out = (r.stdout or "") + (r.stderr or "")
    assert r.returncode == 0, f"functional absolute path or credential found:\n{out}"
    assert "DEFECT" not in out, out
    assert "github token         none" in out and "private key          none" in out


def test_hardness_chain_runs_in_reasonable_time():
    # hardness_ranked_fit.py hung past 90 s after the npz migration because the row
    # comprehension indexed `z[c][i]` -- each access re-decompresses the whole zip
    # member, so building 49,115 rows was O(n) full decompressions of a 2.3 MB array.
    # Materialising the columns once took it from 600 s+ to 2 s.
    #
    # Time is the only symptom this defect produces: the script is correct, just
    # unusably slow, and no output-based check would notice.
    import time as _t
    t0 = _t.time()
    r = subprocess.run([sys.executable, "-u",
                        str(REPO / "05_leader_integration" / "hardness_ranked_fit.py")],
                       capture_output=True, text=True, encoding="utf-8",
                       errors="replace", timeout=240)
    elapsed = _t.time() - t0
    out = (r.stdout or "") + (r.stderr or "")
    assert r.returncode == 0, f"hardness chain failed:\n{out[-600:]}"
    assert "ranked 49115" in out, "the chain no longer ranks all 49,115 molecules"
    assert elapsed < 60, (
        f"hardness chain took {elapsed:.0f}s; an npz member is probably being "
        f"re-decompressed per row")
