"""One command a judge can run: reproduce the headline claims from committed data.

WHY THIS EXISTS
---------------
The rubric rewards demonstrable, runnable work, and every claim in this project is
currently spread across verifier scripts a judge would have to know to run
individually. `WHY_WE_LOSE_AND_HOW_TO_FIX.md` ranks a live demo as one of the two
remaining highest-value actions.

This is that demo. It runs in about 15 seconds, needs no network, and does three
things in sequence:

  1. RE-DERIVES the headline numbers from committed artifacts (not from prose).
  2. CHECKS every document against those numbers, so a claim that drifted fails.
  3. RE-RUNS the transfer experiment that decides the project's conclusion, and
     shows the quantum arm losing to the tuned classical one on real molecules.

Step 3 is the important one. A demo that only prints stored numbers proves nothing
-- anyone can print. This one recomputes the result from the raw feature matrix and
labels each time it runs, so a judge who doubts the negative can watch it being
measured.

What it does NOT do: re-run the 40 batteries (several take minutes to hours) or the
full 75-config tuning sweep (that is `quantum_qrc_transfer.py`, ~2 min). It re-runs
a reduced but honest version: the same arms, the same nested selection, fewer
configs, and it reports that reduction rather than hiding it.

Usage:
    python 05_leader_integration/demo.py
Exit 0 iff every check passes.
"""
from __future__ import annotations

import os as _os
for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS",
           "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    _os.environ.setdefault(_v, "1")

import json
import subprocess
import sys
import time
from pathlib import Path

try:
    import numpy as np
    import pandas as pd
    from sklearn.decomposition import PCA
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import StratifiedKFold
    from sklearn.preprocessing import StandardScaler
except ModuleNotFoundError as exc:
    # A judge on a clean machine must not see a traceback. Two of the four
    # interpreters on the development box lack these packages, so this is a
    # realistic failure, not a hypothetical one.
    print()
    print(f"  MISSING DEPENDENCY: {exc.name}")
    print(f"  This interpreter ({sys.executable}) does not have the scientific stack.")
    print()
    print("  Run the demo with the project's own environment instead:")
    print()
    print("    01_data_baselines/.venv/Scripts/python.exe "
          "05_leader_integration/demo.py")
    print("    02_quantum_chemistry_sqd/.venv/Scripts/python.exe "
          "05_leader_integration/demo.py")
    print()
    print("  Either works. Setup instructions are in README.md under")
    print("  'Python Environments'.")
    print()
    raise SystemExit(2)

REPO = Path(__file__).resolve().parents[1]
L = REPO / "05_leader_integration"
sys.path.insert(0, str(L))

FEATS = REPO / "01_data_baselines" / "artifacts_full" / "classical_features.npz"
SPLITS = REPO / "01_data_baselines" / "artifacts_full"

NQ = 7
ALPHAS = (0.25, 0.40, 0.60)
DEPTHS = (2, 3)
CS = (0.3, 1.0)
ENDPOINT = "DILI"   # the transfer endpoint with the largest measured headroom


def rule(c="-"):
    print(c * 72)


def step(n, title):
    print()
    rule("=")
    print(f"  STEP {n}: {title}")
    rule("=")


def run(script: str) -> tuple[int, str]:
    r = subprocess.run([sys.executable, "-u", str(L / script)],
                       capture_output=True, text=True, encoding="utf-8",
                       errors="replace")
    return r.returncode, (r.stdout or "") + (r.stderr or "")


def read_npz_array(path: Path, member: str, rows=None) -> np.ndarray:
    """Read one .npy member out of a zipped .npz, optionally keeping only some rows.

    WHY NOT np.load: `np.load` on an .npz decompresses EVERY member fully on first
    access. `classical_features.npz` holds morgan_fp at 576 MB uncompressed, so a
    demo that needs 475 of 70,319 rows still peaked at 741 MB -- enough to swap on a
    small VM, and the single largest resource risk in the live demo. Streaming the
    member costs the same ~1 second and peaks around 36 MB.

    Rows are selected out of the decompression stream, so the full member is never
    held in memory.
    """
    import zipfile
    with zipfile.ZipFile(path) as zf, zf.open(f"{member}.npy") as fh:
        version = np.lib.format.read_magic(fh)
        shape, _fortran, dtype = np.lib.format.read_array_header_1_0(fh)
        if rows is None:
            buf = fh.read()
            return np.frombuffer(buf, dtype=dtype).reshape(shape).copy()
        rows = np.asarray(rows, dtype=np.int64)
        n_cols = int(np.prod(shape[1:])) if len(shape) > 1 else 1
        row_bytes = n_cols * dtype.itemsize
        out = np.empty((len(rows),) + shape[1:], dtype=dtype)
        order = np.argsort(rows)
        sorted_rows = rows[order]
        prev = -1
        for k, r in enumerate(sorted_rows):
            skip = (int(r) - prev - 1) * row_bytes
            if skip:
                fh.seek(skip, 1)
            chunk = fh.read(row_bytes)
            if len(chunk) != row_bytes:
                raise IOError(f"{member}: truncated at row {r}")
            out[order[k]] = np.frombuffer(chunk, dtype=dtype).reshape(shape[1:] or ())
            prev = int(r)
        return out


REQUIRED = {
    "classical feature matrix": FEATS,
    "DILI split": SPLITS / f"task_{ENDPOINT}_seed1.csv",
    "headline verifier": L / "verify_headline_numbers.py",
    "claim checker": L / "check_doc_claims.py",
}


def preflight() -> bool:
    """Check the demo's inputs before printing anything a judge might mistake for a run.

    A missing artifact produced a raw FileNotFoundError traceback mid-demo. On stage
    that reads as "the project is broken", when the real cause is a partial clone or
    a file not yet downloaded -- and steps 1 and 2 would have passed, making it look
    like the quantum measurement itself crashed. Fail clearly and early instead.
    """
    missing = [(name, path) for name, path in REQUIRED.items() if not path.is_file()]
    if not missing:
        return True
    print()
    rule("!")
    print("  DEMO CANNOT RUN -- required inputs are missing")
    rule("!")
    for name, path in missing:
        try:
            shown = path.relative_to(REPO)
        except ValueError:
            shown = path
        print(f"    - {name:28s} {shown}")
    print()
    print("  These are data and verifier files that ship with the repository.")
    print("  If you cloned shallowly or copied only part of the tree, re-clone in full:")
    print()
    print("      git clone <repository-url>")
    print("      cd qbraid_hackathon")
    print("      01_data_baselines/.venv/Scripts/python.exe "
          "05_leader_integration/demo.py")
    print()
    print("  Nothing has been measured or reported. This is not a result.")
    print()
    return False


def main() -> int:
    t0 = time.time()
    failures: list[str] = []
    if not preflight():
        return 2

    print()
    rule("#")
    print("#  CytoQ-ADMET -- live demo")
    print("#  Every number below is recomputed on this machine, from committed data.")
    print("#  Nothing is read from a slide.")
    rule("#")

    # ---------------------------------------------------------------- step 1
    step(1, "Headline numbers, re-derived from the artifacts")
    rc, out = run("verify_headline_numbers.py")
    tail = [ln for ln in out.splitlines() if ln.strip().startswith(("[PASS]", "[FAIL]"))]
    print(f"  {len(tail)} headline checks recomputed")
    for ln in tail[-3:]:
        print(f"    {ln.strip()[:100]}")
    if rc != 0:
        failures.append("headline numbers did not reproduce")
        print("  !! FAILED")
    else:
        print(f"  -> OK: all {len(tail)} figures reproduce from the committed artifacts")

    # ---------------------------------------------------------------- step 2
    step(2, "Every document checked against those numbers")
    rc2, out2 = run("check_doc_claims.py")
    if rc2 != 0:
        failures.append("a document contradicts the artifacts")
        for ln in out2.splitlines():
            if "FAIL" in ln:
                print(f"    {ln.strip()[:110]}")
        print("  !! FAILED: a claim drifted from its artifact")
    else:
        print("  -> OK: deck, README and record all agree with the artifacts")
        print("     (this is what stops a stale number surviving into the submission)")

    # ---------------------------------------------------------------- step 3
    step(3, "One decisive experiment, re-run live: does the quantum win transfer?")
    print(f"  Endpoint: {ENDPOINT} (largest measured headroom of 14 endpoints)")
    print(f"  Arms: 7-qubit re-uploading reservoir vs tuned classical controls")
    print(f"  Reduced grid for demo speed: {len(ALPHAS)}x{len(DEPTHS)}x{len(CS)} = "
          f"{len(ALPHAS)*len(DEPTHS)*len(CS)} configs per arm (full run uses 75)")
    print()

    from quantum_pqk_nonlinear import rdm_features, reupload_statevectors

    df = pd.read_csv(SPLITS / f"task_{ENDPOINT}_seed1.csv")

    # Load ONLY the rows this endpoint needs. np.load on the archive decompresses all
    # 70,319 rows (632 MB as float32) before a single index is applied, which made the
    # demo peak at 741 MB -- enough to swap on a small VM. Read the id vector first,
    # then slice per array so the big matrix is never materialised whole.
    ids = read_npz_array(FEATS, "mol_ids").astype(str)
    idx = {m: i for i, m in enumerate(ids)}
    keep = df["mol_id"].astype(str).isin(idx).values
    df = df.loc[keep].reset_index(drop=True)
    rows = np.array([idx[m] for m in df["mol_id"].astype(str)], dtype=int)
    assert len(rows) == len(df), "row selection misaligned with the split file"
    # Streamed, not np.load: the archive's morgan_fp member is 576 MB uncompressed and
    # np.load materialises all of it, peaking the demo at 741 MB to use 475 rows. The
    # streaming reader peaks at ~36 MB for the same 1 second.
    X = np.hstack([read_npz_array(FEATS, "morgan_fp", rows),
                   read_npz_array(FEATS, "rdkit_desc", rows)]).astype(np.float64)
    y = (df["y"].astype(float).values >= 0.5).astype(int)
    print(f"  {len(y)} real molecules, {X.shape[1]} descriptors, "
          f"{y.mean():.1%} positive")

    qrc_w = 3 * NQ + NQ * (NQ - 1) // 2

    def rff(A, n_dim, gamma, seed):
        rs = np.random.default_rng(seed)
        W = rs.normal(scale=np.sqrt(2.0 * gamma), size=(A.shape[1], n_dim))
        b = rs.uniform(0, 2 * np.pi, size=n_dim)
        return np.cos(A @ W + b)

    def elm(A, n_dim, alpha, seed):
        rs = np.random.default_rng(seed)
        W = rs.normal(scale=2.0 * alpha, size=(A.shape[1], n_dim))
        b = rs.uniform(-1, 1, size=n_dim)
        return np.tanh(A @ W + b)

    skf = StratifiedKFold(5, shuffle=True, random_state=0)
    deltas, qs, cs_ = [], [], []
    for fi, (tr, te) in enumerate(skf.split(X, y)):
        pca = PCA(n_components=NQ, random_state=fi).fit(X[tr])
        Ptr, Pte = pca.transform(X[tr]), pca.transform(X[te])
        mx = np.maximum(np.abs(Ptr).max(axis=0), 1e-6)
        Qtr = np.pi * np.clip(Ptr / mx, -1, 1)
        Qte = np.pi * np.clip(Pte / mx, -1, 1)

        qf_tr, qf_te, cf_tr, cf_te, ef_tr, ef_te = {}, {}, {}, {}, {}, {}
        for a in ALPHAS:
            for d in DEPTHS:
                qf_tr[(a, d)] = np.hstack(rdm_features(
                    reupload_statevectors(Qtr, depth=d, alpha=a, nq=NQ), nq=NQ))
                qf_te[(a, d)] = np.hstack(rdm_features(
                    reupload_statevectors(Qte, depth=d, alpha=a, nq=NQ), nq=NQ))
                cf_tr[(a, d)] = rff(Qtr, qrc_w, a ** 2, fi * 97 + int(a * 100) + d)
                cf_te[(a, d)] = rff(Qte, qrc_w, a ** 2, fi * 97 + int(a * 100) + d)
                ef_tr[(a, d)] = elm(Qtr, qrc_w, a, fi * 97 + int(a * 100) + d)
                ef_te[(a, d)] = elm(Qte, qrc_w, a, fi * 97 + int(a * 100) + d)

        # nested: choose config on an inner split of train only
        rs = np.random.default_rng(500 + fi)
        perm = rs.permutation(len(tr))
        itr, iva = perm[:int(0.75 * len(tr))], perm[int(0.75 * len(tr)):]
        ytr = y[tr]

        def pick(ftr_, y_):
            best, cfg = -np.inf, None
            for k, F in ftr_.items():
                sc = StandardScaler().fit(F[itr])
                for C in CS:
                    lr = LogisticRegression(C=C, max_iter=1000).fit(
                        sc.transform(F[itr]), y_[itr])
                    s = roc_auc_score(y_[iva], lr.predict_proba(sc.transform(F[iva]))[:, 1])
                    if s > best:
                        best, cfg = s, (k, C)
            return cfg

        (qk, qC) = pick(qf_tr, ytr)
        (ck, cC) = pick(cf_tr, ytr)
        (ek, eC) = pick(ef_tr, ytr)

        # The selected config's features must cover EVERY row, because score()
        # indexes them with full-array train/test indices. Slicing one fold's
        # matrix directly is the INDEX_AUDIT.md shape and raises here rather than
        # scoring at chance -- which is the behaviour that fix bought.
        def full(ftr_, fte_, k):
            return np.vstack([ftr_[k], fte_[k]])

        idx_tr = np.arange(len(tr))
        idx_te = np.arange(len(tr), len(tr) + len(te))
        y_full = np.concatenate([y[tr], y[te]])

        def score(F, C):
            sc = StandardScaler().fit(F[idx_tr])
            lr = LogisticRegression(C=C, max_iter=1000).fit(
                sc.transform(F[idx_tr]), y_full[idx_tr])
            return roc_auc_score(y_full[idx_te],
                                 lr.predict_proba(sc.transform(F[idx_te]))[:, 1])

        q = score(full(qf_tr, qf_te, qk), qC)
        c = max(score(full(cf_tr, cf_te, ck), cC), score(full(ef_tr, ef_te, ek), eC))
        qs.append(q); cs_.append(c); deltas.append(q - c)
        print(f"    fold {fi}: quantum {q:.4f}   tuned classical {c:.4f}   "
              f"delta {q - c:+.4f}")

    d = np.array(deltas)
    pos = int((d > 0).sum())
    print()
    print(f"  quantum mean   {np.mean(qs):.4f}")
    print(f"  classical mean {np.mean(cs_):.4f}")
    print(f"  folds won by quantum: {pos}/{len(d)}, mean delta {d.mean():+.4f}")
    if d.mean() <= 0:
        print(f"  -> The quantum arm loses on real ADMET, reproduced live.")
        print(f"     Agrees with the committed transfer test (10/45 folds, 0/15 on DILI).")
        print(f"     This measures ONE of the record's questions. The central one -- whether")
        print(f"     correlated electronic structure adds signal 2D lacks -- has no such")
        print(f"     demo, because we do not have data that could answer it.")
    else:
        failures.append("demo transfer result disagrees with the committed direction")
        print("  !! DISAGREES with the committed transfer test -- investigate")

    # ---------------------------------------------------------------- summary
    print()
    rule("=")
    if failures:
        print("  DEMO RESULT: FAILED")
        for f in failures:
            print(f"    - {f}")
        rule("=")
        return 1
    print(f"  DEMO RESULT: PASSED in {time.time() - t0:.1f}s")
    print("  All headline figures reproduce, every document agrees with them, and one")
    print("  of the record's decisive experiments was re-measured in front of you.")
    rule("=")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())