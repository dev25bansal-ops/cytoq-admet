"""Build the CytoQ-ADMET final report: concatenate parts, render Figure 1, print to PDF.

WHY THIS EXISTS
---------------
The submission needs a written project report to match the deck. The competitor's
report is A4 portrait, ~26 pages, navy cover, Cambria/Calibri, numbered sections
with tables, and a glossary plus evidence appendices. This reproduces that format
and carries our much larger evidence base.

HOW IT WORKS
------------
- The report is authored as five ordered HTML fragments (report_part1..5.html);
  this script concatenates them and renders the result to PDF with headless
  Chrome, which honours the @page A4 rules in report.css exactly.
- Before rendering it re-runs make_swimmer_plot.py, so Figure 1 and the deck JSON
  are regenerated from the committed artifacts rather than going stale.

Usage:
    python 04_pitch_roadmap/report/build_report.py
Writes:
    04_pitch_roadmap/report/CytoQ_ADMET_Final_Project_Report.html
    04_pitch_roadmap/report/CytoQ_ADMET_Final_Project_Report.pdf
"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
PARTS = [HERE / f"report_part{i}.html" for i in range(1, 6)]
OUT_HTML = HERE / "CytoQ_ADMET_Final_Project_Report.html"
OUT_PDF = HERE / "CytoQ_ADMET_Final_Project_Report.pdf"

CHROME_CANDIDATES = [
    Path(r"C:\Program Files\Google\Chrome\Application\chrome.exe"),
    Path(r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"),
    Path(r"C:\Program Files\Microsoft\Edge\Application\msedge.exe"),
]


def regenerate_figure() -> None:
    """Re-render the swimmer plot and its JSON from the committed artifacts."""
    py = ROOT / "01_data_baselines" / ".venv" / "Scripts" / "python.exe"
    script = ROOT / "05_leader_integration" / "make_swimmer_plot.py"
    if not (py.is_file() and script.is_file()):
        print("!! swimmer plot or venv missing; using the existing figure", file=sys.stderr)
        return
    r = subprocess.run([str(py), str(script)], capture_output=True, text=True)
    if r.returncode != 0:
        print("!! make_swimmer_plot failed; using the existing figure", file=sys.stderr)
        print(r.stderr[-800:], file=sys.stderr)
        return
    tail = [ln for ln in r.stdout.splitlines() if ln.startswith(("wrote", "max effect"))]
    for ln in tail:
        print("   ", ln)


def main() -> int:
    missing = [p.name for p in PARTS if not p.is_file()]
    if missing:
        print(f"missing report parts: {missing}", file=sys.stderr)
        return 1

    print("regenerating Figure 1 ...")
    regenerate_figure()

    html = "".join(p.read_text(encoding="utf-8") for p in PARTS)
    OUT_HTML.write_text(html, encoding="utf-8")
    print(f"wrote {OUT_HTML.name} ({len(html):,} chars)")

    chrome = next((c for c in CHROME_CANDIDATES if c.is_file()), None)
    if chrome is None:
        print("no Chrome/Edge found; HTML written, PDF not rendered", file=sys.stderr)
        return 1

    cmd = [
        str(chrome),
        "--headless=new",
        "--disable-gpu",
        "--no-sandbox",
        "--no-pdf-header-footer",
        f"--print-to-pdf={OUT_PDF}",
        OUT_HTML.resolve().as_uri(),
    ]
    print("rendering PDF with", chrome.name, "...")
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=240)
    if r.returncode != 0 or not OUT_PDF.is_file():
        print("PDF render failed", file=sys.stderr)
        print(r.stderr[-1500:], file=sys.stderr)
        return 1

    print(f"wrote {OUT_PDF.name} ({OUT_PDF.stat().st_size:,} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())