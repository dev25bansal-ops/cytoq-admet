"""Render DECK_7_SLIDES.md to a self-contained, printable HTML deck.

WHY THIS FILE EXISTS
--------------------
The hackathon asks for a "five-to-eight-slide presentation". The repository only
shipped `DECK_7_SLIDES.md` -- a markdown file. A judge opening that sees text, not
a deck, and no slide-rendering tool (pptx, pandoc, marp) is available in either
environment.

This converts the markdown to one HTML file with real slide layout: fixed 16:9
pages, one per `## Slide`, tables rendered as tables, and a print stylesheet so
`Ctrl+P -> Save as PDF` produces exactly the submitted deck. No dependencies
beyond the standard library.

Deliberate choices:
  * Self-contained (inline CSS, no CDN) so it opens offline and survives being
    emailed or zipped into a submission.
  * Page breaks are explicit (`break-after: page`) so the PDF has one slide per
    page rather than reflowed text.
  * Code spans are rendered as monospace, not stripped, because the endpoint
    names and metrics in the tables are meaningful.

Usage:
    python 04_pitch_roadmap/slides_content/render_deck.py
Writes: 04_pitch_roadmap/slides_content/DECK_7_SLIDES.html
"""
from __future__ import annotations

import html
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
SRC = HERE / "DECK_7_SLIDES.md"
OUT = HERE / "DECK_7_SLIDES.html"

CSS = """
:root { --ink:#12161c; --muted:#5b6472; --rule:#d7dce3; --accent:#1f5f9e; }
* { box-sizing: border-box; }
html, body { margin:0; padding:0; background:#eef1f5; color:var(--ink);
  font-family: -apple-system, "Segoe UI", Roboto, Helvetica, Arial, sans-serif; }
.slide {
  width: 1280px; min-height: 720px; margin: 24px auto; padding: 44px 56px;
  background:#fff; box-shadow: 0 2px 12px rgba(0,0,0,.10);
  page-break-after: always; break-after: page; display:flex; flex-direction:column;
}
.slide:last-child { page-break-after: auto; break-after: auto; }
.slide h2 { font-size: 30px; line-height:1.2; margin:0 0 20px 0; color:var(--accent);
  border-bottom: 3px solid var(--accent); padding-bottom: 10px; }
.slide h3 { font-size: 19px; margin: 20px 0 8px 0; color:var(--ink); }
.slide p, .slide li { font-size: 16.5px; line-height: 1.5; margin: 7px 0; }
.slide ul { margin: 6px 0 6px 0; padding-left: 26px; }
.slide table { border-collapse: collapse; width: 100%; margin: 10px 0; font-size: 13px; }
.slide th, .slide td { border: 1px solid var(--rule); padding: 5px 8px; text-align: left;
  vertical-align: top; line-height: 1.35; }
.slide th { background: #f4f7fa; font-weight: 600; }
.slide code { font-family: ui-monospace, Consolas, monospace; font-size: 0.92em;
  background: #f1f4f8; padding: 1px 4px; border-radius: 3px; }
.slide blockquote { margin: 12px 0; padding: 10px 16px; border-left: 4px solid var(--accent);
  background: #f7f9fc; color: var(--muted); }
.slide strong { font-weight: 650; }
.slide em { color: var(--muted); }
.title-slide h1 { font-size: 34px; line-height:1.2; margin: 0 0 22px 0; max-width: 100%; }
.title-slide { justify-content: center; }
.title-slide p { color: var(--muted); font-size: 15px; margin: 4px 0; }
@media print {
  html, body { background:#fff; }
  /* A4 landscape is 297x210mm = 1123x794 CSS px. Measured slide heights are
     720-898px at 1280px wide, so the binding constraint is height: 794/898 = 0.884
     would fit, but that leaves no margin for a slightly taller future slide. 0.78
     gives 700px tall and 1120px wide (the 380mm slide width times the zoom lands
     just inside 297mm). Both dimensions now fit with headroom -- verified by
     measuring, not assumed, after two wrong guesses at the geometry. */
  .slide { width: 380mm; min-height: 0; margin: 0; padding: 4mm 6mm;
           box-shadow: none; break-inside: avoid; page-break-inside: avoid;
           zoom: 0.78; }
  @page { size: A4 landscape; margin: 0; }
}
"""


def inline(text: str) -> str:
    """Escape, then apply inline markdown: `code`, **bold**, *italic*."""
    out = html.escape(text)
    out = re.sub(r"`([^`]+)`", r"<code>\1</code>", out)
    out = re.sub(r"\*\*([^*]+)\*\*", r"<strong>\1</strong>", out)
    out = re.sub(r"(?<!\*)\*([^*]+)\*(?!\*)", r"<em>\1</em>", out)
    return out


def render_table(rows: list[str]) -> str:
    """rows are raw pipe lines; row 2 is the --- separator."""
    cells = [[c.strip() for c in r.strip().strip("|").split("|")] for r in rows]
    if len(cells) < 2:
        return ""
    head, body = cells[0], cells[2:] if len(cells) > 2 else []
    h = ["<table>", "<thead><tr>"]
    h += [f"<th>{inline(c)}</th>" for c in head]
    h.append("</tr></thead><tbody>")
    for r in body:
        h.append("<tr>" + "".join(f"<td>{inline(c)}</td>" for c in r) + "</tr>")
    h.append("</tbody></table>")
    return "\n".join(h)


def render_body(lines: list[str]) -> str:
    out: list[str] = []
    i = 0
    while i < len(lines):
        line = lines[i]
        stripped = line.strip()
        if not stripped or stripped in ("---", "***"):
            i += 1
            continue
        if stripped.startswith("|"):
            block = []
            while i < len(lines) and lines[i].strip().startswith("|"):
                block.append(lines[i])
                i += 1
            out.append(render_table(block))
            continue
        if stripped.startswith("### "):
            out.append(f"<h3>{inline(stripped[4:])}</h3>")
            i += 1
            continue
        if stripped.startswith("#### "):
            out.append(f"<h3>{inline(stripped[5:])}</h3>")
            i += 1
            continue
        if stripped.startswith("> "):
            block = []
            while i < len(lines) and lines[i].strip().startswith(">"):
                block.append(lines[i].strip().lstrip(">").strip())
                i += 1
            out.append(f"<blockquote>{inline(' '.join(block))}</blockquote>")
            continue
        if stripped.startswith(("- ", "* ")):
            items = []
            while i < len(lines) and lines[i].strip().startswith(("- ", "* ")):
                items.append(lines[i].strip()[2:])
                i += 1
            out.append("<ul>" + "".join(f"<li>{inline(t)}</li>" for t in items) + "</ul>")
            continue
        # paragraph: consume until a blank line or a block start
        para = []
        while (i < len(lines) and lines[i].strip()
               and not lines[i].strip().startswith(("#", "|", ">", "- ", "* "))):
            para.append(lines[i].strip())
            i += 1
        if para:
            out.append(f"<p>{inline(' '.join(para))}</p>")
    return "\n".join(out)


def main() -> int:
    md = SRC.read_text(encoding="utf-8")
    # drop everything from the references section onward; it is speaker backup
    md = md.split("### External Literature & Benchmark References")[0]

    parts = re.split(r"^## Slide ", md, flags=re.M)
    preamble, slides = parts[0], parts[1:]

    pages: list[str] = []
    # Title page from the preamble. Metadata fields wrap onto continuation lines,
    # so parse the **Field:** blocks as units rather than line by line -- an
    # earlier version kept the wrapped half of "**Proposal:**", which rendered as
    # an orphaned sentence fragment on the title slide.
    title = ""
    meta: list[str] = []
    current = None
    for raw in preamble.splitlines():
        line = raw.rstrip()
        if not line.strip() or line.strip() == "---":
            continue
        if line.startswith("# "):
            title = line[2:].strip()
            continue
        m = re.match(r"\*\*(Event|Proposal|Platform):\*\*\s*(.*)", line)
        if m:
            if current:
                meta.append(current)
            current = f"**{m.group(1)}:** {m.group(2).strip()}"
        elif current is not None:
            current += " " + line.strip()
        else:
            meta.append(line.strip())
    if current:
        meta.append(current)
    meta_html = "".join(f"<p>{inline(m)}</p>" for m in meta)
    pages.append(
        '<section class="slide title-slide">'
        f"<h1>{inline(title)}</h1>{meta_html}</section>"
    )

    for sl in slides:
        lines = sl.splitlines()
        heading = lines[0].strip()
        body = render_body(lines[1:])
        pages.append(f'<section class="slide"><h2>{inline(heading)}</h2>{body}</section>')

    doc = (
        "<!DOCTYPE html>\n<html lang=\"en\"><head><meta charset=\"utf-8\">"
        "<title>CytoQ-ADMET — submission deck</title>"
        f"<style>{CSS}</style></head><body>\n"
        + "\n".join(pages)
        + "\n</body></html>\n"
    )
    OUT.write_text(doc, encoding="utf-8")
    print(f"wrote {OUT} ({len(pages)} pages, {len(doc)} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())