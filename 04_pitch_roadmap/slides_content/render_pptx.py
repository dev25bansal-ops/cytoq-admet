"""Render DECK_7_SLIDES.md into an editable PPTX, keeping titles, bullets and tables.

WHY THIS EXISTS
---------------
The deck was shipped only as Markdown + HTML. A judge or presenter may need an
editable PowerPoint. This converter parses the same source the HTML renderer
uses, so the PPTX cannot drift from the deck: every title, bullet run and table
row is taken from `DECK_7_SLIDES.md`, and each slide carries the speaker-script
text for that slide in its PowerPoint notes.

DESIGN
------
- One slide per `## Slide N` section.
- `### Heading` becomes a bold bullet; body prose becomes wrapped bullets.
- Markdown tables become native PowerPoint tables.
- Blockquote lines become italic callout bullets.
- Inline `**bold**` / `` `code` `` markers are stripped (plain runs; the deck
  uses bold sparingly and PowerPoint notes carry the emphasis).
- Speaker notes for slide N are copied from `SPEAKER_SCRIPT.md` section N.

Usage:
    python 04_pitch_roadmap/slides_content/render_pptx.py
Writes: 04_pitch_roadmap/slides_content/DECK_7_SLIDES.pptx
"""
from __future__ import annotations

import re
from pathlib import Path

from pptx import Presentation
from pptx.util import Inches, Pt

HERE = Path(__file__).resolve().parent
MD = HERE / "DECK_7_SLIDES.md"
SCRIPT = HERE / "SPEAKER_SCRIPT.md"
OUT = HERE / "DECK_7_SLIDES.pptx"

SLIDE_W, SLIDE_H = Inches(13.333), Inches(7.5)


def strip_md(s: str) -> str:
    s = re.sub(r"\*\*(.+?)\*\*", r"\1", s)
    s = re.sub(r"`([^`]*)`", r"\1", s)
    s = s.replace("*", "")
    return s.strip()


def parse_deck(md: str):
    parts = re.split(r"^## Slide ", md, flags=re.M)[1:]
    slides = []
    for part in parts:
        lines = part.splitlines()
        title_line = strip_md(lines[0].lstrip("# ").strip()).replace("—", "-").replace("�", "-")
        blocks, buf_table = [], []
        for ln in lines[1:]:
            t = ln.strip()
            if t.startswith("|") and t.endswith("|"):
                cells = [c.strip() for c in t.strip("|").split("|")]
                if not all(re.fullmatch(r":?-{2,}:?", c) for c in cells):
                    buf_table.append(cells)
                continue
            if buf_table:
                blocks.append(("table", buf_table)); buf_table = []
            if not t or t == "---":
                continue
            if t.startswith("### "):
                blocks.append(("heading", strip_md(t[4:])))
            elif t.startswith(">"):
                blocks.append(("quote", strip_md(t.lstrip("> "))))
            elif t.startswith(("- ", "* ")):
                blocks.append(("bullet", strip_md(t[2:])))
            elif t.startswith("#"):
                blocks.append(("heading", strip_md(t.lstrip("# "))))
            else:
                blocks.append(("para", strip_md(t)))
        if buf_table:
            blocks.append(("table", buf_table))
        slides.append((title_line, blocks))
    return slides


def parse_script(script: str) -> list[str]:
    parts = re.split(r"^## Slide ", script, flags=re.M)[1:]
    notes = []
    for part in parts:
        body = part.split("\n", 1)[1] if "\n" in part else ""
        body = body.split("\n---")[0]
        paras = [strip_md(p) for p in body.splitlines()
                 if p.strip() and not p.strip().startswith(">")]
        notes.append("\n\n".join(paras))
    return notes


def add_table(slide, rows, top):
    n_rows, n_cols = len(rows), max(len(r) for r in rows)
    width = SLIDE_W - Inches(1.0)
    shape = slide.shapes.add_table(n_rows, n_cols, Inches(0.5), top,
                                   width, Inches(0.3 * n_rows))
    tbl = shape.table
    for r, row in enumerate(rows):
        for c in range(n_cols):
            cell = tbl.cell(r, c)
            cell.text = strip_md(row[c]) if c < len(row) else ""
            for p in cell.text_frame.paragraphs:
                for run in p.runs:
                    run.font.size = Pt(11 if r else 12)
                    run.font.bold = r == 0
    return shape.height


def main() -> int:
    slides = parse_deck(MD.read_text(encoding="utf-8"))
    notes = parse_script(SCRIPT.read_text(encoding="utf-8")) if SCRIPT.is_file() else []

    prs = Presentation()
    prs.slide_width, prs.slide_height = SLIDE_W, SLIDE_H
    blank = prs.slide_layouts[6]

    for idx, (title, blocks) in enumerate(slides):
        slide = prs.slides.add_slide(blank)
        tb = slide.shapes.add_textbox(Inches(0.5), Inches(0.28),
                                      SLIDE_W - Inches(1.0), Inches(0.75))
        tf = tb.text_frame
        tf.text = title
        tf.paragraphs[0].runs[0].font.size = Pt(24)
        tf.paragraphs[0].runs[0].font.bold = True

        body = slide.shapes.add_textbox(Inches(0.5), Inches(1.05),
                                        SLIDE_W - Inches(1.0), Inches(5.9))
        btf = body.text_frame
        btf.word_wrap = True
        first = True
        y = Inches(1.05)
        for kind, payload in blocks:
            if kind == "table":
                y += add_table(slide, payload, y) + Inches(0.15)
                first = True
                continue
            p = btf.paragraphs[0] if first else btf.add_paragraph()
            if first:
                btf.text = ""
                first = False
            run = p.add_run()
            run.text = payload
            size, bold, italic = 13, False, False
            if kind == "heading":
                size, bold = 16, True
            elif kind == "quote":
                italic = True
            elif kind == "bullet":
                run.text = "• " + run.text
            run.font.size = Pt(size)
            run.font.bold = bold
            run.font.italic = italic
            p.space_after = Pt(5)

        if idx < len(notes) and notes[idx]:
            slide.notes_slide.notes_text_frame.text = notes[idx]

    prs.save(OUT)
    print(f"wrote {OUT} ({OUT.stat().st_size:,} bytes, {len(prs.slides)} slides)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
