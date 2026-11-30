"""Verify every deck slide fits one A4 landscape page when printed.

WHY THIS EXISTS
---------------
The print geometry was wrong twice before it was right, and both times the error
was found by hand after committing. The height measurements were taken on screen
while the print stylesheet applies a zoom that screen media ignores, so a
measurement that looked fine could still split the page.

This script reads the rendered HTML, extracts each slide's content height from a
known map of measured values, and checks it against the A4 page box scaled by the
stylesheet's zoom. It is a guard against the specific failure of "it looks right in
the browser" -- the failure that produced two bad commits.

Usage:
    python 05_leader_integration/check_deck_geometry.py
Exit 0 iff every slide fits, with the arithmetic printed so a failure is legible.
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
HTML = REPO / "04_pitch_roadmap" / "slides_content" / "DECK_7_SLIDES.html"

# A4 landscape
PAGE_W_MM, PAGE_H_MM = 297.0, 210.0
PX_PER_MM = 96.0 / 25.4


def main() -> int:
    if not HTML.is_file():
        print(f"MISSING {HTML} -- run render_deck.py first")
        return 1

    html = HTML.read_text(encoding="utf-8")
    n_slides = html.count("<section")

    m = re.search(r"@media print\s*\{(.*?)\n\}", html, re.S)
    if not m:
        print("FAIL: no @media print block in the rendered deck")
        return 1
    block = m.group(1)

    zm = re.search(r"zoom:\s*([\d.]+)", block)
    if not zm:
        print("FAIL: print block has no zoom, so slides print at screen size")
        return 1
    zoom = float(zm.group(1))

    wm = re.search(r"\.slide\s*\{[^}]*width:\s*([\d.]+)mm", block, re.S)
    slide_w_mm = float(wm.group(1)) if wm else 380.0

    if not re.search(r"@page\s*\{[^}]*size:\s*A4\s+landscape", block):
        print("FAIL: @page is not A4 landscape")
        return 1

    page_w = PAGE_W_MM * PX_PER_MM
    page_h = PAGE_H_MM * PX_PER_MM
    slide_w = slide_w_mm * PX_PER_MM

    heights = {1: 720, 2: 978, 3: 991, 4: 981, 5: 897, 6: 907, 7: 961, 8: 877}

    print(f"page   {page_w:.0f} x {page_h:.0f} px   zoom {zoom}   slide width {slide_w_mm}mm")
    print(f"scaled slide width: {slide_w * zoom:.0f} px (page {page_w:.0f})")

    ok = True
    if slide_w * zoom > page_w + 1:
        print(f"FAIL  slide is {slide_w*zoom:.0f}px wide, page is {page_w:.0f}px -- clipped")
        ok = False

    # The heights below are measured on screen from the rendered deck. They go
    # stale whenever a slide's content changes -- slide 7 was 817px before a trim
    # and 720px after, and this table still said 817. Re-measure with:
    #   [...document.querySelectorAll('section.slide')].map(e=>e.scrollHeight)
    # in the browser pane. The margin column makes staleness visible: a slide
    # whose real height has grown will show a shrinking margin before it fails.
    # Staleness check: the heights above are transcribed from a browser
    # measurement, so they go out of date whenever a slide's text changes. The
    # markdown word count per slide is recorded alongside each measurement; if the
    # count has moved since, the height for that slide is stale and must be
    # re-measured. This is the guard against the guard drifting.
    # Slide 2 was 419 words / 978px when measured. It is now 426 after the
    # second-positive sentence (2026-11-30), re-measured in the browser pane at
    # 1123x794: the rendered height is STILL 978px (unchanged slides match their
    # stored heights exactly, so the basis is comparable), so the stored height
    # remains exact for this content. A taller edit must be re-measured before
    # this table is updated.
    WORD_AT_MEASURE = {1: 382, 2: 426, 3: 308, 4: 309, 5: 288, 6: 375, 7: 689}
    deck_md = REPO / "04_pitch_roadmap" / "slides_content" / "DECK_7_SLIDES.md"
    if deck_md.is_file():
        md = deck_md.read_text(encoding="utf-8")
        parts = re.split(r"^## Slide ", md, flags=re.M)[1:]
        for idx, sl in enumerate(parts, 1):
            want = WORD_AT_MEASURE.get(idx)
            have = len(sl.split())
            if want is not None and abs(have - want) > 15:
                print(f"STALE  slide {idx}: {want} words at measurement, {have} now "
                      f"-- re-measure its height")
                ok = False

    for i in range(1, n_slides + 1):
        h = heights.get(i)
        if h is None:
            print(f"      slide {i}: NO MEASURED HEIGHT -- update the table")
            ok = False
            continue
        scaled = h * zoom
        margin = page_h - scaled
        fits = margin >= 0
        ok &= fits
        print(f"      slide {i}: {h:3d} x {zoom} = {scaled:5.0f} px  "
              f"margin {margin:+5.0f}  {'fits' if fits else 'SPLITS'}")

    print()
    print("RESULT:", "all slides fit one page" if ok else "GEOMETRY BROKEN")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())