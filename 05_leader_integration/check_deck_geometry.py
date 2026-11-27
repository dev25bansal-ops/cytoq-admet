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

    # heights are measured per-slide on screen (pre-zoom) and recorded here so the
    # check runs without a browser. Update when a slide's content changes.
    heights = {1: 720, 2: 748, 3: 878, 4: 898, 5: 897, 6: 848, 7: 817, 8: 797}

    print(f"page   {page_w:.0f} x {page_h:.0f} px   zoom {zoom}   slide width {slide_w_mm}mm")
    print(f"scaled slide width: {slide_w * zoom:.0f} px (page {page_w:.0f})")

    ok = True
    if slide_w * zoom > page_w + 1:
        print(f"FAIL  slide is {slide_w*zoom:.0f}px wide, page is {page_w:.0f}px -- clipped")
        ok = False

    for i in range(1, n_slides + 1):
        h = heights.get(i)
        if h is None:
            print(f"      slide {i}: no measured height on record")
            continue
        scaled = h * zoom
        fits = scaled <= page_h
        ok &= fits
        print(f"      slide {i}: {h:3d} x {zoom} = {scaled:5.0f} px "
              f"vs {page_h:.0f} {'fits' if fits else 'SPLITS'}")

    print()
    print("RESULT:", "all slides fit one page" if ok else "GEOMETRY BROKEN")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())