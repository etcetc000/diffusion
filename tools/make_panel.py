#!/usr/bin/env python3
"""Writes panel.svg.fragment: the halftone's 25 x 9 dots (nodes 0-224, Reaction's grid) and the 11 stock greys.
Run from the repo root: python3 tools/make_panel.py > panel.svg.fragment
Grid and greys must match display.h (dots_x, dots_y) and display.cpp (pitch, top, level shades).
Strokes are paths written transform first, as Reaction's header paths that draw on the device.
"""
DOTS_X, DOTS_Y, PITCH, TOP = 25, 9, 480 / 25, 40.2
STOCK = ['#000000', '#323232', '#4B4B4B', '#5A5A5A', '#646464', '#707070', '#7D7D7D', '#969696', '#AFAFAF', '#CBCBCB', '#CDCDCD']
STROKE = 'M-5.374,-4.5255 L4.5255,5.374 L5.374,4.5255 L-4.5255,-5.374 Z'  # 14 x 1.2 px at 45 degrees, leaning '\\' (Reaction leans '/')
out = ['<g id="diffusion_panel">', '<!-- engraved strokes (scaled by display.cpp); the stock header stays above y 20 -->']
for j in range(DOTS_Y):
    for i in range(DOTS_X):
        out.append(f'  <path id="diffusion_node_{j * DOTS_X + i}" transform="matrix(1 0 0 1 {PITCH * (i + .5):.1f} {TOP + PITCH * j:.1f})" d="{STROKE}" fill="#CDCDCD" stroke="#CDCDCD" stroke-width="0.5"/>')
out += [f'<circle id="diffusion_palette_{i}" cx="640" cy="0" r="1" fill="{g}" stroke="{g}" stroke-width="1"/>' for i, g in enumerate(STOCK)]
out.append('</g>')
print('\n'.join(out))
