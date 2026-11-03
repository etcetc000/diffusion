#!/usr/bin/env python3
"""Writes panel.svg.fragment: the halftone's 36 x 13 dots (nodes 0-467, Reaction's grid; 14 rows overran the 64 KiB cap) and the 11 stock greys.
Run from the repo root: python3 tools/make_panel.py > panel.svg.fragment
Grid and greys must match display.h (dots_x, dots_y) and display.cpp (pitch, top, level shades).
Lines are short (cx/cy default to 0, one decimal): the SDK caps the artwork at 64 KiB.
"""
DOTS_X, DOTS_Y, PITCH, TOP = 36, 13, 480 / 36, 37
STOCK = ['#000000', '#323232', '#4B4B4B', '#5A5A5A', '#646464', '#707070', '#7D7D7D', '#969696', '#AFAFAF', '#CBCBCB', '#CDCDCD']
out = ['<g id="diffusion_panel">', '<!-- halftone dots (radius 3, scaled by display.cpp); the stock header stays above y 20 -->']
for j in range(DOTS_Y):
    for i in range(DOTS_X):
        out.append(f'<circle id="diffusion_node_{j * DOTS_X + i}" r="3" transform="matrix(1 0 0 1 {PITCH * (i + .5):.1f} {TOP + PITCH * j:.1f})" fill="#CDCDCD" stroke="#CDCDCD" stroke-width="0.5"/>')
out += [f'<circle id="diffusion_palette_{i}" cx="640" cy="0" r="1" fill="{g}" stroke="{g}" stroke-width="1"/>' for i, g in enumerate(STOCK)]
out.append('</g>')
print('\n'.join(out))
