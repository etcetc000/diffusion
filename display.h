#pragma once
#include <opxy/ui/Drawing.hpp>

namespace diffusion {
// Reaction's halftone, mirrored: the same 25 x 9 dots on a 19.2 px grid, centred under the stock
// header (within the 256 nodes every working device screen stays inside; 468 drew nothing).
const opxy::u32 dots_x = 25, dots_y = 9, dot_count = dots_x * dots_y;
// Gray-Scott cells: 25z x 9z, z = 1.5..3 in quarter steps set by Time (short echoes fine).
const opxy::u32 field_max = 75 * 27;

// Matches resources.display in definition.json: paths, points, nodes, texts, palette.
using Frame = opxy::draw::Frame<0, 0, dot_count, 0, 11>;

struct DisplayState {
    opxy::u32 started;              // 0 until the first frame after reset
    opxy::u32 nx, ny, zq;           // simulation size; zq = scale in quarters, 4..8
    opxy::u32 side;                 // which buffer holds the field
    opxy::u32 cursor_i, cursor_j;   // where the redraw scan starts: column and row
    opxy::i32 clock;                // Q10 seconds since the last front
    opxy::i32 travel;               // the part of a cell the fronts have drifted past the last shift, Q8
    opxy::i32 wob, wob_target, wob_coef;  // entry warble: Q8 dots, Q8 dots, Q15 per frame
    opxy::u16 lfsr, pad;
    opxy::u16 col_q8[dots_x], row_q8[dots_y];       // each dot column's / row's centre, Q8 cells
    opxy::u8 drawn[dot_count];                      // level each dot shows now: 0 hidden .. 15
    opxy::i16 u[2][field_max], v[2][field_max];
};
}
