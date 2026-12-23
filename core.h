#pragma once
#include <opxy/effect/Effect.hpp>

namespace diffusion {
// The buffer's last words hold the smear allpasses (a power of two, Gillet's
// masked layout). Before them: the echo line (whole 64-frame blocks, a word a frame: 16-bit L/R
// mantissas), then one shift word per block (block floating point, fx.cpp).
// Rings, in the block scratch: the mould (8 cells for each of warble and resonance) and the slow shift
// ring (8 each for orbit, wear and bloom), whose spots live for seconds.
const opxy::u32 mould_regions = 2;
const opxy::u32 mould_cells = 8 * mould_regions;
const opxy::u32 shift_cells = 24;
const opxy::u32 scratch_words = 4 * 64 + 128 + mould_cells + shift_cells;  // block scratch: send and loop per channel, a tap span; the rings (i16 u and v)
const opxy::u32 smear_words = 4096;  // two 2048-word lines, left then right, full 32-bit samples
const opxy::u32 shortest_line = 8192;
const opxy::u32 erode_cells = 64;  // erosion field: one echo period around a ring

// At most opxy::effect_buffered_state_bytes; storage starts zeroed and is never destroyed.
struct State {
    opxy::u32 write, written;           // echo frame index; frames written since initialize
    opxy::u32 smear_ptr;                // allpass write pointer, decrementing
    opxy::i32 target, time;             // tempo offset (with hysteresis) and its slew, Q8 frames
    opxy::i32 offset_l, offset_r;       // read offsets at the end of the last block, Q8 frames
    opxy::i32 wob, wob_smooth, wob_target, wob_coef;  // tape warble: Q8 frames ×3, Q31 per block
    opxy::u32 seed;                     // warble random
    opxy::i32 hp_l, hp_r;               // loop high-pass
    opxy::i32 ic1_l, ic2_l, ic1_r, ic2_r;  // loop resonant low-pass (TPT SVF integrators)
    opxy::i32 peak, gain;               // loop limiter, Q31
    opxy::i32 smooth_fb, smooth_tone, smooth_mould;  // Q31
    opxy::i16 activity[mould_regions];  // each effect's mould activity, smoothed, Q15
    opxy::i32 shift_activity[3], shift_target[3];  // orbit, wear, bloom: each region's activity (glides per block), Q15
    opxy::u32 shift_seed, orbit_phase;  // the shift ring's own random; orbit's slow LFO phase
    opxy::u32 beat_clock;               // blocks: the shift ring steps every 32
    opxy::u16 mould_tick;               // blocks since the mould ring last stepped
    opxy::u32 smear;                    // 1 while the smear runs (hysteresis)
    opxy::u32 erode_pos;                // where the write head sits on the erosion ring, Q24 cells
    opxy::i16 erode_u[erode_cells], erode_v[erode_cells];  // erosion field, Q15
    opxy::u32 primed;                   // smear cleared, controls and offsets set; bit 1 steps erosion
};
void initialize(State& state);
void process(State& state, opxy::Buffer buffer, const opxy::Transport& transport,
             opxy::Channel left, opxy::Channel right, opxy::Parameters parameters);
}
