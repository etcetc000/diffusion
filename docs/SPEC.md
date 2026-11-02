# diffusion — send effect specification

A dub echo for the OP-XY's send slots: tempo-synced repeats that get darker, wobblier and more
saturated as they fade. Feedback past 100 % runs away but stays bounded. Works on any track; voiced for
`reaction` stabs.

SDK: `staging`, `machine.json` `"sdk": "1.8"`. Read `open-xy/docs/api.md` sections *Effects*,
*Effect buffers* and *Tempo*, and `open-xy-core-machines/machines/pingpong/fx.cpp` (closest example).
Effects have no browser preview: verify with host sound tests, then on hardware.

## 1. Controls (final — already in `definition.json`)

| Slot | id | Mapping / display | Default | Meaning |
|---|---|---|---|---|
| 0 | time | linear 0..1, `division` | 0.6875 (1/8 dotted) | note length via `opxy::division` |
| 1 | feedback | linear 0..1.05, percent | 0.60 | repeat level, up to 105 % |
| 2 | tone | linear 0..1, percent | 0.35 | loop darkness ↔ brightness + wow depth |
| 3 | dry | linear 0..1, percent | 1.0 | `dryParameter` for the stock mixer |

`machine.json` already declares `"dryParameter": "dry"`. `process` writes **only the wet return**.

## 2. Resources and signature

`definition.json` resources: `{"bufferBytes": 524288, "transport": 1}`. With both, the callback is

```cpp
void process(State& state, opxy::Buffer buffer, const opxy::Transport& transport,
             opxy::Channel left, opxy::Channel right, opxy::Parameters parameters);
```

`State` ≤ `opxy::effect_buffered_state_bytes` (472 B), alignment ≤ 4, no resources, no destructor.

## 3. Buffer

- Pack stereo as two int16 halves per word (left high, right low): 131,072 frames ≈ 2.97 s.
- The buffer is **never cleared** and is shared with stock delay/reverb. Track `written` frames since
  `initialize()`; any read position older than `written` returns 0.
- `buffer.words == nullptr` (effect not in a send): write silence to both channels and return.
- Use `buffer.count` for the length; never assume 131,072.

## 4. Delay time

- `bpm = transport.bpm_x10 / 10`, or 120 when `bpm_x10 == 0`.
- `s = opxy::division_sixteenths[opxy::division(parameters[0])]` (sixteenths of a **quarter note**:
  2, 3, 4, 6, 8, 12, 16, 32), then `frames = s × 44100 × 60 / (16 × bpm)` — the block's one divide.
  Compute with `bpm_x10` to keep integers: `frames = s × 1,653,750 / bpm_x10`.
  Clamp to `buffer frames − 128`.
- Changing time: slew the read offset toward the new value by ≤ 16 frames per block (tape-style pitch
  glide, the dub "time throw"), never jump.
- Right channel reads at `frames × 4/3` (clamped): a dub-style offset instead of hard ping-pong.

## 5. Feedback loop (per sample, per channel)

```
in   = send input (Q31)
rd   = fractional read at (write − offset ± wow), linear interpolation
loop = HP1(rd)  → LP1(loop) → sat(loop)
write = sat(in + loop × feedback)
out  = rd
```

- HP1: one-pole high-pass, corner 80 Hz at feedback 0 rising to 300 Hz at feedback 1.05, so the
  low end never builds up.
- LP1: one-pole low-pass, corner `600 × 10^(1.3 × tone)` Hz (600 Hz..12 kHz).
- `sat(x)`: `x − x³/3` on a ±1 normalised Q31 value, applied after clamping to ±1. This is what keeps
  105 % feedback bounded.
- Wow: a slow sine (0.4 Hz left, 0.47 Hz right) on the read offset, depth `0.3 + 2.7 × tone` ms in frames.
- All coefficients from tables or computed once per block; no float, no 64-bit, no per-sample divide.

## 6. State (≈ 56 bytes)

```cpp
struct State {
    u32 write, written;          // frame index, frames written since initialize
    i32 offset, target;          // current and target read offset, Q16 frames
    i32 hp_l, hp_r, lp_l, lp_r;  // filter states
    u32 wow_l, wow_r;            // LFO phases
    i32 smooth_fb, smooth_tone;  // smoothed controls
    u32 initialized;
};
```

`initialize()` zeroes everything and sets `written = 0`. It also runs on an engine reset, so keep it short.

## 7. Sound tests (`tests/`, run by `python open-xy/sdk.py test --machine diffusion`)

1. **Timing** — 120 BPM, time = 1/8 dotted, impulse into the left send: first repeat at 16,537 ±16 frames.
2. **No stale reads** — fill a fake buffer with a constant before `initialize()`: output before the
   first repeat time is exactly zero.
3. **Bounded runaway** — feedback 1.05, tone 1, 1 s of noise then 30 s of silence: output never exceeds
   0.98 FS and never goes NaN-like (all samples change; no stuck full-scale values).
4. **Decay** — feedback 0.6: repeat *n+1* is quieter than repeat *n* and its centroid is lower.
5. **Outside a send** — `buffer.words == nullptr`: both channels exactly zero.
6. **Time change** — switch 1/8 → 1/4 mid-tail: no sample-to-sample step larger than 0.25 FS (no clicks).
7. **CPU** — host estimate ≤ 30,000 instructions per block (the effect aim in `api.md`).

Native compile check (needs the pinned Blackfin tools):
`python open-xy/sdk.py compile --machine diffusion --out <outside-the-repo>/diffusion-module`
