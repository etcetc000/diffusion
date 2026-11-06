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
| 3 | mould | linear 0..1, percent | 0.35 | how experimental: the mould ring's seeding and depth (§5a) |

`machine.json` declares no `dryParameter` (2026-11-03: Dry became Mould), so the stock mixer keeps the
dry signal at full. `process` writes **only the wet return**.

## 2. Resources and signature

`definition.json` resources: `{"bufferBytes": 524288, "transport": 1}`. With both, the callback is

```cpp
void process(State& state, opxy::Buffer buffer, const opxy::Transport& transport,
             opxy::Channel left, opxy::Channel right, opxy::Parameters parameters);
```

`State` ≤ `opxy::effect_buffered_state_bytes` (472 B), alignment ≤ 4, no resources, no destructor.

## 3. Buffer

- **Block floating point:** each frame is one word of two 16-bit mantissas (left high, right low),
  and each 64-frame block has one shift word (left shift << 16 | right shift, 0..15) that scales the
  block up to its own peak before rounding. A quiet send keeps 16 bits of its own level; the plain
  16-bit line truncated the device's quiet sends to a few bits, heard as hiss on the tails (test 15).
  Each block is encoded once, at the end of pass 3; reads never reach the block being written.
- Layout: the echo line in whole blocks, `(count − 4096 − 384) / 65 × 64` frames (124,608 ≈ 2.83 s), then
  its shift words, then 384 words of block scratch (send and loop per channel, a decoded tap span: the
  device's audio stack is small), then the last 4,096 words for the smear allpasses (§5, 2,048 per channel at
  32 bits). The smear words are zeroed on the first block after `initialize()`.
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
- Tempo hysteresis: the target only moves when the new value differs by more than 1/128 (a new
  division or a real tempo change). Otherwise ±0.1 BPM of clock wobble chased the offset by ±14 frames
  a block, about 170 cents of pitch jitter (test 12).
- Right channel reads at `frames × 4/3` (clamped): a dub-style offset instead of hard ping-pong.

## 5. Feedback loop (per sample, per channel)

```
in    = send input (Q31)
rd    = fractional read at (write − offset − warble), linear interpolation
loop  = bloom (4 allpasses, when on) → HP1 → resonant LP → orbit → limiter × erosion keep → sat(loop)  (§5a)
write = sat(in + loop × feedback)
out   = rd
```

The loop runs at half scale. Four pieces follow Chase Bliss's CHOMPI firmware
(github.com/CHOMPI-Club/CHOMPI, MIT, `firmware/chompi-tape/code/src/`), ported to fixed point:

- HP1: one-pole high-pass, corner 80 Hz at feedback 0 rising to 300 Hz at feedback 1.05, so the
  low end never builds up.
- LP1: one-pole low-pass, corner `600 × 10^(1.3 × tone)` Hz (600 Hz..12 kHz).
- **Smear** (`reverb.h` / `fx_engine.h`, Emilie Gillet's Griesinger input diffusers): four
  allpasses of 150, 214, 319 and 527 frames per channel.
  - Each channel has its own masked 2048-word region of full 32-bit samples (16-bit storage
    re-quantised every pass), with one decrementing write pointer.
  - **Only when pushed:** none up to 80% feedback, rising to 0.4 at 105%. From 0, as first built,
    it washed every repeat's attack into hiss on the device (test 14).
  - Off, the loop skips the allpasses. On, the loop reads the line 1206 frames later than the
    output tap, cancelling the allpasses' delay. As first built, every repeat after the first
    drifted 27 ms late (test 1 now checks the third repeat).
- **Limiter** (`limiter.h`, from stmlib): peak follower with attack 0.05 and release 0.0004 per
  sample; gain = 0.5 FS / peak above 0.5 FS, one reciprocal per block, ramped across the block.
- **Drive** (`DSPEngine::ApplyFx`, removed in revision 8): was 1..2.7 with `1/drive` makeup (Chompi's
  output curve had left the loop gain at about 1.5 at 90% feedback). Only the soft clip remains.
- **Peak compensation** (a fix to this spec): one-pole HP at fh and LP at fl peak at `fl/(fl + fh)`,
  only 0.67 at tone 0, so as first written 105% could never run away. The loop is scaled by
  `1 + fh/fl` (a 17-entry 600/fl table by tone), so Feedback is the loop gain at the passband peak.
- `sat(x)`: `x − x³/3` on a ±1 normalised Q31 value, applied after clamping to ±1. With the
  limiter, this keeps 105 % feedback bounded: it sustains and slowly builds at about 0.05–0.07 RMS.
- **Warble** (`Warble.h`), in place of steady sine wow: each block, with a chance of
  `(0.1 + 2 × tone)` per second, pick a random target in `0..(0.3 + 2.7 × tone)` ms and a random
  glide of up to 1e-4 per sample, then one-pole toward it, then a second fixed one-pole (2 Hz) so the
  pitch never steps. Chompi's own `30 × tone` rate is its full-warble setting and sounded as jitter.
  Shared by both channels, as in Chompi.
- **Erosion** (rises with Feedback past 85%: 0 there, 1 at 105%): a 64-cell
  Gray-Scott ring (Q15; F .035, k .062, Du .2, Dv .1, as Reaction's living chord) laid over one echo
  period, stepped every other block. Spots seeded at random (6 × erosion a second) eat the
  substrate `u`, and the loop keeps `1 − erosion × (1 − u)` of each stretch, so long tails come
  back as drifting fragments, like mould on tape. The ring spans the current echo time, so patch
  length follows Time. Each block is renormalised by the ring's mean survival, so Feedback is still
  the loop gain and a 105% throw still runs away, as fragments. About 24% of the echo is eaten at
  full erosion (numpy prototype); test 13 checks the dropouts.
- Read offsets move by each block's exact total, spread over its 64 samples
  (`start + move × (i + 1) / 64`). A per-sample step rounded to whole Q8 units made slow warble
  move in bursts of a 1/256-frame slope (about 7 cents).
- All coefficients from tables or computed once per block (two divides per block); no float, no
  64-bit, no per-sample divide.

## 5a. The mould (revision 8, 2026-11-05; supersedes the Feedback knees above)

Two Gray-Scott rings (Q15; F .035, k .062, Du .2, Dv .1) live in the buffer's scratch area. Each region's
**activity** is its cells' mean v (×3, smoothed), and its **share** = Mould × activity. Spots grow, wander,
split and die, so the effects swell and fade in turn. At Mould 0 neither ring is ever seeded: only the
floors play (a gentle, never quite clean echo).

- **The mould ring** (16 cells: 8 for warble, 8 for resonance) steps every other block (every fourth from
  1/4 up), seeded at up to ~3 a second × Mould, activity smoothed over ~90 ms.
  - **Warble:** depth × (0.3 + 1.2 × share).
  - **Resonance:** the loop low-pass is a TPT state-variable filter (as Reaction's), corner by Tone, Q from
    .71 to 4 by share × (1 − Tone) (none at Tone 1, where the echo couldn't carry the peak). Its input is
    scaled by 1/peak and halved, so resonance shapes the repeats without adding loop gain.
- **The shift ring** (24 cells: 8 each for orbit, wear and bloom) steps every 32 blocks with its own
  random, seeded at ~0.5 a second × Mould; activity glides every block (~0.4 s), so each shift fades in and
  out over seconds and never plays as an event.
  - **Orbit:** each pass rotates the loop's stereo pair by up to ±0.6 rad × share on a 14 s LFO, so repeats
    wander between the sides (and the two read times) and back. A rotation adds no gain; under 0.002 rad it
    is skipped.
  - **Wear:** the low-pass's Tone sinks by up to 0.3 × share and the loop level dips up to −4 dB × share:
    worn stretches dull and fade sooner, then recover.
  - **Bloom (the smear):** the Gillet allpasses at strength 0.6 × share, on above a 20% share, off below
    10% (hysteresis), first in the loop; on, the loop reads 1206 frames later, which the allpasses give
    back on average (a deep bloom lets part of each repeat through up to ~27 ms early: the wash spreads
    around the beat, its energy centre on it, test 1). Switching crossfades across one block. It costs CPU
    only while on, and runs a stage at a time over the block (bit-exact with sample by sample).
- **Erosion** is always on, amount = Mould from 5% (the 64-cell eating ring), renormalised by half: what it
  eats partly stays eaten, so tails decay. Its keep is taken at the block's two ends and ramps across the
  block together with the limiter's gain.
- **Revision 9 (bit-exact, the same golden hashes):** the output stage runs as three helper passes
  (`shape_pass`, `send_pass` ×2, `line_pass`), each a zero-overhead hardware loop; `magnitude()` is
  branch-free (it was two jumps a call); `taps()` decodes the line in runs inside one line block (one shift
  word a run, the written check only while the line is filling): 3–4 instructions a frame, from ~20.
- **No drive** (removed in revision 8 for CPU): the loop's soft clip `x − x³/3` stays as the safety net.
- **Compensation:** a 17 × 5 × 5 table (tone × feedback × Q) of 1 / the loop's peak gain (high-pass ×
  resonant low-pass × 1/peak), so Feedback is the loop gain at its peak: tails decay below 100%, and a 105%
  throw runs away (bounded) at every Tone and Mould.

## 6. State (404 bytes)

See `core.h`: echo write index and `written`, smear pointer, slewed time and per-channel read
offsets (Q8 frames), warble offset/target/glide and its random seed, the four loop filter states,
limiter peak and gain, smoothed feedback and tone, the erosion ring (64 × u, v as i16) and its
write-head position, the mould and shift rings' smoothed activities, the shift ring's random and block counter, orbit's LFO phase, and `primed` (bit 1 alternates blocks for the erosion step).

`initialize()` zeroes everything; the first `process` then clears the smear words and snaps the
controls and offsets. It also runs on an engine reset, so keep it short.

## 7. Sound tests

Test 14: at Mould 0 a click's third repeat keeps ≥ 70% of its energy within 5 ms of its peak
(clean-ish). Test 8 (mould): at Mould 1 every effect and shift has its turn within 30 s; at Mould 0 none stirs.
Test 10: repeats at Mould 1 within 4 dB of Mould 0. Test 13: erosion eats stretches at Mould 1, not at 0.
Test 1 measures a repeat's onset (the resonant low-pass rounds a click's peak ~1 ms late) at Mould 0, and its energy centre at Mould 1 (bloom spreads it around the beat). Test 16 (golden): eleven fixed scenarios' exact output hashes; a CPU refactor must keep them. Test 15: a send at −66 dBFS repeats as the same send at −30 dBFS, scaled: repeats 2–5 differ
by ≤ −60 dB (block floating point; the 16-bit line gave −13 dB). Tests 8–10 cover the CHOMPI additions: smear lowers the third repeat's crest factor at high
feedback; warble retriggers and stays inside its depth. Test 11: tails die away below 100% (0.9, 0.95, 0.98); 1.0 is marginal by design. Test 12: a 440 Hz repeat holds
within 5 cents with under 1 cent between periods, and ±0.1 BPM tempo wobble moves it under 1 cent.

### Spec tests (`tests/`, run by `python open-xy/sdk.py test --machine diffusion`)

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

## 8. Send page

Designed with operator-design (`Code/operator-design/screens/diffusion/`): subject pass 01 picked v3,
the mirror of Reaction's screen (the owner's brief: the two screens mirror each other), and frames
pass 02 picked v2, full-bleed.

**Revision 2026-11-03 (operator-design passes 03–04):** the filled white halftone read as the stock punch-in
fx, so each dot is now a line-engraving stroke (pass 04 h5): a filled 14 × 1.2 px path at 45° ('\\', leaning opposite to Reaction),
scaled 0.3 + 1.65c (up to the 27 px diagonal pitch, so dense colony joins into unbroken lines), greys 6–10
(`level_scale` / `level_shade`). Field, grid, node count and redraw budget are unchanged; "dot" below means
one stroke.

- **The halftone:** Reaction's 36 × 13 grid, 16 dot sizes and stock greys, under the stock
  four-control header, and inverted. A lit carpet of dots in which a Gray-Scott mould eats dark
  channels. Panel from `tools/make_panel.py`; 14 rows overran the 64 KiB artwork cap.
- **Echoes:** once per echo period (the division at an assumed 120 BPM; the page sees no tempo), a
  column of 2–5 round mould spots enters at the left edge, centred on a warbling height. The field
  drifts right so consecutive echoes sit 6–20 dots apart by division; closer, they blur into one
  smear. The leftover part of a cell is drawn at its in-between position, so the drift never hops.
- **Controls:**
  - Time: the scale (36z × 13z cells, z 2 → 1 from 1/32 to 1/2), echo spacing and speed.
  - Feedback: kill rate 0.068 → 0.0605 at 60% → 0.055 at 105%, F 0.035. At 0 the echoes die at
    the seam; past 100% the labyrinth eats the carpet.
- **Grid (device fix):** 25 × 9 dots at a 19.2 px pitch, circles written as matriXY's
  (`cx="0" cy="0"`). The first build's 468 nodes without `cx`/`cy` drew nothing on the device;
  every working screen there stays within 256 nodes.
  - Tone: how many spots an echo has, and how far its entry warbles.
  - Dry: how lit the untouched carpet is (levels 8–15).
- **Feedback caption:** the page writes it in real percent (0–105) through `frame.header[1]`;
  the stock value topped out at 100.
- **Motion:** the page keeps moving with nothing playing. That's the owner's choice over the
  operator-design "idle is still" rule. At most 16 dots redraw a frame, largest change first.
  `tests/display.cpp` checks valid frames, ≤ 16 a frame at 1/8d, 1/32 at 105% and 1/2, that the
  carpet keeps moving, and the caption.
