# Diffusion

A dub echo grown over by mould: a send effect for the OP-XY, an
[Open-XY](https://github.com/etcetc000/open-xy) machine (ID `diffusion`). Its repeats
darken, wobble and get eaten away as they recirculate, and Gray-Scott
reaction-diffusion rings decide what happens to them next: tape wow, a resonant
peak, a slow stereo orbit, worn stretches, a bloom into a reverb-like wash. Nothing
plays as an event; each change fades in and out over seconds. The send page is a lit
carpet of engraved strokes that the mould eats in dark channels, one front per echo.

Its synth partner is [Reaction](https://github.com/frankoooooooo/reaction).

## Controls

| Control | Shows | Default | What it does |
| --- | --- | --- | --- |
| Time | `1/32` to `1/2` (`.` = dotted) | `1/8.` | The echo time, synced to the project tempo. The right channel reads 4/3 as far, for a dub offset |
| Feedback | 0 to 105 | 60 | The loop gain at its peak: tails decay below 100, and past it a throw runs away (bounded by a limiter) |
| Tone | 0 to 100 | 35 | The loop low-pass, from dark to open, and how much tape wow there is |
| Mould | 0 to 100 | 35 | How far reaction-diffusion takes the repeats. 0 is a gentle, never quite clean tape echo |

Mould drives two rings:

- **The mould ring** (fast) cycles the warble (wow depth) and a resonant peak in the loop filter.
- **The shift ring** (slow, seconds) fades in **orbit** (each repeat turns a little in
  the stereo field and drifts back), **wear** (stretches of the tail get darker and
  quieter) and **bloom** (the repeats diffuse into a wash through four allpasses,
  then sharpen again).
- **Erosion** is always on, as deep as Mould: a 64-cell ring laid over one echo period
  eats stretches of each repeat, so long tails come back as drifting fragments.

Presets (browser preview): Dub, Wash, Throw, Moss and Tight.

## Develop

Keep the [SDK](https://github.com/etcetc000/open-xy) beside this repository as
`../open-xy`.

```sh
python ../open-xy/sdk.py test --machine .
```

Effects have no browser preview: run the tests, then audition on an XY.
`tools/make_panel.py` writes `panel.svg.fragment`. `tests/sound.cpp` checks timing,
stale reads, runaway, decay, time changes, the mould's turns, warble, loudness,
stability below 100%, pitch jitter, erosion, quiet sends and golden output hashes;
`tests/display.cpp` checks the send page's frames and redraw budget.
[docs/SPEC.md](docs/SPEC.md) describes the design.

The page draws at 120 BPM: the SDK gives screens no tempo yet. It already reads one
if the drawing input gains a `bpm_x10` field
([open-xy#447](https://github.com/etcetc000/open-xy/pull/447)).

## Licence

MIT (see [LICENSE](LICENSE)). The warble and limiter follow
[CHOMPI](https://github.com/CHOMPI-Club/CHOMPI) (MIT), and the allpasses Emilie
Gillet's reverb diffusers (MIT); their notices are in [NOTICE](NOTICE).
