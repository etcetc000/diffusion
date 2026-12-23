#include "display.h"
#include <opxy/effect/Effect.hpp>

// Diffusion's send page: Reaction's halftone, mirrored and inverted. A lit carpet of dots in which a
// Gray-Scott mould eats dark channels: a front enters at the left edge once per echo division (at
// the project tempo once the SDK's drawing input carries one, 120 BPM until then) and drifts right, spreading as it ages. Time sets the scale and
// drift, Feedback how long channels live (kill rate; past 100% the labyrinth spreads), Tone how tall
// a front is and how far its entry warbles, Mould how often spots eat into the carpet. It keeps moving with nothing playing:
// the owner's choice over the still-at-rest rule. At most 16 dots redraw a frame, largest change first.
namespace diffusion {
namespace screen {
using opxy::i32;
using opxy::u32;

const u32 redraw_budget = 16;
const i32 pitch_q10 = 19661;  // 480 / 25 px, Q10
const i32 left_q10 = 9830, top_q10 = 41165;  // 9 rows centred in y 20..214
// Line engraving (screen revision 04, h5): each dot is a 14 px, 45-degree (leaning opposite to Reaction) stroke scaled 0.3 + 1.65c
// (up to 27 px, the diagonal pitch, so dense colony joins into unbroken lines), greys 6..10.
const i32 level_scale[16] = {1024, 508, 610, 712, 815, 917, 1020, 1122, 1225, 1327, 1429, 1532, 1634, 1737, 1840, 1942};
const u32 level_shade[16] = {0, 6, 7, 7, 7, 7, 8, 8, 8, 8, 9, 9, 9, 9, 10, 10};
// Per division (1/32 .. 1/2): the scale in quarters (short echoes fine), and the drift in Q8 dots a
// second that puts consecutive echoes 4 .. 14 dots apart at 120 BPM (spacing / period). Closer, the
// echoes blur into one smear at the seam (the concept's 1.5 + 24/sixteenths moved them ~1 dot a period).
const u32 scale_for[8] = {12, 11, 10, 9, 9, 8, 7, 6};
const i32 drift_q8[8] = {17067, 13274, 11378, 9481, 8533, 6637, 5689, 3556};

inline i32 amount15(i32 q31) { return q31 < 0 ? 0 : q31 >> 16; }
inline opxy::u16 step(opxy::u16 s) { return static_cast<opxy::u16>((s >> 1) ^ (-(s & 1u) & 0xb400u)); }
inline i32 clip15(i32 x) { return x < 0 ? 0 : x > 32767 ? 32767 : x; }

// Simulation size for a scale in quarters (6..12): 25z x 9z cells, nearest-cell resample.
inline void resize(DisplayState& s, u32 zq) {
    const u32 nx = (25 * zq + 2) >> 2, ny = (9 * zq + 2) >> 2;
    if (s.nx) {
        opxy::i16* du = s.u[s.side ^ 1];
        opxy::i16* dv = s.v[s.side ^ 1];
        for (u32 y = 0; y < ny; ++y)
            for (u32 x = 0; x < nx; ++x) {
                const u32 from = (y * s.ny / ny) * s.nx + x * s.nx / nx;
                du[y * nx + x] = s.u[s.side][from];
                dv[y * nx + x] = s.v[s.side][from];
            }
        s.side ^= 1;
    } else {
        for (u32 c = 0; c < nx * ny; ++c) { s.u[s.side][c] = 32767; s.v[s.side][c] = 0; }
    }
    s.nx = nx; s.ny = ny; s.zq = zq;
    for (u32 i = 0; i < dots_x; ++i) {
        const i32 c = static_cast<i32>((2 * i + 1) * nx * 128 / dots_x) - 128;
        s.col_q8[i] = static_cast<opxy::u16>(c < 0 ? 0 : c > static_cast<i32>((nx - 1) << 8) ? (nx - 1) << 8 : c);
    }
    for (u32 j = 0; j < dots_y; ++j) {
        const i32 c = static_cast<i32>((2 * j + 1) * ny * 128 / dots_y) - 128;
        s.row_q8[j] = static_cast<opxy::u16>(c < 0 ? 0 : c > static_cast<i32>((ny - 1) << 8) ? (ny - 1) << 8 : c);
    }
}

// One Gray-Scott step, F .035 (as Reaction: spots hold there in fixed point) / Du .2 / Dv .1,
// Neumann edges; k from Feedback.
inline void grow(DisplayState& s, i32 k) {
    const i32 F = 1147, Fk = F + k, Du = 6554, Dv = 3277;
    const i32 nx = static_cast<i32>(s.nx), ny = static_cast<i32>(s.ny);
    const opxy::i16* u = s.u[s.side];
    const opxy::i16* v = s.v[s.side];
    opxy::i16* nu = s.u[s.side ^ 1];
    opxy::i16* nv = s.v[s.side ^ 1];
    for (i32 y = 0; y < ny; ++y) {
        const i32 up = y ? -nx : 0, down = y < ny - 1 ? nx : 0;
        for (i32 x = 0; x < nx; ++x) {
            const i32 c = y * nx + x, l = x ? -1 : 0, r = x < nx - 1 ? 1 : 0;
            const i32 cu = u[c], cv = v[c];
            const i32 uvv = (((cu * cv) >> 15) * cv) >> 15;
            const i32 lu = u[c + l] + u[c + r] + u[c + up] + u[c + down] - 4 * cu;
            const i32 lv = v[c + l] + v[c + r] + v[c + up] + v[c + down] - 4 * cv;
            nu[c] = static_cast<opxy::i16>(clip15(cu + ((Du * lu) >> 15) - uvv + ((F * (32768 - cu)) >> 15)));
            nv[c] = static_cast<opxy::i16>(clip15(cv + ((Dv * lv) >> 15) + uvv - ((Fk * cv) >> 15)));
        }
    }
    s.side ^= 1;
}

// The fronts drift away from the seam: the whole field moves one cell right.
inline void shift(DisplayState& s) {
    opxy::i16* u = s.u[s.side];
    opxy::i16* v = s.v[s.side];
    for (u32 y = 0; y < s.ny; ++y) {
        opxy::i16* ru = u + y * s.nx;
        opxy::i16* rv = v + y * s.nx;
        for (u32 x = s.nx - 1; x > 0; --x) { ru[x] = ru[x - 1]; rv[x] = rv[x - 1]; }
        ru[0] = 32767; rv[0] = 0;
    }
}

// A new echo: a column of round mould spots at the left edge, 2 to 5 with Tone, spread over the
// height and centred on the warble. Spots persist in this field where a thin line breaks up.
inline void front(DisplayState& s, i32 tone) {
    const i32 count = 2 + ((tone * 3 + 16384) >> 15);
    const i32 z = static_cast<i32>(s.zq), r = (300 * z) >> 2;  // ~1.2 dots, Q8 cells
    for (i32 n = 0; n < count; ++n) {
        const i32 cy = (((4 << 8) + 128 + s.wob + ((n * 2 - (count - 1)) * 1792) / count) * z) >> 2;
        const i32 cx = (256 * z) >> 2;
        for (i32 y = (cy - r) >> 8; y <= (cy + r) >> 8; ++y) {
            if (y < 0 || y >= static_cast<i32>(s.ny)) continue;
            for (i32 x = 0; x <= (cx + r) >> 8 && x < static_cast<i32>(s.nx); ++x) {
                const i32 ox = (x << 8) + 128 - cx, oy = (y << 8) + 128 - cy;
                if ((ox >> 4) * (ox >> 4) + (oy >> 4) * (oy >> 4) > (r >> 4) * (r >> 4)) continue;
                s.v[s.side][y * s.nx + x] = 29491;
                s.u[s.side][y * s.nx + x] = 13107;
            }
        }
    }
}

// A round mould spot (about 0.8 dots) at a cell position, Q8 cells.
inline void spot(DisplayState& s, i32 cx, i32 cy) {
    const i32 r = (205 * static_cast<i32>(s.zq)) >> 2;
    for (i32 y = (cy - r) >> 8; y <= (cy + r) >> 8; ++y) {
        if (y < 0 || y >= static_cast<i32>(s.ny)) continue;
        for (i32 x = (cx - r) >> 8; x <= (cx + r) >> 8; ++x) {
            if (x < 0 || x >= static_cast<i32>(s.nx)) continue;
            const i32 ox = (x << 8) + 128 - cx, oy = (y << 8) + 128 - cy;
            if ((ox >> 4) * (ox >> 4) + (oy >> 4) * (oy >> 4) > (r >> 4) * (r >> 4)) continue;
            s.v[s.side][y * s.nx + x] = 29491;
            s.u[s.side][y * s.nx + x] = 13107;
        }
    }
}

// A dot's level 0..15: the inverted field (the carpet lit where no mould is), sampled bilinearly at
// the dot's centre minus the drift not yet shifted, scaled to top_level (14).
inline u32 target(const DisplayState& s, u32 i, u32 j, i32 top_level) {
    const opxy::i16* v = s.v[s.side];
    const i32 qx = static_cast<i32>(s.col_q8[i]) - s.travel;
    i32 mean = 0;
    if (qx >= 0) {
        const u32 x0 = static_cast<u32>(qx) >> 8, y0 = s.row_q8[j] >> 8;
        const u32 x1 = x0 + 1 < s.nx ? x0 + 1 : x0, y1 = y0 + 1 < s.ny ? y0 + 1 : y0;
        const i32 fx = qx & 255, fy = s.row_q8[j] & 255;
        const i32 top = (v[y0 * s.nx + x0] * (256 - fx) + v[y0 * s.nx + x1] * fx) >> 8;
        const i32 bottom = (v[y1 * s.nx + x0] * (256 - fx) + v[y1 * s.nx + x1] * fx) >> 8;
        mean = (top * (256 - fy) + bottom * fy) >> 8;
    }
    const i32 lit = 32767 - clip15(mean * 3 + (mean >> 2));
    return static_cast<u32>((lit * top_level + 16384) >> 15);
}

// The project tempo for the page, as the audio callback's Transport::bpm_x10. The SDK's drawing input
// has no tempo yet (SDK 1.10); if a release adds a `bpm_x10` field to opxy::draw::Input, this picks it
// up with no other change (0 there, as in Transport, means no tempo). Until then: 0, drawn at 120 BPM.
template <class In> auto input_bpm_x10(const In& in, int) -> decltype(static_cast<u32>(in.bpm_x10)) {
    return static_cast<u32>(in.bpm_x10);
}
template <class In> u32 input_bpm_x10(const In&, long) { return 0; }
}  // namespace screen

inline void display_reset(DisplayState& state) { state.started = 0; }

inline void display(DisplayState& s, const opxy::EffectScreenInput& in, Frame& frame) {
    using opxy::i32;
    using opxy::u32;
    // Feedback's caption in real units: 0..105 %, where the stock value tops out at 100.
    {
        const i32 percent = (screen::amount15(in.slots()[1]) * 105 + 16384) >> 15;
        char* p = frame.header[1];
        if (percent >= 100) *p++ = '1';
        if (percent >= 10) *p++ = static_cast<char>('0' + (percent >= 100 ? percent - 100 : percent) / 10);
        *p++ = static_cast<char>('0' + percent % 10);
        *p = 0;
    }
    const u32 division = opxy::division(in.slots()[0]);
    // Time's caption with a dot for dotted divisions ("1/8."): the stock "1/8 dotted" ran into Feedback's title.
    {
        static const char* const names[8] = {"1/32", "1/32.", "1/16", "1/16.", "1/8", "1/8.", "1/4", "1/2"};
        opxy::draw::copy(frame.header[0], opxy::draw::header_capacity, names[division]);
    }
    const i32 elapsed = opxy::draw::clamp(in.elapsed(), 0, 102);
    const i32 tone = screen::amount15(in.slots()[2]), mould = screen::amount15(in.slots()[3]);
    bool redraw_all = false;
    if (!s.started) {  // entering the page: a clean lit carpet, every dot placed
        if (!s.lfsr) s.lfsr = 0xace1u;
        s.nx = 0; s.side = 0;
        screen::resize(s, screen::scale_for[division]);
        s.clock = 0; s.travel = 0; s.wob = s.wob_target = s.wob_coef = 0;
        s.started = 1;
        redraw_all = true;
    }
    if (screen::scale_for[division] != s.zq) { screen::resize(s, screen::scale_for[division]); s.travel = 0; }

    // Warble (Tone): now and then the entry point glides toward a new random height, as the sound's.
    s.lfsr = screen::step(s.lfsr);
    if (static_cast<i32>(s.lfsr) < elapsed * (6 + ((tone * 384) >> 15))) {  // (0.1 + 6·tone) a second: 65536·rate·dt
        s.lfsr = screen::step(s.lfsr);
        s.wob_target = ((static_cast<i32>(s.lfsr & 1023) - 512) * (256 + ((tone * 640) >> 15))) >> 9;
        s.lfsr = screen::step(s.lfsr);
        s.wob_coef = (s.lfsr & 2047) + 512;
    }
    s.wob += ((s.wob_target - s.wob) * s.wob_coef) >> 15;

    // A front each echo period: the division's sixteenths at the tempo (32 Q10 s each at 120 BPM; the
    // page runs at a quarter of real time). Tempo also scales the drift, so echoes keep their spacing.
    const u32 bpm = screen::input_bpm_x10(in, 0);
    const i32 bpm_x10 = static_cast<i32>(bpm >= 200 && bpm <= 9990 ? bpm : 1200);
    s.clock += elapsed;
    const i32 period = static_cast<i32>(opxy::division_sixteenths[division]) * 32 * 1200 / bpm_x10;
    if (s.clock >= period) { s.clock -= period; if (s.clock > period) s.clock = 0; screen::front(s, tone); }

    // Drift right; whole cells shift the field, the part of a cell left over shifts the sampling,
    // so the fronts glide across the dots instead of hopping a cell at a time.
    s.travel += ((((screen::drift_q8[division] * bpm_x10) / 1200) * elapsed) >> 10) * static_cast<i32>(s.zq) >> 2;
    while (s.travel >= 256) { screen::shift(s); s.travel -= 256; }

    // Feedback: kill rate .068 at none (echoes die at the seam), .0605 at 60% (they persist across
    // the carpet) and .055 at 105% (the labyrinth fills it).
    const i32 k = 2228 - ((screen::amount15(in.slots()[1]) * 426) >> 15);
    const i32 steps = in.reducedMotion() ? 2 : opxy::draw::clamp((elapsed * 240) >> 10, 1, 8);
    for (i32 n = 0; n < steps; ++n) screen::grow(s, k);

    // Mould: random spots of the mould eat into the carpet anywhere, up to ~8 a second, as the sound's
    // ring seeds its effects. The untouched carpet stays lit at level 14.
    s.lfsr = screen::step(s.lfsr);
    if (static_cast<i32>(s.lfsr) < elapsed * ((mould * 512) >> 15)) {
        s.lfsr = screen::step(s.lfsr);
        const i32 cx = static_cast<i32>((static_cast<u32>(s.lfsr) * (s.nx << 8)) >> 16);
        s.lfsr = screen::step(s.lfsr);
        screen::spot(s, cx, static_cast<i32>((static_cast<u32>(s.lfsr) * (s.ny << 8)) >> 16));
    }
    const i32 top_level = 14;
    opxy::u16 bucket[4][screen::redraw_budget];
    u32 fill[4] = {0, 0, 0, 0};
    u32 i = s.cursor_i, j = s.cursor_j;
    for (u32 seen = 0; seen < dot_count; ++seen) {
        const u32 d = j * dots_x + i;
        const u32 level = screen::target(s, i, j, top_level);
        const u32 was = s.drawn[d], change = level > was ? level - was : was - level;
        if (redraw_all) {
            s.drawn[d] = static_cast<opxy::u8>(level);
            if (level) opxy::draw::place(frame, d, screen::left_q10 + static_cast<i32>(i) * screen::pitch_q10, screen::top_q10 + static_cast<i32>(j) * screen::pitch_q10,
                                         screen::level_scale[level], screen::level_shade[level], opxy::draw::Paint::fill_and_stroke);
            else opxy::draw::hide(frame, d);
        } else if (change) {
            const u32 b = change >= 8 ? 0 : change >= 4 ? 1 : change >= 2 ? 2 : 3;
            if (fill[b] < screen::redraw_budget) bucket[b][fill[b]++] = static_cast<opxy::u16>(i | j << 6 | level << 10);
        }
        if (++i == dots_x) { i = 0; j = j + 1 == dots_y ? 0 : j + 1; }
    }
    u32 changed = 0;
    for (u32 b = 0; b < 4; ++b)
        for (u32 e = 0; e < fill[b] && changed < screen::redraw_budget; ++e, ++changed) {
            const u32 di = bucket[b][e] & 63, dj = (bucket[b][e] >> 6) & 15, level = bucket[b][e] >> 10, d = dj * dots_x + di;
            s.drawn[d] = static_cast<opxy::u8>(level);
            if (level) opxy::draw::place(frame, d, screen::left_q10 + static_cast<i32>(di) * screen::pitch_q10, screen::top_q10 + static_cast<i32>(dj) * screen::pitch_q10,
                                         screen::level_scale[level], screen::level_shade[level], opxy::draw::Paint::fill_and_stroke);
            else opxy::draw::hide(frame, d);
        }
    s.cursor_i += 5; if (s.cursor_i >= dots_x) s.cursor_i -= dots_x;
    s.cursor_j = s.cursor_j + 1 == dots_y ? 0 : s.cursor_j + 1;
}
}
