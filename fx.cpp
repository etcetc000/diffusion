#include "core.h"
#include <opxy/q31.hpp>

// Diffusion: a tempo-synced dub echo whose repeats darken, smear and wobble as
// they recirculate. A send effect: it returns only the repeats; Dry keeps the
// source in the stock mixer.
//
// Three ideas come from Chase Bliss's CHOMPI firmware (MIT, see NOTICE), ported
// from float to fixed point: the allpass diffusers of Emilie Gillet's reverb
// (fx_engine.h / reverb.h, MIT) as a smear inside the loop, Warble.h's random
// tape wow, and the stmlib peak limiter plus loudness-matched drive of
// limiter.h / DSPEngine::ApplyFx.
namespace diffusion {
namespace {
using opxy::i32;
using opxy::u32;
using opxy::q31::add;
using opxy::q31::multiply;

const i32 kMaximum = opxy::q31::maximum;
const u32 kSixteenthAtOneTenthBpm = 1653750;  // 44100 * 60 * 10 / 16
const u32 kNoTempo = 1200;                    // 120 BPM, tenths
const i32 kShortest = 128 << 8;               // Q8 frames
const u32 kWarbleRoom = 140;                  // frames beyond the longest warble

// Gillet's four input diffusers (Rings/Clouds reverb), each line length + 1 apart.
const u32 kSmearMask = smear_words / 2 - 1;
const u32 kSmearBase[4] = {0, 151, 366, 686};
const u32 kSmearLength[4] = {150, 214, 319, 527};
// The smear stays out of a dub echo: none up to 80% feedback, rising to 0.4 at 105%. From 0 (as
// first built, 0.63 x feedback) it washed every repeat's attack into hiss (test 14).
const i32 kSmearKnee = 1636178018, kSmearSlope = 1460288881;  // 80% of 1.05; 0.68 (+1 = 1.68 per unit)
// The four allpasses delay whatever passes them by their lengths less one each (1206 frames). With
// the smear on, the loop reads the line that much later than the output tap so the repeats stay on
// the beat; off, it skips them. (As first built, every repeat after the first drifted 27 ms late.)
const i32 kSmearDelay = 1206 << 8, kLoopShortest = 64 << 8;  // Q8 frames
// Erosion starts at 85% (it started with the drive knee at 60%).
const i32 kErodeKnee = 1738439144, kErodeSpan = 409044504;

// HP corner 80 Hz at no feedback to 300 Hz at full; LP 600 Hz × 10^(1.3·tone), 17 steps.
const i32 kHighpass80 = 24338198, kHighpass300 = 89855360;
const i32 kLowpass[17] = {175950977, 210321044, 250966253, 298841000, 354960759, 420365339,
                          496060197, 582929653, 681616475, 792364866, 914829692, 1047865138,
                          1189321766, 1335901573, 1483141880, 1625611240, 1757388068};
// The two one-poles peak at fl / (fl + fh); the loop is scaled by 1 + fh/fl so Feedback is the
// loop gain at that peak (past 100% runs away). 600/fl by tone, and fh/600 = 80/600 + 220/600·fb.
const i32 kLowInverse[17] = {2147483647, 1781065395, 1477167914, 1225123486, 1016084592, 842713334,
                             698923858, 579668720, 480761704, 398730875, 330696703, 274270985,
                             227473005, 188660015, 156469562, 129771662, 107629139};
const i32 kHighRatio = 286331153, kHighRatioFeedback = 787410671;

// Warble.h: retrigger (0.1 + 2·tone) times a second, per block; glide up to 1e-4 a sample.
// Chompi's 30·tone is its rate at full warble; here it stepped the pitch ~5 cents per period.
const i32 kWarbleChance = 311653, kWarbleChanceTone = 6233059;
const i32 kWarbleSmooth = 38808516;  // second one-pole, 2 Hz per block: keeps the pitch (offset slope) continuous
const i32 kWarbleDepth = 3387, kWarbleDepthTone = 30482;  // (0.3 + 2.7·tone) ms, Q8 frames
const i32 kWarbleGlide = 13743895;

// limiter.h SLOPE: fast attack, slow release; threshold 0.5 FS (2^29 at the loop's half scale).
const i32 kAttack = 107374182, kRelease = 858993, kThreshold = 1 << 29;

const i32 kFeedbackRange = 1127428915;  // 1.05, Q30
const i32 kDriveKnee = 1227133513;       // feedback 0.6 of 1.05
const i32 kThird = 0x2aaaaaab;

i32 control(i32 word) { return word < 0 ? 0 : word; }
i32 clamp(i32 x, i32 limit) { return x > limit ? limit : x < -limit ? -limit : x; }
i32 magnitude(i32 x) { return x < 0 ? (x == -kMaximum - 1 ? kMaximum : -x) : x; }

// x − x³/3 on a ±1 value: unity for small signals, 2/3 at the rails.
i32 sat(i32 x) { return x - multiply(multiply(multiply(x, x), x), kThird); }

// The echo line is block floating point: each word packs a 16-bit left mantissa (high half) and
// right mantissa (low half), and each 64-frame block has a shift word (left << 16 | right), so a
// quiet send keeps 16 bits of its own level. Plain 16-bit words truncated quiet tails to ~10 bits,
// heard as hiss on the device (test 15).
i32 high(i32 word) { return static_cast<i32>(static_cast<u32>(word) & 0xffff0000u); }
i32 low(i32 word) { return static_cast<i32>(static_cast<u32>(word) << 16); }

// The left shift (0..15) that brings a block's peak magnitude up under full scale.
u32 headroom(i32 peak) {
    u32 shift = 0;
    while (shift < 15 && peak < (1 << (30 - shift))) ++shift;
    return shift;
}
// x scaled up by 2^shift (|x| << shift fits), rounded to 16 bits.
i32 mantissa(i32 x, u32 shift) {
    const i32 y = x * (1 << shift);
    const i32 m = (y >> 16) + ((y >> 15) & 1);
    return m > 32767 ? 32767 : m;
}

// One channel `age` frames before `now`, Q31, or 0 where nothing was written since initialize.
template <bool left>
inline i32 frame(const i32* line, const i32* shifts, u32 frames, u32 now, u32 age, u32 limit) {
    if (age > limit) return 0;
    const u32 at = now >= age ? now - age : now + frames - age;
    const u32 shift = static_cast<u32>(shifts[at >> 6]);
    return left ? high(line[at]) >> (shift >> 16) : low(line[at]) >> (shift & 15);
}

// A channel `offset` (Q8 frames) back, between its two nearest frames.
template <bool left>
inline i32 tap(const i32* line, const i32* shifts, u32 frames, u32 now, u32 limit, i32 offset) {
    const u32 whole = static_cast<u32>(offset) >> 8;
    const i32 part = offset & 255;
    const i32 a = frame<left>(line, shifts, frames, now, whole, limit);
    const i32 b = frame<left>(line, shifts, frames, now, whole + 1, limit);
    return ((a >> 1) + multiply((b >> 1) - (a >> 1), part << 23)) * 2;  // in halves: b − a can pass full scale
}

// threshold / peak in Q31 above the threshold, else unity.
i32 limiter_gain(i32 peak) {
    if (peak <= kThreshold) return kMaximum;
    const u32 g = (0x40000000u / static_cast<u32>(peak >> 15)) << 15;
    return g > static_cast<u32>(kMaximum) ? kMaximum : static_cast<i32>(g);
}

u32 next(u32 seed) { return seed * 1103515245u + 12345u; }  // Warble.h's generator

// Erosion: a 64-cell Gray-Scott ring laid over one echo period. Spots seeded at random eat the
// substrate u, and the loop loses those stretches of each repeat, so long tails come back in
// drifting fragments like mould on tape. F .035, k .062, Du .2, Dv .1 (as Reaction's living
// chord), stepped every other block; re-seeding 6 × erosion a second eats ~24% at full
// (numpy prototype).
const i32 kErodeChance = 37398355;  // 6 a second × 2 blocks / 689, Q31, times erosion

void erode_step(State& state, i32 erosion) {
    state.seed = next(state.seed);
    if (static_cast<i32>(state.seed >> 1) < multiply(erosion, kErodeChance)) {
        state.seed = next(state.seed);
        const u32 c = (state.seed >> 20) & (erode_cells - 1), d = (c + 1) & (erode_cells - 1);
        state.erode_v[c] = state.erode_v[d] = 26214;
        if (state.erode_u[c] > 13107) state.erode_u[c] = 13107;
        if (state.erode_u[d] > 13107) state.erode_u[d] = 13107;
    }
    const i32 F = 1147, Fk = 1147 + 2032, Du = 6554, Dv = 3277;
    const i32 first_u = state.erode_u[0], first_v = state.erode_v[0];
    i32 left_u = state.erode_u[erode_cells - 1], left_v = state.erode_v[erode_cells - 1];
    for (u32 c = 0; c < erode_cells; ++c) {
        const i32 cu = state.erode_u[c], cv = state.erode_v[c];
        const i32 ru = c + 1 < erode_cells ? state.erode_u[c + 1] : first_u;
        const i32 rv = c + 1 < erode_cells ? state.erode_v[c + 1] : first_v;
        const i32 uvv = (((cu * cv) >> 15) * cv) >> 15;
        const i32 nu = cu + ((Du * (left_u + ru - 2 * cu)) >> 15) - uvv + ((F * (32768 - cu)) >> 15);
        const i32 nv = cv + ((Dv * (left_v + rv - 2 * cv)) >> 15) + uvv - ((Fk * cv) >> 15);
        state.erode_u[c] = static_cast<opxy::i16>(nu < 0 ? 0 : nu > 32767 ? 32767 : nu);
        state.erode_v[c] = static_cast<opxy::i16>(nv < 0 ? 0 : nv > 32767 ? 32767 : nv);
        left_u = cu;
        left_v = cv;
    }
}
}

void initialize(State& state) {
    // Also runs on an engine reset: the buffer's old contents are now unwritten.
    state = State();
}

void process(State& state, opxy::Buffer buffer, const opxy::Transport& transport,
             opxy::Channel left, opxy::Channel right, opxy::Parameters parameters) {
    if (!buffer.words || buffer.count < shortest_line + smear_words) {
        for (unsigned i = 0; i < opxy::block_frames; ++i) left[i] = right[i] = 0;
        return;
    }
    i32* const line = buffer.words;
    // Line frames (whole blocks, so the write head stays block-aligned), then a shift word a block.
    const u32 frames = (buffer.count - smear_words) / 65 * 64;
    i32* const shifts = line + frames;
    i32* const smear_l = buffer.words + (buffer.count - smear_words);
    i32* const smear_r = smear_l + smear_words / 2;

    const i32 feedback = control(parameters[1]), tone = control(parameters[2]);
    if (!state.primed) {
        for (u32 i = 0; i < smear_words; ++i) smear_l[i] = 0;  // both lines: read only what we wrote
        state.smooth_fb = feedback;
        state.smooth_tone = tone;
        state.gain = kMaximum;
        state.seed = 1;
        for (u32 c = 0; c < erode_cells; ++c) state.erode_u[c] = 32767;
    }
    state.smooth_fb += (feedback - state.smooth_fb) >> 2;
    state.smooth_tone += (tone - state.smooth_tone) >> 2;
    const i32 fb = state.smooth_fb, tn = state.smooth_tone;

    // Time: the division at the tempo (a divide per block), slewed ≤ 16 frames a block
    // for a tape-style throw. Right reads 4/3 as far for a dub offset.
    const u32 bpm = transport.bpm_x10 ? transport.bpm_x10 : kNoTempo;
    const u32 sixteenths = opxy::division_sixteenths[opxy::division(parameters[0])];
    const i32 longest = static_cast<i32>(((frames - 2) * 3 / 4 - kWarbleRoom) << 8);
    i32 target = static_cast<i32>((sixteenths * kSixteenthAtOneTenthBpm / bpm) << 8);
    target = target < kShortest ? kShortest : target > longest ? longest : target;
    // Hysteresis: tempo that wobbles by a tenth of a BPM must not reach the read offset;
    // a new division or a real tempo change (over 1/128) does.
    if (!state.primed || magnitude(target - state.target) > (state.target >> 7)) state.target = target;
    if (!state.primed) state.time = state.target;
    state.time += clamp(state.target - state.time, 16 << 8);

    // Warble: now and then a new random depth and a random glide toward it.
    state.seed = next(state.seed);
    if (static_cast<i32>(state.seed >> 1) < kWarbleChance + multiply(tn, kWarbleChanceTone)) {
        state.seed = next(state.seed);
        state.wob_target = multiply(static_cast<i32>(state.seed >> 1), kWarbleDepth + multiply(tn, kWarbleDepthTone));
        state.seed = next(state.seed);
        state.wob_coef = multiply(static_cast<i32>(state.seed >> 1), kWarbleGlide);
    }
    state.wob += multiply(state.wob_target - state.wob, state.wob_coef);
    state.wob_smooth += multiply(state.wob - state.wob_smooth, kWarbleSmooth);

    const i32 end_l = state.time + state.wob_smooth, end_r = end_l + multiply(end_l, kThird);
    if (!state.primed) { state.offset_l = end_l; state.offset_r = end_r; }
    // Each block's whole move, spread exactly over its 64 samples (pass 2): a per-sample step in
    // whole Q8 units rounded slow warble to bursts of a 1/256-frame slope, ~7 cents of jitter.
    const i32 move_l = end_l - state.offset_l, move_r = end_r - state.offset_r;
    state.primed |= 1;

    // Loop coefficients, per block.
    const i32 highpass = kHighpass80 + multiply(fb, kHighpass300 - kHighpass80);
    const i32* lp = kLowpass + (tn >> 27);
    const i32 lowpass = lp[0] + multiply(lp[1] - lp[0], (tn & 0x7ffffff) << 4);
    const i32 past = fb > kSmearKnee ? fb - kSmearKnee : 0;
    const i32 kap = past + multiply(past, kSmearSlope);
    const i32 fb_q30 = multiply(fb, kFeedbackRange);
    // Drive rises from 1 at feedback 0.6 to 2.7 at 1.05. Chompi's output makeup
    // (1 − 0.7·sat(0.4·(drive − 1))) leaves loop gain above 1 below 100% feedback,
    // so the loop uses 1/drive: unity for small signals, saturation only on peaks.
    const i32 excess = fb > kDriveKnee ? fb - kDriveKnee : 0;
    const i32 drive_q28 = (1 << 28) + (excess >> 1);
    const u32 inverse = (0x80000000u / static_cast<u32>(drive_q28 >> 13)) << 15;  // a divide per block
    const i32 makeup = inverse > static_cast<u32>(kMaximum) ? kMaximum : static_cast<i32>(inverse);
    // Limiter gain toward threshold / peak (a divide per block), ramped.
    const i32 aim = limiter_gain(state.peak);
    const i32 gain_step = (aim - state.gain) >> 6;

    // Pass 1: keep the send input; this block's line words are written at the end of pass 3.
    i32 send_l[opxy::block_frames], send_r[opxy::block_frames];
    for (unsigned i = 0; i < opxy::block_frames; ++i) { send_l[i] = left[i]; send_r[i] = right[i]; }

    // Pass 2: the repeats, which are also the output. Reads stay ≥ 64 frames back, before this block.
    u32 now = state.write;
    const i32 offset_l = state.offset_l, offset_r = state.offset_r;
    for (unsigned i = 0; i < opxy::block_frames; ++i) {
        const u32 limit = state.written + i;
        const i32 at = static_cast<i32>(i + 1);
        left[i] = tap<true>(line, shifts, frames, now, limit, offset_l + ((move_l * at) >> 6));
        right[i] = tap<false>(line, shifts, frames, now, limit, offset_r + ((move_r * at) >> 6));
        now = now + 1 == frames ? 0 : now + 1;
    }
    state.offset_l = end_l;
    state.offset_r = end_r;

    // Pass 3: the loop at half scale, HP → LP → smear → limiter → drive, back into the line.
    // Locals, not state fields, so the per-sample work stays in registers.
    const i32* li = kLowInverse + (tn >> 27);
    const i32 low_inverse = li[0] + multiply(li[1] - li[0], (tn & 0x7ffffff) << 4);
    const i32 compensation_q30 = (1 << 30) + (multiply(kHighRatio + multiply(fb, kHighRatioFeedback), low_inverse) >> 1);
    const i32 level_plain = multiply(multiply(makeup, fb_q30), compensation_q30);  // Q29, at most 1.58

    // Erosion rises with feedback past 85%: 0 there, 1 at 105%.
    const i32 eroding = fb > kErodeKnee ? fb - kErodeKnee : 0;
    const i32 erosion = eroding >= kErodeSpan ? kMaximum : eroding * 5 + (eroding >> 2);
    if ((state.primed ^= 2) & 2) erode_step(state, erosion);
    const i32 erosion_q15 = erosion >> 16;
    // Keep the loop's average gain: what the eaten stretches lose, the surviving fragments carry,
    // so Feedback still means loop gain and a 105% throw still runs away (a divide per block).
    i32 mean_u = 0;
    for (u32 c = 0; c < erode_cells; ++c) mean_u += state.erode_u[c];
    mean_u >>= 6;
    const u32 mean_keep = static_cast<u32>(32767 - ((erosion_q15 * (32767 - mean_u)) >> 15));
    const i32 renorm_q30 = static_cast<i32>((0x40000000u / mean_keep) << 15);
    // The ring spans one echo period at the current time: one divide a block.
    const u32 period = static_cast<u32>(state.time >> 8);
    const u32 erode_step_q24 = (erode_cells << 24) / (period ? period : 1);
    const i32 level = multiply(level_plain, renorm_q30) * 2;  // Q29, at most ~2.1
    i32 hp_l = state.hp_l, hp_r = state.hp_r, lp_l = state.lp_l, lp_r = state.lp_r;
    i32 peak = state.peak, gain = state.gain;
    now = state.write;
    u32 ptr = state.smear_ptr, erode_pos = state.erode_pos;
    for (unsigned i = 0; i < opxy::block_frames; ++i) {
        i32 xl = left[i] >> 1, xr = right[i] >> 1;
        if (kap) {
            const i32 at = static_cast<i32>(i + 1);
            const i32 ol = offset_l + ((move_l * at) >> 6) - kSmearDelay, orr = offset_r + ((move_r * at) >> 6) - kSmearDelay;
            const u32 limit = state.written + i;
            xl = tap<true>(line, shifts, frames, now, limit, ol > kLoopShortest ? ol : kLoopShortest) >> 1;
            xr = tap<false>(line, shifts, frames, now, limit, orr > kLoopShortest ? orr : kLoopShortest) >> 1;
        }
        hp_l += multiply(xl - hp_l, highpass);
        hp_r += multiply(xr - hp_r, highpass);
        lp_l += multiply(xl - hp_l - lp_l, lowpass);
        lp_r += multiply(xr - hp_r - lp_r, lowpass);
        i32 yl = lp_l, yr = lp_r;

        // Gillet's allpass: acc = x + k·tail; write acc; out = tail − k·acc. Skipped while off.
        ptr = (ptr - 1) & kSmearMask;
        for (unsigned d = 0; kap && d < 4; ++d) {
            const u32 at = (ptr + kSmearBase[d] + kSmearLength[d] - 1) & kSmearMask;
            const i32 tl = smear_l[at], tr = smear_r[at];
            const i32 al = add(yl, multiply(tl, kap)), ar = add(yr, multiply(tr, kap));
            const u32 head = (ptr + kSmearBase[d]) & kSmearMask;
            smear_l[head] = al;  // 32-bit: 16-bit storage re-quantised every pass
            smear_r[head] = ar;
            yl = add(tl, -multiply(al, kap));
            yr = add(tr, -multiply(ar, kap));
        }

        const i32 m = magnitude(yl) > magnitude(yr) ? magnitude(yl) : magnitude(yr);
        peak += multiply(m - peak, m > peak ? kAttack : kRelease);
        gain += gain_step;
        // Half scale × gain × drive/8 → ±1 at 2^27, then back to Q31 for the soft clip.
        const i32 dl = clamp(multiply(multiply(yl, gain), drive_q28), (1 << 27) - 1) * 16;
        const i32 dr = clamp(multiply(multiply(yr, gain), drive_q28), (1 << 27) - 1) * 16;
        // Erosion: this stretch of the period keeps 1 − erosion·(1 − u) of the loop.
        erode_pos = (erode_pos + erode_step_q24) & ((erode_cells << 24) - 1);
        const u32 cell = erode_pos >> 24;
        const i32 u0 = state.erode_u[cell], u1 = state.erode_u[(cell + 1) & (erode_cells - 1)];
        const i32 u = u0 + (((u1 - u0) * static_cast<i32>((erode_pos >> 9) & 0x7fff)) >> 15);
        const i32 keep = (32767 - ((erosion_q15 * (32767 - u)) >> 15)) * 65536;
        const i32 ll = multiply(multiply(sat(dl), level), keep), lr = multiply(multiply(sat(dr), level), keep);
        send_l[i] = sat(add(send_l[i], add(add(ll, ll), add(ll, ll))));
        send_r[i] = sat(add(send_r[i], add(add(lr, lr), add(lr, lr))));
        now = now + 1 == frames ? 0 : now + 1;
    }
    // This block into the line: per channel, scaled up to its own peak and rounded to 16 bits.
    i32 most_l = 0, most_r = 0;
    for (unsigned i = 0; i < opxy::block_frames; ++i) {
        const i32 ml = magnitude(send_l[i]), mr = magnitude(send_r[i]);
        most_l = ml > most_l ? ml : most_l;
        most_r = mr > most_r ? mr : most_r;
    }
    const u32 shift_l = headroom(most_l), shift_r = headroom(most_r);
    shifts[state.write >> 6] = static_cast<i32>(shift_l << 16 | shift_r);
    for (unsigned i = 0; i < opxy::block_frames; ++i)
        line[state.write + i] = static_cast<i32>(static_cast<u32>(mantissa(send_l[i], shift_l)) << 16 |
                                                 (static_cast<u32>(mantissa(send_r[i], shift_r)) & 0xffffu));
    state.hp_l = hp_l; state.hp_r = hp_r; state.lp_l = lp_l; state.lp_r = lp_r;
    state.peak = peak;
    state.gain = aim;
    state.smear_ptr = ptr;
    state.erode_pos = erode_pos;
    state.write = now;
    state.written = state.written + opxy::block_frames > frames ? frames : state.written + opxy::block_frames;
    // Dry belongs to the stock source mixer, via machine.json dryParameter.
}
}
