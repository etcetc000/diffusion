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
const u32 kSmearMask = smear_words - 1;
const u32 kSmearBase[4] = {0, 151, 366, 686};
const u32 kSmearLength[4] = {150, 214, 319, 527};
const i32 kSmearAmount = 1352914698;  // 0.63 = Chompi's 0.6 × the 1.05 feedback range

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

// Words pack left in the high half, right in the low half.
i32 high(i32 word) { return static_cast<i32>(static_cast<u32>(word) & 0xffff0000u); }
i32 low(i32 word) { return static_cast<i32>(static_cast<u32>(word) << 16); }
i32 pack(i32 l, i32 r) {
    return static_cast<i32>((static_cast<u32>(l) & 0xffff0000u) | (static_cast<u32>(r) >> 16));
}

// The word `age` frames before `now`, or 0 where nothing was written since initialize.
inline i32 frame(const i32* line, u32 frames, u32 now, u32 age, u32 limit) {
    if (age > limit) return 0;
    return line[now >= age ? now - age : now + frames - age];
}

// A channel `offset` (Q8 frames) back, between its two nearest frames.
template <bool left>
inline i32 tap(const i32* line, u32 frames, u32 now, u32 limit, i32 offset) {
    const u32 whole = static_cast<u32>(offset) >> 8;
    const i32 part = offset & 255;
    const i32 w0 = frame(line, frames, now, whole, limit), w1 = frame(line, frames, now, whole + 1, limit);
    const i32 a = (left ? high(w0) : low(w0)) >> 16, b = (left ? high(w1) : low(w1)) >> 16;
    return (a + (((b - a) * part) >> 8)) * 65536;
}

// threshold / peak in Q31 above the threshold, else unity.
i32 limiter_gain(i32 peak) {
    if (peak <= kThreshold) return kMaximum;
    const u32 g = (0x40000000u / static_cast<u32>(peak >> 15)) << 15;
    return g > static_cast<u32>(kMaximum) ? kMaximum : static_cast<i32>(g);
}

u32 next(u32 seed) { return seed * 1103515245u + 12345u; }  // Warble.h's generator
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
    const u32 frames = buffer.count - smear_words;
    i32* const smear = buffer.words + frames;

    const i32 feedback = control(parameters[1]), tone = control(parameters[2]);
    if (!state.primed) {
        for (u32 i = 0; i < smear_words; ++i) smear[i] = 0;  // read only what we wrote
        state.smooth_fb = feedback;
        state.smooth_tone = tone;
        state.gain = kMaximum;
        state.seed = 1;
    }
    state.smooth_fb += (feedback - state.smooth_fb) >> 2;
    state.smooth_tone += (tone - state.smooth_tone) >> 2;
    const i32 fb = state.smooth_fb, tn = state.smooth_tone;

    // Time: the division at the tempo (the block's divide), slewed ≤ 16 frames a block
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
    state.primed = 1;

    // Loop coefficients, per block.
    const i32 highpass = kHighpass80 + multiply(fb, kHighpass300 - kHighpass80);
    const i32* lp = kLowpass + (tn >> 27);
    const i32 lowpass = lp[0] + multiply(lp[1] - lp[0], (tn & 0x7ffffff) << 4);
    const i32 kap = multiply(fb, kSmearAmount);
    const i32 fb_q30 = multiply(fb, kFeedbackRange);
    // Drive rises from 1 at feedback 0.6 to 2.7 at 1.05. Chompi's output makeup
    // (1 − 0.7·sat(0.4·(drive − 1))) leaves loop gain above 1 below 100% feedback,
    // so the loop uses 1/drive: unity for small signals, saturation only on peaks.
    const i32 excess = fb > kDriveKnee ? fb - kDriveKnee : 0;
    const i32 drive_q28 = (1 << 28) + (excess >> 1);
    const u32 inverse = (0x80000000u / static_cast<u32>(drive_q28 >> 13)) << 15;  // the block's third divide
    const i32 makeup = inverse > static_cast<u32>(kMaximum) ? kMaximum : static_cast<i32>(inverse);
    // Limiter gain toward threshold / peak (the block's second divide), ramped.
    const i32 aim = limiter_gain(state.peak);
    const i32 gain_step = (aim - state.gain) >> 6;

    // Pass 1: stash the send input where this block writes; reads never reach it (≥ 128 frames back).
    u32 now = state.write;
    for (unsigned i = 0; i < opxy::block_frames; ++i) {
        line[now] = pack(left[i], right[i]);
        now = now + 1 == frames ? 0 : now + 1;
    }

    // Pass 2: the repeats, which are also the output.
    now = state.write;
    const i32 offset_l = state.offset_l, offset_r = state.offset_r;
    for (unsigned i = 0; i < opxy::block_frames; ++i) {
        const u32 limit = state.written + i;
        const i32 at = static_cast<i32>(i + 1);
        left[i] = tap<true>(line, frames, now, limit, offset_l + ((move_l * at) >> 6));
        right[i] = tap<false>(line, frames, now, limit, offset_r + ((move_r * at) >> 6));
        now = now + 1 == frames ? 0 : now + 1;
    }
    state.offset_l = end_l;
    state.offset_r = end_r;

    // Pass 3: the loop at half scale, HP → LP → smear → limiter → drive, back into the line.
    // Locals, not state fields, so the per-sample work stays in registers.
    const i32* li = kLowInverse + (tn >> 27);
    const i32 low_inverse = li[0] + multiply(li[1] - li[0], (tn & 0x7ffffff) << 4);
    const i32 compensation_q30 = (1 << 30) + (multiply(kHighRatio + multiply(fb, kHighRatioFeedback), low_inverse) >> 1);
    const i32 level = multiply(multiply(makeup, fb_q30), compensation_q30);  // Q29, at most 1.58
    i32 hp_l = state.hp_l, hp_r = state.hp_r, lp_l = state.lp_l, lp_r = state.lp_r;
    i32 peak = state.peak, gain = state.gain;
    now = state.write;
    u32 ptr = state.smear_ptr;
    for (unsigned i = 0; i < opxy::block_frames; ++i) {
        const i32 xl = left[i] >> 1, xr = right[i] >> 1;
        hp_l += multiply(xl - hp_l, highpass);
        hp_r += multiply(xr - hp_r, highpass);
        lp_l += multiply(xl - hp_l - lp_l, lowpass);
        lp_r += multiply(xr - hp_r - lp_r, lowpass);
        i32 yl = lp_l, yr = lp_r;

        // Gillet's allpass: acc = x + k·tail; write acc; out = tail − k·acc.
        ptr = (ptr - 1) & kSmearMask;
        for (unsigned d = 0; d < 4; ++d) {
            const i32 tail = smear[(ptr + kSmearBase[d] + kSmearLength[d] - 1) & kSmearMask];
            const i32 tl = high(tail), tr = low(tail);
            const i32 al = add(yl, multiply(tl, kap)), ar = add(yr, multiply(tr, kap));
            smear[(ptr + kSmearBase[d]) & kSmearMask] = pack(al, ar);
            yl = add(tl, -multiply(al, kap));
            yr = add(tr, -multiply(ar, kap));
        }

        const i32 m = magnitude(yl) > magnitude(yr) ? magnitude(yl) : magnitude(yr);
        peak += multiply(m - peak, m > peak ? kAttack : kRelease);
        gain += gain_step;
        // Half scale × gain × drive/8 → ±1 at 2^27, then back to Q31 for the soft clip.
        const i32 dl = clamp(multiply(multiply(yl, gain), drive_q28), (1 << 27) - 1) * 16;
        const i32 dr = clamp(multiply(multiply(yr, gain), drive_q28), (1 << 27) - 1) * 16;
        const i32 ll = multiply(sat(dl), level), lr = multiply(sat(dr), level);
        const i32 in = line[now];
        line[now] = pack(sat(add(high(in), add(add(ll, ll), add(ll, ll)))),
                         sat(add(low(in), add(add(lr, lr), add(lr, lr)))));
        now = now + 1 == frames ? 0 : now + 1;
    }
    state.hp_l = hp_l; state.hp_r = hp_r; state.lp_l = lp_l; state.lp_r = lp_r;
    state.peak = peak;
    state.gain = aim;
    state.smear_ptr = ptr;
    state.write = now;
    state.written = state.written + opxy::block_frames > frames ? frames : state.written + opxy::block_frames;
    // Dry belongs to the stock source mixer, via machine.json dryParameter.
}
}
