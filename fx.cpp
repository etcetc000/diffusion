#include "core.h"
#include <opxy/q31.hpp>

// Diffusion: a tempo-synced dub echo whose repeats darken, smear and wobble as
// they recirculate. A send effect: it returns only the repeats; Dry keeps the
// source in the stock mixer.
//
// Three ideas come from Chase Bliss's CHOMPI firmware (MIT, see NOTICE), ported
// from float to fixed point: the allpass diffusers of Emilie Gillet's reverb
// (fx_engine.h / reverb.h, MIT) as a smear inside the loop, Warble.h's random
// tape wow, and the stmlib peak limiter of limiter.h / DSPEngine::ApplyFx.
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
// The four allpasses delay whatever passes them by their lengths less one each (1206 frames). With
// the smear on, the loop reads the line that much later than the output tap so the repeats stay on
// the beat; off, it skips them. (As first built, every repeat after the first drifted 27 ms late.)
const i32 kSmearDelay = 1206 << 8, kLoopShortest = 64 << 8;  // Q8 frames

// HP corner 80 Hz at no feedback to 300 Hz at full.
const i32 kHighpass80 = 24338198, kHighpass300 = 89855360;
// Loop compensation, Q29: 1 / the loop's peak gain (the high-pass, 80 Hz at Feedback 0 .. 300 Hz at 105%, times the
// resonant low-pass and its 1/peak), by tone (17) x feedback (5) x Q (5): Feedback is the loop gain at its peak, so
// below 100% every tail decays. Largest 1.40.
const i32 kCompensation[17 * 5 * 5] = {
    574552954, 547180461, 545309048, 544836756, 544560821, 611631657, 562237562, 557388932, 556227848, 555728147, 653917449, 582988849, 574240374, 572148521, 571340349, 700271486, 608653585, 595495911, 592244358, 591121827, 750008880, 638540335, 620755526, 616287628, 614680036,
    566924991, 544916599, 543695686, 543314558, 543318891, 596342751, 556079675, 552719252, 551841856, 551707749, 629878575, 571406489, 565126734, 563573800, 563234903, 666662944, 590456523, 580758822, 578373856, 577751778, 706169199, 612803351, 599393632, 596019379, 595079587,
    560971172, 543393947, 542533504, 542272348, 542237672, 584392756, 551805933, 549422993, 548834903, 548682820, 611063316, 563216874, 558705920, 557616904, 557323665, 640313699, 577398034, 570297032, 568577497, 568111853, 671738590, 594097496, 584099390, 581655209, 580979377,
    556324720, 542313867, 541720229, 541590421, 541532637, 575058274, 548799089, 547136299, 546770057, 546638031, 596347899, 557421786, 554231017, 553518394, 553275053, 619676975, 568061186, 562956561, 561815930, 561425533, 644736555, 580589310, 573280044, 571597225, 571060862,
    552699726, 541571078, 541140997, 541055800, 541037709, 567769112, 546709008, 545536235, 545289725, 545213511, 584844806, 553358927, 551100978, 550612811, 550453169, 603529877, 561461525, 557812959, 557004505, 556751746, 623585759, 570948071, 565672347, 564467171, 564098999,
    549871135, 541065992, 540778385, 540714950, 540688054, 562077156, 545270748, 544469260, 544288987, 544225533, 575857058, 550535670, 548966077, 548620965, 548502301, 590902511, 556835059, 554275072, 553710962, 553518651, 607031220, 564136515, 560393064, 559556298, 559272246,
    547663728, 540716687, 540521403, 540480029, 540473958, 557633240, 544275758, 543724152, 543604505, 543570970, 568834505, 548574562, 547488925, 547256756, 547181633, 581030472, 553602961, 551819036, 551438057, 551307946, 594079489, 559348598, 556716435, 556138748, 555950637,
    545940495, 540474638, 540340275, 540314025, 540290480, 554162313, 543585249, 543204802, 543126523, 543085636, 563347791, 547212470, 546463387, 546306257, 546239113, 573313072, 551353340, 550118289, 549855482, 549753160, 583949673, 556002129, 554171028, 553775816, 553629422,
    544594384, 540307502, 540213243, 540191225, 540191790, 551450421, 543109860, 542848018, 542789482, 542777460, 559059130, 546272059, 545757069, 545644357, 545613224, 567278669, 549793949, 548940848, 548754824, 548701059, 576025432, 553674515, 552402882, 552124011, 552042661,
    543541977, 540191894, 540129882, 540114053, 540117574, 549329695, 542781118, 542604747, 542563713, 542559378, 555704579, 545622279, 545272359, 545193065, 545176788, 562557057, 548714867, 548134400, 548003711, 547971379, 569822774, 552060590, 551192394, 550997117, 550944596,
    542718181, 540113657, 540069766, 540062151, 540064697, 547669263, 542556553, 542434789, 542410671, 542407592, 553077351, 545175630, 544935621, 544886434, 544874801, 558858375, 547971782, 547573550, 547490662, 547467520, 564962932, 550945001, 550349793, 550224513, 550186888,
    542072035, 540059151, 540030641, 540025280, 540028521, 546366713, 542401330, 542320777, 542304142, 542303427, 551016156, 544867462, 544707851, 544673625, 544667350, 555955975, 547458740, 547192825, 547134646, 547121178, 561148381, 550174566, 549775574, 549688301, 549665773,
    541563810, 540021664, 540004066, 539999011, 539998249, 545342105, 542294391, 542242247, 542229686, 542226441, 549394504, 544655016, 544550086, 544526409, 544519389, 553672178, 547104414, 546928475, 546889845, 546877746, 558146471, 549643440, 549378106, 549320650, 549302155,
    541162466, 539995969, 539984096, 539983640, 539983181, 544532880, 542221218, 542186550, 542181370, 542179361, 548113627, 544509697, 544440383, 544428019, 544423652, 551868072, 546861838, 546746109, 546724075, 546716535, 555774730, 549278008, 549104239, 549070024, 549058487,
    540843688, 539978666, 539970511, 539968647, 539964626, 543890098, 542171214, 542148676, 542143654, 542138656, 547096113, 544409864, 544365590, 544355770, 544349293, 550434772, 546695006, 546621634, 546605355, 546596893, 553890297, 549027209, 548917186, 548892770, 548881811,
    540588466, 539966269, 539961555, 539960775, 539960448, 543375443, 542136406, 542123012, 542120363, 542119442, 546281371, 544341120, 544314529, 544309040, 544307215, 549287016, 546580742, 546536389, 546527077, 546524035, 552381170, 548855606, 548788877, 548774747, 548770172,
    540381946, 539958177, 539955197, 539954270, 539956978, 542958979, 542113205, 542105386, 542103412, 542105811, 545622043, 544294950, 544279774, 544276210, 544278132, 548358151, 546503655, 546478578, 546472874, 546474151, 551159766, 548739570, 548702016, 548693616, 548694076,
};
// TPT state-variable low-pass (as Reaction's), corner 600 x 10^(1.3 tone) Hz in 17 tone steps, Q .71 1.2 2 3 4:
// a1 = 1/(1 + g(g + 1/Q)), a2 = g a1, a3 = g a2 (g = tan(pi fc / fs)), and 1/peak, so resonance never adds loop gain.
const i32 kResonant[17 * 5][4] = {
    {2021515010, 86457783, 3697696, 2147483647}, {2069923925, 88528174, 3786244, 1626825604}, {2098763839, 89761623, 3838997, 1039666993}, {2113487277, 90391327, 3865929, 705866227}, {2120926735, 90709504, 3879537, 532684567},
    {1996527776, 102984679, 5312145, 2147483647}, {2053739475, 105935767, 5464367, 1626825948}, {2088074509, 107706833, 5555722, 1039669278}, {2105676173, 108614760, 5602555, 705965402}, {2114588758, 109074488, 5626268, 532689180},
    {1966807271, 122372494, 7613876, 2147483647}, {2034140850, 126561912, 7874537, 1626826468}, {2074902294, 129098043, 8032332, 1039646527}, {2095901820, 130404609, 8113625, 705838142}, {2106561791, 131067860, 8154892, 532702493},
    {1931553945, 144988335, 10883267, 2147483647}, {2010400461, 150906795, 11327525, 1626831289}, {2058621229, 154526393, 11599223, 1039698090}, {2083609597, 156402096, 11740019, 705879529}, {2096332660, 157357128, 11811706, 532679634},
    {1889874750, 171190313, 15506913, 2147483647}, {1981638353, 179502526, 16259857, 1626825149}, {2038434141, 184647252, 16725881, 1039655697}, {2068070654, 187331813, 16969057, 705855082}, {2083214437, 188703581, 17093315, 532720844},
    {1840790106, 201297806, 22012725, 2147483647}, {1946795056, 212889874, 23280364, 1626832974}, {2013325097, 220165201, 24075951, 1039664123}, {2048324966, 223992578, 24494490, 705840599}, {2066285233, 225956605, 24709264, 532660308},
    {1783249896, 235549216, 31113661, 2147483647}, {1904603629, 251578813, 33231008, 1626827335}, {1982001112, 261802235, 34581419, 1039646250}, {2023107681, 267231996, 35298635, 705817152}, {2044307077, 270032221, 35668516, 532667514},
    {1716161018, 274044948, 43760832, 2147483647}, {1853564033, 295986130, 47264506, 1626826702}, {1942823349, 310239492, 49540553, 1039654724}, {1990756288, 317893657, 50762807, 705816008}, {2015620780, 321864140, 51396833, 532660127},
    {1638428304, 316673949, 61206456, 2147483647}, {1791925002, 346341652, 66940603, 1626828602}, {1893730635, 366018553, 70743737, 1039653693}, {1949098237, 376719953, 72812094, 705817886}, {1978014149, 382308795, 73892300, 532666361},
    {1549008873, 363023196, 85077525, 2147483647}, {1717681187, 402552965, 94341657, 1626827508}, {1832162865, 429382704, 100629431, 1039650876}, {1895323544, 444184938, 104098458, 705818151}, {1928565542, 451975478, 105924237, 532664561},
    {1446976672, 412270166, 117463324, 2147483647}, {1628596036, 464016851, 132206903, 1626825259}, {1754999705, 500031572, 142468157, 1039647211}, {1825856746, 520220041, 148220222, 705816319}, {1863475080, 530938194, 151274020, 532662037},
    {1331589266, 463056830, 161026852, 2147483647}, {1522262992, 529363141, 184084706, 1626826330}, {1658542030, 576753835, 200564701, 1039646330}, {1736260503, 603780239, 209963065, 705816020}, {1777916658, 618266063, 215000474, 532661645},
    {1202343815, 513335707, 219166552, 2147483647}, {1396218825, 596109839, 254506624, 1626825139}, {1538581332, 656890921, 280456855, 1039647676}, {1621234195, 692179218, 295523047, 705819007}, {1665982636, 711284379, 303679917, 532660114},
    {1059007326, 560154839, 296290154, 2147483647}, {1248125475, 660187619, 349201824, 1626825606}, {1390629706, 735564278, 389071803, 1039646052}, {1474823393, 780097966, 412627599, 705815945}, {1520862620, 804450107, 425508501, 532661569},
    {901616587, 599288721, 398336695, 2147483647}, {1076052755, 715233381, 475403075, 1626825062}, {1210433690, 804554030, 534772943, 1039647313}, {1291048861, 858137519, 570388948, 705817748}, {1335521898, 887697966, 590037258, 532660884},
    {730490664, 624474416, 533844326, 2147483647}, {878965704, 751401245, 642350240, 1626825143}, {995017392, 850610329, 727161091, 1039646497}, {1065347421, 910733348, 778558445, 705816483}, {1104377337, 944098844, 807081600, 532660599},
    {546466360, 625622635, 716244787, 2147483647}, {657783580, 753064281, 862146500, 1626825117}, {744849788, 852742128, 976262796, 1039646159}, {797638714, 913177590, 1045452404, 705817023}, {826942200, 946725719, 1083860018, 532661235},
};

// The mould (Mould control): a 16-cell Gray-Scott ring, 8 cells per effect. Spots seeded at random
// grow, wander, split and die, and each effect follows the activity in its cells, so warble and
// resonance swell and fade in turn. Depth = floor + mould × activity × range: at Mould 0 only the
// floors remain (a gentle, never quite clean tape echo). Erosion is always on, as deep as Mould; a
// second, slower ring moves the background shifts: orbit, wear and bloom (the smear, which costs CPU only then).
enum Effect { e_warble, e_resonance };
const i32 kMouldSeeds = 48000000;  // per ring step at Mould 1, Q31: ~3 seeds a second at 1/8d (as 7 were over 40 cells)

// Warble.h: retrigger (0.1 + 2·tone) times a second, per block; glide up to 1e-4 a sample.
// Chompi's 30·tone is its rate at full warble; here it stepped the pitch ~5 cents per period.
const i32 kWarbleChance = 311653, kWarbleChanceTone = 6233059;
const i32 kWarbleSmooth = 38808516;  // second one-pole, 2 Hz per block: keeps the pitch (offset slope) continuous
const i32 kWarbleDepth = 3387, kWarbleDepthTone = 30482;  // (0.3 + 2.7·tone) ms, Q8 frames
const i32 kWarbleGlide = 13743895;

// limiter.h SLOPE: fast attack, slow release; threshold 0.5 FS (2^29 at the loop's half scale).
const i32 kAttack = 107374182, kRelease = 858993, kThreshold = 1 << 29;

const i32 kFeedbackRange = 1127428915;  // 1.05, Q30
const i32 kThird = 0x2aaaaaab;

i32 control(i32 word) { return word < 0 ? 0 : word; }
i32 clamp(i32 x, i32 limit) { return x > limit ? limit : x < -limit ? -limit : x; }
// |x|, with the most negative value held at kMaximum. Branch-free (the sign mask flips and corrects; the
// last step takes 0x80000000 to 0x7fffffff): the ternary form compiled to two jumps a call, four calls a
// sample in the output pass.
i32 magnitude(i32 x) {
    const u32 s = static_cast<u32>(x >> 31), m = (static_cast<u32>(x) ^ s) - s;
    return static_cast<i32>(m - (m >> 31));
}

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

// sin(pi x) for a phase as a signed Q31 x, parabolic (under 6% off), Q15: a slow LFO.
i32 sine(u32 phase) {
    const i32 x = static_cast<i32>(phase) >> 16, a = x < 0 ? -x : x;
    const i32 y = (x * (32768 - a)) >> 13;
    return y > 32767 ? 32767 : y < -32767 ? -32767 : y;
}

// Per-block taps. A block's tap moves at most ~22 frames, so its 64 reads span under 128 frames: decode
// that span once (one written check and one shift word per frame), then interpolate branch-free.
// Same arithmetic as tap(), so the same samples.
const u32 kSpan = 128;
struct Taps { i32 offset, move; };
template <bool smear>
inline i32 at_sample(const Taps& t, unsigned i) {
    const i32 o = t.offset + ((t.move * static_cast<i32>(i + 1)) >> 6);
    if (!smear) return o;
    return o - kSmearDelay < kLoopShortest ? kLoopShortest : o - kSmearDelay;
}
// Fills out[64] with one channel's taps, scaled by >> post. False (nothing written) if the span is
// too long for the scratch, so the caller can fall back to per-sample taps.
template <bool left, bool smear>
bool taps(i32* out, i32 post, i32* dec, const Taps& t, const i32* line, const i32* shifts, u32 frames, u32 write, u32 written) {
    const i32 w0 = at_sample<smear>(t, 0) >> 8, w1 = at_sample<smear>(t, opxy::block_frames - 1) >> 8;
    const i32 most = w0 > w1 ? w0 : w1, least = w0 < w1 ? w0 : w1;
    const i32 lo = -most - 1, hi = static_cast<i32>(opxy::block_frames) - 1 - least;  // relative to write
    if (hi - lo + 1 > static_cast<i32>(kSpan)) return false;
    u32 q = static_cast<u32>(static_cast<i32>(write) + lo + (static_cast<i32>(write) + lo < 0 ? static_cast<i32>(frames) : 0));
    // In runs inside one line block (frames is whole blocks, so the ring's wrap is a block edge too): one
    // shift word a run, and the written check only when a run's oldest frame predates what was written
    // (the first second after initialize; unwritten words are junk, so they read as 0).
    i32* d = dec;
    for (i32 rel = lo; rel <= hi;) {
        const u32 room = opxy::block_frames - (q & (opxy::block_frames - 1)), left_over = static_cast<u32>(hi - rel + 1);
        const u32 n = room < left_over ? room : left_over;
        const u32 shift = static_cast<u32>(shifts[q >> 6]);
        const u32 by = left ? (shift >> 16) & 15 : shift & 15;
        const i32* const src = line + q;
        if (-rel <= static_cast<i32>(written)) {
            for (u32 k = 0; k < n; ++k) d[k] = (left ? high(src[k]) : low(src[k])) >> by;
        } else {
            for (u32 k = 0; k < n; ++k)
                d[k] = -(rel + static_cast<i32>(k)) > static_cast<i32>(written) ? 0 : (left ? high(src[k]) : low(src[k])) >> by;
        }
        d += n;
        rel += static_cast<i32>(n);
        q += n;
        if (q == frames) q = 0;
    }
    for (unsigned i = 0; i < opxy::block_frames; ++i) {
        const i32 o = at_sample<smear>(t, i);
        const i32 k = static_cast<i32>(i) - (o >> 8) - lo;
        const i32 a = dec[k], b = dec[k - 1];
        out[i] = (((a >> 1) + multiply((b >> 1) - (a >> 1), (o & 255) << 23)) * 2) >> post;
    }
    return true;
}

// One Gray-Scott step of a ring (Q15; F .035, k .062, Du .2, Dv .1), in place.
void ring_step(opxy::i16* u_, opxy::i16* v_, u32 cells) {
    const i32 F = 1147, Fk = 1147 + 2032, Du = 6554, Dv = 3277;
    const i32 first_u = u_[0], first_v = v_[0];
    i32 left_u = u_[cells - 1], left_v = v_[cells - 1];
    for (u32 c = 0; c < cells; ++c) {
        const i32 cu = u_[c], cv = v_[c];
        const i32 ru = c + 1 < cells ? u_[c + 1] : first_u, rv = c + 1 < cells ? v_[c + 1] : first_v;
        const i32 uvv = (((cu * cv) >> 15) * cv) >> 15;
        const i32 nu = cu + ((Du * (left_u + ru - 2 * cu)) >> 15) - uvv + ((F * (32768 - cu)) >> 15);
        const i32 nv = cv + ((Dv * (left_v + rv - 2 * cv)) >> 15) + uvv - ((Fk * cv) >> 15);
        u_[c] = static_cast<opxy::i16>(nu < 0 ? 0 : nu > 32767 ? 32767 : nu);
        v_[c] = static_cast<opxy::i16>(nv < 0 ? 0 : nv > 32767 ? 32767 : nv);
        left_u = cu;
        left_v = cv;
    }
}

// The output stage's passes, each its own function: inlined into process() GCC kept them as branch loops
// (a taken branch, ~4 cycles, every sample); alone they become zero-overhead hardware loops.
// The limiter's peak (its gain this block came from the last one's), gain × keep, the soft clip and level,
// both channels; returns the new peak. Half scale × gain / 8 → ±1 at 2^27, then Q31 for the clip.
__attribute__((noinline)) i32 shape_pass(i32* loop_l, i32* loop_r, i32 peak, i32 g0, i32 g_step, i32 level) {
    for (unsigned i = 0; i < opxy::block_frames; ++i) {
        const i32 yl = loop_l[i], yr = loop_r[i];
        const i32 ml = magnitude(yl), mr = magnitude(yr);
        const i32 m = ml > mr ? ml : mr;
        peak += multiply(m - peak, m > peak ? kAttack : kRelease);
        const i32 g = g0 + g_step * static_cast<i32>(i + 1);
        loop_l[i] = multiply(sat(clamp(multiply(yl, g) >> 3, (1 << 27) - 1) * 16), level);
        loop_r[i] = multiply(sat(clamp(multiply(yr, g) >> 3, (1 << 27) - 1) * 16), level);
    }
    return peak;
}
// One channel: the send plus four times the loop, soft-clipped, into send; returns its peak magnitude.
__attribute__((noinline)) i32 send_pass(i32* send, const i32* loop) {
    i32 most = 0;
    for (unsigned i = 0; i < opxy::block_frames; ++i) {
        const i32 ll = loop[i];
        const i32 x = sat(add(send[i], add(add(ll, ll), add(ll, ll))));
        send[i] = x;
        const i32 a = magnitude(x);
        most = a > most ? a : most;
    }
    return most;
}
// Both channels' mantissas into the line's words.
__attribute__((noinline)) void line_pass(i32* to, const i32* send_l, const i32* send_r, u32 shift_l, u32 shift_r) {
    for (unsigned i = 0; i < opxy::block_frames; ++i)
        to[i] = static_cast<i32>(static_cast<u32>(mantissa(send_l[i], shift_l)) << 16 |
                                 (static_cast<u32>(mantissa(send_r[i], shift_r)) & 0xffffu));
}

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
    // Line frames (whole blocks, so the write head stays block-aligned), then a shift word a block,
    // then the block scratch, then the smear lines.
    const u32 frames = (buffer.count - smear_words - scratch_words) / 65 * 64;
    i32* const shifts = line + frames;
    i32* const smear_l = buffer.words + (buffer.count - smear_words);
    i32* const smear_r = smear_l + smear_words / 2;
    i32* const send_l = smear_l - scratch_words;  // scratch: the stack is small on the device
    i32* const send_r = send_l + opxy::block_frames;
    i32* const loop_l = send_r + opxy::block_frames;
    i32* const loop_r = loop_l + opxy::block_frames;
    i32* const dec = loop_r + opxy::block_frames;
    opxy::i16* const mould_u = reinterpret_cast<opxy::i16*>(dec + kSpan);
    opxy::i16* const mould_v = mould_u + mould_cells;

    const i32 feedback = control(parameters[1]), tone = control(parameters[2]), mould_amount = control(parameters[3]);
    if (!state.primed) {
        for (u32 i = 0; i < smear_words; ++i) smear_l[i] = 0;  // both lines: read only what we wrote
        for (u32 c = 0; c < mould_cells; ++c) { mould_u[c] = 32767; mould_v[c] = 0; }
        for (u32 c = 0; c < 2 * shift_cells; ++c) mould_v[mould_cells + c] = c < shift_cells ? 32767 : 0;  // shift ring: 24 u, then 24 v
        state.smooth_fb = feedback;
        state.smooth_tone = tone;
        state.smooth_mould = mould_amount;
        state.gain = kMaximum;
        state.seed = 1;
        for (u32 c = 0; c < erode_cells; ++c) state.erode_u[c] = 32767;
    }
    state.smooth_fb += (feedback - state.smooth_fb) >> 2;
    state.smooth_tone += (tone - state.smooth_tone) >> 2;
    state.smooth_mould += (mould_amount - state.smooth_mould) >> 2;
    const i32 fb = state.smooth_fb, tn = state.smooth_tone, mould = state.smooth_mould;

    // Time: the division at the tempo (a divide per block), slewed ≤ 16 frames a block
    // for a tape-style throw. Right reads 4/3 as far for a dub offset.
    const u32 bpm = transport.bpm_x10 ? transport.bpm_x10 : kNoTempo;
    const u32 division = opxy::division(parameters[0]);
    const u32 sixteenths = opxy::division_sixteenths[division];
    const i32 longest = static_cast<i32>(((frames - 2) * 3 / 4 - kWarbleRoom) << 8);
    i32 target = static_cast<i32>((sixteenths * kSixteenthAtOneTenthBpm / bpm) << 8);
    target = target < kShortest ? kShortest : target > longest ? longest : target;
    // Hysteresis: tempo that wobbles by a tenth of a BPM must not reach the read offset;
    // a new division or a real tempo change (over 1/128) does.
    if (!state.primed || magnitude(target - state.target) > (state.target >> 7)) state.target = target;
    if (!state.primed) state.time = state.target;
    state.time += clamp(state.target - state.time, 16 << 8);

    // The mould ring: a step every other block (every fourth from 1/4 up, so long echoes cycle slower),
    // now and then a new spot. Each effect's activity is its 8 cells' mean v, smoothed over ~90 ms;
    // its share of the mould, mould × activity (Q15), sets how deep it goes.
    if (++state.mould_tick >= (division >= 6 ? 4u : 2u)) {
        state.mould_tick = 0;
        state.seed = next(state.seed);
        if (static_cast<i32>(state.seed >> 1) < multiply(mould, kMouldSeeds)) {
            state.seed = next(state.seed);
            const u32 c = ((state.seed >> 16) * mould_cells) >> 16, d = c + 1 == mould_cells ? 0 : c + 1;
            mould_v[c] = mould_v[d] = 26214;
            if (mould_u[c] > 13107) mould_u[c] = 13107;
            if (mould_u[d] > 13107) mould_u[d] = 13107;
        }
        ring_step(mould_u, mould_v, mould_cells);
    }
    i32 share[mould_regions];
    for (u32 e = 0; e < mould_regions; ++e) {
        i32 sum = 0;
        for (u32 c = e * 8; c < e * 8 + 8; ++c) sum += mould_v[c];
        const i32 active = (sum >> 3) * 3 > 32767 ? 32767 : (sum >> 3) * 3;
        state.activity[e] = static_cast<opxy::i16>(state.activity[e] + ((active - state.activity[e]) >> 6));
        share[e] = ((mould >> 16) * state.activity[e]) >> 15;
    }
    // Background shifts: a slow 24-cell ring after the mould ring in scratch, 8 cells each for orbit,
    // wear and bloom, stepped every 32 blocks and seeded rarely by its own random. Each region's
    // activity glides every block (~0.4 s), so a shift fades in and out over seconds, never as an event.
    i32 drift[3];
    {
        opxy::i16* const gu = mould_v + mould_cells;
        opxy::i16* const gv = gu + shift_cells;
        if (++state.beat_clock % 32 == 0) {
            state.shift_seed = next(state.shift_seed);
            if (static_cast<i32>(state.shift_seed >> 1) < multiply(mould, 50000000)) {  // ~0.5 seeds a second at Mould 1
                state.shift_seed = next(state.shift_seed);
                const u32 c = ((state.shift_seed >> 16) * shift_cells) >> 16, d = c + 1 == shift_cells ? 0 : c + 1;
                gv[c] = gv[d] = 26214;
                if (gu[c] > 13107) gu[c] = 13107;
                if (gu[d] > 13107) gu[d] = 13107;
            }
            ring_step(gu, gv, shift_cells);
            for (u32 k = 0; k < 3; ++k) {
                i32 sum = 0;
                for (u32 c = k * 8; c < k * 8 + 8; ++c) sum += gv[c];
                state.shift_target[k] = (sum >> 3) * 3 > 32767 ? 32767 : (sum >> 3) * 3;
            }
        }
        for (u32 k = 0; k < 3; ++k) {
            state.shift_activity[k] += (state.shift_target[k] - state.shift_activity[k]) >> 8;
            drift[k] = ((mould >> 16) * state.shift_activity[k]) >> 15;
        }
    }

    // Warble: now and then a new random depth and a random glide toward it; depth × (0.3 + 1.2 × its
    // share), so a little wow is always there.
    state.seed = next(state.seed);
    if (static_cast<i32>(state.seed >> 1) < kWarbleChance + multiply(tn, kWarbleChanceTone)) {
        state.seed = next(state.seed);
        const i32 depth = ((kWarbleDepth + multiply(tn, kWarbleDepthTone)) * (4915 + ((share[e_warble] * 19661) >> 15))) >> 14;
        state.wob_target = multiply(static_cast<i32>(state.seed >> 1), depth);
        state.seed = next(state.seed);
        state.wob_coef = multiply(static_cast<i32>(state.seed >> 1), kWarbleGlide);
    }
    state.wob += multiply(state.wob_target - state.wob, state.wob_coef);
    state.wob_smooth += multiply(state.wob - state.wob_smooth, kWarbleSmooth);

    const i32 end_l = state.time + state.wob_smooth, end_r = end_l + multiply(end_l, kThird);
    if (!state.primed) { state.offset_l = end_l; state.offset_r = end_r; }
    // Each block's whole move (end − offset) is spread exactly over its 64 samples (pass 2): a per-sample
    // step in whole Q8 units rounded slow warble to bursts of a 1/256-frame slope, ~7 cents of jitter.
    state.primed |= 1;

    // Loop coefficients, per block, from Feedback, Tone and each effect's share of the mould.
    const i32 highpass = kHighpass80 + multiply(fb, kHighpass300 - kHighpass80);
    const i32 fb_q30 = multiply(fb, kFeedbackRange);
    // Bloom: the smear's allpasses at 0.6 × its share, on above 20% share, off again below 10%. It follows
    // the slow ring, so the repeats diffuse into a wash for seconds and sharpen again (and the smear costs
    // CPU only then).
    const i32 smear_share = drift[2], smear_depth = 39321;
    const bool smear_was = state.smear != 0, smear_on = smear_share > (smear_was ? 3277 : 6554);
    state.smear = smear_on;
    const i32 kap = smear_on ? smear_share * smear_depth : 0;
    // Resonant low-pass: corner by Tone (17 steps), Q from .71 (no peak) by its share (5 steps, up to 4 at
    // Tone 0, none at Tone 1: a peak up where the echo can't carry it would starve a 105% throw):
    // bilinear. Its 1/peak keeps Feedback the loop gain at the resonance; no floor, so Mould 0 keeps the
    // full band.
    const i32 resonance = multiply(share[e_resonance] << 16, kMaximum - tn) >> 16;
    i32 tone_f = tn;  // the loop low-pass's Tone
    // Wear: the corner sinks by up to 0.3 of Tone's range as its region swells (and the level dips, below).
    tone_f -= multiply(drift[1] << 16, 644245094);
    tone_f = tone_f < 0 ? 0 : tone_f;
    const u32 ti = static_cast<u32>(tone_f >> 27), qi4 = static_cast<u32>(resonance) * 4;
    const u32 qi = (qi4 >> 15) > 3 ? 3 : qi4 >> 15;
    const i32 tf = (tone_f & 0x7ffffff) << 4, qf = static_cast<i32>((qi4 - (qi << 15)) << 16);
    i32 coef[4];
    for (u32 k = 0; k < 4; ++k) {
        const u32 at = ti * 5 + qi, up = (ti + 1) * 5 + qi;
        const i32 lo = kResonant[at][k] + multiply(kResonant[at + 1][k] - kResonant[at][k], qf);
        const i32 hi = kResonant[up][k] + multiply(kResonant[up + 1][k] - kResonant[up][k], qf);
        coef[k] = lo + multiply(hi - lo, tf);
    }
    const i32 a1 = coef[0], a2 = coef[1], a3 = coef[2], peak_inverse = coef[3];
    // Feedback is the loop gain at its peak below 8 kHz (high-pass, resonant low-pass and its 1/peak
    // together): trilinear over tone, feedback and Q.
    const u32 fi4 = static_cast<u32>(fb >> 16) * 4;  // feedback 0..1.05 as 0..4 (Q15)
    const u32 fi = (fi4 >> 15) > 3 ? 3 : fi4 >> 15;
    const i32 ff = static_cast<i32>((fi4 - (fi << 15)) << 16);
    i32 corner[2];
    for (u32 t = 0; t < 2; ++t) {
        const i32* c = kCompensation + (ti + t) * 25 + fi * 5 + qi;
        const i32 low_fb = c[0] + multiply(c[1] - c[0], qf), high_fb = c[5] + multiply(c[6] - c[5], qf);
        corner[t] = low_fb + multiply(high_fb - low_fb, ff);
    }
    const i32 compensation_q29 = corner[0] + multiply(corner[1] - corner[0], tf);
    // Limiter gain toward threshold / peak (a divide per block, only above the threshold), ramped.
    const i32 aim = limiter_gain(state.peak);

    // Pass 1: keep the send input; this block's line words are written at the end.
    for (unsigned i = 0; i < opxy::block_frames; ++i) { send_l[i] = left[i]; send_r[i] = right[i]; }

    // Pass 2: the repeats, which are also the output. Reads stay ≥ 64 frames back, before this block.
    const u32 write = state.write, written = state.written;
    const Taps out_l = {state.offset_l, end_l - state.offset_l}, out_r = {state.offset_r, end_r - state.offset_r};
    if (!taps<true, false>(left, 0, dec, out_l, line, shifts, frames, write, written) ||
        !taps<false, false>(right, 0, dec, out_r, line, shifts, frames, write, written)) {
        u32 now = write;
        for (unsigned i = 0; i < opxy::block_frames; ++i) {
            left[i] = tap<true>(line, shifts, frames, now, written + i, at_sample<false>(out_l, i));
            right[i] = tap<false>(line, shifts, frames, now, written + i, at_sample<false>(out_r, i));
            now = now + 1 == frames ? 0 : now + 1;
        }
    }
    state.offset_l = end_l;
    state.offset_r = end_r;

    // Pass 3: the loop at half scale: [smear] → HP → resonant LP → [orbit] → limiter and erosion → soft clip, back into the line;
    // one stage a pass. The smear comes first (it and the filters are linear, so the order is free):
    // on, the loop reads 1206 frames later, which its allpasses give back; switching on or off
    // crossfades across one block, so the jump in read point never clicks.
    const i32 level_plain = multiply(fb_q30, compensation_q29) * 2;  // Q29, at most ~3.1
    u32 ptr = state.smear_ptr;
    if (smear_on || smear_was) {
        if (!taps<true, true>(loop_l, 1, dec, out_l, line, shifts, frames, write, written) ||
            !taps<false, true>(loop_r, 1, dec, out_r, line, shifts, frames, write, written)) {
            u32 now = write;
            for (unsigned i = 0; i < opxy::block_frames; ++i) {
                loop_l[i] = tap<true>(line, shifts, frames, now, written + i, at_sample<true>(out_l, i)) >> 1;
                loop_r[i] = tap<false>(line, shifts, frames, now, written + i, at_sample<true>(out_r, i)) >> 1;
                now = now + 1 == frames ? 0 : now + 1;
            }
        }
        // Gillet's allpass: acc = x + k·tail; write acc; out = tail − k·acc. A stage at a time over the
        // block: each reads >= 149 samples back and owns its own stretch of the ring, so the order is free
        // (bit-exact with sample by sample). Runs split where a pointer wraps: no masks in the inner loop.
        for (unsigned d = 0; d < 4; ++d) {
            u32 head = (ptr - 1 + kSmearBase[d]) & kSmearMask, at = (head + kSmearLength[d] - 1) & kSmearMask;
            for (unsigned i = 0; i < opxy::block_frames;) {
                const u32 room = (head < at ? head : at) + 1, left_over = opxy::block_frames - i;
                const unsigned n = left_over < room ? left_over : room;
                i32* const hl = smear_l + head; i32* const hr = smear_r + head;
                const i32* const tl_ = smear_l + at; const i32* const tr_ = smear_r + at;
                for (unsigned k = 0; k < n; ++k) {
                    const i32 tl = tl_[-static_cast<i32>(k)], tr = tr_[-static_cast<i32>(k)];
                    const i32 al = add(loop_l[i + k], multiply(tl, kap)), ar = add(loop_r[i + k], multiply(tr, kap));
                    hl[-static_cast<i32>(k)] = al;  // 32-bit: 16-bit storage re-quantised every pass
                    hr[-static_cast<i32>(k)] = ar;
                    loop_l[i + k] = add(tl, -multiply(al, kap));
                    loop_r[i + k] = add(tr, -multiply(ar, kap));
                }
                i += n;
                head = (head - n) & kSmearMask;
                at = (at - n) & kSmearMask;
            }
        }
        ptr = (ptr - opxy::block_frames) & kSmearMask;
        if (smear_on != smear_was) {  // crossfade the plain path in or out across the block
            for (unsigned i = 0; i < opxy::block_frames; ++i) {
                const i32 w = static_cast<i32>(i + 1), in = smear_on ? w : 64 - w;
                loop_l[i] = (loop_l[i] >> 6) * in + ((left[i] >> 1) >> 6) * (64 - in);
                loop_r[i] = (loop_r[i] >> 6) * in + ((right[i] >> 1) >> 6) * (64 - in);
            }
        }
    } else {
        for (unsigned i = 0; i < opxy::block_frames; ++i) { loop_l[i] = left[i] >> 1; loop_r[i] = right[i] >> 1; }
        ptr = (ptr - opxy::block_frames) & kSmearMask;
    }
    state.smear_ptr = ptr;

    // Filters, one channel a pass: the high-pass, then the resonant low-pass (TPT state-variable, as
    // Reaction's). Its input is scaled by 1/peak and halved, so resonance shapes the repeats without
    // adding loop gain or overflowing its integrators.
    i32 hp = state.hp_l, i1 = state.ic1_l, i2 = state.ic2_l;
    for (unsigned i = 0; i < opxy::block_frames; ++i) {
        const i32 x = loop_l[i];
        hp += multiply(x - hp, highpass);
        const i32 v3 = (multiply(x - hp, peak_inverse) >> 1) - i2;
        const i32 v1 = multiply(a1, i1) + multiply(a2, v3);
        const i32 v2 = i2 + multiply(a2, i1) + multiply(a3, v3);
        i1 = 2 * v1 - i1;
        i2 = 2 * v2 - i2;
        loop_l[i] = v2 * 2;
    }
    state.hp_l = hp; state.ic1_l = i1; state.ic2_l = i2;
    hp = state.hp_r; i1 = state.ic1_r; i2 = state.ic2_r;
    for (unsigned i = 0; i < opxy::block_frames; ++i) {
        const i32 x = loop_r[i];
        hp += multiply(x - hp, highpass);
        const i32 v3 = (multiply(x - hp, peak_inverse) >> 1) - i2;
        const i32 v1 = multiply(a1, i1) + multiply(a2, v3);
        const i32 v2 = i2 + multiply(a2, i1) + multiply(a3, v3);
        i1 = 2 * v1 - i1;
        i2 = 2 * v2 - i2;
        loop_r[i] = v2 * 2;
    }
    state.hp_r = hp; state.ic1_r = i1; state.ic2_r = i2;
    // Orbit: each pass turns the loop's stereo pair by up to ±0.6 rad on a 14 s LFO, so repeats wander
    // between the sides (and between the two read times) and drift back. A rotation: no gain. Under
    // 0.002 rad it is skipped, which is most of the time at low Mould.
    state.orbit_phase += 434000;  // 0.07 Hz
    const i32 turn = ((drift[0] * sine(state.orbit_phase)) >> 15) * 39321;  // Q31 rad
    if (magnitude(turn) > 4294967) {
        const i32 turn2 = multiply(turn, turn);
        const i32 c = kMaximum - (turn2 >> 1), s = turn - multiply(multiply(turn2, turn), 357913941);
        for (unsigned i = 0; i < opxy::block_frames; ++i) {
            const i32 l = loop_l[i], r = loop_r[i];
            loop_l[i] = multiply(l, c) - multiply(r, s);
            loop_r[i] = multiply(l, s) + multiply(r, c);
        }
    }

    // Erosion, always on and as deep as Mould from 5% (below that it can't be heard). Its field rests
    // under that (the shared random still advances) and the loop needs no renormalising.
    const i32 erosion = mould > (1638 << 16) ? mould : 0;
    const i32 erosion_q15 = erosion >> 16;
    const bool step = (state.primed ^= 2) & 2;
    i32 renorm_q30 = static_cast<i32>((0x40000000u / 32767u) << 15);  // keep 1: the constant below
    if (erosion) {
        if (step) erode_step(state, erosion);
        // What the eaten stretches lose, the surviving fragments carry back, but only half of it: what
        // the mould eats partly stays eaten, so tails decay (a divide per block).
        i32 mean_u = 0;
        for (u32 c = 0; c < erode_cells; ++c) mean_u += state.erode_u[c];
        mean_u >>= 6;
        const u32 mean_keep = static_cast<u32>(32767 - ((erosion_q15 * (32767 - mean_u)) >> 15));
        renorm_q30 = static_cast<i32>((0x40000000u / mean_keep) << 15);
        renorm_q30 = (1 << 30) + ((renorm_q30 - (1 << 30)) >> 1);
    } else if (step) {
        state.seed = next(state.seed);  // erode_step's draw: never seeds at erosion 0
    }
    // The ring spans one echo period at the current time: one divide a block.
    const u32 period = static_cast<u32>(state.time >> 8);
    const u32 erode_step_q24 = (erode_cells << 24) / (period ? period : 1);
    const i32 level_q28 = multiply(level_plain, renorm_q30);  // erosion's renormalising can take it past 4 (Q29)
    i32 level = (level_q28 > 0x3fffffff ? 0x3fffffff : level_q28) * 2;  // Q29
    level = multiply(level, (32767 - ((drift[1] * 12124) >> 15)) << 16);  // wear: down to -4 dB, worn stretches fade sooner

    // Erosion's keep, 1 − erosion·(1 − u) (Q15), at the block's two ends. A cell spans ~11 frames even at
    // 1/32, and the keep ramps across the block together with the limiter's gain: one multiplier a sample.
    const u32 ring_mask = (erode_cells << 24) - 1;
    const u32 pos0 = state.erode_pos, pos1 = (pos0 + erode_step_q24 * opxy::block_frames) & ring_mask;
    state.erode_pos = pos1;
    i32 keep[2] = {32767, 32767};
    if (erosion_q15) {
        const u32 ends[2] = {pos0, pos1};
        for (u32 k = 0; k < 2; ++k) {
            const u32 cell = ends[k] >> 24;
            const i32 u0 = state.erode_u[cell], u1 = state.erode_u[(cell + 1) & (erode_cells - 1)];
            const i32 u = u0 + (((u1 - u0) * static_cast<i32>((ends[k] >> 9) & 0x7fff)) >> 15);
            keep[k] = 32767 - ((erosion_q15 * (32767 - u)) >> 15);
        }
    }
    const i32 g0 = multiply(state.gain, keep[0] << 16), g1 = multiply(aim, keep[1] << 16);
    const i32 g_step = (g1 - g0) >> 6;
    state.gain = aim;

    // The limiter and the soft clip, then the send sums (helpers above, each a hardware loop).
    state.peak = shape_pass(loop_l, loop_r, state.peak, g0, g_step, level);
    const i32 most_l = send_pass(send_l, loop_l), most_r = send_pass(send_r, loop_r);
    const u32 shift_l = headroom(most_l), shift_r = headroom(most_r);
    shifts[write >> 6] = static_cast<i32>(shift_l << 16 | shift_r);
    line_pass(line + write, send_l, send_r, shift_l, shift_r);
    state.write = write + opxy::block_frames == frames ? 0 : write + opxy::block_frames;
    state.written = written + opxy::block_frames > frames ? frames : written + opxy::block_frames;
    // The dry signal belongs to the stock mixer (no dryParameter: it stays at full).
}
}
