// Diffusion's sound checks (SPEC section 7), compiled for the host and run by
// python sdk.py test --machine <folder>.
#include "../fx.cpp"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <vector>

namespace {
using diffusion::State;
const double fs = 44100.0, pi = 3.14159265358979323846;
const opxy::u32 kWords = 131072;
opxy::i32 memory[kWords];
int failures = 0;

void check(bool ok, const char* what) {
    if (!ok) { std::printf("FAIL %s\n", what); ++failures; }
}

opxy::i32 q31(double x) { return x >= 1 ? 0x7fffffff : static_cast<opxy::i32>(std::lround(x * 2147483647.0)); }
opxy::i32 division(unsigned index) { return q31((index + 0.5) / 8); }  // 5 = 1/8 dotted, 6 = 1/4
opxy::i32 feedback(double amount) { return q31(amount / 1.05); }

struct Run {
    opxy::i32 p[8];
    opxy::Transport transport;
    State state;
    std::vector<double> l, r;
    Run(double fb, double tone, unsigned time = 5, double mould = 0.35) : transport(), state() {
        for (unsigned i = 0; i < 8; ++i) p[i] = 0;
        p[0] = division(time); p[1] = feedback(fb); p[2] = q31(tone); p[3] = q31(mould);
        transport.bpm_x10 = 1200;
        diffusion::initialize(state);
    }
    // in(frame, channel) gives the send input; renders whole blocks.
    template <class F> void play(unsigned frames, F in, opxy::Buffer buffer) {
        opxy::i32 bl[64], br[64];
        for (unsigned done = 0; done < frames; done += 64) {
            for (unsigned i = 0; i < 64; ++i) {
                const unsigned n = static_cast<unsigned>(l.size()) + i;
                bl[i] = q31(in(n, 0));
                br[i] = q31(in(n, 1));
            }
            diffusion::process(state, buffer, transport, bl, br, p);
            for (unsigned i = 0; i < 64; ++i) {
                l.push_back(bl[i] / 2147483648.0);
                r.push_back(br[i] / 2147483648.0);
            }
        }
    }
    template <class F> void play(unsigned frames, F in) { play(frames, in, opxy::Buffer{memory, kWords}); }
};

double silence(unsigned, int) { return 0; }

opxy::u32 noise_seed = 22222;
double noise() {
    noise_seed = noise_seed * 1664525u + 1013904223u;
    return (static_cast<opxy::i32>(noise_seed) / 2147483648.0) * 0.5;
}

double rms(const std::vector<double>& x, unsigned from, unsigned n) {
    double s = 0;
    for (unsigned i = from; i < from + n; ++i) s += x[i] * x[i];
    return std::sqrt(s / n);
}

double centroid(const std::vector<double>& x, unsigned from, unsigned n) {
    double weighted = 0, total = 0;
    for (double hz = 50; hz < 12000; hz += 50) {
        double re = 0, im = 0;
        for (unsigned i = 0; i < n; ++i) {
            const double a = 2 * pi * hz * i / fs;
            re += x[from + i] * std::cos(a);
            im -= x[from + i] * std::sin(a);
        }
        const double m = std::sqrt(re * re + im * im);
        weighted += m * hz;
        total += m;
    }
    return weighted / total;
}

const unsigned kDotted8 = 16537;  // 12 sixteenths at 120 BPM

void test_timing() {
    Run run(0.0, 0.0);
    run.play(20000, [](unsigned n, int c) { return n == 0 && c == 0 ? 0.5 : 0.0; });
    unsigned first = 0;
    for (unsigned i = 0; i < run.l.size() && !first; ++i)
        if (std::fabs(run.l[i]) > 0.1) first = i;
    std::printf("  timing: first repeat at %u (expect %u)\n", first, kDotted8);
    check(first + 16 >= kDotted8 && first <= kDotted8 + 16, "1 timing");
    // Later repeats stay on the beat too: Mould 0 (plain) and Mould 1 (bloom, resonance, erosion, orbit).
    const double amounts[2] = {0.6, 0.95};
    for (double fb : amounts) {
        const double mould = fb > 0.9 ? 1.0 : 0.0;
        Run loop(fb, 0.0, 5, mould);
        loop.play(kDotted8 * 3 + 4000, [](unsigned n, int c) { return n == 0 && c == 0 ? 0.9 : 0.0; });
        // The repeat's onset (first sample past 30% of its peak): a 2-pole low-pass rounds a click so its
        // peak comes ~1 ms after its start; the peak would read a rounder attack as a late one.
        double most = 0;
        for (unsigned i = kDotted8 * 3 - 3000; i < kDotted8 * 3 + 3000; ++i) most = std::fmax(most, std::fabs(loop.l[i]));
        unsigned at = 0;
        for (unsigned i = kDotted8 * 3 - 3000; i < kDotted8 * 3 + 3000 && !at; ++i) if (std::fabs(loop.l[i]) >= 0.3 * most) at = i;
        // At Mould 1 bloom spreads each repeat over ~±27 ms (its allpasses, delay-compensated: a deep one lets
        // part through early), so there the repeat's energy centre is what must stay on the beat.
        double energy = 0, moment = 0;
        for (unsigned i = kDotted8 * 3 - 3000; i < kDotted8 * 3 + 3000; ++i) { energy += loop.l[i] * loop.l[i]; moment += loop.l[i] * loop.l[i] * i; }
        const double centre = moment / energy;
        std::printf("  timing: third repeat at %u (energy centre %.0f) at feedback %.2f, Mould %.0f (expect %u)\n", at, centre, fb, mould, kDotted8 * 3);
        if (mould > 0) check(std::fabs(centre - kDotted8 * 3) <= 441, "1 timing: a later repeat's body drifts off the beat");
        else check(at + 48 >= kDotted8 * 3 && at <= kDotted8 * 3 + 48, "1 timing: a later repeat drifts off the beat");
    }
}

void test_stale() {
    for (unsigned i = 0; i < kWords; ++i) memory[i] = 0x40004000;
    Run run(0.6, 0.35);
    bool zero = true;
    run.play(16000, silence);
    for (unsigned i = 0; i < run.l.size(); ++i) zero = zero && run.l[i] == 0 && run.r[i] == 0;
    check(zero, "2 stale reads: output before the first repeat");
}

void test_runaway() {
    Run run(1.05, 1.0);
    run.play(44100 * 31, [](unsigned n, int) { return n < 44100 ? noise() : 0.0; });
    double most = 0;
    unsigned longest_flat = 0, flat = 0;
    for (unsigned i = 1; i < run.l.size(); ++i) {
        most = std::fmax(most, std::fmax(std::fabs(run.l[i]), std::fabs(run.r[i])));
        flat = run.l[i] == run.l[i - 1] && std::fabs(run.l[i]) > 0.5 ? flat + 1 : 0;
        if (flat > longest_flat) longest_flat = flat;
    }
    std::printf("  runaway: peak %.3f FS, tail rms %.3f, longest stuck run %u\n", most,
                rms(run.l, run.l.size() - 44100, 44100), longest_flat);
    check(most <= 0.98, "3 runaway exceeds 0.98 FS");
    check(longest_flat < 8, "3 runaway sticks at a high value");
}

void test_decay() {
    Run run(0.6, 0.35);
    run.play(kDotted8 * 5, [](unsigned n, int c) { return n < 256 && c == 0 ? noise() : 0.0; });
    const unsigned w = 4096;
    double level[4], bright[4];
    for (unsigned k = 1; k <= 3; ++k) {
        level[k] = rms(run.l, kDotted8 * k - 256, w);
        bright[k] = centroid(run.l, kDotted8 * k - 256, w);
    }
    std::printf("  decay: rms %.4f %.4f %.4f, centroid %.0f %.0f %.0f Hz\n", level[1], level[2], level[3],
                bright[1], bright[2], bright[3]);
    check(level[2] < level[1] && level[3] < level[2], "4 decay: a repeat is not quieter");
    check(bright[2] < bright[1] && bright[3] < bright[2], "4 decay: a repeat is not darker");
}

void test_outside() {
    Run run(0.6, 0.35);
    run.play(4096, [](unsigned, int) { return 0.5; }, opxy::Buffer{nullptr, 0});
    bool zero = true;
    for (unsigned i = 0; i < run.l.size(); ++i) zero = zero && run.l[i] == 0 && run.r[i] == 0;
    check(zero, "5 outside a send");
}

void test_time_change() {
    Run run(0.6, 1.0, 5, 0.0);  // the delay's own glide; at higher Mould erosion's holes add steps of their own
    const auto sine = [](unsigned n, int) { return n < 44100 ? 0.5 * std::sin(2 * pi * 220 * n / fs) : 0.0; };
    run.play(44100 + kDotted8, sine);
    run.p[0] = division(6);  // 1/8 dotted → 1/4 mid-tail
    run.play(44100 * 3, sine);
    double step = 0;
    for (unsigned i = 1; i < run.l.size(); ++i)
        step = std::fmax(step, std::fmax(std::fabs(run.l[i] - run.l[i - 1]), std::fabs(run.r[i] - run.r[i - 1])));
    std::printf("  time change: largest step %.4f FS\n", step);
    check(step <= 0.25, "6 time change clicks");
}

// The mould cycles: at Mould 1 every effect has its turn within 30 s, and so does each background shift
// (orbit, wear, bloom; bloom runs the smear); at Mould 0 none does (no ring is ever seeded, so only the
// floors play).
struct Turns { unsigned turns[5]; unsigned smear_blocks; };
Turns mould_turns(double mould) {
    Run run(0.6, 0.35, 5, mould);
    Turns t = {{0, 0, 0, 0, 0}, 0};
    for (unsigned block = 0; block < 44100 * 30 / 64; ++block) {
        run.play(64, [](unsigned n, int) { return (n % 22050) < 2205 ? noise() * 0.5 : 0.0; });
        for (unsigned e = 0; e < 2; ++e) t.turns[e] += run.state.activity[e] > 8192;
        for (unsigned e = 0; e < 3; ++e) t.turns[2 + e] += run.state.shift_activity[e] > 8192;
        t.smear_blocks += run.state.smear;
    }
    return t;
}

void test_mould() {
    const Turns wild = mould_turns(1.0), clean = mould_turns(0.0);
    std::printf("  mould: blocks active at Mould 1 (warble resonance; orbit wear bloom) %u %u %u %u %u, smear on %u;"
                " at Mould 0 %u %u %u %u %u\n", wild.turns[0], wild.turns[1], wild.turns[2], wild.turns[3], wild.turns[4],
                wild.smear_blocks, clean.turns[0], clean.turns[1], clean.turns[2], clean.turns[3], clean.turns[4]);
    bool all = wild.smear_blocks > 0, none = clean.smear_blocks == 0;
    for (unsigned e = 0; e < 5; ++e) { all = all && wild.turns[e] > 0; none = none && clean.turns[e] == 0; }
    check(all, "8 mould: an effect never has its turn at Mould 1");
    check(none, "8 mould: effects stir at Mould 0");
}

void test_warble() {
    Run run(0.0, 1.0);
    opxy::i32 lowest = 0x7fffffff, highest = 0;
    unsigned targets = 0;
    opxy::i32 last_target = 0;
    for (unsigned block = 0; block < 44100 * 20 / 64; ++block) {
        run.play(64, silence);
        lowest = run.state.wob < lowest ? run.state.wob : lowest;
        highest = run.state.wob > highest ? run.state.wob : highest;
        if (run.state.wob_target != last_target) { ++targets; last_target = run.state.wob_target; }
    }
    const double most = (3387 + 30482) * 1.5;  // Q8 frames at tone 1, x(0.3 + 1.2 x the warble's share)
    std::printf("  warble: %u targets in 20 s, offset %.1f..%.1f frames (bound %.1f)\n", targets,
                lowest / 256.0, highest / 256.0, most / 256);
    check(lowest >= 0 && highest <= most, "9 warble leaves its depth");
    check(targets >= 20, "9 warble does not retrigger");
    check(highest - lowest > 256 * 10, "9 warble does not move");
}

// The repeats' loudness across Mould: the gain compensation and erosion's renormalising keep wild repeats
// about as loud as clean ones (over 20 s, so the cycling averages out).
double repeats_level(double mould) {
    noise_seed = 1;
    Run run(0.6, 0.5, 5, mould);
    run.play(44100 * 20, [](unsigned n, int) { return (n % 22050) < 4096 ? noise() * 0.5 : 0.0; });
    double sum = 0;
    for (unsigned k = 0; k < 40; ++k) sum += rms(run.l, k * 22050 + 6000, 12000);
    return sum / 40;
}

void test_loudness() {
    const double clean = repeats_level(0.0), wild = repeats_level(1.0);
    const double db = 20 * std::log10(wild / clean);
    std::printf("  loudness: repeats at Mould 1 vs 0: %.1f dB\n", db);
    check(std::fabs(db) <= 4, "10 mould changes the repeats' loudness");
}

// Below 100% feedback every tail dies away: nothing in the mould may add loop gain.
void test_stable() {
    const double amounts[3] = {0.9, 0.95, 0.98};  // 1.0 is marginal by design: Feedback is the loop gain
    for (unsigned k = 0; k < 3; ++k) {
        noise_seed = 3;
        Run run(amounts[k], 1.0, 5, 1.0);  // Mould 1: resonance, bloom and erosion at their wildest
        run.play(44100 * 30, [](unsigned n, int) { return n < 22050 ? noise() : 0.0; });
        const double early = rms(run.l, 44100, 44100), late = rms(run.l, 44100 * 29, 44100);
        std::printf("  stable: feedback %.2f tail %.1f dB after 28 s\n", amounts[k], 20 * std::log10(late / early + 1e-12));
        check(late < early * 0.1, "11 a tail below 100% feedback does not decay");
    }
}
}

// The first repeat's pitch from interpolated upward zero crossings, as cents from 440 Hz.
struct Pitch { double worst, step; };
Pitch pitch_trace(const std::vector<double>& x, unsigned from, unsigned n) {
    std::vector<double> crossings;
    for (unsigned i = from + 1; i < from + n; ++i)
        if (x[i - 1] < 0 && x[i] >= 0) crossings.push_back(i - 1 + x[i - 1] / (x[i - 1] - x[i]));
    Pitch p = {0, 0};
    double previous = 0;
    for (size_t k = 1; k < crossings.size(); ++k) {
        const double cents = 1200 * std::log2(fs / (crossings[k] - crossings[k - 1]) / 440);
        p.worst = std::fmax(p.worst, std::fabs(cents));
        if (k > 1) p.step = std::fmax(p.step, std::fabs(cents - previous));
        previous = cents;
    }
    return p;
}

// Erosion: at Mould 1 some repeats come back with stretches eaten out; at Mould 0 none are. Measured
// per repeat as the 10th-percentile / median 5 ms level across a long noise burst's repeat, and the
// deepest over 20 s of repeats is compared.
double holes(double mould) {
    noise_seed = 11;
    Run run(0.95, 0.5, 5, mould);
    run.play(44100 * 20, [](unsigned n, int) { return n < 14000 ? noise() * 0.5 : 0.0; });  // one burst: fresh input would refill the holes
    double deepest = 1;
    for (unsigned rep = 4; rep < 44100 * 20 / kDotted8 - 1; ++rep) {
        std::vector<double> slices;
        for (unsigned from = kDotted8 * rep + 1000; from + 220 < kDotted8 * rep + 13000; from += 220) slices.push_back(rms(run.l, from, 220));
        std::sort(slices.begin(), slices.end());
        deepest = std::fmin(deepest, slices[slices.size() / 10] / (slices[slices.size() / 2] + 1e-12));
    }
    return deepest;
}

void test_erosion() {
    const double whole = holes(0.0), eaten = holes(1.0);
    std::printf("  erosion: deepest quiet/median level over 20 s %.2f at Mould 0, %.2f at Mould 1\n", whole, eaten);
    check(eaten < whole * 0.7, "13 erosion: no stretches eaten at Mould 1");
}

// Clean repeats: at the defaults (1/8d, 60%, tone 35) a dub echo keeps its attack. A click's third
// repeat keeps >= 70% of its energy within 5 ms of its peak: Tone's darkening rounds it, but nothing
// spreads it into a wash (the smear's allpasses spread it over 10-30 ms; a sine can't show this).
double compact(const std::vector<double>& x, unsigned from, unsigned n) {
    unsigned at = from; double most = 0, total = 0, near = 0;
    for (unsigned i = from; i < from + n; ++i) if (std::fabs(x[i]) > most) { most = std::fabs(x[i]); at = i; }
    for (unsigned i = from; i < from + n; ++i) {
        total += x[i] * x[i];
        if (i + 220 >= at && i <= at + 220) near += x[i] * x[i];
    }
    return near / total;
}

void test_clean() {
    Run run(0.6, 0.35, 5, 0.0);  // Mould 0: clean-ish
    run.play(kDotted8 * 4, [](unsigned n, int c) { return n == 0 && c == 0 ? 0.9 : 0.0; });
    const double third = compact(run.l, kDotted8 * 3 - 2000, 6000);
    Run pushed(1.0, 0.35, 5, 1.0);
    pushed.play(kDotted8 * 4, [](unsigned n, int c) { return n == 0 && c == 0 ? 0.9 : 0.0; });
    std::printf("  clean: click's third repeat within 5 ms of its peak: %.0f%% at Mould 0, %.0f%% at Mould 1, 100%%\n",
                100 * third, 100 * compact(pushed.l, kDotted8 * 3 - 2000, 6000));
    check(third >= .7, "14 clean: Mould 0 repeats wash out");
}

// A quiet send's repeats are the loud send's, scaled: the line keeps its resolution at any level
// (the device's sends sit well below full scale). -30 dBFS against -66 dBFS, both below the soft clip.
void test_quiet() {
    const auto burst = [](double level) {
        return [level](unsigned n, int c) {
            if (n >= 2205) return 0.0;
            const double t = n / fs, env = std::sin(pi * n / 2205.0);
            return level * env * (std::sin(2 * pi * (c ? 330 : 220) * t) + 0.5 * std::sin(2 * pi * 1760 * t));
        };
    };
    Run loud(0.6, 0.35, 5, 0.0), quiet(0.6, 0.35, 5, 0.0);  // Mould 0: the line's precision, not the mould
    loud.play(kDotted8 * 6, burst(0.0316));
    quiet.play(kDotted8 * 6, burst(0.0316 / 64));
    double signal = 0, error = 0;
    for (unsigned i = kDotted8 * 2 - 2000; i < kDotted8 * 6 - 64; ++i)
        for (int c = 0; c < 2; ++c) {
            const double a = c ? loud.r[i] : loud.l[i], b = 64 * (c ? quiet.r[i] : quiet.l[i]);
            signal += a * a;
            error += (a - b) * (a - b);
        }
    const double db = 10 * std::log10(error / signal);
    std::printf("  quiet send: repeats 2-5 at -66 dBFS differ from -30 dBFS (scaled) by %.1f dB\n", db);
    check(db <= -60, "15 quiet: a quiet send's repeats are grainier than a loud one's");
}

// Golden output: the exact samples of fixed scenarios, hashed (FNV-1a over the Q31 words), so a CPU
// refactor that must not change the sound proves it. Regenerate only for a deliberate sound change.
struct Golden { const char* name; double fb, tone; unsigned time; double level; bool tempo; opxy::u32 hash; };
opxy::u32 fnv(const Run& run) {
    opxy::u32 h = 2166136261u;
    for (unsigned i = 0; i < run.l.size(); ++i)
        for (int c = 0; c < 2; ++c) {
            const opxy::u32 w = static_cast<opxy::u32>(static_cast<opxy::i32>(std::llround((c ? run.r[i] : run.l[i]) * 2147483648.0)));
            for (int b = 0; b < 4; ++b) { h ^= (w >> (8 * b)) & 255u; h *= 16777619u; }
        }
    return h;
}
void test_golden() {
    static const Golden cases[] = {
        {"defaults", .6, .35, 5, .5, false, 0x8f2c06d2},     {"tone 0", .6, 0, 5, .5, false, 0x61b0c9ef},
        {"tone 1", .6, 1, 5, .5, false, 0xd434f34e},        {"feedback 0", 0, .35, 5, .5, false, 0x1fd0e0ed},
        {"feedback 0.9", .9, .35, 5, .5, false, 0xce22ddb7}, {"feedback 1.0", 1, .35, 5, .5, false, 0xd74b29ab},
        {"feedback 1.05", 1.05, .6, 5, .5, false, 0xd2bc99f1}, {"1/32", .6, .35, 0, .5, false, 0x595d6ed4},
        {"1/2", .7, .35, 7, .5, false, 0x4042db91},          {"tempo change", .6, .35, 5, .5, true, 0xb3c33176},
        {"quiet send", .6, .35, 5, .0005, false, 0xabfd21f8},
    };
    bool ok = true;
    for (const Golden& g : cases) {
        Run run(g.fb, g.tone, g.time);
        noise_seed = 4242;
        const double level = g.level;
        run.play(44100 * 4, [&](unsigned n, int c) {
            if (g.tempo && n % 64 == 0 && c == 0) run.transport.bpm_x10 = n < 44100 * 2 ? 1200 : 1370;
            const double t = n / fs, gate = (n % 22050) < 2205 && n < 44100 * 3 ? 1.0 : 0.0;
            return level * gate * (std::sin(2 * pi * (c ? 330 : 220) * t) * 0.7 + noise() * 0.3);
        });
        const opxy::u32 h = fnv(run);
        if (h != g.hash) { std::printf("  golden: %s hash 0x%08x, expected 0x%08x\n", g.name, h, g.hash); ok = false; }
    }
    check(ok, "16 golden: the output changed");
}

// A steady tone's repeat holds its pitch: warble moves it gently, tempo wobble not at all.
void test_jitter() {
    const auto sine = [](unsigned n, int) { return 0.5 * std::sin(2 * pi * 440 * n / fs); };
    Run steady(0.0, 0.35);
    steady.play(kDotted8 + 44100 * 3, sine);
    const Pitch a = pitch_trace(steady.l, kDotted8 + 4410, 44100 * 2);
    std::printf("  jitter: warble at tone 0.35 within %.2f cents, largest period-to-period step %.3f cents\n", a.worst, a.step);
    check(a.worst <= 5, "12 jitter: warble deeper than 5 cents");
    check(a.step <= 1, "12 jitter: pitch steps more than 1 cent between periods");

    Run wobble(0.0, 0.0);
    unsigned block = 0;
    wobble.play(kDotted8 + 44100 * 3, [&](unsigned n, int c) {
        if (n % 64 == 0 && c == 0) wobble.transport.bpm_x10 = (block++ & 1) ? 1199 : 1201;
        return sine(n, c);
    });
    const Pitch b = pitch_trace(wobble.l, kDotted8 + 4410, 44100 * 2);
    std::printf("  jitter: tempo wobbling ±0.1 BPM, within %.2f cents\n", b.worst);
    check(b.worst <= 1, "12 jitter: tempo wobble reaches the pitch");
}

int main() {
    test_timing();
    test_stale();
    test_runaway();
    test_decay();
    test_outside();
    test_time_change();
    test_mould();
    test_warble();
    test_loudness();
    test_stable();
    test_jitter();
    test_erosion();
    test_clean();
    test_quiet();
    test_golden();
    if (!failures) std::puts("PASS diffusion sound tests");
    return failures ? 1 : 0;
}
