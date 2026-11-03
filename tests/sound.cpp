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
    Run(double fb, double tone, unsigned time = 5) : transport(), state() {
        for (unsigned i = 0; i < 8; ++i) p[i] = 0;
        p[0] = division(time); p[1] = feedback(fb); p[2] = q31(tone); p[3] = 0x7fffffff;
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
    // Later repeats stay on the beat too, smear off (60%) and on (95%).
    const double amounts[2] = {0.6, 0.95};
    for (double fb : amounts) {
        Run loop(fb, 0.0);
        loop.play(kDotted8 * 3 + 4000, [](unsigned n, int c) { return n == 0 && c == 0 ? 0.9 : 0.0; });
        unsigned at = 0; double most = 0;
        for (unsigned i = kDotted8 * 3 - 3000; i < kDotted8 * 3 + 3000; ++i) if (std::fabs(loop.l[i]) > most) { most = std::fabs(loop.l[i]); at = i; }
        std::printf("  timing: third repeat at %u at feedback %.2f (expect %u)\n", at, fb, kDotted8 * 3);
        check(at + 48 >= kDotted8 * 3 && at <= kDotted8 * 3 + 48, "1 timing: a later repeat drifts off the beat");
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
    Run run(0.6, 1.0);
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

// Third repeat's crest factor (peak / rms): the smear spreads a click into a wash.
double crest(double fb) {
    Run run(fb, 1.0);
    run.play(kDotted8 * 4, [](unsigned n, int c) { return n == 0 && c == 0 ? 0.9 : 0.0; });
    const unsigned from = kDotted8 * 3 - 64, n = 4096;
    double peak = 0;
    for (unsigned i = from; i < from + n; ++i) peak = std::fmax(peak, std::fabs(run.l[i]));
    return peak / rms(run.l, from, n);
}

void test_smear() {
    const double loose = crest(0.2), smeared = crest(0.9);
    std::printf("  smear: third-repeat crest %.1f at feedback 0.2, %.1f at 0.9\n", loose, smeared);
    check(smeared < loose, "8 smear does not diffuse");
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
    const double most = 3387 + 30482;  // Q8 frames at tone 1
    std::printf("  warble: %u targets in 20 s, offset %.1f..%.1f frames (bound %.1f)\n", targets,
                lowest / 256.0, highest / 256.0, most / 256);
    check(lowest >= 0 && highest <= most, "9 warble leaves its depth");
    check(targets >= 20, "9 warble does not retrigger");
    check(highest - lowest > 256 * 10, "9 warble does not move");
}

// Second repeat's level: drive past feedback 0.6 is matched by makeup gain.
double second_repeat(double fb) {
    noise_seed = 1;
    Run run(fb, 0.5);
    run.play(kDotted8 * 3, [](unsigned n, int) { return n < 8192 ? noise() : 0.0; });
    return rms(run.l, kDotted8 * 2, 8192) / fb;
}

void test_drive_loudness() {
    const double moderate = second_repeat(0.9), pushed = second_repeat(1.05);
    const double db = 20 * std::log10(pushed / moderate);
    std::printf("  drive: second repeat per unit feedback %.4f at 0.9, %.4f at 1.05 (%.1f dB)\n", moderate,
                pushed, db);
    check(std::fabs(db) <= 3, "10 drive loudness jumps");
}

// Below 100% feedback every tail dies away: drive must not add loop gain.
void test_stable() {
    const double amounts[3] = {0.9, 0.95, 0.98};  // 1.0 is marginal by design: Feedback is the loop gain
    for (unsigned k = 0; k < 3; ++k) {
        noise_seed = 3;
        Run run(amounts[k], 1.0);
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

// Erosion: past feedback 0.6, repeats come back with stretches eaten out; at 0.6 they are whole.
// Measured as the 10th-percentile / median 5 ms level across the third repeat of a long noise burst.
double holes(double fb) {
    noise_seed = 11;
    Run run(fb, 0.5);
    run.play(kDotted8 * 4, [](unsigned n, int) { return n < 14000 ? noise() : 0.0; });
    std::vector<double> slices;
    for (unsigned from = kDotted8 * 3 + 1000; from + 220 < kDotted8 * 3 + 13000; from += 220) slices.push_back(rms(run.l, from, 220));
    std::sort(slices.begin(), slices.end());
    return slices[slices.size() / 10] / slices[slices.size() / 2];
}

void test_erosion() {
    const double whole = holes(0.6), eaten = holes(1.0);
    std::printf("  erosion: third repeat's quiet/median level %.2f at feedback 0.6, %.2f at 1.0\n", whole, eaten);
    check(eaten < whole * 0.7, "13 erosion: no stretches eaten at feedback 1.0");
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
    Run run(0.6, 0.35);
    run.play(kDotted8 * 4, [](unsigned n, int c) { return n == 0 && c == 0 ? 0.9 : 0.0; });
    const double third = compact(run.l, kDotted8 * 3 - 2000, 6000);
    Run pushed(1.0, 0.35);
    pushed.play(kDotted8 * 4, [](unsigned n, int c) { return n == 0 && c == 0 ? 0.9 : 0.0; });
    std::printf("  clean: click's third repeat within 5 ms of its peak: %.0f%% at 60%%, %.0f%% at 100%%\n",
                100 * third, 100 * compact(pushed.l, kDotted8 * 3 - 2000, 6000));
    check(third >= .7, "14 clean: default repeats wash out");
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
    Run loud(0.6, 0.35), quiet(0.6, 0.35);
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
        {"defaults", .6, .35, 5, .5, false, 0x47d5ca20},     {"tone 0", .6, 0, 5, .5, false, 0x0b2d0eee},
        {"tone 1", .6, 1, 5, .5, false, 0x8ac6eb42},        {"feedback 0", 0, .35, 5, .5, false, 0x978707bf},
        {"feedback 0.9", .9, .35, 5, .5, false, 0x4571984c}, {"feedback 1.0", 1, .35, 5, .5, false, 0x658e6bdb},
        {"feedback 1.05", 1.05, .6, 5, .5, false, 0xc2064bff}, {"1/32", .6, .35, 0, .5, false, 0x417393ee},
        {"1/2", .7, .35, 7, .5, false, 0xa70900f8},          {"tempo change", .6, .35, 5, .5, true, 0xc8777ad7},
        {"quiet send", .6, .35, 5, .0005, false, 0x1758a07c},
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
    test_smear();
    test_warble();
    test_drive_loudness();
    test_stable();
    test_jitter();
    test_erosion();
    test_clean();
    test_quiet();
    test_golden();
    if (!failures) std::puts("PASS diffusion sound tests");
    return failures ? 1 : 0;
}
