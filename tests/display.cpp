// Diffusion's send-page checks: every frame valid, the redraw within the 16-dot budget at every
// division and feedback, the carpet moving with nothing playing (the owner's choice), and the
// Feedback caption in real percent (0..105).
#include "../display.cpp"
#include <cstdio>
#include <cstring>

namespace {
using opxy::u32;
int failures = 0;

void check(bool ok, const char* what) {
    if (!ok) { std::printf("FAIL %s\n", what); ++failures; }
}

opxy::i32 q31(double x) { return x >= 1 ? 0x7fffffff : static_cast<opxy::i32>(x * 2147483647.0); }

struct Run { double average; u32 peak; bool valid; char caption[8]; };
Run run(double time, double feedback, double tone, double mould, double seconds) {
    static diffusion::DisplayState state;
    static diffusion::Frame frame, previous;
    std::memset(&state, 0, sizeof state);
    std::memset(&frame, 0, sizeof frame);
    diffusion::display_reset(state);
    opxy::draw::Input in;
    std::memset(&in, 0, sizeof in);
    in.slots[0] = q31(time); in.slots[1] = q31(feedback); in.slots[2] = q31(tone); in.slots[3] = q31(mould);
    for (u32 i = 0; i < 4; ++i) { in.parameters[i] = in.slots[i]; in.shown[i] = static_cast<opxy::u8>(i); }
    in.track = 14;
    in.elapsed = 34;  // 1/30 s, Q10
    Run r = {0, 0, true, {0}};
    u32 total = 0, measured = 0;
    for (u32 n = 0; n < static_cast<u32>(seconds * 30); ++n) {
        previous = frame;
        diffusion::display(state, opxy::EffectScreenInput{in, false, {}, {}, {}}, frame);
        r.valid = r.valid && opxy::draw::valid(frame);
        u32 changed = 0;
        for (u32 i = 0; i < diffusion::Frame::node_count; ++i)
            changed += std::memcmp(&frame.nodes[i], &previous.nodes[i], sizeof frame.nodes[i]) != 0;
        if (n) { total += changed; ++measured; r.peak = changed > r.peak ? changed : r.peak; }
    }
    r.average = double(total) / measured;
    std::memcpy(r.caption, frame.header[1], sizeof r.caption);
    return r;
}
}

// The page's tempo hook: reads a bpm_x10 field when the drawing input has one, else 0 (120 BPM).
struct TempoInput { opxy::u32 bpm_x10; };
void test_tempo_hook() {
    opxy::draw::Input plain;
    std::memset(&plain, 0, sizeof plain);
    const TempoInput with = {1375};
    check(diffusion::screen::input_bpm_x10(with, 0) == 1375, "page: the tempo hook misses a bpm_x10 field");
    check(diffusion::screen::input_bpm_x10(plain, 0) == 0, "page: the tempo hook reads a tempo the SDK does not give");
}

int main() {
    test_tempo_hook();
    const Run dub = run(.6875, .6 / 1.05, .35, 1, 8), fast = run(.0625, 1, 1, .5, 8), slow = run(.9375, .3, 0, 0, 8);
    std::printf("  page: dub avg %.1f peak %u, 1/32 at 105%% avg %.1f peak %u, 1/2 avg %.1f peak %u nodes a frame; captions %s, %s\n",
                dub.average, dub.peak, fast.average, fast.peak, slow.average, slow.peak, dub.caption, fast.caption);
    check(dub.valid && fast.valid && slow.valid, "page: an invalid frame");
    check(dub.peak <= 16 && fast.peak <= 16 && slow.peak <= 16, "page: more than 16 dots redrawn in a frame");
    check(dub.average > 2 && slow.average > 1, "page: the carpet stops moving with nothing playing");
    check(std::strcmp(dub.caption, "60") == 0 && std::strcmp(fast.caption, "105") == 0, "page: feedback caption not in real percent");
    if (!failures) std::puts("PASS diffusion page tests");
    return failures ? 1 : 0;
}
