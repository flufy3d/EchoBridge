// --speech-check (interfaces §6.5, §8.4; phase 3 plan §4.9.3-6): checks of the Pacer and the TtsWorker.
//
//   --speech-check pacer [--hops N] [--ms-per-hop N] [--abort-at-ms N] [--race N]     CPU, synthetic PCM, and
//                        [--inflight N] [--worker-race N]                              the worker on a fake Tts
//   --speech-check fail  [--talker GGUF --mmproj GGUF --voice-json FILE]               CPU (unloaded Tts), or GPU
//   --speech-check cache [--talker GGUF] [--mmproj GGUF] [--voice-json FILE]           GPU
//   --speech-check synth [--talker GGUF] [--mmproj GGUF] [--voice-json FILE] [--text S]... [--out WAV]
//                        [--cancel-after-ms N] [--race N]                                GPU
//   any mode: --raw-dir DIR writes per-frame times / per-iteration numbers as DIR/<check>.json
//
// Every check prints one JSON line {"check", "pass", ...numbers}; the last line is the summary.  Exit 0 if
// every check passed, 1 if one failed, 2 on a usage error, 3 if the watchdog saw a hang (a deadlock).
// The model paths default to Settings{} (expand_user'd); the voice file to <tts_voice_dir>/<id>.voice.json,
// loaded with core load_voice_file (interfaces §2: not voice_codes_for).
//
// The recording sink plays the session: it takes a mutex that stands for Session::mu and accepts a call
// only if, under it, the generation is the current one (the §2.3 envelope) and Pacer::live(gen) holds
// (speech.h PacerSink); abort() and the session-like begin_hop run under that mutex.  abort() does not move
// the generation (as session.cpp's LLM-failure path), so a call refused after an abort was refused by the
// live() check alone, and the gates count accepted calls after the abort (review S1).  A pacer that called
// its sink with Pacer::mu held would deadlock here (the watchdog turns that into rc 3).
//
// The worker checks of `pacer` mode run the real TtsWorker on a CPU stand-in for Tts::synthesize
// (TtsWorker::set_synth_for_test, FakeTts below), so the stop rule and the LRU order are covered without
// a GPU (review S2, S3).

#include "gateway_tool.h"

#include "bench_util.h"
#include "config.h"
#include "speech.h"
#include "tts.h"

#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <random>
#include <set>
#include <string>
#include <thread>
#include <tuple>
#include <vector>

namespace eb {
namespace gwtool {

namespace {

using Clock = std::chrono::steady_clock;
const Clock::time_point g_t0 = Clock::now();

double now_ms() {
    return std::chrono::duration<double, std::milli>(Clock::now() - g_t0).count();
}

void sleep_ms(double ms) {
    if (ms > 0) {
        std::this_thread::sleep_for(std::chrono::microseconds((int64_t) (ms * 1000.0)));
    }
}

double r2(double v) {
    return std::round(v * 100.0) / 100.0;
}

bool g_all_pass = true;
int g_checks = 0;
std::string g_raw_dir;   // --raw-dir: per-frame times and per-iteration numbers, one JSON file per check

void dump_raw(const std::string & name, const Json & j) {
    if (g_raw_dir.empty()) {
        return;
    }
    const std::string path = g_raw_dir + "/" + name + ".json";
    FILE * f = fopen(path.c_str(), "w");
    if (!f) {
        fprintf(stderr, "cannot write %s\n", path.c_str());
        return;
    }
    const std::string s = j.dump();
    fwrite(s.data(), 1, s.size(), f);
    fputc(10, f);   // newline
    fclose(f);
}

Json rel_times(const std::vector<double> & t, double t0) {
    Json a = Json::array();
    for (double x : t) {
        a.push_back(std::round((x - t0) * 1000.0) / 1000.0);
    }
    return a;
}

void report(Json j) {
    g_checks++;
    g_all_pass = g_all_pass && j.value("pass", false);
    printf("%s\n", j.dump().c_str());
    fflush(stdout);
}

const char * hop_name(HopResult r) {
    switch (r) {
        case HopResult::Done: return "Done";
        case HopResult::Aborted: return "Aborted";
        case HopResult::TtsFailed: return "TtsFailed";
        case HopResult::SendFailed: return "SendFailed";
    }
    return "?";
}

// A hang is the failure these checks look for, so it must end the run with a verdict instead of blocking.
class Watchdog {
public:
    Watchdog() : th_([this] { loop(); }) {}
    ~Watchdog() {
        {
            std::lock_guard<std::mutex> lk(mu_);
            quit_ = true;
        }
        cv_.notify_all();
        th_.join();
    }
    void arm(const std::string & label, double seconds) {
        std::lock_guard<std::mutex> lk(mu_);
        label_ = label;
        deadline_ = now_ms() + seconds * 1000.0;
    }
    void disarm() {
        std::lock_guard<std::mutex> lk(mu_);
        deadline_ = 0;
    }

private:
    void loop() {
        std::unique_lock<std::mutex> lk(mu_);
        while (!quit_) {
            cv_.wait_for(lk, std::chrono::milliseconds(20));
            if (deadline_ > 0 && now_ms() > deadline_) {
                Json j = {{"check", "watchdog"}, {"pass", false}, {"hang", label_}};
                printf("%s\n", j.dump().c_str());
                fflush(stdout);
                _exit(3);
            }
        }
    }
    std::mutex mu_;
    std::condition_variable cv_;
    std::string label_;
    double deadline_ = 0;
    bool quit_ = false;
    std::thread th_;
};

Watchdog * g_wd = nullptr;

struct Arm {
    explicit Arm(const std::string & label, double seconds) { g_wd->arm(label, seconds); }
    ~Arm() { g_wd->disarm(); }
};

// ---- the recording sink ----------------------------------------------------------------------------

struct Ev {
    char kind;          // 's' started, 'f' frame, 'd' done
    uint64_t gen;
    double t;           // ms since the tool started
    bool accepted;
    std::vector<uint8_t> data;
};

struct Recorder {
    std::mutex mu;                  // stands for Session::mu
    uint64_t cur_gen = 0;           // the session's generation fence
    Pacer * pacer = nullptr;        // set by make(): the sink re-checks pacer->live(gen) under mu
    int fail_after_frames = -1;     // SendFailed injection: accepted frames (since arming) before a refusal
    int frames_since_arm = 0;
    bool keep_bytes = true;
    std::vector<Ev> evs;

    std::shared_ptr<Pacer> make(int queue_ms = 30000) {
        auto p = std::make_shared<Pacer>(sink(), queue_ms);
        std::lock_guard<std::mutex> lk(mu);
        pacer = p.get();
        return p;
    }

    // the session's send check, under mu (speech.h PacerSink)
    bool pass_locked(uint64_t g) const { return g == cur_gen && pacer && pacer->live(g); }

    PacerSink sink() {
        PacerSink s;
        s.started = [this](uint64_t g) {
            std::lock_guard<std::mutex> lk(mu);
            const bool ok = pass_locked(g);
            evs.push_back(Ev{'s', g, now_ms(), ok, {}});
            return ok;
        };
        s.frame = [this](uint64_t g, const uint8_t * f) {
            std::lock_guard<std::mutex> lk(mu);
            bool ok = pass_locked(g);
            if (ok && fail_after_frames >= 0 && frames_since_arm >= fail_after_frames) {
                ok = false;
            }
            if (ok) {
                frames_since_arm++;
            }
            Ev e{'f', g, now_ms(), ok, {}};
            if (ok && keep_bytes) {
                e.data.assign(f, f + kFrameBytes);
            }
            evs.push_back(std::move(e));
            return ok;
        };
        s.done = [this](uint64_t g) {
            std::lock_guard<std::mutex> lk(mu);
            evs.push_back(Ev{'d', g, now_ms(), pass_locked(g), {}});
        };
        return s;
    }

    // The session's turn start: the fence moves to g, then the hop begins (under Session::mu).
    double begin(Pacer & p, uint64_t g) {
        std::lock_guard<std::mutex> lk(mu);
        cur_gen = g;
        p.begin_hop(g);
        return now_ms();
    }

    // pacer.abort(g) under Session::mu with the generation left as it is (session.cpp's LLM-failure,
    // turn-exception and greeting-failure paths; cancel_active also moves it, which only adds a refusal
    // reason).  The returned time is taken before the lock is released, so every later sink call is
    // stamped after it.
    double abort(Pacer & p, uint64_t g) {
        std::lock_guard<std::mutex> lk(mu);
        p.abort(g);
        return now_ms();
    }

    std::vector<Ev> snapshot() {
        std::lock_guard<std::mutex> lk(mu);
        return evs;
    }

    double first_frame_t(uint64_t g) {
        std::lock_guard<std::mutex> lk(mu);
        for (const auto & e : evs) {
            if (e.gen == g && e.kind == 'f' && e.accepted) {
                return e.t;
            }
        }
        return -1;
    }
};

// What the pacer did for one gen, from the recorded calls (only those stamped after `after`).
struct HopView {
    int calls = 0;                       // every sink call for gen
    int started = 0, frames = 0, done = 0;          // accepted
    int started_rej = 0, frames_rej = 0, done_rej = 0;
    bool started_then_frame0 = false;    // the first call is an accepted started, the next is frame 0
    double started_to_frame0_ms = -1;
    bool done_is_last = true;            // a done (if any) is the last call, after a started
    std::vector<double> t_frames;
    std::vector<uint8_t> bytes;
    double t_done = -1;
};

HopView view(const std::vector<Ev> & evs, uint64_t g, double after = -1e300) {
    HopView v;
    std::vector<const Ev *> mine;
    for (const auto & e : evs) {
        if (e.gen == g && e.t > after) {
            mine.push_back(&e);
        }
    }
    v.calls = (int) mine.size();
    for (size_t i = 0; i < mine.size(); i++) {
        const Ev & e = *mine[i];
        if (e.kind == 's') {
            (e.accepted ? v.started : v.started_rej)++;
        } else if (e.kind == 'f') {
            if (e.accepted) {
                v.frames++;
                v.t_frames.push_back(e.t);
                v.bytes.insert(v.bytes.end(), e.data.begin(), e.data.end());
            } else {
                v.frames_rej++;
            }
        } else {
            (e.accepted ? v.done : v.done_rej)++;
            v.t_done = e.t;
            if (i + 1 != mine.size()) {
                v.done_is_last = false;
            }
        }
    }
    if (mine.size() >= 2 && mine[0]->kind == 's' && mine[0]->accepted && mine[1]->kind == 'f' && mine[1]->accepted) {
        v.started_then_frame0 = true;
        v.started_to_frame0_ms = mine[1]->t - mine[0]->t;
    }
    if (v.done + v.done_rej > 0 && v.started == 0) {
        v.done_is_last = false;   // done without started
    }
    return v;
}

// sink calls the session accepted (what reached the wire)
int accepted(const HopView & v) {
    return v.started + v.frames + v.done;
}

struct Cadence {
    int n = 0;
    double p50 = 0, mean = 0, p95 = 0, max = 0, min = 0;
    double max_ahead = 0;     // max over i<j of (j - i) - (t_j - t_i) / 20 ms: frames sent ahead of real time
    int short_intervals = 0;  // < 10 ms: back-to-back frames (one is allowed after each deadline reset)
};

Cadence cadence(const std::vector<double> & t) {
    Cadence c;
    if (t.size() < 2) {
        return c;
    }
    std::vector<double> iv;
    for (size_t i = 1; i < t.size(); i++) {
        iv.push_back(t[i] - t[i - 1]);
        if (t[i] - t[i - 1] < 10.0) {
            c.short_intervals++;
        }
    }
    c.n = (int) iv.size();
    // bench_util's median/pct from one sorted copy: their by-value copies, inlined here, trip GCC 15's
    // -Wfree-nonheap-object false positive
    std::vector<double> sv(iv);
    std::sort(sv.begin(), sv.end());
    const size_t n = sv.size();
    c.p50 = n % 2 ? sv[n / 2] : 0.5 * (sv[n / 2 - 1] + sv[n / 2]);
    c.p95 = sv[std::min(n - 1, (size_t) std::lround(0.95 * (double) (n - 1)))];
    c.min = sv.front();
    c.max = sv.back();
    double s = 0;
    for (double x : iv) {
        s += x;
    }
    c.mean = s / (double) iv.size();
    // a_i = i - t_i/20; ahead(i, j) = a_j - a_i
    double min_a = 0 - t[0] / 20.0;
    for (size_t j = 1; j < t.size(); j++) {
        const double a = (double) j - t[j] / 20.0;
        c.max_ahead = std::max(c.max_ahead, a - min_a);
        min_a = std::min(min_a, a);
    }
    return c;
}

Json cadence_json(const Cadence & c) {
    return Json{{"intervals", c.n}, {"p50_ms", r2(c.p50)}, {"mean_ms", r2(c.mean)}, {"p95_ms", r2(c.p95)},
                {"min_ms", r2(c.min)}, {"max_ms", r2(c.max)}, {"max_ahead_frames", r2(c.max_ahead)},
                {"short_intervals", c.short_intervals}};
}

// gate: p50 20 ms +-2 and at most one frame ahead (+0.25 for timer jitter).  short_intervals is reported,
// not gated: a wake that is late but inside the interval leaves the next frame on its absolute deadline,
// which shortens one interval without sending anything ahead (pacer.py:83-86 behaves the same).
bool cadence_ok(const Cadence & c, int underruns) {
    (void) underruns;
    return c.n > 0 && std::fabs(c.p50 - 20.0) <= 2.0 && c.max_ahead <= 1.25;
}

std::vector<int16_t> pattern_pcm(size_t n, uint32_t seed) {
    // never 0, so a zero inside the stream can only be padding
    std::vector<int16_t> v(n);
    uint32_t x = seed * 2654435761u + 12345u;
    for (auto & s : v) {
        x = x * 1664525u + 1013904223u;
        s = (int16_t) (1 + (x >> 17) % 30000);
    }
    return v;
}

void append_bytes(std::vector<uint8_t> & out, const std::vector<int16_t> & pcm) {
    const auto * p = reinterpret_cast<const uint8_t *>(pcm.data());
    out.insert(out.end(), p, p + pcm.size() * sizeof(int16_t));
}

// Pushes one chunk the way the worker does with eb::Tts: a prefill, then the 2/4/8/12/25 codec-frame
// ramp (1920 samples per frame, TtsParams::ramp), each emit after `rtf` x its audio duration.
bool emulate_chunk(Pacer & p, uint64_t g, const std::vector<int16_t> & pcm, double prefill_ms, double rtf) {
    static const int ramp[] = {2, 4, 8, 12, 25};
    size_t o = 0;
    int ri = 0;
    sleep_ms(prefill_ms);
    while (o < pcm.size()) {
        const size_t want = (size_t) ramp[std::min(ri, 4)] * 1920;
        ri++;
        const size_t n = std::min(want, pcm.size() - o);
        sleep_ms((double) n / 24.0 * rtf);
        if (!p.push_pcm(g, pcm.data() + o, n)) {
            return false;
        }
        o += n;
    }
    return true;
}

bool wait_until(const std::function<bool()> & pred, double timeout_ms) {
    const double end = now_ms() + timeout_ms;
    while (now_ms() < end) {
        if (pred()) {
            return true;
        }
        sleep_ms(1);
    }
    return pred();
}

// ---- pacer (CPU) -----------------------------------------------------------------------------------

// 3 chunks whose sizes are not multiples of 960 B, pushed in random pieces: frames are cut across chunk
// boundaries and only the hop's last frame is padded.
void pacer_three_chunks() {
    Recorder rec;
    auto pacer = rec.make();
    const uint64_t g = 1;
    const std::vector<size_t> sizes = {3889, 7501, 2223};   // samples: 7778, 15002, 4446 B
    std::vector<std::vector<int16_t>> chunks;
    std::vector<uint8_t> pushed;
    for (size_t i = 0; i < sizes.size(); i++) {
        chunks.push_back(pattern_pcm(sizes[i], (uint32_t) i + 1));
        append_bytes(pushed, chunks.back());
    }
    rec.begin(*pacer, g);
    for (size_t i = 0; i < chunks.size(); i++) {
        pacer->chunk_queued(g);
    }
    std::thread worker([&] {
        std::mt19937 rng(7);
        for (const auto & c : chunks) {
            sleep_ms(25);
            size_t o = 0;
            while (o < c.size()) {
                const size_t n = std::min(c.size() - o, (size_t) (1 + rng() % 1500));
                if (!pacer->push_pcm(g, c.data() + o, n)) {
                    break;
                }
                o += n;
                sleep_ms(2);
            }
            pacer->chunk_done(g, true);
        }
    });
    HopStats hs;
    HopResult r;
    {
        Arm a("pacer_three_chunks finish_hop", 10);
        r = pacer->finish_hop(g, &hs);
    }
    worker.join();
    const HopView v = view(rec.snapshot(), g);
    const size_t want_frames = (pushed.size() + kFrameBytes - 1) / kFrameBytes;
    const size_t pad = want_frames * kFrameBytes - pushed.size();
    std::vector<uint8_t> expect = pushed;
    expect.resize(want_frames * kFrameBytes, 0);
    const bool bytes_ok = v.bytes == expect;
    // where the first zero byte pair appears (must be the padding)
    size_t first_zero = v.bytes.size();
    for (size_t i = 0; i + 1 < v.bytes.size(); i += 2) {
        if (v.bytes[i] == 0 && v.bytes[i + 1] == 0) {
            first_zero = i;
            break;
        }
    }
    const Cadence c = cadence(v.t_frames);
    const bool pass = r == HopResult::Done && (size_t) v.frames == want_frames && hs.frames == (int) want_frames &&
                      bytes_ok && first_zero == pushed.size() && v.started == 1 && v.started_then_frame0 &&
                      v.started_to_frame0_ms < 1.0 && v.done == 1 && v.done_is_last && v.calls == v.frames + 2;
    report({{"check", "pacer_three_chunks"}, {"pass", pass}, {"result", hop_name(r)},
            {"pcm_bytes", pushed.size()}, {"frames", v.frames}, {"want_frames", want_frames},
            {"hop_stats_frames", hs.frames}, {"pad_bytes", pad}, {"first_zero_byte", first_zero},
            {"bytes_identical", bytes_ok}, {"started_then_frame0", v.started_then_frame0},
            {"started_to_frame0_ms", r2(v.started_to_frame0_ms)}, {"done", v.done}, {"done_is_last", v.done_is_last},
            {"done_after_last_frame_ms", r2(v.t_done - (v.t_frames.empty() ? 0 : v.t_frames.back()))},
            {"cadence", cadence_json(c)}, {"underruns", hs.underruns}});
}

// N hops of TTS-like arrivals (prefill 30 ms, ramp, RTF 0.2): cadence, underruns, first frame.
void pacer_cadence(int hops, int ms_per_hop) {
    Recorder rec;
    rec.keep_bytes = false;
    auto pacer = rec.make();
    for (int h = 1; h <= hops; h++) {
        const uint64_t g = (uint64_t) h;
        std::vector<std::vector<int16_t>> chunks;
        size_t total = 0;
        for (int i = 0; i < 3; i++) {
            chunks.push_back(pattern_pcm((size_t) ms_per_hop * 24 / 3 + 37 * (size_t) i, (uint32_t) (h * 10 + i)));
            total += chunks.back().size() * 2;
        }
        rec.begin(*pacer, g);
        for (int i = 0; i < 3; i++) {
            pacer->chunk_queued(g);
        }
        std::thread worker([&] {
            for (const auto & c : chunks) {
                emulate_chunk(*pacer, g, c, 30, 0.2);
                pacer->chunk_done(g, true);
            }
        });
        HopStats hs;
        HopResult r;
        {
            Arm a("pacer_cadence finish_hop", ms_per_hop / 1000.0 + 10);
            r = pacer->finish_hop(g, &hs);
        }
        worker.join();
        const HopView v = view(rec.snapshot(), g);
        const Cadence c = cadence(v.t_frames);
        const size_t want_frames = (total + kFrameBytes - 1) / kFrameBytes;
        const bool pass = r == HopResult::Done && (size_t) v.frames == want_frames && v.started_then_frame0 &&
                          v.done == 1 && v.done_is_last && cadence_ok(c, hs.underruns);
        dump_raw("pacer_cadence_hop" + std::to_string(h), {{"frame_ms_since_first", rel_times(v.t_frames, v.t_frames.empty() ? 0 : v.t_frames[0])}, {"underruns", hs.underruns}});
        report({{"check", "pacer_cadence"}, {"pass", pass}, {"hop", h}, {"result", hop_name(r)},
                {"audio_ms", (double) total / 48.0}, {"frames", v.frames}, {"want_frames", want_frames},
                {"first_frame_ms", r2(hs.first_frame_ms)}, {"underruns", hs.underruns},
                {"cadence", cadence_json(c)}});
    }
}

// abort mid-hop: nothing more for gen (no done), a finish_hop waiter wakes, a later push is refused
void pacer_abort(int abort_at_ms) {
    Recorder rec;
    auto pacer = rec.make();
    const uint64_t g = 1;
    rec.begin(*pacer, g);
    pacer->chunk_queued(g);
    const auto pcm = pattern_pcm(24 * 5000, 99);
    std::atomic<double> t_push_false{-1};
    std::thread pusher([&] {
        if (!emulate_chunk(*pacer, g, pcm, 30, 0.2)) {
            t_push_false = now_ms();
            return;
        }
        pacer->chunk_done(g, true);
    });
    std::atomic<double> t_waiter_ret{-1};
    std::atomic<int> waiter_result{-1};
    std::thread waiter([&] {
        sleep_ms(100);
        waiter_result = (int) pacer->finish_hop(g);
        t_waiter_ret = now_ms();
    });
    wait_until([&] { return rec.first_frame_t(g) >= 0; }, 2000);
    sleep_ms(abort_at_ms);
    const double t_abort = rec.abort(*pacer, g);
    {
        Arm a("pacer_abort joins", 5);
        waiter.join();
        pusher.join();
    }
    const double t0 = now_ms();
    const HopResult r_after = pacer->finish_hop(g);
    const double finish_after_ms = now_ms() - t0;
    const int16_t s[2] = {1, 2};
    const bool push_after = pacer->push_pcm(g, s, 2);
    sleep_ms(60);   // the pacer would have sent ~3 more frames by now
    const auto evs = rec.snapshot();
    const HopView all = view(evs, g);
    const HopView after = view(evs, g, t_abort);
    // one call may already be in flight at the abort (the pacer released Pacer::mu); it must be refused
    const bool pass = (HopResult) waiter_result.load() == HopResult::Aborted && r_after == HopResult::Aborted &&
                      !push_after && accepted(after) == 0 && after.calls <= 1 &&
                      all.done + all.done_rej == 0 && all.frames > 0 && !pacer->tts_failed(g);
    report({{"check", "pacer_abort"}, {"pass", pass}, {"abort_at_ms_after_frame0", abort_at_ms},
            {"frames_before_abort", all.frames}, {"accepted_after_abort", accepted(after)},
            {"calls_after_abort", after.calls}, {"done_calls", all.done + all.done_rej},
            {"waiter_result", hop_name((HopResult) waiter_result.load())},
            {"waiter_wake_ms", r2(t_waiter_ret.load() - t_abort)}, {"finish_after_abort", hop_name(r_after)},
            {"finish_after_abort_ms", r2(finish_after_ms)}, {"push_after_abort", push_after},
            {"pusher_refused_ms_after_abort", r2(t_push_false.load() - t_abort)}});
}

// a push blocked on a full queue returns false at once on abort
void pacer_abort_blocked_push() {
    Recorder rec;
    rec.keep_bytes = false;
    auto pacer = rec.make(100);
    const uint64_t g = 1;
    rec.begin(*pacer, g);
    pacer->chunk_queued(g);
    const auto pcm = pattern_pcm(24 * 2000, 5);
    std::atomic<bool> in_push{false};
    std::atomic<double> t_false{-1};
    std::thread pusher([&] {
        for (size_t o = 0; o < pcm.size(); o += 2400) {
            in_push = true;
            const bool ok = pacer->push_pcm(g, pcm.data() + o, std::min<size_t>(2400, pcm.size() - o));
            in_push = false;
            if (!ok) {
                t_false = now_ms();
                return;
            }
        }
        pacer->chunk_done(g, true);
    });
    sleep_ms(300);
    const bool blocked = in_push.load();
    const double t_abort = rec.abort(*pacer, g);
    {
        Arm a("pacer_abort_blocked_push join", 5);
        pusher.join();
    }
    const double lat = t_false.load() - t_abort;
    const bool pass = blocked && t_false.load() > 0 && lat < 5.0;
    report({{"check", "pacer_abort_blocked_push"}, {"pass", pass}, {"queue_ms", 100}, {"pusher_blocked_at_abort", blocked},
            {"push_returned_false_ms_after_abort", r2(lat)}});
}

// a newer begin_hop ends the older hop (finish_hop -> Aborted, no done, pushes refused); the new hop plays
void pacer_newer_hop() {
    Recorder rec;
    auto pacer = rec.make();
    rec.begin(*pacer, 1);
    pacer->chunk_queued(1);
    const auto pcm1 = pattern_pcm(24 * 4000, 11);
    std::atomic<bool> pusher_refused{false};
    std::thread pusher([&] {
        if (!emulate_chunk(*pacer, 1, pcm1, 30, 0.2)) {
            pusher_refused = true;
            return;
        }
        pacer->chunk_done(1, true);
    });
    wait_until([&] { return rec.first_frame_t(1) >= 0; }, 2000);
    sleep_ms(200);
    const double t_b = rec.begin(*pacer, 2);
    HopResult res1;
    {
        Arm a("pacer_newer_hop finish(1)", 5);
        res1 = pacer->finish_hop(1);
        pusher.join();
    }
    const int16_t s[2] = {1, 2};
    const bool push_old = pacer->push_pcm(1, s, 2);
    const auto pcm2 = pattern_pcm(24 * 1000 + 101, 12);
    std::vector<uint8_t> pushed2;
    append_bytes(pushed2, pcm2);
    pacer->chunk_queued(2);
    const bool push_new = pacer->push_pcm(2, pcm2.data(), pcm2.size());
    pacer->chunk_done(2, true);
    HopResult res2;
    {
        Arm a("pacer_newer_hop finish(2)", 5);
        res2 = pacer->finish_hop(2);
    }
    const auto evs = rec.snapshot();
    const HopView old_all = view(evs, 1);
    const HopView old_after = view(evs, 1, t_b);
    const HopView nv = view(evs, 2);
    std::vector<uint8_t> expect = pushed2;
    expect.resize((pushed2.size() + kFrameBytes - 1) / kFrameBytes * kFrameBytes, 0);
    const bool pass = res1 == HopResult::Aborted && pusher_refused && !push_old && accepted(old_after) == 0 &&
                      old_after.calls <= 1 && old_all.done + old_all.done_rej == 0 && push_new &&
                      res2 == HopResult::Done && nv.bytes == expect && nv.started_then_frame0 && nv.done == 1 &&
                      nv.done_is_last;
    report({{"check", "pacer_newer_hop"}, {"pass", pass}, {"old_result", hop_name(res1)},
            {"old_frames_before", old_all.frames}, {"old_calls_after_begin", old_after.calls},
            {"old_accepted_after_begin", accepted(old_after)},
            {"old_done_calls", old_all.done + old_all.done_rej}, {"old_pusher_refused", pusher_refused.load()},
            {"push_old_after", push_old}, {"new_result", hop_name(res2)}, {"new_frames", nv.frames},
            {"new_bytes_identical", nv.bytes == expect}, {"new_first_frame_ms_after_begin", r2(nv.t_frames.empty() ? -1 : nv.t_frames[0] - t_b)}});
}

// finish_hop's other results, and the edge cases of the hop state
void pacer_results() {
    Recorder rec;
    auto pacer = rec.make();
    // TtsFailed: chunk_done(false) stops gen at once (no done, pushes refused), tts_failed(gen)
    rec.begin(*pacer, 1);
    pacer->chunk_queued(1);
    pacer->chunk_queued(1);
    const auto pcm = pattern_pcm(24 * 600, 21);
    pacer->push_pcm(1, pcm.data(), pcm.size());
    wait_until([&] { return rec.first_frame_t(1) >= 0; }, 1000);
    sleep_ms(50);
    pacer->chunk_done(1, false);
    const double t_fail = now_ms();
    HopResult rf;
    {
        Arm a("pacer_results TtsFailed", 5);
        rf = pacer->finish_hop(1);
    }
    const int16_t s[2] = {1, 2};
    const bool push_failed = pacer->push_pcm(1, s, 2);
    sleep_ms(60);
    auto evs = rec.snapshot();
    const HopView vf = view(evs, 1);
    const HopView vf_after = view(evs, 1, t_fail + 0.001);
    const bool fail_ok = rf == HopResult::TtsFailed && pacer->tts_failed(1) && !pacer->tts_failed(2) && !push_failed &&
                         vf.done + vf.done_rej == 0 && vf_after.calls <= 1 && accepted(vf_after) == 0;
    report({{"check", "pacer_result_tts_failed"}, {"pass", fail_ok}, {"result", hop_name(rf)},
            {"tts_failed_1", pacer->tts_failed(1)}, {"tts_failed_2", pacer->tts_failed(2)},
            {"frames_before", vf.frames}, {"calls_after_failure", vf_after.calls},
            {"accepted_after_failure", accepted(vf_after)}, {"done_calls", vf.done + vf.done_rej},
            {"push_after", push_failed}});

    // SendFailed: the sink refuses frame 5; the hop stops, no done
    {
        std::lock_guard<std::mutex> lk(rec.mu);
        rec.fail_after_frames = 5;
        rec.frames_since_arm = 0;
    }
    rec.begin(*pacer, 2);
    pacer->chunk_queued(2);
    const auto pcm2 = pattern_pcm(24 * 1000, 22);
    pacer->push_pcm(2, pcm2.data(), pcm2.size());
    pacer->chunk_done(2, true);
    HopResult rs;
    {
        Arm a("pacer_results SendFailed", 5);
        rs = pacer->finish_hop(2);
    }
    const bool push_sf = pacer->push_pcm(2, s, 2);
    sleep_ms(60);
    {
        std::lock_guard<std::mutex> lk(rec.mu);
        rec.fail_after_frames = -1;
    }
    evs = rec.snapshot();
    const HopView vs = view(evs, 2);
    const bool sf_ok = rs == HopResult::SendFailed && vs.frames == 5 && vs.frames_rej == 1 && vs.done + vs.done_rej == 0 &&
                       !push_sf;
    report({{"check", "pacer_result_send_failed"}, {"pass", sf_ok}, {"result", hop_name(rs)}, {"frames", vs.frames},
            {"refused", vs.frames_rej}, {"done_calls", vs.done + vs.done_rej}, {"push_after", push_sf}});

    // Done with no PCM at all: no started, no frame, no done
    rec.begin(*pacer, 3);
    pacer->chunk_queued(3);
    pacer->chunk_done(3, true);
    const double t3 = now_ms();
    HopResult rn;
    HopStats hn;
    {
        Arm a("pacer_results no PCM", 5);
        rn = pacer->finish_hop(3, &hn);
    }
    const double no_pcm_ms = now_ms() - t3;
    evs = rec.snapshot();
    const HopView vn = view(evs, 3);
    const bool np_ok = rn == HopResult::Done && vn.calls == 0 && hn.frames == 0;
    report({{"check", "pacer_result_no_pcm"}, {"pass", np_ok}, {"result", hop_name(rn)}, {"calls", vn.calls},
            {"finish_ms", r2(no_pcm_ms)}});

    // a cancel between begin_turn and begin_hop: abort(4) first, then begin_hop(4) -> born aborted
    rec.abort(*pacer, 4);
    rec.begin(*pacer, 4);
    pacer->chunk_queued(4);
    const bool push4 = pacer->push_pcm(4, s, 2);
    HopResult r4;
    {
        Arm a("pacer_results aborted before begin", 5);
        r4 = pacer->finish_hop(4);
    }
    // finish_hop of a gen that never began returns at once (no hang)
    HopResult r99;
    {
        Arm a("pacer_results never begun", 5);
        r99 = pacer->finish_hop(99);
    }
    // begin_hop of an older gen is ignored: hop 4 stays the current one
    rec.begin(*pacer, 3);
    const bool push4b = pacer->push_pcm(4, s, 2);
    evs = rec.snapshot();
    const bool edge_ok = r4 == HopResult::Aborted && !push4 && r99 == HopResult::Aborted && !push4b &&
                         view(evs, 4).calls == 0;
    report({{"check", "pacer_result_edges"}, {"pass", edge_ok}, {"aborted_before_begin", hop_name(r4)},
            {"push_aborted_before_begin", push4}, {"never_begun", hop_name(r99)}, {"push_after_older_begin", push4b}});
}

// the TtsWorker's queue rules without a GPU (unloaded Tts: synthesize() fails at once, "unknown voice")
void worker_queue_rules() {
    Recorder rec;
    auto pacer = rec.make();
    TtsWorker w(std::make_unique<Tts>(), "v0", false);
    auto never = std::make_shared<const std::atomic<bool>>(false);
    // a queued job of an aborted gen is skipped, no chunk_done
    rec.begin(*pacer, 1);
    w.submit(pacer, 1, never, "v0", "第一句。");
    rec.abort(*pacer, 1);
    w.start();
    const bool a_ok = wait_until([&] { return w.stats().cancelled == 1; }, 2000);
    // a job whose *cancel is set is skipped; the worker's safety net ends the hop too
    rec.begin(*pacer, 2);
    auto cancelled = std::make_shared<std::atomic<bool>>(true);
    w.submit(pacer, 2, cancelled, "v0", "第二句。");
    const bool b_ok = wait_until([&] { return w.stats().cancelled == 2; }, 2000);
    HopResult res2;
    {
        Arm a("worker_queue_rules finish(2)", 5);
        res2 = pacer->finish_hop(2);
    }
    // a stale gen (older than the current hop) is skipped
    rec.begin(*pacer, 3);
    w.submit(pacer, 2, never, "v0", "旧的一句。");
    const bool c_ok = wait_until([&] { return w.stats().cancelled == 3; }, 2000);
    // a live job runs; its failure ends the hop TtsFailed and the next queued job of the gen is dropped
    w.submit(pacer, 3, never, "unknown_voice", "第三句。");
    w.submit(pacer, 3, never, "v0", "第四句。");
    HopResult r3;
    {
        Arm a("worker_queue_rules finish(3)", 5);
        r3 = pacer->finish_hop(3);
    }
    const bool d_ok = wait_until([&] { return w.stats().dropped_after_failure == 1; }, 2000);
    const TtsWorker::Stats st = w.stats();
    const bool failed_flags = !pacer->tts_failed(1) && !pacer->tts_failed(2) && pacer->tts_failed(3);
    // after stop(), a submit is failed at once (shutdown)
    w.stop();
    w.stop();   // idempotent
    rec.begin(*pacer, 4);
    w.submit(pacer, 4, never, "v0", "第五句。");
    HopResult r4;
    {
        Arm a("worker_queue_rules finish(4)", 5);
        r4 = pacer->finish_hop(4);
    }
    const auto evs = rec.snapshot();
    const bool pass = a_ok && b_ok && c_ok && d_ok && st.jobs == 5 && st.cancelled == 3 && st.synth_failed == 1 &&
                      st.dropped_after_failure == 1 && st.stopped == 0 && st.synth_ok == 0 && st.pcm_bytes == 0 &&
                      res2 == HopResult::Aborted && r3 == HopResult::TtsFailed && r4 == HopResult::TtsFailed &&
                      failed_flags && evs.empty() &&
                      w.resolve_voice("unknown_voice") == "v0" && !w.usable("v0");
    report({{"check", "worker_queue_rules"}, {"pass", pass}, {"skipped_aborted_gen", a_ok}, {"skipped_cancel", b_ok},
            {"skipped_stale_gen", c_ok}, {"dropped_after_failure", d_ok}, {"hop2_after_cancel", hop_name(res2)},
            {"hop3", hop_name(r3)}, {"hop4_after_stop", hop_name(r4)}, {"tts_failed_only_gen3", failed_flags},
            {"stats", {{"jobs", st.jobs}, {"cancelled", st.cancelled}, {"synth_failed", st.synth_failed},
                       {"dropped_after_failure", st.dropped_after_failure}, {"stopped", st.stopped},
                       {"synth_ok", st.synth_ok}}},
            {"sink_calls", evs.size()}});
}

// review S1: a sink call already in flight when abort(gen) runs under Session::mu.  The fake session's turn
// takes its mutex, waits until the pacer thread has announced a sink call that has not yet got the mutex
// (the frame is popped and Pacer::mu released), then aborts and puts response.done ('D') on its wire
// without moving its generation, as session.cpp's LLM-failure path does.  The fixed session re-checks
// pacer.live(gen) under its mutex (speech.h PacerSink): nothing of gen may follow 'D'.  The control session
// checks only the generation (the sink as written before the fix) and shows the window is real.
struct WireSession {
    std::mutex mu;                    // Session::mu
    uint64_t gen = 0;                 // never moved by the abort
    bool check_live = true;
    Pacer * pacer = nullptr;
    std::atomic<int> announced{0};    // sink calls that are about to take mu
    int completed = 0;                // sink calls that got mu (written under mu)
    std::string wire;                 // s started, f frame, d done, D response.done; under mu

    bool pass_locked(uint64_t g) const { return g == gen && (!check_live || pacer->live(g)); }

    PacerSink sink() {
        PacerSink s;
        s.started = [this](uint64_t g) { return send('s', g); };
        s.frame = [this](uint64_t g, const uint8_t *) { return send('f', g); };
        s.done = [this](uint64_t g) { send('d', g); };
        return s;
    }

    bool send(char kind, uint64_t g) {
        announced.fetch_add(1);
        std::lock_guard<std::mutex> lk(mu);
        completed++;
        if (!pass_locked(g)) {
            return false;
        }
        wire.push_back(kind);
        return true;
    }
};

struct InflightResult {
    int iterations = 0, window_hit = 0, leaked_iterations = 0, calls_after_done = 0;
    std::string sample_wire;
};

// frame0: the call in flight is started (before frame 0); else a frame mid-hop
InflightResult inflight_run(bool check_live, bool frame0, int iterations) {
    InflightResult r;
    const auto pcm = pattern_pcm(24 * 2000, 41);
    for (int it = 0; it < iterations; it++) {
        WireSession ws;
        ws.check_live = check_live;
        auto pacer = std::make_shared<Pacer>(ws.sink());
        {
            std::lock_guard<std::mutex> lk(ws.mu);
            ws.pacer = pacer.get();
            ws.gen = 1;
            pacer->begin_hop(1);
        }
        pacer->chunk_queued(1);
        if (!frame0) {
            pacer->push_pcm(1, pcm.data(), pcm.size());
            const size_t want = 1 + (size_t) (it % 3);   // abort after 1..3 frames went out
            wait_until([&] {
                std::lock_guard<std::mutex> lk(ws.mu);
                return (size_t) std::count(ws.wire.begin(), ws.wire.end(), 'f') >= want;
            }, 2000);
        }
        bool hit = false;
        {
            std::unique_lock<std::mutex> lk(ws.mu);
            if (frame0) {
                pacer->push_pcm(1, pcm.data(), 2400);   // frame 0 pops at once; its started waits for mu
            }
            const double until = now_ms() + 200;
            while (ws.announced.load() <= ws.completed && now_ms() < until) {
                std::this_thread::yield();
            }
            hit = ws.announced.load() > ws.completed;
            pacer->abort(1);
            ws.wire.push_back('D');   // response.done{failed}, same Session::mu section
        }
        // let the call in flight finish, then give the pacer one more interval to start another (a bug)
        wait_until([&] {
            std::lock_guard<std::mutex> lk(ws.mu);
            return ws.announced.load() == ws.completed;
        }, 1000);
        if (check_live) {
            sleep_ms(22);
        }
        pacer->stop();
        std::string w;
        {
            std::lock_guard<std::mutex> lk(ws.mu);
            w = ws.wire;
        }
        const size_t d = w.find('D');
        const int after = d == std::string::npos ? 0 : (int) (w.size() - d - 1);
        r.iterations++;
        r.window_hit += hit ? 1 : 0;
        r.leaked_iterations += after > 0 ? 1 : 0;
        r.calls_after_done += after;
        if (it == 0) {
            r.sample_wire = w;
        }
    }
    return r;
}

void pacer_inflight_abort(int iterations) {
    const int control_iterations = std::max(20, iterations / 4);
    auto rj = [](const InflightResult & r) {
        return Json{{"iterations", r.iterations}, {"call_in_flight_at_abort", r.window_hit},
                    {"iterations_with_audio_after_response_done", r.leaked_iterations},
                    {"audio_events_after_response_done", r.calls_after_done}, {"sample_wire", r.sample_wire}};
    };
    InflightResult fixed_f0, fixed_mid, ctl_f0, ctl_mid;
    {
        Arm a("pacer_inflight_abort", 120);
        fixed_f0 = inflight_run(true, true, iterations);
        fixed_mid = inflight_run(true, false, iterations);
        ctl_f0 = inflight_run(false, true, control_iterations);
        ctl_mid = inflight_run(false, false, control_iterations);
    }
    // the window must have been open in (nearly) every gated iteration, or a 0 would prove nothing
    auto window_ok = [](const InflightResult & r) { return r.window_hit * 10 >= r.iterations * 9; };
    const bool pass = window_ok(fixed_f0) && window_ok(fixed_mid) && fixed_f0.calls_after_done == 0 &&
                      fixed_mid.calls_after_done == 0 && ctl_f0.leaked_iterations > 0 && ctl_mid.leaked_iterations > 0;
    report({{"check", "pacer_inflight_abort"}, {"pass", pass},
            {"fixed_session_started_in_flight", rj(fixed_f0)}, {"fixed_session_frame_in_flight", rj(fixed_mid)},
            {"control_session_started_in_flight", rj(ctl_f0)}, {"control_session_frame_in_flight", rj(ctl_mid)},
            {"note", "D = response.done in the abort's Session::mu section; s/f/d = audio.started/delta/done"}});
}

// abort (or a newer begin_hop) racing a push_pcm blocked on a full queue, many times; a watchdog turns a
// deadlock into rc 3
void pacer_race(int iterations) {
    Recorder rec;
    rec.keep_bytes = false;
    auto pacer = rec.make(40);
    const auto pcm = pattern_pcm(24 * 1000, 31);
    std::mt19937 rng(1234);
    uint64_t gen = 0;
    int in_push_at_abort = 0, aborted = 0, superseded = 0, bad = 0, waiter_used = 0;
    std::vector<double> lat;
    for (int i = 0; i < iterations; i++) {
        const uint64_t g = ++gen;
        rec.begin(*pacer, g);
        pacer->chunk_queued(g);
        std::atomic<bool> in_push{false};
        std::atomic<double> t_false{-1};
        std::thread pusher([&] {
            for (size_t o = 0; o < pcm.size(); o += 2400) {
                in_push = true;
                const bool ok = pacer->push_pcm(g, pcm.data() + o, std::min<size_t>(2400, pcm.size() - o));
                in_push = false;
                if (!ok) {
                    t_false = now_ms();
                    return;
                }
            }
            pacer->chunk_done(g, true);
        });
        std::thread waiter;
        std::atomic<int> waiter_res{-1};
        if (i % 4 == 1) {
            waiter_used++;
            waiter = std::thread([&] { waiter_res = (int) pacer->finish_hop(g); });
        }
        const double delay = (i % 7 == 0) ? 0.0 : (double) (rng() % 60000) / 1000.0;
        sleep_ms(delay);
        const bool was_in_push = in_push.load();
        double t_cut;
        if (i % 3 == 2) {
            t_cut = rec.begin(*pacer, ++gen);   // supersede instead of abort
            superseded++;
        } else {
            t_cut = rec.abort(*pacer, g);
            aborted++;
        }
        HopResult r;
        {
            Arm a("pacer_race iteration " + std::to_string(i), 5);
            pusher.join();
            if (waiter.joinable()) {
                waiter.join();
            }
            r = pacer->finish_hop(g);
        }
        if (was_in_push) {
            in_push_at_abort++;
        }
        if (t_false.load() > 0) {
            lat.push_back(t_false.load() - t_cut);
        }
        if (r != HopResult::Aborted || (waiter_res.load() >= 0 && (HopResult) waiter_res.load() != HopResult::Aborted)) {
            bad++;
        }
    }
    // stop() while a push is blocked and a finish_hop waits
    const uint64_t g = ++gen;
    rec.begin(*pacer, g);
    pacer->chunk_queued(g);
    std::atomic<bool> stop_push_false{false};
    std::thread pusher([&] {
        for (size_t o = 0; o < pcm.size(); o += 2400) {
            if (!pacer->push_pcm(g, pcm.data() + o, std::min<size_t>(2400, pcm.size() - o))) {
                stop_push_false = true;
                return;
            }
        }
    });
    std::atomic<int> waiter_res{-1};
    std::thread waiter([&] { waiter_res = (int) pacer->finish_hop(g); });
    sleep_ms(50);
    {
        Arm a("pacer_race stop()", 5);
        pacer->stop();
        pusher.join();
        waiter.join();
        pacer->stop();
    }
    rec.begin(*pacer, g + 1);
    const int16_t s[2] = {1, 2};
    const bool push_after_stop = pacer->push_pcm(g + 1, s, 2);
    HopResult r_after_stop = pacer->finish_hop(g + 1);
    const bool stop_ok = stop_push_false && (HopResult) waiter_res.load() == HopResult::Aborted && !push_after_stop &&
                         r_after_stop == HopResult::Aborted;
    const bool pass = bad == 0 && stop_ok && iterations >= 200;
    report({{"check", "pacer_race"}, {"pass", pass}, {"iterations", iterations}, {"queue_ms", 40},
            {"aborted", aborted}, {"superseded", superseded}, {"pusher_in_push_at_cut", in_push_at_abort},
            {"finish_waiters", waiter_used}, {"wrong_results", bad},
            {"push_false_after_cut_ms_p50", r2(median(lat))}, {"push_false_after_cut_ms_max", r2(lat.empty() ? 0 : pct(lat, 1.0))},
            {"stop_wakes_push_and_finish", stop_ok}});
}

// ---- GPU ------------------------------------------------------------------------------------------

struct Args {
    std::string mode;
    std::string talker, mmproj, voice_json, out;
    std::vector<std::string> texts;
    int hops = 3, ms_per_hop = 3000, abort_at_ms = 500, race = -1, cancel_after_ms = 300;
    int inflight = 200, worker_race = 300;
    bool gpu_requested = false;
};

const std::vector<std::string> kHopTexts = {
    "今天天气不错，我们可以一起去公园散散步。",
    "看看湖边的柳树，再找个长椅坐下来聊聊天。",
    "如果你累了，就先休息一会儿吧。",
};

const std::vector<std::string> kLongTexts = {
    "如果你累了，就先休息一会儿吧，喝点温水，听听喜欢的歌，等精神好一些我们再继续。",
    "我刚刚想到一个有趣的问题：为什么天空是蓝色的？其实是因为阳光里的蓝光更容易被空气散射。",
    "晚上十一点了，明天还要早起，记得把闹钟定好，手机放远一点，早点睡觉才有精神。",
    "二零二六年十二月十八日，星期五，北京晴，最高气温三度，最低气温零下七度，注意保暖。",
    "今天天气不错，我们可以一起去公园散散步，看看湖边的柳树，再找个长椅坐下来聊聊天。",
};

const std::vector<std::string> kShortTexts = {
    "早上好呀。", "我在这里呢。", "今天有点冷。", "记得多喝水。", "我们出发吧。",
    "这本书很好看。", "晚安，好梦。", "明天见啦。", "你想听歌吗？",
};

const char * kRaceText = "我刚刚想到一个有趣的问题，为什么天空是蓝色的呢？";

struct Gpu {
    std::unique_ptr<TtsWorker> w;
    std::string voice;
};

bool gpu_setup(const Args & a, bool fail_jobs, Gpu & g) {
    TtsParams p;
    p.talker_path = a.talker;
    p.mmproj_path = a.mmproj;
    const double t0 = now_ms();
    auto tts = std::make_unique<Tts>();
    if (!tts->load(p)) {
        report({{"check", "load"}, {"pass", false}, {"error", "Tts::load failed"}});
        return false;
    }
    const double t_loaded = now_ms();
    TtsVoice v;
    if (!load_voice_file(a.voice_json, v) || !tts->add_voice(v)) {
        report({{"check", "load"}, {"pass", false}, {"error", "voice file"}});
        return false;
    }
    g.voice = v.id;
    g.w = std::make_unique<TtsWorker>(std::move(tts), v.id, fail_jobs);
    TtsStats st;
    const double t1 = now_ms();
    const bool pinned = g.w->pin_greeting(v.id, &st);
    const double pin_ms = now_ms() - t1;
    report({{"check", "pin_greeting"}, {"pass", pinned && g.w->usable(v.id)}, {"voice", v.id},
            {"ref_frames", v.ref_codes.size() / (size_t) std::max(1, v.n_codebooks)}, {"load_ms", r2(t_loaded - t0)},
            {"pin_ms", r2(pin_ms)}, {"pin_first_chunk_ms", r2(st.first_chunk_ms)}, {"pin_frames", st.frames},
            {"pin_audio_ms", r2((double) st.samples * 1000.0 / kTtsSampleRate)}, {"eos", st.eos},
            {"fail_session_jobs", fail_jobs}});
    if (!pinned) {
        return false;
    }
    g.w->start();
    return true;
}

// one hop of the given chunks; returns the hop's calls and stats
struct HopRun {
    HopResult result = HopResult::Aborted;
    HopStats hs;
    double t_submit = 0;
    HopView v;
    TtsWorker::Stats before, after;
};

HopRun run_hop(TtsWorker & w, Recorder & rec, const std::shared_ptr<Pacer> & pacer, uint64_t g, const std::string & voice,
               const std::vector<std::string> & chunks, double timeout_s) {
    HopRun h;
    auto never = std::make_shared<const std::atomic<bool>>(false);
    h.before = w.stats();
    rec.begin(*pacer, g);
    h.t_submit = now_ms();
    for (const auto & c : chunks) {
        w.submit(pacer, g, never, voice, c);
    }
    {
        Arm a("finish_hop gen " + std::to_string(g), timeout_s);
        h.result = pacer->finish_hop(g, &h.hs);
    }
    h.after = w.stats();
    h.v = view(rec.snapshot(), g);
    return h;
}

void write_wav_s16(const std::string & path, const std::vector<uint8_t> & bytes) {
    FILE * f = fopen(path.c_str(), "wb");
    if (!f) {
        return;
    }
    const uint32_t data_sz = (uint32_t) bytes.size(), riff_sz = 36 + data_sz, fmt_sz = 16, rate = kTtsSampleRate,
                   byte_rate = rate * 2;
    const uint16_t fmt = 1, ch = 1, align = 2, bits = 16;
    fwrite("RIFF", 1, 4, f);
    fwrite(&riff_sz, 4, 1, f);
    fwrite("WAVE", 1, 4, f);
    fwrite("fmt ", 1, 4, f);
    fwrite(&fmt_sz, 4, 1, f);
    fwrite(&fmt, 2, 1, f);
    fwrite(&ch, 2, 1, f);
    fwrite(&rate, 4, 1, f);
    fwrite(&byte_rate, 4, 1, f);
    fwrite(&align, 2, 1, f);
    fwrite(&bits, 2, 1, f);
    fwrite("data", 1, 4, f);
    fwrite(&data_sz, 4, 1, f);
    fwrite(bytes.data(), 1, bytes.size(), f);
    fclose(f);
}

// the shape gate of a hop that played to the end
Json hop_shape(const HopRun & h, uint64_t pcm_bytes, bool & ok) {
    const uint64_t want_frames = (pcm_bytes + kFrameBytes - 1) / kFrameBytes;
    const uint64_t pad = want_frames * kFrameBytes - pcm_bytes;
    bool pad_zero = h.v.bytes.size() == want_frames * kFrameBytes;
    for (uint64_t i = pcm_bytes; pad_zero && i < h.v.bytes.size(); i++) {
        pad_zero = h.v.bytes[i] == 0;
    }
    const Cadence c = cadence(h.v.t_frames);
    const double first = h.v.t_frames.empty() ? -1 : h.v.t_frames[0] - h.t_submit;
    ok = h.result == HopResult::Done && (uint64_t) h.v.frames == want_frames && h.hs.frames == h.v.frames && pad_zero &&
         h.v.started == 1 && h.v.started_then_frame0 && h.v.started_to_frame0_ms < 1.0 && h.v.done == 1 &&
         h.v.done_is_last && h.v.calls == h.v.frames + 2 && cadence_ok(c, h.hs.underruns);
    return Json{{"result", hop_name(h.result)}, {"pcm_bytes", pcm_bytes}, {"frames", h.v.frames},
                {"want_frames", want_frames}, {"pad_bytes", pad}, {"pad_zero", pad_zero},
                {"started_then_frame0", h.v.started_then_frame0}, {"started_to_frame0_ms", r2(h.v.started_to_frame0_ms)},
                {"done", h.v.done}, {"done_is_last", h.v.done_is_last},
                {"done_after_last_frame_ms", r2(h.v.t_done - (h.v.t_frames.empty() ? 0 : h.v.t_frames.back()))},
                {"first_frame_ms_after_submit", r2(first)}, {"hop_first_frame_ms", r2(h.hs.first_frame_ms)},
                {"underruns", h.hs.underruns}, {"cadence", cadence_json(c)}};
}

// ---- the worker on a CPU stand-in for Tts::synthesize (review S2, S3) ---------------------------------

// Tts::synthesize's contract without a GPU (TtsWorker::set_synth_for_test): 1920-sample codec frames
// flushed on the 2/4/8/12/25 ramp (TtsParams::ramp), *stop polled before every frame, a stopped synthesis
// returns true with stats->cancelled and drops its undecoded frames (tts.cpp).  The PCM depends only on the
// text, so an LRU hit compares byte for byte, and is never 0, so a zero can only be padding.
// park_after(k) parks the next synthesis after its k-th emit, between two frames: a check can then read the
// job's stop flag while nothing on the worker side (on_chunk, push_pcm) can have set it, so a set flag
// was set by the trigger under test.
struct FakeTts {
    std::mutex mu;
    std::condition_variable cv;
    int park_at = -1;                                  // the next synthesis parks after this many emits
    bool parked = false, release = false;
    const std::atomic<bool> * parked_stop = nullptr;   // the parked job's flag (valid while parked)
    double frame_ms = 0.25;                            // compute time per codec frame
    std::atomic<int> calls{0}, stopped{0};
    // p3_tts_runaway: texts whose synthesis ends as if cut by the frame cap (TtsStats::eos false), always or
    // only for their first N calls (under mu)
    std::set<std::string> no_eos_always;
    std::map<std::string, int> no_eos_first;

    static int frames_for(const std::string & text) { return std::clamp((int) text.size() / 4, 2, 400); }

    void park_after(int emits) {
        std::lock_guard<std::mutex> lk(mu);
        park_at = emits;
    }
    bool wait_parked(double ms) {
        std::unique_lock<std::mutex> lk(mu);
        const bool ok = cv.wait_for(lk, std::chrono::microseconds((int64_t) (ms * 1000.0)), [&] { return parked; });
        if (!ok) {
            park_at = -1;
        }
        return ok;
    }
    bool stop_flag() {
        std::lock_guard<std::mutex> lk(mu);
        return parked && parked_stop && parked_stop->load();
    }
    void unpark() {
        std::lock_guard<std::mutex> lk(mu);
        if (parked) {
            release = true;
            cv.notify_all();
        }
    }

    bool synth(const std::string & text, const Tts::ChunkFn & on_chunk, TtsStats * st, const std::atomic<bool> * stop) {
        calls++;
        int park;
        {
            std::lock_guard<std::mutex> lk(mu);
            park = park_at;
            park_at = -1;
        }
        bool cap_cut = false;
        {
            std::lock_guard<std::mutex> lk(mu);
            cap_cut = no_eos_always.count(text) > 0;
            auto it = no_eos_first.find(text);
            if (it != no_eos_first.end() && it->second > 0) {
                it->second--;
                cap_cut = true;
            }
        }
        static const int ramp[] = {2, 4, 8, 12, 25};
        const int total = frames_for(text);
        uint32_t x = (uint32_t) std::hash<std::string>{}(text) | 1u;
        std::vector<float> buf;
        int frames = 0, ri = 0, next_flush = ramp[0], emits = 0;
        bool cancelled = false;
        auto emit = [&] {
            on_chunk(buf.data(), buf.size());
            buf.clear();
            if (++emits == park) {
                std::unique_lock<std::mutex> lk(mu);
                parked = true;
                parked_stop = stop;
                cv.notify_all();
                cv.wait(lk, [&] { return release; });
                parked = false;
                release = false;
                parked_stop = nullptr;
            }
        };
        while (frames < total) {
            if (stop && stop->load()) {
                cancelled = true;
                break;
            }
            sleep_ms(frame_ms);
            for (int i = 0; i < 1920; i++) {
                x = x * 1664525u + 1013904223u;
                const float v = (float) (1 + (x >> 17) % 30000) / 32768.0f;
                buf.push_back(((x >> 9) & 1u) ? v : -v);
            }
            frames++;
            if (frames == next_flush) {
                emit();
                ri++;
                next_flush += ramp[std::min(ri, 4)];
            }
        }
        if (!cancelled && !buf.empty()) {
            emit();   // the flush at EOS
        }
        if (st) {
            st->frames = frames;
            st->cancelled = cancelled;
            st->eos = !cancelled && !cap_cut;
        }
        if (cancelled) {
            stopped++;
        }
        return true;
    }
};

void use_fake(TtsWorker & w, FakeTts & fake) {
    w.set_synth_for_test([&fake](const std::string & text, const std::string &, const Tts::ChunkFn & on_chunk,
                                 TtsStats * st, const std::atomic<bool> * stop) { return fake.synth(text, on_chunk, st, stop); });
}

// The LRU at the 9th entry, in true LRU order rather than insertion order (tts.py:485 move_to_end on a hit,
// 495-498 eviction; review S2: a hit must protect its entry).  Precondition: the LRU holds exactly [a].
// c1..c9 = kShortTexts.  Each pass is one hop; the cache counters are read once its jobs ended, then the hop
// is aborted (its playout is not what is checked).
//   p1 c1..c8              8 synth   the 9th entry evicts a
//   p2 c1                  1 hit     c1 becomes the most recently used
//   p3 c9                  1 synth   evicts the least recently used: c2 (insertion order would evict c1)
//   p4 c1                  1 hit     (insertion order: a miss)
//   p5 c2                  1 synth   (insertion order: a hit); evicts c3
//   p6 c4..c9, c1, c2      8 hits    the 8 survivors
//   p7 a, c3               2 synth   both were evicted
Json lru_order(TtsWorker & w, Recorder & rec, const std::shared_ptr<Pacer> & pacer, const std::string & voice,
               uint64_t & g, const std::string & a, double timeout_s, bool & ok) {
    auto pass_of = [&](const std::vector<std::string> & chunks, uint64_t want_synth, uint64_t want_hits) {
        const TtsWorker::Stats b = w.stats();
        const uint64_t hop = ++g;
        auto never = std::make_shared<const std::atomic<bool>>(false);
        rec.begin(*pacer, hop);
        for (const auto & c : chunks) {
            w.submit(pacer, hop, never, voice, c);
        }
        bool done;
        {
            Arm arm("lru pass", timeout_s + 10);
            done = wait_until([&] {
                const TtsWorker::Stats s = w.stats();
                return s.synth_ok + s.lru_hits + s.synth_failed - b.synth_ok - b.lru_hits - b.synth_failed >= chunks.size();
            }, timeout_s * 1000.0);
        }
        rec.abort(*pacer, hop);
        sleep_ms(5);
        const TtsWorker::Stats s = w.stats();
        const uint64_t ds = s.synth_ok - b.synth_ok, dh = s.lru_hits - b.lru_hits, df = s.synth_failed - b.synth_failed;
        return Json{{"ok", done && ds == want_synth && dh == want_hits && df == 0}, {"synth", ds}, {"hits", dh},
                    {"failed", df}};
    };
    const std::vector<std::string> & c = kShortTexts;   // c[0] = c1 ... c[8] = c9
    Json steps = Json::object();
    steps["p1_c1_c8_fill_evicts_A"] = pass_of({c.begin(), c.begin() + 8}, 8, 0);
    steps["p2_c1_hit"] = pass_of({c[0]}, 0, 1);
    steps["p3_c9_evicts_c2_not_c1"] = pass_of({c[8]}, 1, 0);
    steps["p4_c1_still_hits"] = pass_of({c[0]}, 0, 1);
    steps["p5_c2_misses"] = pass_of({c[1]}, 1, 0);
    steps["p6_survivors_c4_c9_c1_c2_hit"] = pass_of({c[3], c[4], c[5], c[6], c[7], c[8], c[0], c[1]}, 0, 8);
    steps["p7_A_c3_miss"] = pass_of({a, c[2]}, 2, 0);
    ok = true;
    for (const auto & kv : steps.items()) {
        ok = ok && kv.value().value("ok", false);
    }
    return steps;
}

// review S2 on CPU: a synthesized chunk enters the LRU and its hit replays it byte for byte; the pinned
// greeting is served from the pin; then the eviction order (lru_order).
void worker_lru_cpu() {
    FakeTts fake;
    fake.frame_ms = 0;
    TtsWorker w(std::make_unique<Tts>(), "v0", false);
    use_fake(w, fake);
    const bool pinned = w.pin_greeting("v0");
    w.start();
    Recorder rec;
    auto pacer = rec.make();
    uint64_t g = 0;
    const std::string a = kHopTexts[2];
    const HopRun h1 = run_hop(w, rec, pacer, ++g, "v0", {a}, 10);
    const HopRun h2 = run_hop(w, rec, pacer, ++g, "v0", {a}, 10);
    const bool same = !h1.v.bytes.empty() && h1.v.bytes == h2.v.bytes;
    const bool hit_ok = h1.result == HopResult::Done && h2.result == HopResult::Done &&
                        h1.after.synth_ok == h1.before.synth_ok + 1 && h2.after.lru_hits == h2.before.lru_hits + 1 &&
                        h2.after.synth_ok == h2.before.synth_ok && same;
    const int calls_before_pin_hit = fake.calls.load();
    const HopRun hp = run_hop(w, rec, pacer, ++g, "v0", {kGreeting}, 10);
    const bool pin_ok = pinned && w.usable("v0") && hp.result == HopResult::Done &&
                        hp.after.pinned_hits == hp.before.pinned_hits + 1 && fake.calls.load() == calls_before_pin_hit;
    bool order_ok = false;
    const Json steps = lru_order(w, rec, pacer, "v0", g, a, 10, order_ok);
    report({{"check", "worker_lru_cpu"}, {"pass", hit_ok && pin_ok && order_ok}, {"hit_byte_identical", same},
            {"hit_frames", h2.v.frames}, {"pinned_greeting_hit", pin_ok}, {"lru_order", steps}});
    w.stop();
}

// The pin check server.cpp load_tts passes for the runaway case (p3_tts_greeting/VERIFY.md item 3): a rendering
// that hit the frame cap instead of the codec EOS is rejected.
bool pin_eos_rule(const std::vector<int16_t> &, const TtsStats & ts, std::string * why) {
    if (!ts.eos) {
        *why = "no codec EOS (frame cap)";
        return false;
    }
    return true;
}

// p3_tts_runaway on CPU (VERIFY.md items 3-5): a synthesis cut by the frame cap (TtsStats::eos false) is played in
// full but not cached, so the next hop with that text synthesizes again; an EOS synthesis is still cached; a
// greeting pin cut by the cap is synthesized again through the pin check's eos rule with attempts = 3 (2 calls
// when only the first attempt is cut), and the pinned greeting then hits.
void worker_budget_cpu() {
    FakeTts fake;
    fake.frame_ms = 0;
    const std::string a = kHopTexts[2], b = kHopTexts[1];
    fake.no_eos_always.insert(a);
    fake.no_eos_first[kGreeting] = 1;
    TtsWorker w(std::make_unique<Tts>(), "v0", false);
    use_fake(w, fake);
    const int c0 = fake.calls.load();
    TtsStats pst;
    const bool pinned = w.pin_greeting("v0", &pst, pin_eos_rule, 3);
    const int pin_calls = fake.calls.load() - c0;
    w.start();
    Recorder rec;
    auto pacer = rec.make();
    uint64_t g = 0;
    const HopRun h1 = run_hop(w, rec, pacer, ++g, "v0", {a}, 10);
    const HopRun h2 = run_hop(w, rec, pacer, ++g, "v0", {a}, 10);
    const bool nocache_ok = h1.result == HopResult::Done && h2.result == HopResult::Done && !h1.v.bytes.empty() &&
                            h1.v.bytes == h2.v.bytes && h1.after.synth_ok == h1.before.synth_ok + 1 &&
                            h2.after.synth_ok == h2.before.synth_ok + 1 && h2.after.lru_hits == h2.before.lru_hits;
    const HopRun h3 = run_hop(w, rec, pacer, ++g, "v0", {b}, 10);
    const HopRun h4 = run_hop(w, rec, pacer, ++g, "v0", {b}, 10);
    const bool cache_ok = h3.result == HopResult::Done && h4.result == HopResult::Done &&
                          h3.after.synth_ok == h3.before.synth_ok + 1 && h4.after.lru_hits == h4.before.lru_hits + 1 &&
                          h4.after.synth_ok == h4.before.synth_ok;
    const int calls_before_pin_hit = fake.calls.load();
    const HopRun hp = run_hop(w, rec, pacer, ++g, "v0", {kGreeting}, 10);
    const bool pin_ok = pinned && pin_calls == 2 && pst.eos && hp.result == HopResult::Done &&
                        hp.after.pinned_hits == hp.before.pinned_hits + 1 && fake.calls.load() == calls_before_pin_hit;
    report({{"check", "worker_budget_cpu"}, {"pass", nocache_ok && cache_ok && pin_ok},
            {"cap_cut_text_synthesized_twice", nocache_ok}, {"cap_cut_frames", h1.v.frames},
            {"eos_text_cached", cache_ok}, {"pin_calls", pin_calls}, {"pinned_eos", pst.eos},
            {"pinned_greeting_hit", pin_ok}});
    w.stop();
}

// p3_tts_greeting on CPU (VERIFY.md item 2): pin_greeting's check / retry / fallback policy, on a stand-in whose
// attempt i (1-based) gives i x 1000 samples, so the pinned rendering is known by its sample count.  Cases as the
// verifier's pin selftest, with refinement (1): when nothing is accepted, the first rendering that ended on the
// codec EOS is pinned, else the first one.
void worker_pin_check_cpu() {
    struct Plan {
        std::vector<bool> fail, eos;  // per attempt; missing entries: synthesis ok, eos true
    };
    struct Out {
        bool ok = false, usable = false;
        int calls = 0;
        TtsStats st;
    };
    auto run = [](const Plan & plan, const TtsWorker::PinCheck & check, int attempts, bool default_args) {
        Out o;
        TtsWorker w(std::make_unique<Tts>(), "v0", false);
        int calls = 0;
        w.set_synth_for_test([&plan, &calls](const std::string &, const std::string &, const Tts::ChunkFn & on_chunk,
                                             TtsStats * st, const std::atomic<bool> *) {
            const int i = calls++;
            if (i < (int) plan.fail.size() && plan.fail[i]) {
                return false;
            }
            const std::vector<float> pcm(1000 * (size_t) (i + 1), 0.1f);
            on_chunk(pcm.data(), pcm.size());
            if (st) {
                st->samples = (int64_t) pcm.size();
                st->eos = i < (int) plan.eos.size() ? plan.eos[i] : true;
                st->total_ms = 1;
            }
            return true;
        });
        o.ok = default_args ? w.pin_greeting("v0", &o.st) : w.pin_greeting("v0", &o.st, check, attempts);
        o.calls = calls;
        o.usable = w.usable("v0");
        return o;
    };
    auto reject_n = [](int n_rejects) {
        auto seen = std::make_shared<int>(0);
        return TtsWorker::PinCheck([seen, n_rejects](const std::vector<int16_t> &, const TtsStats &, std::string * why) {
            *why = "test reject";
            return ++*seen > n_rejects;
        });
    };
    const TtsWorker::PinCheck accept_all = [](const std::vector<int16_t> &, const TtsStats &, std::string *) {
        return true;
    };
    const TtsWorker::PinCheck eos_then_vad_reject = [](const std::vector<int16_t> & pcm, const TtsStats & ts,
                                                       std::string * why) {
        if (!pin_eos_rule(pcm, ts, why)) {
            return false;
        }
        *why = "2 segments";
        return false;
    };
    Json cases = Json::object();
    bool all = true;
    auto add = [&](const char * name, const Out & o, bool pass) {
        cases[name] = Json{{"pass", pass}, {"ok", o.ok}, {"calls", o.calls}, {"kept_samples", o.st.samples},
                           {"kept_eos", o.st.eos}, {"usable", o.usable}};
        all = all && pass;
    };
    Out o = run({}, {}, 1, true);  // today's call: one synthesis, no check
    add("no_check_default_args", o, o.ok && o.calls == 1 && o.st.samples == 1000 && o.usable);
    o = run({}, reject_n(1), 3, false);
    add("reject_then_accept", o, o.ok && o.calls == 2 && o.st.samples == 2000 && o.usable);
    o = run({}, reject_n(99), 3, false);
    add("reject_all_pins_first", o, o.ok && o.calls == 3 && o.st.samples == 1000 && o.usable);
    o = run({{true}, {}}, accept_all, 3, false);
    add("synth_fail_then_ok", o, o.ok && o.calls == 2 && o.st.samples == 2000 && o.usable);
    o = run({{true, true, true}, {}}, accept_all, 3, false);
    add("all_synth_fail", o, !o.ok && o.calls == 3 && !o.usable);
    o = run({{}, {false, false, true}}, pin_eos_rule, 3, false);
    add("cap_cut_then_eos", o, o.ok && o.calls == 3 && o.st.samples == 3000 && o.st.eos && o.usable);
    o = run({{}, {false, false, false}}, pin_eos_rule, 3, false);
    add("cap_cut_all_pins_first", o, o.ok && o.calls == 3 && o.st.samples == 1000 && !o.st.eos && o.usable);
    o = run({{}, {false, true, true}}, eos_then_vad_reject, 3, false);
    add("cap_cut_then_vad_rejects_prefers_eos", o, o.ok && o.calls == 3 && o.st.samples == 2000 && o.st.eos);
    report({{"check", "worker_pin_check_cpu"}, {"pass", all}, {"cases", cases}});
}

// review S3: each stop-rule trigger against a job that is registered and running (interfaces §6.5: `pacer`
// checks the stop rule on synthetic jobs).  The fake synthesis parks between two frames, the trigger runs,
// and the job's stop flag must already be set while the job is still parked (flag_set_by_trigger).  Then the
// job is released and must end stopped: no synth_ok, no chunk_done (the hop is over: no TtsFailed),
// its queued jobs skipped, no sink call accepted after the trigger, no audio.done.
void worker_stop_rule_cpu() {
    FakeTts fake;
    TtsWorker w(std::make_unique<Tts>(), "v0", false);
    use_fake(w, fake);
    w.start();
    auto never = std::make_shared<const std::atomic<bool>>(false);
    const std::string text(1200, 'x');   // 300 codec frames (24 s of audio): never done before the trigger
    Recorder rec;
    auto pacer = rec.make();
    uint64_t g = 0;
    Json trials = Json::object();
    bool all_ok = true;

    struct Trial {
        std::string name;
        Recorder * rec;
        std::shared_ptr<Pacer> pacer;
        uint64_t gen;
        int queued_behind;                           // more jobs of gen queued behind the running one
        std::shared_ptr<std::atomic<bool>> cancel;   // null: never
        std::function<double()> trigger;             // returns the time after which nothing may be accepted
        HopResult want;
        bool flag_by_trigger;                        // the trigger itself sets the parked job's flag
    };
    auto run = [&](const Trial & t) {
        const TtsWorker::Stats b = w.stats();
        fake.park_after(2);   // after 2 + 4 codec frames: 480 ms of audio pushed and playing
        t.rec->begin(*t.pacer, t.gen);
        std::shared_ptr<const std::atomic<bool>> c = t.cancel ? std::shared_ptr<const std::atomic<bool>>(t.cancel) : never;
        w.submit(t.pacer, t.gen, c, "v0", text + t.name);
        for (int i = 0; i < t.queued_behind; i++) {
            w.submit(t.pacer, t.gen, c, "v0", text + t.name + std::to_string(i));
        }
        const bool parked = fake.wait_parked(2000);
        wait_until([&] { return t.rec->first_frame_t(t.gen) >= 0; }, 1000);
        const bool flag_before = fake.stop_flag();
        double t_cut;
        {
            Arm a("stop rule trigger " + t.name, 5);
            t_cut = t.trigger();
        }
        const bool flag_after = fake.stop_flag();
        fake.unpark();
        bool settled;
        {
            Arm a("stop rule settle " + t.name, 5);
            settled = wait_until([&] {
                const TtsWorker::Stats s = w.stats();
                return s.stopped == b.stopped + 1 && s.cancelled == b.cancelled + (uint64_t) t.queued_behind;
            }, 3000);
        }
        HopResult r;
        {
            Arm a("stop rule finish " + t.name, 5);
            r = t.pacer->finish_hop(t.gen);
        }
        sleep_ms(25);
        const TtsWorker::Stats s = w.stats();
        const auto evs = t.rec->snapshot();
        const HopView all = view(evs, t.gen), after = view(evs, t.gen, t_cut);
        const bool quiet = !t.flag_by_trigger || accepted(after) == 0;
        const bool ok = parked && !flag_before && flag_after == t.flag_by_trigger && settled && r == t.want &&
                        s.synth_ok == b.synth_ok && s.synth_failed == b.synth_failed &&
                        s.dropped_after_failure == b.dropped_after_failure && quiet && all.done + all.done_rej == 0 &&
                        all.frames > 0;
        all_ok = all_ok && ok;
        trials[t.name] = Json{{"ok", ok}, {"parked_mid_synthesis", parked}, {"flag_before_trigger", flag_before},
                              {"flag_set_by_trigger", flag_after}, {"job_stopped", s.stopped - b.stopped},
                              {"queued_skipped", s.cancelled - b.cancelled}, {"hop", hop_name(r)},
                              {"frames_before", all.frames}, {"calls_after_trigger", after.calls},
                              {"accepted_after_trigger", accepted(after)}, {"done_calls", all.done + all.done_rej}};
    };

    {
        const uint64_t gen = ++g;
        run(Trial{"abort", &rec, pacer, gen, 2, nullptr, [&] { return rec.abort(*pacer, gen); }, HopResult::Aborted, true});
    }
    {
        const uint64_t gen = ++g;
        const uint64_t newer = ++g;
        run(Trial{"newer_begin_hop", &rec, pacer, gen, 1, nullptr, [&] { return rec.begin(*pacer, newer); },
                  HopResult::Aborted, true});
    }
    {
        Recorder srec;
        auto sp = srec.make();
        run(Trial{"pacer_stop", &srec, sp, 1, 1, nullptr, [&] { sp->stop(); return now_ms(); }, HopResult::Aborted, true});
    }
    {
        Recorder frec;
        frec.fail_after_frames = 5;   // the 6th frame is refused while the job is parked
        auto fp = frec.make();
        run(Trial{"send_failed", &frec, fp, 1, 1, nullptr, [&] { fp->finish_hop(1); return now_ms(); },
                  HopResult::SendFailed, true});
        fp->stop();
    }
    {
        // *cancel alone is not the stop flag: the job stops at its next on_chunk (speech.h stop rule)
        const uint64_t gen = ++g;
        auto cancel = std::make_shared<std::atomic<bool>>(false);
        run(Trial{"cancel_flag_only", &rec, pacer, gen, 1, cancel, [&] { cancel->store(true); return now_ms(); },
                  HopResult::Aborted, false});
    }
    // TtsWorker::stop() (shutdown): it joins the worker, so it runs on its own thread while the job is parked
    {
        const TtsWorker::Stats b = w.stats();
        const uint64_t gen = ++g;
        fake.park_after(2);
        rec.begin(*pacer, gen);
        w.submit(pacer, gen, never, "v0", text + "worker_stop");
        w.submit(pacer, gen, never, "v0", text + "worker_stop_queued");
        const bool parked = fake.wait_parked(2000);
        const bool flag_before = fake.stop_flag();
        std::thread stopper([&] { w.stop(); });
        const bool flag_after = wait_until([&] { return fake.stop_flag(); }, 1000);
        fake.unpark();
        HopResult r;
        {
            Arm a("stop rule worker stop", 5);
            stopper.join();
            r = pacer->finish_hop(gen);
        }
        const TtsWorker::Stats s = w.stats();
        // shutdown fails the hop (chunk_done(false)) so the session's finish_hop wait ends
        const bool ok = parked && !flag_before && flag_after && r == HopResult::TtsFailed && s.stopped == b.stopped + 1 &&
                        s.synth_ok == b.synth_ok;
        all_ok = all_ok && ok;
        trials["worker_stop"] = Json{{"ok", ok}, {"parked_mid_synthesis", parked}, {"flag_before_trigger", flag_before},
                                     {"flag_set_by_trigger", flag_after}, {"job_stopped", s.stopped - b.stopped},
                                     {"hop", hop_name(r)}};
    }
    report({{"check", "worker_stop_rule_cpu"}, {"pass", all_ok}, {"trials", trials},
            {"note", "push_pcm returning false is exercised by worker_race_cpu; a TtsFailed of another chunk of the "
                     "running job's gen cannot happen with one worker thread"}});
}

// review S3, the CPU side of synth_race_abort_vs_full_queue: abort or a newer begin_hop racing the worker's
// push_pcm on a full queue (40 ms), the real worker on the fake synthesis.  Each iteration ends with a
// barrier hop the worker must serve, so a stuck worker trips the watchdog.
void worker_race_cpu(int iterations) {
    FakeTts fake;
    fake.frame_ms = 0.05;
    TtsWorker w(std::make_unique<Tts>(), "v0", false);
    use_fake(w, fake);
    w.start();
    Recorder rec;
    rec.keep_bytes = false;
    auto pacer = rec.make(40);
    auto never = std::make_shared<const std::atomic<bool>>(false);
    const std::string text(1600, 'r');   // 400 frames (32 s) against a 40 ms queue: the job blocks in push_pcm
    std::mt19937 rng(77);
    uint64_t g = 0;
    int bad = 0, stopped_running = 0, skipped_queued = 0, aborts = 0, supersedes = 0, accepted_after = 0;
    std::vector<double> free_ms;
    for (int i = 0; i < iterations; i++) {
        const uint64_t hop = ++g;
        rec.begin(*pacer, hop);
        const TtsWorker::Stats bi = w.stats();
        w.submit(pacer, hop, never, "v0", text);
        sleep_ms((i % 5 == 0) ? 0.0 : (double) (rng() % 20000) / 1000.0);
        double t_cut;
        if (i % 3 == 2) {
            t_cut = rec.begin(*pacer, ++g);
            supersedes++;
        } else {
            t_cut = rec.abort(*pacer, hop);
            aborts++;
        }
        HopResult r, rb;
        {
            Arm a("worker_race_cpu iteration " + std::to_string(i), 5);
            r = pacer->finish_hop(hop);
            const uint64_t barrier = ++g;
            rec.begin(*pacer, barrier);
            w.submit(pacer, barrier, never, "v0", "");
            rb = pacer->finish_hop(barrier);
        }
        free_ms.push_back(now_ms() - t_cut);
        const TtsWorker::Stats si = w.stats();
        const bool ran = si.stopped == bi.stopped + 1, skipped = si.cancelled == bi.cancelled + 1;
        stopped_running += ran ? 1 : 0;
        skipped_queued += skipped ? 1 : 0;
        const int acc = accepted(view(rec.snapshot(), hop, t_cut));
        accepted_after += acc;
        if (r != HopResult::Aborted || rb != HopResult::Done || si.synth_ok != bi.synth_ok || ran == skipped || acc != 0) {
            bad++;
        }
    }
    report({{"check", "worker_race_cpu"}, {"pass", bad == 0 && iterations >= 200}, {"iterations", iterations},
            {"queue_ms", 40}, {"aborts", aborts}, {"supersedes", supersedes}, {"stopped_running", stopped_running},
            {"skipped_queued", skipped_queued}, {"wrong_results", bad}, {"accepted_after_cut", accepted_after},
            {"cut_to_worker_free_ms_p50", r2(median(free_ms))},
            {"cut_to_worker_free_ms_max", r2(free_ms.empty() ? 0 : pct(free_ms, 1.0))}});
    w.stop();
}

int run_cache(const Args & a) {
    Gpu gpu;
    if (!gpu_setup(a, false, gpu)) {
        return 1;
    }
    TtsWorker & w = *gpu.w;
    Recorder rec;
    auto pacer = rec.make();
    uint64_t g = 0;

    // the greeting is a pinned hit: pushed at once, no synthesis
    {
        HopRun h = run_hop(w, rec, pacer, ++g, gpu.voice, {kGreeting}, 30);
        dump_raw("cache_pinned_frames", {{"frame_ms_since_submit", rel_times(h.v.t_frames, h.t_submit)}, {"underruns", h.hs.underruns}});
        bool shape_ok = false;
        Json j = hop_shape(h, h.after.pcm_bytes - h.before.pcm_bytes, shape_ok);
        const double first = h.v.t_frames.empty() ? 1e9 : h.v.t_frames[0] - h.t_submit;
        const bool pass = shape_ok && first < 5.0 && h.after.pinned_hits == h.before.pinned_hits + 1 &&
                          h.after.synth_ok == h.before.synth_ok;
        j["check"] = "cache_pinned_greeting";
        j["pass"] = pass;
        j["pinned_hits"] = h.after.pinned_hits;
        report(j);
    }
    // the same voice under an unknown id resolves to the default and still hits the pin (tts.py:372-379)
    {
        HopRun h = run_hop(w, rec, pacer, ++g, "no_such_voice", {kGreeting}, 30);
        const double first = h.v.t_frames.empty() ? 1e9 : h.v.t_frames[0] - h.t_submit;
        const bool pass = h.result == HopResult::Done && first < 5.0 &&
                          h.after.pinned_hits == h.before.pinned_hits + 1 && h.after.synth_ok == h.before.synth_ok;
        report({{"check", "cache_unknown_voice_falls_back"}, {"pass", pass}, {"result", hop_name(h.result)},
                {"first_frame_ms_after_submit", r2(first)}, {"resolved", w.resolve_voice("no_such_voice")}});
    }
    // a synthesized chunk enters the LRU; the second identical chunk is a hit with byte-identical PCM
    const std::string chunk_a = kHopTexts[0];
    HopRun h1 = run_hop(w, rec, pacer, ++g, gpu.voice, {chunk_a}, 60);
    HopRun h2 = run_hop(w, rec, pacer, ++g, gpu.voice, {chunk_a}, 60);
    {
        const double first1 = h1.v.t_frames.empty() ? -1 : h1.v.t_frames[0] - h1.t_submit;
        const double first2 = h2.v.t_frames.empty() ? 1e9 : h2.v.t_frames[0] - h2.t_submit;
        const bool same = !h1.v.bytes.empty() && h1.v.bytes == h2.v.bytes;
        const bool pass = h1.result == HopResult::Done && h2.result == HopResult::Done &&
                          h1.after.synth_ok == h1.before.synth_ok + 1 && h2.after.lru_hits == h2.before.lru_hits + 1 &&
                          h2.after.synth_ok == h2.before.synth_ok && first2 < 5.0 && same;
        report({{"check", "cache_lru_hit"}, {"pass", pass}, {"synth_first_frame_ms_after_submit", r2(first1)},
                {"synth_first_chunk_ms", r2(h1.after.last_first_chunk_ms)},
                {"hit_first_frame_ms_after_submit", r2(first2)}, {"frames", h2.v.frames}, {"byte_identical", same}});
    }
    // eviction at the 9th entry, in true LRU order (the LRU holds exactly [A] here)
    {
        bool ev_ok = false;
        const Json steps = lru_order(w, rec, pacer, gpu.voice, g, chunk_a, 110, ev_ok);
        report({{"check", "cache_lru_eviction"}, {"pass", ev_ok}, {"steps", steps}});
    }
    const TtsWorker::Stats st = w.stats();
    report({{"check", "cache_stats"}, {"pass", st.synth_failed == 0},
            {"stats", {{"jobs", st.jobs}, {"pinned_hits", st.pinned_hits}, {"lru_hits", st.lru_hits},
                       {"synth_ok", st.synth_ok}, {"synth_failed", st.synth_failed}, {"cancelled", st.cancelled},
                       {"stopped", st.stopped}, {"pcm_bytes", st.pcm_bytes}}}});
    pacer->stop();
    gpu.w->stop();
    return 0;
}

int run_synth(const Args & a) {
    Gpu gpu;
    if (!gpu_setup(a, false, gpu)) {
        return 1;
    }
    TtsWorker & w = *gpu.w;
    Recorder rec;
    auto pacer = rec.make();
    auto never = std::make_shared<const std::atomic<bool>>(false);
    uint64_t g = 0;
    const std::vector<std::string> chunks = a.texts.empty() ? kHopTexts : a.texts;

    // a 3-chunk hop, synthesized: shape and cadence
    HopRun h1 = run_hop(w, rec, pacer, ++g, gpu.voice, chunks, 120);
    {
        bool ok = false;
        const uint64_t bytes = h1.after.pcm_bytes - h1.before.pcm_bytes;
        Json j = hop_shape(h1, bytes, ok);
        dump_raw("synth_hop_frames", {{"frame_ms_since_submit", rel_times(h1.v.t_frames, h1.t_submit)}, {"underruns", h1.hs.underruns}});
        j["check"] = "synth_hop";
        j["pass"] = ok && h1.after.synth_ok == h1.before.synth_ok + chunks.size();
        j["chunks"] = chunks.size();
        j["synth_first_chunk_ms_last_job"] = r2(h1.after.last_first_chunk_ms);
        report(j);
        if (!a.out.empty()) {
            write_wav_s16(a.out, h1.v.bytes);
        }
    }
    // the same chunks again: LRU hits, byte-identical, first frame at once
    {
        HopRun h2 = run_hop(w, rec, pacer, ++g, gpu.voice, chunks, 120);
        const double first = h2.v.t_frames.empty() ? 1e9 : h2.v.t_frames[0] - h2.t_submit;
        bool ok = false;
        Json j = hop_shape(h2, h2.after.pcm_bytes - h2.before.pcm_bytes, ok);
        const bool same = !h1.v.bytes.empty() && h1.v.bytes == h2.v.bytes;
        dump_raw("synth_hop_replay_frames", {{"frame_ms_since_submit", rel_times(h2.v.t_frames, h2.t_submit)}, {"underruns", h2.hs.underruns}});
        j["check"] = "synth_hop_replay_lru";
        j["pass"] = ok && same && first < 5.0 && h2.after.lru_hits == h2.before.lru_hits + chunks.size() &&
                    h2.after.synth_ok == h2.before.synth_ok;
        j["byte_identical"] = same;
        report(j);
    }
    // abort mid-hop: the running synthesis stops within a frame, queued chunks of gen are skipped, no done
    {
        const uint64_t hop = ++g;
        const TtsWorker::Stats b = w.stats();
        rec.begin(*pacer, hop);
        for (int i = 0; i < 3; i++) {
            w.submit(pacer, hop, never, gpu.voice, kLongTexts[(size_t) i]);
        }
        wait_until([&] { return rec.first_frame_t(hop) >= 0; }, 10000);
        sleep_ms(a.cancel_after_ms);
        const TtsWorker::Stats mid = w.stats();
        const double t_abort = rec.abort(*pacer, hop);
        HopResult r;
        double finish_ms;
        {
            Arm arm("synth abort finish", 5);
            const double t0 = now_ms();
            r = pacer->finish_hop(hop);
            finish_ms = now_ms() - t0;
        }
        const bool settled = wait_until([&] {
            const TtsWorker::Stats s = w.stats();
            return s.stopped == b.stopped + 1 && s.cancelled == b.cancelled + 2;
        }, 5000);
        sleep_ms(100);
        const TtsWorker::Stats s = w.stats();
        const auto evs = rec.snapshot();
        const HopView all = view(evs, hop);
        const HopView after = view(evs, hop, t_abort);
        const bool pass = settled && r == HopResult::Aborted && mid.synth_ok == b.synth_ok && s.synth_ok == b.synth_ok &&
                          accepted(after) == 0 && after.calls <= 1 && all.done + all.done_rej == 0 &&
                          all.frames > 0 && s.last_stop_ms < 100.0;
        report({{"check", "synth_abort_mid_hop"}, {"pass", pass}, {"abort_ms_after_frame0", a.cancel_after_ms},
                {"chunk1_still_running_at_abort", mid.synth_ok == b.synth_ok}, {"finish_result", hop_name(r)},
                {"finish_ms", r2(finish_ms)}, {"stop_latency_ms", r2(s.last_stop_ms)},
                {"stopped", s.stopped - b.stopped}, {"queued_skipped", s.cancelled - b.cancelled},
                {"frames_before_abort", all.frames}, {"calls_after_abort", after.calls},
                {"accepted_after_abort", accepted(after)}, {"done_calls", all.done + all.done_rej}});
    }
    // a newer begin_hop stops the old job; then a stale-gen chunk is dropped; the new hop plays
    {
        const uint64_t old_hop = ++g;
        const TtsWorker::Stats b = w.stats();
        rec.begin(*pacer, old_hop);
        w.submit(pacer, old_hop, never, gpu.voice, kLongTexts[3]);
        wait_until([&] { return rec.first_frame_t(old_hop) >= 0; }, 10000);
        sleep_ms(200);
        const uint64_t new_hop = ++g;
        const double t_b = rec.begin(*pacer, new_hop);
        HopResult r_old;
        {
            Arm arm("synth newer hop finish(old)", 5);
            r_old = pacer->finish_hop(old_hop);
        }
        const bool stopped = wait_until([&] { return w.stats().stopped == b.stopped + 1; }, 5000);
        const double stop_ms = w.stats().last_stop_ms;
        // stale: a chunk of the old gen after the newer begin_hop is skipped
        w.submit(pacer, old_hop, never, gpu.voice, kLongTexts[4]);
        const bool stale_skipped = wait_until([&] { return w.stats().cancelled == b.cancelled + 1; }, 5000);
        // the new hop plays normally
        const TtsWorker::Stats b2 = w.stats();
        w.submit(pacer, new_hop, never, gpu.voice, kGreeting);
        HopResult r_new;
        HopStats hs_new;
        {
            Arm arm("synth newer hop finish(new)", 30);
            r_new = pacer->finish_hop(new_hop, &hs_new);
        }
        const TtsWorker::Stats s = w.stats();
        const auto evs = rec.snapshot();
        const HopView old_all = view(evs, old_hop);
        const HopView old_after = view(evs, old_hop, t_b);
        const HopView nv = view(evs, new_hop);
        const bool new_ok = r_new == HopResult::Done && (uint64_t) nv.frames == (s.pcm_bytes - b2.pcm_bytes + kFrameBytes - 1) / kFrameBytes &&
                            nv.started_then_frame0 && nv.done == 1 && nv.done_is_last;
        const bool pass = stopped && r_old == HopResult::Aborted && accepted(old_after) == 0 && old_after.calls <= 1 &&
                          old_all.done + old_all.done_rej == 0 && stop_ms < 100.0 && stale_skipped && new_ok &&
                          s.synth_ok == b.synth_ok;
        report({{"check", "synth_newer_hop_stops_old_job"}, {"pass", pass}, {"old_result", hop_name(r_old)},
                {"old_job_stopped", stopped}, {"stop_latency_ms", r2(stop_ms)}, {"old_frames_before", old_all.frames},
                {"old_calls_after_begin", old_after.calls}, {"old_accepted_after_begin", accepted(old_after)},
                {"old_done_calls", old_all.done + old_all.done_rej},
                {"stale_gen_chunk_skipped", stale_skipped}, {"new_result", hop_name(r_new)}, {"new_frames", nv.frames},
                {"new_first_frame_ms", r2(hs_new.first_frame_ms)}});
    }
    // *cancel alone (no abort): the job stops at its next on_chunk, and the worker ends the hop
    {
        const uint64_t hop = ++g;
        const TtsWorker::Stats b = w.stats();
        auto cancel = std::make_shared<std::atomic<bool>>(false);
        rec.begin(*pacer, hop);
        w.submit(pacer, hop, cancel, gpu.voice, kLongTexts[1]);
        wait_until([&] { return rec.first_frame_t(hop) >= 0; }, 10000);
        sleep_ms(100);
        const double t_c = now_ms();
        cancel->store(true);
        HopResult r;
        {
            Arm arm("synth cancel-only finish", 10);
            r = pacer->finish_hop(hop);
        }
        const double finish_ms = now_ms() - t_c;
        const bool stopped = wait_until([&] { return w.stats().stopped == b.stopped + 1; }, 5000);
        const TtsWorker::Stats s = w.stats();
        report({{"check", "synth_cancel_flag_only"}, {"pass", stopped && r == HopResult::Aborted && s.synth_ok == b.synth_ok},
                {"result", hop_name(r)}, {"cancel_to_hop_end_ms", r2(finish_ms)},
                {"cancel_to_synthesis_return_ms", r2(s.last_stop_ms)}, {"note", "acts at the next on_chunk (one TTS emit), by design"}});
    }
    // review S3: Pacer::stop() (session end) while a synthesis of that pacer runs: the job stops, nothing
    // more reaches the sink
    {
        Recorder srec;
        auto sp = srec.make();
        const TtsWorker::Stats b = w.stats();
        srec.begin(*sp, 1);
        w.submit(sp, 1, never, gpu.voice, kLongTexts[2]);
        wait_until([&] { return srec.first_frame_t(1) >= 0; }, 10000);
        sleep_ms(200);
        const TtsWorker::Stats mid = w.stats();
        {
            Arm arm("synth pacer stop", 5);
            sp->stop();
        }
        const double t_stop = now_ms();
        const bool stopped = wait_until([&] { return w.stats().stopped == b.stopped + 1; }, 5000);
        const HopResult r = sp->finish_hop(1);
        sleep_ms(30);
        const TtsWorker::Stats s = w.stats();
        const auto evs = srec.snapshot();
        const HopView all = view(evs, 1), after = view(evs, 1, t_stop);
        const bool pass = stopped && mid.synth_ok == b.synth_ok && s.synth_ok == b.synth_ok && r == HopResult::Aborted &&
                          after.calls == 0 && all.done + all.done_rej == 0 && all.frames > 0 && s.last_stop_ms < 100.0;
        report({{"check", "synth_pacer_stop_stops_job"}, {"pass", pass}, {"running_at_stop", mid.synth_ok == b.synth_ok},
                {"job_stopped", stopped}, {"stop_latency_ms", r2(s.last_stop_ms)}, {"hop", hop_name(r)},
                {"frames_before", all.frames}, {"calls_after_stop", after.calls}, {"done_calls", all.done + all.done_rej}});
    }
    // review S3: the sink refuses frame 11 (SendFailed) while that gen's synthesis runs: the job stops too
    {
        Recorder frec;
        frec.fail_after_frames = 10;
        auto fp = frec.make();
        const TtsWorker::Stats b = w.stats();
        frec.begin(*fp, 1);
        w.submit(fp, 1, never, gpu.voice, kLongTexts[4]);
        HopResult r;
        {
            Arm arm("synth send failed finish", 15);
            r = fp->finish_hop(1);   // returns at the refusal
        }
        const double t_sf = now_ms();
        const TtsWorker::Stats at = w.stats();
        const bool stopped = wait_until([&] { return w.stats().stopped == b.stopped + 1; }, 5000);
        sleep_ms(30);
        const TtsWorker::Stats s = w.stats();
        const auto evs = frec.snapshot();
        const HopView all = view(evs, 1), after = view(evs, 1, t_sf);
        const bool pass = r == HopResult::SendFailed && at.synth_ok == b.synth_ok && stopped && s.synth_ok == b.synth_ok &&
                          s.synth_failed == b.synth_failed && all.frames == 10 && all.frames_rej == 1 &&
                          accepted(after) == 0 && all.done + all.done_rej == 0 && s.last_stop_ms < 100.0;
        report({{"check", "synth_send_failed_stops_job"}, {"pass", pass}, {"hop", hop_name(r)},
                {"running_at_send_failure", at.synth_ok == b.synth_ok}, {"job_stopped", stopped},
                {"stop_latency_ms", r2(s.last_stop_ms)}, {"frames_accepted", all.frames}, {"frames_refused", all.frames_rej},
                {"accepted_after_hop_end", accepted(after)}, {"done_calls", all.done + all.done_rej}});
        fp->stop();
    }
    // abort racing the worker's push_pcm on a full queue (queue 60 ms), many times; each iteration ends
    // with a barrier hop that the worker must serve, so a stuck worker trips the watchdog
    {
        const int iterations = a.race > 0 ? a.race : 200;
        Recorder rrec;
        rrec.keep_bytes = false;
        auto rp = rrec.make(60);
        std::mt19937 rng(99);
        uint64_t rg = 0;
        int bad = 0, hits = 0, synths = 0;
        std::vector<double> barrier_ms, stop_ms;
        Json iters = Json::array();
        const TtsWorker::Stats b = w.stats();
        for (int i = 0; i < iterations; i++) {
            const uint64_t hop = ++rg;
            rrec.begin(*rp, hop);
            const bool hit = i % 2 == 0;
            (hit ? hits : synths)++;
            const TtsWorker::Stats bi = w.stats();
            w.submit(rp, hop, never, gpu.voice, hit ? std::string(kGreeting) : std::string(kRaceText));
            const double delay = hit ? (double) (rng() % 100000) / 1000.0 : (double) (rng() % 250000) / 1000.0;
            sleep_ms(delay);
            const double t_abort = rrec.abort(*rp, hop);
            HopResult r;
            {
                Arm arm("synth race finish iteration " + std::to_string(i), 5);
                r = rp->finish_hop(hop);
            }
            const uint64_t barrier = ++rg;
            rrec.begin(*rp, barrier);
            w.submit(rp, barrier, never, gpu.voice, "");
            HopResult rb;
            {
                Arm arm("synth race barrier iteration " + std::to_string(i), 10);
                rb = rp->finish_hop(barrier);
            }
            barrier_ms.push_back(now_ms() - t_abort);
            const TtsWorker::Stats si = w.stats();
            const bool was_stopped = si.stopped == bi.stopped + 1;
            if (!hit && was_stopped) {
                stop_ms.push_back(si.last_stop_ms);
            }
            iters.push_back({{"i", i}, {"kind", hit ? "pinned" : "synth"}, {"delay_ms", r2(delay)},
                             {"stopped_running", was_stopped}, {"skipped_queued", si.cancelled - bi.cancelled},
                             {"synth_stop_ms", (!hit && was_stopped) ? r2(si.last_stop_ms) : -1.0},
                             {"abort_to_worker_free_ms", r2(barrier_ms.back())}, {"result", hop_name(r)},
                             {"barrier", hop_name(rb)}});
            if (r != HopResult::Aborted || rb != HopResult::Done || si.synth_ok != bi.synth_ok) {
                bad++;
            }
        }
        const TtsWorker::Stats s = w.stats();
        dump_raw("synth_race_iterations", iters);
        rp->stop();
        const bool pass = bad == 0 && iterations >= 200;
        report({{"check", "synth_race_abort_vs_full_queue"}, {"pass", pass}, {"iterations", iterations},
                {"queue_ms", 60}, {"pinned_hit_iterations", hits}, {"synthesis_iterations", synths},
                {"wrong_results", bad}, {"stopped_running", s.stopped - b.stopped}, {"skipped_queued", s.cancelled - b.cancelled},
                {"abort_to_worker_free_ms_p50", r2(median(barrier_ms))}, {"abort_to_worker_free_ms_max", r2(barrier_ms.empty() ? 0 : pct(barrier_ms, 1.0))},
                {"synthesis_stop_ms_n", stop_ms.size()}, {"synthesis_stop_ms_p50", r2(median(stop_ms))},
                {"synthesis_stop_ms_max", r2(stop_ms.empty() ? 0 : pct(stop_ms, 1.0))}});
    }
    const TtsWorker::Stats st = w.stats();
    report({{"check", "synth_stats"}, {"pass", st.synth_failed == 0},
            {"stats", {{"jobs", st.jobs}, {"pinned_hits", st.pinned_hits}, {"lru_hits", st.lru_hits},
                       {"synth_ok", st.synth_ok}, {"synth_failed", st.synth_failed}, {"cancelled", st.cancelled},
                       {"stopped", st.stopped}, {"dropped_after_failure", st.dropped_after_failure},
                       {"pcm_bytes", st.pcm_bytes}}}});
    pacer->stop();
    // shutdown while a job runs: stop() cancels it and returns promptly
    {
        Recorder srec;
        auto sp = srec.make();
        srec.begin(*sp, 1);
        w.submit(sp, 1, never, gpu.voice, kLongTexts[2]);
        w.submit(sp, 1, never, gpu.voice, kLongTexts[0]);
        wait_until([&] { return srec.first_frame_t(1) >= 0; }, 10000);
        const double t0 = now_ms();
        {
            Arm arm("TtsWorker::stop", 5);
            w.stop();
        }
        const double stop_ms = now_ms() - t0;
        HopResult r;
        {
            Arm arm("finish after worker stop", 5);
            r = sp->finish_hop(1);
        }
        report({{"check", "worker_stop_while_running"}, {"pass", stop_ms < 100.0 && r == HopResult::TtsFailed},
                {"stop_ms", r2(stop_ms)}, {"hop_result", hop_name(r)}});
        sp->stop();
    }
    return 0;
}

// FAULT_INJECT=tts_fail: every session job fails, cache hits included, no synthesis; the pins are real
int run_fail(const Args & a) {
    Gpu gpu;
    std::unique_ptr<TtsWorker> local;
    TtsWorker * w = nullptr;
    std::string voice = "mingyue_v1";
    if (a.gpu_requested) {
        if (!gpu_setup(a, true, gpu)) {
            return 1;
        }
        w = gpu.w.get();
        voice = gpu.voice;
    } else {
        local = std::make_unique<TtsWorker>(std::make_unique<Tts>(), voice, true);
        local->start();
        w = local.get();
    }
    Recorder rec;
    auto pacer = rec.make();
    auto never = std::make_shared<const std::atomic<bool>>(false);
    const TtsWorker::Stats b = w->stats();
    rec.begin(*pacer, 1);
    const double t0 = now_ms();
    w->submit(pacer, 1, never, voice, kGreeting);   // a pinned hit when the GPU is loaded
    w->submit(pacer, 1, never, voice, kHopTexts[0]);
    w->submit(pacer, 1, never, voice, kHopTexts[1]);
    HopResult r;
    {
        Arm arm("fail finish", 5);
        r = pacer->finish_hop(1);
    }
    const double finish_ms = now_ms() - t0;
    const bool settled = wait_until([&] {
        const TtsWorker::Stats s = w->stats();
        return s.synth_failed == b.synth_failed + 1 && s.dropped_after_failure == b.dropped_after_failure + 2;
    }, 2000);
    const double settle_ms = now_ms() - t0;
    // stale: a chunk of gen 1 after begin_hop(2) is skipped before the fault rule
    rec.begin(*pacer, 2);
    w->submit(pacer, 1, never, voice, kHopTexts[2]);
    const bool stale = wait_until([&] { return w->stats().cancelled == b.cancelled + 1; }, 2000);
    sleep_ms(50);
    const TtsWorker::Stats s = w->stats();
    const auto evs = rec.snapshot();
    const bool pass = r == HopResult::TtsFailed && pacer->tts_failed(1) && !pacer->tts_failed(2) && settled && stale &&
                      s.synth_ok == b.synth_ok && s.pinned_hits == b.pinned_hits && s.lru_hits == b.lru_hits &&
                      s.pcm_bytes == b.pcm_bytes && evs.empty();
    report({{"check", a.gpu_requested ? "fail_inject_gpu" : "fail_inject_cpu"}, {"pass", pass},
            {"result", hop_name(r)}, {"tts_failed_1", pacer->tts_failed(1)}, {"tts_failed_2", pacer->tts_failed(2)},
            {"finish_ms", r2(finish_ms)}, {"all_jobs_ended_ms", r2(settle_ms)},
            {"synth_failed", s.synth_failed - b.synth_failed}, {"dropped_after_failure", s.dropped_after_failure - b.dropped_after_failure},
            {"stale_gen_skipped", stale}, {"synth_ok", s.synth_ok - b.synth_ok}, {"pinned_hits", s.pinned_hits - b.pinned_hits},
            {"pcm_bytes", s.pcm_bytes - b.pcm_bytes}, {"sink_calls", evs.size()}, {"pin_usable", w->usable(voice)}});
    pacer->stop();
    w->stop();
    return 0;
}

void usage() {
    fprintf(stderr,
            "usage: echobridge-gateway-tool --speech-check MODE [options]\n"
            "  pacer [--hops N] [--ms-per-hop N] [--abort-at-ms N] [--race N]   CPU, synthetic PCM, recording sink\n"
            "        [--inflight N] [--worker-race N]                         and the worker on a fake Tts\n"
            "  fail  [--talker GGUF --mmproj GGUF --voice-json FILE]           tts_fail: CPU (unloaded Tts) or GPU\n"
            "  cache [--talker GGUF] [--mmproj GGUF] [--voice-json FILE]       GPU: pin, LRU hit, eviction\n"
            "  synth [--talker GGUF] [--mmproj GGUF] [--voice-json FILE] [--text S]... [--out WAV]\n"
            "        [--cancel-after-ms N] [--race N]                         GPU: hop, abort, newer hop, race\n"
            "  --raw-dir DIR (any mode): per-frame times and per-iteration numbers as DIR/<check>.json\n"
            "  model paths default to Settings{} (TTS_TALKER_GGUF / TTS_MMPROJ_GGUF defaults); the voice file to\n"
            "  <tts_voice_dir>/<tts_voice_id>.voice.json.  One JSON line per check; exit 0 pass, 1 fail, 2 usage,\n"
            "  3 hang (watchdog).\n");
}

bool parse(int argc, char ** argv, Args & a) {
    if (argc < 2) {
        return false;
    }
    a.mode = argv[1];
    const Settings s;
    a.talker = expand_user(s.tts_talker_gguf);
    a.mmproj = expand_user(s.tts_mmproj_gguf);
    a.voice_json = expand_user(s.tts_voice_dir) + "/" + s.tts_voice_id + ".voice.json";
    for (int i = 2; i < argc; i++) {
        const std::string f = argv[i];
        auto next = [&]() -> const char * { return i + 1 < argc ? argv[++i] : nullptr; };
        const char * v = next();
        if (!v) {
            return false;
        }
        try {
            if (f == "--talker") {
                a.talker = v;
                a.gpu_requested = true;
            } else if (f == "--mmproj") {
                a.mmproj = v;
                a.gpu_requested = true;
            } else if (f == "--voice-json") {
                a.voice_json = v;
                a.gpu_requested = true;
            } else if (f == "--text") {
                a.texts.push_back(v);
            } else if (f == "--out") {
                a.out = v;
            } else if (f == "--hops") {
                a.hops = std::stoi(v);
            } else if (f == "--ms-per-hop") {
                a.ms_per_hop = std::stoi(v);
            } else if (f == "--abort-at-ms") {
                a.abort_at_ms = std::stoi(v);
            } else if (f == "--inflight") {
                a.inflight = std::stoi(v);
            } else if (f == "--worker-race") {
                a.worker_race = std::stoi(v);
            } else if (f == "--race") {
                a.race = std::stoi(v);
            } else if (f == "--cancel-after-ms") {
                a.cancel_after_ms = std::stoi(v);
            } else if (f == "--raw-dir") {
                g_raw_dir = v;
            } else {
                return false;
            }
        } catch (const std::exception &) {
            return false;
        }
    }
    return a.mode == "pacer" || a.mode == "fail" || a.mode == "cache" || a.mode == "synth";
}

}  // namespace

int speech_main(int argc, char ** argv) {
    Args a;
    if (argc >= 2 && (!strcmp(argv[1], "--help") || !strcmp(argv[1], "-h"))) {
        usage();
        return 0;
    }
    if (!parse(argc, argv, a)) {
        usage();
        return 2;
    }
    // the tool builds no Settings from the environment; only the log level is honoured (DEBUG prints the
    // worker's per-job line: prefill / first chunk / total ms)
    if (const char * lv = getenv("ECHOBRIDGE_LOG_LEVEL")) {
        set_log_level(parse_log_level(lv));
    }
    if (!g_raw_dir.empty()) {
        // a missing directory would otherwise lose every raw file of the run (dump_raw only reports it)
        std::error_code ec;
        std::filesystem::create_directories(g_raw_dir, ec);
    }
    Watchdog wd;
    g_wd = &wd;
    int rc = 0;
    if (a.mode == "pacer") {
        pacer_three_chunks();
        pacer_cadence(a.hops, a.ms_per_hop);
        pacer_abort(a.abort_at_ms);
        pacer_abort_blocked_push();
        pacer_newer_hop();
        pacer_results();
        worker_queue_rules();
        pacer_inflight_abort(a.inflight);
        pacer_race(a.race > 0 ? a.race : 1000);
        worker_stop_rule_cpu();
        worker_lru_cpu();
        worker_budget_cpu();
        worker_pin_check_cpu();
        worker_race_cpu(a.worker_race);
    } else if (a.mode == "fail") {
        rc = run_fail(a);
    } else if (a.mode == "cache") {
        rc = run_cache(a);
    } else {
        rc = run_synth(a);
    }
    const bool pass = rc == 0 && g_all_pass && g_checks > 0;
    report({{"check", "summary"}, {"mode", a.mode}, {"pass", pass}, {"checks", g_checks}});
    g_wd = nullptr;
    return pass ? 0 : 1;
}

}  // namespace gwtool
}  // namespace eb
