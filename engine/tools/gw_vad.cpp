// --vad-dump / --vad-events of echobridge-gateway-tool (phase 3 plan §6.2 V1/V2, §9 step 4; flag contract in
// var/bench/phase9/phase3_interfaces.md §8.1).  scripts/vad_parity.py drives both against Python.
//
// Calls only vad.h, core wav.h, the inline parts of config.h and OpenSSL (interfaces §2 cross-module rule).

#include "gateway_tool.h"

#include "config.h"
#include "platform.h"
#include "vad.h"
#include "wav.h"

#include <openssl/evp.h>

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <ctime>
#include <filesystem>
#include <set>
#include <string>
#include <vector>

namespace eb {
namespace gwtool {

namespace {

const char * kVadUsage =
    "--vad-dump WAV [--model GGUF] [--offset-ms N] [--out FILE] [--bench N]\n"
    "    16 kHz mono s16 WAV; N ms of leading zeros prepended; one window per 512 samples (a tail below 512 is\n"
    "    not scored).  Output (stdout or FILE): JSON {\"wav\",\"offset_ms\",\"windows\",\"probs\":[...]}, probs %.9g.\n"
    "    --bench N: run the file N more times (fresh state each) and add \"timing\": per-window thread CPU time\n"
    "    and wall time of SileroNet::prob (median, p99, max, mean in microseconds) over those N passes.\n"
    "--vad-events WAV --push-ms N --lead-ms N [--playback] [--param KEY=VALUE]... [--dump-dir DIR] [--model GGUF]\n"
    "             [--push-bytes B] [--reset-at I[,I...]] [--playback-at I[,I...]] [--segment-trace] [--print-params]\n"
    "    N ms of leading silence prepended, then the audio cut into N-ms pushes (the last may be short), each\n"
    "    through Vad::push.  --playback: set_playback(true) before the first push.  --param sets a VadParams field\n"
    "    (endpoint_ms min_speech_ms max_speech_ms pre_roll_ms playback_pre_roll_ms long_pre_roll_ms\n"
    "    long_pre_roll_after_ms tail_pad_ms speculative_lead_ms speculative_long_lead_ms speculative_long_after_ms\n"
    "    start_ms start_gap_windows short_carry_ms threshold start_threshold) on top of\n"
    "    VadParams::from(Settings{}), the session's source (config.py code defaults).  Output JSONL, one line per\n"
    "    event: {\"push\",\"kind\",\"item_id\",\"speech_ms\"[,\"pcm_bytes\",\"pcm_sha256\"]} (kind\n"
    "    started|early|resume|final; pcm fields for early/final only).\n"
    "    --dump-dir: each final as DIR/<item_id>.wav (the event's exact bytes, size/2 samples) and a line\n"
    "    {\"id\",\"wav\"} in DIR/manifest.jsonl (wav = bare file name).  A WAV that cannot be written is removed,\n"
    "    gets no manifest line, and makes the exit code 1.\n"
    "    --push-bytes B: B-byte pushes instead of --push-ms (B may be odd; the session passes whatever the\n"
    "    client sent).  --reset-at: Vad::reset() before those push indices.  --playback-at: the playback state\n"
    "    (initially --playback) flips before those push indices, and set_playback(state) is called before every\n"
    "    push, as session.py:563 does on every append.  --segment-trace: after every push, a line\n"
    "    {\"push\",\"kind\":\"segment\",\"active\",\"bytes\",\"sha256\"} for Vad::segment().\n"
    "    --print-params: one JSON line on stderr: {\"source\",\"overrides\",\"params\",\"struct_defaults_equal\"}\n"
    "    (struct_defaults_equal: VadParams{} == VadParams::from(Settings{}) field by field).\n"
    "--model default: Settings{}.vad_gguf, expand_user'd.  Exit: 0 ok, 1 failure, 2 usage.\n";

int usage_error(const char * fmt, const char * arg) {
    fprintf(stderr, fmt, arg);
    fprintf(stderr, "\n%s", kVadUsage);
    return 2;
}

bool parse_int(const std::string & s, long long & out) {
    if (s.empty()) return false;
    char * end = nullptr;
    errno = 0;
    out = strtoll(s.c_str(), &end, 10);
    return errno == 0 && end && *end == '\0';
}

bool parse_double(const std::string & s, double & out) {
    if (s.empty()) return false;
    char * end = nullptr;
    errno = 0;
    out = strtod(s.c_str(), &end);
    return errno == 0 && end && *end == '\0';
}

std::string sha256_hex(const std::string & data) {
    unsigned char md[EVP_MAX_MD_SIZE];
    unsigned int n = 0;
    EVP_Digest(data.data(), data.size(), md, &n, EVP_sha256(), nullptr);
    static const char * hex = "0123456789abcdef";
    std::string out(2 * n, '0');
    for (unsigned int i = 0; i < n; i++) {
        out[2 * i] = hex[md[i] >> 4];
        out[2 * i + 1] = hex[md[i] & 15];
    }
    return out;
}

// read_wav16_mono gives s / 32768 for 16-bit mono 16 kHz only, so lround(f * 32768) is the file's int16 exactly
bool read_s16(const std::string & path, std::vector<int16_t> & out) {
    std::vector<float> f;
    int sr = 0;
    if (!read_wav16_mono(path, f, &sr)) {
        fprintf(stderr, "cannot read %s as 16-bit mono 16 kHz WAV (rate %d)\n", path.c_str(), sr);
        return false;
    }
    out.resize(f.size());
    for (size_t i = 0; i < f.size(); i++) {
        const long v = lround(f[i] * 32768.0f);
        out[i] = (int16_t) std::max(-32768L, std::min(32767L, v));
    }
    return true;
}

// Raw s16 WAV writer: write_wav16/float_to_s16 scale by 32767 and would change samples by up to 1 LSB, which
// breaks the PCM sha256 (interfaces §6.2).  An odd byte count writes size/2 samples, as the session hands ASR.
// On failure the partial file is removed, so a dump dir never holds a truncated WAV that asr-bench would read.
bool write_raw_wav(const std::string & path, const std::string & pcm) {
    const uint32_t data = (uint32_t) (pcm.size() / 2 * 2);
    unsigned char h[44];
    auto put32 = [&](int at, uint32_t v) {
        for (int i = 0; i < 4; i++) h[at + i] = (unsigned char) (v >> (8 * i));
    };
    auto put16 = [&](int at, uint16_t v) {
        h[at] = (unsigned char) v;
        h[at + 1] = (unsigned char) (v >> 8);
    };
    memcpy(h, "RIFF", 4);
    put32(4, 36 + data);
    memcpy(h + 8, "WAVEfmt ", 8);
    put32(16, 16);
    put16(20, 1);      // PCM
    put16(22, 1);      // mono
    put32(24, 16000);
    put32(28, 32000);  // byte rate
    put16(32, 2);      // block align
    put16(34, 16);     // bits
    memcpy(h + 36, "data", 4);
    put32(40, data);
    FILE * f = fopen(path.c_str(), "wb");
    if (!f) return false;
    bool ok = fwrite(h, 1, 44, f) == 44 && fwrite(pcm.data(), 1, data, f) == data;
    ok = fclose(f) == 0 && ok;
    if (!ok) std::remove(path.c_str());
    return ok;
}

const char * kind_name(VadEvent::Kind k) {
    switch (k) {
        case VadEvent::Kind::Started: return "started";
        case VadEvent::Kind::Early: return "early";
        case VadEvent::Kind::Resume: return "resume";
        case VadEvent::Kind::Final: return "final";
    }
    return "?";
}

bool set_param(VadParams & p, const std::string & kv) {
    const size_t eq = kv.find('=');
    if (eq == std::string::npos) return false;
    const std::string k = kv.substr(0, eq), v = kv.substr(eq + 1);
    struct IntField {
        const char * name;
        int VadParams::*field;
    };
    static const IntField ints[] = {
        {"endpoint_ms", &VadParams::endpoint_ms},
        {"min_speech_ms", &VadParams::min_speech_ms},
        {"max_speech_ms", &VadParams::max_speech_ms},
        {"pre_roll_ms", &VadParams::pre_roll_ms},
        {"playback_pre_roll_ms", &VadParams::playback_pre_roll_ms},
        {"long_pre_roll_ms", &VadParams::long_pre_roll_ms},
        {"long_pre_roll_after_ms", &VadParams::long_pre_roll_after_ms},
        {"tail_pad_ms", &VadParams::tail_pad_ms},
        {"speculative_lead_ms", &VadParams::speculative_lead_ms},
        {"speculative_long_lead_ms", &VadParams::speculative_long_lead_ms},
        {"speculative_long_after_ms", &VadParams::speculative_long_after_ms},
        {"start_ms", &VadParams::start_ms},
        {"start_gap_windows", &VadParams::start_gap_windows},
        {"short_carry_ms", &VadParams::short_carry_ms},
    };
    for (const IntField & f : ints) {
        if (k == f.name) {
            long long n = 0;
            if (!parse_int(v, n) || n < INT32_MIN || n > INT32_MAX) return false;
            p.*(f.field) = (int) n;
            return true;
        }
    }
    double d = 0;
    if (k == "threshold" && parse_double(v, d)) {
        p.threshold = d;
        return true;
    }
    if (k == "start_threshold" && parse_double(v, d)) {
        p.start_threshold = d;
        return true;
    }
    return false;
}

Json params_json(const VadParams & p) {
    return Json{{"endpoint_ms", p.endpoint_ms}, {"min_speech_ms", p.min_speech_ms}, {"max_speech_ms", p.max_speech_ms},
                {"pre_roll_ms", p.pre_roll_ms}, {"playback_pre_roll_ms", p.playback_pre_roll_ms},
                {"long_pre_roll_ms", p.long_pre_roll_ms}, {"long_pre_roll_after_ms", p.long_pre_roll_after_ms},
                {"tail_pad_ms", p.tail_pad_ms}, {"speculative_lead_ms", p.speculative_lead_ms},
                {"speculative_long_lead_ms", p.speculative_long_lead_ms},
                {"speculative_long_after_ms", p.speculative_long_after_ms}, {"start_ms", p.start_ms},
                {"start_gap_windows", p.start_gap_windows}, {"short_carry_ms", p.short_carry_ms},
                {"threshold", p.threshold}, {"start_threshold", p.start_threshold}};
}

double thread_cpu_us() {
#ifdef _WIN32
    FILETIME create_t{}, exit_t{}, kernel_t{}, user_t{};
    if (GetThreadTimes(GetCurrentThread(), &create_t, &exit_t, &kernel_t, &user_t)) {
        ULARGE_INTEGER k{}, u{};
        k.LowPart = kernel_t.dwLowDateTime;
        k.HighPart = kernel_t.dwHighDateTime;
        u.LowPart = user_t.dwLowDateTime;
        u.HighPart = user_t.dwHighDateTime;
        return double(k.QuadPart + u.QuadPart) * 0.1;  // 100 ns ticks -> us
    }
    return 0.0;
#else
    timespec ts;
    clock_gettime(CLOCK_THREAD_CPUTIME_ID, &ts);
    return ts.tv_sec * 1e6 + ts.tv_nsec / 1e3;
#endif
}

Json stats_us(std::vector<double> v) {
    if (v.empty()) return Json::object();
    std::sort(v.begin(), v.end());
    auto q = [&](double f) { return v[(size_t) std::min<double>((double) v.size() - 1, std::floor(f * (double) (v.size() - 1) + 0.5))]; };
    double sum = 0;
    for (double x : v) sum += x;
    auto r2 = [](double x) { return std::round(x * 100) / 100; };
    return Json{{"n", v.size()}, {"median_us", r2(q(0.5))}, {"p99_us", r2(q(0.99))}, {"max_us", r2(v.back())},
                {"mean_us", r2(sum / (double) v.size())}};
}

bool load_net(SileroNet & net, const std::string & model) {
    const std::string path = expand_user(model.empty() ? Settings{}.vad_gguf : model);
    if (!net.load(path)) {
        fprintf(stderr, "cannot load the Silero GGUF %s\n", path.c_str());
        return false;
    }
    return true;
}

int vad_dump(int argc, char ** argv) {
    std::string wav, model, out;
    long long offset_ms = 0, bench = 0;
    for (int i = 1; i < argc; i++) {
        const std::string a = argv[i];
        auto next = [&]() -> const char * { return i + 1 < argc ? argv[++i] : nullptr; };
        const char * v = nullptr;
        if (a == "--help" || a == "-h") {
            printf("%s", kVadUsage);
            return 0;
        } else if (a == "--model") {
            if (!(v = next())) return usage_error("%s needs a value", a.c_str());
            model = v;
        } else if (a == "--offset-ms") {
            if (!(v = next()) || !parse_int(v, offset_ms) || offset_ms < 0) return usage_error("bad %s", a.c_str());
        } else if (a == "--out") {
            if (!(v = next())) return usage_error("%s needs a value", a.c_str());
            out = v;
        } else if (a == "--bench") {
            if (!(v = next()) || !parse_int(v, bench) || bench < 0) return usage_error("bad %s", a.c_str());
        } else if (!a.empty() && a[0] != '-' && wav.empty()) {
            wav = a;
        } else {
            return usage_error("unknown argument %s", a.c_str());
        }
    }
    if (wav.empty()) return usage_error("%s", "--vad-dump needs a WAV");
    std::vector<int16_t> s16;
    if (!read_s16(wav, s16)) return 1;
    s16.insert(s16.begin(), (size_t) (offset_ms * 16), 0);
    SileroNet net;
    if (!load_net(net, model)) return 1;

    const size_t windows = s16.size() / SileroNet::kWindow;
    std::vector<float> x(SileroNet::kWindow);
    auto window = [&](size_t w) {
        for (int i = 0; i < SileroNet::kWindow; i++) x[i] = (float) s16[w * SileroNet::kWindow + i] / 32768.0f;
    };
    std::vector<float> probs(windows);
    SileroState st;
    for (size_t w = 0; w < windows; w++) {
        window(w);
        probs[w] = net.prob(x.data(), st);
    }

    std::string body = "{\"wav\":" + Json(wav).dump() + ",\"offset_ms\":" + std::to_string(offset_ms) +
                       ",\"windows\":" + std::to_string(windows) + ",\"probs\":[";
    char buf[32];
    for (size_t w = 0; w < windows; w++) {
        snprintf(buf, sizeof buf, "%s%.9g", w ? "," : "", (double) probs[w]);
        body += buf;
    }
    body += "]";
    if (bench > 0) {
        // the same windows again on fresh states: every pass must reproduce the first one bit for bit
        std::vector<double> cpu, wall;
        bool same = true;
        for (long long r = 0; r < bench; r++) {
            SileroState sb;
            for (size_t w = 0; w < windows; w++) {
                window(w);
                const auto t0 = std::chrono::steady_clock::now();
                const double c0 = thread_cpu_us();
                const float p = net.prob(x.data(), sb);
                const double c1 = thread_cpu_us();
                wall.push_back(std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count());
                cpu.push_back(c1 - c0);
                same = same && memcmp(&p, &probs[w], sizeof p) == 0;
            }
        }
        body += ",\"timing\":" + Json{{"passes", bench}, {"thread_cpu", stats_us(cpu)}, {"wall", stats_us(wall)},
                                       {"repeat_identical", same}}.dump();
    }
    body += "}\n";
    if (out.empty()) {
        fwrite(body.data(), 1, body.size(), stdout);
    } else {
        FILE * f = fopen(out.c_str(), "w");
        if (!f || fwrite(body.data(), 1, body.size(), f) != body.size() || fclose(f) != 0) {
            fprintf(stderr, "cannot write %s\n", out.c_str());
            return 1;
        }
    }
    return 0;
}

// "I[,I...]" of non-negative push indices
bool parse_index_list(const std::string & list, std::set<long long> & out) {
    for (size_t at = 0; at <= list.size();) {
        const size_t comma = std::min(list.find(',', at), list.size());
        long long n = 0;
        if (!parse_int(list.substr(at, comma - at), n) || n < 0) return false;
        out.insert(n);
        at = comma + 1;
    }
    return true;
}

int vad_events(int argc, char ** argv) {
    std::string wav, model, dump_dir;
    long long push_ms = -1, lead_ms = -1, push_bytes = -1;
    bool playback = false, segment_trace = false, print_params = false, playback_sched = false;
    std::set<long long> reset_at, playback_at;
    std::vector<std::string> overrides;
    // The session builds its Vad from VadParams::from(gw.settings) (interfaces §6.2), so the tool starts from the
    // same function: if config.h's defaults move, V2 and the fixture dumps move with the session.
    VadParams p = VadParams::from(Settings{});
    for (int i = 1; i < argc; i++) {
        const std::string a = argv[i];
        auto next = [&]() -> const char * { return i + 1 < argc ? argv[++i] : nullptr; };
        const char * v = nullptr;
        if (a == "--help" || a == "-h") {
            printf("%s", kVadUsage);
            return 0;
        } else if (a == "--push-ms") {
            if (!(v = next()) || !parse_int(v, push_ms) || push_ms <= 0) return usage_error("bad %s", a.c_str());
        } else if (a == "--push-bytes") {
            if (!(v = next()) || !parse_int(v, push_bytes) || push_bytes <= 0) return usage_error("bad %s", a.c_str());
        } else if (a == "--lead-ms") {
            if (!(v = next()) || !parse_int(v, lead_ms) || lead_ms < 0) return usage_error("bad %s", a.c_str());
        } else if (a == "--playback") {
            playback = true;
        } else if (a == "--param") {
            if (!(v = next()) || !set_param(p, v)) return usage_error("bad --param %s", v ? v : "");
            overrides.push_back(std::string(v).substr(0, std::string(v).find('=')));
        } else if (a == "--dump-dir") {
            if (!(v = next())) return usage_error("%s needs a value", a.c_str());
            dump_dir = v;
        } else if (a == "--model") {
            if (!(v = next())) return usage_error("%s needs a value", a.c_str());
            model = v;
        } else if (a == "--reset-at") {
            if (!(v = next()) || !parse_index_list(v, reset_at)) return usage_error("bad --reset-at %s", v ? v : "");
        } else if (a == "--playback-at") {
            if (!(v = next()) || !parse_index_list(v, playback_at)) {
                return usage_error("bad --playback-at %s", v ? v : "");
            }
            playback_sched = true;
        } else if (a == "--segment-trace") {
            segment_trace = true;
        } else if (a == "--print-params") {
            print_params = true;
        } else if (!a.empty() && a[0] != '-' && wav.empty()) {
            wav = a;
        } else {
            return usage_error("unknown argument %s", a.c_str());
        }
    }
    if (wav.empty() || (push_ms < 0) == (push_bytes < 0) || lead_ms < 0) {
        return usage_error("%s", "--vad-events needs WAV, one of --push-ms / --push-bytes, and --lead-ms");
    }
    std::vector<int16_t> s16;
    if (!read_s16(wav, s16)) return 1;
    std::string pcm((size_t) (lead_ms * 32), '\0');
    pcm.reserve(pcm.size() + s16.size() * 2);
    for (int16_t v : s16) {
        pcm.push_back((char) (uint8_t) ((uint16_t) v & 0xff));
        pcm.push_back((char) (uint8_t) ((uint16_t) v >> 8));
    }
    SileroNet net;
    if (!load_net(net, model)) return 1;
    if (print_params) {
        // vad.h's struct initializers duplicate config.h's Settings defaults; this flag makes any drift visible
        const bool same = params_json(VadParams{}) == params_json(VadParams::from(Settings{}));
        fprintf(stderr, "%s\n", Json{{"source", "VadParams::from(Settings{})"}, {"overrides", overrides},
                                     {"params", params_json(p)}, {"struct_defaults_equal", same}}.dump().c_str());
    }

    FILE * manifest = nullptr;
    if (!dump_dir.empty()) {
        std::error_code ec;
        std::filesystem::create_directories(dump_dir, ec);
        manifest = fopen((dump_dir + "/manifest.jsonl").c_str(), "w");
        if (!manifest) {
            fprintf(stderr, "cannot write %s/manifest.jsonl\n", dump_dir.c_str());
            return 1;
        }
    }

    Vad vad(net, p);
    if (playback) vad.set_playback(true);
    const size_t step = push_bytes > 0 ? (size_t) push_bytes : (size_t) (push_ms * 32);
    int n_events[4] = {0, 0, 0, 0};
    bool ok = true;
    long long push = 0;
    for (size_t off = 0; off < pcm.size(); off += step, push++) {
        if (playback_sched) {
            if (playback_at.count(push)) playback = !playback;
            vad.set_playback(playback);  // before every push, as session.py:563 does on every append
        }
        if (reset_at.count(push)) vad.reset();
        const std::vector<VadEvent> evs = vad.push(pcm.substr(off, step));
        for (const VadEvent & ev : evs) {
            n_events[(int) ev.kind]++;
            Json j{{"push", push}, {"kind", kind_name(ev.kind)}, {"item_id", ev.item_id}, {"speech_ms", ev.speech_ms}};
            if (ev.kind == VadEvent::Kind::Early || ev.kind == VadEvent::Kind::Final) {
                j["pcm_bytes"] = ev.pcm.size();
                j["pcm_sha256"] = sha256_hex(ev.pcm);
            }
            printf("%s\n", j.dump().c_str());
            if (manifest && ev.kind == VadEvent::Kind::Final) {
                const std::string name = ev.item_id + ".wav";
                if (write_raw_wav(dump_dir + "/" + name, ev.pcm)) {
                    fprintf(manifest, "%s\n", Json{{"id", ev.item_id}, {"wav", name}}.dump().c_str());
                } else {
                    // no manifest line: asr-bench must not be pointed at a missing or partial WAV
                    fprintf(stderr, "cannot write %s/%s (left out of the manifest)\n", dump_dir.c_str(), name.c_str());
                    ok = false;
                }
            }
        }
        if (segment_trace) {
            const std::string & seg = vad.segment();
            printf("%s\n", Json{{"push", push}, {"kind", "segment"}, {"active", vad.active()}, {"bytes", seg.size()},
                                {"sha256", sha256_hex(seg)}}.dump().c_str());
        }
    }
    if (manifest && fclose(manifest) != 0) ok = false;
    fprintf(stderr, "vad-events: %lld pushes, started %d early %d resume %d final %d\n", push, n_events[0],
            n_events[1], n_events[2], n_events[3]);
    return ok ? 0 : 1;
}

}  // namespace

int vad_main(int argc, char ** argv) {
    const std::string mode = argc > 0 ? argv[0] : "";
    if (mode == "--vad-dump") return vad_dump(argc, argv);
    if (mode == "--vad-events") return vad_events(argc, argv);
    fprintf(stderr, "unknown vad mode %s\n%s", mode.c_str(), kVadUsage);
    return 2;
}

}  // namespace gwtool
}  // namespace eb

namespace {

// Never called.  References every function of vad.h, so a missing definition fails the link (interfaces §2).
#if defined(__GNUC__) || defined(__clang__)
__attribute__((used))
#endif
void link_probe() {
    using namespace eb;
    SileroState st;
    st.reset();
    SileroState moved(std::move(st));
    st = std::move(moved);
    SileroNet net;
    (void) net.load("");
    (void) net.loaded();
    float x[SileroNet::kWindow] = {};
    (void) net.prob(x, st);
    const VadParams p = VadParams::from(Settings{});
    Vad v(net, p);
    (void) v.push("");
    (void) v.segment();
    (void) v.active();
    v.reset();
    v.set_playback(true);
}

}  // namespace
