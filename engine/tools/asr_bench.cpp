// ASR benchmark, parity and text selftest tool for the llama.cpp Qwen3-ASR engine.
//
//   echobridge-asr-bench --model T.gguf --mmproj M.gguf [--cpu] [--threads N] [--no-warmup]
// CER (one {"id","text","ms",...} line per file for scripts/asr_cer.py score --hyp; summary on stdout):
//   --manifest var/asr_eval/fleurs_cmn/manifest.jsonl --hyp-out H.jsonl
//   [--language Chinese] [--context S | --hotwords "a|b|c"] [--max-new vllm|N]
//   [--path fast|seq]  fast (default, production): per file a partial pass on the file up to
//                      --draft-cut-ms (default 1000) before the end of its speech (the last sample with
//                      |x| >= 500 plus 100 ms, as bench_gateway.trim_silence; no partial if less than
//                      0.5 s would remain), then the final pass on the whole file with the partial's
//                      tokens as draft; only the final is scored ("ms" = its wall time).  Cutting from
//                      the file end instead would leave all the speech in the partial on most FLEURS
//                      files (seconds of trailing silence).  seq: one sequential pass per file.
//   [--full-draft]     fast: also a pass on the identical PCM with the final's tokens as draft (the
//                      early == final case), reported under "full" and in the summary buckets
//   [--step-margins]   per generated token the top-1/top-2 ids and logit margin of the final pass
//   [--tie-margin X]   fast: the tie guard of the final (and --full-draft) pass (AsrParams::tie_margin,
//                      default 0.25; 0 off); the partial runs without it, as AsrStream's partials.  Also
//                      for --stream.  Summary: the files whose fast result was re-run sequentially
//   [--soak SECONDS]   loop the manifest until SECONDS have passed; every later pass of a file
//                      must give the first pass's tokens (hyps: first pass only)
// TTS load (CER mode, plan §4.2): eb::Tts on a second thread, synthesizing back to back from 2 s
// before the first ASR request; the summary adds its utterances, RTF and playout stalls:
//   --tts-talker TT.gguf --tts-mmproj TM.gguf --tts-voice-file V.json
// Parity (sequential path; dumps per id for scripts/qwen3asr_parity.py):
//   --parity-dir OUT --wav-dir DIR --ids id1,id2,... [--variant NAME=LANGUAGE|CONTEXT]... [--max-new vllm|N]
//   default variants: vllm_zh=Chinese|  vllm_zh_ctx=Chinese|<live hotword string>  vllm_auto=|
// Text selftest (asr_text helpers against scripts/qwen3asr_text_cases.py output):
//   --selftest cases.json
// Latency (plan §4.3): the gateway's VAD timeline (scripts/asr_vad_timeline.py) replayed in real time
// through eb::AsrStream, one 640-byte append every 20 ms of wall clock, trailing silence included;
// begin/early/resume/final are called at the appends where the Python VAD emitted them, with the
// exact early/final PCM of the timeline.  audio() gets the segment's live buffer after every append:
// carry + stream[final PCM start : current offset], i.e. the final PCM's prefix that keeps growing
// through the trailing silence until the final event, as the VAD buffer does (not modelled: before
// 2.5 s of speech the live buffer also holds up to 500 ms more pre-roll, which the final PCM drops).
// The feed decides when partials run, so whether one is still in flight at early (start_delay,
// early_lead); the final text does not depend on it.
//   --stream --timeline var/asr_eval/vad_timeline/<set>.jsonl [--stream-out ROWS.jsonl]
//   [--partial-every-ms 1000] [--no-early] [--rounds R] [--limit-streams N] [--max-new N] (default 192)
//   [--tts-* as above]
//   L_final = final text available - VAD final event (end of its append); L_gw = max(0, vad_floor +
//   L_final) as bench_gateway's "ASR after endpoint (est.)" (l_gw_raw_ms: without the floor at 0);
//   --no-early ignores early/resume (L_nolead).  After the replay, per segment and round, offline:
//   T_full (sequential pass, no draft) and a fresh fast pass (no draft, tie guard as in the stream) on
//   the final PCM, whose texts are compared with the streamed final text.
//   VAD modelling: one idle VAD per stream, every segment.  Segments after an ASR'd final of the
//   same stream (after_final_in_stream) would not exist in half duplex (no audio during the
//   response) and would use the playback thresholds in full duplex: the summary also reports
//   L_final over the segments without one (*_no_prior_final).
// AsrStream API selftest (sequences the timelines never produce: no early, resume then a longer final,
// cancel/begin/destructor during a pass, cancel from another thread, the next segment's begin() on
// another thread during final(), a two-thread fuzz; the tie guard on the Asr and in the stream; the
// early callback: once per finished speculative pass no final() owns, never for a resumed, cancelled,
// replaced or final()-owned one; throwing callbacks are swallowed).
// Every result must equal the sequential pass on its PCM:
//   --stream-selftest WAV

#include "asr.h"
#include "asr_stream.h"
#include "bench_util.h"
#include "common.h"
#include "tts.h"
#include "wav.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iterator>
#include <map>
#include <mutex>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

using json = nlohmann::json;
using eb::median;
using eb::pct;

namespace {

const char kLiveContext[] = "专有名词：ChatGPT、Claude、溟月、小鲸鱼、大肥鱼";
// scripts/asr_cer.py tts_load: the text vLLM-Omni synthesized during the "with TTS" baseline
const char kTtsLoadText[] = "今天天气很好，我们一起去公园散步吧，路上可以看看花，听听鸟叫，再买一杯热乎乎的奶茶，慢慢走回家。";
constexpr double kTtsLeadS = 2.0;  // asr_cer.py starts the TTS load 2 s before the first request

const auto t_epoch = std::chrono::steady_clock::now();

double now_s() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - t_epoch).count();
}

std::vector<std::string> split(const std::string & s, char sep) {
    std::vector<std::string> out;
    std::stringstream ss(s);
    for (std::string part; std::getline(ss, part, sep);) out.push_back(part);
    return out;
}

// transcripts are arbitrary UTF-8: let nlohmann escape them, never fail on a bad byte
std::string dump(const json & j) {
    return j.dump(-1, ' ', false, json::error_handler_t::replace);
}

// .npy v1.0, little-endian, C order
template <typename T>
bool write_npy(const std::string & path, const T * data, const std::vector<size_t> & shape, const char * descr) {
    std::string dims;
    size_t n = 1;
    for (size_t k = 0; k < shape.size(); k++) {
        dims += (k ? ", " : "") + std::to_string(shape[k]);
        n *= shape[k];
    }
    if (shape.size() == 1) dims += ",";  // "(a,)"
    std::string header = std::string("{'descr': '") + descr + "', 'fortran_order': False, 'shape': (" + dims + "), }";
    header.append((64 - (10 + header.size() + 1) % 64) % 64, ' ');  // magic + version + length + header = k * 64
    header += '\n';
    FILE * f = fopen(path.c_str(), "wb");
    if (!f) return false;
    const uint16_t hlen = (uint16_t) header.size();
    fwrite("\x93NUMPY\x01\x00", 1, 8, f);
    fwrite(&hlen, 2, 1, f);
    fwrite(header.data(), 1, header.size(), f);
    fwrite(data, sizeof(T), n, f);
    return fclose(f) == 0;
}

json stats_json(const eb::AsrStats & st) {
    return {{"tokenize_ms", st.tokenize_ms}, {"encode_ms", st.encode_ms}, {"prefill_ms", st.prefill_ms},
            {"first_token_ms", st.first_token_ms}, {"decode_ms", st.decode_ms}, {"total_ms", st.total_ms},
            {"window_ms", st.window_ms}, {"n_reused", st.n_reused}, {"n_prefill", st.n_prefill},
            {"n_draft", st.n_draft}, {"n_accepted", st.n_accepted}, {"n_steps", st.n_steps},
            {"tie_rerun", st.tie_rerun}, {"min_margin", st.min_margin}, {"fast_ms_discarded", st.fast_ms_discarded}};
}

// the per-duration-bucket breakdown of the CER summary (phase 2 plan §8 step 6)
struct BucketSet {
    static constexpr double kEdges[] = {4, 8, 12, 20};
    struct Acc {
        std::vector<double> encode, prefill, decode, total, wall, steps;
        long n_draft = 0, n_accepted = 0, n_steps = 0, n_full_accept = 0;
    };
    Acc acc[std::size(kEdges) + 2];  // buckets, >= 20 s, all

    static std::string name(size_t b) {
        static const char * names[] = {"<4", "4-8", "8-12", "12-20", ">=20", "all"};
        return names[b];
    }
    void add(double dur_s, const eb::AsrStats & st, double wall_ms) {
        size_t b = 0;
        while (b < std::size(kEdges) && dur_s >= kEdges[b]) b++;
        for (Acc * a : {&acc[b], &acc[std::size(kEdges) + 1]}) {
            a->encode.push_back(st.encode_ms);
            a->prefill.push_back(st.prefill_ms);
            a->decode.push_back(st.decode_ms);
            a->total.push_back(st.total_ms);
            a->wall.push_back(wall_ms);
            a->steps.push_back(st.n_steps);
            a->n_draft += st.n_draft;
            a->n_accepted += st.n_accepted;
            a->n_steps += st.n_steps;
            a->n_full_accept += st.n_draft > 0 && st.n_accepted == st.n_draft;
        }
    }
    json to_json() const {
        json j = json::object();
        for (size_t b = 0; b < std::size(acc); b++) {
            const Acc & a = acc[b];
            if (a.total.empty()) continue;
            j[name(b)] = {{"files", a.total.size()}, {"encode_ms_p50", median(a.encode)}, {"prefill_ms_p50", median(a.prefill)},
                          {"decode_ms_p50", median(a.decode)}, {"total_ms_p50", median(a.total)},
                          {"total_ms_max", pct(a.total, 1.0)}, {"wall_ms_p50", median(a.wall)},
                          {"n_draft", a.n_draft}, {"n_accepted", a.n_accepted}, {"n_steps", a.n_steps},
                          {"n_steps_p50", median(a.steps)}, {"fully_accepted_files", a.n_full_accept}};
        }
        return j;
    }
};

int parse_max_new(const std::string & s) {
    return s == "vllm" ? 0 : std::stoi(s);
}

// end of speech as bench_gateway.trim_silence finds it: the last sample with |s16| >= 500, plus
// 100 ms (1600 samples); the whole clip if no sample is that loud
size_t speech_end(const std::vector<float> & pcm) {
    size_t last = pcm.size();
    while (last > 0 && std::fabs(pcm[last - 1]) * 32768.0f < 500.0f) last--;
    return last == 0 ? pcm.size() : std::min(pcm.size(), last + 1600);
}

// The "TTS running" condition: an eb::Tts owned by its own thread, synthesizing kTtsLoadText back to
// back, unpaced, PCM discarded, seed varied.  Its per-utterance stats show that it ran and whether
// ASR starved it (RTF, playout-model stalls).
class TtsLoad {
public:
    struct Utt { double t0_s, t1_s, audio_s, rtf, stall_ms, first_chunk_ms, frame_ms_p50; };

    ~TtsLoad() { stop(); }

    // returns once the engine is loaded and warm (true) or failed to load (false)
    bool start(const eb::TtsParams & params, const std::string & voice_file) {
        th_ = std::thread([this, params, voice_file] { run(params, voice_file); });
        while (state_.load() == kLoading) std::this_thread::sleep_for(std::chrono::milliseconds(5));
        return state_.load() == kRunning;
    }

    // cancels the utterance in flight (not counted)
    void stop() {
        stop_ = true;
        if (th_.joinable()) th_.join();
    }

    bool failed() const { return state_.load() == kFailed; }

    // utterances that overlap [from_s, to_s] (now_s() clock)
    json stats(double from_s, double to_s) {
        std::vector<double> rtf, stall, first, frame;
        double audio_s = 0, stall_total = 0;
        {
            std::lock_guard<std::mutex> lk(mu_);
            for (const Utt & u : utts_) {
                if (u.t1_s < from_s || u.t0_s > to_s) continue;
                rtf.push_back(u.rtf);
                stall.push_back(u.stall_ms);
                first.push_back(u.first_chunk_ms);
                frame.push_back(u.frame_ms_p50);
                audio_s += u.audio_s;
                stall_total += u.stall_ms;
            }
        }
        return {{"utterances", rtf.size()}, {"audio_s", audio_s}, {"rtf_p50", median(rtf)}, {"rtf_max", pct(rtf, 1.0)},
                {"stall_ms_total", stall_total}, {"stall_ms_max", pct(stall, 1.0)},
                {"stalled_utterances", std::count_if(stall.begin(), stall.end(), [](double x) { return x > 0; })},
                {"first_chunk_ms_p50", median(first)}, {"first_chunk_ms_max", pct(first, 1.0)},
                {"frame_ms_p50", median(frame)}, {"load_ms", load_ms_}, {"warmup_ms", warmup_ms_},
                {"failed", failed()}};
    }

private:
    enum { kLoading, kRunning, kFailed };

    void run(const eb::TtsParams & params, const std::string & voice_file) {
        const auto t_load = std::chrono::steady_clock::now();
        eb::Tts tts;
        eb::TtsVoice voice;
        if (!tts.load(params) || !eb::load_voice_file(voice_file, voice)) {
            state_ = kFailed;
            return;
        }
        voice.id = "voice";
        if (!tts.add_voice(voice)) {
            state_ = kFailed;
            return;
        }
        load_ms_ = eb::ms_since(t_load);
        // like tts_bench: the first synthesis builds the voice state and the graphs
        const auto t_warm = std::chrono::steady_clock::now();
        if (!tts.synthesize("你好。", "voice", [](const float *, size_t) {})) {
            state_ = kFailed;
            return;
        }
        warmup_ms_ = eb::ms_since(t_warm);
        state_ = kRunning;
        const int sr = tts.sample_rate();
        for (uint32_t i = 0; !stop_.load(); i++) {
            eb::TtsStats st;
            std::vector<std::pair<double, size_t>> arrivals;
            const double t0 = now_s();
            const auto tc = std::chrono::steady_clock::now();
            if (!tts.synthesize(kTtsLoadText, "voice", [&](const float *, size_t n) {
                    arrivals.push_back({eb::ms_since(tc), n});
                }, &st, &stop_, 1234 + i)) {
                fprintf(stderr, "tts load: synthesize failed at utterance %u\n", i);
                state_ = kFailed;
                return;
            }
            if (st.cancelled) break;
            const double audio_s = (double) st.samples / sr;
            std::vector<double> fm(st.frame_ms.begin(), st.frame_ms.end());
            std::lock_guard<std::mutex> lk(mu_);
            utts_.push_back({t0, now_s(), audio_s, st.total_ms / std::max(1.0, audio_s * 1000.0),
                             eb::playout(arrivals, sr).stall_ms, st.first_chunk_ms, median(fm)});
        }
    }

    std::thread th_;
    std::atomic<int> state_{kLoading};
    std::atomic<bool> stop_{false};
    std::mutex mu_;
    std::vector<Utt> utts_;
    double load_ms_ = 0, warmup_ms_ = 0;
};

// ---- selftest ------------------------------------------------------------------------------

std::string unhex(const std::string & h) {
    std::string out;
    for (size_t i = 0; i + 1 < h.size(); i += 2) out += (char) std::stoi(h.substr(i, 2), nullptr, 16);
    return out;
}

int selftest(const std::string & path) {
    std::ifstream f(path);
    if (!f) {
        fprintf(stderr, "selftest: cannot open %s\n", path.c_str());
        return 1;
    }
    const json cases = json::parse(f);
    int total = 0, bad = 0;
    auto check = [&](const char * fn, const json & in, const std::string & got, const std::string & want) {
        total++;
        if (got != want) {
            if (++bad <= 20) {
                printf("MISMATCH %s(%s): got %s want %s\n", fn, dump(in).c_str(), dump(json(got)).c_str(),
                       dump(json(want)).c_str());
            }
        }
    };
    json counts = json::object();
    for (const auto & [fn, list] : cases.items()) {
        counts[fn] = list.size();
        for (const auto & c : list) {
            const json & in = c[0];
            const std::string want = c[1].get<std::string>();
            if (fn == "py_strip") check("py_strip", in, eb::py_strip(in.get<std::string>()), want);
            else if (fn == "utf8_fix") check("utf8_fix", in, eb::utf8_fix(unhex(in.get<std::string>())), want);
            else if (fn == "context_from_hotwords")
                check("asr_context_from_hotwords", in, eb::asr_context_from_hotwords(in.get<std::vector<std::string>>()), want);
            else if (fn == "sanitize") check("asr_sanitize_context", in, eb::asr_sanitize_context(in.get<std::string>()), want);
            else if (fn == "language_code") check("asr_language_code", in, eb::asr_language_code(in.get<std::string>()), want);
            else if (fn == "language_name") check("asr_language_name", in, eb::asr_language_name(in.get<std::string>()), want);
            else if (fn == "post_process") check("asr_post_process", in, eb::asr_post_process(in.get<std::string>()), want);
            else if (fn == "nfc") check("utf8_nfc", in, eb::utf8_nfc(in.get<std::string>()), want);
            else if (fn == "stream_decode") {
                std::vector<std::string> pieces;
                for (const auto & h : in) pieces.push_back(unhex(h.get<std::string>()));
                check("utf8_stream_decode", in, eb::utf8_stream_decode(pieces), want);
            }
            else {
                printf("unknown case group %s\n", fn.c_str());
                return 1;
            }
        }
    }
    printf("%s\n", dump({{"selftest", path}, {"cases", total}, {"mismatches", bad}, {"groups", counts}}).c_str());
    return bad == 0 ? 0 : 1;
}

// ---- stream: real-time replay of the gateway's VAD timeline through AsrStream ------------------

using Clock = std::chrono::steady_clock;

double ms_between(Clock::time_point a, Clock::time_point b) {
    return std::chrono::duration<double, std::milli>(b - a).count();
}

double r1(double x) {
    return std::round(x * 10) / 10;
}

bool read_s16(const std::string & path, std::vector<int16_t> & out) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) {
        fprintf(stderr, "cannot open %s\n", path.c_str());
        return false;
    }
    const std::streamsize nb = f.tellg();
    if (nb < 0 || nb % 2) {
        fprintf(stderr, "%s: not s16 PCM\n", path.c_str());
        return false;
    }
    out.resize((size_t) nb / 2);
    f.seekg(0);
    return (bool) f.read(reinterpret_cast<char *>(out.data()), nb);
}

constexpr size_t kAppendSamples = 320;  // 640-byte appends, 20 ms at 16 kHz
constexpr int kAppendMs = 20;

struct TlEvent {
    std::string kind;  // started | early | resume | final
    int t_ms = 0, append = 0;
    std::vector<int16_t> pcm;  // early, final
};

struct TlSeg {
    json info;  // copied into every output row
    bool too_short = false;
    json vad_floor_ms;
    std::vector<TlEvent> events;
    std::vector<int16_t> final_pcm;   // carry + stream[fstart, fend)
    // what audio() gets: carry + stream[fstart, final event offset), final_pcm being its prefix
    std::vector<int16_t> live;
    size_t carry = 0, fstart = 0, fend = 0;  // samples
};

struct TlStream {
    std::string id;
    std::vector<int16_t> pcm;  // exactly what the gateway's VAD was fed
    std::vector<TlSeg> segs;
};

// scripts/asr_vad_timeline.py output; paths inside are relative to the JSONL's folder
bool load_timeline(const std::string & path, int limit, std::vector<TlStream> & out) {
    const std::string dir = path.substr(0, path.find_last_of('/') + 1);
    std::ifstream f(path);
    if (!f) {
        fprintf(stderr, "cannot open %s\n", path.c_str());
        return false;
    }
    bool prior_asr = false;  // an earlier segment of this stream went to ASR (the gateway answered it)
    for (std::string line; std::getline(f, line);) {
        if (line.find_first_not_of(" \t\r") == std::string::npos) continue;
        const json r = json::parse(line);
        const std::string id = r.at("wav_id").get<std::string>();
        if (out.empty() || out.back().id != id) {
            if (limit > 0 && (int) out.size() == limit) break;
            prior_asr = false;
            TlStream s;
            s.id = id;
            if (!read_s16(dir + r.at("stream_pcm").get<std::string>(), s.pcm)) return false;
            if (s.pcm.size() * 2 != r.at("stream_bytes").get<size_t>() || s.pcm.size() % kAppendSamples) {
                fprintf(stderr, "%s: stream size does not match the timeline\n", id.c_str());
                return false;
            }
            out.push_back(std::move(s));
        }
        TlSeg g;
        g.too_short = r.at("too_short").get<bool>();
        g.vad_floor_ms = r.at("vad_floor_ms");
        g.carry = r.at("carry_bytes").get<size_t>() / 2;
        if (!r.at("final_pcm").is_null()) {
            g.fstart = r.at("final_pcm_stream_start_byte").get<size_t>() / 2;
            g.fend = r.at("final_pcm_stream_end_byte").get<size_t>() / 2;
            if (!read_s16(dir + r.at("final_pcm").get<std::string>(), g.final_pcm)) return false;
            if (g.final_pcm.size() != g.carry + g.fend - g.fstart) {
                fprintf(stderr, "%s seg %d: final PCM size does not match its stream span\n", id.c_str(),
                        r.at("segment").get<int>());
                return false;
            }
        }
        int n_early = 0, n_resume = 0;
        for (const json & e : r.at("events")) {
            TlEvent ev;
            ev.kind = e.at("kind").get<std::string>();
            ev.t_ms = e.at("t_ms").get<int>();
            ev.append = e.at("append_index").get<int>();
            if (ev.t_ms != kAppendMs * (ev.append + 1)) {
                fprintf(stderr, "%s: event at %d ms is not the end of append %d\n", id.c_str(), ev.t_ms, ev.append);
                return false;
            }
            if (e.contains("pcm")) {
                if (!read_s16(dir + e.at("pcm").get<std::string>(), ev.pcm)) return false;
                if (ev.pcm.size() * 2 != e.at("pcm_bytes").get<size_t>()) {
                    fprintf(stderr, "%s: %s PCM size mismatch\n", id.c_str(), ev.kind.c_str());
                    return false;
                }
            }
            n_early += ev.kind == "early";
            n_resume += ev.kind == "resume";
            g.events.push_back(std::move(ev));
        }
        if (!g.final_pcm.empty()) {
            const std::vector<int16_t> & sp = out.back().pcm;
            size_t end = g.fend;
            for (const TlEvent & ev : g.events) {
                if (ev.kind == "final") end = std::max(end, (size_t) ev.t_ms * 16);
            }
            end = std::min(end, sp.size());
            g.live.assign(g.final_pcm.begin(), g.final_pcm.begin() + (std::ptrdiff_t) g.carry);
            g.live.insert(g.live.end(), sp.begin() + (std::ptrdiff_t) g.fstart, sp.begin() + (std::ptrdiff_t) end);
            if (g.live.size() < g.final_pcm.size() || !std::equal(g.final_pcm.begin(), g.final_pcm.end(), g.live.begin())) {
                fprintf(stderr, "%s seg %d: the final PCM is not a prefix of the live buffer\n", id.c_str(),
                        r.at("segment").get<int>());
                return false;
            }
        }
        // older timelines lack the field: derived the same way (asr_vad_timeline.py)
        const bool after_final = r.value("after_final_in_stream", prior_asr);
        prior_asr = prior_asr || r.at("asr_pcm_source").get<std::string>() != "none";
        g.info = {{"set", r.value("set", "")}, {"wav_id", id}, {"segment", r.at("segment")},
                  {"n_segments", r.at("n_segments")}, {"item_id", r.value("item_id", "")},
                  {"speech_ms", r.at("speech_ms")}, {"final_ms_stream", r.at("final_ms")},
                  {"last_loud_ms", r.at("last_loud_ms")}, {"vad_floor_ms", g.vad_floor_ms},
                  {"head_start_ms", r.at("head_start_ms")}, {"final_reason", r.at("final_reason")},
                  {"asr_pcm_source", r.at("asr_pcm_source")}, {"early_pcm_equals_final", r.at("early_pcm_equals_final")},
                  {"too_short", g.too_short}, {"final_pcm_ms", (double) g.final_pcm.size() / 16.0},
                  {"n_early_events", n_early}, {"n_resume_events", n_resume}, {"after_final_in_stream", after_final}};
        out.back().segs.push_back(std::move(g));
    }
    return true;
}

json dist(const std::vector<double> & v) {
    if (v.empty()) return {{"n", 0}};
    double sum = 0;
    for (const double x : v) sum += x;
    return {{"n", v.size()}, {"p50", r1(median(v))}, {"p90", r1(pct(v, 0.9))}, {"max", r1(pct(v, 1.0))},
            {"min", r1(pct(v, 0.0))}, {"mean", r1(sum / (double) v.size())}};
}

struct StreamOpts {
    std::string timeline, rows_out;
    int partial_every_ms = 1000, rounds = 1, limit_streams = 0;
    bool early = true;
};

int stream_bench(eb::Asr & asr, const StreamOpts & o, const eb::AsrRequest & req, bool tts_load,
                 const eb::TtsParams & tts_params, const std::string & tts_voice_file, double load_ms) {
    std::vector<TlStream> streams;
    if (!load_timeline(o.timeline, o.limit_streams, streams)) return 1;
    size_t n_segs = 0;
    double stream_s = 0;
    for (const TlStream & s : streams) {
        n_segs += s.segs.size();
        stream_s += (double) s.pcm.size() / 16000.0;
    }
    printf("%s\n", dump({{"timeline", o.timeline}, {"streams", streams.size()}, {"segments", n_segs},
                         {"stream_s", stream_s}, {"rounds", o.rounds}, {"early", o.early},
                         {"partial_every_ms", o.partial_every_ms}, {"tts", tts_load}}).c_str());
    fflush(stdout);

    TtsLoad tts;
    if (tts_load) {
        if (!tts.start(tts_params, tts_voice_file)) {
            fprintf(stderr, "tts load: failed to start\n");
            return 1;
        }
        std::this_thread::sleep_for(std::chrono::duration<double>(kTtsLeadS));
    }

    struct Row {
        json j;
        const TlSeg * seg = nullptr;
        bool asr = false;
        std::string text;
        double late_after_ms = 0;  // the latest append after this final event, up to the next one
    };
    std::vector<Row> rows;
    std::vector<double> late_ms;  // append sent after its wall-clock slot
    json late_worst = json::array();  // appends sent > 10 ms late: where (a replay-thread stall)
    const double t_replay0 = now_s();
    {
        // intermediate results: recorded with their stream time, never sent anywhere (declared before
        // the stream, whose destructor joins the worker that runs the callback)
        std::mutex pmu;
        json partials = json::array();
        Clock::time_point t_stream0;
        eb::AsrStreamParams sp;
        sp.partial_every_ms = o.partial_every_ms;
        eb::AsrStream stream(asr, sp);
        stream.set_partial_callback([&](const std::string & text, const std::vector<int32_t> & tokens) {
            std::lock_guard<std::mutex> lk(pmu);
            partials.push_back({{"t_ms", r1(ms_between(t_stream0, Clock::now()))}, {"n_tokens", tokens.size()},
                                {"text", text}});
        });
        for (int round = 0; round < o.rounds; round++) {
            for (const TlStream & s : streams) {
                const size_t n_app = s.pcm.size() / kAppendSamples;
                std::vector<std::vector<std::pair<size_t, size_t>>> at(n_app);
                for (size_t g = 0; g < s.segs.size(); g++) {
                    for (size_t e = 0; e < s.segs[g].events.size(); e++) {
                        const int a = s.segs[g].events[e].append;
                        if (a < 0 || (size_t) a >= n_app) {
                            fprintf(stderr, "%s: event outside the stream\n", s.id.c_str());
                            return 1;
                        }
                        at[(size_t) a].push_back({g, e});
                    }
                }
                {
                    std::lock_guard<std::mutex> lk(pmu);
                    t_stream0 = Clock::now() + std::chrono::milliseconds(50);
                    partials = json::array();
                }
                const Clock::time_point t0 = t_stream0;
                const size_t first_row = rows.size();
                int act = -1, late_row = -1;
                for (size_t k = 0; k < n_app; k++) {
                    // append k is complete (and the VAD has run on it) at stream offset 20 (k + 1) ms
                    const Clock::time_point tk = t0 + std::chrono::milliseconds(kAppendMs * (int64_t) (k + 1));
                    std::this_thread::sleep_until(tk);
                    late_ms.push_back(ms_between(tk, Clock::now()));
                    if (late_row >= 0) {
                        rows[(size_t) late_row].late_after_ms = std::max(rows[(size_t) late_row].late_after_ms, late_ms.back());
                    }
                    if (late_ms.back() > 10 && late_worst.size() < 100) {
                        late_worst.push_back({{"round", round}, {"wav_id", s.id}, {"append", k}, {"late_ms", r1(late_ms.back())}});
                    }
                    for (const auto & [g, e] : at[k]) {
                        const TlSeg & seg = s.segs[g];
                        const TlEvent & ev = seg.events[e];
                        if (ev.kind == "started") {
                            stream.begin(req);
                            act = (int) g;
                            std::lock_guard<std::mutex> lk(pmu);
                            partials = json::array();
                        } else if (ev.kind == "early") {
                            if (o.early) stream.early(ev.pcm.data(), ev.pcm.size());
                        } else if (ev.kind == "resume") {
                            if (o.early) stream.resume();
                        } else if (ev.kind == "final") {
                            act = -1;
                            Row row;
                            row.seg = &seg;
                            row.j = seg.info;
                            row.j["round"] = round;
                            if (seg.too_short || ev.pcm.empty()) {
                                // the session drops it as "empty speech": no ASR call
                                stream.cancel();
                                row.j["skipped"] = "too_short";
                            } else {
                                const double call_late = ms_between(tk, Clock::now());
                                eb::AsrResult res;
                                const bool ok = stream.final(ev.pcm.data(), ev.pcm.size(), res);
                                const Clock::time_point tt = Clock::now();
                                const double l_final = ms_between(tk, tt);
                                const eb::AsrStreamStats ss = stream.stats();
                                row.asr = true;
                                row.text = res.text;
                                row.j["ok"] = ok;
                                row.j["l_final_ms"] = r1(l_final);
                                if (!seg.vad_floor_ms.is_null()) {
                                    // bench_gateway.py:373-374 floors "ASR after endpoint (est.)" at 0
                                    const double l_gw = seg.vad_floor_ms.get<double>() + l_final;
                                    row.j["l_gw_ms"] = r1(std::max(0.0, l_gw));
                                    row.j["l_gw_raw_ms"] = r1(l_gw);
                                }
                                row.j["final_call_late_ms"] = r1(call_late);
                                row.j["final_call_ms"] = r1(ss.final_call_ms);
                                row.j["reused_early"] = ss.final_reused_early;
                                if (ss.final_reused_early) row.j["early_lead_ms"] = r1(ss.early_lead_ms);
                                row.j["text"] = res.text;
                                row.j["n_gen"] = res.tokens.size();
                                row.j["eos"] = res.eos;
                                row.j["final_draft_len"] = ss.final_draft_len;
                                row.j["final_stats"] = stats_json(ss.final_stats);
                                row.j["n_partial"] = ss.n_partial;
                                row.j["n_partial_cancelled"] = ss.n_partial_cancelled;
                                row.j["partial_ms"] = ss.partial_ms;
                                row.j["n_early"] = ss.n_early;
                                row.j["n_early_cancelled"] = ss.n_early_cancelled;
                                row.j["n_early_done_at_resume"] = ss.n_early_done_at_resume;
                                row.j["n_tie_reruns"] = ss.n_tie_reruns;
                                row.j["cancel_ms"] = ss.cancel_ms;
                                row.j["start_delay_ms"] = ss.start_delay_ms;
                                std::lock_guard<std::mutex> lk(pmu);
                                row.j["partials"] = partials;
                            }
                            rows.push_back(std::move(row));  // printed after the stream: no I/O in the timed loop
                            late_row = (int) rows.size() - 1;
                        }
                    }
                    if (act >= 0) {
                        // the segment so far: the live buffer up to the current stream offset (TlSeg::live)
                        const TlSeg & seg = s.segs[(size_t) act];
                        const size_t off = kAppendSamples * (k + 1);
                        const size_t upto = std::min(seg.live.size(), seg.carry + (off <= seg.fstart ? 0 : off - seg.fstart));
                        if (upto > 0) stream.audio(seg.live.data(), upto);
                    }
                }
                if (act >= 0) stream.cancel();  // unterminated segment
                stream.wait_idle();
                for (size_t r = first_row; r < rows.size(); r++) {
                    rows[r].j["append_late_after_ms"] = r1(rows[r].late_after_ms);
                    printf("%s\n", dump(rows[r].j).c_str());
                }
                fflush(stdout);
                std::this_thread::sleep_for(std::chrono::milliseconds(300));
            }
        }
    }
    const double t_replay1 = now_s();

    // offline, after the real-time replay: T_full (sequential, no draft) and a fresh fast pass
    // (no draft) on each final PCM; their texts against the streamed final text
    std::vector<double> t_full, t_fresh;
    int n_asr = 0, same_fresh = 0, same_seq = 0, same_round0 = 0, n_later_rounds = 0, fresh_reruns = 0;
    std::map<std::string, std::string> round0_text;
    for (Row & row : rows) {
        if (!row.asr) continue;
        n_asr++;
        const std::vector<int16_t> & pcm = row.seg->final_pcm;
        eb::AsrRequest fr = req;
        fr.fast = true;
        fr.draft = nullptr;
        eb::AsrResult fres, sres;
        eb::AsrStats fst, sst;
        if (!asr.transcribe(pcm.data(), pcm.size(), fr, fres, &fst)) return 1;
        eb::AsrRequest sr = req;
        sr.fast = false;
        if (!asr.transcribe(pcm.data(), pcm.size(), sr, sres, &sst)) return 1;
        t_full.push_back(sst.total_ms);
        t_fresh.push_back(fst.total_ms);
        fresh_reruns += fst.tie_rerun;
        same_fresh += fres.text == row.text;
        same_seq += sres.text == row.text;
        row.j["t_full_ms"] = r1(sst.total_ms);
        row.j["fresh_fast_ms"] = r1(fst.total_ms);
        row.j["fresh_fast_tie_rerun"] = fst.tie_rerun;
        row.j["same_text_fresh_fast"] = fres.text == row.text;
        row.j["same_text_seq"] = sres.text == row.text;
        if (fres.text != row.text) row.j["fresh_fast_text"] = fres.text;
        if (sres.text != row.text) row.j["seq_text"] = sres.text;
        const std::string key = row.j["wav_id"].get<std::string>() + "/" + std::to_string(row.j["segment"].get<int>());
        if (row.j["round"].get<int>() == 0) {
            round0_text[key] = row.text;
        } else {
            n_later_rounds++;
            same_round0 += round0_text[key] == row.text;
        }
    }
    const double t_offline1 = now_s();

    if (!o.rows_out.empty()) {
        FILE * f = fopen(o.rows_out.c_str(), "w");
        if (!f) {
            fprintf(stderr, "cannot write %s\n", o.rows_out.c_str());
            return 1;
        }
        for (const Row & row : rows) fprintf(f, "%s\n", dump(row.j).c_str());
        fclose(f);
    }

    std::vector<double> l_final, l_final_reused, l_final_fresh, l_final_first, l_gw, l_gw_raw, cancel_ms, start_delay,
        partial_ms, n_partial, early_lead, final_call_late;
    int n_reused = 0, n_ok = 0, n_partial_total = 0, n_partial_cancelled = 0, n_skipped = 0, n_early_cancelled = 0,
        n_early_done_at_resume = 0, n_after_final = 0, n_tie_reruns = 0;
    json final_reruns = json::array();  // segments whose final transcript came from a tie-guard re-run
    for (const Row & row : rows) {
        if (!row.asr) {
            n_skipped++;
            continue;
        }
        const json & j = row.j;
        const double lf = j["l_final_ms"].get<double>();
        l_final.push_back(lf);
        (j["reused_early"].get<bool>() ? l_final_reused : l_final_fresh).push_back(lf);
        if (j["after_final_in_stream"].get<bool>()) {
            n_after_final++;
        } else {
            l_final_first.push_back(lf);
        }
        if (j.contains("l_gw_ms")) l_gw.push_back(j["l_gw_ms"].get<double>());
        if (j.contains("l_gw_raw_ms")) l_gw_raw.push_back(j["l_gw_raw_ms"].get<double>());
        n_reused += j["reused_early"].get<bool>();
        n_ok += j["ok"].get<bool>();
        if (j.contains("early_lead_ms")) early_lead.push_back(j["early_lead_ms"].get<double>());
        final_call_late.push_back(j["final_call_late_ms"].get<double>());
        for (const double x : j["cancel_ms"]) cancel_ms.push_back(x);
        for (const double x : j["start_delay_ms"]) start_delay.push_back(x);
        for (const double x : j["partial_ms"]) partial_ms.push_back(x);
        n_partial.push_back(j["n_partial"].get<double>());
        n_partial_total += j["n_partial"].get<int>();
        n_partial_cancelled += j["n_partial_cancelled"].get<int>();
        n_early_cancelled += j["n_early_cancelled"].get<int>();
        n_early_done_at_resume += j["n_early_done_at_resume"].get<int>();
        n_tie_reruns += j["n_tie_reruns"].get<int>();
        if (j["final_stats"]["tie_rerun"].get<bool>()) {
            final_reruns.push_back({{"wav_id", j["wav_id"]}, {"segment", j["segment"]}, {"round", j["round"]},
                                    {"min_margin", j["final_stats"]["min_margin"]}, {"l_final_ms", j["l_final_ms"]},
                                    {"fast_ms_discarded", r1(j["final_stats"]["fast_ms_discarded"].get<double>())}});
        }
    }
    const std::string lname = o.early ? "l_final_ms" : "l_nolead_ms";
    json sum = {{"timeline", o.timeline}, {"mode", o.early ? "early" : "nolead"}, {"rounds", o.rounds},
                {"streams", streams.size()}, {"segments", n_segs}, {"asr_segments", n_asr}, {"skipped_too_short", n_skipped},
                {"ok", n_ok}, {lname, dist(l_final)}, {lname + "_no_prior_final", dist(l_final_first)},
                {"segments_after_final_in_stream", n_after_final},
                {"vad_modelling", "idle VAD for every segment; after_final_in_stream segments are not modelled as "
                                  "half duplex (dropped) or full duplex (playback thresholds)"},
                {"l_gw_ms", dist(l_gw)}, {"l_gw_raw_ms", dist(l_gw_raw)},
                {"l_final_ms_reused", dist(l_final_reused)}, {"l_final_ms_not_reused", dist(l_final_fresh)},
                {"early_reused", n_reused}, {"early_reuse_rate", n_asr ? (double) n_reused / n_asr : 0.0},
                {"early_lead_ms", dist(early_lead)}, {"final_call_late_ms", dist(final_call_late)},
                {"cancel_ms", dist(cancel_ms)}, {"early_cancelled", n_early_cancelled},
                {"early_done_at_resume", n_early_done_at_resume}, {"start_delay_ms", dist(start_delay)},
                {"partials", n_partial_total}, {"partials_cancelled", n_partial_cancelled},
                {"partials_per_segment", dist(n_partial)}, {"partial_ms", dist(partial_ms)},
                {"t_full_ms", dist(t_full)}, {"fresh_fast_ms", dist(t_fresh)},
                {"same_text_fresh_fast", same_fresh}, {"same_text_seq", same_seq},
                {"tie_margin", req.tie_margin}, {"final_tie_reruns", final_reruns.size()},
                {"final_tie_rerun_segments", final_reruns}, {"tie_reruns_all_passes", n_tie_reruns},
                {"fresh_fast_tie_reruns", fresh_reruns},
                {"later_rounds", n_later_rounds}, {"same_text_as_round0", same_round0},
                {"append_late_ms", dist(late_ms)}, {"appends_late_over_10ms", late_worst},
                {"partial_every_ms", o.partial_every_ms},
                {"audio_feed", "live buffer: carry + stream[final PCM start, offset) up to the final event"},
                {"max_new_tokens", req.max_new_tokens}, {"language", req.language}, {"context", req.context},
                {"load_ms", load_ms}, {"replay_s", t_replay1 - t_replay0}, {"offline_s", t_offline1 - t_replay1}};
    if (tts_load) {
        sum["tts"] = tts.stats(t_replay0, t_replay1);
        sum["tts_offline"] = tts.stats(t_replay1, t_offline1);
        sum["tts"]["lead_s"] = kTtsLeadS;
        sum["tts"]["text"] = kTtsLoadText;
    }
    tts.stop();
    printf("%s\n", dump({{"summary", sum}}).c_str());
    fflush(stdout);
    return (tts_load && tts.failed()) || n_ok != n_asr ? 1 : 0;
}

// ---- AsrStream API selftest: the call sequences the VAD timelines do not produce -------------------

int stream_selftest(eb::Asr & asr, const std::string & wav_path, const eb::AsrRequest & req) {
    std::vector<float> f;
    if (!eb::read_wav16_mono(wav_path, f)) return 1;
    std::vector<int16_t> pcm(f.size());
    for (size_t i = 0; i < f.size(); i++) pcm[i] = (int16_t) std::lrint(f[i] * 32768.0f);  // exact: f = s16 / 32768
    const size_t N = pcm.size() - pcm.size() % kAppendSamples;
    const std::vector<size_t> L = {N / 4 - N / 4 % kAppendSamples, N / 2 - N / 2 % kAppendSamples,
                                   N * 3 / 4 - N * 3 / 4 % kAppendSamples, N};
    // references: sequential passes (the transcript's definition), before any stream exists (then only
    // its worker calls asr)
    std::map<size_t, std::string> ref;
    std::map<size_t, std::vector<int32_t>> ref_tok;
    for (const size_t n : L) {
        eb::AsrRequest r = req;
        r.fast = false;
        r.draft = nullptr;
        eb::AsrResult res;
        if (!asr.transcribe(pcm.data(), n, r, res)) return 1;
        ref[n] = res.text;
        ref_tok[n] = res.tokens;
        printf("%s\n", dump({{"ref_samples", n}, {"text", res.text}}).c_str());
    }
    const size_t A = L[2];
    int fails = 0;
    auto check = [&](bool ok, const std::string & what, const json & extra = json::object()) {
        printf("%s %s %s\n", ok ? "ok  " : "FAIL", what.c_str(), extra.empty() ? "" : dump(extra).c_str());
        fflush(stdout);
        fails += !ok;
    };
    // the tie guard on the Asr: per length a fast pass with the previous length's tokens as draft (none
    // for the first), the guard off, tiny and huge.  Tiny never re-runs and gives the unguarded result;
    // huge always re-runs and gives exactly the sequential pass (whose stats it then reports).
    std::vector<int32_t> prev;
    for (const size_t n : L) {
        eb::AsrRequest r = req;
        r.fast = true;
        r.draft = prev.empty() ? nullptr : &prev;
        eb::AsrResult off, tiny, huge;
        eb::AsrStats s_off, s_tiny, s_huge;
        r.tie_margin = 0;
        if (!asr.transcribe(pcm.data(), n, r, off, &s_off)) return 1;
        r.tie_margin = 1e-6f;
        if (!asr.transcribe(pcm.data(), n, r, tiny, &s_tiny)) return 1;
        r.tie_margin = 1e30f;
        if (!asr.transcribe(pcm.data(), n, r, huge, &s_huge)) return 1;
        check(!s_off.tie_rerun && !s_tiny.tie_rerun && tiny.tokens == off.tokens && tiny.text == off.text,
              "tie guard: a tiny margin never re-runs", {{"samples", n}, {"draft", prev.size()},
                                                         {"min_margin", s_off.min_margin}, {"same_as_seq", off.tokens == ref_tok[n]}});
        check(s_huge.tie_rerun && huge.tokens == ref_tok[n] && huge.text == ref[n] && s_huge.n_draft == 0,
              "tie guard: a huge margin always re-runs and gives the sequential pass",
              {{"samples", n}, {"fast_ms_discarded", r1(s_huge.fast_ms_discarded)}, {"total_ms", r1(s_huge.total_ms)}});
        prev = off.tokens;
    }
    // a deadlock must not hang the job
    std::atomic<bool> done{false};
    std::thread watchdog([&] {
        for (int i = 0; i < 1800 && !done.load(); i++) std::this_thread::sleep_for(std::chrono::milliseconds(100));
        if (!done.load()) {
            fprintf(stderr, "stream selftest: no progress for 180 s (deadlock?)\n");
            std::_Exit(3);
        }
    });
    {
        eb::AsrStream s(asr);
        eb::AsrResult res;
        s.begin(req);
        bool ok = s.final(pcm.data(), N, res);
        check(ok && res.text == ref[N] && !s.stats().final_reused_early, "final without early or partial",
              {{"text", res.text}});

        s.begin(req);
        for (size_t n = kAppendSamples; n <= N; n += kAppendSamples) {
            s.audio(pcm.data(), n);
            std::this_thread::sleep_for(std::chrono::microseconds(1000));  // 20x real time
        }
        ok = s.final(pcm.data(), N, res);
        check(ok && res.text == ref[N] && s.stats().n_partial >= 1, "partials then final (no early)",
              {{"n_partial", s.stats().n_partial}, {"n_partial_cancelled", s.stats().n_partial_cancelled},
               {"draft_len", s.stats().final_draft_len}});

        s.begin(req);
        s.early(pcm.data(), N);
        ok = s.final(pcm.data(), N, res);
        check(ok && res.text == ref[N] && s.stats().final_reused_early, "early then final on the same PCM (reused)");

        // the tie guard in the stream: with a huge margin the speculative pass (whose result the final
        // reuses) re-runs on the sequential path, the partials before it do not
        eb::AsrRequest hreq = req;
        hreq.tie_margin = 1e30f;
        s.begin(hreq);
        for (size_t n = kAppendSamples; n <= N; n += kAppendSamples) {
            s.audio(pcm.data(), n);
            std::this_thread::sleep_for(std::chrono::microseconds(1000));
        }
        s.early(pcm.data(), N);
        ok = s.final(pcm.data(), N, res);
        const eb::AsrStreamStats gs = s.stats();
        check(ok && res.tokens == ref_tok[N] && res.text == ref[N] && gs.final_reused_early && gs.final_stats.tie_rerun &&
              gs.n_tie_reruns == 1 && gs.n_partial >= 1, "tie guard in the stream: the speculative pass re-runs, partials do not",
              {{"n_partial", gs.n_partial}, {"n_partial_cancelled", gs.n_partial_cancelled}, {"n_tie_reruns", gs.n_tie_reruns},
               {"draft_len", gs.final_draft_len}});

        s.begin(req);
        s.early(pcm.data(), A);
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
        s.resume();
        ok = s.final(pcm.data(), N, res);
        check(ok && res.text == ref[N] && !s.stats().final_reused_early, "early, resume, final on longer PCM",
              {{"early_cancelled", s.stats().n_early_cancelled}, {"cancel_ms", s.stats().cancel_ms},
               {"draft_len", s.stats().final_draft_len}});

        s.begin(req);
        s.early(pcm.data(), N);
        s.cancel();
        s.begin(req);
        ok = s.final(pcm.data(), A, res);
        check(ok && res.text == ref[A], "early, cancel, then a new segment");

        s.begin(req);
        s.audio(pcm.data(), L[1]);  // starts a partial
        s.begin(req);               // drops it mid-pass
        ok = s.final(pcm.data(), A, res);
        check(ok && res.text == ref[A], "begin during a partial");

        s.begin(req);
        std::thread canceller([&] {
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
            s.cancel();
        });
        ok = s.final(pcm.data(), N, res);
        canceller.join();
        check((ok && res.text == ref[N]) || (!ok && res.cancelled), "cancel() from another thread during final()",
              {{"returned", ok}, {"cancelled", res.cancelled}});
        s.begin(req);
        ok = s.final(pcm.data(), A, res);
        check(ok && res.text == ref[A], "usable after a cancelled final");

        // final() off the intake thread: the next segment's begin() (and its passes) on another thread
        // while final() waits must not drop the transcript, whether final() runs its own pass or waits
        // for the speculative pass it reuses
        for (const bool with_early : {false, true}) {
            s.begin(req);
            if (with_early) s.early(pcm.data(), N);
            eb::AsrResult res2;
            bool ok2 = false;
            std::thread intake([&] {
                std::this_thread::sleep_for(std::chrono::milliseconds(10));
                s.begin(req);
                if (with_early) s.early(pcm.data(), A);
                ok2 = s.final(pcm.data(), A, res2);
            });
            ok = s.final(pcm.data(), N, res);
            intake.join();
            check(ok && res.text == ref[N] && ok2 && res2.text == ref[A],
                  with_early ? "begin/early/final of the next segment on another thread during a reused final()"
                             : "begin/final of the next segment on another thread during final()",
                  {{"first_ok", ok}, {"first_cancelled", res.cancelled}, {"second_ok", ok2}});
        }

        // segment tokens (phase 3 interface review F2): a final() given a token that a cancel() or a
        // later begin() retired returns cancelled at once and touches nothing
        {
            const uint64_t t1 = s.begin(req);
            s.cancel();
            eb::AsrResult r1st, r2st;
            const bool s1 = s.final(pcm.data(), A, r1st, t1);  // retired by cancel()
            const uint64_t t2 = s.begin(req);
            const uint64_t t3 = s.begin(req);
            const bool s2 = s.final(pcm.data(), A, r2st, t2);  // retired by a later begin()
            ok = s.final(pcm.data(), A, res, t3);
            check(t1 > 0 && t2 > t1 && t3 > t2 && !s1 && r1st.cancelled && !s2 && r2st.cancelled && ok && res.text == ref[A],
                  "segment token: retired by cancel() or a later begin(); the current token works like 0",
                  {{"tokens", json::array({t1, t2, t3})}});
        }
        // the superseded reader (gateway): session A's segment, cancel() (A's close), session B's segment
        // with its speculative pass queued behind a final pass another thread waits for (or running, if
        // that thread was late), then A's late final().  It must leave B's pass alone, so B's final()
        // reuses it; without the check it dropped B's queued job while spec_ stayed Queued, and B's
        // final() waited for that job forever.
        {
            const uint64_t ta = s.begin(req);
            s.cancel();
            const uint64_t tb0 = s.begin(req);
            eb::AsrResult fres;
            bool fok = false;
            std::thread fin([&] { fok = s.final(pcm.data(), N, fres, tb0); });
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
            const uint64_t tb = s.begin(req);  // fin's pass is kept if it got in first, else fin is refused
            const uint64_t idq = s.early(pcm.data(), A);
            eb::AsrResult stale, res2;
            const auto ts = Clock::now();
            const bool sok = s.final(pcm.data(), N, stale, ta);
            const double stale_ms = ms_between(ts, Clock::now());
            const bool ok2 = s.final(pcm.data(), A, res2, tb);
            fin.join();
            const eb::AsrStreamStats st = s.stats();
            check(idq > 0 && !sok && stale.cancelled && ok2 && res2.text == ref[A] && st.final_reused_early &&
                  st.n_early == 1 && ((fok && fres.text == ref[N]) || (!fok && fres.cancelled)),
                  "segment token: a superseded caller's late final() leaves the new segment's speculative pass alone",
                  {{"stale_ms", r1(stale_ms)}, {"other_final_ok", fok}, {"other_final_cancelled", fres.cancelled},
                   {"reused", st.final_reused_early}});
        }
        s.wait_idle();
    }
    {
        // the early callback (phase 3 plan §3.2): exactly once for a speculative pass that ended Done
        // with no final() owning it; never for a resumed, cancelled, replaced, next-segment or
        // final()-owned pass; a throwing callback (either kind) is logged and swallowed.  A pass on
        // N samples takes far longer than the microseconds between early() and the call after it,
        // so "while it runs" below is not a race in practice; the "queued" cases keep the speculative
        // job behind a final pass another thread waits for (as the next-segment cases above do).
        eb::AsrStream s(asr);
        std::mutex cmu;
        std::vector<std::pair<uint64_t, std::string>> calls;
        std::thread::id cb_thread;
        const std::thread::id main_thread = std::this_thread::get_id();
        s.set_early_callback([&](uint64_t id, const eb::AsrResult & r) {
            std::lock_guard<std::mutex> lk(cmu);
            calls.push_back({id, r.text});
            cb_thread = std::this_thread::get_id();
        });
        auto n_calls = [&](uint64_t id) {
            std::lock_guard<std::mutex> lk(cmu);
            int c = 0;
            for (const auto & p : calls) c += p.first == id;
            return c;
        };
        auto text_of = [&](uint64_t id) {
            std::lock_guard<std::mutex> lk(cmu);
            for (const auto & p : calls) if (p.first == id) return p.second;
            return std::string();
        };
        eb::AsrResult res;

        s.begin(req);
        const uint64_t id1 = s.early(pcm.data(), N);
        s.wait_idle();  // returns only after the callback returned: the pass stays "running" until then
        const int c1 = n_calls(id1);
        const uint64_t id1b = s.early(pcm.data(), N);  // same PCM: a no-op returning the same id
        s.wait_idle();
        bool ok = s.final(pcm.data(), N, res);
        s.wait_idle();
        bool on_worker;
        {
            std::lock_guard<std::mutex> lk(cmu);
            on_worker = cb_thread != std::thread::id() && cb_thread != main_thread;
        }
        check(id1 > 0 && c1 == 1 && id1b == id1 && n_calls(id1) == 1 && text_of(id1) == ref[N] && on_worker && ok &&
              res.text == ref[N] && s.stats().final_reused_early,
              "early callback: exactly once for a finished early pass no final() owns (repeat early: same id, no call)",
              {{"id", id1}, {"repeat_id", id1b}, {"calls", n_calls(id1)}, {"on_worker", on_worker}, {"text", text_of(id1)}});

        int resumed_fired = 0;
        json resumed_stats = json::array();
        for (int attempt = 0; attempt < 3; attempt++) {
            s.begin(req);
            const uint64_t id = s.early(pcm.data(), N);
            s.resume();  // while the pass runs (or before it started)
            s.wait_idle();
            resumed_fired += n_calls(id);
            resumed_stats.push_back({{"early_cancelled", s.stats().n_early_cancelled},
                                     {"done_at_resume", s.stats().n_early_done_at_resume}});
        }
        check(resumed_fired == 0, "early callback: never for a resumed pass (3 runs)",
              {{"fired", resumed_fired}, {"stats", resumed_stats}});

        {
            s.begin(req);
            eb::AsrResult fres;
            bool fok = false;
            std::thread fin([&] { fok = s.final(pcm.data(), N, fres); });
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
            s.begin(req);
            const uint64_t idq = s.early(pcm.data(), A);  // queued behind the final pass
            s.resume();
            fin.join();
            s.wait_idle();
            check(n_calls(idq) == 0 && fok && fres.text == ref[N], "early callback: never for a resumed queued pass",
                  {{"fired", n_calls(idq)}, {"final_ok", fok}});
        }

        s.begin(req);
        const uint64_t idc = s.early(pcm.data(), N);
        s.cancel();
        s.wait_idle();
        check(n_calls(idc) == 0, "early callback: never for a pass cancel() dropped while it ran", {{"fired", n_calls(idc)}});

        {
            s.begin(req);
            eb::AsrResult fres;
            bool fok = false;
            std::thread fin([&] { fok = s.final(pcm.data(), N, fres); });
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
            s.begin(req);
            const uint64_t idq = s.early(pcm.data(), A);  // queued behind the final pass
            s.cancel();                                  // drops both
            fin.join();
            s.wait_idle();
            check(n_calls(idq) == 0 && ((fok && fres.text == ref[N]) || (!fok && fres.cancelled)),
                  "early callback: never for a queued pass cancel() dropped",
                  {{"fired", n_calls(idq)}, {"final_ok", fok}, {"final_cancelled", fres.cancelled}});
        }

        s.begin(req);
        const uint64_t ida = s.early(pcm.data(), A);
        const uint64_t idn = s.early(pcm.data(), N);  // replaces the speculative pass on A
        s.wait_idle();
        check(ida != idn && n_calls(ida) == 0 && n_calls(idn) == 1 && text_of(idn) == ref[N],
              "early callback: never for a pass a newer early() replaced; once for the newer one",
              {{"replaced_fired", n_calls(ida)}, {"newer_fired", n_calls(idn)}});
        ok = s.final(pcm.data(), N, res);
        check(ok && res.text == ref[N] && s.stats().final_reused_early && n_calls(idn) == 1,
              "early callback: a final() after the call reuses the pass and adds no call");

        s.begin(req);
        const uint64_t idg = s.early(pcm.data(), N);
        s.begin(req);  // next segment while the pass runs: a stale generation
        s.wait_idle();
        check(n_calls(idg) == 0, "early callback: never for a pass of a previous segment (begin() meanwhile)",
              {{"fired", n_calls(idg)}});

        s.begin(req);
        const uint64_t ido = s.early(pcm.data(), N);
        ok = s.final(pcm.data(), N, res);  // takes the pass over while it is queued or running
        s.wait_idle();
        check(n_calls(ido) == 0 && ok && res.text == ref[N] && s.stats().final_reused_early,
              "early callback: not when a final() already owns the pass", {{"fired", n_calls(ido)}});

        {
            s.begin(req);
            eb::AsrResult fres, res2;
            bool fok = false;
            std::thread fin([&] { fok = s.final(pcm.data(), N, fres); });
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
            s.begin(req);
            const uint64_t idq = s.early(pcm.data(), A);  // queued behind the final pass
            const bool ok2 = s.final(pcm.data(), A, res2);  // takes the queued speculative pass over
            fin.join();
            s.wait_idle();
            check(n_calls(idq) == 0 && fok && fres.text == ref[N] && ok2 && res2.text == ref[A],
                  "early callback: not when a final() took the queued pass over", {{"fired", n_calls(idq)}});
        }

        s.set_early_callback([](uint64_t, const eb::AsrResult &) { throw std::runtime_error("selftest early throw"); });
        s.begin(req);
        s.early(pcm.data(), N);
        s.wait_idle();
        ok = s.final(pcm.data(), N, res);
        check(ok && res.text == ref[N] && s.stats().final_reused_early,
              "a throwing early callback is logged and swallowed (stream still usable)");
        s.set_early_callback(nullptr);

        int n_partial_cb = 0;
        s.set_partial_callback([&](const std::string &, const std::vector<int32_t> &) {
            n_partial_cb++;
            throw std::runtime_error("selftest partial throw");
        });
        s.begin(req);
        for (size_t n = kAppendSamples; n <= N; n += kAppendSamples) {
            s.audio(pcm.data(), n);
            std::this_thread::sleep_for(std::chrono::microseconds(1000));
        }
        ok = s.final(pcm.data(), N, res);
        s.wait_idle();
        check(ok && res.text == ref[N] && n_partial_cb >= 1,
              "a throwing partial callback is logged and swallowed (stream still usable)", {{"partial_calls", n_partial_cb}});
        s.set_partial_callback(nullptr);
    }
    {
        const auto t0 = Clock::now();
        Clock::time_point t1;
        {
            eb::AsrStream s(asr);
            s.begin(req);
            s.early(pcm.data(), N);
            std::this_thread::sleep_for(std::chrono::milliseconds(15));
            t1 = Clock::now();
        }
        check(true, "destructor during a pass", {{"destroy_ms", r1(ms_between(t1, Clock::now()))},
                                                 {"total_ms", r1(ms_between(t0, Clock::now()))}});
    }
    {
        // fuzz: one thread feeds audio() of random lengths, the other runs random segments
        eb::AsrStream s(asr);
        std::atomic<bool> stop{false};
        uint32_t seed = 7;
        auto rnd = [](uint32_t & x) { x = x * 1664525u + 1013904223u; return x >> 8; };
        std::thread feeder([&] {
            uint32_t x = 99;
            while (!stop.load()) {
                s.audio(pcm.data(), L[rnd(x) % L.size()]);
                std::this_thread::sleep_for(std::chrono::milliseconds(2));
            }
        });
        int n_ok = 0, n_cancelled = 0, n_reused = 0, n_mismatch = 0;
        for (int it = 0; it < 80; it++) {
            s.begin(req);
            const size_t fin = L[rnd(seed) % L.size()];
            const uint32_t op = rnd(seed) % 5;
            if (op == 1 || op == 2) s.early(pcm.data(), op == 1 ? fin : L[rnd(seed) % L.size()]);
            if (op == 2) {
                std::this_thread::sleep_for(std::chrono::milliseconds(rnd(seed) % 40));
                s.resume();
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(rnd(seed) % 60));
            std::thread canceller;
            if (op == 4) {
                canceller = std::thread([&, d = rnd(seed) % 50] {
                    std::this_thread::sleep_for(std::chrono::milliseconds(d));
                    s.cancel();
                });
            }
            eb::AsrResult res;
            const bool ok = s.final(pcm.data(), fin, res);
            if (canceller.joinable()) canceller.join();
            if (ok) {
                n_ok++;
                n_reused += s.stats().final_reused_early;
                if (res.text != ref[fin]) {
                    n_mismatch++;
                    printf("%s\n", dump({{"fuzz_mismatch", it}, {"op", op}, {"samples", fin}, {"text", res.text},
                                         {"ref", ref[fin]}}).c_str());
                }
            } else {
                n_cancelled += res.cancelled;
                if (!res.cancelled || op != 4) {
                    check(false, "fuzz: final failed without a cancel", {{"it", it}, {"op", op}});
                }
            }
        }
        stop = true;
        feeder.join();
        s.wait_idle();
        check(n_mismatch == 0, "fuzz: 80 segments, results equal the sequential pass",
              {{"ok", n_ok}, {"cancelled", n_cancelled}, {"reused", n_reused}, {"mismatch", n_mismatch}});
    }
    done = true;
    watchdog.join();
    printf("%s\n", dump({{"stream_selftest", wav_path}, {"fails", fails}}).c_str());
    return fails ? 1 : 0;
}

void usage() {
    fprintf(stderr,
        "usage: echobridge-asr-bench --model T.gguf --mmproj M.gguf [--cpu] [--threads N] [--no-warmup]\n"
        "  CER:      --manifest M.jsonl --hyp-out H.jsonl [--language L] [--context S | --hotwords \"a|b\"]\n"
        "            [--max-new vllm|N] [--path fast|seq] [--draft-cut-ms N] [--full-draft] [--step-margins]\n"
        "            [--tie-margin X] [--soak SECONDS]\n"
        "            [--tts-talker TT.gguf --tts-mmproj TM.gguf --tts-voice-file V.json]\n"
        "  latency:  --stream --timeline TL.jsonl [--stream-out ROWS.jsonl] [--partial-every-ms N] [--no-early]\n"
        "            [--rounds R] [--limit-streams N] [--max-new N] [--tie-margin X] [--language L]\n"
        "            [--context S | --hotwords \"a|b\"]\n"
        "            [--tts-talker TT.gguf --tts-mmproj TM.gguf --tts-voice-file V.json]\n"
        "  AsrStream API selftest: --stream-selftest WAV\n"
        "  parity:   --parity-dir OUT --wav-dir DIR --ids a,b,... [--variant NAME=LANGUAGE|CONTEXT]... [--max-new vllm|N]\n"
        "  selftest: --selftest cases.json\n");
}

}  // namespace

int main(int argc, char ** argv) {
    eb::AsrParams params;
    std::string manifest, hyp_out, parity_dir, wav_dir, ids_arg, selftest_path, path = "fast";
    std::string language = "Chinese", context, hotwords, max_new;
    std::vector<std::string> variant_args;
    eb::TtsParams tts_params;
    std::string tts_voice_file;
    double soak_s = 0, draft_cut_ms = 1000;
    bool full_draft = false, step_margins = false, stream = false;
    StreamOpts sopts;
    std::string stream_selftest_wav;

    for (int i = 1; i < argc; i++) {
        const std::string a = argv[i];
        auto next = [&]() -> std::string {
            if (i + 1 >= argc) { usage(); exit(1); }
            return argv[++i];
        };
        if (a == "--model") params.model_path = next();
        else if (a == "--mmproj") params.mmproj_path = next();
        else if (a == "--cpu") params.gpu = false;
        else if (a == "--threads") params.n_threads = std::stoi(next());
        else if (a == "--no-warmup") params.warmup = false;
        else if (a == "--manifest") manifest = next();
        else if (a == "--hyp-out") hyp_out = next();
        else if (a == "--language") language = next();
        else if (a == "--context") context = next();
        else if (a == "--hotwords") hotwords = next();
        else if (a == "--max-new") max_new = next();
        else if (a == "--path") path = next();
        else if (a == "--parity-dir") parity_dir = next();
        else if (a == "--wav-dir") wav_dir = next();
        else if (a == "--ids") ids_arg = next();
        else if (a == "--variant") variant_args.push_back(next());
        else if (a == "--selftest") selftest_path = next();
        else if (a == "--soak") soak_s = std::stod(next());
        else if (a == "--draft-cut-ms") draft_cut_ms = std::stod(next());
        else if (a == "--full-draft") full_draft = true;
        else if (a == "--step-margins") step_margins = true;
        else if (a == "--tie-margin") params.tie_margin = std::stof(next());
        else if (a == "--tts-talker") tts_params.talker_path = next();
        else if (a == "--tts-mmproj") tts_params.mmproj_path = next();
        else if (a == "--tts-voice-file") tts_voice_file = next();
        else if (a == "--stream") stream = true;
        else if (a == "--timeline") sopts.timeline = next();
        else if (a == "--stream-out") sopts.rows_out = next();
        else if (a == "--partial-every-ms") sopts.partial_every_ms = std::stoi(next());
        else if (a == "--no-early") sopts.early = false;
        else if (a == "--rounds") sopts.rounds = std::stoi(next());
        else if (a == "--limit-streams") sopts.limit_streams = std::stoi(next());
        else if (a == "--stream-selftest") stream_selftest_wav = next();
        else { usage(); return 1; }
    }
    if (!selftest_path.empty()) {
        return selftest(selftest_path);
    }
    const bool cer = !manifest.empty(), parity = !parity_dir.empty(), sst = !stream_selftest_wav.empty();
    const bool tts_load = !tts_params.talker_path.empty();
    if (params.model_path.empty() || params.mmproj_path.empty() || (int) cer + (int) parity + (int) stream + (int) sst != 1 ||
        (cer && hyp_out.empty()) || (parity && (wav_dir.empty() || ids_arg.empty())) ||
        (stream && (sopts.timeline.empty() || sopts.rounds < 1)) ||
        (tts_load && (!(cer || stream) || tts_params.mmproj_path.empty() || tts_voice_file.empty())) ||
        (soak_s > 0 && !cer)) {
        usage();
        return 1;
    }
    if (path != "seq" && path != "fast") {
        usage();
        return 1;
    }
    const bool fast = path == "fast";
    if (full_draft && !fast) {
        fprintf(stderr, "--full-draft needs --path fast\n");
        return 1;
    }
    if (!hotwords.empty()) {
        if (!context.empty()) { usage(); return 1; }
        context = eb::asr_context_from_hotwords(split(hotwords, '|'));
    }
    params.capture_mel = parity;
    if (cer) {
        // An empty manifest leaves the pass loop below with no item to end it (it spun at 100 % CPU forever,
        // p3_tts_runaway/VERIFY.md): refuse it before any model is loaded.
        std::ifstream mf(manifest);
        if (!mf) {
            fprintf(stderr, "cannot open %s\n", manifest.c_str());
            return 1;
        }
        size_t n_rows = 0;
        for (std::string line; std::getline(mf, line);) {
            n_rows += line.find_first_not_of(" \t\r") != std::string::npos;
        }
        if (n_rows == 0) {
            fprintf(stderr, "%s lists no file\n", manifest.c_str());
            return 1;
        }
    }

    const auto t_load = std::chrono::steady_clock::now();
    eb::Asr asr;
    if (!asr.load(params)) return 1;
    const double load_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_load).count();
    printf("%s\n", dump({{"load_ms", load_ms}, {"warmup", params.warmup}, {"gpu", params.gpu},
                         {"model", params.model_path}, {"mmproj", params.mmproj_path},
                         {"tie_margin", params.tie_margin}}).c_str());
    fflush(stdout);

    if (sst) {
        eb::AsrRequest req;
        req.language = language;
        req.context = context;
        return stream_selftest(asr, stream_selftest_wav, req);
    }

    if (stream) {
        // the gateway's request: forced language, its context, max_completion_tokens 192 (params default)
        eb::AsrRequest req;
        req.language = language;
        req.context = context;
        req.max_new_tokens = max_new.empty() ? -1 : parse_max_new(max_new);
        req.tie_margin = params.tie_margin;  // AsrStream: speculative and final passes
        return stream_bench(asr, sopts, req, tts_load, tts_params, tts_voice_file, load_ms);
    }

    if (cer) {
        // the asr_cer.py condition: forced language, no context, vLLM's default token cap
        eb::AsrRequest req;
        req.language = language;
        req.context = context;
        req.max_new_tokens = max_new.empty() ? 0 : parse_max_new(max_new);
        req.fast = fast;
        const size_t cut = (size_t) std::lround(draft_cut_ms * 16.0);  // samples at 16 kHz
        const std::string dir = manifest.substr(0, manifest.find_last_of('/') + 1);
        struct Item { std::string id; std::vector<float> pcm; std::vector<int32_t> tokens; std::string text; };
        std::vector<Item> items;  // read up front: no file I/O between passes (soak)
        std::ifstream mf(manifest);
        FILE * hf = fopen(hyp_out.c_str(), "w");
        if (!mf || !hf) {
            fprintf(stderr, "cannot open %s or %s\n", manifest.c_str(), hyp_out.c_str());
            return 1;
        }
        for (std::string line; std::getline(mf, line);) {
            if (line.find_first_not_of(" \t\r") == std::string::npos) continue;
            const json row = json::parse(line);
            Item it;
            it.id = row.at("id").get<std::string>();
            if (!eb::read_wav16_mono(dir + row.value("wav", row.value("file", it.id + ".wav")), it.pcm)) return 1;
            items.push_back(std::move(it));
        }

        TtsLoad tts;
        if (tts_load) {
            if (!tts.start(tts_params, tts_voice_file)) {
                fprintf(stderr, "tts load: failed to start\n");
                return 1;
            }
            std::this_thread::sleep_for(std::chrono::duration<double>(kTtsLeadS));
        }

        std::vector<double> ms, rtf, loop_ms;
        double audio_s = 0, loop_t0 = now_s();
        const double t_asr0 = loop_t0;
        int n = 0, n_trunc = 0, passes = 0, mismatched = 0, loop_mismatched = 0, loop = 0;
        int n_partial = 0, n_full_same_tokens = 0, n_full_same_text = 0;
        json tie_files = json::array(), tie_files_full = json::array();  // tie-guard re-runs (first loop)
        BucketSet buckets, buckets_full;
        for (bool done = false; !done;) {
            for (size_t k = 0; k < items.size() && !done; k++) {
                Item & it = items[k];
                const double dur = (double) it.pcm.size() / 16000.0;
                // fast: the partial (draft source), not timed into "ms"; it ends `cut` before the end of speech
                eb::AsrResult pres;
                eb::AsrStats pst;
                const size_t se = speech_end(it.pcm);
                const bool has_partial = fast && se >= cut + 8000;
                if (has_partial) {
                    eb::AsrRequest preq = req;
                    preq.tie_margin = 0;  // a draft only, as AsrStream's partials: no tie guard
                    if (!asr.transcribe(it.pcm.data(), se - cut, preq, pres, &pst)) return 1;
                }
                eb::AsrRequest freq = req;
                freq.draft = has_partial ? &pres.tokens : nullptr;
                eb::AsrResult res;
                eb::AsrStats st;
                eb::AsrDebug dbg;
                const auto t0 = std::chrono::steady_clock::now();
                if (!asr.transcribe(it.pcm.data(), it.pcm.size(), freq, res, &st, nullptr,
                                    step_margins && loop == 0 ? &dbg : nullptr)) return 1;
                const double t = eb::ms_since(t0);
                // fast --full-draft: the early == final case, draft = this final's tokens on the same PCM
                eb::AsrResult fres;
                eb::AsrStats fst;
                double ft = 0;
                if (full_draft) {
                    eb::AsrRequest qreq = req;
                    qreq.draft = &res.tokens;
                    const auto tf = std::chrono::steady_clock::now();
                    if (!asr.transcribe(it.pcm.data(), it.pcm.size(), qreq, fres, &fst)) return 1;
                    ft = eb::ms_since(tf);
                }
                ms.push_back(t);
                loop_ms.push_back(t);
                passes++;
                if (loop == 0) {
                    rtf.push_back(t / (dur * 1000.0));
                    audio_s += dur;
                    n++;
                    n_trunc += res.truncated;
                    it.tokens = res.tokens;
                    it.text = res.text;
                    buckets.add(dur, st, t);
                    if (st.tie_rerun) {
                        tie_files.push_back({{"id", it.id}, {"min_margin", st.min_margin}, {"ms", r1(t)},
                                             {"fast_ms_discarded", r1(st.fast_ms_discarded)}});
                    }
                    json j = {{"id", it.id}, {"text", res.text}, {"ms", std::round(t * 10) / 10}, {"dur_s", dur},
                              {"n_audio", res.n_audio}, {"n_prompt", res.n_prompt}, {"n_gen", res.tokens.size()},
                              {"eos", res.eos}, {"truncated", res.truncated}, {"stats", stats_json(st)},
                              {"tokens", res.tokens}};
                    if (has_partial) {
                        n_partial++;
                        j["partial"] = {{"dur_s", (double) (se - cut) / 16000.0}, {"speech_end_s", (double) se / 16000.0},
                                        {"n_gen", pres.tokens.size()}, {"eos", pres.eos}, {"total_ms", pst.total_ms}};
                    }
                    if (full_draft) {
                        buckets_full.add(dur, fst, ft);
                        if (fst.tie_rerun) {
                            tie_files_full.push_back({{"id", it.id}, {"min_margin", fst.min_margin}, {"ms", r1(ft)},
                                                      {"fast_ms_discarded", r1(fst.fast_ms_discarded)}});
                        }
                        n_full_same_tokens += fres.tokens == res.tokens;
                        n_full_same_text += fres.text == res.text;
                        j["full"] = {{"ms", std::round(ft * 10) / 10}, {"same_tokens", fres.tokens == res.tokens},
                                     {"same_text", fres.text == res.text}, {"stats", stats_json(fst)}};
                        if (fres.tokens != res.tokens) j["full"]["tokens"] = fres.tokens;
                    }
                    if (step_margins) {
                        json top2 = json::array();
                        for (const auto & tt : dbg.step_top2) top2.push_back({tt[0], tt[1]});
                        j["step_top2"] = top2;
                        j["step_margin"] = dbg.step_margin;
                    }
                    fprintf(hf, "%s\n", dump(j).c_str());
                    fflush(hf);
                    printf("%s\n", dump(j).c_str());
                    fflush(stdout);
                } else if (res.tokens != it.tokens || res.text != it.text) {
                    mismatched++;
                    loop_mismatched++;
                    printf("%s\n", dump({{"mismatch", it.id}, {"loop", loop}, {"text", res.text}, {"first_text", it.text},
                                         {"tokens", res.tokens}, {"first_tokens", it.tokens}}).c_str());
                    fflush(stdout);
                }
                done = (soak_s <= 0 && k + 1 == items.size()) || (soak_s > 0 && now_s() - t_asr0 >= soak_s) ||
                       (tts_load && tts.failed());
            }
            if (soak_s > 0) {
                const double t1 = now_s();
                json j = {{"loop", loop}, {"passes", loop_ms.size()}, {"mismatches", loop_mismatched},
                          {"ms_p50", median(loop_ms)}, {"ms_max", pct(loop_ms, 1.0)}, {"elapsed_s", t1 - t_asr0}};
                if (tts_load) j["tts"] = tts.stats(loop_t0, t1);
                printf("%s\n", dump(j).c_str());
                fflush(stdout);
                loop_ms.clear();
                loop_mismatched = 0;
                loop_t0 = t1;
            }
            loop++;
        }
        const double t_asr1 = now_s();
        fclose(hf);
        tts.stop();
        json sum = {{"files", n}, {"audio_s", audio_s}, {"ms_p50", median(ms)}, {"ms_p90", pct(ms, 0.9)},
                    {"ms_max", pct(ms, 1.0)}, {"rtf_p50", median(rtf)}, {"truncated", n_trunc}, {"path", path},
                    {"load_ms", load_ms}, {"language", language}, {"context", context}, {"asr_s", t_asr1 - t_asr0},
                    {"buckets", buckets.to_json()}};
        if (fast) {
            sum["draft_cut_ms"] = draft_cut_ms;
            sum["draft_cut_from"] = "speech end (last |x| >= 500 + 100 ms)";
            sum["files_with_partial"] = n_partial;
            sum["tie_margin"] = params.tie_margin;
            sum["tie_reruns"] = tie_files.size();
            sum["tie_rerun_files"] = tie_files;
        }
        if (full_draft) {
            sum["full_draft"] = {{"buckets", buckets_full.to_json()}, {"same_tokens", n_full_same_tokens},
                                 {"same_text", n_full_same_text}, {"tie_reruns", tie_files_full.size()},
                                 {"tie_rerun_files", tie_files_full}};
        }
        if (soak_s > 0) {
            sum["soak_s"] = soak_s;
            sum["loops"] = loop;
            sum["passes"] = passes;
            sum["mismatched_passes"] = mismatched;
        }
        if (tts_load) {
            sum["tts"] = tts.stats(t_asr0, t_asr1);
            sum["tts"]["lead_s"] = kTtsLeadS;
            sum["tts"]["text"] = kTtsLoadText;
        }
        printf("%s\n", dump({{"summary", sum}}).c_str());
        return (tts_load && tts.failed()) || mismatched ? 1 : 0;
    }

    // parity
    struct Variant { std::string name, language, context; };
    std::vector<Variant> variants;
    if (variant_args.empty()) {
        variants = {{"vllm_zh", "Chinese", ""}, {"vllm_zh_ctx", "Chinese", kLiveContext}, {"vllm_auto", "", ""}};
    }
    for (const std::string & v : variant_args) {
        const size_t eq = v.find('='), bar = v.find('|', eq == std::string::npos ? 0 : eq);
        if (eq == std::string::npos || bar == std::string::npos) {
            fprintf(stderr, "--variant %s: want NAME=LANGUAGE|CONTEXT\n", v.c_str());
            return 1;
        }
        variants.push_back({v.substr(0, eq), v.substr(eq + 1, bar - eq - 1), v.substr(bar + 1)});
    }
    for (const std::string & id : split(ids_arg, ',')) {
        std::vector<float> pcm;
        if (!eb::read_wav16_mono(wav_dir + "/" + id + ".wav", pcm)) return 1;
        bool first = true;
        for (const Variant & v : variants) {
            eb::AsrRequest req;
            req.language = v.language;
            req.context = v.context;
            req.max_new_tokens = max_new.empty() ? 0 : parse_max_new(max_new);
            req.fast = false;
            eb::AsrResult res;
            eb::AsrStats st;
            eb::AsrDebug dbg;
            if (!asr.transcribe(pcm.data(), pcm.size(), req, res, &st, nullptr, &dbg)) return 1;
            const std::string base = parity_dir + "/" + id;
            if (first) {
                // encoder input and output do not depend on the prompt: once per id
                write_npy(base + ".audio_embd.npy", dbg.audio_embd.data(),
                          {(size_t) res.n_audio, dbg.audio_embd.size() / std::max(1, res.n_audio)}, "<f4");
                if (!dbg.mel.empty()) {
                    write_npy(base + ".inp_chunks.npy", dbg.mel.data(), {dbg.mel.size() / 12800, 128, 100}, "<f4");
                }
                first = false;
            }
            write_npy(base + "." + v.name + ".logits0.npy", dbg.logits0.data(), {dbg.logits0.size()}, "<f4");
            json top2 = json::array();
            for (const auto & t : dbg.step_top2) top2.push_back({t[0], t[1]});
            const json j = {{"id", id}, {"variant", v.name}, {"language", v.language}, {"context", v.context},
                            {"n_samples", pcm.size()}, {"n_audio", res.n_audio}, {"n_prompt", res.n_prompt},
                            {"prompt_ids", dbg.prompt_ids}, {"generated_ids", res.tokens},
                            {"step_top2", top2}, {"step_margin", dbg.step_margin},
                            {"text", res.text}, {"detected_language", res.language},
                            {"eos", res.eos}, {"truncated", res.truncated},
                            {"mel_values", dbg.mel.size()}, {"stats", stats_json(st)}};
            std::ofstream(base + "." + v.name + ".json") << dump(j) << "\n";
            printf("%s\n", dump({{"id", id}, {"variant", v.name}, {"n_audio", res.n_audio}, {"n_gen", res.tokens.size()},
                                 {"text", res.text}, {"total_ms", st.total_ms}}).c_str());
            fflush(stdout);
        }
    }
    return 0;
}
