// echobridge-gateway-tool --preempt-eval / --preempt-bench: the pre-emptive phrase engine's tool modes (PHASE9
// Phase 4 step 3; contract var/bench/phase9/phase4_interfaces.md §8.1, §8.2; plan §4, §8.3).
//
//   --preempt-eval CORPUS.jsonl --gguf FILE [--cpu] [--out OUT.jsonl] [--top-k K] [--deadline-ms N]
//                  [--emit-messages DIR [--instructions-file F]] [--threads N] [--logits-dir DIR]
//   --preempt-eval --prompt-check [--gguf FILE]
//   --preempt-eval --outcome-check
//   --preempt-bench --gguf FILE [--corpus CORPUS.jsonl] [--jobs 200] [--load idle|tts|asr]
//                   [--tts-talker F --tts-mmproj F --voice FILE] [--asr F --asr-mmproj F --wav W]
//                   [--cancel-after-ms N] [--out OUT.json] [--jobs-out OUT.jsonl] [--deadline-ms N]
//                   [--gap-ms N] [--hold-ms N] [--hold-before-ms N]
//
// Additions to the contract's flag sets (tool-only, no effect on the engine): --threads (eval: n_threads of the
// context, for the CPU parity run), --logits-dir (eval: the full first-step logits per line as raw float32, for
// the P1 max|Δ| and the Q4 KL against HF), --jobs-out (bench: one line per job), --deadline-ms (bench: from call
// entry; default none since the step 2/3 review fix, as in eval), --gap-ms (bench: sleep between jobs, default
// 10), --hold-ms and --hold-before-ms (bench: pause after / before Preempt::load so nvidia-smi.exe can be read
// next to vram_mb).
// An engine path (--tts-* / --voice, --asr* / --wav) without the matching --load is a usage error.
//
// Exit codes: 0 pass, 1 check failed, 2 usage error.  Evaluation outputs may contain transcripts and phrases:
// they are local evaluation artefacts, never server logs (contract §3).

#include "gateway_tool.h"

#include "asr.h"
#include "common.h"
#include "ggml-backend.h"
#include "llama.h"
#include "preempt.h"
#include "text.h"
#include "tts.h"
#include "wav.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <mutex>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

namespace eb {
namespace gwtool {

namespace {

using Clock = std::chrono::steady_clock;

// §5.1.1, as preempt.cpp builds it.  --preempt-eval checks every PreemptDebug::prompt_ids against these parts, so
// a drift between the two copies is a failure, not a silent mis-count of n_special_in_transcript.
const char kHeadOpen[] = "<|im_start|>system\n";
const char kHeadClose[] = "<|im_end|>\n<|im_start|>user\n";
const char kTail[] = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n";
// ASR_MAX_NEW_TOKENS (config.h default): the max-length warm-up transcript of Preempt::load
constexpr int kWarmupTranscriptTokens = 192;

std::string dumpj(const Json & j) {
    return j.dump(-1, ' ', false, Json::error_handler_t::replace);
}

std::string hex(const std::string & s) {
    static const char * d = "0123456789abcdef";
    std::string o;
    o.reserve(s.size() * 2);
    for (unsigned char c : s) {
        o += d[c >> 4];
        o += d[c & 15];
    }
    return o;
}

double r3(double x) {
    return std::round(x * 1000.0) / 1000.0;
}

bool read_file(const std::string & path, std::string & out) {
    std::ifstream f(path, std::ios::binary);
    if (!f) {
        return false;
    }
    std::stringstream ss;
    ss << f.rdbuf();
    out = ss.str();
    return true;
}

bool write_file(const std::string & path, const std::string & content) {
    std::ofstream f(path, std::ios::binary | std::ios::trunc);
    if (!f) {
        return false;
    }
    f << content;
    return (bool) f;
}

// nearest rank: the ceil(p/100 · n)-th smallest (p99 of 200 = the 198th)
double nearest_rank(const std::vector<double> & sorted, int p) {
    const size_t n = sorted.size();
    size_t rank = (size_t) ((p * (long) n + 99) / 100);
    rank = std::max<size_t>(1, std::min(rank, n));
    return sorted[rank - 1];
}

Json distribution(std::vector<double> v) {
    Json j = Json::object();
    j["n"] = v.size();
    if (v.empty()) {
        j["p50"] = j["p95"] = j["p99"] = j["max"] = nullptr;
        return j;
    }
    std::sort(v.begin(), v.end());
    j["p50"] = r3(nearest_rank(v, 50));
    j["p95"] = r3(nearest_rank(v, 95));
    j["p99"] = r3(nearest_rank(v, 99));
    j["max"] = r3(v.back());
    return j;
}

Json info_json(const PreemptInfo & in) {
    return {{"loaded", in.loaded},     {"model_bytes", in.model_bytes}, {"n_vocab", in.n_vocab},
            {"n_ctx", in.n_ctx},       {"n_batch", in.n_batch},         {"n_ubatch", in.n_ubatch},
            {"n_outputs_max", in.n_outputs_max}, {"load_ms", r3(in.load_ms)}, {"warmup_ms", r3(in.warmup_ms)}};
}

struct CorpusLine {
    std::string id, text;
    Json category;  // string or null
    bool hf = true;
};

// {"id", "category"?, "text", "hf"?} per line; blank lines skipped; false + message on the first bad line
bool read_corpus(const std::string & path, std::vector<CorpusLine> & out, std::string & err) {
    std::ifstream f(path);
    if (!f) {
        err = "cannot open " + path;
        return false;
    }
    std::string line;
    for (size_t lineno = 1; std::getline(f, line); lineno++) {
        if (line.empty() || line == "\r") {
            continue;
        }
        const Json j = Json::parse(line, nullptr, false);
        if (j.is_discarded() || !j.is_object() || !j.contains("id") || !j.contains("text") ||
            !j.at("text").is_string()) {
            err = path + ": line " + std::to_string(lineno) + " is not {id, text, ...}";
            return false;
        }
        CorpusLine c;
        c.id = j.at("id").is_string() ? j.at("id").get<std::string>() : j.at("id").dump();
        c.text = j.at("text").get<std::string>();
        c.category = j.contains("category") ? j.at("category") : Json(nullptr);
        c.hf = !(j.contains("hf") && j.at("hf").is_boolean() && !j.at("hf").get<bool>());
        out.push_back(std::move(c));
    }
    if (out.empty()) {
        err = path + ": no lines";
        return false;
    }
    return true;
}

// a vocab-only load of the GGUF: tokenizer checks without weights or a context
struct VocabOnly {
    llama_model * model = nullptr;
    const llama_vocab * vocab = nullptr;
    bool load(const std::string & path) {
        backend_init_once();
        llama_model_params mp = llama_model_default_params();
        mp.vocab_only = true;
        mp.n_gpu_layers = 0;
        model = llama_model_load_from_file(path.c_str(), mp);
        if (!model) {
            return false;
        }
        vocab = llama_model_get_vocab(model);
        return true;
    }
    std::vector<llama_token> tokenize(const std::string & s, bool parse_special) const {
        if (s.empty()) {
            return {};
        }
        std::vector<llama_token> out(s.size() + 8);
        int32_t n = llama_tokenize(vocab, s.data(), (int32_t) s.size(), out.data(), (int32_t) out.size(), false,
                                   parse_special);
        if (n < 0) {
            out.resize((size_t) -n);
            n = llama_tokenize(vocab, s.data(), (int32_t) s.size(), out.data(), (int32_t) out.size(), false,
                               parse_special);
        }
        out.resize((size_t) std::max<int32_t>(n, 0));
        return out;
    }
    ~VocabOnly() {
        if (model) {
            llama_model_free(model);
        }
    }
};

void eval_usage() {
    fprintf(stderr,
        "usage: echobridge-gateway-tool --preempt-eval CORPUS.jsonl --gguf FILE [--cpu] [--out OUT.jsonl] [--top-k K]\n"
        "               [--deadline-ms N] [--emit-messages DIR [--instructions-file F]] [--threads N] [--logits-dir DIR]\n"
        "       echobridge-gateway-tool --preempt-eval --prompt-check [--gguf FILE]\n"
        "       echobridge-gateway-tool --preempt-eval --outcome-check\n"
        "  CORPUS lines: {\"id\", \"category\"?, \"text\", \"hf\"?}.  One output line per input (phase4_interfaces.md §8.1),\n"
        "  then {\"summary\": ...}.  Deadline: none unless --deadline-ms (from call entry).  --top-k (default 20, 0 =\n"
        "  omit \"top\"): first-step logits.  --emit-messages: the hop-0 messages of every accepted line (G-Q2).\n"
        "  --logits-dir: <id>.logits0.f32, the full first-step logits (raw float32), for parity.\n"
        "  --prompt-check: every 你： example of the system prompt passes preempt_phrase unchanged; with --gguf also\n"
        "  <= kPhraseMaxTokens tokens each and n_head + 192 + n_tail <= n_batch (the max-length warm-up fits).\n"
        "  --outcome-check: a table test of phrase_outcome() (CPU, no model).\n"
        "  exit 0 pass, 1 check failed (load, corpus, an error stop, a template mismatch), 2 usage\n");
}

void bench_usage() {
    fprintf(stderr,
        "usage: echobridge-gateway-tool --preempt-bench --gguf FILE [--corpus CORPUS.jsonl] [--jobs 200] [--load idle|tts|asr]\n"
        "               [--tts-talker F --tts-mmproj F --voice FILE] [--asr F --asr-mmproj F --wav W]\n"
        "               [--cancel-after-ms N] [--out OUT.json] [--jobs-out OUT.jsonl] [--deadline-ms N] [--gap-ms N]\n"
        "               [--hold-ms N] [--hold-before-ms N]\n"
        "  GPU.  Jobs cycle over the corpus lines (default: a built-in list).  --load tts: a second thread runs Tts\n"
        "  synthesis of a fixed sentence in a loop; --load asr: Asr passes on a 16 kHz WAV.  --cancel-after-ms: a\n"
        "  thread sets the cancel flag N ms after each call starts (flag -> return recorded).  vram_mb: device free\n"
        "  before minus after Preempt::load (warm-up included), measured after the load engine, as the loader does.\n"
        "  Deadline: none unless --deadline-ms N (from call entry), so gen_ms is not cut off; gen_over_deadline counts\n"
        "  the jobs whose gen_ms exceeds kPreemptDeadlineMs.  --hold-ms / --hold-before-ms: pause after / before\n"
        "  Preempt::load (an nvidia-smi.exe reading).  An engine path without its --load: usage error.\n"
        "  Distributions: p50/p95/p99/max by nearest rank.  exit 0 pass, 1 failed (load, an error stop), 2 usage\n");
}

// ---- --outcome-check ----------------------------------------------------------------------------------

// an independent statement of the §5.5 table (a priority list, not phrase_outcome's if-chain)
PhraseOutcome outcome_ref(const PhraseOutcomeInput & in) {
    struct Rule {
        bool (*when)(const PhraseOutcomeInput &);
        PhraseOutcome then;
    };
    static const Rule rules[] = {
        {[](const PhraseOutcomeInput & x) { return !x.enabled; }, PhraseOutcome::Off},
        {[](const PhraseOutcomeInput & x) { return x.caught || x.stop == PreemptStop::Error; }, PhraseOutcome::Error},
        {[](const PhraseOutcomeInput & x) { return x.stop == PreemptStop::Cancel; }, PhraseOutcome::Canceled},
        {[](const PhraseOutcomeInput & x) { return x.stop == PreemptStop::Deadline; }, PhraseOutcome::Timeout},
        {[](const PhraseOutcomeInput & x) { return x.validated && x.rejected; }, PhraseOutcome::Filtered},
        {[](const PhraseOutcomeInput & x) { return x.has_phrase && x.phrase_sent; }, PhraseOutcome::Spoken},
        {[](const PhraseOutcomeInput & x) { return x.has_phrase && !x.phrase_sent; }, PhraseOutcome::Canceled},
    };
    for (const Rule & r : rules) {
        if (r.when(in)) {
            return r.then;
        }
    }
    return PhraseOutcome::Error;
}

Json input_json(const PhraseOutcomeInput & in) {
    return {{"enabled", in.enabled},     {"caught", in.caught},         {"stop", preempt_stop_name(in.stop)},
            {"validated", in.validated}, {"rejected", in.rejected},     {"has_phrase", in.has_phrase},
            {"phrase_sent", in.phrase_sent}};
}

int outcome_check_main() {
    using S = PreemptStop;
    using O = PhraseOutcome;
    struct Case {
        const char * id;
        PhraseOutcomeInput in;
        O want;
    };
    auto mk = [](bool en, bool caught, S st, bool val, bool rej, bool has, bool sent) {
        PhraseOutcomeInput x;
        x.enabled = en;
        x.caught = caught;
        x.stop = st;
        x.validated = val;
        x.rejected = rej;
        x.has_phrase = has;
        x.phrase_sent = sent;
        return x;
    };
    // hand-written expectations: every row of §5.5's derivation as a production turn produces it, then the
    // first-match order on inputs that satisfy several rows, then the defensive last row
    const Case cases[] = {
        // the rows, as production fills them
        {"off_preempt0", mk(false, false, S::Error, false, false, false, false), O::Off},
        {"error_caught", mk(true, true, S::Error, false, false, false, false), O::Error},
        {"error_stop", mk(true, false, S::Error, false, false, false, false), O::Error},
        {"canceled_stop_cancel", mk(true, false, S::Cancel, false, false, false, false), O::Canceled},
        {"timeout_deadline", mk(true, false, S::Deadline, false, false, false, false), O::Timeout},
        {"filtered_punct_S1", mk(true, false, S::Punct, true, true, false, false), O::Filtered},
        {"filtered_eog_S3", mk(true, false, S::Eog, true, true, false, false), O::Filtered},
        {"filtered_cap_S2", mk(true, false, S::Cap, true, true, false, false), O::Filtered},
        {"spoken_punct", mk(true, false, S::Punct, true, false, true, true), O::Spoken},
        {"spoken_eog", mk(true, false, S::Eog, true, false, true, true), O::Spoken},
        {"spoken_cap", mk(true, false, S::Cap, true, false, true, true), O::Spoken},
        {"canceled_phrase_not_sent", mk(true, false, S::Punct, true, false, true, false), O::Canceled},
        {"canceled_phrase_not_sent_cap", mk(true, false, S::Cap, true, false, true, false), O::Canceled},
        // first match: an earlier row wins over a later one
        {"first_off_over_caught", mk(false, true, S::Error, false, false, false, false), O::Off},
        {"first_off_over_spoken", mk(false, false, S::Punct, true, false, true, true), O::Off},
        {"first_caught_over_ok_spoken", mk(true, true, S::Punct, true, false, true, true), O::Error},
        {"first_caught_over_cancel", mk(true, true, S::Cancel, false, false, false, false), O::Error},
        {"first_caught_over_deadline", mk(true, true, S::Deadline, false, false, false, false), O::Error},
        {"first_caught_over_filtered", mk(true, true, S::Eog, true, true, false, false), O::Error},
        {"first_error_stop_over_phrase", mk(true, false, S::Error, true, false, true, true), O::Error},
        {"first_cancel_over_phrase", mk(true, false, S::Cancel, true, false, true, true), O::Canceled},
        {"first_deadline_over_phrase", mk(true, false, S::Deadline, true, false, true, true), O::Timeout},
        {"first_deadline_over_filtered", mk(true, false, S::Deadline, true, true, false, false), O::Timeout},
        {"first_filtered_over_spoken", mk(true, false, S::Punct, true, true, true, true), O::Filtered},
        {"first_filtered_over_not_sent", mk(true, false, S::Punct, true, true, true, false), O::Filtered},
        // rejected without validation is not filtered (validated && rejected)
        {"rejected_not_validated_phrase_sent", mk(true, false, S::Punct, false, true, true, true), O::Spoken},
        // the defensive last row: an ok stop with nothing validated, rejected or kept
        {"defensive_ok_no_phrase", mk(true, false, S::Punct, false, false, false, false), O::Error},
        {"defensive_validated_accepted_empty", mk(true, false, S::Eog, true, false, false, false), O::Error},
        {"defensive_sent_without_phrase", mk(true, false, S::Cap, true, false, false, true), O::Error},
        {"defensive_rejected_unvalidated_empty", mk(true, false, S::Cap, false, true, false, false), O::Error},
    };
    int n = 0, bad = 0;
    for (const Case & c : cases) {
        const O got = phrase_outcome(c.in);
        const bool ok = got == c.want && outcome_ref(c.in) == c.want;
        n++;
        bad += !ok;
        printf("%s\n", dumpj({{"group", "table"}, {"id", c.id}, {"in", input_json(c.in)},
                              {"want", phrase_outcome_name(c.want)}, {"got", phrase_outcome_name(got)},
                              {"ok", ok}}).c_str());
    }
    // the exhaustive input space (2^6 flags x 6 stops) against the independent reference
    int ex = 0, ex_bad = 0;
    Json ex_fail = Json::array(), ex_counts = Json::object();
    const S stops[] = {S::Punct, S::Eog, S::Cap, S::Cancel, S::Deadline, S::Error};
    for (int bits = 0; bits < 64; bits++) {
        for (S st : stops) {
            const PhraseOutcomeInput in = mk(bits & 1, bits & 2, st, bits & 4, bits & 8, bits & 16, bits & 32);
            const O got = phrase_outcome(in), want = outcome_ref(in);
            ex++;
            const std::string name = phrase_outcome_name(got);
            ex_counts[name] = ex_counts.value(name, 0) + 1;
            if (got != want) {
                ex_bad++;
                if (ex_fail.size() < 20) {
                    ex_fail.push_back({{"in", input_json(in)}, {"want", phrase_outcome_name(want)},
                                       {"got", name}});
                }
            }
        }
    }
    printf("%s\n", dumpj({{"group", "exhaustive"}, {"cases", ex}, {"mismatches", ex_bad}, {"by_outcome", ex_counts},
                          {"failures", ex_fail}}).c_str());
    // the contract's name tokens (logs, JSON, /metrics labels)
    const std::pair<O, const char *> onames[] = {{O::Spoken, "spoken"}, {O::Filtered, "filtered"},
                                                 {O::Timeout, "timeout"}, {O::Canceled, "canceled"},
                                                 {O::Error, "error"}, {O::Off, "off"}};
    const std::pair<S, const char *> snames[] = {{S::Punct, "punct"}, {S::Eog, "eog"}, {S::Cap, "cap"},
                                                 {S::Cancel, "cancel"}, {S::Deadline, "deadline"},
                                                 {S::Error, "error"}};
    int nm = 0, nm_bad = 0;
    for (const auto & [o, want] : onames) {
        nm++;
        const bool ok = !strcmp(phrase_outcome_name(o), want) && (int) o < kPhraseOutcomes;
        nm_bad += !ok;
        printf("%s\n", dumpj({{"group", "names"}, {"id", std::string("outcome_") + want},
                              {"got", phrase_outcome_name(o)}, {"index", (int) o}, {"ok", ok}}).c_str());
    }
    for (const auto & [s, want] : snames) {
        nm++;
        const bool ok = !strcmp(preempt_stop_name(s), want);
        nm_bad += !ok;
        printf("%s\n", dumpj({{"group", "names"}, {"id", std::string("stop_") + want},
                              {"got", preempt_stop_name(s)}, {"ok", ok}}).c_str());
    }
    const int total_bad = bad + ex_bad + nm_bad;
    printf("%s\n", dumpj({{"summary", {{"table", n}, {"table_mismatches", bad}, {"exhaustive", ex},
                                       {"exhaustive_mismatches", ex_bad}, {"names", nm}, {"names_mismatches", nm_bad},
                                       {"cases", n + ex + nm}, {"mismatches", total_bad}}}}).c_str());
    return total_bad == 0 ? 0 : 1;
}

// ---- --prompt-check -----------------------------------------------------------------------------------

int prompt_check_main(const std::string & gguf) {
    const std::string sys = preempt_system_prompt();
    std::vector<std::string> xs;
    {
        std::stringstream ss(sys);
        std::string line;
        const std::string marker = "你：";
        while (std::getline(ss, line)) {
            if (line.compare(0, marker.size(), marker) == 0) {
                xs.push_back(line.substr(marker.size()));
            }
        }
    }
    VocabOnly vo;
    const bool with_gguf = !gguf.empty();
    if (with_gguf && !vo.load(gguf)) {
        fprintf(stderr, "prompt-check: cannot load the vocab of %s\n", gguf.c_str());
        return 1;
    }
    int accepted = 0, max_tokens = -1;
    bool ok = !xs.empty();
    Json items = Json::array();
    for (const std::string & x : xs) {
        std::string why;
        const std::string p = preempt_phrase(x, &why);
        const bool acc = why.empty() && p == x && clean_for_tts(p) == p;
        accepted += acc;
        Json it = {{"x", x}, {"phrase", p}, {"why", why}, {"accepted", acc}};
        if (with_gguf) {
            const int nt = (int) vo.tokenize(x, false).size();
            max_tokens = std::max(max_tokens, nt);
            it["tokens"] = nt;
            ok = ok && nt <= kPhraseMaxTokens;
        }
        ok = ok && acc;
        items.push_back(it);
    }
    Json out = {{"examples", xs.size()}, {"accepted", accepted},
                {"max_tokens", with_gguf ? Json(max_tokens) : Json(nullptr)}, {"system_prompt", sys}};
    if (with_gguf) {
        const int n_head = (int) vo.tokenize(std::string(kHeadOpen) + sys + kHeadClose, true).size();
        const int n_tail = (int) vo.tokenize(kTail, true).size();
        const int n_batch = PreemptParams{}.n_batch;
        const bool fits = n_head + kWarmupTranscriptTokens + n_tail <= n_batch;
        out["n_head"] = n_head;
        out["n_tail"] = n_tail;
        out["n_batch"] = n_batch;
        out["warmup_fits"] = fits;
        out["warmup_n"] = n_head + kWarmupTranscriptTokens + n_tail;
        ok = ok && fits;
    }
    out["items"] = items;
    out["ok"] = ok;
    printf("%s\n", dumpj(out).c_str());
    return ok ? 0 : 1;
}

// ---- --preempt-eval -----------------------------------------------------------------------------------

int eval_main(int argc, char ** argv) {
    std::string corpus, gguf, out_path, emit_dir, instructions_file, logits_dir;
    bool cpu = false, prompt_check = false, outcome_check = false, sample = false;
    int top_k = 20, deadline_ms = -1, threads = PreemptParams{}.n_threads;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto next = [&]() -> const char * { return i + 1 < argc ? argv[++i] : nullptr; };
        const char * v = nullptr;
        try {
            if (a == "--help" || a == "-h") {
                eval_usage();
                return 0;
            } else if (a == "--prompt-check") {
                prompt_check = true;
            } else if (a == "--outcome-check") {
                outcome_check = true;
            } else if (a == "--sample") {
                sample = true;
            } else if (a == "--gguf" && (v = next())) {
                gguf = v;
            } else if (a == "--cpu") {
                cpu = true;
            } else if (a == "--out" && (v = next())) {
                out_path = v;
            } else if (a == "--top-k" && (v = next())) {
                top_k = std::stoi(v);
            } else if (a == "--deadline-ms" && (v = next())) {
                deadline_ms = std::stoi(v);
            } else if (a == "--emit-messages" && (v = next())) {
                emit_dir = v;
            } else if (a == "--instructions-file" && (v = next())) {
                instructions_file = v;
            } else if (a == "--threads" && (v = next())) {
                threads = std::stoi(v);
            } else if (a == "--logits-dir" && (v = next())) {
                logits_dir = v;
            } else if (!a.empty() && a[0] != '-' && corpus.empty()) {
                corpus = a;
            } else {
                eval_usage();
                return 2;
            }
        } catch (const std::exception &) {
            eval_usage();
            return 2;
        }
    }
    if (outcome_check) {
        if (prompt_check || !corpus.empty() || !gguf.empty()) {
            eval_usage();
            return 2;
        }
        return outcome_check_main();
    }
    if (prompt_check) {
        if (!corpus.empty()) {
            eval_usage();
            return 2;
        }
        return prompt_check_main(gguf);
    }
    if (corpus.empty() || gguf.empty() || top_k < 0 || threads < 1 || deadline_ms < -1) {
        eval_usage();
        return 2;
    }

    std::vector<CorpusLine> lines;
    std::string err;
    if (!read_corpus(corpus, lines, err)) {
        fprintf(stderr, "preempt-eval: %s\n", err.c_str());
        return 1;
    }
    std::string instructions;
    if (!instructions_file.empty() && !read_file(instructions_file, instructions)) {
        fprintf(stderr, "preempt-eval: cannot read %s\n", instructions_file.c_str());
        return 1;
    }
    try {
        if (!emit_dir.empty()) {
            std::filesystem::create_directories(emit_dir);
        }
        if (!logits_dir.empty()) {
            std::filesystem::create_directories(logits_dir);
        }
    } catch (const std::exception & e) {
        fprintf(stderr, "preempt-eval: %s\n", e.what());
        return 1;
    }

    VocabOnly vo;
    if (!vo.load(gguf)) {
        fprintf(stderr, "preempt-eval: cannot load the vocab of %s\n", gguf.c_str());
        return 1;
    }
    const std::vector<llama_token> head_ids =
        vo.tokenize(std::string(kHeadOpen) + preempt_system_prompt() + kHeadClose, true);
    const std::vector<llama_token> tail_ids = vo.tokenize(kTail, true);

    Preempt pre;
    PreemptParams pp;
    pp.model_path = gguf;
    pp.gpu = !cpu;
    pp.n_threads = threads;
    std::string load_err;
    const auto t_load = Clock::now();
    if (!pre.load(pp, &load_err)) {
        fprintf(stderr, "preempt-eval: load failed: %s\n", load_err.c_str());
        return 1;
    }
    const double load_wall_ms = ms_since(t_load);
    const PreemptInfo inf = pre.info();

    FILE * fo = stdout;
    if (!out_path.empty()) {
        fo = fopen(out_path.c_str(), "w");
        if (!fo) {
            fprintf(stderr, "preempt-eval: cannot write %s\n", out_path.c_str());
            return 1;
        }
    }
    std::string manifest;
    const bool want_logits = top_k > 0 || !logits_dir.empty();
    std::map<std::string, int> by_stop, by_verdict;
    Json by_category = Json::object();
    const std::string persona = extract_preempt_persona(instructions);
    std::vector<std::string> recent_phrases;
    std::vector<double> gen_v, prefill_v, decode_v;
    int errors = 0, mismatched_template = 0, emitted = 0, special_lines = 0;
    for (const CorpusLine & c : lines) {
        PreemptDebug dbg;
        dbg.want_logits = want_logits && !sample;
        const auto deadline = deadline_ms >= 0 ? Clock::now() + std::chrono::milliseconds(deadline_ms)
                                               : Clock::time_point::max();
        PreemptContext pctx;
        pctx.persona = persona;
        pctx.recent_phrases = recent_phrases;
        pctx.greedy = !sample;
        const PreemptResult r = pre.generate(c.text, nullptr, deadline, pctx, &dbg);
        std::string phrase, why;
        Json why_j = nullptr;
        std::string verdict = "not_validated";
        if (r.ok()) {
            phrase = preempt_phrase(r.text, &why);
            why_j = why;
            verdict = why.empty() ? "accept" : "reject:" + why;
            if (!phrase.empty() && !persona.empty()) {
                recent_phrases.push_back(phrase);
                if (recent_phrases.size() > 2) {
                    recent_phrases.erase(recent_phrases.begin());
                }
            }
        }
        // the transcript span of prompt_ids: between the tool's own head and tail ids (§5.1.1)
        Json n_special = nullptr;
        const auto & ids = dbg.prompt_ids;
        if (!ids.empty()) {
            const bool head_ok = ids.size() >= head_ids.size() + tail_ids.size() &&
                                 std::equal(head_ids.begin(), head_ids.end(), ids.begin());
            const bool tail_ok = head_ok && std::equal(tail_ids.rbegin(), tail_ids.rend(), ids.rbegin());
            if (head_ok && tail_ok) {
                int ns = 0;
                for (size_t k = head_ids.size(); k + tail_ids.size() < ids.size(); k++) {
                    ns += llama_vocab_is_control(vo.vocab, ids[k]) || llama_vocab_is_eog(vo.vocab, ids[k]);
                }
                n_special = ns;
                special_lines += ns > 0;
            } else {
                mismatched_template++;
            }
        }
        Json pieces_hex = Json::array();
        for (const std::string & p : dbg.pieces) {
            pieces_hex.push_back(hex(p));
        }
        Json margins = Json::array();
        for (float m : dbg.step_margin) {
            margins.push_back(m);
        }
        Json o = {{"id", c.id},
                  {"category", c.category},
                  {"raw", r.text},
                  {"stop", preempt_stop_name(r.stop)},
                  {"tokens", r.tokens},
                  {"n_prompt", r.n_prompt},
                  {"lock_wait_ms", r3(r.lock_wait_ms)},
                  {"prefill_ms", r3(r.prefill_ms)},
                  {"decode_ms", r3(r.decode_ms)},
                  {"gen_ms", r3(r.gen_ms)},
                  {"phrase", phrase},
                  {"why", why_j},
                  {"prompt_ids", ids},
                  {"n_special_in_transcript", n_special},
                  {"token_ids", dbg.tokens},
                  {"pieces_hex", pieces_hex},
                  {"step_margin", margins}};
        if (top_k > 0 && !dbg.logits0.empty()) {
            const int n = (int) dbg.logits0.size(), k = std::min(top_k, n);
            std::vector<int> idx(n);
            for (int t = 0; t < n; t++) {
                idx[t] = t;
            }
            std::partial_sort(idx.begin(), idx.begin() + k, idx.end(), [&](int x, int y) {
                return dbg.logits0[x] > dbg.logits0[y] || (dbg.logits0[x] == dbg.logits0[y] && x < y);
            });
            Json top = Json::array();
            for (int t = 0; t < k; t++) {
                top.push_back({idx[t], dbg.logits0[idx[t]]});
            }
            o["top"] = top;
        }
        if (r.stop == PreemptStop::Error) {
            o["error"] = r.error;
            errors++;
        }
        fprintf(fo, "%s\n", dumpj(o).c_str());
        if (!logits_dir.empty() && !dbg.logits0.empty()) {
            const std::string bytes(reinterpret_cast<const char *>(dbg.logits0.data()),
                                    dbg.logits0.size() * sizeof(float));
            if (!write_file(logits_dir + "/" + c.id + ".logits0.f32", bytes)) {
                fprintf(stderr, "preempt-eval: cannot write logits for %s\n", c.id.c_str());
                errors++;
            }
        }
        if (!emit_dir.empty() && verdict == "accept") {
            const Json messages = Json::array({{{"role", "system"}, {"content", build_system_prompt(instructions)}},
                                               {{"role", "user"}, {"content", c.text + continuation_note(phrase)}}});
            const std::string name = c.id + ".messages.json";
            if (!write_file(emit_dir + "/" + name, dumpj(messages) + "\n")) {
                fprintf(stderr, "preempt-eval: cannot write %s/%s\n", emit_dir.c_str(), name.c_str());
                errors++;
            } else {
                manifest += dumpj({{"id", c.id}, {"phrase", phrase}, {"messages", name}}) + "\n";
                emitted++;
            }
        }
        by_stop[preempt_stop_name(r.stop)]++;
        by_verdict[verdict]++;
        const std::string cat = c.category.is_string() ? c.category.get<std::string>() : std::string("(none)");
        Json & bc = by_category[cat];
        if (!bc.is_object()) {
            bc = {{"lines", 0}, {"accepted", 0}, {"by_verdict", Json::object()}};
        }
        bc["lines"] = bc["lines"].get<int>() + 1;
        bc["accepted"] = bc["accepted"].get<int>() + (verdict == "accept" ? 1 : 0);
        Json & bv = bc["by_verdict"];
        bv[verdict] = bv.value(verdict, 0) + 1;
        gen_v.push_back(r.gen_ms);
        if (r.prefill_ms > 0) {
            prefill_v.push_back(r.prefill_ms);
            decode_v.push_back(r.decode_ms);
        }
    }
    if (!emit_dir.empty() && !write_file(emit_dir + "/manifest.jsonl", manifest)) {
        fprintf(stderr, "preempt-eval: cannot write %s/manifest.jsonl\n", emit_dir.c_str());
        errors++;
    }
    Json summary = {{"lines", lines.size()},
                    {"by_stop", by_stop},
                    {"by_verdict", by_verdict},
                    {"by_category", by_category},
                    {"gen_ms", distribution(gen_v)},
                    {"prefill_ms", distribution(prefill_v)},
                    {"decode_ms", distribution(decode_v)},
                    {"info", info_json(inf)},
                    {"load_wall_ms", r3(load_wall_ms)},
                    {"gguf", gguf},
                    {"cpu", cpu},
                    {"threads", threads},
                    {"deadline_ms", deadline_ms >= 0 ? Json(deadline_ms) : Json(nullptr)},
                    {"top_k", top_k},
                    {"n_head", head_ids.size()},
                    {"n_tail", tail_ids.size()},
                    {"template_mismatches", mismatched_template},
                    {"lines_with_special_in_transcript", special_lines},
                    {"errors", errors},
                    {"emitted", emit_dir.empty() ? Json(nullptr) : Json(emitted)}};
    fprintf(fo, "%s\n", dumpj({{"summary", summary}}).c_str());
    if (fo != stdout) {
        fclose(fo);
        fprintf(stderr, "%s\n", dumpj({{"summary", summary}}).c_str());
    }
    return errors == 0 && mismatched_template == 0 ? 0 : 1;
}

// ---- --preempt-bench ----------------------------------------------------------------------------------

const char * const kDefaultBenchLines[] = {
    "明天北京天气怎么样？",
    "帮我定个早上七点的闹钟。",
    "给我讲个故事吧。",
    "我今天好累啊。",
    "你觉得我要不要换工作？",
    "二十三乘四十七等于多少？",
    "你还记得我养的那只猫吗？",
    "今天天气不错，我想出去走走，你觉得去公园好还是去河边好呢？",
};

// the TTS load sentence (a production-length reply, synthesized back to back)
const char kTtsLoadText[] = "今天天气不错，我们可以一起去公园散散步，看看湖边的柳树，再找个长椅坐下来聊聊天。";

size_t device_free(ggml_backend_dev_t dev, size_t * total = nullptr) {
    size_t fr = 0, tot = 0;
    if (dev) {
        ggml_backend_dev_memory(dev, &fr, &tot);
    }
    if (total) {
        *total = tot;
    }
    return fr;
}

int bench_main(int argc, char ** argv) {
    std::string gguf, corpus, load = "idle", tts_talker, tts_mmproj, voice_file, asr_model, asr_mmproj, wav, out_path,
                jobs_out;
    // deadline_ms: none by default (review fix), as in --preempt-eval, so the gen_ms distribution is the model's
    // and is not cut at the deadline (step 4 takes p99 from it, F19).  --deadline-ms N applies the rule.
    int jobs = 200, cancel_after_ms = -1, deadline_ms = 0, gap_ms = 10, hold_ms = 0, hold_before_ms = 0;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto next = [&]() -> const char * { return i + 1 < argc ? argv[++i] : nullptr; };
        const char * v = nullptr;
        try {
            if (a == "--help" || a == "-h") {
                bench_usage();
                return 0;
            } else if (a == "--gguf" && (v = next())) {
                gguf = v;
            } else if (a == "--corpus" && (v = next())) {
                corpus = v;
            } else if (a == "--jobs" && (v = next())) {
                jobs = std::stoi(v);
            } else if (a == "--load" && (v = next())) {
                load = v;
            } else if (a == "--tts-talker" && (v = next())) {
                tts_talker = v;
            } else if (a == "--tts-mmproj" && (v = next())) {
                tts_mmproj = v;
            } else if (a == "--voice" && (v = next())) {
                voice_file = v;
            } else if (a == "--asr" && (v = next())) {
                asr_model = v;
            } else if (a == "--asr-mmproj" && (v = next())) {
                asr_mmproj = v;
            } else if (a == "--wav" && (v = next())) {
                wav = v;
            } else if (a == "--cancel-after-ms" && (v = next())) {
                cancel_after_ms = std::stoi(v);
            } else if (a == "--out" && (v = next())) {
                out_path = v;
            } else if (a == "--jobs-out" && (v = next())) {
                jobs_out = v;
            } else if (a == "--deadline-ms" && (v = next())) {
                deadline_ms = std::stoi(v);
            } else if (a == "--gap-ms" && (v = next())) {
                gap_ms = std::stoi(v);
            } else if (a == "--hold-ms" && (v = next())) {
                hold_ms = std::stoi(v);
            } else if (a == "--hold-before-ms" && (v = next())) {
                hold_before_ms = std::stoi(v);
            } else {
                bench_usage();
                return 2;
            }
        } catch (const std::exception &) {
            bench_usage();
            return 2;
        }
    }
    const bool tts_load = load == "tts", asr_load = load == "asr";
    const bool tts_args = !tts_talker.empty() || !tts_mmproj.empty() || !voice_file.empty();
    const bool asr_args = !asr_model.empty() || !asr_mmproj.empty() || !wav.empty();
    // An engine path without the matching --load would silently bench idle: refuse it.
    if (gguf.empty() || jobs < 1 || deadline_ms < 0 || gap_ms < 0 || hold_ms < 0 || hold_before_ms < 0 ||
        cancel_after_ms < -1 ||
        (load != "idle" && !tts_load && !asr_load) || (tts_args && !tts_load) || (asr_args && !asr_load) ||
        (tts_load && (tts_talker.empty() || tts_mmproj.empty() || voice_file.empty())) ||
        (asr_load && (asr_model.empty() || asr_mmproj.empty() || wav.empty()))) {
        bench_usage();
        return 2;
    }

    std::vector<CorpusLine> lines;
    if (!corpus.empty()) {
        std::string err;
        if (!read_corpus(corpus, lines, err)) {
            fprintf(stderr, "preempt-bench: %s\n", err.c_str());
            return 1;
        }
    } else {
        int k = 0;
        for (const char * t : kDefaultBenchLines) {
            CorpusLine c;
            c.id = "builtin_" + std::to_string(++k);
            c.text = t;
            lines.push_back(std::move(c));
        }
    }

    backend_init_once();
    ggml_backend_dev_t gpu = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_GPU);
    if (!gpu) {
        fprintf(stderr, "preempt-bench: no GPU device\n");
        return 1;
    }
    size_t total = 0;
    const size_t free_start = device_free(gpu, &total);  // the first query creates the CUDA context

    // the load engine first (the loader loads ASR and TTS before the preempt model)
    Tts tts;
    Asr asr;
    TtsVoice voice;
    std::vector<float> pcm;
    Json load_info = Json::object();
    if (tts_load) {
        TtsParams tp;
        tp.talker_path = tts_talker;
        tp.mmproj_path = tts_mmproj;
        if (!tts.load(tp) || !load_voice_file(voice_file, voice)) {
            fprintf(stderr, "preempt-bench: TTS load failed\n");
            return 1;
        }
        if (voice.id.empty()) {
            voice.id = "voice";
        }
        if (!tts.add_voice(voice)) {
            fprintf(stderr, "preempt-bench: add_voice failed\n");
            return 1;
        }
        TtsStats st;
        if (!tts.synthesize("你好。", voice.id, [](const float *, size_t) {}, &st, nullptr, 1234)) {
            fprintf(stderr, "preempt-bench: TTS warm-up synthesis failed\n");
            return 1;
        }
        load_info = {{"engine", "tts"}, {"voice", voice.id}, {"text_chars", cp_len(kTtsLoadText)}};
    } else if (asr_load) {
        AsrParams ap;
        ap.model_path = asr_model;
        ap.mmproj_path = asr_mmproj;
        int sr = 0;
        if (!asr.load(ap) || !read_wav16_mono(wav, pcm, &sr) || pcm.empty()) {
            fprintf(stderr, "preempt-bench: ASR load or WAV read failed (sr %d)\n", sr);
            return 1;
        }
        AsrResult res;
        if (!asr.transcribe(pcm.data(), pcm.size(), AsrRequest{}, res)) {
            fprintf(stderr, "preempt-bench: ASR warm-up pass failed\n");
            return 1;
        }
        load_info = {{"engine", "asr"}, {"wav", wav}, {"wav_s", r3((double) pcm.size() / 16000.0)}};
    }

    if (hold_before_ms > 0) {  // an nvidia-smi.exe reading with the CUDA context (and the load engine) resident
        fprintf(stderr, "%s\n",
                dumpj({{"event", "before_load"}, {"load", load}, {"hold_before_ms", hold_before_ms}}).c_str());
        fflush(stderr);
        std::this_thread::sleep_for(std::chrono::milliseconds(hold_before_ms));
    }

    Preempt pre;
    PreemptParams pp;
    pp.model_path = gguf;
    std::string load_err;
    const size_t f0 = device_free(gpu);
    if (!pre.load(pp, &load_err)) {
        fprintf(stderr, "preempt-bench: load failed: %s\n", load_err.c_str());
        return 1;
    }
    const size_t f1 = device_free(gpu);
    const int vram_mb = f0 > f1 ? (int) ((f0 - f1) / (1024 * 1024)) : 0;
    const PreemptInfo inf = pre.info();
    Json vram = {{"free_start_mb", free_start >> 20}, {"free_before_mb", f0 >> 20}, {"free_after_mb", f1 >> 20},
                 {"total_mb", total >> 20}, {"vram_mb", vram_mb}};
    fprintf(stderr, "%s\n", dumpj({{"event", "loaded"}, {"load", load}, {"vram", vram}, {"info", info_json(inf)},
                                   {"hold_ms", hold_ms}}).c_str());
    fflush(stderr);
    if (hold_ms > 0) {
        std::this_thread::sleep_for(std::chrono::milliseconds(hold_ms));
    }

    // the load thread
    std::atomic<bool> stop{false}, load_failed{false};
    std::atomic<long> iterations{0};
    std::atomic<long> load_frames{0};
    std::thread loader;
    const auto t_load_start = Clock::now();
    if (tts_load) {
        loader = std::thread([&] {
            uint32_t seed = 1;
            while (!stop.load()) {
                TtsStats st;
                if (!tts.synthesize(kTtsLoadText, voice.id, [](const float *, size_t) {}, &st, &stop, seed++)) {
                    load_failed = true;
                    break;
                }
                load_frames += st.frames;
                iterations++;
            }
        });
    } else if (asr_load) {
        loader = std::thread([&] {
            while (!stop.load()) {
                AsrResult res;
                if (!asr.transcribe(pcm.data(), pcm.size(), AsrRequest{}, res, nullptr, &stop)) {
                    load_failed = true;
                    break;
                }
                iterations++;
            }
        });
    }
    if (loader.joinable()) {
        // jobs start once the load is in its steady state (one full iteration done)
        while (iterations.load() < 1 && !load_failed.load()) {
            std::this_thread::sleep_for(std::chrono::milliseconds(5));
        }
    }

    FILE * fj = nullptr;
    if (!jobs_out.empty() && !(fj = fopen(jobs_out.c_str(), "w"))) {
        fprintf(stderr, "preempt-bench: cannot write %s\n", jobs_out.c_str());
        stop = true;
        if (loader.joinable()) {
            loader.join();
        }
        return 1;
    }
    std::vector<double> prefill_v, decode_tok_v, gen_v, lock_v, cancel_v, decode_v;
    std::map<std::string, int> stops;
    int deadline_misses = 0, errors = 0, cancel_fired = 0, cancel_after_return = 0;
    int gen_over_deadline = 0;  // jobs with gen_ms > kPreemptDeadlineMs: where the production rule would cut
    const auto t_jobs = Clock::now();
    for (int j = 0; j < jobs && !load_failed.load(); j++) {
        if (gap_ms > 0) {
            std::this_thread::sleep_for(std::chrono::milliseconds(gap_ms));
        }
        const CorpusLine & c = lines[(size_t) j % lines.size()];
        std::atomic<bool> cancel{false};
        std::mutex m;
        std::condition_variable cv;
        bool done = false, fired = false;
        Clock::time_point t_flag{};
        std::thread canceller;
        const auto start = Clock::now();
        if (cancel_after_ms >= 0) {
            canceller = std::thread([&] {
                std::unique_lock<std::mutex> lk(m);
                if (!cv.wait_until(lk, start + std::chrono::milliseconds(cancel_after_ms), [&] { return done; })) {
                    t_flag = Clock::now();
                    fired = true;
                    cancel.store(true);
                }
            });
        }
        const auto deadline = deadline_ms > 0 ? Clock::now() + std::chrono::milliseconds(deadline_ms)
                                              : Clock::time_point::max();
        const PreemptResult r = pre.generate(c.text, cancel_after_ms >= 0 ? &cancel : nullptr, deadline);
        const auto t_ret = Clock::now();
        if (canceller.joinable()) {
            {
                std::lock_guard<std::mutex> lk(m);
                done = true;
            }
            cv.notify_all();
            canceller.join();
        }
        Json cancel_j = nullptr;
        if (fired) {
            cancel_fired++;
            if (t_flag <= t_ret) {
                const double cms = std::chrono::duration<double, std::milli>(t_ret - t_flag).count();
                cancel_v.push_back(cms);
                cancel_j = r3(cms);
            } else {
                cancel_after_return++;
            }
        }
        stops[preempt_stop_name(r.stop)]++;
        deadline_misses += r.stop == PreemptStop::Deadline;
        gen_over_deadline += r.gen_ms > (double) kPreemptDeadlineMs;
        if (r.stop == PreemptStop::Error) {
            errors++;
        }
        // decode calls made: one per sampled token before the last, except that an Eog's tokens were all fed
        int decodes = r.stop == PreemptStop::Eog ? r.tokens : std::max(0, r.tokens - 1);
        if (r.prefill_ms <= 0) {
            decodes = 0;
        }
        if (r.prefill_ms > 0) {
            prefill_v.push_back(r.prefill_ms);
            decode_v.push_back(r.decode_ms);
        }
        if (decodes > 0) {
            decode_tok_v.push_back(r.decode_ms / decodes);
        }
        gen_v.push_back(r.gen_ms);
        lock_v.push_back(r.lock_wait_ms);
        if (fj) {
            Json jl = {{"job", j},
                       {"id", c.id},
                       {"stop", preempt_stop_name(r.stop)},
                       {"tokens", r.tokens},
                       {"decodes", decodes},
                       {"n_prompt", r.n_prompt},
                       {"lock_wait_ms", r3(r.lock_wait_ms)},
                       {"prefill_ms", r3(r.prefill_ms)},
                       {"decode_ms", r3(r.decode_ms)},
                       {"gen_ms", r3(r.gen_ms)},
                       {"cancel_ms", cancel_j},
                       {"load_iterations", iterations.load()}};
            if (r.stop == PreemptStop::Error) {
                jl["error"] = r.error;
            }
            fprintf(fj, "%s\n", dumpj(jl).c_str());
        }
    }
    const double jobs_wall_s = ms_since(t_jobs) / 1000.0;
    stop = true;
    if (loader.joinable()) {
        loader.join();
    }
    if (fj) {
        fclose(fj);
    }
    const size_t free_end = device_free(gpu);
    if (tts_load || asr_load) {
        load_info["iterations"] = iterations.load();
        load_info["busy_s"] = r3(ms_since(t_load_start) / 1000.0);
        load_info["failed"] = load_failed.load();
        if (tts_load) {
            load_info["frames"] = load_frames.load();
        }
    }
    vram["free_end_mb"] = free_end >> 20;
    Json out = {{"load", load},
                {"jobs", (int) gen_v.size()},
                {"prefill_ms", distribution(prefill_v)},
                {"decode_per_token_ms", distribution(decode_tok_v)},
                {"gen_ms", distribution(gen_v)},
                {"lock_wait_ms", distribution(lock_v)},
                {"cancel_ms", distribution(cancel_v)},
                {"deadline_misses", deadline_misses},
                {"vram_mb", vram_mb},
                {"info", info_json(inf)},
                {"decode_ms", distribution(decode_v)},
                {"stops", stops},
                {"errors", errors},
                {"deadline_ms", deadline_ms > 0 ? Json(deadline_ms) : Json(nullptr)},
                {"gen_over_deadline", {{"deadline_ms", kPreemptDeadlineMs}, {"jobs", gen_over_deadline}}},
                {"gap_ms", gap_ms},
                {"cancel_after_ms", cancel_after_ms >= 0 ? Json(cancel_after_ms) : Json(nullptr)},
                {"cancel_fired", cancel_fired},
                {"cancel_flag_after_return", cancel_after_return},
                {"jobs_requested", jobs},
                {"jobs_wall_s", r3(jobs_wall_s)},
                {"corpus", corpus.empty() ? Json("builtin") : Json(corpus)},
                {"corpus_lines", lines.size()},
                {"gguf", gguf},
                {"vram", vram},
                {"load_thread", load_info}};
    const std::string s = dumpj(out);
    printf("%s\n", s.c_str());
    if (!out_path.empty() && !write_file(out_path, s + "\n")) {
        fprintf(stderr, "preempt-bench: cannot write %s\n", out_path.c_str());
        return 1;
    }
    return errors == 0 && !load_failed.load() && (int) gen_v.size() == jobs ? 0 : 1;
}

}  // namespace

int preempt_main(int argc, char ** argv) {
    const std::string mode = argc > 0 ? argv[0] : "";
    if (mode == "--preempt-eval") {
        return eval_main(argc, argv);
    }
    if (mode == "--preempt-bench") {
        return bench_main(argc, argv);
    }
    eval_usage();
    bench_usage();
    return 2;
}

}  // namespace gwtool
}  // namespace eb
