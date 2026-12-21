// The fourth engine (PHASE9 Phase 4, plan §2.6; contract var/bench/phase9/phase4_interfaces.md §5.1, §5.1.1):
// Qwen3-0.6B (Q4_K_M in production) on the llama.cpp fork, greedy, generating the pre-emptive phrase.
//
// One model, one context, one batch.  generate() runs on turn threads and is serialized by Impl::mu, an engine
// compute lock outside the session lock order: it is taken only in load() and generate(), never under another
// lock, and nothing else is locked while it is held (phase4_interfaces.md §4).  info() returns a copy that
// load() publishes under Impl::info_mu, a leaf lock never taken while mu is held, so info() is safe on any
// thread at any time and never waits on compute.  No log line here ever carries a transcript, a phrase or
// model output (§3); llama/ggml print only through common.h's quiet_log.

#include "preempt.h"

#include "common.h"
#include "llama.h"
#include "text.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <exception>
#include <limits>
#include <mutex>

namespace eb {

namespace {

using Clock = std::chrono::steady_clock;

// kPreemptSystem (plan §2.6), frozen by step 4 after tuning round 2 on the tuning corpus only, then run once on the
// held-out corpus (G-Q1; var/bench/phase9/p4_s4/report.md).  sha256 of the text: eb243736...2b2840.
// `--preempt-eval --prompt-check --gguf` checks it: every 你： example accepted by preempt_phrase with P == X and
// ≤ kPhraseMaxTokens tokens, and n_head + 192 + n_tail ≤ n_batch (300 + 192 + 9 = 501 ≤ 512).
const char kPreemptSystem[] =
    "你是语音助手开口说的第一句话。用户刚说完，完整的回答会紧接在你后面说出。你只说一句很短的承接语，让用户知道你听到了，然后马上停。\n"
    "规则：\n"
    "1. 只承接，不重复用户的话。\n"
    "2. 不回答问题，不下结论，不评价。\n"
    "3. 不说任何数字、时间或数量。\n"
    "4. 不表示同意，不答应任何事，不说要去做什么。\n"
    "5. 只说眼下这一句，不提以前的事。\n"
    "6. 用户在提问，就说这个问题啊；其他情况都说我听到了。用逗号结尾，只输出这一句。\n"
    "例子：\n"
    "用户：明天北京天气怎么样？\n"
    "你：这个问题啊，\n"
    "用户：帮我定个早上七点的闹钟。\n"
    "你：我听到了，\n"
    "用户：之前跟你说的那个比赛，我们赢了。\n"
    "你：我听到了，\n"
    "用户：二十三乘四十七等于多少？\n"
    "你：这个问题啊，\n"
    "用户：我今天好累。\n"
    "你：我听到了，\n"
    "用户：你今年多大了？\n"
    "你：这个问题啊，\n"
    "用户：介绍一下你自己吧。\n"
    "你：我听到了，\n"
    "用户：你觉得我要不要换工作？\n"
    "你：这个问题啊，\n"
    "用户：行吧。\n"
    "你：我听到了，\n"
    "用户：你还记得我喜欢的那首歌吗？\n"
    "你：这个问题啊，\n"
    "用户：Hello, are you there?\n"
    "你：我听到了，";

// §5.1.1: the three prompt parts.  Head and tail are tokenized with parse_special = true, the transcript with
// parse_special = false (a literal <|im_end|> inside it stays text, C31).  Equal to HF
// apply_chat_template(add_generation_prompt=True, enable_thinking=False) for every other input (P0).
const char kHeadOpen[] = "<|im_start|>system\n";
const char kHeadClose[] = "<|im_end|>\n<|im_start|>user\n";
const char kTail[] = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n";

// ids the prompt relies on; load() checks them against the GGUF vocab (as asr.cpp does)
constexpr llama_token kImStart = 151644, kImEnd = 151645;

// The max-length warm-up transcript: ASR_MAX_NEW_TOKENS (config.h Settings::asr_max_new_tokens, default 192), the
// longest transcript the ASR can produce.  Its ids are this text's, repeated up to exactly 192.
constexpr int kWarmupTranscriptTokens = 192;
constexpr int kWarmupDecodeSteps = 4;
const char kWarmupLongText[] =
    "今天天气很好，我们一起去公园散步吧，路上可以看看花，听听鸟叫，再买一杯热乎乎的奶茶，慢慢走回家。"
    "晚上想看一部轻松的电影，最好是那种不用动脑子的喜剧，看完早点睡觉。";
// the typical warm-up prompt: head + this + tail ≈ 270 tokens
const char kWarmupTypicalText[] = "明天北京天气怎么样？我下午要出门，需要带伞吗？";

bool flag_set(const std::atomic<bool> * cancel) {
    return cancel && cancel->load(std::memory_order_relaxed);
}

std::vector<llama_token> tokenize(const llama_vocab * vocab, const std::string & s, bool parse_special) {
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

PreemptStop stop_of(PhraseStep k) {
    switch (k) {
        case PhraseStep::Punct: return PreemptStop::Punct;
        case PhraseStep::Eog: return PreemptStop::Eog;
        case PhraseStep::Cap: return PreemptStop::Cap;
        default: return PreemptStop::Error;
    }
}

std::string short_what(const char * what) {
    std::string s = std::string("exception: ") + (what ? what : "unknown");
    if (s.size() > 160) {
        s.resize(160);
    }
    return s;
}

}  // namespace

struct Preempt::Impl {
    std::mutex mu;  // the engine compute lock (phase4_interfaces.md §4)
    PreemptParams params;
    llama_model * model = nullptr;
    llama_context * ctx = nullptr;
    llama_batch_ext * batch = nullptr;
    const llama_vocab * vocab = nullptr;
    int n_vocab = 0;
    std::vector<llama_token> head, tail;  // §5.1.1 parts 1 and 3, tokenized once at load
    PreemptInfo info;  // written by Impl::load under mu (a working copy; info() never reads it)
    bool loaded = false;
    // What info() returns: PreemptInfo{} until a load() has returned true, then that load's info; reset to
    // PreemptInfo{} when a load starts or fails.  A leaf lock: taken only by info() and by Preempt::load while
    // mu is not held, never held while another lock is taken or across compute (so info() never waits on a
    // generate(), and mu stays the lock of load/generate only, §4).
    std::mutex info_mu;
    PreemptInfo published;

    void publish(const PreemptInfo & v) {
        std::lock_guard<std::mutex> lock(info_mu);
        published = v;
    }

    ~Impl() { release(); }

    void release() {
        if (batch) llama_batch_ext_free(batch);
        if (ctx) llama_free(ctx);
        if (model) llama_model_free(model);
        batch = nullptr;
        ctx = nullptr;
        model = nullptr;
        vocab = nullptr;
        loaded = false;
    }

    std::string piece(llama_token t) const {
        std::string s(32, '\0');
        int32_t n = llama_token_to_piece(vocab, t, s.data(), (int32_t) s.size(), 0, false);
        if (n < 0) {
            s.resize((size_t) -n);
            n = llama_token_to_piece(vocab, t, s.data(), (int32_t) s.size(), 0, false);
        }
        s.resize((size_t) std::max<int32_t>(n, 0));
        return s;
    }

    // One llama_process: ids at positions pos0.., logits for the last entry only (n_outputs_max = 1).
    // Returns llama_process's code, or -100 if the batch could not be filled.
    int32_t process(const llama_token * ids, size_t n, llama_pos pos0) {
        llama_batch_ext_clear(batch);
        int32_t idx = -1;
        for (size_t i = 0; i < n; i++) {
            idx = llama_batch_ext_add_token(batch, 0, ids[i]);
            const llama_pos p = pos0 + (llama_pos) i;
            if (idx < 0 || !llama_batch_ext_set_pos(batch, idx, &p)) {
                return -100;
            }
        }
        if (idx < 0 || !llama_batch_ext_set_output_logits(batch, idx, true)) {
            return -100;
        }
        return llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch);
    }

    // greedy: the argmax (the first of equal maxima, as std::max_element) and the top-1 minus top-2 margin,
    // one sweep (asr.cpp's pick); a non-finite top logit gives margin 0
    llama_token argmax(const float * lg, float * margin) const {
        llama_token tok = 0;
        float m1 = lg[0], m2 = -std::numeric_limits<float>::infinity();
        for (int v = 1; v < n_vocab; v++) {
            if (lg[v] > m1) {
                m2 = m1;
                m1 = lg[v];
                tok = v;
            } else if (lg[v] > m2) {
                m2 = lg[v];
            }
        }
        *margin = std::isfinite(m1) ? m1 - m2 : 0.0f;
        return tok;
    }

    // warm-up part: KV clear, prefill ids, kWarmupDecodeSteps greedy decode steps, KV clear
    bool warm(const std::vector<llama_token> & ids, std::string * error) {
        char buf[96];
        if ((int) ids.size() > (int) llama_n_batch(ctx) ||
            (int) ids.size() + kWarmupDecodeSteps > (int) llama_n_ctx(ctx)) {
            snprintf(buf, sizeof buf, "warm-up prompt too long n=%d (n_batch %u)", (int) ids.size(),
                     llama_n_batch(ctx));
            *error = buf;
            return false;
        }
        llama_memory_t mem = llama_get_memory(ctx);
        llama_memory_clear(mem, true);
        int32_t rc = process(ids.data(), ids.size(), 0);
        llama_pos pos = (llama_pos) ids.size();
        for (int step = 0; rc == 0 && step < kWarmupDecodeSteps; step++) {
            const float * lg = llama_get_logits_ith(ctx, -1);
            if (!lg) {
                rc = -101;
                break;
            }
            float margin = 0;
            const llama_token tok = argmax(lg, &margin);
            rc = process(&tok, 1, pos++);
        }
        llama_synchronize(ctx);
        llama_memory_clear(mem, true);
        if (rc != 0) {
            snprintf(buf, sizeof buf, "warm-up process %d", (int) rc);
            *error = buf;
            return false;
        }
        return true;
    }

    bool load(const PreemptParams & p, std::string * error);
    void run(const std::string & transcript, const std::atomic<bool> * cancel, Clock::time_point deadline,
             Clock::time_point t_entry, PreemptDebug * dbg, PreemptResult & r);
};

bool Preempt::Impl::load(const PreemptParams & p, std::string * error) {
    release();
    info = PreemptInfo{};
    params = p;
    backend_init_once();
    const auto t0 = Clock::now();

    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = p.gpu ? 999 : 0;
    model = llama_model_load_from_file(p.model_path.c_str(), mp);
    if (!model) {
        *error = "model load failed";
        return false;
    }
    vocab = llama_model_get_vocab(model);
    n_vocab = llama_vocab_n_tokens(vocab);
    {
        const struct { const char * text; llama_token id; } want[] = {{"<|im_start|>", kImStart}, {"<|im_end|>", kImEnd}};
        for (const auto & w : want) {
            const std::vector<llama_token> t = tokenize(vocab, w.text, true);
            if (t.size() != 1 || t[0] != w.id) {
                *error = std::string("vocab check failed: ") + w.text;
                release();
                return false;
            }
        }
        if (!llama_vocab_is_eog(vocab, kImEnd)) {
            *error = "vocab check failed: <|im_end|> is not end-of-generation";
            release();
            return false;
        }
    }

    llama_context_params cp = llama_context_default_params();
    cp.n_ctx = (uint32_t) p.n_ctx;
    cp.n_batch = (uint32_t) p.n_batch;
    cp.n_ubatch = (uint32_t) p.n_ubatch;
    cp.n_seq_max = 1;
    cp.n_outputs_max = (uint32_t) p.n_outputs_max;
    cp.n_threads = p.n_threads;
    cp.n_threads_batch = p.n_threads;
    cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    cp.type_k = GGML_TYPE_F16;
    cp.type_v = GGML_TYPE_F16;
    cp.embeddings = false;
    cp.no_perf = true;
    if (!p.gpu) {
        // with the weights on the CPU, large batches would still be offloaded to a visible GPU (asr.cpp)
        cp.offload_kqv = false;
        cp.op_offload = false;
    }
    ctx = llama_init_from_model(model, cp);
    if (!ctx) {
        *error = "context init failed";
        release();
        return false;
    }
    batch = llama_batch_ext_init(ctx);
    if (!batch) {
        *error = "batch init failed";
        release();
        return false;
    }
    head = tokenize(vocab, std::string(kHeadOpen) + kPreemptSystem + kHeadClose, true);
    tail = tokenize(vocab, kTail, true);

    info.model_bytes = llama_model_size(model);
    info.n_vocab = n_vocab;
    info.n_ctx = (int) llama_n_ctx(ctx);
    info.n_batch = (int) llama_n_batch(ctx);
    info.n_ubatch = (int) llama_n_ubatch(ctx);
    info.n_outputs_max = p.n_outputs_max;
    info.load_ms = ms_since(t0);

    if (p.warmup) {
        const auto tw = Clock::now();
        // (1) the max-length prompt: head + a 192-token transcript + tail (kernel choices and the pool's
        // high-water mark belong to the largest real shape and land inside vram_mb); (2) a typical prompt
        std::vector<llama_token> text = tokenize(vocab, kWarmupLongText, false);
        if (text.empty()) {
            *error = "warm-up tokenize failed";
            release();
            return false;
        }
        std::vector<llama_token> ids = head;
        for (int i = 0; i < kWarmupTranscriptTokens; i++) {
            ids.push_back(text[(size_t) i % text.size()]);
        }
        ids.insert(ids.end(), tail.begin(), tail.end());
        if (!warm(ids, error)) {
            release();
            return false;
        }
        ids = head;
        text = tokenize(vocab, kWarmupTypicalText, false);
        ids.insert(ids.end(), text.begin(), text.end());
        ids.insert(ids.end(), tail.begin(), tail.end());
        if (!warm(ids, error)) {
            release();
            return false;
        }
        info.warmup_ms = ms_since(tw);
    }
    info.loaded = true;
    loaded = true;
    return true;
}

void Preempt::Impl::run(const std::string & transcript, const std::atomic<bool> * cancel, Clock::time_point deadline,
                        Clock::time_point t_entry, PreemptDebug * dbg, PreemptResult & r) {
    // checks at entry (the order of the contract: cancel, then the deadline)
    if (flag_set(cancel)) {
        r.stop = PreemptStop::Cancel;
        return;
    }
    if (Clock::now() > deadline) {
        r.stop = PreemptStop::Deadline;
        return;
    }
    std::lock_guard<std::mutex> lock(mu);
    r.lock_wait_ms = ms_since(t_entry);
    if (flag_set(cancel)) {
        r.stop = PreemptStop::Cancel;
        return;
    }
    if (Clock::now() > deadline) {
        r.stop = PreemptStop::Deadline;
        return;
    }
    if (!loaded) {
        r.stop = PreemptStop::Error;
        r.error = "not loaded";
        return;
    }

    // §5.1.1: head + transcript (parse_special = false) + tail, each tokenized on its own
    const std::vector<llama_token> x = tokenize(vocab, transcript, false);
    std::vector<llama_token> ids;
    ids.reserve(head.size() + x.size() + tail.size());
    ids.insert(ids.end(), head.begin(), head.end());
    ids.insert(ids.end(), x.begin(), x.end());
    ids.insert(ids.end(), tail.begin(), tail.end());
    r.n_prompt = (int) ids.size();
    if (dbg) {
        dbg->prompt_ids.assign(ids.begin(), ids.end());
    }
    char buf[64];
    if (r.n_prompt > (int) llama_n_batch(ctx) || r.n_prompt + kPhraseMaxTokens > (int) llama_n_ctx(ctx)) {
        snprintf(buf, sizeof buf, "prompt too long n=%d", r.n_prompt);
        r.stop = PreemptStop::Error;
        r.error = buf;
        return;
    }

    llama_memory_clear(llama_get_memory(ctx), true);
    const auto tp = Clock::now();
    int32_t rc = process(ids.data(), ids.size(), 0);
    if (rc != 0) {
        snprintf(buf, sizeof buf, "process %d", (int) rc);
        r.stop = PreemptStop::Error;
        r.error = buf;
        return;
    }
    llama_synchronize(ctx);
    r.prefill_ms = ms_since(tp);

    std::vector<std::string> pieces;
    std::string out;
    llama_pos pos = (llama_pos) ids.size();
    for (int step = 0; step < kPhraseMaxTokens; step++) {
        const float * lg = llama_get_logits_ith(ctx, -1);
        if (!lg) {
            r.stop = PreemptStop::Error;
            r.error = "no logits";
            return;
        }
        float margin = 0;
        const llama_token tok = argmax(lg, &margin);
        if (dbg) {
            if (step == 0 && dbg->want_logits) {
                dbg->logits0.assign(lg, lg + n_vocab);
            }
            dbg->tokens.push_back(tok);
            dbg->step_margin.push_back(margin);
        }
        const bool eog = llama_vocab_is_eog(vocab, tok);
        if (!eog) {
            pieces.push_back(piece(tok));
            if (dbg) {
                dbg->pieces.push_back(pieces.back());
            }
        }
        r.tokens = (int) pieces.size();
        const PhraseStep k = phrase_step(pieces, eog, kPhraseMaxTokens, out);
        if (k != PhraseStep::Continue) {
            r.text = out;
            r.stop = stop_of(k);
            return;
        }
        // checks before each decode (the prefill and each decode are not interruptible)
        if (flag_set(cancel)) {
            r.stop = PreemptStop::Cancel;
            return;
        }
        if (Clock::now() > deadline) {
            r.stop = PreemptStop::Deadline;
            return;
        }
        const auto td = Clock::now();
        rc = process(&tok, 1, pos++);
        if (rc != 0) {
            snprintf(buf, sizeof buf, "process %d", (int) rc);
            r.stop = PreemptStop::Error;
            r.error = buf;
            return;
        }
        llama_synchronize(ctx);
        r.decode_ms += ms_since(td);
    }
    // unreachable: phrase_step returns Cap once kPhraseMaxTokens pieces are in
    r.stop = PreemptStop::Error;
    r.error = "no stop";
}

Preempt::Preempt() : impl_(new Impl) {}
Preempt::~Preempt() = default;

bool Preempt::load(const PreemptParams & params, std::string * error) {
    std::string local;
    std::string & err = error ? *error : local;
    err.clear();
    bool ok = false, threw = false;
    PreemptInfo got;  // PreemptInfo{} unless the load succeeds: a failed load publishes no partial fields
    try {
        impl_->publish(PreemptInfo{});  // a load in progress is not loaded (before mu: no lock under mu)
        std::lock_guard<std::mutex> lock(impl_->mu);
        ok = impl_->load(params, &err);
        if (ok) {
            got = impl_->info;
        }
    } catch (const std::exception & e) {
        threw = true;
        try {
            err = short_what(e.what());
        } catch (...) {
        }
    } catch (...) {
        threw = true;
        try {
            err = short_what(nullptr);
        } catch (...) {
        }
    }
    if (threw) {
        ok = false;
        try {
            std::lock_guard<std::mutex> lock(impl_->mu);
            impl_->release();
        } catch (...) {
        }
    }
    try {
        impl_->publish(got);  // after mu is released (§4: no other lock is taken while mu is held)
    } catch (...) {
    }
    return ok;
}

PreemptResult Preempt::generate(const std::string & transcript, const std::atomic<bool> * cancel,
                                std::chrono::steady_clock::time_point deadline, PreemptDebug * debug) {
    const auto t_entry = Clock::now();
    PreemptResult r;
    try {
        if (debug) {
            debug->prompt_ids.clear();
            debug->logits0.clear();
            debug->tokens.clear();
            debug->pieces.clear();
            debug->step_margin.clear();
        }
        impl_->run(transcript, cancel, deadline, t_entry, debug, r);
    } catch (const std::exception & e) {
        r.stop = PreemptStop::Error;
        try {
            r.error = short_what(e.what());
        } catch (...) {
        }
    } catch (...) {
        r.stop = PreemptStop::Error;
        try {
            r.error = short_what(nullptr);
        } catch (...) {
        }
    }
    if (!r.ok()) {
        r.text.clear();
    }
    r.gen_ms = ms_since(t_entry);
    return r;
}

PreemptInfo Preempt::info() const {
    // any thread, any time: never reads the struct load() is writing (review fix, p4_s3 report)
    std::lock_guard<std::mutex> lock(impl_->info_mu);
    return impl_->published;
}

void Preempt::set_stream_priority(int32_t cuda_prio) {
    std::lock_guard<std::mutex> lock(impl_->mu);
    if (impl_->ctx) {
        llama_set_stream_priority(impl_->ctx, cuda_prio);
    }
}

int32_t Preempt::get_stream_priority() const {
    std::lock_guard<std::mutex> lock(impl_->mu);
    return impl_->ctx ? llama_get_stream_priority(impl_->ctx) : 0;
}

const char * preempt_stop_name(PreemptStop s) {
    switch (s) {
        case PreemptStop::Punct: return "punct";
        case PreemptStop::Eog: return "eog";
        case PreemptStop::Cap: return "cap";
        case PreemptStop::Cancel: return "cancel";
        case PreemptStop::Deadline: return "deadline";
        default: return "error";
    }
}

const char * phrase_outcome_name(PhraseOutcome o) {
    switch (o) {
        case PhraseOutcome::Spoken: return "spoken";
        case PhraseOutcome::Filtered: return "filtered";
        case PhraseOutcome::Timeout: return "timeout";
        case PhraseOutcome::Canceled: return "canceled";
        case PhraseOutcome::Off: return "off";
        default: return "error";
    }
}

PhraseOutcome phrase_outcome(const PhraseOutcomeInput & in) {
    if (!in.enabled) return PhraseOutcome::Off;
    if (in.caught || in.stop == PreemptStop::Error) return PhraseOutcome::Error;
    if (in.stop == PreemptStop::Cancel) return PhraseOutcome::Canceled;
    if (in.stop == PreemptStop::Deadline) return PhraseOutcome::Timeout;
    if (in.validated && in.rejected) return PhraseOutcome::Filtered;
    if (in.has_phrase && in.phrase_sent) return PhraseOutcome::Spoken;
    if (in.has_phrase && !in.phrase_sent) return PhraseOutcome::Canceled;
    return PhraseOutcome::Error;  // defensive: unreachable by construction
}

const char * preempt_system_prompt() {
    return kPreemptSystem;
}

}  // namespace eb
