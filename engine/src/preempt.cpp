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

#include "asr_text.h"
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
#include <random>

namespace eb {

namespace {

using Clock = std::chrono::steady_clock;

// Neutral, persona-agnostic default pre-emptive opening prompt (used when the client does not supply
// extension.preempt.system_prompt).  Clients with a specific character persona pass their own prompt via
// session.create extension.preempt.system_prompt.
// `--preempt-eval --prompt-check --gguf` verifies every 你： example is accepted by preempt_phrase with
// P == X and <= kPhraseMaxTokens tokens, and n_head + 192 + n_tail <= n_batch.
const char kPreemptSystem[] =
    "你是语音对话里先开口的第一句简短口语开头，完整回答立刻接在后面。\n"
    "根据用户的话，顺着话题或情绪只输出一句 3 到 6 字自然口语开头，以中文逗号「，」结尾并立刻停。\n"
    "规则：\n"
    "1. 顺着用户的话题、物品或情绪自然接话，不千篇一律说套话。\n"
    "2. 绝不直接回答问题、不猜晴雨涨跌对错、不说任何数字或时间。\n"
    "3. 绝不原样复读或反问用户，不把用户说的「我」说成自己。\n"
    "4. 对方累、烦、难过或生气时温柔安慰，不要笑；对方说晚安就温柔道晚安。\n"
    "5. 只输出这一句，不描写动作、不带括号、不超过 6 个字。\n"
    "\n"
    "示例：\n"
    "用户：明天深圳会出太阳吗？\n"
    "你：明天天气呀，\n"
    "用户：今天油价涨了还是跌了？\n"
    "你：今天油价呀，\n"
    "用户：帮我把客厅风扇关掉。\n"
    "你：好马上关风扇，\n"
    "用户：七十八加五十九是多少？\n"
    "你：这道算术题呀，\n"
    "用户：为什么大海是咸的？\n"
    "你：大海为什么咸，\n"
    "用户：中午吃拉面还是盖浇饭？\n"
    "你：拉面还是盖浇，\n"
    "用户：我刚通过了面试啦！\n"
    "你：哇恭喜你呀，\n"
    "用户：今天开会好晚累趴了。\n"
    "你：哎呀辛苦啦，\n"
    "用户：看看我新买的耳机。\n"
    "你：让我看看耳机，\n"
    "用户：放一首林俊杰的歌。\n"
    "你：好来首林俊杰，\n"
    "用户：提醒我明天下午交报告。\n"
    "你：好帮你记下啦，\n"
    "用户：你记得我爱喝什么吗？\n"
    "你：嗯让我想想，\n"
    "用户：你今天声音真好听。\n"
    "你：谢谢夸奖呀，\n"
    "用户：我困了先去睡啦。\n"
    "你：好晚安哦，\n"
    "用户：你好呀，最近怎么样？\n"
    "你：你好呀，\n"
    "用户：好吧。\n"
    "你：嗯好的，";

// §5.1.1: the three prompt parts.  Head and tail are tokenized with parse_special = true, the persona and
// transcript with parse_special = false (a literal <|im_end|> inside it stays text, C31).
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
    std::vector<llama_token> head_open;   // "<|im_start|>system\n"
    std::vector<llama_token> head_sys;    // "<|im_start|>system\n" + kPreemptSystem
    std::vector<llama_token> head_close;  // "<|im_end|>\n<|im_start|>user\n"
    std::vector<llama_token> head;        // head_sys + head_close (default when persona is empty)
    std::vector<llama_token> tail;        // §5.1.1 part 3, tokenized once at load
    std::vector<llama_token> cached_kv;   // prompt prefix currently resident in KV cache (seq 0)
    std::mt19937 rng{std::random_device{}()};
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
        cached_kv.clear();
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

    // Mild top-k / top-p temperature sampling (temp=0.25, top_k=6, top_p=0.80) for subtle phrasing
    // variety within the right intent without ever knocking the model into the wrong intent category.
    llama_token sample_mild(const float * lg, float * margin, const std::vector<llama_token> & /*pen_tokens*/) {
        constexpr int kTopK = 6;
        constexpr float kTemp = 0.25f;
        constexpr float kTopP = 0.80f;
        struct Cand {
            llama_token id;
            float val;
        };
        Cand top[kTopK];
        int n_top = 0;
        for (int v = 0; v < n_vocab; ++v) {
            const float val = lg[v];
            if (!std::isfinite(val)) {
                continue;
            }
            if (n_top < kTopK) {
                top[n_top++] = {v, val};
                if (n_top == kTopK) {
                    std::sort(top, top + n_top, [](const Cand & a, const Cand & b) { return a.val > b.val; });
                }
            } else if (val > top[kTopK - 1].val) {
                top[kTopK - 1] = {v, val};
                for (int j = kTopK - 1; j > 0 && top[j].val > top[j - 1].val; --j) {
                    std::swap(top[j], top[j - 1]);
                }
            }
        }
        if (n_top == 0) {
            return argmax(lg, margin);
        }
        if (n_top < kTopK) {
            std::sort(top, top + n_top, [](const Cand & a, const Cand & b) { return a.val > b.val; });
        }
        *margin = n_top >= 2 ? (top[0].val - top[1].val) : 0.0f;
        if (n_top == 1 || (top[0].val - top[1].val) > 1.8f) {
            return top[0].id;
        }
        float probs[kTopK];
        float sum = 0.0f;
        for (int i = 0; i < n_top; ++i) {
            probs[i] = std::exp((top[i].val - top[0].val) / kTemp);
            sum += probs[i];
        }
        if (!(sum > 0.0f) || !std::isfinite(sum)) {
            return top[0].id;
        }
        float cum = 0.0f;
        int keep = 1;
        for (int i = 0; i < n_top; ++i) {
            probs[i] /= sum;
            cum += probs[i];
            keep = i + 1;
            if (cum >= kTopP) {
                break;
            }
        }
        std::uniform_real_distribution<float> dist(0.0f, cum);
        float r = dist(rng);
        float acc = 0.0f;
        for (int i = 0; i < keep; ++i) {
            acc += probs[i];
            if (r <= acc) {
                return top[i].id;
            }
        }
        return top[keep - 1].id;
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
             Clock::time_point t_entry, const PreemptContext & pctx, PreemptDebug * dbg, PreemptResult & r);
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
    cp.type_k = GGML_TYPE_Q8_0;
    cp.type_v = GGML_TYPE_Q8_0;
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
    head_open = tokenize(vocab, kHeadOpen, true);
    head_sys = tokenize(vocab, std::string(kHeadOpen) + kPreemptSystem, true);
    head_close = tokenize(vocab, kHeadClose, true);
    head = head_sys;
    head.insert(head.end(), head_close.begin(), head_close.end());
    tail = tokenize(vocab, kTail, true);
    cached_kv.clear();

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
        // Seed KV cache with the static system prefix so turn 1 already benefits from prefix reuse.
        if (process(head_sys.data(), head_sys.size(), 0) == 0) {
            llama_synchronize(ctx);
            cached_kv = head_sys;
        } else {
            llama_memory_clear(llama_get_memory(ctx), true);
            cached_kv.clear();
        }
        info.warmup_ms = ms_since(tw);
    }
    info.loaded = true;
    loaded = true;
    return true;
}

void Preempt::Impl::run(const std::string & transcript, const std::atomic<bool> * cancel, Clock::time_point deadline,
                        Clock::time_point t_entry, const PreemptContext & pctx, PreemptDebug * dbg, PreemptResult & r) {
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

    // Build prompt:
    //   If pctx.system_prompt is set (from session.create extension.preempt.system_prompt):
    //     system: kHeadOpen + pctx.system_prompt [parse_special = false] + kHeadClose
    //   Otherwise (neutral default):
    //     system: kHeadOpen + kPreemptSystem (+ optional "\n说话口吻参考：" + persona) + kHeadClose
    //   user: (optional prev_assistant + "用户：") + transcript  [parse_special = false]
    //   tail: kTail
    // When system_prompt/persona/prev_assistant are all empty, the token sequence matches the exact
    // head + tokenize(transcript, false) + tail layout expected by --preempt-eval template parity checks.
    std::vector<llama_token> user_tokens;
    std::string user_prefix;
    if (!pctx.prev_assistant.empty()) {
        user_prefix += "上一句你刚说：" + pctx.prev_assistant + "\n用户：";
    }
    if (!user_prefix.empty()) {
        const std::vector<llama_token> up = tokenize(vocab, user_prefix, false);
        user_tokens.insert(user_tokens.end(), up.begin(), up.end());
    }
    const std::vector<llama_token> x = tokenize(vocab, transcript, false);
    user_tokens.insert(user_tokens.end(), x.begin(), x.end());

    auto build_ids = [&](bool use_custom_sys) {
        std::vector<llama_token> out;
        out.reserve(head.size() + user_tokens.size() + tail.size() + 128);
        if (use_custom_sys && !pctx.system_prompt.empty()) {
            out.insert(out.end(), head_open.begin(), head_open.end());
            const std::vector<llama_token> cs = tokenize(vocab, pctx.system_prompt, false);
            out.insert(out.end(), cs.begin(), cs.end());
            out.insert(out.end(), head_close.begin(), head_close.end());
        } else if (pctx.persona.empty()) {
            out.insert(out.end(), head.begin(), head.end());
        } else {
            out.insert(out.end(), head_sys.begin(), head_sys.end());
            const std::vector<llama_token> pt = tokenize(vocab, "\n说话口吻参考：" + pctx.persona, false);
            out.insert(out.end(), pt.begin(), pt.end());
            out.insert(out.end(), head_close.begin(), head_close.end());
        }
        out.insert(out.end(), user_tokens.begin(), user_tokens.end());
        out.insert(out.end(), tail.begin(), tail.end());
        return out;
    };

    std::vector<llama_token> ids = build_ids(true);
    // If a client-provided custom system_prompt overflows n_batch/n_ctx, fall back cleanly to the built-in default.
    if (!pctx.system_prompt.empty() &&
        ((int) ids.size() > (int) llama_n_batch(ctx) || (int) ids.size() + kPhraseMaxTokens > (int) llama_n_ctx(ctx))) {
        ids = build_ids(false);
    }

    // Tokenize first token of recent phrases (kept for future tuning).
    std::vector<llama_token> recent_first_tokens;
    for (const std::string & rp : pctx.recent_phrases) {
        const std::vector<llama_token> rt = tokenize(vocab, rp, false);
        if (!rt.empty()) {
            recent_first_tokens.push_back(rt[0]);
        }
    }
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

    // Reuse KV cache for the longest common prompt prefix (head_sys + persona stays cached across turns!).
    llama_memory_t mem = llama_get_memory(ctx);
    size_t common = 0;
    const size_t max_common = std::min(cached_kv.size(), ids.size() > 0 ? ids.size() - 1 : 0);
    while (common < max_common && cached_kv[common] == ids[common]) {
        ++common;
    }
    if (common > 0) {
        if (!llama_memory_seq_rm(mem, 0, (llama_pos) common, -1)) {
            llama_memory_clear(mem, true);
            common = 0;
            cached_kv.clear();
        }
    } else {
        llama_memory_clear(mem, true);
        cached_kv.clear();
    }

    const auto tp = Clock::now();
    int32_t rc = process(ids.data() + common, ids.size() - common, (llama_pos) common);
    if (rc != 0) {
        cached_kv.clear();
        llama_memory_clear(mem, true);
        snprintf(buf, sizeof buf, "process %d", (int) rc);
        r.stop = PreemptStop::Error;
        r.error = buf;
        return;
    }
    llama_synchronize(ctx);
    cached_kv = ids;
    r.prefill_ms = ms_since(tp);

    std::vector<std::string> pieces;
    std::string out;
    llama_pos pos = (llama_pos) ids.size();
    const bool use_greedy = pctx.greedy || (dbg != nullptr && dbg->want_logits);
    static const std::vector<llama_token> kNoPen;
    size_t skip_prefix_pieces = 0;  // if step <= 2 emitted an interjection + comma ("哇，"), decode past it
    for (int step = 0; step < kPhraseMaxTokens; step++) {
        const float * lg = llama_get_logits_ith(ctx, -1);
        if (!lg) {
            r.stop = PreemptStop::Error;
            r.error = "no logits";
            return;
        }
        float margin = 0;
        const llama_token tok =
            use_greedy ? argmax(lg, &margin) : sample_mild(lg, &margin, step == 0 ? recent_first_tokens : kNoPen);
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
        PhraseStep k = PhraseStep::Continue;
        if (skip_prefix_pieces == 0) {
            k = phrase_step(pieces, eog, kPhraseMaxTokens, out);
            // If the model put a comma right after a 1-2 char interjection (e.g. "哇，" / "嗯，"), don't
            // stop early into S3 rejection; allow decoding the actual short clause after that comma.
            if (k == PhraseStep::Punct && !eog && (int) pieces.size() < kPhraseMaxTokens) {
                std::string why;
                if (preempt_phrase(out, &why).empty() && (why == "S1" || why == "S3")) {
                    skip_prefix_pieces = pieces.size();
                    k = PhraseStep::Continue;
                    out.clear();
                }
            }
        } else {
            std::vector<std::string> tail_pieces(pieces.begin() + (ptrdiff_t) skip_prefix_pieces, pieces.end());
            std::string tail_out;
            k = phrase_step(tail_pieces, eog, kPhraseMaxTokens - (int) skip_prefix_pieces, tail_out);
            if (k != PhraseStep::Continue) {
                std::string head_text;
                for (size_t i = 0; i < skip_prefix_pieces; ++i) {
                    head_text += pieces[i];
                }
                out = head_text + tail_out;
            }
        }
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
    PreemptContext pctx;
    pctx.greedy = true;
    return generate(transcript, cancel, deadline, pctx, debug);
}

PreemptResult Preempt::generate(const std::string & transcript, const std::atomic<bool> * cancel,
                                std::chrono::steady_clock::time_point deadline, const PreemptContext & ctx,
                                PreemptDebug * debug) {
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
        impl_->run(transcript, cancel, deadline, t_entry, ctx, debug, r);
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

std::string extract_preempt_persona(const std::string & instructions) {
    std::string s = py_strip(instructions);
    if (s.empty()) {
        return std::string();
    }
    // Cut before rule lists ("说话规则", "规则：", "\n1.", "\n- ") so only the character/tone description remains.
    static const char * const kRuleMarkers[] = {
        "\n说话规则", "\n规则", "\n输出规则", "\n注意", "\n1.", "\n1、", "说话规则：", "说话规则:",
    };
    size_t cut = s.size();
    for (const char * m : kRuleMarkers) {
        const size_t pos = s.find(m);
        if (pos != std::string::npos && pos < cut) {
            cut = pos;
        }
    }
    s.resize(cut);
    // Collapse newlines and repeated whitespace into a single space.
    std::string flat;
    flat.reserve(s.size());
    bool prev_space = false;
    for (unsigned char c : s) {
        if (c == '\r' || c == '\n' || c == '\t' || c == ' ') {
            if (!flat.empty() && !prev_space) {
                flat.push_back(' ');
                prev_space = true;
            }
        } else {
            flat.push_back((char) c);
            prev_space = false;
        }
    }
    flat = py_strip(flat);
    // Keep identity (short first clause) + tone/personality (trailing sentences) when the persona block
    // contains a multi-sentence visual/outfit description, so 0.6B stays in voice without narrating looks.
    constexpr size_t kMaxPersonaCp = 80;
    if (cp_len(flat) > kMaxPersonaCp) {
        const std::string sep = "。";
        std::vector<std::string> sents;
        size_t pos = 0;
        while (pos < flat.size()) {
            const size_t next = flat.find(sep, pos);
            if (next == std::string::npos) {
                std::string tail_s = py_strip(flat.substr(pos));
                if (!tail_s.empty()) {
                    sents.push_back(std::move(tail_s));
                }
                break;
            }
            std::string seg = py_strip(flat.substr(pos, next - pos + sep.size()));
            if (!seg.empty()) {
                sents.push_back(std::move(seg));
            }
            pos = next + sep.size();
        }
        if (sents.size() >= 3) {
            // Take only the short identity clause before the first comma of sentence 0 + trailing tone sentences.
            std::string ident = sents.front();
            const size_t comma = ident.find("，");
            if (comma != std::string::npos && comma > 0) {
                ident = ident.substr(0, comma) + "。";
            }
            std::string suffix;
            for (size_t i = sents.size(); i-- > 1;) {
                const std::string cand = sents[i] + suffix;
                if (cp_len(ident) + cp_len(cand) <= kMaxPersonaCp) {
                    suffix = cand;
                } else {
                    break;
                }
            }
            if (!suffix.empty()) {
                flat = ident + suffix;
            }
        }
        if (cp_len(flat) > kMaxPersonaCp) {
            flat = cp_prefix(flat, kMaxPersonaCp);
        }
    }
    return flat;
}

}  // namespace eb
