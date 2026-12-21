#pragma once
// The fourth engine (PHASE9 Phase 4, plan §2.6): Qwen3-0.6B Q4_K_M generating the pre-emptive phrase.
// Threads: load() on the loader thread (or a tool's main) once; generate() on turn threads, serialized by
// Preempt::mu (an engine compute lock outside the session lock order, phase4_interfaces.md §4).
//
// Contract: var/bench/phase9/phase4_interfaces.md §5.1 (step 3; constants re-set by step 4).  Pimpl: this
// header does not include llama.h.  preempt.cpp is compiled into echobridge_gateway, not core, because it
// calls text.h (phrase_step, A13).  Tools: echobridge-gateway-tool --preempt-eval / --preempt-bench
// (tools/gw_preempt.cpp).

#include <atomic>
#include <chrono>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace eb {

inline constexpr int kPhraseMaxTokens = 10;     // stop at first punctuation or 10 tokens (<= kPhraseMaxChars=12)
inline constexpr int kPreemptDeadlineMs = 200;  // from t_completed

struct PreemptParams {
    std::string model_path;   // Settings::preempt_gguf, already expand_user'd
    bool gpu = true;          // false: n_gpu_layers 0 (tools: --cpu, CPU parity)
    int n_ctx = 1024;         // system + persona + prev reply + max 192-tok transcript + 10 gen <= 1024
    int n_batch = 1024;
    int n_ubatch = 256;       // keeps compute buffer lean for 1.7B while prefill splits n_batch transparently
    int n_outputs_max = 1;    // llama_context_params::n_outputs_max (fork llama.h:385, "0 = n_batch"); saves ≈ 297 MiB
    int n_threads = 4;        // n_threads and n_threads_batch
    bool warmup = true;       // the two-part warm-up inside load() (plan §2.6)
};

// Optional per-turn context for persona-aligned, context-aware pre-emptive phrases.
struct PreemptContext {
    std::string system_prompt;               // optional per-session override from extension.preempt.system_prompt
    std::string persona;                     // compact persona snippet from session.instructions (used when system_prompt is empty)
    std::string prev_assistant;              // last spoken assistant reply (<= 40 cp)
    std::vector<std::string> recent_phrases; // last 1-2 spoken preempt phrases
    bool greedy = false;                     // false = mild sampling (temp=0.25, top_k=6, top_p=0.80); true = argmax
};

enum class PreemptStop { Punct, Eog, Cap, Cancel, Deadline, Error };
const char * preempt_stop_name(PreemptStop s);  // "punct" "eog" "cap" "cancel" "deadline" "error"

struct PreemptResult {
    std::string text;           // ok(): the raw phrase, valid UTF-8 (phrase_step's `out`); "" otherwise
    PreemptStop stop = PreemptStop::Error;
    int tokens = 0;             // generated non-EOG tokens consumed (≤ kPhraseMaxTokens)
    int n_prompt = 0;           // prompt tokens (0: not tokenized)
    double lock_wait_ms = 0;    // entry -> Preempt::mu acquired (0 if it returned before the lock)
    double prefill_ms = 0;      // the prompt llama_process (0 if not run)
    double decode_ms = 0;       // sum of the per-token llama_process calls
    double gen_ms = 0;          // entry -> return, everything included
    std::string error;          // Error only: short reason ("not loaded", "prompt too long n=%d", "process %d",
                                // "exception: ..."); never the transcript
    bool ok() const { return stop == PreemptStop::Punct || stop == PreemptStop::Eog || stop == PreemptStop::Cap; }
};

// Tools only (parity, eval).  Filled when a non-null pointer is passed; production passes nullptr.
struct PreemptDebug {
    bool want_logits = false;              // in: copy the prefill's last-row logits into logits0
    std::vector<int32_t> prompt_ids;       // the hand-built prompt's token ids (P0)
    std::vector<float> logits0;            // n_vocab floats, first step (P1); empty unless want_logits
    std::vector<int32_t> tokens;           // every sampled id in order, a final EOG included
    std::vector<std::string> pieces;       // llama_token_to_piece(.., 0, false) of each non-EOG id (raw bytes)
    std::vector<float> step_margin;        // per step: top-1 minus top-2 logit (near-tie listing, G-P)
};

struct PreemptInfo {
    bool loaded = false;
    uint64_t model_bytes = 0;   // llama_model_size (fork llama.h:664)
    int n_vocab = 0;
    int n_ctx = 0, n_batch = 0, n_ubatch = 0;  // read back: llama_n_ctx / llama_n_batch / llama_n_ubatch (llama.h:589-590)
    int n_outputs_max = 0;      // as requested (the fork has no getter)
    double load_ms = 0;         // model + context, warm-up excluded
    double warmup_ms = 0;       // both warm-up parts
};

class Preempt {
public:
    Preempt();
    ~Preempt();   // frees context and model; never runs while generate() runs (teardown order, §5.6)
    Preempt(const Preempt &) = delete;
    Preempt & operator=(const Preempt &) = delete;

    // Loader thread, once.  backend_init_once() (common.h), model with n_gpu_layers 999 (0 if !gpu), context
    // from params (flash_attn ENABLED, type_k/type_v F16, embeddings off, n_seq_max 1, no_perf), then the
    // warm-up when params.warmup: (1) a max-length prompt (system head + a 192-token synthetic transcript,
    // ≤ n_batch; step 4's --prompt-check keeps n_head + 192 + n_tail ≤ n_batch, §8.1) and (2) one typical
    // prompt (≈ 270 tokens), each followed by 4 decode steps and a KV clear.
    // false + *error (short; no file contents) on any failure; the object then stays unusable (generate ->
    // Error "not loaded").  Takes Preempt::mu.  Never throws.
    bool load(const PreemptParams & params, std::string * error);

    // Takes Preempt::mu; binds the preempt llama context to the given hardware CUDA stream priority.
    void    set_stream_priority(int32_t cuda_prio);
    int32_t get_stream_priority() const;

    // Any thread, never under another lock.  Blocks on Preempt::mu, then GPU compute.  Never throws (every
    // exception becomes Error).  cancel may be null.  Checks, in this order, "*cancel -> Cancel" then
    // "now > deadline -> Deadline": at entry, after taking the lock, and before each decode llama_process
    // (the prefill and each decode are not interruptible: abort_callback does not work on CUDA).
    // Algorithm: KV clear (llama_memory_clear); hand-built prompt (§5.1.1); prefill in one llama_process;
    // then for step 0..kPhraseMaxTokens-1: greedy argmax of the last row (llama_get_logits_ith(ctx, -1)),
    // eog = llama_vocab_is_eog, append the piece unless eog, k = phrase_step(pieces, eog, kPhraseMaxTokens,
    // out); k != Continue -> return {out, k}; checks; decode the token.  Prompt > n_batch -> Error.
    PreemptResult generate(const std::string & transcript, const std::atomic<bool> * cancel,
                           std::chrono::steady_clock::time_point deadline, PreemptDebug * debug = nullptr);
    PreemptResult generate(const std::string & transcript, const std::atomic<bool> * cancel,
                           std::chrono::steady_clock::time_point deadline, const PreemptContext & ctx,
                           PreemptDebug * debug = nullptr);

    PreemptInfo info() const;   // any thread; fixed after load()

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

// Phrase-outcome derivation (plan §6.2; A22, rev. 4): pure, any thread, no lock.  Lives here, not in session.h,
// so `--preempt-eval --outcome-check` can table-test it on the CPU at step 3.
enum class PhraseOutcome { Spoken, Filtered, Timeout, Canceled, Error, Off };
inline constexpr int kPhraseOutcomes = 6;
const char * phrase_outcome_name(PhraseOutcome o);  // "spoken" "filtered" "timeout" "canceled" "error" "off"
struct PhraseOutcomeInput {
    bool enabled = false;                  // a Preempt was loaded when the turn started
    bool caught = false;                   // generate()/preempt_phrase threw at the call site
    PreemptStop stop = PreemptStop::Error; // generate()'s stop
    bool validated = false;                // preempt_phrase ran (stop was Punct/Eog/Cap)
    bool rejected = false;                 // preempt_phrase returned "" with a reason
    bool has_phrase = false;               // P != ""
    bool phrase_sent = false;              // P's output_text.delta was sent
};
// First match: !enabled -> Off; caught || stop == Error -> Error; stop == Cancel -> Canceled;
// stop == Deadline -> Timeout; validated && rejected -> Filtered; has_phrase && phrase_sent -> Spoken;
// has_phrase && !phrase_sent -> Canceled; otherwise -> Error (defensive, unreachable by construction).
PhraseOutcome phrase_outcome(const PhraseOutcomeInput & in);

// kPreemptSystem (plan §2.6), for tools: --prompt-check, --emit-messages, the HF reference.
const char * preempt_system_prompt();

// Extracts a compact character/tone persona snippet from client session.instructions (before rule lists,
// collapsed to a single line, capped at 160 UTF-8 code points) for PreemptContext::persona.
std::string extract_preempt_persona(const std::string & instructions);

}  // namespace eb
