#pragma once

// Qwen3-ASR-0.6B on the llama.cpp fork: audio encoder (mtmd qwen3a) + Qwen3 text
// model (libllama), greedy.  The prompt and the text post-processing match what
// the gateway gets from vLLM 0.32's /v1/audio/transcriptions.

#include "asr_text.h"

#include <array>
#include <atomic>
#include <cstdint>
#include <limits>
#include <memory>
#include <string>
#include <vector>

namespace eb {

struct AsrParams {
    std::string model_path;    // qwen3asr text GGUF (arch qwen3vl)
    std::string mmproj_path;   // qwen3a audio-encoder GGUF
    bool gpu       = true;     // false: CPU only (parity); also run with CUDA_VISIBLE_DEVICES= for a pure-CPU check
    int  n_ctx     = 1024;     // system turn (<=400-char context, <=400 tok) + 30 s audio (390) + suffix (10) + 192 out
    int  n_batch   = 1024;     // one llama_process takes the fused prefill (audio rows + suffix + draft); keep >= n_ctx:
                               // a fast pass whose rows + suffix do not fit takes the sequential prefill, no draft
    int  n_ubatch  = 512;      // explicit ubatch size
    int  n_outputs_max = 97;   // 1 + kMaxDraftFeed (96): cuts text compute buffer from ~306 MiB to ~65 MiB (Phase 5)
    int  n_threads = 4;
    int  max_new_tokens = 192; // ECHOBRIDGE_ASR_MAX_NEW_TOKENS
    bool warmup    = true;     // real shapes in load(): 0.5 s zeros, 3 s and 8.5 s of low noise, both paths, draft verifies
    bool capture_mel = false;  // parity: hook mtmd cb_eval to copy the encoder input (AsrDebug::mel)
    // fast path tie guard: when any token of a fast pass was decided by a top-1/top-2 logit margin below
    // this, the fast result is discarded and the pass re-runs on the sequential path (the reference
    // numerics), on the same encoder rows.  0: off.  0.25 is about 1.8x the largest fast-vs-sequential
    // margin difference measured on FLEURS-100 (0.137 over 2397 steps); not tuned on CER.
    float tie_margin = 0.25f;
};

struct AsrRequest {
    std::string language = "Chinese";   // name or code (zh/en/ja/ko/yue; yue stays "yue" in the prompt, as in vLLM); "" = auto
    std::string context;                // vLLM `prompt`; sanitized then NFC-normalized like vLLM, not stripped; "" = no system turn
    int  max_new_tokens = -1;           // -1 = params; 0 = vLLM default rule (512 - prompt_len), used by CER
    // fast path: AsrResult::tokens of an earlier pass (its stop token included, if it had one), verified
    // in the prefill batch; tokens after its first stop token and past the cap are ignored
    const std::vector<int32_t> * draft = nullptr;
    // true (production): cached prompt-head KV (computed alone, by the sequential path's call, so it
    // does not depend on which pass saw the head first), one fused prefill call (audio rows + suffix +
    // draft), draft verify, then one-token greedy.  Exact greedy apart from batched-matmul rounding
    // near ties, which the tie guard (tie_margin) hands to the sequential path.
    // false: chunk-by-chunk prefill on a cleared KV + 1-token decode, no draft, no head reuse (parity).
    bool fast = true;
    // fast path: the tie guard's threshold; < 0: AsrParams::tie_margin; 0: off (partials, warm-up)
    float tie_margin = -1.0f;
};

struct AsrResult {
    std::string text;                   // post-processed exactly like vLLM + gateway
    std::string language;               // code ("zh"); auto mode: parsed from "language X", "" if none
    std::vector<int32_t> tokens;        // generated ids incl. the stop token (next draft, parity)
    int  n_prompt = 0, n_audio = 0;
    bool eos = false, truncated = false, cancelled = false;
};

struct AsrStats {
    double tokenize_ms = 0, encode_ms = 0, prefill_ms = 0, first_token_ms = 0, decode_ms = 0, total_ms = 0;
    std::vector<float> window_ms;       // per 800-frame window (window 0 includes the mel)
    // n_reused: head tokens whose cached KV was kept; n_prefill: prompt entries processed this pass;
    // n_draft: draft positions that could be accepted (up to its stop token, within the cap);
    // n_accepted: of those, equal to the greedy token; n_steps: one-token calls after the prefill
    int n_reused = 0, n_prefill = 0, n_draft = 0, n_accepted = 0, n_steps = 0;
    // tie guard.  tie_rerun: the fast result was discarded; the fields above (but tokenize/encode)
    // then describe the sequential re-run, whose result is returned (a cancelled re-run returns the
    // discarded fast tokens instead: a cancelled result is only a draft).  min_margin: the smallest
    // top-1/top-2 logit margin over the decisions of the returned tokens, or of the discarded fast
    // pass when tie_rerun (a non-finite top logit counts as 0).  fast_ms_discarded: that fast pass's
    // prefill + decode.
    bool tie_rerun = false;
    float min_margin = std::numeric_limits<float>::infinity();
    double fast_ms_discarded = 0;
};

struct AsrDebug {                       // parity hooks, nullptr in production
    std::vector<int32_t> prompt_ids;    // 151676 at the audio rows
    std::vector<float> audio_embd, logits0;   // [n_audio, 1024], [n_vocab] at the last prompt position
    std::vector<float> mel;             // encoder input `inp_chunks` per window, [n_chunks][128][100] (needs capture_mel)
    std::vector<std::array<int32_t, 2>> step_top2;
    std::vector<float> step_margin;     // top-1 minus top-2 logit, per generated token
};

class Asr {
public:
    Asr();
    ~Asr();
    Asr(const Asr &) = delete;
    Asr & operator=(const Asr &) = delete;

    bool load(const AsrParams & params);

    // Owner thread only: sets CUDA stream priority for both the audio encoder (mtmd) and text decoder (llama).
    void    set_stream_priority(int32_t cuda_prio);
    int32_t get_stream_priority() const;
    int32_t get_mtmd_stream_priority() const;

    // One utterance, mono 16 kHz.  Single-threaded: call from the owner thread only.
    // *cancel may be set from any thread; it is checked before each window encode,
    // before the prefill (the sequential prefill: before each chunk) and before every decode
    // step (result.cancelled, returns true).
    // *live_prio (optional): polled by the owner thread at the same checkpoints so an in-flight
    // speculative pass promoted by final() immediately upgrades its CUDA stream priority.
    bool transcribe(const float * pcm16k, size_t n, const AsrRequest & req, AsrResult & result,
                    AsrStats * stats = nullptr, const std::atomic<bool> * cancel = nullptr, AsrDebug * debug = nullptr,
                    const std::atomic<int32_t> * live_prio = nullptr);
    // int16 samples, scaled by 1/32768 like soundfile
    bool transcribe(const int16_t * pcm16k, size_t n, const AsrRequest & req, AsrResult & result,
                    AsrStats * stats = nullptr, const std::atomic<bool> * cancel = nullptr, AsrDebug * debug = nullptr,
                    const std::atomic<int32_t> * live_prio = nullptr);

private:
    struct Impl;
    std::unique_ptr<Impl> impl;
};

}  // namespace eb
