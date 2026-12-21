#include "asr.h"

#include "common.h"
#include "ggml-backend.h"
#include "llama.h"
#include "mtmd.h"
#include "mtmd-helper.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <iterator>

namespace eb {

namespace {

// ids the prompt and the stop rule rely on; load() checks them against the GGUF vocab
constexpr llama_token kEndOfText = 151643, kImStart = 151644, kImEnd = 151645, kAudioStart = 151669,
                      kAudioEnd = 151670, kAudioPad = 151676, kAsrText = 151704;
// vLLM's cap without max_completion_tokens is max_model_len - prompt_len (the CER baseline ran that way)
constexpr int kVllmMaxModelLen = 512;
// fast path: draft tokens fed to one verify (later ones are left to one-token steps).  libllama grows
// its pinned host logits buffer whenever a call has more output rows than any before (+25-55 ms
// measured), so load() warms a verify of this size once: (1 + 96) rows x 151936 x 4 B = 59 MB host.
constexpr int kMaxDraftFeed = 96;

// generation_config eos [151643, 151645], explicit rather than the GGUF's single eos
bool is_stop(llama_token t) {
    return t == kEndOfText || t == kImEnd;
}

bool cancelled(const std::atomic<bool> * cancel) {
    return cancel && cancel->load(std::memory_order_relaxed);
}

// vLLM get_generation_prompt; M is replaced by <|audio_start|>, one chunk per 800-frame window, <|audio_end|>.
// vLLM sanitizes the context, then its tokenizer applies NFC; in that order, because NFC can merge
// a '>' with a following U+0338 and hide a <|...|> from the sanitizer.  vLLM normalizes the text
// between added tokens: the one difference left is an added-token string kept by the sanitizer
// (<think>, <tool_call>, ...) directly followed by U+0338, which only we compose with its '>'.
std::string build_prompt(const std::string & context, const std::string & lang_name) {
    std::string p;
    const std::string ctx = utf8_nfc(asr_sanitize_context(context));
    if (!ctx.empty()) {
        p += "<|im_start|>system\n" + ctx + "<|im_end|>\n";
    }
    p += "<|im_start|>user\n";
    p += mtmd_default_marker();
    p += "<|im_end|>\n<|im_start|>assistant\n";
    if (!lang_name.empty()) {
        p += "language " + lang_name + "<asr_text>";
    }
    return p;
}

// auto mode: "language Chinese<asr_text>..." -> "zh"; "" without the prefix or for "language None"
std::string detected_language(const std::string & raw) {
    const size_t tag = raw.rfind("<asr_text>");
    const std::string head = tag == std::string::npos ? std::string() : py_strip(raw.substr(0, tag));
    if (head.rfind("language ", 0) != 0) {
        return "";
    }
    const std::string name = py_strip(head.substr(9));
    return name == "None" ? "" : asr_language_code(name);
}

}  // namespace

struct Asr::Impl {
    AsrParams params;
    llama_model * model = nullptr;
    llama_context * lctx = nullptr;
    mtmd_context * mctx = nullptr;
    llama_batch_ext * batch = nullptr;
    const llama_vocab * vocab = nullptr;
    int n_vocab = 0, n_embd = 0;
    std::vector<float> * mel_sink = nullptr;  // set only while a parity pass encodes

    ~Impl() {
        if (batch) llama_batch_ext_free(batch);
        if (mctx) mtmd_free(mctx);
        if (lctx) llama_free(lctx);
        if (model) llama_model_free(model);
    }

    // mtmd cb_eval: the encoder input `inp_chunks` (named in qwen3a.cpp), one call per window
    static bool capture_cb(ggml_tensor * t, bool ask, void * user_data) {
        auto * self = static_cast<Impl *>(user_data);
        if (!self->mel_sink || strcmp(t->name, "inp_chunks") != 0 || t->type != GGML_TYPE_F32) {
            return false;  // ask: not needed; never reached for !ask
        }
        if (!ask) {
            const size_t off = self->mel_sink->size(), n = (size_t) ggml_nelements(t);
            self->mel_sink->resize(off + n);
            ggml_backend_tensor_get(t, self->mel_sink->data() + off, 0, n * sizeof(float));
        }
        return true;  // !ask: keep computing the graph
    }

    bool check_vocab() const {
        const struct { const char * text; llama_token id; } want[] = {
            {"<|endoftext|>", kEndOfText}, {"<|im_start|>", kImStart}, {"<|im_end|>", kImEnd},
            {"<|audio_start|>", kAudioStart}, {"<|audio_end|>", kAudioEnd}, {"<|audio_pad|>", kAudioPad},
            {"<asr_text>", kAsrText},
        };
        for (const auto & w : want) {
            llama_token t[4];
            const int n = llama_tokenize(vocab, w.text, (int32_t) strlen(w.text), t, 4, false, true);
            if (n != 1 || t[0] != w.id) {
                fprintf(stderr, "asr: %s is not token %d in this vocab\n", w.text, w.id);
                return false;
            }
        }
        if (!llama_vocab_is_eog(vocab, kEndOfText) || !llama_vocab_is_eog(vocab, kImEnd)) {
            fprintf(stderr, "asr: <|endoftext|> / <|im_end|> are not end-of-generation tokens\n");
            return false;
        }
        // USER_DEFINED: matched inside text and printed by token_to_piece(special=false), like vLLM's decode
        if (!(llama_vocab_get_attr(vocab, kAsrText) & LLAMA_TOKEN_ATTR_USER_DEFINED)) {
            fprintf(stderr, "asr: <asr_text> is not a user-defined token\n");
            return false;
        }
        return true;
    }

    std::string piece(llama_token t) const {
        std::string s(32, '\0');
        int n = llama_token_to_piece(vocab, t, s.data(), (int32_t) s.size(), 0, false);
        if (n < 0) {
            s.resize((size_t) -n);
            n = llama_token_to_piece(vocab, t, s.data(), (int32_t) s.size(), 0, false);
        }
        s.resize((size_t) std::max(n, 0));
        return s;
    }

    // fast path: the prompt head (chunk 0: system turn + "<|im_start|>user\n<|audio_start|>") whose KV
    // sits at [0, head_ids.size()) of seq 0; empty when the KV holds no reusable head
    std::vector<llama_token> head_ids;
    bool has_prio = false;
    int32_t cur_prio = 0;

    void apply_priority(int32_t prio) {
        if (has_prio && cur_prio == prio) {
            return;
        }
        has_prio = true;
        cur_prio = prio;
        if (lctx) {
            llama_set_stream_priority(lctx, prio);
        }
        if (mctx) {
            mtmd_set_stream_priority(mctx, prio);
        }
    }

    void poll_priority(const std::atomic<int32_t> * live_prio) {
        if (live_prio) {
            apply_priority(live_prio->load(std::memory_order_relaxed));
        }
    }

    bool run(const float * pcm, size_t n, const AsrRequest & req, AsrResult & res, AsrStats & st,
             const std::atomic<bool> * cancel, AsrDebug * dbg, const std::atomic<int32_t> * live_prio);
    bool prefill_fast(const mtmd_input_chunks * chunks, const std::vector<float> & rows,
                      const std::vector<size_t> & row_off, const std::vector<llama_token> & feed,
                      AsrStats & st, std::vector<int32_t> & out_idx);
};

Asr::Asr() : impl(new Impl) {}
Asr::~Asr() = default;

bool Asr::load(const AsrParams & params) {
    backend_init_once();
    impl->params = params;

    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = params.gpu ? 999 : 0;
    impl->model = llama_model_load_from_file(params.model_path.c_str(), mp);
    if (!impl->model) {
        fprintf(stderr, "asr: failed to load %s\n", params.model_path.c_str());
        return false;
    }
    impl->vocab   = llama_model_get_vocab(impl->model);
    impl->n_vocab = llama_vocab_n_tokens(impl->vocab);
    impl->n_embd  = llama_model_n_embd_inp(impl->model);
    if (!impl->check_vocab()) {
        return false;
    }

    llama_context_params cp = llama_context_default_params();
    cp.n_ctx           = (uint32_t) params.n_ctx;
    cp.n_batch         = (uint32_t) params.n_batch;
    cp.n_ubatch        = (uint32_t) params.n_ubatch;
    cp.n_seq_max       = 1;
    cp.n_outputs_max   = (uint32_t) params.n_outputs_max;
    cp.n_threads       = params.n_threads;
    cp.n_threads_batch = params.n_threads;
    cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    cp.no_perf         = true;
    if (!params.gpu) {
        // with weights on the CPU, large batches would still be offloaded to a visible GPU
        cp.offload_kqv = false;
        cp.op_offload  = false;
    }
    impl->lctx = llama_init_from_model(impl->model, cp);
    if (!impl->lctx) {
        fprintf(stderr, "asr: failed to create the text context\n");
        return false;
    }
    if (llama_n_batch(impl->lctx) < llama_n_ctx(impl->lctx)) {
        fprintf(stderr, "asr: n_batch %u < n_ctx %u: a fast pass whose audio rows + suffix exceed n_batch takes the "
                        "sequential prefill without a draft\n", llama_n_batch(impl->lctx), llama_n_ctx(impl->lctx));
    }

    mtmd_context_params mtp = mtmd_context_params_default();
    mtp.use_gpu       = params.gpu;
    mtp.n_threads     = params.n_threads;
    mtp.print_timings = false;
    mtp.warmup        = true;
    if (params.capture_mel) {
        mtp.cb_eval           = &Impl::capture_cb;
        mtp.cb_eval_user_data = impl.get();
    }
    impl->mctx = mtmd_init_from_file(params.mmproj_path.c_str(), impl->model, mtp);
    if (!impl->mctx) {
        fprintf(stderr, "asr: failed to load %s\n", params.mmproj_path.c_str());
        return false;
    }
    if (!mtmd_support_audio(impl->mctx) || mtmd_get_audio_sample_rate(impl->mctx) != 16000) {
        fprintf(stderr, "asr: %s is not a 16 kHz audio encoder\n", params.mmproj_path.c_str());
        return false;
    }
    impl->batch = llama_batch_ext_init(impl->lctx);

    if (params.warmup) {
        // the cold first pass costs ~100-150 ms extra in encode and prefill each: pay it here, on real shapes
        std::vector<float> noise(16000 * 85 / 10);
        uint32_t r = 12345;
        for (float & x : noise) {
            r = r * 1664525u + 1013904223u;
            x = ((float) (r >> 8) / 16777216.0f - 0.5f) * 0.006f;  // about -50 dBFS
        }
        const std::vector<float> zeros(8000);  // the gateway's 0.5 s SILENCE_PCM
        AsrRequest req;
        req.max_new_tokens = 8;
        req.tie_margin = 0;  // shapes only: no sequential re-run, the state after load() as without the guard
        const std::pair<const float *, size_t> clips[] = {
            {zeros.data(), zeros.size()}, {noise.data(), 48000}, {noise.data(), noise.size()}};
        req.fast = false;
        for (const auto & clip : clips) {
            AsrResult res;
            AsrStats st;
            if (!impl->run(clip.first, clip.second, req, res, st, nullptr, nullptr, nullptr)) {
                fprintf(stderr, "asr: warm-up failed\n");
                return false;
            }
        }
        // every encoder window size (1-8 chunks of 100 frames): the first window of an unseen size cost
        // +140 ms measured (a 2-chunk window, 1.9 s utterance).  k + 0.5 s gives k + 1 chunks.  Sequential
        // passes: they clear the KV and the cached head, so the state after load() does not change.
        for (int k = 1; k <= 7; k++) {
            AsrResult res;
            AsrStats st;
            if (!impl->run(noise.data(), (size_t) (16000 * k + 8000), req, res, st, nullptr, nullptr, nullptr)) {
                fprintf(stderr, "asr: warm-up failed\n");
                return false;
            }
        }
        // fast-path shapes: the head alone (first pass; cached from then on) and the fused batch, then
        // draft verifies with 1-to-8, 9-to-16 and >16 logits rows (each its own kernel choice), and one
        // of kMaxDraftFeed tokens (the logits buffer at its final size); the drafts are text tokens,
        // so the noise rejects them and one-token steps follow
        std::vector<llama_token> text(64);
        const char warm_text[] = "今天天气很好，我们一起去公园散步吧，路上可以看看花，听听鸟叫，再买一杯热乎乎的奶茶，慢慢走回家。";
        text.resize((size_t) std::max(0, llama_tokenize(impl->vocab, warm_text, (int32_t) strlen(warm_text),
                                                        text.data(), (int32_t) text.size(), false, false)));
        for (size_t k = 0; !text.empty() && text.size() < (size_t) kMaxDraftFeed; k++) {
            text.push_back(text[k]);
        }
        req.fast = true;
        req.max_new_tokens = kMaxDraftFeed + 1;
        const size_t draft_len[] = {0, 0, 0, 5, 12, 30, 30, (size_t) kMaxDraftFeed};
        const int draft_clip[] = {0, 1, 2, 1, 1, 1, 2, 0};
        for (size_t k = 0; k < std::size(draft_len); k++) {
            const std::vector<llama_token> draft(text.begin(), text.begin() + std::min(draft_len[k], text.size()));
            req.draft = draft.empty() ? nullptr : &draft;
            AsrResult res;
            AsrStats st;
            if (!impl->run(clips[draft_clip[k]].first, clips[draft_clip[k]].second, req, res, st, nullptr, nullptr, nullptr)) {
                fprintf(stderr, "asr: fast-path warm-up failed\n");
                return false;
            }
        }
    }
    return true;
}

void Asr::set_stream_priority(int32_t cuda_prio) {
    impl->apply_priority(cuda_prio);
}

int32_t Asr::get_stream_priority() const {
    return impl->lctx ? llama_get_stream_priority(impl->lctx) : 0;
}

int32_t Asr::get_mtmd_stream_priority() const {
    return impl->mctx ? mtmd_get_stream_priority(impl->mctx) : 0;
}

bool Asr::Impl::run(const float * pcm, size_t n, const AsrRequest & req, AsrResult & res, AsrStats & st,
                    const std::atomic<bool> * cancel, AsrDebug * dbg, const std::atomic<int32_t> * live_prio) {
    poll_priority(live_prio);
    const auto t0 = std::chrono::steady_clock::now();
    const std::string lang_name = asr_language_name(req.language);
    const std::string prompt = build_prompt(req.context, lang_name);

    mtmd::bitmap_ptr bitmap(mtmd_bitmap_init_from_audio(n, pcm));
    mtmd::input_chunks_ptr chunks(mtmd_input_chunks_init());
    mtmd_input_text txt{prompt.c_str(), prompt.size(), /*add_special*/ false, /*parse_special*/ true};
    const mtmd_bitmap * bptr = bitmap.get();
    if (mtmd_tokenize(mctx, chunks.get(), &txt, &bptr, 1) != 0) {
        fprintf(stderr, "asr: tokenize failed (%zu samples)\n", n);
        return false;
    }
    st.tokenize_ms = ms_since(t0);

    // chunks: [head text, one audio chunk per window, suffix text].  Every window is encoded
    // before the prefill and its rows copied out: the next encode overwrites mtmd's output.
    const size_t n_chunks = mtmd_input_chunks_size(chunks.get());
    std::vector<int32_t> ids;
    std::vector<float> rows;
    std::vector<size_t> row_off(n_chunks, 0);
    struct SinkReset { std::vector<float> *& p; ~SinkReset() { p = nullptr; } } sink_reset{mel_sink};
    mel_sink = dbg && params.capture_mel ? &dbg->mel : nullptr;
    for (size_t i = 0; i < n_chunks; i++) {
        const mtmd_input_chunk * ch = mtmd_input_chunks_get(chunks.get(), i);
        if (mtmd_input_chunk_get_type(ch) == MTMD_INPUT_CHUNK_TYPE_TEXT) {
            size_t nt = 0;
            const llama_token * t = mtmd_input_chunk_get_tokens_text(ch, &nt);
            ids.insert(ids.end(), t, t + nt);
            continue;
        }
        if (cancelled(cancel)) {
            res.cancelled = true;
            return true;
        }
        poll_priority(live_prio);
        const size_t nt = mtmd_input_chunk_get_n_tokens(ch);
        const auto te = std::chrono::steady_clock::now();
        if (mtmd_encode_chunk(mctx, ch) != 0) {
            fprintf(stderr, "asr: encoding window %zu failed\n", st.window_ms.size());
            return false;
        }
        const float * e = mtmd_get_output_embd(mctx);
        row_off[i] = rows.size();
        rows.insert(rows.end(), e, e + nt * (size_t) n_embd);
        st.window_ms.push_back((float) ms_since(te));
        st.encode_ms += st.window_ms.back();
        ids.insert(ids.end(), nt, kAudioPad);
        res.n_audio += (int) nt;
    }
    res.n_prompt = (int) ids.size();
    if (dbg) {
        dbg->prompt_ids = ids;
        dbg->audio_embd = rows;
    }
    const int n_ctx = (int) llama_n_ctx(lctx);
    if (res.n_prompt >= n_ctx || n_chunks == 0 ||
        mtmd_input_chunk_get_type(mtmd_input_chunks_get(chunks.get(), n_chunks - 1)) != MTMD_INPUT_CHUNK_TYPE_TEXT) {
        fprintf(stderr, "asr: prompt of %d tokens does not fit n_ctx %d\n", res.n_prompt, n_ctx);
        return false;
    }
    const int want = req.max_new_tokens < 0 ? params.max_new_tokens
                   : req.max_new_tokens == 0 ? kVllmMaxModelLen - res.n_prompt : req.max_new_tokens;
    const int cap = std::max(0, std::min(want, n_ctx - res.n_prompt));

    // fast path: the head (chunk 0) is prefilled by a call of its own; the audio rows, the suffix and
    // the draft feed share one llama_batch_ext of n_batch entries.  When the rows and the suffix alone
    // do not fit (possible only with n_batch < n_ctx), this pass takes the sequential prefill, no draft.
    bool fast = req.fast;
    int room = 0;  // batch entries left for the draft feed
    if (fast) {
        size_t nh = 0;
        const mtmd_input_chunk * ch0 = mtmd_input_chunks_get(chunks.get(), 0);
        if (mtmd_input_chunk_get_type(ch0) == MTMD_INPUT_CHUNK_TYPE_TEXT) {
            mtmd_input_chunk_get_tokens_text(ch0, &nh);
        }
        room = (int) llama_n_batch(lctx) - (res.n_prompt - (int) nh);
        if (room < 1) {
            fprintf(stderr, "asr: %d audio rows + suffix tokens exceed n_batch %u: sequential prefill, no draft\n",
                    res.n_prompt - (int) nh, llama_n_batch(lctx));
            fast = false;
        }
    }

    const float tie = req.tie_margin < 0 ? params.tie_margin : req.tie_margin;
    std::vector<int32_t> fast_tokens;  // the discarded fast result: what a cancelled re-run returns
    bool fast_eos = false;

    // the pass; once more on the sequential path (same encoder rows, no draft) when the tie guard
    // discards a fast result
    for (;;) {
        // fast path: the draft positions that can be accepted (up to and including its first stop token,
        // at most cap) and the tokens fed after the suffix to verify them (no stop token, at most cap - 1:
        // the logits at feed[i] predict token i + 1, and token cap is never needed)
        std::vector<llama_token> dr, feed;
        if (fast && req.draft) {
            for (const int32_t t : *req.draft) {
                if ((int) dr.size() >= cap) {
                    break;
                }
                dr.push_back(t);
                if (is_stop(t)) {
                    break;
                }
            }
            const int nf = std::max(0, std::min({(int) dr.size() - (!dr.empty() && is_stop(dr.back()) ? 1 : 0), cap - 1,
                                                 room, kMaxDraftFeed}));
            feed.assign(dr.begin(), dr.begin() + nf);
            dr.resize(std::min(dr.size(), feed.size() + 1));
        }
        st.n_draft = (int) dr.size();

        if (cancelled(cancel)) {
            res.cancelled = true;
            break;
        }
        poll_priority(live_prio);
        const auto tp = std::chrono::steady_clock::now();
        llama_pos n_past = 0;
        std::vector<int32_t> out_idx;  // fast path: batch index of the logits that predict token i
        if (!fast) {
            // sequential prefill on a cleared KV, chunk by chunk, logits at the last suffix token
            head_ids.clear();
            llama_memory_clear(llama_get_memory(lctx), true);
            for (size_t i = 0; i < n_chunks; i++) {
                if (cancelled(cancel)) {  // per chunk: a tie re-run's prefill is 3-5 calls
                    res.cancelled = true;
                    break;
                }
                const mtmd_input_chunk * ch = mtmd_input_chunks_get(chunks.get(), i);
                const int32_t rc = mtmd_input_chunk_get_type(ch) == MTMD_INPUT_CHUNK_TYPE_TEXT
                    ? mtmd_helper_eval_chunk_single(mctx, lctx, ch, n_past, 0, params.n_batch, i + 1 == n_chunks, &n_past)
                    : mtmd_helper_decode_image_chunk(mctx, lctx, ch, rows.data() + row_off[i], n_past, 0, params.n_batch,
                                                     &n_past, nullptr, nullptr);
                if (rc != 0) {
                    fprintf(stderr, "asr: prefill failed at chunk %zu\n", i);
                    return false;
                }
            }
            if (res.cancelled) {
                llama_synchronize(lctx);  // the previous chunk's call may still be running
                break;
            }
            st.n_prefill = n_past;
        } else {
            if (!prefill_fast(chunks.get(), rows, row_off, feed, st, out_idx)) {
                return false;
            }
            n_past = res.n_prompt;
        }
        llama_synchronize(lctx);
        st.prefill_ms = ms_since(tp);

        const auto td = std::chrono::steady_clock::now();
        float min_margin = std::numeric_limits<float>::infinity();
        auto pick = [&](const float * lg) {
            // the argmax (the first of equal maxima, as std::max_element) and the runner-up, one sweep
            llama_token tok = 0, tok2 = 0;
            float m1 = lg[0], m2 = -std::numeric_limits<float>::infinity();
            for (int v = 1; v < n_vocab; v++) {
                if (lg[v] > m1) {
                    m2 = m1;
                    tok2 = tok;
                    m1 = lg[v];
                    tok = v;
                } else if (lg[v] > m2) {
                    m2 = lg[v];
                    tok2 = v;
                }
            }
            // a non-finite top logit counts as a tie (margin 0), and a NaN margin is kept: either one
            // hands the pass to the sequential path
            const float mg = std::isfinite(m1) ? m1 - m2 : 0.0f;
            if (!(mg >= min_margin)) {
                min_margin = mg;
            }
            if (res.tokens.empty()) {
                st.first_token_ms = ms_since(t0);
            }
            if (dbg) {
                if (res.tokens.empty()) {
                    dbg->logits0.assign(lg, lg + n_vocab);
                }
                dbg->step_top2.push_back({tok, tok2});
                dbg->step_margin.push_back(m1 - m2);
            }
            return tok;
        };

        if (fast) {
            // verify: token i is the argmax of out_idx[i]; draft token i is accepted while it equals token i.
            // The first mismatch (or the token after the last fed draft token) is the next token, not yet fed.
            for (size_t i = 0; (int) res.tokens.size() < cap; i++) {
                const float * lg = llama_get_logits_ith(lctx, out_idx[i]);
                if (!lg) {
                    fprintf(stderr, "asr: no logits at verify step %zu\n", i);
                    return false;
                }
                const llama_token tok = pick(lg);
                res.tokens.push_back(tok);
                const bool match = i < dr.size() && tok == dr[i];
                st.n_accepted += match;
                if (is_stop(tok)) {
                    res.eos = true;
                    break;
                }
                if (!match || i >= feed.size()) {
                    break;
                }
            }
            // the accepted tokens before the last one are in the KV; drop the rejected draft rows
            const int n_kept = std::max(0, (int) res.tokens.size() - 1);
            if (!res.eos && (int) res.tokens.size() < cap && n_kept < (int) feed.size()) {
                llama_memory_seq_rm(llama_get_memory(lctx), 0, (llama_pos) (res.n_prompt + n_kept), -1);
            }
            n_past = res.n_prompt + n_kept;
        }

        // greedy, one token per call; the token that hits the cap is not fed back
        while (!res.eos && (int) res.tokens.size() < cap) {
            if (!res.tokens.empty()) {
                if (cancelled(cancel)) {
                    res.cancelled = true;
                    break;
                }
                poll_priority(live_prio);
                llama_batch_ext_clear(batch);
                const int32_t idx = llama_batch_ext_add_token(batch, 0, res.tokens.back());
                const llama_pos pos = n_past++;
                llama_batch_ext_set_pos(batch, idx, &pos);
                llama_batch_ext_set_output_logits(batch, idx, true);
                if (llama_process(lctx, LLAMA_PROCESS_TYPE_DECODE, batch) != 0) {
                    fprintf(stderr, "asr: decode failed at step %d\n", st.n_steps);
                    return false;
                }
                st.n_steps++;
            }
            const float * lg = llama_get_logits_ith(lctx, -1);
            if (!lg) {
                fprintf(stderr, "asr: no logits\n");
                return false;
            }
            const llama_token tok = pick(lg);
            res.tokens.push_back(tok);
            if (is_stop(tok)) {
                res.eos = true;
            }
        }
        res.truncated = !res.eos && !res.cancelled;
        st.decode_ms = ms_since(td);

        // tie guard: a decision this close may differ from the sequential path's (batched-matmul
        // rounding), so the sequential path decides the whole pass
        if (fast && tie > 0 && !res.cancelled && !(min_margin >= tie)) {
            st.tie_rerun = true;
            st.min_margin = min_margin;
            st.fast_ms_discarded = ms_since(tp);
            st.n_reused = st.n_prefill = st.n_accepted = st.n_steps = 0;
            st.prefill_ms = st.first_token_ms = st.decode_ms = 0;
            fast_tokens = std::move(res.tokens);
            fast_eos = res.eos;
            res.tokens.clear();
            res.eos = res.truncated = false;
            if (dbg) {
                dbg->step_top2.clear();
                dbg->step_margin.clear();
            }
            fast = false;
            continue;
        }
        if (!st.tie_rerun) {
            st.min_margin = min_margin;
        }
        break;
    }
    if (res.cancelled && st.tie_rerun) {
        // a cancelled result only serves as a draft: the complete fast pass is a better one than a
        // sequential prefix
        res.tokens = std::move(fast_tokens);
        res.eos = fast_eos;
    }

    // vLLM's text: a character the cap cut in half is dropped, not replaced
    std::vector<std::string> pieces;
    for (const llama_token t : res.tokens) {
        if (!is_stop(t)) {
            pieces.push_back(piece(t));
        }
    }
    const std::string raw = utf8_stream_decode(pieces);
    res.language = lang_name.empty() ? detected_language(raw) : asr_language_code(req.language);
    res.text = asr_post_process(raw);
    return true;
}

// L1 + L2: the head tokens in a call of their own unless cached, then one llama_process with every
// audio row + the suffix tokens + the draft tokens.  Positions as mtmd_helper_decode_image_chunk /
// eval_chunk_single give them: contiguous, audio rows [p, p, p, p] (mrope 1-D), text tokens [p] (the
// batch expands it to [p, p, p, 0]).  Logits at the last suffix token (out_idx[0]) and at every draft
// token (out_idx[1 + i]).
bool Asr::Impl::prefill_fast(const mtmd_input_chunks * chunks, const std::vector<float> & rows,
                             const std::vector<size_t> & row_off, const std::vector<llama_token> & feed,
                             AsrStats & st, std::vector<int32_t> & out_idx) {
    const size_t n_chunks = mtmd_input_chunks_size(chunks);
    llama_memory_t mem = llama_get_memory(lctx);
    const mtmd_input_chunk * ch0 = mtmd_input_chunks_get(chunks, 0);
    size_t nh = 0;
    const llama_token * h = mtmd_input_chunk_get_type(ch0) == MTMD_INPUT_CHUNK_TYPE_TEXT
        ? mtmd_input_chunk_get_tokens_text(ch0, &nh) : nullptr;
    const bool reuse = nh > 0 && head_ids.size() == nh && std::equal(h, h + nh, head_ids.begin());
    if (reuse) {
        llama_memory_seq_rm(mem, 0, (llama_pos) nh, -1);
    } else {
        head_ids.clear();
        llama_memory_clear(mem, true);
        // the head alone, by the sequential path's own call: every later pass with this head reuses
        // its KV, so it must not depend on the batch of whichever pass saw the head first (the GEMM
        // kernel and its rounding change with the row count)
        if (h) {
            llama_pos np = 0;
            if (mtmd_helper_eval_chunk_single(mctx, lctx, ch0, 0, 0, params.n_batch, false, &np) != 0) {
                fprintf(stderr, "asr: head prefill failed (%zu tokens)\n", nh);
                llama_memory_clear(mem, true);
                return false;
            }
            head_ids.assign(h, h + nh);
        }
    }
    st.n_reused = reuse ? (int) nh : 0;

    const bool mrope = mtmd_decode_use_mrope(mctx);
    llama_batch_ext_clear(batch);
    llama_pos n_past = 0;
    int32_t idx = -1;
    auto add_token = [&](llama_token t) {
        idx = llama_batch_ext_add_token(batch, 0, t);
        const llama_pos p = n_past++;
        return idx >= 0 && llama_batch_ext_set_pos(batch, idx, &p);
    };
    for (size_t i = 0; i < n_chunks; i++) {
        const mtmd_input_chunk * ch = mtmd_input_chunks_get(chunks, i);
        if (mtmd_input_chunk_get_type(ch) == MTMD_INPUT_CHUNK_TYPE_TEXT) {
            size_t nt = 0;
            const llama_token * t = mtmd_input_chunk_get_tokens_text(ch, &nt);
            if (i == 0) {  // the head: in the KV already (cached or just computed)
                n_past += (llama_pos) nt;
                continue;
            }
            for (size_t k = 0; k < nt; k++) {
                if (!add_token(t[k])) {
                    fprintf(stderr, "asr: fused batch is full (n_batch %u)\n", llama_n_batch(lctx));
                    return false;
                }
            }
            continue;
        }
        if (mtmd_decode_use_non_causal(mctx, ch)) {
            fprintf(stderr, "asr: non-causal audio rows cannot share a batch with text\n");
            return false;
        }
        const size_t nt = mtmd_input_chunk_get_n_tokens(ch);
        for (size_t k = 0; k < nt; k++) {
            const llama_embd e = {rows.data() + row_off[i] + k * (size_t) n_embd, 1, (size_t) n_embd};
            idx = llama_batch_ext_add_embd(batch, 0, e);
            const llama_pos p = n_past + (llama_pos) k;
            const llama_pos pos[4] = {p, p, p, p};  // mrope: [t, y, x, z]; otherwise only pos[0] is read
            if (idx < 0 || !llama_batch_ext_set_pos(batch, idx, mrope ? pos : &p)) {
                fprintf(stderr, "asr: fused batch is full (n_batch %u)\n", llama_n_batch(lctx));
                return false;
            }
        }
        n_past += mtmd_input_chunk_get_n_pos(ch);
    }
    st.n_prefill = n_past - st.n_reused;
    out_idx.assign(1, idx);
    llama_batch_ext_set_output_logits(batch, idx, true);
    for (const llama_token t : feed) {
        if (!add_token(t)) {
            fprintf(stderr, "asr: fused batch is full (n_batch %u)\n", llama_n_batch(lctx));
            return false;
        }
        llama_batch_ext_set_output_logits(batch, idx, true);
        out_idx.push_back(idx);
    }
    if (llama_process(lctx, LLAMA_PROCESS_TYPE_DECODE, batch) != 0) {
        fprintf(stderr, "asr: fused prefill failed (%d entries)\n", (int) (n_past - (llama_pos) nh + feed.size()));
        head_ids.clear();
        llama_memory_clear(mem, true);
        return false;
    }
    return true;
}

bool Asr::transcribe(const float * pcm16k, size_t n, const AsrRequest & req, AsrResult & result,
                     AsrStats * stats, const std::atomic<bool> * cancel, AsrDebug * debug,
                     const std::atomic<int32_t> * live_prio) {
    const auto t0 = std::chrono::steady_clock::now();
    AsrStats local;
    AsrStats & st = stats ? *stats : local;
    st = AsrStats{};
    result = AsrResult{};
    if (debug) {
        *debug = AsrDebug{};
    }
    if (!impl->lctx || !impl->mctx) {
        fprintf(stderr, "asr: not loaded\n");
        return false;
    }
    if (n == 0) {
        fprintf(stderr, "asr: empty audio\n");
        return false;
    }
    const bool ok = impl->run(pcm16k, n, req, result, st, cancel, debug, live_prio);
    st.total_ms = ms_since(t0);
    return ok;
}

bool Asr::transcribe(const int16_t * pcm16k, size_t n, const AsrRequest & req, AsrResult & result,
                     AsrStats * stats, const std::atomic<bool> * cancel, AsrDebug * debug,
                     const std::atomic<int32_t> * live_prio) {
    std::vector<float> f(n);
    for (size_t i = 0; i < n; i++) {
        f[i] = (float) pcm16k[i] / 32768.0f;
    }
    return transcribe(f.data(), n, req, result, stats, cancel, debug, live_prio);
}

}  // namespace eb
