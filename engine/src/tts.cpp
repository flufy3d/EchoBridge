#include "tts.h"

#include "common.h"
#include "llama.h"
#include "mtmd.h"
#include "mtmd-helper.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <map>

namespace eb {

bool load_voice_file(const std::string & path, TtsVoice & out) {
    std::ifstream f(path);
    if (!f) {
        fprintf(stderr, "tts: cannot open voice file %s\n", path.c_str());
        return false;
    }
    try {
        const nlohmann::json j = nlohmann::json::parse(f);
        if (j.value("format", "") != "echobridge-voice/1") {
            fprintf(stderr, "tts: %s is not an echobridge-voice/1 file\n", path.c_str());
            return false;
        }
        TtsVoice v;
        v.id          = j.at("id").get<std::string>();
        v.ref_text    = j.at("ref_text").get<std::string>();
        v.n_codebooks = j.at("n_codebooks").get<int>();
        v.spk         = j.at("spk").get<std::vector<float>>();
        for (const auto & frame : j.at("ref_codes")) {
            if ((int) frame.size() != v.n_codebooks) {
                fprintf(stderr, "tts: %s: a reference frame has %zu codes\n", path.c_str(), frame.size());
                return false;
            }
            for (const auto & c : frame) {
                v.ref_codes.push_back(c.get<int32_t>());
            }
        }
        out = std::move(v);
        return true;
    } catch (const std::exception & e) {
        fprintf(stderr, "tts: %s: %s\n", path.c_str(), e.what());
        return false;
    }
}

bool save_voice_file(const std::string & path, const TtsVoice & voice) {
    nlohmann::json frames = nlohmann::json::array();
    for (size_t f = 0; f + voice.n_codebooks <= voice.ref_codes.size(); f += voice.n_codebooks) {
        frames.push_back(std::vector<int32_t>(voice.ref_codes.begin() + f, voice.ref_codes.begin() + f + voice.n_codebooks));
    }
    const nlohmann::json j = {
        {"format", "echobridge-voice/1"},
        {"id", voice.id},
        {"ref_text", voice.ref_text},
        {"n_codebooks", voice.n_codebooks},
        {"spk", voice.spk},
        {"ref_codes", frames},
    };
    std::ofstream f(path);
    if (!f) {
        fprintf(stderr, "tts: cannot write %s\n", path.c_str());
        return false;
    }
    f << j.dump() << "\n";
    return (bool) f;
}

struct Tts::Impl {
    TtsParams params;
    llama_model * model = nullptr;
    llama_context * lctx = nullptr;
    mtmd_context * mctx = nullptr;
    mtmd_helper_gen_audio * gen = nullptr;
    int sample_rate = 24000;
    bool use_stream_priority = false;
    int32_t prio_first_chunk = 0;
    int32_t prio_continue = 0;
    bool has_applied_prio = false;
    int32_t cur_prio = 0;

    void apply_priority(int32_t prio) {
        if (!use_stream_priority || (has_applied_prio && cur_prio == prio)) {
            return;
        }
        has_applied_prio = true;
        cur_prio = prio;
        if (lctx) {
            llama_set_stream_priority(lctx, prio);
        }
        if (mctx) {
            mtmd_set_stream_priority(mctx, prio);
        }
    }

    struct VoiceClip {
        std::string text;
        mtmd_bitmap * bitmap = nullptr;
    };
    std::map<std::string, VoiceClip> voices;

    ~Impl() {
        for (auto & v : voices) {
            mtmd_bitmap_free(v.second.bitmap);
        }
        if (gen) mtmd_helper_gen_audio_free(gen);
        if (mctx) mtmd_free(mctx);
        if (lctx) llama_free(lctx);
        if (model) llama_model_free(model);
    }
};

Tts::Tts() : impl(new Impl) {}
Tts::~Tts() = default;

int Tts::sample_rate() const { return impl->sample_rate; }

bool Tts::load(const TtsParams & params) {
    backend_init_once();
    impl->params = params;

    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = 999;
    impl->model = llama_model_load_from_file(params.talker_path.c_str(), mp);
    if (!impl->model) {
        fprintf(stderr, "tts: failed to load %s\n", params.talker_path.c_str());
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
    cp.embeddings      = true;  // the code predictor reads the talker's last hidden state
    cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    cp.no_perf         = true;
    impl->lctx = llama_init_from_model(impl->model, cp);
    if (!impl->lctx) {
        fprintf(stderr, "tts: failed to create the talker context\n");
        return false;
    }

    mtmd_context_params mtp = mtmd_context_params_default();
    mtp.use_gpu       = true;
    mtp.n_threads     = params.n_threads;
    mtp.print_timings = false;
    mtp.warmup        = true;
    impl->mctx = mtmd_init_from_file(params.mmproj_path.c_str(), impl->model, mtp);
    if (!impl->mctx) {
        fprintf(stderr, "tts: failed to load %s\n", params.mmproj_path.c_str());
        return false;
    }
    const mtmd_gen_audio_info info = mtmd_gen_audio_get_info(impl->mctx);
    if (info.type != MTMD_GEN_AUDIO_TYPE_QWEN3TTS) {
        fprintf(stderr, "tts: %s is not a Qwen3-TTS mmproj\n", params.mmproj_path.c_str());
        return false;
    }
    impl->sample_rate = info.sample_rate;

    impl->gen = mtmd_helper_gen_audio_init(impl->lctx, impl->mctx);
    if (!impl->gen) {
        fprintf(stderr, "tts: the talker context cannot run the audio pipeline\n");
        return false;
    }
    return true;
}

void Tts::set_stream_priorities(int32_t first_chunk_prio, int32_t continue_prio) {
    impl->use_stream_priority = true;
    impl->prio_first_chunk = first_chunk_prio;
    impl->prio_continue = continue_prio;
    impl->has_applied_prio = false;
    impl->apply_priority(first_chunk_prio);
}

int32_t Tts::get_stream_priority() const {
    return impl->lctx ? llama_get_stream_priority(impl->lctx) : 0;
}

int32_t Tts::get_mtmd_stream_priority() const {
    return impl->mctx ? mtmd_get_stream_priority(impl->mctx) : 0;
}

bool Tts::encode_voice(const std::string & id, const std::string & clip_path, const std::string & ref_text,
                       TtsVoice & out) {
    mtmd_helper_bitmap_wrapper w = mtmd_helper_bitmap_init_from_file(impl->mctx, clip_path.c_str(), false,
                                                                     mtmd_helper_init_opt_default());
    if (!w.bitmap) {
        fprintf(stderr, "tts: cannot read voice clip %s\n", clip_path.c_str());
        return false;
    }
    mtmd_bitmap_set_transcript(w.bitmap, ref_text.c_str());

    // the speaker encoder gives the speaker row then one talker row per reference frame,
    // the codec encoder's codes are left in the context for mtmd_gen_state_set_ref()
    const int n_embd = llama_model_n_embd_inp(impl->model);
    const std::string marker = mtmd_get_marker(impl->mctx);
    mtmd_input_text txt{marker.c_str(), marker.size(), false, true};
    mtmd_input_chunks * chunks = mtmd_input_chunks_init();
    const mtmd_bitmap * bptr = w.bitmap;
    bool ok = mtmd_tokenize(impl->mctx, chunks, &txt, &bptr, 1) == 0;
    TtsVoice v;
    v.id       = id;
    v.ref_text = ref_text;
    if (ok) {
        ok = false;
        for (size_t i = 0; i < mtmd_input_chunks_size(chunks); i++) {
            const mtmd_input_chunk * chunk = mtmd_input_chunks_get(chunks, i);
            if (mtmd_input_chunk_get_type(chunk) != MTMD_INPUT_CHUNK_TYPE_AUDIO) {
                continue;
            }
            if (mtmd_encode_chunk(impl->mctx, chunk) == 0) {
                const float * embd = mtmd_get_output_embd(impl->mctx);
                v.spk.assign(embd, embd + n_embd);
                ok = mtmd_input_chunk_get_n_tokens(chunk) > 1;
            }
            break;
        }
    }
    mtmd_input_chunks_free(chunks);
    mtmd_bitmap_free(w.bitmap);
    if (!ok) {
        fprintf(stderr, "tts: encoding %s failed\n", clip_path.c_str());
        return false;
    }
    mtmd_gen_state * state = mtmd_gen_state_init(impl->mctx, mtmd_gen_state_params_default());
    if (!state || mtmd_gen_state_set_ref(impl->mctx, state) != 0) {
        fprintf(stderr, "tts: %s gave no reference codes\n", clip_path.c_str());
        if (state) mtmd_gen_state_free(state);
        return false;
    }
    size_t n_codes = 0;
    const int32_t * codes = mtmd_gen_state_get_ref_codes(state, &n_codes);
    v.ref_codes.assign(codes, codes + n_codes);
    mtmd_gen_state_free(state);
    if (n_codes == 0 || n_codes % v.n_codebooks != 0) {
        fprintf(stderr, "tts: %s gave %zu reference codes\n", clip_path.c_str(), n_codes);
        return false;
    }
    out = std::move(v);
    return true;
}

bool Tts::add_voice(const TtsVoice & voice) {
    mtmd_bitmap * bitmap = mtmd_gen_audio_voice_from_codes(impl->mctx, voice.id.c_str(), voice.spk.data(), voice.spk.size(),
                                                           voice.ref_codes.data(), voice.ref_codes.size());
    if (!bitmap) {
        fprintf(stderr, "tts: voice %s does not fit the model\n", voice.id.c_str());
        return false;
    }
    auto & slot = impl->voices[voice.id];
    mtmd_bitmap_free(slot.bitmap);
    slot.bitmap = bitmap;
    slot.text   = voice.ref_text;
    return true;
}

bool Tts::synthesize(const std::string & text, const std::string & voice, const ChunkFn & on_chunk,
                     TtsStats * stats, const std::atomic<bool> * cancel, uint32_t seed, bool greedy,
                     std::vector<int32_t> * codes) {
    const auto t0 = std::chrono::steady_clock::now();
    TtsStats local;
    TtsStats & st = stats ? *stats : local;
    st = TtsStats{};

    auto it = impl->voices.find(voice);
    if (it == impl->voices.end()) {
        fprintf(stderr, "tts: unknown voice %s\n", voice.c_str());
        return false;
    }
    const TtsParams & p = impl->params;
    impl->apply_priority(impl->prio_first_chunk);

    mtmd_helper_gen_audio_inp inp = mtmd_helper_gen_audio_inp_default();
    inp.stream           = true;
    inp.seq_id           = 0;
    inp.prompt           = text.c_str();
    inp.prompt_len       = text.size();
    inp.speaker_ref      = it->second.bitmap;
    inp.speaker_ref_text = it->second.text.c_str();
    inp.lang             = p.lang.c_str();
    inp.top_k            = p.top_k;
    inp.top_p            = p.top_p;
    inp.temp             = greedy ? 0.0f : p.temp;
    inp.seed             = seed;
    inp.out_type         = MTMD_HELPER_GEN_AUDIO_OUTTYPE_PCM;

    mtmd_helper_gen_audio * gen = impl->gen;
    if (mtmd_helper_gen_audio_set_input(gen, &inp) != 0) {
        fprintf(stderr, "tts: set_input failed\n");
        return false;
    }
    for (;;) {
        const int32_t r = mtmd_helper_gen_audio_step_prompt(gen, p.n_batch);
        if (r < 0) {
            fprintf(stderr, "tts: prompt decode failed\n");
            return false;
        }
        if (r == 0) {
            break;
        }
    }
    st.prefill_ms = ms_since(t0);

    auto emit = [&]() -> bool {
        const auto tf = std::chrono::steady_clock::now();
        if (mtmd_helper_gen_audio_flush(gen) != 0) {
            return false;
        }
        int32_t sr = 0;
        const char * data = nullptr;
        size_t len = 0;
        int64_t n = 0;
        if (mtmd_helper_gen_audio_get_output(gen, &sr, &data, &len, &n) != 0) {
            return false;
        }
        st.chunk_ms.push_back((float) ms_since(tf));
        if (n > 0) {
            const bool was_first = (st.samples == 0);
            if (was_first) {
                st.first_chunk_ms = ms_since(t0);
            }
            st.samples += n;
            on_chunk(reinterpret_cast<const float *>(data), (size_t) n);
            if (was_first) {
                // Phase 5: drop from TTS first-chunk priority to subsequent-frame priority once first audio is out.
                impl->apply_priority(impl->prio_continue);
            }
        }
        return true;
    };

    int max_frames = std::min(p.max_frames, p.n_ctx - 128);
    {
        // Frame budget (tts.h TtsParams::frame_budget_*; p3_tts_runaway/VERIFY.md): sampled runs only, so the
        // greedy parity path keeps its fixed cap.  Talker tokens of the text, as vLLM-Omni counts request.input.
        const llama_vocab * vocab = llama_model_get_vocab(impl->model);
        const int32_t r = llama_tokenize(vocab, text.c_str(), (int32_t) text.size(), nullptr, 0, false, false);
        st.text_tokens = r < 0 ? -r : r;
        if (!greedy && p.frame_budget_per_token > 0.0f) {
            constexpr float kVllmFramesPerToken = 12.0f;  // vLLM-Omni DEFAULT_CODEC_BUDGETS["Base"]
            const float n_tok = (float) st.text_tokens;
            const int budget = std::max(p.frame_budget_min + (int) std::ceil(p.frame_budget_per_token * n_tok),
                                        (int) std::ceil(kVllmFramesPerToken * n_tok));
            max_frames = std::min(max_frames, budget);
        }
        st.frame_limit = max_frames;
    }
    size_t ri = 0;
    int next_flush = p.ramp.empty() ? 25 : p.ramp[0];
    while (st.frames < max_frames) {
        if (cancel && cancel->load(std::memory_order_relaxed)) {
            st.cancelled = true;
            break;
        }
        const auto tf = std::chrono::steady_clock::now();
        const float * h = nullptr;
        bool stop = false;
        if (mtmd_helper_gen_audio_step_gen(gen, LLAMA_TOKEN_NULL, nullptr, &h, &stop) != 0) {
            fprintf(stderr, "tts: step failed at frame %d\n", st.frames);
            return false;
        }
        if (stop) {
            st.eos = true;
            break;
        }
        st.frame_ms.push_back((float) ms_since(tf));
        st.frames++;
        if (codes) {
            size_t n = 0;
            const int32_t * c = mtmd_helper_gen_audio_get_codes(gen, &n);
            codes->insert(codes->end(), c, c + n);
        }
        if (st.frames == next_flush) {
            if (!emit()) {
                fprintf(stderr, "tts: code2wav failed\n");
                return false;
            }
            ri++;
            next_flush += p.ramp.empty() ? 25 : p.ramp[std::min(ri, p.ramp.size() - 1)];
        }
    }
    // a cancel drops the frames not yet decoded: nothing more is played after it
    if (!st.cancelled && !emit()) {
        fprintf(stderr, "tts: code2wav failed\n");
        return false;
    }
    st.total_ms = ms_since(t0);
    return true;
}

}  // namespace eb
