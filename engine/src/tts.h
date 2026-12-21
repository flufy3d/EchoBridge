#pragma once

// Qwen3-TTS-12Hz on the llama.cpp fork: talker (libllama) + code predictor and
// Code2Wav (mtmd), streamed in chunks that ramp up from 2 frames (160 ms).

#include <atomic>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace eb {

struct TtsParams {
    std::string talker_path;   // qwen3tts talker GGUF
    std::string mmproj_path;   // qwen3tts mmproj GGUF (code predictor, Code2Wav, reference encoders)
    int n_ctx     = 640;       // prompt (96 rows with an 86-frame reference) + max_frames
    int n_batch   = 128;
    int n_ubatch  = 128;       // explicit ubatch size (Phase 5)
    int n_outputs_max = 1;     // talker only needs 1 output row per batch: cuts compute buffer 153.6 -> ~12 MiB
    int n_threads = 4;
    int max_frames = 512;      // per utterance, 41 s
    // Text-scaled frame budget for sampled runs (var/bench/phase9/p3_tts_runaway/REPORT.md, VERIFY.md): the model
    // under its official sampling sometimes misses the codec EOS after a short text and loops on quiet codes, so a
    // sampled synthesis stops at max(frame_budget_min + ceil(frame_budget_per_token x n_tok), ceil(12 x n_tok))
    // frames (n_tok: the text's talker tokens; 12/token is vLLM-Omni's Base rate), or max_frames if that is lower.
    // Greedy (parity) runs are exempt.  frame_budget_per_token <= 0 turns the budget off.
    int   frame_budget_min       = 48;
    float frame_budget_per_token = 6.0f;
    // frames per streamed chunk; the last entry repeats (PHASE8 2/4/8/12/25 ramp)
    std::vector<int> ramp = {2, 4, 8, 12, 25};
    std::string lang  = "chinese";
    int   top_k = 50;
    float top_p = 1.0f;
    float temp  = 0.9f;
};

// A cloned voice: the reference clip's transcript, speaker embedding and codec codes.
// Synthesis only uses this form; Tts::encode_voice() makes it from a clip.
struct TtsVoice {
    std::string id;
    std::string ref_text;              // transcript of the reference clip
    std::vector<float>   spk;          // speaker embedding
    std::vector<int32_t> ref_codes;    // codec codes of the clip, frame-major (all codebooks of a frame in turn)
    int n_codebooks = 16;
};

// voice file: JSON {"format": "echobridge-voice/1", "id", "ref_text", "n_codebooks", "spk": [...],
// "ref_codes": [[c0..c15], ...]}
bool load_voice_file(const std::string & path, TtsVoice & out);
bool save_voice_file(const std::string & path, const TtsVoice & voice);

struct TtsStats {
    double prefill_ms     = 0;  // input setup + prompt decode
    double first_chunk_ms = 0;  // synthesize() start -> first chunk handed to the callback
    double total_ms       = 0;
    int     frames  = 0;
    int64_t samples = 0;
    bool eos       = false;     // stopped on the codec EOS (not the frame cap or a cancel)
    bool cancelled = false;
    int  frame_limit = 0;       // the frame cap applied to this text (max_frames, n_ctx, the frame budget)
    int  text_tokens = 0;       // the text's talker tokens
    std::vector<float> frame_ms;  // per frame: talker step + code predictor
    std::vector<float> chunk_ms;  // per chunk: Code2Wav
};

class Tts {
public:
    Tts();
    ~Tts();
    Tts(const Tts &) = delete;
    Tts & operator=(const Tts &) = delete;

    bool load(const TtsParams & params);
    // Owner thread only (or after load(), before TtsWorker starts): sets CUDA stream priorities for
    // first chunk (prefill + initial ramp frames + first Code2Wav flush) and subsequent frames.
    void    set_stream_priorities(int32_t first_chunk_prio, int32_t continue_prio);
    int32_t get_stream_priority() const;
    int32_t get_mtmd_stream_priority() const;
    // voice registration: speaker embedding + codec codes of a reference clip (wav/flac/mp3)
    bool encode_voice(const std::string & id, const std::string & clip_path, const std::string & ref_text,
                      TtsVoice & out);
    // the decoder state primed with the reference is built on first use
    bool add_voice(const TtsVoice & voice);
    int  sample_rate() const;

    using ChunkFn = std::function<void(const float * pcm, size_t n_samples)>;

    // Streams PCM (mono float, sample_rate()) through on_chunk.  Stops on the codec
    // EOS, max_frames, or *cancel, which is checked before every frame.
    // greedy: argmax on both levels (parity runs); codes receives 16 per frame.
    bool synthesize(const std::string & text, const std::string & voice, const ChunkFn & on_chunk,
                    TtsStats * stats = nullptr, const std::atomic<bool> * cancel = nullptr,
                    uint32_t seed = UINT32_MAX, bool greedy = false,
                    std::vector<int32_t> * codes = nullptr);

private:
    struct Impl;
    std::unique_ptr<Impl> impl;
};

}  // namespace eb
