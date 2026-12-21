#pragma once

// Shared by the TTS and ASR engines, which live in one process: one
// llama_backend_init, one log filter.

#include "ggml.h"

#include <chrono>
#include <cstdint>

namespace eb {

double ms_since(std::chrono::steady_clock::time_point t0);

// warnings, and the memory lines (model, KV, compute buffer sizes in MiB: where the VRAM goes)
void quiet_log(ggml_log_level level, const char * text, void * user_data);

// llama_backend_init plus the log filter for libllama and mtmd, once per process
void backend_init_once();

// Phase 5 CUDA stream priority mapping (lower numeric value = higher hardware priority in CUDA).
// Order: ASR final > Preempt > TTS first chunk > TTS subsequent frames > ASR speculative/partial.
struct StreamPriorities {
    bool supported = false;
    int32_t least = 0;
    int32_t greatest = 0;
    int32_t asr_final = 0;
    int32_t preempt = 0;
    int32_t tts_first = 0;
    int32_t tts_continue = 0;
    int32_t asr_speculative = 0;
};

StreamPriorities compute_stream_priorities(int32_t least, int32_t greatest);
// Queries GPU 0's hardware priority range via ggml-cuda; returns supported=false on CPU-only hosts.
StreamPriorities query_stream_priorities();

}  // namespace eb
