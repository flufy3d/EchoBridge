#pragma once

// Shared by the TTS and ASR engines, which live in one process: one
// llama_backend_init, one log filter.

#include "ggml.h"

#include <chrono>

namespace eb {

double ms_since(std::chrono::steady_clock::time_point t0);

// warnings, and the memory lines (model, KV, compute buffer sizes in MiB: where the VRAM goes)
void quiet_log(ggml_log_level level, const char * text, void * user_data);

// llama_backend_init plus the log filter for libllama and mtmd, once per process
void backend_init_once();

}  // namespace eb
