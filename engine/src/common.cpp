#include "common.h"

#include "llama.h"
#include "mtmd-helper.h"

#include <cstdio>
#include <cstring>
#include <mutex>

namespace eb {

double ms_since(std::chrono::steady_clock::time_point t0) {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}

void quiet_log(ggml_log_level level, const char * text, void *) {
    if (level >= GGML_LOG_LEVEL_WARN || (level == GGML_LOG_LEVEL_INFO && strstr(text, "MiB") != nullptr)) {
        fputs(text, stderr);
    }
}

void backend_init_once() {
    static std::once_flag once;
    std::call_once(once, [] {
        llama_log_set(quiet_log, nullptr);
        mtmd_helper_log_set(quiet_log, nullptr);
        llama_backend_init();
    });
}

}  // namespace eb
