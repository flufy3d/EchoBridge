#include "common.h"

#include "ggml-backend.h"
#include "llama.h"
#include "mtmd-helper.h"

#include <algorithm>
#include <cmath>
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

StreamPriorities compute_stream_priorities(int32_t least, int32_t greatest) {
    StreamPriorities sp;
    sp.least = least;
    sp.greatest = greatest;
    if (greatest >= least) {
        return sp;
    }
    sp.supported = true;
    const int32_t span = least - greatest;
    if (span >= 4) {
        // Exact 5 distinct tiers on GPUs with >= 5 levels (RTX 3070 has 6: -5..0).
        sp.asr_final = greatest;
        sp.preempt = greatest + 1;
        sp.tts_first = greatest + 2;
        sp.tts_continue = greatest + 3;
        sp.asr_speculative = least;
    } else {
        auto tier = [&](int idx) -> int32_t {
            const double frac = (double) idx / 4.0;
            const int32_t v = greatest + (int32_t) std::lround(frac * (double) span);
            return std::max(greatest, std::min(least, v));
        };
        sp.asr_final = tier(0);
        sp.preempt = tier(1);
        sp.tts_first = tier(2);
        sp.tts_continue = tier(3);
        sp.asr_speculative = tier(4);
    }
    return sp;
}

StreamPriorities query_stream_priorities() {
    backend_init_once();
    ggml_backend_dev_t gpu = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_GPU);
    if (!gpu) {
        return StreamPriorities{};
    }
    ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(gpu);
    if (!reg) {
        return StreamPriorities{};
    }
    using range_fn_t = int (*)(int, int *, int *);
    auto fn = (range_fn_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_get_stream_priority_range");
    if (!fn) {
        return StreamPriorities{};
    }
    int least = 0, greatest = 0;
    if (fn(0, &least, &greatest) != 0) {
        return StreamPriorities{};
    }
    return compute_stream_priorities(least, greatest);
}

}  // namespace eb
