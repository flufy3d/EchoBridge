#pragma once

// Helpers shared by the bench tools: percentiles and the TTS playout model.

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <utility>
#include <vector>

namespace eb {

inline double median(std::vector<double> v) {
    if (v.empty()) return 0;
    std::sort(v.begin(), v.end());
    const size_t n = v.size();
    return n % 2 ? v[n / 2] : 0.5 * (v[n / 2 - 1] + v[n / 2]);
}

inline double pct(std::vector<double> v, double q) {
    if (v.empty()) return 0;
    std::sort(v.begin(), v.end());
    const size_t i = std::min(v.size() - 1, (size_t) std::lround(q * (double) (v.size() - 1)));
    return v[i];
}

// same playout model as scripts/bench_tts_vllm.py: a player that starts with the first chunk
struct Playout {
    double first_audio_ms = 0, gap_after_first_ms = 0, stall_ms = 0;
};

// arrivals: (ms since synthesize() started, samples) per chunk
inline Playout playout(const std::vector<std::pair<double, size_t>> & arrivals, int sr) {
    Playout p;
    if (arrivals.empty()) return p;
    const double first_s = (double) arrivals[0].second / sr;
    double play_until = arrivals[0].first / 1000.0 + first_s;
    bool have_gap = false;
    for (size_t i = 1; i < arrivals.size(); i++) {
        const double when = arrivals[i].first / 1000.0, dur = (double) arrivals[i].second / sr;
        if (when > play_until) {
            const double gap = when - play_until;
            p.stall_ms += gap * 1000.0;
            if (!have_gap) { p.gap_after_first_ms = gap * 1000.0; have_gap = true; }
            play_until = when + dur;
        } else {
            play_until += dur;
        }
    }
    p.first_audio_ms = first_s * 1000.0;
    return p;
}

}  // namespace eb
