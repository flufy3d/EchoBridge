#pragma once

// MemKernel v1.0.0 integration for EchoBridge (pure C11 ABI via include/memkernel.h).
//
// Hard dependency: EchoBridge always initializes MemKernel (no toggle, no multi-backend),
// while isolating every mk_* error so voice conversations degrade cleanly to no-memory
// instead of failing.
//
// Ownership & threads:
//   - Owned by GatewayContext (one process-wide MemoryEngine / shared store because the
//     current WebSocket protocol has no authenticated user identity).
//   - load() runs once on the loader thread AFTER EchoBridge's ASR, TTS, and Preempt
//     engines have each set their per-backend CUDA stream priorities.
//   - prefetch(), start_recall(), recall(), pause(), resume(), ingest_turn() are thread-safe
//     and may be called from reader / turn / ASR worker threads without holding Session::mu.
//   - shutdown() runs on the main thread after all WS handlers and turn threads exited:
//     joins the async recall worker, drains background writes, performs a crash-safe save,
//     and destroys mk_session.

#include "config.h"

#include <memkernel.h>

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace eb {

struct MemoryStatus {
    std::string version = MK_VERSION_STRING;
    bool models_ready = false;
    std::string store_state = "loading";  // loading | loaded | created | recovered | failed
    std::string store_path;
    std::string embed_model;
    std::string rerank_model;
    double load_s = 0.0;
    std::string load_error;
    int vram_mb = 0;
    double pressure = 0.0;
    size_t pending_queue = 0;
};

struct MemoryRecentTurn {
    int32_t day = 1;
    std::string user;
    std::string assistant;
    std::string tool;
};

struct MemoryRecallOut {
    bool ok = false;
    bool cache_hit = false;
    size_t n_hits = 0;
    int32_t used_tokens = 0;
    double elapsed_ms = 0.0;
    std::string profile_block;
    std::string recalled_block;
};

struct MemoryMetrics {
    uint64_t recall_total = 0;
    uint64_t recall_cache_hits = 0;
    uint64_t recall_errors = 0;
    double recall_p50_ms = 0.0;
    double recall_p95_ms = 0.0;
    uint64_t pause_total = 0;
    double pause_ms_sum = 0.0;
    double pause_p50_ms = 0.0;
    double pause_p95_ms = 0.0;
    uint64_t ingest_total = 0;
    uint64_t ingest_errors = 0;
    uint64_t write_llm_errors = 0;
    uint64_t save_total = 0;
    uint64_t save_errors = 0;
    size_t pending_queue = 0;
    double store_pressure = 0.0;
};

// Async recall handle returned by MemoryEngine::start_recall(). Safe to abandon on barge-in
// cancel without blocking the turn thread; MemoryEngine's recall worker completes cleanly.
class RecallTask {
public:
    bool done() const {
        std::lock_guard<std::mutex> lk(mu_);
        return done_;
    }
    bool wait_for(std::chrono::milliseconds timeout) const {
        std::unique_lock<std::mutex> lk(mu_);
        return cv_.wait_for(lk, timeout, [&] { return done_; });
    }
    MemoryRecallOut result() const {
        std::lock_guard<std::mutex> lk(mu_);
        return out_;
    }

private:
    friend class MemoryEngine;
    void complete(MemoryRecallOut out) {
        {
            std::lock_guard<std::mutex> lk(mu_);
            out_ = std::move(out);
            done_ = true;
        }
        cv_.notify_all();
    }

    mutable std::mutex mu_;
    mutable std::condition_variable cv_;
    bool done_ = false;
    MemoryRecallOut out_;
};

class MemoryEngine {
public:
    MemoryEngine() = default;
    ~MemoryEngine();
    MemoryEngine(const MemoryEngine &) = delete;
    MemoryEngine & operator=(const MemoryEngine &) = delete;

    // Loader thread, once, after ASR/TTS/Preempt per-backend CUDA stream priorities are set.
    // Returns true when models and session are ready (including recovered empty store).
    bool load(const Settings & s, std::string * error = nullptr);

    // MEMKERNEL_EPHEMERAL (test only): forget everything; a no-op otherwise.  WS handler thread, before the session
    // runs.
    void begin_connection();

    // Main thread on shutdown, after all WS sessions have exited.
    void shutdown();

    bool ready() const { return ready_.load(std::memory_order_acquire); }

    // Non-blocking speculative prefetch on ASR partial/early text.
    void prefetch(const std::string & partial_text);

    // Non-blocking async recall dispatched to MemoryEngine's dedicated recall worker.
    // Returns nullptr if MemKernel is not ready or query is empty.
    std::shared_ptr<RecallTask> start_recall(const std::string & query, bool record_hits = true);

    // Synchronous recall (fast ~0.2 ms on prefetch cache hit; GPU embed+rerank on miss).
    // Never throws; on any error logs mk_last_error() and returns ok=false.
    MemoryRecallOut recall(const std::string & query, bool record_hits = true);

    // Zero-blind-spot live window turns (MemKernel sliding window + unflushed evicted turns,
    // preserving U / A / T channel separation). Fast (< 0.01 ms) in-memory read.
    std::vector<MemoryRecentTurn> recent_turns() const;
    bool has_unflushed_recent_turns() const;

    // Cooperative GPU yield for TTS first chunk; pause() returns elapsed pause latency in ms.
    double pause();
    void resume();
    bool is_paused() const;
    size_t pending_queue() const;

    // Non-blocking background write enqueue (~2 us). Computes day from local calendar date
    // relative to store creation date (1-based) and passes sleep_on_day_change=true.
    void ingest_turn(const std::string & user_text, const std::string & assistant_text,
                     const std::string & tool_text = "");

    // Drains background writes and writes a crash-safe snapshot (temp file + atomic replace).
    bool drain_and_save();

    // Flushes live window + pending writes into Store (without advancing day or triggering sleep)
    // and writes a crash-safe snapshot. Used on disconnected idle (60 s) and clean shutdown.
    bool flush_and_save(bool include_window = true);

    // Runs sleep consolidation (advance_day_after=false, flush_window=true) and writes a
    // crash-safe snapshot. Triggered by POST /memory/sleep (e.g. client 23:00 sleep mode).
    bool sleep_and_save();

    // Verifies invariants of a saved .npz snapshot on CPU (zero GPU allocation).
    static bool verify_snapshot_invariants(const std::string & npz_path, std::string * error = nullptr,
                                           double * out_pressure = nullptr);

    // Live snapshots for /readyz and /metrics (non-blocking, no GPU calls).
    MemoryStatus status() const;
    MemoryMetrics metrics() const;

    // Format memory blocks for LLM prompt assembly (stable prefix + explicit reference-only notice).
    static std::string format_system_with_profile(const std::string & base_system, const std::string & profile_block);
    static std::string format_user_with_recalled(const std::string & user_text, const std::string & recalled_block);
    // Format a live-window turn's user + tool channels using MemKernel's <tool_response> delimiter.
    static std::string format_recent_turn_user(const std::string & user_text, const std::string & tool_text,
                                               size_t max_tool_chars = 1800);

private:
    struct RecallJob {
        std::string query;
        bool record_hits = true;
        std::shared_ptr<RecallTask> task;
    };

    void recall_worker_loop();
    static std::string local_date_ymd();
    static bool parse_ymd(const std::string & ymd, int & y, int & m, int & d);
    static int64_t days_from_civil(int y, int m, int d);
    int32_t current_day_number();
    void load_or_init_epoch_date(const std::string & store_path);
    void save_epoch_date(const std::string & store_path, const std::string & ymd);
    bool save_snapshot_locked(const char * reason);
    void record_latency_sample(std::vector<double> & ring, size_t & cursor, double ms);
    static double compute_percentile(std::vector<double> samples, double q);

    mk_session_t * sess_ = nullptr;
    std::atomic<bool> ready_{false};
    std::atomic<bool> shutting_down_{false};

    // Dedicated recall worker thread (latest-wins queue so cancelled turns never block shutdown/next turn).
    std::mutex recall_q_mu_;
    std::condition_variable recall_q_cv_;
    std::deque<RecallJob> recall_q_;
    bool recall_stop_ = false;
    std::thread recall_worker_;

    std::string store_path_;   // "" = never saved (MEMKERNEL_EPHEMERAL)
    std::string empty_path_;   // MEMKERNEL_EPHEMERAL: a snapshot of the empty store, else ""
    std::string audit_path_;
    std::string embed_path_;
    std::string rerank_path_;
    int32_t max_recalled_items_ = 14;
    int32_t read_token_budget_ = 640;

    // Guards lifecycle transitions (load/shutdown/save) and epoch metadata.
    mutable std::mutex mu_;
    std::string epoch_ymd_;
    std::string store_state_ = "loading";
    std::string load_error_;
    double load_s_ = 0.0;
    int vram_mb_ = 0;
    std::atomic<double> cached_pressure_{0.0};

    // Metrics
    std::atomic<uint64_t> recall_total_{0};
    std::atomic<uint64_t> recall_cache_hits_{0};
    std::atomic<uint64_t> recall_errors_{0};
    std::atomic<uint64_t> pause_total_{0};
    std::atomic<uint64_t> ingest_total_{0};
    std::atomic<uint64_t> ingest_errors_{0};
    std::atomic<uint64_t> write_llm_errors_{0};
    std::atomic<uint64_t> save_total_{0};
    std::atomic<uint64_t> save_errors_{0};

    mutable std::mutex stats_mu_;
    double pause_ms_sum_ = 0.0;
    std::vector<double> recall_ms_ring_;
    size_t recall_ms_cursor_ = 0;
    std::vector<double> pause_ms_ring_;
    size_t pause_ms_cursor_ = 0;
};

}  // namespace eb
