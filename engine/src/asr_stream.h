#pragma once

// AsrStream: the session's speculative ASR policy (phase 2 plan §3.6) on one worker thread.
//
// The gateway's VAD gives, per segment: started, `early` (silence >= 352 ms, or >= 160 ms after
// 2.5 s of speech), `resume` (speech again after an early) and `final` (silence >= 512 ms, or max
// speech).  The early PCM is byte-identical to the final PCM unless a resume came in between, so a
// pass started at `early` usually *is* the final transcript.  AsrStream:
//
//   begin(req)    new segment: language, context and token cap of every pass; drafts cleared.
//                 Returns the segment token that final() can be given
//   audio(pcm)    the segment's PCM so far; when idle and at least partial_every_ms of new audio
//                 arrived since the last partial (segment >= partial_min_ms), a partial pass runs
//                 (fast path, draft = the previous partial).  Its tokens become the draft and go
//                 to the partial callback (intermediate results: drafts only, never on the wire)
//   early(pcm)    pre-empts a partial (step granularity) and starts the speculative pass with the
//                 latest draft; remembers (hash, length) of pcm; returns the speculative job id.
//                 When that pass ends Done, is still the speculative pass of the current segment
//                 and no final() has taken it over, the early callback gets (job id, result)
//                 (decided at that moment; the call itself can trail a later resume/cancel/final,
//                 see EarlyFn)
//   resume()      cancels the speculative pass; its tokens are kept as the draft
//   final(pcm)    blocking.  Same pcm as the speculative pass: waits for it (about 0 ms when it
//                 already finished) and returns it.  Otherwise (resume / max-speech finals, or no
//                 early) pre-empts whatever runs and runs a final pass with the best draft.  A pass
//                 a final() waits for is not dropped by the next segment's begin() (final() on
//                 another thread): that segment's passes queue behind it.  With a segment token,
//                 a final() whose segment is no longer the current one (a cancel() or a later
//                 begin() came in between) returns cancelled at once and touches nothing
//   cancel()      tap or close: drops everything, final() calls in flight included
//
// Speculative and final passes run with the tie guard (AsrRequest::tie_margin): a close decision
// hands the pass to the sequential path, so the transcript is the reference numerics'.  Partials
// run without it.
//
// One pass in flight at most: every pass runs on the worker thread, which is the only caller of
// the Asr while the stream exists.  All public calls are thread-safe; none of them busy-waits.

#include "asr.h"

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <thread>
#include <vector>

namespace eb {

struct AsrStreamParams {
    int partial_every_ms = 1000;  // new audio per partial pass; <= 0: no partials
    int partial_min_ms   = 500;   // no partial before the segment holds this much audio
    bool use_stream_priority = false;
    int32_t prio_final       = 0;  // CUDA priority for final passes (and promoted early passes)
    int32_t prio_speculative = 0;  // CUDA priority for partial / unpromoted early passes
};

// What happened in the current segment (reset by begin()); stats() returns a copy.
struct AsrStreamStats {
    int n_partial = 0;              // partial passes that finished (their tokens became the draft)
    int n_partial_cancelled = 0;    // partial passes pre-empted (early, final, begin, cancel)
    int n_early = 0;                // speculative passes started by early()
    int n_early_cancelled = 0;      // speculative passes dropped by resume(): never started, or stopped by the cancel flag
    int n_early_done_at_resume = 0; // resume() came after the speculative pass had finished: its tokens became the draft
    int n_tie_reruns = 0;           // passes whose fast result the tie guard replaced by a sequential re-run
                                    // (speculative and final passes; partials run without the guard)
    std::vector<double> partial_ms;     // wall time of each finished partial pass
    std::vector<double> cancel_ms;      // resume() -> worker idle, per speculative pass the cancel flag stopped
    std::vector<double> start_delay_ms; // early()/final() -> its pass starts (a pre-empted pass ends first)
    // final()
    bool   final_done = false;      // final() returned a result
    bool   final_reused_early = false;  // ... the speculative pass's
    double final_call_ms = 0;       // final() call -> return
    double early_lead_ms = 0;       // reused: speculative pass end -> final() call (< 0: final() waited)
    int    final_draft_len = 0;     // draft tokens given to the pass whose result final() returned
    AsrStats final_stats;           // that pass's stats
};

class AsrStream {
public:
    // Callback contract (both kinds): they run on the worker thread after mu_ is released, with the
    // pass still marked running (so an early() or a final() that needs a new pass meanwhile only
    // queues, and wait_idle() returns only after the callback returned).  A callback must not block
    // and must not call back into the stream (a final() that needs a pass would wait for this very
    // worker).  Each call is wrapped in try/catch: an exception is logged to stderr and swallowed.

    // (text, tokens) of a finished partial pass; keep it short.  May arrive just after begin() of
    // the next segment.
    using PartialFn = std::function<void(const std::string & text, const std::vector<int32_t> & tokens)>;
    // (job id returned by early(), result) of a speculative pass that ended Done (phase 3 plan §3.2).
    // The decision is made under mu_ when the pass ends: it is still the speculative pass of the
    // current generation and no final() owns it.  A pass that resume(), a newer early(), begin(),
    // cancel() or the destructor dropped before that point, that failed, or that a final() had
    // already taken over gets no call.  The call itself runs after mu_ is released, so a resume(),
    // cancel(), begin() or a final() on the same PCM (which then returns the same result itself) can
    // land between the decision and the call, and the call still comes: the consumer must re-check
    // the job id against its own state (the gateway: job_id == early_id under Session::mu).
    // At most once per job id: a repeated early() on the same PCM returns the same id and runs no
    // new pass.
    using EarlyFn = std::function<void(uint64_t job_id, const AsrResult & result)>;

    // asr: loaded; borrowed, and called only from the worker thread while the stream exists
    explicit AsrStream(Asr & asr, const AsrStreamParams & params = {});
    explicit AsrStream(std::unique_ptr<Asr> asr, const AsrStreamParams & params = {});
    // cancels the pass in flight and joins the worker; no other call may be in progress
    ~AsrStream();
    AsrStream(const AsrStream &) = delete;
    AsrStream & operator=(const AsrStream &) = delete;

    void set_partial_callback(PartialFn fn);
    // installed once (the gateway's loader) before the first segment; may be replaced at any time
    void set_early_callback(EarlyFn fn);

    // req.language / context / max_new_tokens apply to every pass of the segment (draft, fast ignored);
    // req.tie_margin to the speculative and final passes (partials: off).  Returns the segment token
    // (> 0, unique per stream; the next begin() or cancel() retires it).
    uint64_t begin(const AsrRequest & req);
    // PCM below: mono 16 kHz int16, copied when a pass needs it
    void audio(const int16_t * pcm, size_t n);
    // the speculative job id (> 0).  The same PCM as the live or finished speculative pass: no-op,
    // returns that pass's id.  0 once the stream is stopping (destructor).
    uint64_t early(const int16_t * pcm, size_t n);
    void resume();
    // false: the pass failed, or cancel() / the destructor dropped it (out.cancelled).
    // segment: begin()'s token, or 0 = no check.  A token that a cancel() or a later begin() retired
    // -> false with out.cancelled at once, before any state is touched (a caller that lost the stream
    // to another session must not stop that session's partials or drop its queued speculative pass).
    // The check is made once, on entry; a final() already waiting keeps its pass across a later
    // begin() as above, and cancel() still drops it.
    bool final(const int16_t * pcm, size_t n, AsrResult & out, uint64_t segment = 0);
    void cancel();

    AsrStreamStats stats() const;
    // until no pass runs or waits (bench, tests)
    void wait_idle();

private:
    using Clock = std::chrono::steady_clock;
    enum class Kind { None, Partial, Early, Final };
    struct Job {
        Kind kind = Kind::None;
        uint64_t id = 0, gen = 0;
        std::vector<int16_t> pcm;
        std::vector<int32_t> draft;
        AsrRequest req;
        Clock::time_point t_queued;
    };
    // the result slot of the speculative pass or of the final pass
    struct Slot {
        enum State { Empty, Queued, Running, Done, Failed, Cancelled } state = Empty;
        uint64_t job_id = 0, hash = 0;
        size_t n = 0;
        int draft_len = 0;
        AsrResult res;
        AsrStats st;
        Clock::time_point t_end;
        bool live() const { return state == Queued || state == Running; }
    };

    void start();
    void run();
    // mu_ held.  A pass a final() owns (finals_) is stopped only with finals_too (cancel()).
    void cancel_running(bool timed, bool finals_too = false);
    bool adopt_draft(const AsrResult & r, bool complete);  // mu_ held; true: draft_ replaced
    Job make_job(Kind kind, const int16_t * pcm, size_t n);  // mu_ held

    Asr * asr_;
    std::unique_ptr<Asr> owned_;
    AsrStreamParams params_;

    mutable std::mutex mu_;
    std::condition_variable cv_work_, cv_done_;
    std::thread worker_;
    bool stop_ = false;
    uint64_t gen_ = 0, next_id_ = 1;
    AsrRequest req_;
    bool active_ = false;     // begin() .. final()/cancel(): audio() may start partials
    bool early_out_ = false;  // an early() not yet followed by resume() or final()
    std::vector<int32_t> draft_;
    size_t last_partial_n_ = 0;  // samples covered by the last partial (or adopted speculative) pass
    std::optional<Job> pending_;      // a partial or speculative pass of the current segment
    std::deque<Job> final_jobs_;      // final passes (and speculative passes a final() took over): run first
    Kind running_ = Kind::None;
    uint64_t running_id_ = 0;
    uint64_t resumed_id_ = 0;         // the speculative job resume() asked to stop while it ran
    std::atomic<bool> cancel_flag_{false};
    std::atomic<int32_t> active_prio_{0};
    bool cancel_timed_ = false;
    Clock::time_point t_cancel_;
    Slot spec_;
    // result slots of the passes final() calls wait for, by job id; erased by their final(), cleared
    // by cancel(); begin() does not touch them
    std::map<uint64_t, Slot> finals_;
    AsrStreamStats st_;
    PartialFn on_partial_;
    EarlyFn on_early_;
};

}  // namespace eb
