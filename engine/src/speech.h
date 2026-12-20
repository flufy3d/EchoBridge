#pragma once

// Speech out: the process-wide TTS worker and the per-session audio pacer (phase 3 plan §4.9.3-6;
// ports of src/echobridge/tts.py (cache, pins) and pacer.py).
//
// Owner: the "speech" module agent.
//
// Threads and locks (§2.1, §2.3):
//   TtsWorker  one per process, one worker thread that alone calls eb::Tts once start() ran.  Before
//              start() the loader thread uses tts() and pin_greeting() directly (no worker thread yet,
//              so the Tts is never used by two threads).  TtsWorker::mu guards the job queue and the LRU;
//              the pins are immutable after start() and read without a lock.  The worker thread takes
//              only Pacer::mu (through Pacer calls), never Session::mu.
//   Pacer      one per session, shared_ptr (the session and every queued TTS job hold one), one pacer
//              thread for the session's lifetime.  Pacer::mu guards its queue and hop state.  The pacer
//              thread pops a frame under Pacer::mu and releases it before calling the sink (which takes
//              Session::mu, re-checks live(gen) under it, and sends).  Lock order: Session::mu ->
//              Pacer::mu (abort() and live() under Session::mu are allowed); never Pacer::mu ->
//              Session::mu.

#include "tts.h"

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <functional>
#include <list>
#include <map>
#include <memory>
#include <mutex>
#include <set>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace eb {

// tts.py GREETING: pinned for every usable voice before ready (§4.9.3, §4.9.6).
inline constexpr const char * kGreeting = "你来啦，我在呢。";

inline constexpr int kTtsSampleRate = 24000;
inline constexpr size_t kFrameBytes = 960;  // 20 ms of s16 mono at 24 kHz (§4.9.4)

class Pacer;

// What one hop of the pacer ended with (finish_hop).
enum class HopResult {
    Done,        // every queued chunk played (padded tail sent), audio.done sent if started
    Aborted,     // abort(gen) or a newer begin_hop: nothing more was sent for gen, no audio.done
    TtsFailed,   // a chunk of gen ended chunk_done(gen, false): the turn runs §4.8.12 (the pacer stops gen)
    SendFailed,  // the sink returned false (stale generation or a failed WS write): the hop stopped
};

struct HopStats {
    int frames = 0;            // frames sent, padded tail included
    int underruns = 0;         // times the deadline fell behind (deadline reset to now)
    double first_frame_ms = 0; // begin_hop -> frame 0 sent (0: none)
};

// The session's send side.  Called on the pacer thread with Pacer::mu released.  Each call takes
// Session::mu and sends only if, under it, both the session's generation check (§2.3 envelope) and
// Pacer::live(gen) pass; otherwise started/frame return false and done sends nothing.  The live() check
// is what makes abort(gen) final: the pacer pops a frame under Pacer::mu and calls the sink after
// releasing it, so a call can already be in flight (waiting for Session::mu) when abort(gen) runs under
// Session::mu.  That call (at most one: started, or one frame) then finds gen not live, also on the
// paths that end a response without moving the session's generation (LLM failure §4.8.11, turn
// exceptions, greeting failures).  frame() gets exactly kFrameBytes.
struct PacerSink {
    std::function<bool(uint64_t gen)> started;                      // output_audio.started, right before frame 0
    std::function<bool(uint64_t gen, const uint8_t * frame)> frame; // output_audio.delta (the session base64s it)
    std::function<void(uint64_t gen)> done;                         // output_audio.done, only if started
};

// pacer.py, one thread per session (§4.9.4).  Items carry the generation; a hop is one gen.
class Pacer {
public:
    // Starts the pacer thread.  queue_ms: bound on queued audio (30 s est., §4.9.4).
    explicit Pacer(PacerSink sink, int queue_ms = 30000);
    ~Pacer();   // stop()
    Pacer(const Pacer &) = delete;
    Pacer & operator=(const Pacer &) = delete;

    // Session end (Session::run() shutdown step 2): aborts the current hop as abort(gen) does (the
    // worker's running job of this pacer included), wakes every waiter, joins the thread.  Idempotent
    // (~Pacer calls it again).  Not under Session::mu: the pacer thread may be inside a sink call that
    // waits for Session::mu (the join then waits for that send, ≤ the 5 s write timeout, §2.3).
    void stop();

    // Turn thread.  Starts the hop of gen: the 20 ms clock starts here (deadline = now); frames of an
    // older gen still queued are dropped, and the older gens count as aborted for the TTS worker (see
    // TtsWorker::submit, stop rule).  Never blocks beyond Pacer::mu.
    void begin_hop(uint64_t gen);
    // TtsWorker::submit calls it (turn thread) before queueing a chunk job: finish_hop waits for it.
    void chunk_queued(uint64_t gen);
    // Turn thread, at stream end (§2.2 step 7).  Blocks (Pacer::mu released while waiting) until every
    // queued chunk of gen ended and its PCM played out, then the pacer thread sends the zero-padded tail,
    // sleeps one interval and sends audio.done if started; returns Done.  Returns at once with Aborted
    // (abort/stop), TtsFailed (a chunk failed) or SendFailed.  Woken by abort().
    HopResult finish_hop(uint64_t gen, HopStats * stats = nullptr);

    // TTS worker thread.  Appends PCM of gen; the remainder below 960 B is carried to the next push and
    // padded only at hop end.  Blocks while the queue holds queue_ms of audio, on a cv that abort() and
    // stop() wake.  false: gen is aborted or stale (the worker sets the job's stop flag).
    bool push_pcm(uint64_t gen, const int16_t * pcm, size_t n);
    // TTS worker thread: one queued chunk of gen ended; ok false = synthesis failed (or tts_fail).
    void chunk_done(uint64_t gen, bool ok);

    // Any thread, under Session::mu (cancel_active step 3, llm failure §4.8.11, TTS failure §4.8.12):
    // drops everything queued for gen and ends its hop (no audio.done), wakes finish_hop and a blocked
    // push_pcm, and stops gen's TTS work: the stop flag of gen's job running on the worker is set here
    // (it takes effect at the job's next frame poll, see TtsWorker::submit) and gen's queued jobs are
    // skipped.  After it returns the pacer starts no sink call for gen; the one call that may already be
    // in flight is refused by the sink's live(gen) check (PacerSink), so nothing of gen is sent after
    // the Session::mu section that called abort.  A hop that ended SendFailed counts as aborted too.
    // Never blocks beyond Pacer::mu (the running-job registration is guarded by Pacer::mu; the stop flag
    // is an atomic).
    void abort(uint64_t gen);
    // Any thread; takes Pacer::mu, so the PacerSink calls it under Session::mu (Session::mu -> Pacer::mu).
    // True while gen's hop is the current one and still playing: begun, not finished, not aborted (abort,
    // a newer begin_hop), not ended TtsFailed or SendFailed, stop() not called.  Once false for a gen it
    // stays false (gens only grow).
    bool live(uint64_t gen) const;
    // Turn thread (before each text delta, §4.8.12): a chunk of gen failed.
    bool tts_failed(uint64_t gen) const;

    struct Impl;

private:
    friend class TtsWorker;   // the worker registers its running job in Impl (stop rule, speech.cpp)
    std::unique_ptr<Impl> impl_;
};

// The process-wide TTS worker (§4.9.3): owns eb::Tts, the pinned greetings and the 8-entry
// (voice, chunk) LRU (one structure as tts.py:394, 474-498), and serves chunk jobs in FIFO order.
class TtsWorker {
public:
    // tts: loaded.  default_voice: the registry default.  fail_session_jobs: FAULT_INJECT=tts_fail
    // (§3.4): every submitted job, cache hits included, ends chunk_done(gen, false) with no PCM and no
    // synthesize() call; the loader's pins are unaffected.
    TtsWorker(std::unique_ptr<Tts> tts, std::string default_voice, bool fail_session_jobs);
    ~TtsWorker();   // stop()
    TtsWorker(const TtsWorker &) = delete;
    TtsWorker & operator=(const TtsWorker &) = delete;

    // Loader thread, before start(): Tts::encode_voice / add_voice for the registry voices.
    Tts & tts();
    // Loader thread, before start(), for every usable voice, default first: synthesizes kGreeting with
    // that voice and pins its s16 PCM (the first call is also the graph warm-up, tts_bench.cpp:138-142).
    // false: the voice failed (it then synthesizes with the default voice; the loader lists it in
    // voices_failed; a failed default keeps the gateway unready).  Blocks on synthesis (~0.45 s est.).
    // check (optional): accepts or rejects a rendering (s16 24 kHz mono, with its stats; why: a short reason for the
    // log).  A rejected rendering is synthesized again (a new random seed), up to `attempts` syntheses; the first
    // accepted one is pinned, and if none is, the first one that gave audio (logged).  stats: the pinned rendering's.
    using PinCheck = std::function<bool(const std::vector<int16_t> & pcm, const TtsStats & stats, std::string * why)>;
    bool pin_greeting(const std::string & voice, TtsStats * stats = nullptr, const PinCheck & check = {},
                      int attempts = 1);
    // Starts the worker thread.  After this, only submit()/stop()/queries.
    void start();
    // Shutdown (§4.12 e): sets the stop flag of the job in flight (it returns at its next frame poll, the
    // bound under submit's stop rule), drops the queue (each dropped job gets chunk_done(gen, false)),
    // joins.  Idempotent.
    void stop();
    // Test seam (--speech-check pacer, CPU): replaces Tts::synthesize for every synthesis this worker
    // makes (pin_greeting and session jobs) with fn, which keeps its contract: PCM through on_chunk as it
    // is made, *stop polled before every frame, false only on a failure.  Loader thread, before start();
    // refused after it.  The gateway never calls it.
    using SynthFn = std::function<bool(const std::string & text, const std::string & voice,
                                       const Tts::ChunkFn & on_chunk, TtsStats * stats,
                                       const std::atomic<bool> * stop)>;
    void set_synth_for_test(SynthFn fn);

    // Turn thread of the slot holder (§2.4).  Never blocks beyond TtsWorker::mu: calls
    // pacer->chunk_queued(gen) and appends the job.  The worker later, in order: skips the job if it is
    // stopped (below; chunk_done(gen, false) is not sent then: the hop is over); resolves the voice
    // (unknown or failed -> default, tts.py:372-379); serves a pinned greeting or an LRU hit by pushing
    // its PCM at once; else Tts::synthesize(chunk, voice, on_chunk, &st, &stop) with the job's own stop
    // flag and on_chunk = float -> s16 (float_to_s16) -> pacer->push_pcm(gen, ...); a complete, unstopped
    // synthesis enters the LRU; then pacer->chunk_done(gen, ok).  After a failure the remaining queued
    // jobs of that gen are dropped with chunk_done(gen, false).
    // Stop rule (one flag, because Tts::synthesize polls one const flag before every frame): the worker
    // passes synthesize a worker-owned per-job std::atomic<bool> `stop`, never `cancel` itself.  `stop` is
    // set by: Pacer::abort(gen) and Pacer::stop(); a begin_hop of a newer gen; the hop of gen ending
    // SendFailed or TtsFailed; push_pcm returning false; on_chunk finding *cancel set; TtsWorker::stop().
    // The Pacer reaches the running job because the worker registers (gen, &stop) with the pacer under
    // Pacer::mu before synthesize and clears it after (speech.cpp internals; the worker holds no lock
    // while it synthesizes).  A queued job is stopped if *cancel is set or the pacer reports its gen
    // aborted, stale (older than the current hop) or SendFailed.  So every pacer_->abort(gen) by the
    // session (cancel_active, LLM failure §4.8.11, TTS failure §4.8.12) ends gen's audio at once and
    // drops its queued jobs; the session needs no rule of its own about cancel vs abort.
    // Stop bound: the running job stops at its next frame poll, not within one frame.  Tts::synthesize
    // does not poll the flag inside the prefill or a code2wav flush, so the GPU work goes on for up to one
    // of those after the flag is set (q8_0 talker on the 3070: p50 6-8 ms, max ≈ 45 ms idle, up to
    // ≈ 280 ms under heavy CPU load; var/bench/phase9/p3_speech/REPORT.md §3.2).  Only the next job's
    // start waits for it: no audio of the stopped gen is queued or sent meanwhile.
    // cancel: the response ctx's cancel flag (aliasing shared_ptr into the ctx, so it outlives the ctx).
    // chunk: already clean_for_tts'd and non-empty (text.h TtsChunker); the cache key is (voice, chunk).
    void submit(std::shared_ptr<Pacer> pacer, uint64_t gen, std::shared_ptr<const std::atomic<bool>> cancel,
                const std::string & voice, std::string chunk);

    // Immutable after start(); any thread, no lock.
    bool usable(const std::string & voice) const;               // its greeting pin succeeded
    std::string resolve_voice(const std::string & voice) const; // voice if usable, else the default
    const std::string & default_voice() const { return default_voice_; }

    struct Stats {
        uint64_t jobs = 0, pinned_hits = 0, lru_hits = 0, synth_ok = 0, synth_failed = 0, cancelled = 0;
        double last_first_chunk_ms = 0;  // submit -> first PCM pushed, last synthesized job
        // added by the speech module (counters for the --speech-check gates and the session's logs):
        //   cancelled              queued jobs skipped (stop rule: *cancel, or gen aborted/stale/SendFailed)
        //   stopped                jobs stopped while running (synthesis or a cache-hit push)
        //   dropped_after_failure  queued jobs of a gen that had failed: chunk_done(gen, false), not run
        //   synth_failed           synthesize() returned false, or fail_session_jobs
        uint64_t stopped = 0, dropped_after_failure = 0;
        uint64_t pcm_bytes = 0;     // s16 bytes accepted by pacers (synthesized and cache hits)
        double last_stop_ms = 0;    // last stopped synthesis: stop flag set -> synthesize() returned
    };
    Stats stats() const;   // takes TtsWorker::mu briefly

    struct Impl;

private:
    std::string default_voice_;
    std::unique_ptr<Impl> impl_;
};

}  // namespace eb
