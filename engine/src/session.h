#pragma once

// One device session over the Doubao-Realtime-compatible WebSocket, and the process context it runs
// in (phase 3 plan §2, §4.3-4.10; port of src/echobridge/session.py, manager.py, app.py).
//
// Owner: the "session" module agent (session.h, session.cpp, server.cpp).  During module work the
// session is written and compiled against the other modules' headers only: no GPU runtime.  Its first
// runtime checks are plan §9 steps 1-2 on the merged tree, a separate step with a GPU slot (see
// var/bench/phase9/phase3_interfaces.md §6.6, §9).
//
// Threads (§2.1):
//   reader     = the httplib WS handler thread (one pool thread per connection): Session::run()
//   turn       = one per response, reused across tool hops; owned by the Session, joined lazily by the
//                next begin_turn() or by shutdown
//   pacer      = Pacer's thread (speech.h)
//   LlmStream  = one per request (llm.h), never joined on the cancel/begin path
//   ASR worker = AsrStream's (asr_stream.h); runs no Session callback (Phase 4: the early callback is gone)
//   loader / signal / main = server.cpp
//
// Lock order (§2.3), never the reverse:
//   DeviceSlot::slot_mu -> Session::mu -> { Pacer::mu, LlmStream::mu, AsrStream::mu_, TtsWorker::mu }
//   -> leaf locks { DeviceSlot::holder_mu, Session::streams_mu (= LlmStreams' mutex) }.
// Preempt::generate is never called under Session::mu; Preempt::mu is an engine compute lock outside this
// order (preempt.h).
// A leaf lock is never held while taking another lock or while blocking.  Blocking calls never hold
// Session::mu (AsrStream::final, Preempt::generate, LlmStream::next, Pacer::finish_hop, the tool wait's cv
// wait releases it, joins of threads that may still run), except the two bounded "session is ending" cases:
// a WS send to a peer that stopped reading (≤ 5 s write timeout) and ws.close() under the close rule (≤ 5 s).
// The reap inside LlmStreams::start_* joins only done() streams, which returns at once (llm.h), so a start_*
// is allowed under Session::mu (the VAD-started warm and the hop chats).
//
// Stale callers of the shared engines (§2.4).  Only the slot holder calls AsrStream / TtsWorker::submit.
// Every AsrStream call made under Session::mu (begin, audio, early, resume, cancel) is preceded by an
// "open and still the holder" check under the same lock; supersede runs old->close() under the old
// Session::mu before the holder switches, so that check cannot pass for a superseded session.
// AsrStream::final runs without Session::mu, so it carries the segment token instead: final(pcm, n, res,
// token) with the token AsrStream::begin() returned for that segment.  The superseded session's close()
// runs AsrStream::cancel(), which retires the token, so a late final() of the old reader returns
// cancelled at once and never touches the new holder's segment.  A late TtsWorker::submit from the old
// turn thread is harmless: close() set its ctx->cancel and aborted its gen in its Pacer, so the worker
// skips the job (speech.h, stop rule).

#include "asr_stream.h"
#include "config.h"
#include "llm.h"
#include "memory.h"
#include "preempt.h"
#include "speech.h"
#include "text.h"
#include "vad.h"
#include "voices.h"

#include <nlohmann/json.hpp>

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <set>
#include <string>
#include <thread>
#include <vector>

namespace httplib {
namespace ws {
class WebSocket;
}
}  // namespace httplib

namespace eb {

using Json = nlohmann::ordered_json;

class Session;

// ---- readiness (§4.2 /readyz) ----------------------------------------------------------------------

enum class LoadState { Loading, Loaded, Failed };

inline const char * load_state_name(LoadState s) {
    return s == LoadState::Loaded ? "loaded" : s == LoadState::Failed ? "failed" : "loading";
}

// One /readyz workers.<name> entry.  Measured once by the loader (vram_mb = device free before − free
// after that model's load(), ggml_backend_dev_memory; vad = 0, CPU), never recomputed per request.
struct WorkerStatus {
    LoadState state = LoadState::Loading;
    std::string model;        // GGUF path
    std::string mmproj;       // "" = no mmproj key in the JSON
    double load_s = 0;
    std::string load_error;   // "" = null in the JSON
    int vram_mb = 0;
};

struct GpuStatus {
    bool measured = false;    // false = "gpu": null (until ready)
    std::string device;
    int total_mb = 0;
    int free_mb = 0;
};

// Everything /readyz serves.  The loader builds a new value and publishes it (GatewayContext::
// publish_status); HTTP handlers read a snapshot.  No lock, no CUDA call per request.
struct ReadyStatus {
    WorkerStatus asr, tts, vad, preempt, memkernel;
    bool preempt_enabled = false;            // Settings::preempt: false = no workers.preempt, not in all_loaded
    std::string memkernel_version;
    bool memkernel_models_ready = false;
    std::string memkernel_store_state = "loading";
    std::vector<std::string> voices;         // workers.tts.voices: usable ids, default first
    std::vector<std::string> voices_failed;  // workers.tts.voices_failed (§4.11.3)
    GpuStatus gpu;
    bool all_loaded() const {
        return asr.state == LoadState::Loaded && tts.state == LoadState::Loaded && vad.state == LoadState::Loaded &&
               (!preempt_enabled || preempt.state == LoadState::Loaded);
    }
};

// ---- Phase 4 statistics (phase 4 plan §6.2; phase4_interfaces.md §5.5) --------------------------------

// PhraseOutcome, kPhraseOutcomes, phrase_outcome_name() and phrase_outcome() are in preempt.h (A22).

// Process-wide since start; one atomic per label value, enum-indexed.  Writers: turn threads (record_preempt,
// start_hop_chat).  Reader: the /metrics handler.  No lock.  Memory order (A7): the writer increments dedup
// and dead_air (relaxed) and then phrases[o] with memory_order_release, last; llm_streams is incremented
// earlier on the same thread (relaxed).  The reader loads the six phrases with memory_order_acquire first,
// then everything else relaxed.  So a scrape that sees a turn's phrases increment also sees its dedup,
// dead_air and llm_streams increments.
struct GatewayCounters {
    std::atomic<uint64_t> phrases[kPhraseOutcomes]{};    // by PhraseOutcome
    std::atomic<uint64_t> dedup[kDedupOutcomes]{};       // by DedupOutcome; [None] is never incremented or exported
    std::atomic<uint64_t> dead_air[kDeadAirClasses]{};   // by DeadAirClass
    std::atomic<uint64_t> llm_streams{0};                // cloud chat streams started (every hop, both settings)
};

// ---- device slot (§2.4, §4.3.6; manager.py) --------------------------------------------------------

class DeviceSlot {
public:
    enum class Acquire { Acquired, Busy };

    // WS handler thread, after the 101.  Under slot_mu: another device holds the slot -> Busy (the
    // caller closes 1013 "busy" with no events); the same device holds it -> old->close("superseded")
    // runs synchronously while the old session is still the holder (so its close cancels its AsrStream
    // segment, which retires the old segment token, and its TTS jobs), then the slot and the holder
    // pointer (under holder_mu) switch to s.
    // Blocks: up to 5 s in the old session's ws.close() to a silent peer (§2.4 worst case, logged).
    Acquire acquire(const std::shared_ptr<Session> & s);
    // WS handler exit (Session::run() shutdown step 3; plan §4.4.6 step 4): clears the slot and the
    // holder only if they still point at s.
    void release(const Session * s);
    // §4.12 step 1 (signal thread): under slot_mu, active->close(reason, code), e.g. ("shutdown", 1012).
    void close_active(const std::string & reason, int code);

    // holder_mu only (leaf; never blocks): /healthz `active`, the session's "do I still hold the slot"
    // check before any engine call.
    std::shared_ptr<Session> holder() const;
    bool is_holder(const Session * s) const;

private:
    std::mutex slot_mu_;
    std::shared_ptr<Session> active_;        // guarded by slot_mu_
    mutable std::mutex holder_mu_;           // leaf
    std::shared_ptr<Session> holder_;        // guarded by holder_mu_; a copy of active_
};

// ---- process context ---------------------------------------------------------------------------------

// Built by main() before listen(); outlives every session and the httplib server.  Engine members are
// set by the loader thread before `ready` is stored (release); readers check `ready` (acquire) first,
// and WS upgrades are refused with 503 until then (§4.3.2), so a Session never sees a null engine.
//
// Teardown (§4.12 step 3): server.cpp stops the engines explicitly after every handler returned and the
// loader thread was joined: tts->stop(), then asr_stream.reset() (joins the ASR worker), then the
// engines.  The member order makes the implicit destruction safe as well: members die in reverse order,
// so preempt, tts and asr_stream go before asr (borrowed by asr_stream), then slot (a Session still in it
// would reach silero through its Vad), then silero, counters, voices and settings.  Keep slot declared
// before the engines.  preempt is reset after tts (server.cpp); declared last, so it is also destroyed
// first in an implicit destruction; nothing calls it after the handlers returned.
struct GatewayContext {
    explicit GatewayContext(Settings s) : settings(std::move(s)), started_at(std::chrono::steady_clock::now()) {}
    GatewayContext(const GatewayContext &) = delete;
    GatewayContext & operator=(const GatewayContext &) = delete;

    const Settings settings;
    VoiceRegistry voices;                       // main(), before listen(); immutable afterwards
    GatewayCounters counters;                   // Phase 4: /metrics counters (no lock); outlive every writer
    SileroNet silero;                           // loader
    DeviceSlot slot;                            // before the engines: see Teardown above
    std::unique_ptr<Asr> asr;                   // loader; used only by asr_stream's worker afterwards
    std::unique_ptr<AsrStream> asr_stream;      // loader (no early callback any more)
    std::unique_ptr<TtsWorker> tts;             // loader; started after the pins
    std::unique_ptr<Preempt> preempt;           // loader; null when PREEMPT=0; turn threads call generate()
    std::unique_ptr<MemoryEngine> memory;       // loader; MemKernel v1.0.0 session (fault-isolated)
    std::atomic<bool> ready{false};
    std::atomic<bool> shutting_down{false};
    const std::chrono::steady_clock::time_point started_at;

    std::shared_ptr<const ReadyStatus> status() const { return std::atomic_load(&status_); }
    void publish_status(ReadyStatus s) { std::atomic_store(&status_, std::shared_ptr<const ReadyStatus>(new ReadyStatus(std::move(s)))); }

private:
    std::shared_ptr<const ReadyStatus> status_ = std::make_shared<const ReadyStatus>();
};

// ---- session ---------------------------------------------------------------------------------------

class Session : public std::enable_shared_from_this<Session> {
public:
    static constexpr int kFirstFrameTimeoutS = 10;  // §4.4.1
    static constexpr int kReadTimeoutS = 20;        // after the first frame; see run()

    // WS handler thread, after the 101, before DeviceSlot::acquire.  Builds the per-session Vad, Pacer
    // (with the sink that sends output_audio.* through the envelope) and the LlmClient (llm_: built here,
    // never reassigned or reset, released by ~Session); "sess_" + 12 hex id.  Sends nothing.  gw.ready
    // must be true.
    static std::shared_ptr<Session> create(GatewayContext & gw, httplib::ws::WebSocket & ws, std::string device_id);
    // Runs where the last reference drops: the handler thread after run() returned, or (rarely) an HTTP
    // handler thread whose transient /healthz holder() copy is the last one.  Never blocks: run() has
    // joined every thread of the session.  Releases the LlmClient (its destructor closes the idle socket).
    ~Session();
    Session(const Session &) = delete;
    Session & operator=(const Session &) = delete;

    // The reader (§4.4.1-2, §4.4.6; amended by the interface review, phase3_interfaces.md §12), on the WS
    // handler thread after a successful acquire.
    // - First frame: ws.set_read_timeout(kFirstFrameTimeoutS) and the first-frame rule (§4.4.1).
    // - Then ws.set_read_timeout(kReadTimeoutS) and the dispatch loop; ReadResult::Timeout -> read again
    //   (no event, no state change; httplib keeps a partial frame across a Timeout, httplib.cpp:19806-19812).
    //   Not 0 = "wait forever": once this side has sent its Close (close() from another thread, e.g.
    //   supersede), httplib's ping thread exits (its wait predicate is closed_) and the read interrupt
    //   ignores closed_, so a read() on a silent peer would block until TCP gives up (~15 min, est.).
    //   With a finite timeout the next Timeout after closed_ makes read() return Fail, so a superseded
    //   dead peer's reader exits within kReadTimeoutS.  An idle live session just loops past the 300 s
    //   backstop (ws_transport_check (a)).  Fail -> leave the loop.
    // - The final handler (§4.7.5 step 3) calls AsrStream::final(pcm, n, res, token) without Session::mu,
    //   with the token AsrStream::begin() returned for the segment (see "Stale callers" above).
    // - Shutdown (§4.4.6, amended), all before run() returns, so no ws.close() can run after the handler
    //   destroys the WebSocket:
    //   1. Under Session::mu: if close() has not run, its cleanup without events and without ws.close():
    //      clear early_id, AsrStream::cancel() (slot holder only);
    //      cancel_active(send_canceled = false, reset_vad = true), i.e. gen_++, ctx->cancel = true (a turn
    //      thread inside Preempt::generate returns at its next llama call), pacer_->abort(gen), abort the
    //      response's LlmStream, tool_cv_.notify_all(); streams_.close() (refuses new starts, aborts every
    //      stream, no post-abort warm); VAD reset.  Then mark closed.
    //      (Py _shutdown: the ASR early pass discarded, warms cancelled, vad.reset, _cancel_active.)
    //   2. Join the turn thread, then pacer_->stop().  Quick: every place the turn thread blocks was
    //      woken in step 1, and a start_chat after step 1 returns nullptr (the turn then ends quietly).
    //   3. gw_.slot.release(this).
    //   4. streams_.close_and_join(): up to the 5 s connect + TLS handshake of a stream stuck in connect,
    //      or its name lookup (about 3 s at most: llm_process_init, review R3).
    //   The LlmClient is not dropped here: ~Session releases it.
    // Blocks in ws.read() (≤ kReadTimeoutS per call), AsrStream::final (without Session::mu) and joins.
    void run();

    // §4.4.5, any thread (the reader on session.close / protocol errors; DeviceSlot under slot_mu on
    // supersede and shutdown).  Idempotent: a no-op once its cleanup ran (here or in run()'s shutdown
    // step 1); a session marked closed only by a failed send or close_transport still runs the cleanup
    // (no session.closed, no ws.close() after a failed send).  Runs entirely under Session::mu,
    // ws.close() included (close rule, §2.3): clear early_id and
    // AsrStream::cancel() (slot holder only; retires the segment token); cancel the active response
    // without response.canceled (cancel_active: gen_++, ctx->cancel, pacer_->abort(gen), the response's
    // LlmStream aborted, tool_cv_ notified); streams_.close() (refuses new starts and aborts every other
    // LlmStream, no post-abort warm); VAD reset; session.closed{reason} (forced, last); ws.close(code,
    // "bye") unless a send already failed.  Blocks ≤ 5 s on a silent peer while the reader is outside
    // read() (§2.4).  Reasons: client | protocol | timeout | superseded | shutdown.
    void close(const std::string & reason, int code = 1000);

    // Immutable / atomics: /healthz reads these without Session::mu (§4.2).
    const std::string & session_id() const { return session_id_; }
    const std::string & device_id() const { return device_id_; }
    bool created() const { return created_flag_.load(); }
    bool closed() const { return closed_flag_.load(); }

private:
    // Lookup calls (extension.lookup.tools) of one hop.  When the user interrupts before the result was told, it is
    // not thrown away but told later (maybe_announce) or put into the next turn's request.
    struct Lookup {
        std::string question;                                      // what the user had asked
        std::vector<ToolCall> calls;
        std::map<std::string, std::optional<std::string>> results; // call_id -> result
        std::chrono::steady_clock::time_point started{};
        bool done() const {
            for (const auto & kv : results) {
                if (!kv.second) {
                    return false;
                }
            }
            return true;
        }
    };

    // One response (§2.3): response_id = "resp_<gen>".  Shared with the turn thread and TTS jobs (the
    // aliasing cancel pointer keeps it alive inside queued jobs).
    struct ResponseCtx {
        uint64_t gen = 0;
        std::string response_id;
        std::atomic<bool> cancel{false};   // the tool wait, Preempt::generate's cancel (polled between llama
                                           // calls), and TtsWorker::submit's `cancel` (its jobs are
                                           // skipped; the per-frame stop comes with pacer_->abort(gen),
                                           // which every setter of this flag also calls; speech.h stop rule)
        bool terminated = false;           // Session::mu: at most one terminal event (bug 36)
        bool greeting = false;
        std::string question;              // the user's words this response answers ("" for a greeting); set before
                                           // the turn thread starts, carried over to the next hop
        std::shared_ptr<LlmStream> llm;    // Session::mu: the stream this response consumes now (the hop
                                           // chat), aborted by cancel_active; null for a greeting
        std::chrono::steady_clock::time_point t_completed{};  // hop 0 of a voice turn: right after
                                           // transcription.completed was sent (on_vad_final); epoch otherwise
                                           // (A15).  Set before the turn thread starts, read only by it.
        std::vector<Lookup> untold;        // Session::mu: finished lookups this response is to tell about
        std::optional<Lookup> answered;    // Session::mu: the one that finished in this response, for the next hop
    };

    // How a voice turn's hop 0 ended, for the `preempt` line (phase4_interfaces.md §5.5, §9.1).
    enum class PreemptEnd { Completed, ToolCalls, Empty, Failed, TtsFailed, Canceled, Error };
    static const char * preempt_end_name(PreemptEnd e);
                     // "completed" "tool_calls" "empty" "failed" "tts_failed" "canceled" "error"

    // One voice turn's Phase 4 record: filled by turn_main / run_hop / tts_failure on the turn thread,
    // consumed once by record_preempt.  Lives on the turn thread's stack; never shared with another thread
    // (F44).  run_hop and tts_failure get a pointer to it only on hop 0.
    struct PreemptRecord {
        bool recorded = false;                 // record_preempt ran (idempotent)
        std::string response_id;               // hop 0's
        uint64_t gen = 0;
        std::chrono::steady_clock::time_point t0{};   // hop 0's t_completed
        bool enabled = false;                  // gw_.preempt != nullptr when the turn started
        PreemptResult r;                       // generate()'s result (default-constructed when !enabled)
        bool caught = false;                   // generate()/preempt_phrase threw at the call site
        bool validated = false;                // preempt_phrase ran (r.ok())
        std::string why;                       // preempt_phrase's reason; "" = accepted or not validated
        std::string phrase;                    // P ("" = none).  Never logged.
        bool phrase_sent = false;              // P's output_text.delta was sent
        std::optional<std::chrono::steady_clock::time_point> t_post, t_hop, t_cloud_first, t_release,
                                                             t_submit, t_failed;
        HopStats st;                           // hop 0: finish_hop copy, or abort(gen, &st) copy
        bool have_stats = false;
        LlmStreamStats ls;                     // hop 0's hs.s->stats()
        bool have_stream = false;
        DedupOutcome dedup = DedupOutcome::None;
        int miss_lcp = -1;
        bool miss_contains = false;
        PreemptEnd end = PreemptEnd::Canceled; // until a terminal site sets it
        // MemKernel Phase 1 read-path metrics for this turn (lengths/timings only; never memory text)
        double mk_recall_ms = -1.0;
        double mk_pause_ms = 0.0;
        bool mk_cache_hit = false;
        bool mk_paused = false;
        size_t mk_hits = 0;
    };

    // The tool wait of one hop (§4.8.7-9): the calls in model order, so whoever ends the wait (the turn
    // thread on results or timeout, cancel_active on a cancel) writes the tool messages in call order.
    struct ToolWait {
        std::shared_ptr<ResponseCtx> ctx;  // null = no wait open
        std::vector<ToolCall> calls;       // every call of the hop, undeclared ones included
    };

    // One response's speech as the device plays it, to recognise our own voice in the microphone.
    struct SpokenAudio {
        uint64_t gen = 0;
        std::string text;                                                  // submitted to the TTS
        std::optional<std::chrono::steady_clock::time_point> first_at, last_at;  // first / last frame sent
    };

    // What the turn thread's hop loop does next.
    enum class HopEnd { Next, Stop };
    // How one tool round (FC event + wait + tool messages) ended.
    enum class ToolRound { Answered, NoneUsable, SendFailed, TimedOut, Cancelled };

    // The turn thread's view of its current LlmStream: whether it already returned a terminal item, so the
    // exit path aborts only a stream that is still producing (aborting one that delivered End would cut
    // its background read to the chunked terminator and lose the keep-alive socket, llm.h).
    struct HopStream {
        std::shared_ptr<LlmStream> s;
        bool terminal = false;
        LlmItem next(std::optional<std::chrono::steady_clock::time_point> until = std::nullopt);
        void abort_if_running();
    };

    Session(GatewayContext & gw, httplib::ws::WebSocket & ws, std::string device_id);

    // ---- reader (run() and the handlers it calls) ----
    void read_loop();
    void shutdown();
    void dispatch(const Json & ev);
    void close_transport(int code);                     // malformed frame: 1003 / 1007, no events
    void on_session_create_locked(const Json & ev);
    void on_audio(const Json & ev);
    void on_vad_event(std::unique_lock<std::mutex> & lk, VadEvent & ev);
    void on_vad_final(std::unique_lock<std::mutex> & lk, VadEvent & ev);
    void on_speech(const Json & ev, bool commit);
    void on_tool_results(const Json & ev);
    void on_response_cancel(const Json & ev);
    std::shared_ptr<ResponseCtx> begin_turn(std::unique_lock<std::mutex> & lk);
    // text: the greeting text (ctx->greeting) or the transcript (exactly the string appended to history)
    void start_turn_thread_locked(const std::shared_ptr<ResponseCtx> & ctx, std::string text);
    // Reader only (it begins a turn).  Drops expired lookups; when one is done and nobody is speaking, starts a
    // response that tells its result.  Called per audio frame and per tool result; a no-op without lookups.
    void maybe_announce(std::unique_lock<std::mutex> & lk);

    // ---- turn thread ----
    // Hop 0 of a voice turn: Preempt::generate (without Session::mu) -> preempt_phrase -> the one cloud
    // request with the continuation note -> run_hop with the phrase (phase4_interfaces.md §6.2).
    void turn_main(std::shared_ptr<ResponseCtx> cur, std::string transcript);
    void greeting_main(std::shared_ptr<ResponseCtx> cur, std::string text);
    // Tells the result of an interrupted lookup: one cloud request without tools, no preempt phrase.
    void announce_main(std::shared_ptr<ResponseCtx> cur, Lookup lookup);
    // Per-turn capture for MemKernel write path (Phase 2): actual spoken assistant text (P + continuation,
    // or played prefix on barge-in) and tool results across hops, passed to mk_session_ingest_turn once.
    struct TurnMemoryCapture {
        std::string spoken_assistant;
        std::string tool_text;
    };

    // phrase: P on hop 0 ("" otherwise, and "" when no phrase); rec: hop 0 only, else nullptr;
    // phrase_started: true when turn_main already called begin_hop + P delta + P TTS submit on hop 0;
    // turn_hops: per-turn transient [assistant(tool_calls), tool(...)] frames for multi-hop tool calls.
    HopEnd run_hop(std::shared_ptr<ResponseCtx> & cur, HopStream & hs, bool tools_allowed,
                   const std::string & phrase, PreemptRecord * rec, bool phrase_started = false,
                   TurnMemoryCapture * mem_cap = nullptr, Json * turn_hops = nullptr);
    // hop: the hop index (the `hop chat` line, A9); recent_turns: immutable snapshot from MemKernel live window;
    // turn_hops: per-turn transient tool-call/tool-result messages; phrase != "": continuation note on hop 0;
    // mem_profile/mem_recalled: turn-scoped memory blocks (stable prefix: system+profile -> recent_turns ->
    // recalled+user -> turn_hops); lookup_msgs: interrupted lookups (lookup_messages), before the user message.
    std::shared_ptr<LlmStream> start_hop_chat(const std::shared_ptr<ResponseCtx> & cur, int hop, bool tools_allowed,
                                              const std::string & transcript,
                                              const std::vector<MemoryRecentTurn> & recent_turns,
                                              const Json & turn_hops, const std::string & phrase,
                                              const std::string & mem_profile = {},
                                              const std::string & mem_recalled = {},
                                              const Json & lookup_msgs = Json::array());
    // dd: hop 0's dedup (the drain's text goes through it), or nullptr; rec: hop 0 only, else nullptr
    void tts_failure(const std::shared_ptr<ResponseCtx> & cur, HopStream & hs, std::string full,
                     std::vector<ToolCall> calls, bool tools_allowed, PhraseDedup * dd, PreemptRecord * rec,
                     const std::vector<std::string> * submitted_chunks = nullptr, TurnMemoryCapture * mem_cap = nullptr);
    ToolRound tool_round_locked(std::unique_lock<std::mutex> & lk, const std::shared_ptr<ResponseCtx> & cur,
                                const std::vector<ToolCall> & calls, Json * tool_msgs_out = nullptr,
                                std::string * tool_log_out = nullptr);
    std::shared_ptr<ResponseCtx> next_hop_locked(const std::shared_ptr<ResponseCtx> & cur);
    // A19: writes the `preempt` line (§9.1) and increments the /metrics counters (§5.5 order), both from
    // *rec, once.  No-op when rec is null or rec->recorded.  Called with Session::mu held at every site; it
    // needs no lock itself (it reads only *rec, writes atomics and one log line).
    void record_preempt(PreemptRecord * rec);

    // ---- shared helpers; every *_locked runs under mu_ ----
    bool send_locked(Json ev, const ResponseCtx * ctx, bool force);
    bool send_gen_locked(Json ev, uint64_t gen);        // the pacer sink: generation check on gen
    bool send_terminal_locked(const std::shared_ptr<ResponseCtx> & ctx, Json ev);
    void close_locked(const std::string & reason, int code);
    void cleanup_locked();                              // close()'s cleanup, also shutdown step 1
    void mark_closed_locked();
    std::shared_ptr<ResponseCtx> cancel_active_locked(bool send_canceled, bool reset_vad, const char * reason);
    std::shared_ptr<ResponseCtx> new_response_locked();  // begin_seq_++, gen_++, a new active ctx (§4.10.5)
    void finish_response_locked(const std::shared_ptr<ResponseCtx> & ctx);
    void discard_speculative_locked(bool cancel_asr);   // Phase 4: early_id_ = 0 and the ASR cancel only
    void reset_vad_locked();
    void start_warm_locked();                           // the try-lock warm (§4.8.4)
    bool engine_ok_locked() const;                      // open and still the slot holder
    bool is_current_locked(const std::shared_ptr<ResponseCtx> & ctx) const;
    void submit_locked(const std::shared_ptr<ResponseCtx> & ctx, std::vector<std::string> & chunks);
    Json build_tool_messages_locked(const std::vector<ToolCall> & calls, const char * missing_text) const;
    void close_tool_wait_locked();
    std::optional<Lookup> waiting_lookup_locked(const ResponseCtx & ctx) const;  // the open tool wait's lookup calls
    bool told_locked(const ResponseCtx & ctx) const;  // enough of the answer was heard to count its lookups as told
    void keep_lookups_locked(ResponseCtx & ctx);      // the running and the untold ones -> lookups_
    // For a turn that starts now: the finished lookups (moved out) and a copy of the running ones.
    std::vector<Lookup> take_lookups_locked();
    // [assistant(tool_calls), tool(...)...] of one lookup, each result labelled with the question it belongs to
    static void append_lookup_messages(const Lookup & lookup, Json & out);
    static void append_lookup_log(const Lookup & lookup, std::string & tool_text);
    std::string lookup_filler(const std::vector<ToolCall> & calls, const std::string & phrase) const;
    bool heard_self_locked(const std::string & text, std::chrono::steady_clock::time_point start,
                           std::chrono::steady_clock::time_point end) const;
    std::string asr_context() const;
    const std::vector<std::string> & hotwords() const;
    std::string fault_text(const std::string & text) const;
    PacerSink make_sink();

    GatewayContext & gw_;
    httplib::ws::WebSocket & ws_;          // valid until run() returns (the handler's local)
    const std::string session_id_;
    const std::string device_id_;
    std::atomic<bool> created_flag_{false};
    std::atomic<bool> closed_flag_{false};

    std::mutex mu_;                        // Session::mu: all state below and every downstream send
    std::condition_variable tool_cv_;      // the tool wait (on mu_)
    std::condition_variable audio_cv_;     // signaled when output_audio.started fires (or response ends)
    uint64_t audio_started_gen_ = 0;       // latest gen whose output_audio.started was sent (mu_)
    std::atomic<bool> resume_mem_on_audio_{false}; // resume MemKernel right after output_audio.started
    uint64_t event_seq_ = 0;               // event_<n>, per connection, from 1
    uint64_t gen_ = 0;                     // the generation fence (§2.3)
    uint64_t begin_seq_ = 0;               // begin_turn / next_hop counter (§4.10.5)
    bool created_ = false;
    bool closed_ = false;                  // no sends unless forced, no engine calls (mirrored in closed_flag_)
    bool cleaned_ = false;                 // close()'s cleanup ran (close() or shutdown step 1)
    bool send_failed_ = false;             // a failed write: ws.close() is skipped (§2.3)
    std::shared_ptr<ResponseCtx> active_;  // the active response, or null
    std::shared_ptr<ResponseCtx> barge_in_ctx_;  // response the app cancelled with reason barge_in (log only)
    std::thread turn_thread_;              // reader only (begin_turn / shutdown move it out to join)
    Vad vad_;
    std::shared_ptr<Pacer> pacer_;
    const std::shared_ptr<LlmClient> llm_; // built by the constructor; never reassigned or reset; ~Session
                                           // releases it
    LlmStreams streams_;                   // its mutex = Session::streams_mu (leaf)
    uint64_t asr_segment_ = 0;             // AsrStream::begin()'s token of the open segment, for final()
    bool segment_announced_ = false;       // transcription.started was sent for the open segment
    SpokenAudio spoken_[2];                // the latest response with speech, and the one before it
    std::map<std::string, std::string> lookup_tools_;  // extension.lookup.tools: name -> filler; immutable after
                                           // session.create (the turn thread reads it unlocked)
    std::deque<Lookup> lookups_;           // interrupted lookups, oldest first
    std::string system_prompt_;            // built once at session.create (§4.8.1)
    std::string preempt_system_prompt_;    // optional client override from extension.preempt.system_prompt
    std::string preempt_persona_;          // compact persona snippet from session.instructions for Preempt
    std::vector<std::string> recent_preempt_phrases_;  // last <= 2 spoken preempt phrases (anti-repetition)
    Json tools_openai_ = Json::array();    // immutable after session.create (the turn thread reads it unlocked)
    std::set<std::string> tool_names_;     // likewise
    std::string model_ = "unknown";
    std::string voice_, voice_name_;
    bool voice_fallback_ = false;
    std::optional<std::vector<std::string>> session_hotwords_;  // nullopt = ASR_HOTWORDS
    std::optional<std::string> session_context_;                // nullopt = Settings::asr_context()
    bool full_duplex_ = false;
    std::map<std::string, std::string> speech_buffers_;         // speech_text_buffer.append per speech_id
    ToolWait tool_wait_;
    std::map<std::string, std::optional<std::string>> pending_tools_;  // usable call_id -> result (tool wait)
};

}  // namespace eb
