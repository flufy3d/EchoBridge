#pragma once

// The cloud LLM client (phase 3 plan §4.8.2-5; port of src/echobridge/llm_deepseek.py and
// speculative.py), on the fork's vendored cpp-httplib with system OpenSSL.
//
// Owner: the "llm" module agent.
//
// Objects and threads (§0 Concurrency, §2.3):
//   LlmClient   one per Session, shared_ptr (the session and every LlmStream of it hold one).  One
//               httplib::Client(origin), keep-alive, TCP_NODELAY, connect timeout 5 s, and the request
//               mutex that every upstream request (chat or warm) holds for its whole duration.
//   LlmStream   one thread per request (kind Chat or Warm), shared_ptr.  The thread captures shared
//               ownership of the stream, the LlmClient and an opaque `owner` (the Session), so an
//               unjoined thread never touches a destroyed object.  The thread drops `owner` when it
//               exits.  LlmStream threads are never joined on the cancel or begin path; finished ones
//               are reaped (LlmStreams) when a new stream starts and at begin_turn, the rest at session end.
//   LlmStreams  the session's stream list; its mutex IS the plan's leaf lock Session::streams_mu.
//
// Lock order (§2.3): Session::mu -> LlmStream::mu -> httplib's socket mutex (internal, last).
// The LlmClient request mutex is taken only by LlmStream threads, never while holding Session::mu or
// LlmStream::mu.  LlmStreams' mutex is a leaf: never held while taking another lock, joining, or blocking.
//
// Joins.  Joining a done() stream returns at once: done_ is the thread's last store, and what the thread
// releases before it is never a last reference that could run a blocking destructor (the Session's run()
// joins every stream before its last owner lets go; the LlmClient outlives its streams).  So the reap
// inside start_* (done() streams only) is non-blocking by construction and is allowed under Session::mu
// and on the ASR worker.  Joins of streams that may still run (LlmStreams::close_and_join,
// LlmStream::join on a running stream) block and never run under Session::mu.  (Plan §2.3 "reap joins
// never hold Session::mu" is amended to this.)

#include "config.h"

#include <nlohmann/json.hpp>

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <thread>
#include <vector>

namespace httplib {
class Client;
}

namespace eb {

using Json = nlohmann::ordered_json;

// One merged tool call of a stream (protocol.py ToolCall).
struct ToolCall {
    std::string id;         // tool_calls[].id, or "call_<index>" when none came
    std::string name;
    std::string arguments;  // concatenated fragments, "{}" when none; a non-string fragment is dumped as
                            // compact JSON (CHG: Py used repr; unfrozen)
};

// ---- request body (§4.8.2) ------------------------------------------------------------------------

// llm_deepseek.py stream() payload: {model, messages, stream:true, max_tokens, temperature,
// thinking:{type:"disabled"}} or, with LLM_THINKING=enabled, thinking:{type:"enabled"} +
// reasoning_effort:"low"; "tools" + "tool_choice" only when `tools` is a non-empty array.
// tool_choice: "auto" for hops 0-2, "none" for hop 3 (FIX #6, §4.8.6).  Key order as Python's dict.
// The caller serializes once and reuses the string for every attempt.  Pure; any thread.
std::string chat_body(const Settings & s, const Json & messages, const Json & tools, const std::string & tool_choice);

// ---- SSE parser (§4.8.5; llm_deepseek.py:182-273), exposed for unit tests --------------------------

class SseParser {
public:
    struct Event {
        enum class Type {
            Text,          // a non-empty string choices[0].delta.content (verbatim)
            ToolFragment,  // a tool_calls fragment was merged (stops the first-token deadline)
            Done,          // data: [DONE]
            Error,         // a truthy "error" member (text = its compact JSON, ≤ 200 bytes), or an event
                           // whose shape makes Python's parser raise (not an object, a non-object
                           // choices[0], a truthy non-object delta/function, a numeric tool_calls, an
                           // index int() rejects): text "malformed event: ..."
        };
        Type type;
        std::string text;
    };

    // Feeds raw body bytes in any split.  Lines end at \n, \r\n or \r (a \r\n split across feeds is one
    // terminator); empty lines, ':' comments and non-"data:" lines are skipped; payload = line[5:]
    // stripped; bad JSON skipped; an empty or missing choices list skipped; only choices[0] is read;
    // reasoning_content ignored; tool_calls fragments merge per index (missing = 0): a truthy id or name
    // overwrites, arguments concatenate.  Events after Done or Error are not produced.
    void feed(const char * data, size_t n, std::vector<Event> & out);
    // End of body: parses a last unterminated line.
    void finish(std::vector<Event> & out);

    // A Text or ToolFragment was produced (retry eligibility and the first-token deadline, §4.8.5).
    bool parsed_anything() const { return parsed_anything_; }
    bool done() const { return done_; }
    // Lines completed by feed() so far, of any kind (blank, ':' comment, non-data, data).  Past the
    // first-token deadline Python still waits 100 ms for each next line, whatever it holds, so the
    // arrival of any line counts there (llm_deepseek.py:198-201; LlmStream::next).
    size_t lines() const { return lines_; }
    // The merged calls in index order, nameless slots dropped, id fallback call_<i>, arguments "{}".
    std::vector<ToolCall> tool_calls() const;

private:
    struct Slot {
        std::string id, name, arguments;
    };
    void line(const std::string & raw, std::vector<Event> & out);
    void fail(const std::string & why, std::vector<Event> & out);
    bool merge_fragment(const Json & frag, std::vector<Event> & out);

    std::string line_;
    size_t lines_ = 0;
    bool last_cr_ = false;
    bool parsed_anything_ = false;
    bool done_ = false;
    bool error_ = false;
    std::vector<std::pair<long long, Slot>> slots_;  // by index, insertion order; tool_calls() sorts
};

// ---- client ----------------------------------------------------------------------------------------

// The resolver option set by llm_process_init: about 3 s per lookup on a resolver that never answers,
// with this machine's one nameserver (glibc waits `timeout` per attempt).
constexpr const char * kLlmResOptions = "timeout:1 attempts:3";

// Process start only (main, before any thread: setenv).  httplib resolves the origin with a blocking
// getaddrinfo inside the connect, which neither the 5 s connect timeout nor abort() covers.  glibc's
// default (timeout:5 attempts:2) held a request, its abort, a warm and Session::shutdown's
// close_and_join ~10 s on a black-holed resolver (review R3; Python's httpx connect=5 covers its lookup,
// its warm 3 s).  Sets RES_OPTIONS = kLlmResOptions unless the environment already sets RES_OPTIONS
// (an operator's choice wins).  Returns the value in effect.
std::string llm_process_init();

class LlmStream;

std::string new_session_id();

class LlmClient {
public:
    // Reads s.llm_origin / llm_path / llm_models_path / llm_api_key / timeouts / llm_prewarm (a tool may
    // fill those fields by hand).  Thread: the WS handler thread, in Session::create (before acquire);
    // the session holds it immutably until ~Session.  Does not connect.  An empty llm_api_key (Tool mode
    // only; the server refuses to start without one) sends no Authorization header at all.
    // Process precondition: SIGPIPE ignored.  httplib's client sends with flags 0 (httplib.h:229-230), so
    // a request write on a socket that abort()/close() or the peer shut down raises SIGPIPE; the gateway
    // ignores it (httplib's Server constructor, httplib.cpp:9415-9417, and server.cpp), and a process
    // without a Server (the tool) must do the same.
    explicit LlmClient(const Settings & s, std::string session_id = {});
    // Closes the idle keep-alive socket.  Runs when the last reference drops: in ~Session (or a tool),
    // after every stream of the session was joined (run()'s close_and_join).
    ~LlmClient();
    LlmClient(const LlmClient &) = delete;
    LlmClient & operator=(const LlmClient &) = delete;

    const Settings & settings() const { return s_; }
    // chats currently blocked on the request mutex (§4.8.4): a chat increments before it blocks and
    // decrements once it holds the mutex; the post-abort warm runs only when this is 0.
    int chats_waiting() const { return chats_waiting_.load(); }

private:
    friend class LlmStream;
    // The post-[DONE] drain (llm.cpp kDrainMax): the stream that delivered its terminal item keeps reading
    // to the chunked terminator so the socket stays reusable; a chat waiting for the request mutex cuts
    // that drain with stop() once it has run kDrainMax.  drain_mu_ is taken with no other lock held, and
    // only httplib's socket mutex (inside stop()) is taken under it.
    void begin_drain();      // the holder's receiver, after it queued the terminal item
    void end_drain();        // the holder, when its send() returned
    void cut_stale_drain();  // a waiting chat, between its try_lock_for polls

    Settings s_;
    const std::string opencode_session_id_;
    std::unique_ptr<httplib::Client> http_;
    // held for one whole upstream stream (all its attempts, backoffs and a post-abort warm); timed so a
    // waiting chat polls its abort flag instead of waiting out another stream (llm.cpp acquire)
    std::timed_mutex request_mu_;
    std::atomic<int> chats_waiting_{0};
    std::atomic<uint64_t> connects_{0};  // sockets httplib created (socket_options hook): reuse detection
    std::mutex drain_mu_;
    bool draining_ = false;                                  // (drain_mu_)
    std::chrono::steady_clock::time_point drain_since_{};    // (drain_mu_)
};

// ---- stream ----------------------------------------------------------------------------------------

struct LlmItem {
    enum class Type {
        Text,       // one content delta, verbatim
        ToolCalls,  // terminal: the stream's merged calls (non-empty)
        End,        // terminal: clean end without calls ([DONE], or EOF after the chunked terminator)
        Failed,     // terminal: error (no retry left, an in-stream error, a failure after content, abort)
        Timeout,    // not terminal: next(until) reached `until` first
    };
    Type type = Type::End;
    std::string text;              // Text
    std::vector<ToolCall> calls;   // ToolCalls
    std::string error;             // Failed: short reason ("aborted", "http 400", "stall", "timeout", ...);
                                   // never the key, at most 200 bytes of an upstream body
    bool terminal() const { return type == Type::ToolCalls || type == Type::End || type == Type::Failed; }
};

struct LlmStreamStats {
    int attempts = 0;               // requests sent (≤ 3)
    double mutex_wait_ms = 0;       // wait for the LlmClient request mutex (R18)
    bool reused_socket = false;     // the first attempt rode an open keep-alive socket (R17: "cold" otherwise;
                                    // false too when it created none, e.g. a DNS failure: review R6)
    double headers_ms = 0;          // last attempt: request write -> response headers
    double first_content_ms = 0;    // request write -> first Text or ToolFragment (0: none)
    bool stalled = false;           // an attempt stalled before content: the first-token rule, or TOTAL
                                    // reached while lines but no content arrived (Py: FirstContentTimeout)
    bool post_abort_warm = false;   // this stream sent the post-abort warm (§4.8.4)
    std::string error;              // Failed reason
    int http_status = 0;            // status of the last response that arrived (0: none)
};

class LlmStream : public std::enable_shared_from_this<LlmStream> {
public:
    enum class Kind { Chat, Warm };

    // A speculative chat's body is built on the stream thread (§4.7.3): called before the request
    // mutex, with no lock held; it validates under Session::mu, records the stream as the session's
    // speculative stream and returns the body, or nullopt to end the stream without a request
    // (next() then returns Failed{"skipped"}).
    using BodyFn = std::function<std::optional<std::string>(LlmStream & self)>;

    ~LlmStream();  // joins the thread, or detaches it when the last reference drops on the thread itself
    LlmStream(const LlmStream &) = delete;
    LlmStream & operator=(const LlmStream &) = delete;

    Kind kind() const { return kind_; }

    // Consumer side (the turn thread; the final handler adopts a speculative stream and the turn thread
    // consumes it).  Blocks on the stream's cv (LlmStream::mu released while waiting) until an item is
    // queued, the stream ends, abort() is called (-> Failed{"aborted"}), or `until` passes (-> Timeout,
    // used by the TTS-failure drain, §4.8.12).  Enforces the first-token rule (§4.8.5) as Python does
    // (llm_deepseek.py:198-206): deadline = response headers + LLM_FIRST_TOKEN_TIMEOUT_S, stopped only by
    // a Text or a ToolFragment; past it, the attempt stalls at the first 100 ms with no new SSE line (any
    // line: comment, role, reasoning), i.e. at max(deadline, last line + 100 ms).  A stall marks *that
    // attempt* stalled and calls Client::stop() only if that attempt owns the in-flight request (owner
    // guard), then keeps waiting while the stream thread retries.  A speculative stream has no consumer
    // before adoption, so its deadline is first checked by the adopting consumer's first next() (R11).
    // Terminal items repeat on later calls.
    LlmItem next(std::optional<std::chrono::steady_clock::time_point> until = std::nullopt);

    // Any thread, including under Session::mu (cancel_active, close, resume, final).  Never blocks
    // beyond LlmStream::mu and httplib's short socket mutex.  Sets the flag (the receiver returns false,
    // the content provider writes nothing, a backoff wait ends), and calls Client::stop() only if this
    // stream owns the in-flight request (a stop() without one would close the idle warm socket,
    // httplib.cpp:14107-14116).  allow_post_abort_warm: after the aborted request ended, the stream
    // sends GET <models> itself while still holding the request mutex if the abort shut a connected
    // socket (not one that cut a TCP connect or TLS handshake: no socket was lost then), no chat is
    // waiting and LLM_PREWARM is on (§4.8.4); false for close and shutdown (and it cancels such a warm in
    // flight).  Idempotent; a later call may only turn the warm off.
    void abort(bool allow_post_abort_warm = true);
    bool aborted() const { return aborted_.load(); }

    // Adoption snapshot (§4.7.5 step 7; Py speculative.py `error is not None and produced == 0`).
    bool produced() const;               // at least one Text or ToolFragment
    bool failed_before_content() const;  // terminal Failed with nothing produced
    // The thread's last store, after it released owner and body: reapable (join returns at once).
    bool done() const { return done_.load(); }

    // Reaper / session end only, never on the cancel or begin path.  Blocks until the thread exits:
    // at once for a done() stream.  A stream in connect: httplib 0.69.0 polls stop_requested_ every
    // 100 ms in the TCP connect wait and the TLS handshake (httplib.cpp:1938-1966, 3185-3197, 15588), so
    // an abort ends it within ~0.1 s; only an abort lost in send()'s stop_requested_ reset
    // (httplib.cpp:11798) waits out the connect (≤ 5 s + the handshake) before the content provider
    // sees the flag.  getaddrinfo is not interruptible: a lookup is bounded only by the resolver options
    // (llm_process_init: about 3 s on a resolver that never answers).
    void join();

    LlmStreamStats stats() const;

private:
    friend class LlmStreams;
    LlmStream(Kind kind, std::shared_ptr<LlmClient> client);
    void run(std::shared_ptr<void> owner, BodyFn body);  // the thread body
    void run_chat(BodyFn & body);
    void run_warm();
    bool acquire_request_mutex();
    bool backoff(double seconds);                         // false: aborted while waiting
    void post_abort_warm();
    bool deliver(const std::vector<SseParser::Event> & ev, const SseParser & parser, int attempt,
                 std::chrono::steady_clock::time_point t_write, bool new_line, bool & terminal_now);
    void push_terminal_locked(LlmItem it);                // mu_ held
    void finish_failed(const std::string & why);

    const Kind kind_;
    std::shared_ptr<LlmClient> client_;
    std::thread th_;

    mutable std::mutex mu_;              // LlmStream::mu (§2.3)
    std::condition_variable cv_;
    std::deque<LlmItem> items_;
    std::atomic<bool> aborted_{false};
    std::atomic<bool> done_{false};
    bool allow_warm_ = true;             // guarded by mu_
    int owner_attempt_ = -1;             // the attempt that owns the in-flight request, -1 none (mu_)
    int attempt_ = -1;                   // current attempt (mu_; the stream thread alone advances it)
    std::vector<bool> stalled_;          // per attempt (mu_)
    std::optional<std::chrono::steady_clock::time_point> ft_deadline_;  // headers + FT of the current attempt (mu_)
    std::chrono::steady_clock::time_point last_line_{};  // headers, then each SSE line, of ft_attempt_ (mu_)
    int ft_attempt_ = -1;                // the attempt ft_deadline_ belongs to (mu_)
    bool produced_ = false;              // (mu_)
    bool terminal_ = false;              // a terminal item is queued (mu_)
    bool failed_ = false;                // that terminal item is Failed (mu_)
    bool shut_ = false;                  // abort() stopped a request of this stream in flight (mu_); the
                                         // post-abort warm also needs that attempt to have had a
                                         // connected socket (run_chat)
    LlmStreamStats st_;                  // (mu_)
    std::string body_;                   // the chat body; the stream thread only, released before done_
};

// The session's LlmStream list (§4.8.5 Reap).  Its mutex is Session::streams_mu, a leaf lock.
class LlmStreams {
public:
    LlmStreams() = default;
    ~LlmStreams();  // close_and_join()
    LlmStreams(const LlmStreams &) = delete;
    LlmStreams & operator=(const LlmStreams &) = delete;

    // Each start_* first reaps finished streams (done() only: moved out under the lock, joined after it
    // is released, which returns at once; see Joins above), then starts the thread and registers it.
    // Non-blocking: allowed under Session::mu.  Callers: the reader (try-lock warms at session.updated
    // and VAD started, §4.8.4, under Session::mu), the turn thread (hop chats), the AsrStream early
    // callback (speculative chat; it must not block: these calls take only the leaf lock and start a
    // thread).  After close() they start nothing and return nullptr (the caller treats that as "the
    // session is ending": no request, no event).  May throw std::system_error when a thread cannot start
    // (the early callback catches and logs it).
    std::shared_ptr<LlmStream> start_chat(std::shared_ptr<LlmClient> client, std::string body,
                                          std::shared_ptr<void> owner);
    std::shared_ptr<LlmStream> start_chat(std::shared_ptr<LlmClient> client, LlmStream::BodyFn body,
                                          std::shared_ptr<void> owner);
    // A try-lock warm: GET <llm_models_path> with Authorization and User-Agent, read and max timeout 3 s,
    // body read fully, result ignored; skipped at once when the request mutex is busy (try_lock).
    // With LLM_PREWARM=0 it starts no thread and sends nothing: it returns an already finished stream
    // (done(), next() = Failed{"disabled"}), so nullptr still means only "the session is ending".
    std::shared_ptr<LlmStream> start_warm(std::shared_ptr<LlmClient> client, std::shared_ptr<void> owner);

    // begin_turn (after unlocking Session::mu): join the finished streams.  Never joins a running one.
    void reap();
    // Session::close() and run()'s shutdown step 1 (§4.4.5-6), under Session::mu: one leaf-lock section
    // sets closed (every later start_* returns nullptr) and copies the list; then, with the lock
    // released, abort(false) on every copied stream that is not done() (no post-abort warm).  So no
    // stream escapes: one registered before close() is aborted, one after it is never started.
    // Idempotent; never blocks beyond the leaf lock and LlmStream::abort.
    void close();
    // Session end (run()'s shutdown step 4, without Session::mu): close() (a no-op if it already ran),
    // then join every stream (blocks; see LlmStream::join).  Idempotent.
    void close_and_join();
    // registered streams that are not done() (the reap log, R21)
    size_t running() const;

private:
    std::shared_ptr<LlmStream> add(std::shared_ptr<LlmStream> s, std::shared_ptr<void> owner, LlmStream::BodyFn body);
    // moves the done() streams out of list_ (mu_ held); the caller joins them after unlocking
    void take_done_locked(std::vector<std::shared_ptr<LlmStream>> & out);

    mutable std::mutex mu_;  // Session::streams_mu (leaf)
    bool closed_ = false;
    std::vector<std::shared_ptr<LlmStream>> list_;
};

}  // namespace eb
