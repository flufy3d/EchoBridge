// The device session and the device slot (phase 3 plan §2.3-2.4, §4.3.6, §4.4-4.10; port of
// src/echobridge/session.py, manager.py and the event builders of protocol.py).  Threads, the lock
// order and the stale-caller rule are in session.h.  Python citations are file:line of the Phase-0 tree.
//
// Blocking points, per thread (everything else here holds Session::mu only for bounded work):
//   reader     ws.read() (≤ kReadTimeoutS per call, without Session::mu); AsrStream::final (without
//              Session::mu); the turn-thread join in begin_turn and in shutdown (without Session::mu);
//              ws.close() inside close()/close_transport() and a ws.send() to a peer that stopped reading
//              (the two bounded "session is ending" cases, ≤ 5 s each, under Session::mu)
//   turn       Preempt::generate, without Session::mu, bounded by kPreemptDeadlineMs after t_completed plus
//              one llama call (Phase 4, hop 0 of a voice turn; it waits on Preempt::mu, an engine compute
//              lock outside the session lock order, preempt.h); LlmStream::next (without Session::mu);
//              Pacer::finish_hop (without Session::mu); the tool wait (tool_cv_.wait_until releases
//              Session::mu); ws.send under Session::mu (≤ 5 s, as above)
//   pacer      the sink's ws.send under Session::mu (≤ 5 s); never holds Pacer::mu while sending
//   slot users DeviceSlot::acquire / close_active: the old session's close() under slot_mu (≤ 5 s)

#include "session.h"

#include "common.h"

#include <cpp-httplib/httplib.h>

#include <algorithm>
#include <cstddef>
#include <cstdio>
#include <iterator>
#include <string_view>
#include <system_error>
#include <utility>

namespace eb {

namespace {

constexpr const char * kTag = "session";
// plan §4.4.3 CHG: Py sends "echobridge-mock" (protocol.py:137); the value is not frozen (PHASE9.md:213)
constexpr const char * kBackend = "echobridge-cpp";
constexpr const char * kToolUnavailable = "该工具不可用，请直接回答。";    // session.py:1495
constexpr const char * kToolUnfinished = "工具调用未完成，请勿重复调用。";  // session.py:1419, 1488

// Our own voice in the microphone: the device plays a frame and hears it back up to this long after it was sent
// (network, playback and capture buffers; about 0.55 s measured on the X10A).
constexpr std::chrono::milliseconds kEchoLag{800};
constexpr std::chrono::milliseconds kEchoLead{200};     // slack of the segment start (speech_ms is approximate)
// Interrupted lookups
constexpr std::chrono::milliseconds kAnnounceQuiet{1200};  // after the last audio frame, before speaking up unasked
constexpr std::chrono::seconds kLookupTtl{120};            // an older result is no longer worth telling
constexpr size_t kMaxLookups = 3;
constexpr std::chrono::milliseconds kToldAfter{1000};      // a result counts as told after this much of the answer
// FIX #6 (§4.8.6): at most 4 requests, the last with tool_choice "none" (Py: range(3), session.py:1341)
constexpr int kMaxHops = 4;

using Clock = std::chrono::steady_clock;

// review P3: run_hop waits for the next LLM item at most this long before it looks at Pacer::tts_failed
// again, so a TTS failure during an LLM pause is seen at once (Python raises it at the failing clause,
// session.py:1263, 1523) and the TTS_FAILURE_DRAIN_S bound starts there, not at the next item
constexpr std::chrono::milliseconds kTtsFailurePoll{50};

std::string dump_event(const Json & ev) {
    // §4.4.4: raw UTF-8 like protocol.py:93-96 (ensure_ascii=False, compact); invalid bytes are replaced
    // instead of throwing
    return ev.dump(-1, ' ', false, Json::error_handler_t::replace);
}

// Python truthiness of a json.loads value: `x or default` (session.py:324, 791)
bool py_bool(const Json & v) {
    switch (v.type()) {
        case Json::value_t::boolean: return v.get<bool>();
        case Json::value_t::number_integer: return v.get<int64_t>() != 0;
        case Json::value_t::number_unsigned: return v.get<uint64_t>() != 0;
        case Json::value_t::number_float: return v.get<double>() != 0.0;
        case Json::value_t::string: return !v.get_ref<const std::string &>().empty();
        case Json::value_t::array:
        case Json::value_t::object: return !v.empty();
        default: return false;
    }
}

const Json * member(const Json & obj, const char * key) {
    if (!obj.is_object()) {
        return nullptr;
    }
    auto it = obj.find(key);
    return it == obj.end() ? nullptr : &*it;
}

// protocol.py:99-105 parse_event: a JSON object, else the frame is malformed (§4.4.1).  text.h
// parse_frame: linear in the frame (review R2) and at most kFrameMaxDepth levels deep (review R1); a
// deeper frame closes like any malformed one (Py: RecursionError past 9997 levels ends the session).
bool parse_client_frame(const std::string & msg, Json & ev, const std::string & session_id) {
    const FrameParse r = parse_frame(msg, ev);
    if (r == FrameParse::TooDeep) {
        EB_LOGW(kTag, "session %s frame nested deeper than %d levels (%zu bytes)", session_id.c_str(),
                kFrameMaxDepth, msg.size());
    }
    return r == FrameParse::Ok && ev.is_object();
}

// protocol.py:208-210: every response-scoped event carries response_id and generation
Json response_event(const char * type, const std::string & response_id, uint64_t gen) {
    Json ev = Json::object();
    ev["type"] = type;
    ev["response_id"] = response_id;
    ev["generation"] = gen;
    return ev;
}

// protocol.py:247-253
Json response_done_event(const std::string & response_id, uint64_t gen, const char * status, const char * reason = nullptr) {
    Json ev = response_event("response.done", response_id, gen);
    ev["status"] = status;
    if (reason) {
        ev["reason"] = reason;
    }
    return ev;
}

// protocol.py:275-279
Json error_event(const char * message, const char * code) {
    Json err = Json::object();
    err["message"] = message;
    err["code"] = code;
    err["fatal"] = true;
    Json ev = Json::object();
    ev["type"] = "error";
    ev["error"] = std::move(err);
    return ev;
}

// protocol.py:188-205, without reason/retryable (the retry loop and asr_unavailable are dropped, §4.7.5)
Json asr_failed_event(const std::string & item_id, const char * error) {
    Json ev = Json::object();
    ev["type"] = "conversation.item.input_audio_transcription.failed";
    ev["item_id"] = item_id;
    ev["error"] = error;
    return ev;
}

// session.py:1443-1459: content null when empty; tool_calls entries without an "index" key
// (test_context.py:476-557)
Json assistant_entry(const std::string & text, const std::vector<ToolCall> & calls) {
    Json e = Json::object();
    e["role"] = "assistant";
    if (text.empty()) {
        e["content"] = nullptr;
    } else {
        e["content"] = text;
    }
    if (!calls.empty()) {
        Json arr = Json::array();
        for (const ToolCall & c : calls) {
            Json fn = Json::object();
            fn["name"] = c.name;
            fn["arguments"] = c.arguments;
            Json tc = Json::object();
            tc["id"] = c.id;
            tc["type"] = "function";
            tc["function"] = std::move(fn);
            arr.push_back(std::move(tc));
        }
        e["tool_calls"] = std::move(arr);
    }
    return e;
}

Json role_message(const char * role, const std::string & content) {
    Json m = Json::object();
    m["role"] = role;
    m["content"] = content;
    return m;
}

// VadEvent::pcm is mono s16le; an odd trailing byte is not a sample (interfaces §11 item 3)
const int16_t * pcm_samples(const std::string & pcm) {
    return reinterpret_cast<const int16_t *>(pcm.data());
}

Clock::duration seconds_to_duration(double s) {
    return std::chrono::duration_cast<Clock::duration>(std::chrono::duration<double>(s > 0 ? s : 0));
}

unsigned long long ull(uint64_t v) {
    return (unsigned long long) v;
}

// ---- Phase 4 log helpers (phase4_interfaces.md §9.1-9.2) ----

constexpr size_t kLogListMax = 32;  // lists print at most 32 entries, then ",+N"
const std::string kNoPhrase;        // hops >= 1 and turns without a phrase

double ms_between(Clock::time_point a, Clock::time_point b) {
    return std::chrono::duration<double, std::milli>(b - a).count();
}

// t - t0 in ms, or -1.0 for a time that did not happen (§3 "Clock")
double ms_from(Clock::time_point t0, const std::optional<Clock::time_point> & t) {
    return t ? ms_between(t0, *t) : -1.0;
}

// "a,b,c" (at most kLogListMax entries, then ",+N"), or "-" when empty
std::string int_list(const std::vector<int> & v) {
    if (v.empty()) {
        return "-";
    }
    std::string out;
    const size_t n = std::min(v.size(), kLogListMax);
    for (size_t i = 0; i < n; ++i) {
        if (i) {
            out += ',';
        }
        out += std::to_string(v[i]);
    }
    if (v.size() > n) {
        out += ",+" + std::to_string(v.size() - n);
    }
    return out;
}

// "start_ms:len_ms:frame" triples (%.0f:%.0f:%d, start from t0), list rule as int_list
std::string hole_list(const std::vector<FrameHole> & v, Clock::time_point t0) {
    if (v.empty()) {
        return "-";
    }
    std::string out;
    const size_t n = std::min(v.size(), kLogListMax);
    char buf[64];
    for (size_t i = 0; i < n; ++i) {
        snprintf(buf, sizeof buf, "%s%.0f:%.0f:%d", i ? "," : "", ms_between(t0, v[i].start), v[i].ms, v[i].frame);
        out += buf;
    }
    if (v.size() > n) {
        out += ",+" + std::to_string(v.size() - n);
    }
    return out;
}

// Estimates the portion of submitted TTS chunks actually played before a barge-in cancel or TTS failure,
// using Pacer::HopStats::frames (20 ms frames sent to the wire) and chunk_frames (cumulative queued frame
// boundaries per chunk).  Never invents text; returns "" when zero frames played.
std::string extract_spoken_on_abort(const std::vector<std::string> & chunks, const HopStats & st) {
    if (st.frames <= 0 || chunks.empty()) {
        return std::string();
    }
    std::string out;
    int prev_end = 0;
    for (size_t i = 0; i < chunks.size(); ++i) {
        if (prev_end >= st.frames) {
            break;
        }
        if (i < st.chunk_frames.size() && st.chunk_frames[i] <= st.frames) {
            out += chunks[i];
            prev_end = st.chunk_frames[i];
            continue;
        }
        // Cut mid-chunk: include proportional UTF-8 code-point prefix based on frames actually played.
        const int played = st.frames - prev_end;
        const size_t n_cp = cp_len(chunks[i]);
        if (n_cp > 0 && played > 0) {
            const int total_frames = (i < st.chunk_frames.size() && st.chunk_frames[i] > prev_end)
                                         ? (st.chunk_frames[i] - prev_end)
                                         : std::max<int>(played, (int) n_cp * 6);
            const double ratio = std::min(1.0, (double) played / (double) std::max(1, total_frames));
            const size_t keep = std::max<size_t>(1, std::min(n_cp, (size_t) std::lround(ratio * (double) n_cp)));
            out += cp_prefix(chunks[i], keep);
        }
        break;
    }
    return out;
}

}  // namespace

// =====================================================================================================
// DeviceSlot (manager.py:18-57)
// =====================================================================================================

DeviceSlot::Acquire DeviceSlot::acquire(const std::shared_ptr<Session> & s) {
    std::shared_ptr<Session> old_active, old_holder;  // dropped after the locks are released
    {
        std::lock_guard<std::mutex> lk(slot_mu_);
        if (active_) {
            if (active_->device_id() != s->device_id()) {
                EB_LOGW(kTag, "rejecting second device %s (active=%s)", s->device_id().c_str(),
                        active_->device_id().c_str());
                return Acquire::Busy;
            }
            // manager.py:36-41.  The old session closes while it is still the holder, so its close()
            // passes the holder check and cancels its AsrStream segment (retiring its token) before the new
            // session can begin one (§2.4).
            EB_LOGI(kTag, "device %s reconnected; superseding old session %s", s->device_id().c_str(),
                    active_->session_id().c_str());
            const auto t0 = Clock::now();
            active_->close("superseded");
            const double ms = ms_since(t0);
            // the §2.4 worst case (a silent old peer while its reader is outside read()) is accepted and logged
            if (ms > 1000) {
                EB_LOGW(kTag, "supersede close of %s took %.0f ms", active_->session_id().c_str(), ms);
            } else {
                EB_LOGI(kTag, "supersede close of %s took %.1f ms", active_->session_id().c_str(), ms);
            }
        }
        old_active = std::move(active_);
        active_ = s;
        std::lock_guard<std::mutex> hl(holder_mu_);
        old_holder = std::move(holder_);
        holder_ = s;
    }
    return Acquire::Acquired;
}

void DeviceSlot::release(const Session * s) {
    std::shared_ptr<Session> old_active, old_holder;  // dropped after the locks are released
    std::lock_guard<std::mutex> lk(slot_mu_);
    // manager.py:47-50: only if the slot still points at this session (a superseded one does not)
    if (active_.get() == s) {
        old_active = std::move(active_);
    }
    std::lock_guard<std::mutex> hl(holder_mu_);
    if (holder_.get() == s) {
        old_holder = std::move(holder_);
    }
}

void DeviceSlot::close_active(const std::string & reason, int code) {
    // §4.12 step 1; manager.py:52-57.  The slot keeps pointing at the session: its handler releases it.
    std::lock_guard<std::mutex> lk(slot_mu_);
    if (active_) {
        active_->close(reason, code);
    }
}

std::shared_ptr<Session> DeviceSlot::holder() const {
    std::lock_guard<std::mutex> lk(holder_mu_);
    return holder_;
}

bool DeviceSlot::is_holder(const Session * s) const {
    std::lock_guard<std::mutex> lk(holder_mu_);
    return s != nullptr && holder_.get() == s;
}

// =====================================================================================================
// Session: construction
// =====================================================================================================

Session::Session(GatewayContext & gw, httplib::ws::WebSocket & ws, std::string device_id)
    : gw_(gw), ws_(ws), session_id_(new_session_id()), device_id_(std::move(device_id)),
      vad_(gw.silero, VadParams::from(gw.settings)),
      pacer_(std::make_shared<Pacer>(make_sink())),
      llm_(std::make_shared<LlmClient>(gw.settings, session_id_)) {
    // session.py:96-99: the registry default until session.create names a voice
    const VoiceRegistry::Resolved d = gw_.voices.resolve(std::nullopt);
    if (d.spec) {
        voice_ = d.spec->id;
        voice_name_ = d.spec->name;
    }
}

Session::~Session() {
    // run()'s shutdown already stopped it; a session that acquire() refused never ran run()
    pacer_->stop();
    // Not reachable: run() joins the turn thread before it returns, and only run() starts one.  A joinable
    // std::thread would otherwise terminate the process here.
    if (turn_thread_.joinable()) {
        turn_thread_.join();
    }
}

std::shared_ptr<Session> Session::create(GatewayContext & gw, httplib::ws::WebSocket & ws, std::string device_id) {
    return std::shared_ptr<Session>(new Session(gw, ws, std::move(device_id)));
}

PacerSink Session::make_sink() {
    // pacer.py:25-123 through session.py:1631-1634: every frame goes through the envelope's generation
    // check.  Capturing `this` is safe: ~Session and run()'s shutdown stop the pacer (joining its thread)
    // before any member dies, and the pacer never calls the sink after stop().
    PacerSink sink;
    sink.started = [this](uint64_t gen) {
        Json ev = response_event("response.output_audio.started", "resp_" + std::to_string(gen), gen);
        Json fmt = Json::object();
        fmt["type"] = "pcm_s16le";
        fmt["rate"] = kTtsSampleRate;
        ev["format"] = std::move(fmt);  // protocol.py:220-225
        bool ok = false;
        {
            std::lock_guard<std::mutex> lk(mu_);
            ok = send_gen_locked(std::move(ev), gen);
            if (ok && gen > audio_started_gen_) {
                audio_started_gen_ = gen;
                audio_cv_.notify_all();
            }
        }
        if (ok && resume_mem_on_audio_.exchange(false, std::memory_order_acq_rel) && gw_.memory) {
            gw_.memory->resume();
        }
        return ok;
    };
    sink.frame = [this](uint64_t gen, const uint8_t * frame) {
        Json ev = response_event("response.output_audio.delta", "resp_" + std::to_string(gen), gen);
        ev["delta"] = b64_encode(frame, kFrameBytes);  // encoded before Session::mu is taken
        std::lock_guard<std::mutex> lk(mu_);
        const bool ok = send_gen_locked(std::move(ev), gen);
        if (ok && spoken_[0].gen == gen) {
            const Clock::time_point now = Clock::now();
            if (!spoken_[0].first_at) {
                spoken_[0].first_at = now;
            }
            spoken_[0].last_at = now;
        }
        return ok;
    };
    sink.done = [this](uint64_t gen) {
        Json ev = response_event("response.output_audio.done", "resp_" + std::to_string(gen), gen);
        std::lock_guard<std::mutex> lk(mu_);
        send_gen_locked(std::move(ev), gen);
    };
    return sink;
}

// =====================================================================================================
// Envelope (session.py:1636-1660; §2.3, §4.4.4)
// =====================================================================================================

bool Session::send_locked(Json ev, const ResponseCtx * ctx, bool force) {
    if (closed_ && !force) {
        return false;
    }
    if (ctx && ctx->gen != gen_) {
        return false;  // stale generation: dropped
    }
    ev["event_id"] = "event_" + std::to_string(++event_seq_);
    const std::string text = dump_event(ev);
    if (ws_.send(text)) {
        return true;
    }
    // A failed write may have left part of a frame on the wire, so nothing more is sent and ws.close() is
    // skipped: a peer that stopped reading holds Session::mu for one write timeout, once (R12).
    EB_LOGI(kTag, "send failed session=%s", session_id_.c_str());
    send_failed_ = true;
    mark_closed_locked();
    return false;
}

bool Session::send_gen_locked(Json ev, uint64_t gen) {
    if (gen != gen_) {
        return false;
    }
    // speech.h PacerSink (review S1): a sink call already in flight when abort(gen) ran under Session::mu
    // is refused here, also on the paths that end a response without moving gen_.  Only the three sink
    // lambdas call this; Pacer::live takes Pacer::mu (Session::mu -> Pacer::mu).
    if (!pacer_ || !pacer_->live(gen)) {
        return false;
    }
    return send_locked(std::move(ev), nullptr, false);
}

bool Session::send_terminal_locked(const std::shared_ptr<ResponseCtx> & ctx, Json ev) {
    // bug 36: one terminal event per response.  Marked even when the generation check drops the send: a
    // stale generation means a cancel already ended this response.
    if (ctx->terminated) {
        return false;
    }
    ctx->terminated = true;
    return send_locked(std::move(ev), ctx.get(), false);
}

void Session::mark_closed_locked() {
    closed_ = true;
    closed_flag_.store(true);
}

// =====================================================================================================
// close / shutdown (session.py:210-225, 1662-1671; §4.4.5-6 as amended by interfaces §6.6)
// =====================================================================================================

void Session::close(const std::string & reason, int code) {
    std::lock_guard<std::mutex> lk(mu_);
    close_locked(reason, code);
}

void Session::close_locked(const std::string & reason, int code) {
    // Idempotent on the cleanup, not on closed_: a session that is closed only because a send failed
    // still cancels its ASR segment and its TTS jobs when it is superseded or shut down.
    if (cleaned_) {
        return;
    }
    const auto t0 = Clock::now();
    cleanup_locked();
    if (!closed_) {
        Json ev = Json::object();
        ev["type"] = "session.closed";
        ev["reason"] = reason;
        send_locked(std::move(ev), nullptr, true);  // forced, last (protocol.py:167-168)
    }
    mark_closed_locked();
    if (!send_failed_) {
        // Close rule (§2.3): still under Session::mu, so the reader cannot return from its handler and
        // destroy the WebSocket mid-close.  Waits for the peer's Close only while the reader is outside
        // read(): ≤ 5 s for a silent peer, at once for a live one (httplib.cpp:19873-19905).
        ws_.close(static_cast<httplib::ws::CloseStatus>(code), "bye");
    }
    EB_LOGI(kTag, "session closed id=%s reason=%s code=%d close_ms=%.1f", session_id_.c_str(), reason.c_str(),
            code, ms_since(t0));
}

void Session::cleanup_locked() {
    // close(): session.py:213-219; _shutdown: :1662-1669.  Never blocks: every call below only sets flags,
    // wakes waiters or takes a lock that is never held while blocking.
    discard_speculative_locked(true);
    cancel_active_locked(false, true, "close");
    lookups_.clear();
    streams_.close();  // refuses new starts, aborts the rest without the post-abort warm (§4.4.5 step 3)
    vad_.reset();
    cleaned_ = true;
}

void Session::close_transport(int code) {
    // §4.4.1-2: a malformed frame closes the socket with no events (FIX #11: Py ended without a Close
    // frame).  Its cleanup is shutdown step 1's.
    std::lock_guard<std::mutex> lk(mu_);
    EB_LOGI(kTag, "session %s malformed frame: close %d", session_id_.c_str(), code);
    mark_closed_locked();
    if (!send_failed_) {
        ws_.close(static_cast<httplib::ws::CloseStatus>(code));
    }
}

void Session::run() {
    bool skip = false;
    {
        std::lock_guard<std::mutex> lk(mu_);
        skip = closed_;  // closed between acquire and here (shutdown raced the upgrade)
    }
    if (!skip) {
        try {
            read_loop();
        } catch (const std::exception & e) {
            EB_LOGE(kTag, "session %s reader failed: %s", session_id_.c_str(), e.what());
        } catch (...) {
            EB_LOGE(kTag, "session %s reader failed", session_id_.c_str());
        }
    }
    try {
        shutdown();
    } catch (const std::exception & e) {
        EB_LOGE(kTag, "session %s shutdown failed: %s", session_id_.c_str(), e.what());
    }
}

void Session::shutdown() {
    // Interfaces §6.6 steps 1-4, all before run() returns: after step 1 no close() can start a ws.close(),
    // so the handler may destroy the WebSocket once this returns.
    const auto t0 = Clock::now();
    std::thread turn;
    {
        std::lock_guard<std::mutex> lk(mu_);
        if (!cleaned_) {
            cleanup_locked();  // without events and without ws.close()
        }
        mark_closed_locked();
        turn = std::move(turn_thread_);
    }
    // Step 2: quick, every place the turn thread blocks was woken by step 1's cancel, and a start_chat
    // after streams_.close() returns nullptr (the turn then ends quietly).
    if (turn.joinable()) {
        turn.join();
    }
    pacer_->stop();
    const double join_ms = ms_since(t0);
    // Step 3: only the reader and the turn thread touch the engines, and both are done.
    gw_.slot.release(this);
    // Step 4: up to the 5 s connect + TLS handshake of a stream stuck in connect, or the name lookup before
    // it (bounded by llm_process_init's resolver options, about 3 s; review R3) (llm.h).
    streams_.close_and_join();
    EB_LOGI(kTag, "session ended id=%s turn_join_ms=%.1f total_ms=%.1f", session_id_.c_str(), join_ms, ms_since(t0));
}

// =====================================================================================================
// Reader
// =====================================================================================================

void Session::read_loop() {
    // session.py:183-208, with the first frame validated before dispatch (FIX bug 41, §4.4.1)
    std::string msg;
    ws_.set_read_timeout(kFirstFrameTimeoutS);
    httplib::ws::ReadResult r = ws_.read(msg);
    if (r == httplib::ws::ReadResult::Timeout) {
        EB_LOGW(kTag, "session %s timed out waiting for session.create", session_id_.c_str());
        close("timeout");
        return;
    }
    if (r == httplib::ws::ReadResult::Fail) {
        EB_LOGI(kTag, "session %s receive loop ended before session.create", session_id_.c_str());
        return;
    }
    if (r == httplib::ws::ReadResult::Binary) {
        close_transport(1003);
        return;
    }
    Json ev;
    if (!parse_client_frame(msg, ev, session_id_)) {
        close_transport(1007);
        return;
    }
    const Json * type = member(ev, "type");
    const std::string first_type = (type && type->is_string()) ? type->get<std::string>() : std::string();
    if (first_type == "session.create") {
        std::lock_guard<std::mutex> lk(mu_);
        on_session_create_locked(ev);
    } else if (first_type == "session.close") {
        close("client");
        return;
    } else {
        std::lock_guard<std::mutex> lk(mu_);
        send_locked(error_event("first event must be session.create", "protocol"), nullptr, true);
        close_locked("protocol", 1000);
        return;
    }
    if (closed()) {
        return;
    }
    // Interfaces §6.6 / §12 F1: a finite timeout, looping on Timeout, so a dead peer's reader ends within
    // kReadTimeoutS once this side has sent its Close from another thread (httplib.cpp:19813, 19822-19824).
    ws_.set_read_timeout(kReadTimeoutS);
    for (;;) {
        r = ws_.read(msg);
        if (r == httplib::ws::ReadResult::Timeout) {
            continue;
        }
        if (r == httplib::ws::ReadResult::Fail) {
            if (!closed()) {
                EB_LOGI(kTag, "session %s receive loop ended (peer close %d)", session_id_.c_str(),
                        (int) ws_.close_status());
            }
            return;
        }
        if (r == httplib::ws::ReadResult::Binary) {
            close_transport(1003);
            return;
        }
        if (!parse_client_frame(msg, ev, session_id_)) {
            close_transport(1007);
            return;
        }
        dispatch(ev);
        if (closed()) {
            return;
        }
    }
}

void Session::dispatch(const Json & ev) {
    // session.py:234-251; protocol.py:20-26
    const Json * type = member(ev, "type");
    if (!type || !type->is_string()) {
        return;
    }
    const std::string & t = type->get_ref<const std::string &>();
    if (t == "session.create") {
        std::lock_guard<std::mutex> lk(mu_);
        on_session_create_locked(ev);
    } else if (t == "input_audio_buffer.append") {
        on_audio(ev);
    } else if (t == "speech_text_buffer.append") {
        on_speech(ev, false);
    } else if (t == "speech_text_buffer.commit") {
        on_speech(ev, true);
    } else if (t == "conversation.item.create") {
        on_tool_results(ev);
    } else if (t == "response.cancel") {
        on_response_cancel(ev);
    } else if (t == "session.close") {
        close("client");
    } else {
        EB_LOGD(kTag, "unhandled upstream event %s", t.c_str());
    }
}

void Session::on_session_create_locked(const Json & ev) {
    // session.py:310-396
    if (created_) {
        EB_LOGD(kTag, "duplicate session.create ignored");
        return;
    }
    const Json * session = member(ev, "session");
    if (!session || !session->is_object()) {
        send_locked(error_event("session.create missing session", "protocol"), nullptr, false);
        close_locked("protocol", 1000);
        return;
    }
    const Json * model = member(*session, "model");
    model_ = (model && py_bool(*model)) ? py_str(*model) : "unknown";

    // instructions byte-exact if a string; any other shape becomes the neutral prompt (session.py:325-337)
    std::string instructions;
    const Json * ins = member(*session, "instructions");
    if (ins && ins->is_string()) {
        instructions = ins->get<std::string>();
    } else if (ins && !ins->is_null()) {
        EB_LOGW(kTag, "session instructions has unexpected type=%s; using neutral", ins->type_name());
    }
    // §4.1.4: the persona only as chars, bytes and sha256[:8] (session.py:338-345)
    const TextFingerprint fp = instructions_fingerprint(instructions);
    EB_LOGI(kTag, "session instructions chars=%zu bytes=%zu sha256=%s empty=%d", fp.chars, fp.bytes,
            fp.sha256_8.c_str(), py_strip(instructions).empty() ? 1 : 0);
    system_prompt_ = build_system_prompt(instructions);
    preempt_persona_ = extract_preempt_persona(instructions);
    preempt_system_prompt_.clear();
    if (std::optional<std::string> psp = preempt_system_prompt_from(ev, *session)) {
        const TextFingerprint pfp = instructions_fingerprint(*psp);
        EB_LOGI(kTag, "session preempt system_prompt chars=%zu bytes=%zu sha256=%s", pfp.chars, pfp.bytes,
                pfp.sha256_8.c_str());
        preempt_system_prompt_ = std::move(*psp);
    }
    recent_preempt_phrases_.clear();

    // session.py:347-356: a non-null non-string voice goes through Python str()
    std::optional<std::string> raw_voice;
    const Json * audio = member(*session, "audio");
    const Json * output = audio ? member(*audio, "output") : nullptr;
    const Json * voice = output ? member(*output, "voice") : nullptr;
    if (voice && !voice->is_null()) {
        raw_voice = voice->is_string() ? voice->get<std::string>() : py_str(*voice);
    }
    const VoiceRegistry::Resolved rv = gw_.voices.resolve(raw_voice);
    if (rv.spec) {
        voice_ = rv.spec->id;
        voice_name_ = rv.spec->name;
    }
    voice_fallback_ = rv.fallback;

    const Json * tools = member(*session, "tools");
    const size_t n_volc = (tools && tools->is_array()) ? tools->size() : 0;
    tools_openai_ = convert_tools(tools ? *tools : Json::array());
    tool_names_ = available_tool_names(tools_openai_);
    lookup_tools_ = lookup_tools_from(ev, *session);
    if (std::optional<AsrOverride> o = asr_override_from(ev, *session)) {
        session_hotwords_ = o->hotwords;
        session_context_ = o->context;
    }
    full_duplex_ = gw_.settings.full_duplex || full_duplex_requested(ev, *session);

    created_ = true;
    created_flag_.store(true);
    vad_.reset();
    Json payload = Json::object();  // protocol.py:113-132
    payload["id"] = session_id_;
    payload["model"] = model_;
    payload["backend"] = kBackend;
    if (rv.spec) {
        payload["voice"] = voice_;
        payload["voice_name"] = voice_name_;
        payload["voice_fallback"] = voice_fallback_;
    }
    Json created = Json::object();
    created["type"] = "session.created";
    created["session"] = payload;
    Json updated = Json::object();
    updated["type"] = "session.updated";
    updated["session"] = std::move(payload);
    send_locked(std::move(created), nullptr, false);
    send_locked(std::move(updated), nullptr, false);
    // session.py:381: the LLM prewarm; no TTS warm, every voice's greeting is pinned before ready (§4.9.3)
    start_warm_locked();
    EB_LOGI(kTag, "session created id=%s device=%s model=%s voice=%s voice_name=%s fallback=%d tools=%zu "
            "filtered=%zu full_duplex=%d lookup_tools=%zu", session_id_.c_str(), device_id_.c_str(), model_.c_str(), voice_.c_str(),
            voice_name_.c_str(), voice_fallback_ ? 1 : 0, tools_openai_.size(),
            n_volc > tools_openai_.size() ? n_volc - tools_openai_.size() : 0, full_duplex_ ? 1 : 0,
            lookup_tools_.size());
}

void Session::start_warm_locked() {
    // session.py:958-967.  A try-lock warm: skipped by the stream itself when a request holds the client.
    if (!gw_.settings.llm_prewarm || closed_) {
        return;
    }
    try {
        streams_.start_warm(llm_, shared_from_this());
    } catch (const std::exception & e) {
        EB_LOGW(kTag, "llm warm not started: %s", e.what());
    }
}

void Session::on_audio(const Json & ev) {
    // session.py:541-565.  The payload is decoded before Session::mu is taken (pure).
    const std::string b64 = extract_audio_b64(ev);
    if (b64.empty()) {
        return;
    }
    std::string pcm;
    if (!b64_decode_lenient(b64, pcm) || pcm.empty()) {
        return;  // silent drop (test_audio_asr.py:345-391)
    }
    std::unique_lock<std::mutex> lk(mu_);
    if (!created_ || closed_) {
        return;
    }
    if (active_ && !full_duplex_) {
        return;  // half duplex: the device sends zero frames while TTS plays (KEEP #13)
    }
    vad_.set_playback(active_ != nullptr);
    std::vector<VadEvent> events = vad_.push(pcm);
    for (VadEvent & e : events) {
        on_vad_event(lk, e);
        if (closed_) {
            return;
        }
    }
    // §4.7.2: the open segment's PCM so far (AsrStream copies only when a partial starts)
    if (vad_.active() && engine_ok_locked()) {
        const std::string & seg = vad_.segment();
        gw_.asr_stream->audio(pcm_samples(seg), seg.size() / 2);
    }
    maybe_announce(lk);
}

void Session::on_vad_event(std::unique_lock<std::mutex> & lk, VadEvent & ev) {
    switch (ev.kind) {
        case VadEvent::Kind::Started: {
            // session.py:568-577: warm the LLM socket while the user talks; transcription.started only
            // when no response is active (in full duplex during a response it is withheld for good)
            start_warm_locked();
            segment_announced_ = !active_;
            if (segment_announced_) {
                Json s = Json::object();
                s["type"] = "conversation.item.input_audio_transcription.started";
                s["item_id"] = ev.item_id;
                send_locked(std::move(s), nullptr, false);
            }
            if (engine_ok_locked()) {
                AsrRequest req;  // §4.7.1: tie_margin stays −1 (= AsrParams 0.25)
                req.language = gw_.settings.asr_language;
                req.context = asr_context();
                req.max_new_tokens = gw_.settings.asr_max_new_tokens;
                asr_segment_ = gw_.asr_stream->begin(req);
            }
            break;
        }
        case VadEvent::Kind::Early: {
            // session.py:803-820: a new early pass drops the previous ASR early pass's id first
            discard_speculative_locked(false);
            if (ev.pcm.empty()) {
                break;
            }
            if (engine_ok_locked()) {
                (void) gw_.asr_stream->early(pcm_samples(ev.pcm), ev.pcm.size() / 2);
            }
            break;
        }
        case VadEvent::Kind::Resume: {
            // session.py:582-583 -> :892-899; the aborted stream may send the post-abort warm (§4.7.4)
            if (engine_ok_locked()) {
                gw_.asr_stream->resume();
            }
            discard_speculative_locked(false);
            break;
        }
        case VadEvent::Kind::Final:
            on_vad_final(lk, ev);
            break;
    }
}

void Session::on_vad_final(std::unique_lock<std::mutex> & lk, VadEvent & ev) {
    // session.py:584-745; plan §4.7.5.  CHG: an answer that is playing is canceled only once the ASR has heard
    // words that are not our own (Py canceled first, so noise and echo killed the answer).  The early pass has
    // normally finished by now, so the cancel is not noticeably later.
    const Clock::time_point speech_end = Clock::now() - std::chrono::milliseconds(gw_.settings.vad_endpoint_ms);
    const Clock::time_point speech_start = speech_end - std::chrono::milliseconds(ev.speech_ms);
    const bool announced = segment_announced_;
    // A segment without words.  While an answer plays, the client never saw this segment (no started), so a
    // failed event would only disturb it.
    auto reject = [&](const char * error) {
        if (announced || !active_) {
            send_locked(asr_failed_event(ev.item_id, error), nullptr, false);
        }
    };

    // Step 1: too short.  No cancel of a full-duplex answer.
    if (ev.pcm.empty() || ev.speech_ms < gw_.settings.vad_min_speech_ms) {
        EB_LOGI(kTag, "vad segment too short item=%s speech_ms=%d bytes=%zu", ev.item_id.c_str(), ev.speech_ms,
                ev.pcm.size());
        discard_speculative_locked(true);
        reject("empty speech");
        return;
    }
    if (!engine_ok_locked()) {
        discard_speculative_locked(false);
        return;
    }
    const uint64_t token = asr_segment_;
    const std::string pcm = std::move(ev.pcm);
    AsrResult res;
    const auto t0 = Clock::now();
    lk.unlock();
    // Blocking, without Session::mu.  The token makes a final of a segment that a supersede's cancel()
    // retired return cancelled at once (session.h "Stale callers").
    const bool ok = gw_.asr_stream->final(pcm_samples(pcm), pcm.size() / 2, res, token);
    const AsrStreamStats ast = gw_.asr_stream->stats();
    lk.lock();
    const double asr_ms = ms_since(t0);
    // R19: one INFO line per final() call, whatever its outcome; no transcript text.  The stats are the
    // segment's (asr_stream.h AsrStreamStats): final_call_ms = final() call -> return, early_lead_ms =
    // speculative pass end -> final() call when reused (< 0: final() waited), n_tie_reruns over the
    // segment's speculative and final passes, final_tie_rerun = the returned pass was re-run.
    EB_LOGI(kTag, "asr final item=%s ok=%d cancelled=%d speech_ms=%d final_call_ms=%.3f final_reused_early=%d "
            "early_lead_ms=%.1f n_tie_reruns=%d final_tie_rerun=%d n_early=%d stats_valid=%d wall_ms=%.3f",
            ev.item_id.c_str(), ok ? 1 : 0, res.cancelled ? 1 : 0, ev.speech_ms, ast.final_call_ms,
            ast.final_reused_early ? 1 : 0, ast.early_lead_ms, ast.n_tie_reruns,
            ast.final_stats.tie_rerun ? 1 : 0, ast.n_early, ast.final_done ? 1 : 0, asr_ms);
    if (closed_ || !gw_.slot.is_holder(this)) {
        discard_speculative_locked(false);
        return;
    }
    if (!ok) {
        discard_speculative_locked(false);
        if (res.cancelled) {
            return;  // a tap, close or supersede cancelled it and already cancelled the ASR early pass
        }
        EB_LOGW(kTag, "asr failed item=%s bytes=%zu", ev.item_id.c_str(), pcm.size());
        send_locked(asr_failed_event(ev.item_id, "asr_error"), nullptr, false);
        return;
    }
    // Step 4: the empty / unspeakable (FIX bug 13) / hotword-echo filter (asr.py:59-91, KEEP #7)
    const std::string text = py_strip(fault_text(res.text));
    if (text.empty() || !has_speakable(text)) {
        discard_speculative_locked(false);
        reject("empty speech");
        return;
    }
    if (is_hotword_echo(text, hotwords())) {
        EB_LOGW(kTag, "discarding ASR hotword echo item=%s chars=%zu", ev.item_id.c_str(), cp_len(text));
        discard_speculative_locked(false);
        reject("empty speech");
        return;
    }
    if (heard_self_locked(text, speech_start, speech_end)) {
        EB_LOGI(kTag, "discarding self echo item=%s chars=%zu speech_ms=%d active=%s", ev.item_id.c_str(),
                cp_len(text), ev.speech_ms, active_ ? active_->response_id.c_str() : "-");
        discard_speculative_locked(false);
        if (announced) {
            send_locked(asr_failed_event(ev.item_id, "empty speech"), nullptr, false);
        }
        return;
    }
    // Step 2: gateway barge-in (only full duplex feeds the VAD during a response)
    const bool app_canceled = !active_ && barge_in_ctx_;
    const std::string barge_id = active_ ? active_->response_id : barge_in_ctx_ ? barge_in_ctx_->response_id : "-";
    barge_in_ctx_.reset();
    bool barge = false;
    if (active_) {
        cancel_active_locked(true, !full_duplex_, "barge_in");
        barge = true;
    }
    // Phase 4 (D1): no speculative cloud stream to adopt; the turn thread starts the one hop-0 request.
    EB_LOGI(kTag, "asr completed item=%s chars=%zu speech_ms=%d wall_ms=%.1f", ev.item_id.c_str(), cp_len(text),
            ev.speech_ms, asr_ms);
    Json done = Json::object();  // protocol.py:179-185
    done["type"] = "conversation.item.input_audio_transcription.completed";
    done["item_id"] = ev.item_id;
    done["transcript"] = text;
    done["language"] = res.language.empty() ? "zh" : res.language;
    send_locked(std::move(done), nullptr, false);
    // t0 of the turn (F36): the preempt deadline and every *_ms of the `preempt` line count from here, not
    // from the ctx creation, which waits for the old turn thread's join (begin_turn)
    const Clock::time_point t_completed = Clock::now();
    if (barge || app_canceled) {
        EB_LOGI(kTag, "barge_in response=%s speech_ms=%d asr_ms=%.1f reset_vad=%d app_canceled=%d", barge_id.c_str(),
                ev.speech_ms, asr_ms, barge && !full_duplex_ ? 1 : 0, app_canceled ? 1 : 0);
    }

    // Step 6: a stop phrase ends with response.done{stopped} as that response's only event; never the
    // LLM, never history.  FIX #8: also after a gateway barge-in (Py returned at session.py:705-713).
    if (is_stop_command(text)) {
        EB_LOGI(kTag, "stop command item=%s chars=%zu", ev.item_id.c_str(), cp_len(text));
        lookups_.clear();
        std::shared_ptr<ResponseCtx> ctx = begin_turn(lk);
        if (!ctx) {
            return;
        }
        send_terminal_locked(ctx, response_done_event(ctx->response_id, ctx->gen, "stopped"));
        finish_response_locked(ctx);
        return;
    }
    // Step 7: the turn (session.py:985-1005)
    std::shared_ptr<ResponseCtx> ctx = begin_turn(lk);
    if (!ctx) {
        return;
    }
    ctx->t_completed = t_completed;
    start_turn_thread_locked(ctx, text);
}

void Session::on_speech(const Json & ev, bool commit) {
    // session.py:790-801
    const Json * sid = member(ev, "speech_id");
    const std::string speech_id = (sid && py_bool(*sid)) ? py_str(*sid) : std::string("default");
    const std::string text = extract_text(ev);
    std::unique_lock<std::mutex> lk(mu_);
    if (closed_) {
        return;
    }
    if (!commit) {
        speech_buffers_[speech_id] += text;
        return;
    }
    std::string buffered;
    auto it = speech_buffers_.find(speech_id);
    if (it != speech_buffers_.end()) {
        buffered = std::move(it->second);
        speech_buffers_.erase(it);
    }
    std::string merged = py_strip(buffered + text);
    if (merged.empty()) {
        return;
    }
    // begin_turn cancels an active response with canceled + VAD reset, even in full duplex (session.py:799-800)
    std::shared_ptr<ResponseCtx> ctx = begin_turn(lk);
    if (!ctx) {
        return;
    }
    ctx->greeting = true;
    start_turn_thread_locked(ctx, std::move(merged));
}

void Session::on_tool_results(const Json & ev) {
    // session.py:975-979; protocol.py:287-316.  Unknown and duplicate ids are ignored; so are late ones, except
    // the results of interrupted lookups.
    std::vector<ToolResult> results = extract_tool_results(ev);
    std::unique_lock<std::mutex> lk(mu_);
    bool any = false;
    for (ToolResult & r : results) {
        auto it = pending_tools_.find(r.call_id);
        if (it != pending_tools_.end() && !it->second) {
            it->second = std::move(r.text);
            any = true;
            continue;
        }
        for (Lookup & l : lookups_) {
            auto li = l.results.find(r.call_id);
            if (li != l.results.end() && !li->second) {
                li->second = std::move(r.text);
                EB_LOGI(kTag, "interrupted lookup answered call=%s chars=%zu waited_ms=%.0f", r.call_id.c_str(),
                        cp_len(*li->second), ms_since(l.started));
                break;
            }
        }
    }
    if (any) {
        tool_cv_.notify_all();
    }
    maybe_announce(lk);
}

void Session::maybe_announce(std::unique_lock<std::mutex> & lk) {
    if (lookups_.empty() || closed_) {
        return;
    }
    const Clock::time_point now = Clock::now();
    for (auto it = lookups_.begin(); it != lookups_.end();) {
        if (now - it->started > kLookupTtl) {
            EB_LOGI(kTag, "interrupted lookup expired done=%d", it->done() ? 1 : 0);
            it = lookups_.erase(it);
        } else {
            ++it;
        }
    }
    if (active_ || vad_.active() || (spoken_[0].last_at && now - *spoken_[0].last_at < kAnnounceQuiet)) {
        return;
    }
    const auto ready = std::find_if(lookups_.begin(), lookups_.end(), [](const Lookup & l) { return l.done(); });
    if (ready == lookups_.end()) {
        return;
    }
    Lookup lookup = std::move(*ready);
    lookups_.erase(ready);
    std::shared_ptr<ResponseCtx> ctx = begin_turn(lk);
    if (!ctx) {
        return;
    }
    ctx->question = lookup.question;
    ctx->untold.push_back(lookup);
    EB_LOGI(kTag, "announcing interrupted lookup response=%s", ctx->response_id.c_str());
    try {
        turn_thread_ = std::thread(&Session::announce_main, this, ctx, std::move(lookup));
    } catch (const std::system_error & e) {
        EB_LOGE(kTag, "announce thread not started response=%s: %s", ctx->response_id.c_str(), e.what());
        send_terminal_locked(ctx, response_done_event(ctx->response_id, ctx->gen, "failed", "llm_error"));
        finish_response_locked(ctx);
    }
}

void Session::on_response_cancel(const Json & ev) {
    // session.py:253-290; plan §4.10.1
    std::lock_guard<std::mutex> lk(mu_);
    const Json * raw_reason = member(ev, "reason");
    const std::string reason = (raw_reason && raw_reason->is_string()) ? py_strip(raw_reason->get<std::string>()) : "";
    const Json * requested = member(ev, "response_id");
    if (requested && requested->is_string() && !requested->get_ref<const std::string &>().empty() && active_ &&
        requested->get_ref<const std::string &>() != active_->response_id) {
        // a late cancel for an old response must not kill the new one, tap handling included
        EB_LOGD(kTag, "ignoring stale response.cancel active=%s", active_->response_id.c_str());
        return;
    }
    // The app's RMS barge-in keeps the segment that started before the cancel; old apps send no reason
    const bool preserve = reason == "barge_in" || (reason.empty() && vad_.active());
    std::shared_ptr<ResponseCtx> old = cancel_active_locked(true, !preserve, reason.empty() ? "client" : reason.c_str());
    if (preserve && old) {
        barge_in_ctx_ = old;
    }
    if (reason == "tap") {
        // explicit abandonment, even while idle (test_tap_cancel_while_idle_abandons_open_utterance)
        discard_speculative_locked(true);
        vad_.reset();
        barge_in_ctx_.reset();
        lookups_.clear();
    }
}

std::shared_ptr<Session::ResponseCtx> Session::begin_turn(std::unique_lock<std::mutex> & lk) {
    // §4.10.5 (session.py:985-1005, 1103-1112): reader only; Session::mu held on entry and on return.
    if (active_) {
        cancel_active_locked(true, true, "new_turn");
    }
    std::thread old = std::move(turn_thread_);
    const uint64_t seq = begin_seq_;
    lk.unlock();
    // The old turn thread has seen its cancel (or finished); it never joins an LlmStream, so this is quick.
    if (old.joinable()) {
        old.join();
    }
    streams_.reap();
    lk.lock();
    if (closed_ || begin_seq_ != seq) {
        return nullptr;
    }
    return new_response_locked();
}

std::shared_ptr<Session::ResponseCtx> Session::new_response_locked() {
    // session.py:1103-1112 field for field
    ++begin_seq_;
    ++gen_;
    auto ctx = std::make_shared<ResponseCtx>();
    ctx->gen = gen_;
    ctx->response_id = "resp_" + std::to_string(gen_);
    active_ = ctx;
    barge_in_ctx_.reset();
    if (!full_duplex_) {
        reset_vad_locked();  // _reset_vad_at_response_boundary (session.py:1091-1101)
    }
    return ctx;
}

void Session::start_turn_thread_locked(const std::shared_ptr<ResponseCtx> & ctx, std::string text) {
    if (!ctx->greeting) {
        ctx->question = text;
    }
    try {
        if (ctx->greeting) {
            turn_thread_ = std::thread(&Session::greeting_main, this, ctx, std::move(text));
        } else {
            turn_thread_ = std::thread(&Session::turn_main, this, ctx, std::move(text));
        }
    } catch (const std::system_error & e) {
        // F15: a turn whose thread did not start records nothing (no `preempt` line, no counter)
        EB_LOGE(kTag, "turn thread not started response=%s: %s", ctx->response_id.c_str(), e.what());
        if (ctx->llm) {
            ctx->llm->abort();
            ctx->llm.reset();
        }
        send_terminal_locked(ctx, response_done_event(ctx->response_id, ctx->gen, "failed",
                                                      ctx->greeting ? "tts_error" : "llm_error"));
        finish_response_locked(ctx);
    }
}

// =====================================================================================================
// Response state (session.py:1550-1625; plan §2.3, §4.10.2-3)
// =====================================================================================================

std::shared_ptr<Session::ResponseCtx> Session::cancel_active_locked(bool send_canceled, bool reset_vad, const char * reason) {
    // No join: the turn thread is woken (each place it blocks waits on something one of these wakes) and
    // joined lazily by the next begin_turn or by shutdown.  Nothing here blocks.
    std::shared_ptr<ResponseCtx> old = active_;
    if (!old) {
        return nullptr;  // idempotent: no second canceled, the VAD left alone (KEEP bug 42)
    }
    if (old->llm) {
        old->llm->abort();  // the hop stream; post-abort warm allowed (§4.8.4)
        old->llm.reset();
    }
    if (reset_vad) {
        discard_speculative_locked(true);
    }
    ++gen_;
    active_.reset();
    old->cancel.store(true);  // also ends a Preempt::generate of this response at its next llama call
    pacer_->abort(old->gen);
    if (std::string_view(reason) == "barge_in") {
        keep_lookups_locked(*old);  // the user talks over the answer: stop speaking, not looking things up
    }
    if (tool_wait_.ctx == old) {
        close_tool_wait_locked();
    }
    tool_cv_.notify_all();
    audio_cv_.notify_all();
    if (reset_vad) {
        vad_.reset();
    }
    EB_LOGI(kTag, "response canceled response=%s reason=%s reset_vad=%d", old->response_id.c_str(), reason,
            reset_vad ? 1 : 0);
    if (send_canceled && !old->terminated && !closed_) {
        old->terminated = true;
        send_locked(response_event("response.canceled", old->response_id, old->gen), nullptr, true);
    }
    return old;
}

void Session::finish_response_locked(const std::shared_ptr<ResponseCtx> & ctx) {
    if (!ctx || active_ != ctx) {
        return;
    }
    pacer_->abort(ctx->gen);
    active_.reset();
    audio_cv_.notify_all();
    if (tool_wait_.ctx == ctx) {
        close_tool_wait_locked();
    }
    // half duplex only, so full-duplex speech that outlasts the answer becomes a turn
    if (!full_duplex_) {
        reset_vad_locked();
    }
}

void Session::discard_speculative_locked(bool cancel_asr) {
    // session.py:885-899, the ASR side only: Phase 4 (D1) removed the speculative cloud stream, so this
    // §2.4: holder only (not "open": close's cleanup runs it on a session whose send already failed)
    if (cancel_asr && gw_.asr_stream && gw_.slot.is_holder(this)) {
        gw_.asr_stream->cancel();
    }
}

void Session::reset_vad_locked() {
    // §4.6.4: a reset that drops an open segment also cancels its ASR segment (and its early pass)
    const bool had_segment = vad_.active();
    vad_.reset();
    if (had_segment) {
        discard_speculative_locked(true);
    }
}

bool Session::engine_ok_locked() const {
    return !closed_ && gw_.asr_stream && gw_.slot.is_holder(this);
}

bool Session::is_current_locked(const std::shared_ptr<ResponseCtx> & ctx) const {
    return !closed_ && ctx && active_ == ctx && ctx->gen == gen_;
}

void Session::submit_locked(const std::shared_ptr<ResponseCtx> & ctx, std::vector<std::string> & chunks) {
    // §2.4: only the slot holder submits.  The aliasing pointer keeps the ctx alive inside queued jobs.
    if (chunks.empty() || closed_ || !gw_.tts || !gw_.slot.is_holder(this)) {
        return;
    }
    if (spoken_[0].gen != ctx->gen) {
        spoken_[1] = std::move(spoken_[0]);
        spoken_[0] = SpokenAudio{};
        spoken_[0].gen = ctx->gen;
    }
    std::shared_ptr<const std::atomic<bool>> cancel(ctx, &ctx->cancel);
    for (std::string & c : chunks) {
        spoken_[0].text += c;
        gw_.tts->submit(pacer_, ctx->gen, cancel, voice_, std::move(c));
    }
}

Json Session::build_tool_messages_locked(const std::vector<ToolCall> & calls, const char * missing_text) const {
    // One tool message per call, in model order (session.py:1213-1229, 1466-1477): a declared call gets its
    // result or `missing_text`; an undeclared one gets kToolUnavailable (FIX #2)
    Json out = Json::array();
    for (const ToolCall & c : calls) {
        std::string content;
        if (tool_names_.count(c.name)) {
            auto it = pending_tools_.find(c.id);
            content = (it != pending_tools_.end() && it->second) ? *it->second : std::string(missing_text);
        } else {
            content = kToolUnavailable;
        }
        Json m = Json::object();
        m["role"] = "tool";
        m["tool_call_id"] = c.id;
        m["name"] = c.name;
        m["content"] = std::move(content);
        out.push_back(std::move(m));
    }
    return out;
}

void Session::close_tool_wait_locked() {
    tool_wait_ = ToolWait{};
    pending_tools_.clear();
}

std::optional<Session::Lookup> Session::waiting_lookup_locked(const ResponseCtx & ctx) const {
    Lookup l;
    for (const ToolCall & c : tool_wait_.calls) {
        const auto it = pending_tools_.find(c.id);
        if (it != pending_tools_.end() && lookup_tools_.count(c.name)) {
            l.calls.push_back(c);
            l.results[c.id] = it->second;
        }
    }
    if (l.calls.empty()) {
        return std::nullopt;
    }
    l.question = ctx.question;
    l.started = Clock::now();
    return l;
}

bool Session::told_locked(const ResponseCtx & ctx) const {
    const SpokenAudio & s = spoken_[0];
    return s.gen == ctx.gen && s.first_at && *s.last_at - *s.first_at >= kToldAfter;
}

void Session::keep_lookups_locked(ResponseCtx & ctx) {
    std::vector<Lookup> keep;
    if (!told_locked(ctx)) {
        keep = std::move(ctx.untold);
        ctx.untold.clear();
    }
    if (tool_wait_.ctx.get() == &ctx) {
        if (std::optional<Lookup> l = waiting_lookup_locked(ctx)) {
            keep.push_back(std::move(*l));
        }
    }
    for (Lookup & l : keep) {
        EB_LOGI(kTag, "keeping interrupted lookup response=%s calls=%zu done=%d", ctx.response_id.c_str(),
                l.calls.size(), l.done() ? 1 : 0);
        lookups_.push_back(std::move(l));
        if (lookups_.size() > kMaxLookups) {
            lookups_.pop_front();
        }
    }
}

std::vector<Session::Lookup> Session::take_lookups_locked() {
    std::vector<Lookup> out;
    for (auto it = lookups_.begin(); it != lookups_.end();) {
        if (it->done()) {
            out.push_back(std::move(*it));
            it = lookups_.erase(it);
        } else {
            out.push_back(*it);
            ++it;
        }
    }
    return out;
}

void Session::append_lookup_messages(const Lookup & lookup, Json & out) {
    out.push_back(assistant_entry(std::string(), lookup.calls));
    for (const ToolCall & c : lookup.calls) {
        const std::optional<std::string> & r = lookup.results.at(c.id);
        Json m = Json::object();
        m["role"] = "tool";
        m["tool_call_id"] = c.id;
        m["name"] = c.name;
        m["content"] = r ? "（用户刚才问「" + lookup.question + "」时查的，当时被打断，结果还没告诉用户）\n" + *r
                         : "（用户刚才问「" + lookup.question +
                               "」时查的，还在查，暂时没有结果。不要编造结果，也不要重复查询；用户问起就说还在查。）";
        out.push_back(std::move(m));
    }
}

void Session::append_lookup_log(const Lookup & lookup, std::string & tool_text) {
    for (const ToolCall & c : lookup.calls) {
        const std::optional<std::string> & r = lookup.results.at(c.id);
        if (r && !r->empty()) {
            tool_text += (tool_text.empty() ? "[" : "\n[") + c.name + "] " + *r;
        }
    }
}

std::string Session::lookup_filler(const std::vector<ToolCall> & calls, const std::string & phrase) const {
    // the preempt phrase already said so ("我帮你查查，")
    if (phrase.find("查") != std::string::npos || phrase.find("看") != std::string::npos) {
        return std::string();
    }
    for (const ToolCall & c : calls) {
        const auto it = lookup_tools_.find(c.name);
        if (it != lookup_tools_.end() && !it->second.empty() && tool_names_.count(c.name)) {
            return it->second;
        }
    }
    return std::string();
}

bool Session::heard_self_locked(const std::string & text, Clock::time_point start, Clock::time_point end) const {
    // Half-duplex clients send silence while an answer plays.  A stop phrase always counts as the user's.
    if (!full_duplex_ || is_stop_command(text)) {
        return false;
    }
    // An echo lies inside the playback, shifted by the device's loop delay.  A user who repeats the end of a
    // question as the answer ("……还是红烧牛肉面？" "红烧牛肉面") finishes later than that.
    auto inside = [&](const SpokenAudio & first, const SpokenAudio & last) {
        return first.first_at && last.last_at && start >= *first.first_at - kEchoLead &&
               end <= *last.last_at + kEchoLag;
    };
    const SpokenAudio & cur = spoken_[0];
    const SpokenAudio & prev = spoken_[1];
    return (inside(cur, cur) && is_self_echo(text, cur.text)) || (inside(prev, prev) && is_self_echo(text, prev.text)) ||
           // one segment may hold the end of one response and the start of the next (a tool follow-up)
           (inside(prev, cur) && is_self_echo(text, prev.text + cur.text));
}

std::string Session::asr_context() const {
    return session_context_ ? *session_context_ : gw_.settings.asr_context();
}

const std::vector<std::string> & Session::hotwords() const {
    return session_hotwords_ ? *session_hotwords_ : gw_.settings.asr_hotwords;
}

std::string Session::fault_text(const std::string & text) const {
    // §3.4 (test only): the text of every early and final ASR result, before the session's filters
    switch (gw_.settings.fault_inject) {
        case FaultInject::AsrEmpty:
            return std::string();
        case FaultInject::AsrEcho: {
            // the stub echoes the prompt it was sent (test_audio_asr.py:783-792)
            const std::string ctx = py_strip(asr_context());
            return ctx.empty() ? std::string() : ctx + "。";
        }
        default:
            return text;
    }
}

// =====================================================================================================
// Turn thread (session.py:1114-1441; plan §4.8, §4.9.6)
// =====================================================================================================

LlmItem Session::HopStream::next(std::optional<Clock::time_point> until) {
    LlmItem it = s->next(until);
    if (it.terminal()) {
        terminal = true;
    }
    return it;
}

void Session::HopStream::abort_if_running() {
    if (s && !terminal) {
        s->abort();
    }
}

void Session::turn_main(std::shared_ptr<ResponseCtx> cur, std::string transcript) {
    // session.py:1329-1441 (_run_deepseek_turn) plus the Phase 4 hop 0 (phase4_interfaces.md §6.2).  Blocks
    // only in Preempt::generate (without Session::mu, bounded by the deadline plus one llama call; polls
    // cur->cancel), LlmStream::next, Pacer::finish_hop and the tool wait, each woken by cancel_active.
    HopStream hs;
    PreemptRecord rec;  // F44: this thread's stack only; recorded once (F8), at the latest by the epilogue
    rec.gen = cur->gen;
    rec.t0 = cur->t_completed;
    TurnMemoryCapture mem_cap;
    bool mem_ingested = false;
    // A turn exception (A18): end=error, which only `phrases` counts; then failed/llm_error as before.
    // Wrapped, so nothing leaves the thread function from a catch handler either.
    auto turn_failed = [&](const char * what) {
        try {
            if (what) {
                EB_LOGE(kTag, "turn failed response=%s: %s", cur->response_id.c_str(), what);
            } else {
                EB_LOGE(kTag, "turn failed response=%s", cur->response_id.c_str());
            }
            std::lock_guard<std::mutex> lk(mu_);
            if (rec.response_id.empty()) {
                rec.response_id = cur->response_id;
            }
            if (!rec.recorded) {
                rec.end = PreemptEnd::Error;
                if (rec.have_stream && hs.s) {
                    rec.ls = hs.s->stats();
                }
            }
            record_preempt(&rec);
            if (is_current_locked(cur)) {
                pacer_->abort(cur->gen);
                send_terminal_locked(cur, response_done_event(cur->response_id, cur->gen, "failed", "llm_error"));
            }
        } catch (...) {
            EB_LOGE(kTag, "turn failure handling failed response=%s", cur->response_id.c_str());
        }
    };
    try {
        rec.response_id = cur->response_id;

        // Phase 1 MemKernel read path:
        // 1. Kick off recall(final_transcript) immediately (raw ASR text, no rewriting).
        // 2. If prefetch cache already hit (~0.2 ms), we have memory right away with no pause.
        // 3. On cache miss (or in-flight prefetch), pause MemKernel (~6-9 ms) so Preempt and
        //    TTS first chunk have uncontended GPU; resume as soon as TTS first audio starts.
        struct PauseGuard {
            MemoryEngine * mem = nullptr;
            std::atomic<bool> * audio_resume_flag = nullptr;
            bool paused = false;
            void pause_now(double & out_ms) {
                if (mem && !paused) {
                    out_ms = mem->pause();
                    paused = true;
                }
            }
            void arm_resume_on_audio() {
                if (audio_resume_flag && paused) {
                    audio_resume_flag->store(true, std::memory_order_release);
                }
            }
            void resume_now() {
                if (audio_resume_flag) {
                    audio_resume_flag->store(false, std::memory_order_release);
                }
                if (mem && paused) {
                    mem->resume();
                    paused = false;
                }
            }
            ~PauseGuard() { resume_now(); }
        };
        PauseGuard pause_guard{gw_.memory.get(), &resume_mem_on_audio_, false};
        std::shared_ptr<RecallTask> recall_task;
        MemoryRecallOut mem_out;
        bool have_recall = false;
        bool paused_for_backlog_only = false;
        if (gw_.memory && gw_.memory->ready()) {
            recall_task = gw_.memory->start_recall(transcript, true);
            if (recall_task) {
                if (recall_task->wait_for(std::chrono::milliseconds(2))) {
                    mem_out = recall_task->result();
                    have_recall = true;
                    // Even on a recall cache hit, shield Preempt + TTS first chunk from GPU contention
                    // if MemKernel's background write worker has queued extraction/embedding jobs.
                    if (gw_.memory->pending_queue() > 0) {
                        pause_guard.pause_now(rec.mk_pause_ms);
                        rec.mk_paused = pause_guard.paused;
                        paused_for_backlog_only = pause_guard.paused;
                    }
                } else {
                    pause_guard.pause_now(rec.mk_pause_ms);
                    rec.mk_paused = pause_guard.paused;
                }
            }
        }

        // Snapshot MemKernel's zero-blind-spot live window once for this turn (< 0.01 ms, in-memory).
        // Feeds both Preempt's prev_assistant context and the stable-prefix LLM message list.
        const std::vector<MemoryRecentTurn> recent_turns =
            (gw_.memory && gw_.memory->ready()) ? gw_.memory->recent_turns() : std::vector<MemoryRecentTurn>{};

        // Lookups the user interrupted earlier: finished ones are used up by this turn (its memory keeps them),
        // running ones are only mentioned.
        Json lookup_msgs = Json::array();
        {
            std::lock_guard<std::mutex> lk(mu_);
            if (is_current_locked(cur)) {
                for (const Lookup & l : take_lookups_locked()) {
                    append_lookup_messages(l, lookup_msgs);
                    append_lookup_log(l, mem_cap.tool_text);
                    if (l.done()) {
                        cur->untold.push_back(l);
                    }
                }
            }
        }

        std::string phrase;
        if (gw_.preempt) {
            // Hop 0's phrase, without Session::mu (F24).  The deadline counts from t_completed (F36).
            // Feed only the user's latest utterance (no prev_assistant injection) so the small local
            // preempt model never gets attention-hijacked into repeating the previous turn's opening.
            rec.enabled = true;
            PreemptContext pctx;
            {
                std::lock_guard<std::mutex> lk(mu_);
                pctx.system_prompt = preempt_system_prompt_;
                pctx.persona = preempt_persona_;
                pctx.recent_phrases = recent_preempt_phrases_;
            }
            try {
                rec.r = gw_.preempt->generate(transcript, &cur->cancel,
                                              cur->t_completed + std::chrono::milliseconds(kPreemptDeadlineMs), pctx);
                if (rec.r.ok()) {
                    rec.validated = true;
                    // test #21 only (F51): FAULT_INJECT=preempt_reject hands the validator an empty raw text (-> S1)
                    const std::string raw =
                        gw_.settings.fault_inject == FaultInject::PreemptReject ? std::string() : rec.r.text;
                    phrase = preempt_phrase(raw, &rec.why);
                    if (!phrase.empty()) {
                        std::string guard_why;
                        if (!preempt_phrase_guard(phrase, transcript, &guard_why)) {
                            phrase.clear();
                            rec.why = std::move(guard_why);
                        }
                    }
                }
            } catch (const std::exception & e) {
                rec.caught = true;  // F25: generate never throws by contract; outcome error, P = ""
                phrase.clear();
                EB_LOGE(kTag, "preempt generate threw response=%s: %s", cur->response_id.c_str(), e.what());
            } catch (...) {
                rec.caught = true;
                phrase.clear();
                EB_LOGE(kTag, "preempt generate threw response=%s", cur->response_id.c_str());
            }
            rec.phrase = phrase;
            if (!phrase.empty()) {
                std::lock_guard<std::mutex> lk(mu_);
                recent_preempt_phrases_.push_back(phrase);
                if (recent_preempt_phrases_.size() > 2) {
                    recent_preempt_phrases_.erase(recent_preempt_phrases_.begin());
                }
            }
        }

        // If we have a preempt phrase P and MemKernel recall is still pending (paused), start P's
        // TTS playback immediately BEFORE waiting for recall so first-audio latency is unaffected,
        // then resume MemKernel as soon as TTS first chunk emits output_audio.started.
        bool phrase_started = false;
        bool turn_aborted = false;
        if (!phrase.empty() && recall_task && !have_recall) {
            rec.t_hop = Clock::now();
            {
                std::lock_guard<std::mutex> lk(mu_);
                if (!is_current_locked(cur)) {
                    turn_aborted = true;
                } else {
                    pacer_->begin_hop(cur->gen);
                    Json d = response_event("response.output_text.delta", cur->response_id, cur->gen);
                    d["delta"] = phrase;
                    if (!send_locked(std::move(d), cur.get(), false)) {
                        turn_aborted = true;
                    } else {
                        std::vector<std::string> one{phrase};
                        submit_locked(cur, one);
                        rec.phrase_sent = true;
                        phrase_started = true;
                    }
                }
            }
            if (!turn_aborted && pause_guard.paused) {
                const Clock::time_point wait_deadline = Clock::now() + std::chrono::milliseconds(400);
                std::unique_lock<std::mutex> lk(mu_);
                while (Clock::now() < wait_deadline) {
                    if (audio_started_gen_ >= cur->gen || cur->cancel.load() || !is_current_locked(cur) ||
                        pacer_->tts_failed(cur->gen)) {
                        break;
                    }
                    audio_cv_.wait_for(lk, std::chrono::milliseconds(10));
                }
            }
        }

        // Resume MemKernel now if we paused for a recall miss (either TTS first chunk already started,
        // or there is no preempt phrase).  If we paused solely for background write-queue backlog on a
        // cache hit, keep MemKernel paused until output_audio.started fires (via arm_resume_on_audio),
        // without delaying start_hop_chat().
        if (paused_for_backlog_only) {
            pause_guard.arm_resume_on_audio();
        } else {
            pause_guard.resume_now();
        }

        if (!turn_aborted) {
            // Wait for recall completion (bounded to avoid dead air if MemKernel ever stalls, and
            // polling cur->cancel so barge-in stays sub-millisecond).
            if (recall_task && !have_recall) {
                const Clock::time_point recall_deadline = Clock::now() + std::chrono::milliseconds(450);
                while (!cur->cancel.load() && Clock::now() < recall_deadline) {
                    if (recall_task->wait_for(std::chrono::milliseconds(5))) {
                        mem_out = recall_task->result();
                        have_recall = true;
                        break;
                    }
                }
                if (!have_recall && !cur->cancel.load()) {
                    EB_LOGW(kTag, "memkernel recall timed out after 450 ms response=%s; continuing without memory",
                            cur->response_id.c_str());
                }
            }
            if (have_recall && mem_out.ok) {
                rec.mk_recall_ms = mem_out.elapsed_ms;
                rec.mk_cache_hit = mem_out.cache_hit;
                rec.mk_hits = mem_out.n_hits;
            }

            const std::string turn_profile = (have_recall && mem_out.ok) ? mem_out.profile_block : std::string();
            const std::string turn_recalled = (have_recall && mem_out.ok) ? mem_out.recalled_block : std::string();
            Json turn_hops = Json::array();

            for (int hop = 0; hop < kMaxHops; ++hop) {
                const bool tools_allowed = hop < kMaxHops - 1;
                const std::string & p = hop == 0 ? phrase : kNoPhrase;  // F3: the phrase and its note on hop 0 only
                hs = HopStream{
                    start_hop_chat(cur, hop, tools_allowed, transcript, recent_turns, turn_hops, p, turn_profile,
                                   turn_recalled, lookup_msgs),
                    false};
                if (!hs.s) {
                    if (hop == 0 && phrase_started) {
                        HopStats st;
                        pacer_->abort(cur->gen, &st);
                        mem_cap.spoken_assistant += extract_spoken_on_abort(std::vector<std::string>{phrase}, st);
                    }
                    break;  // cancelled (also during generate: F31), or the session is ending: no request, no event
                }
                if (hop == 0) {
                    rec.t_post = Clock::now();
                    rec.have_stream = true;
                }
                if (run_hop(cur, hs, tools_allowed, p, hop == 0 ? &rec : nullptr, hop == 0 && phrase_started, &mem_cap,
                            &turn_hops) != HopEnd::Next) {
                    break;
                }
            }
        } else if (phrase_started) {
            HopStats st;
            pacer_->abort(cur->gen, &st);
            mem_cap.spoken_assistant += extract_spoken_on_abort(std::vector<std::string>{phrase}, st);
        }
    } catch (const std::exception & e) {
        turn_failed(e.what());
    } catch (...) {
        turn_failed(nullptr);
    }
    // F3 (PHASE9 §4.8): the epilogue cannot terminate the process
    try {
        std::lock_guard<std::mutex> lk(mu_);
        try {
            hs.abort_if_running();
            cur->llm.reset();
            finish_response_locked(cur);
        } catch (...) {
            EB_LOGE(kTag, "turn epilogue cleanup failed response=%s", cur->response_id.c_str());
        }
        // the backstop (F8): a cancel or an early stop records here, with end=canceled.  hs is still hop 0's
        // stream when nothing recorded yet (a later hop starts only after hop 0 recorded tool_calls), so a
        // cancel records attempts, http and stalled too
        if (!rec.recorded && rec.have_stream && hs.s) {
            rec.ls = hs.s->stats();
        }
        if (rec.response_id.empty()) {
            rec.response_id = cur->response_id;
        }
        record_preempt(&rec);
    } catch (...) {
        EB_LOGE(kTag, "turn epilogue failed response=%s", cur->response_id.c_str());
    }
    // Phase 2 MemKernel write path: non-blocking enqueue (~2 us) once per voice turn (including
    // interrupted/barge-in turns, recording only the actually spoken assistant text + tool results).
    if (!mem_ingested && gw_.memory && gw_.memory->ready() && !transcript.empty()) {
        mem_ingested = true;
        try {
            gw_.memory->ingest_turn(transcript, mem_cap.spoken_assistant, mem_cap.tool_text);
        } catch (...) {
            EB_LOGW(kTag, "memkernel ingest_turn threw response=%s", cur->response_id.c_str());
        }
    }
}

std::shared_ptr<LlmStream> Session::start_hop_chat(const std::shared_ptr<ResponseCtx> & cur, int hop, bool tools_allowed,
                                                   const std::string & transcript,
                                                   const std::vector<MemoryRecentTurn> & recent_turns,
                                                   const Json & turn_hops, const std::string & phrase,
                                                   const std::string & mem_profile, const std::string & mem_recalled,
                                                   const Json & lookup_msgs) {
    std::string sys_prompt;
    {
        std::lock_guard<std::mutex> lk(mu_);
        if (!is_current_locked(cur)) {
            return nullptr;  // I1/I2: a cancel or supersede during generate sends no request (F31)
        }
        sys_prompt = system_prompt_;
    }
    // Stable-prefix MemKernel-native prompt assembly (no local Session::history_):
    //   1. system (instructions verbatim + voice rules + optional profile_block)
    //   2. MemKernel live window turns (U/A/T separated; tool output wrapped in <tool_response>)
    //   3. current user message (optional recalled_block reference + transcript + hop-0 continuation note)
    //   4. per-turn transient multi-hop tool messages (turn_hops, empty on hop 0)
    Json messages = Json::array();
    messages.push_back(role_message("system", MemoryEngine::format_system_with_profile(sys_prompt, mem_profile)));
    for (const MemoryRecentTurn & rt : recent_turns) {
        std::string u_txt = MemoryEngine::format_recent_turn_user(rt.user, rt.tool);
        if (!u_txt.empty()) {
            messages.push_back(role_message("user", std::move(u_txt)));
        }
        if (!rt.assistant.empty()) {
            messages.push_back(role_message("assistant", rt.assistant));
        }
    }
    for (const Json & m : lookup_msgs) {
        messages.push_back(m);
    }
    std::string cur_user = MemoryEngine::format_user_with_recalled(transcript, mem_recalled);
    bool note = false;
    if (!phrase.empty()) {
        cur_user += continuation_note(phrase);
        note = true;
    }
    messages.push_back(role_message("user", std::move(cur_user)));
    if (turn_hops.is_array()) {
        for (const Json & h : turn_hops) {
            messages.push_back(h);
        }
    }
    // Serialized without Session::mu; tools_openai_ is immutable after session.create
    std::string body = chat_body(gw_.settings, messages, tools_openai_, tools_allowed ? "auto" : "none");
    const size_t body_bytes = body.size();
    std::lock_guard<std::mutex> lk(mu_);
    if (!is_current_locked(cur)) {
        return nullptr;
    }
    std::shared_ptr<LlmStream> s = streams_.start_chat(llm_, std::move(body), shared_from_this());
    cur->llm = s;  // null after streams_.close(): the session is ending
    if (s) {
        // F43: one site for the counter and the `hop chat` line (A8)
        gw_.counters.llm_streams.fetch_add(1, std::memory_order_relaxed);
        EB_LOGI(kTag, "hop chat response=%s hop=%d note=%d body_bytes=%zu", cur->response_id.c_str(), hop,
                note ? 1 : 0, body_bytes);
    }
    return s;
}

Session::HopEnd Session::run_hop(std::shared_ptr<ResponseCtx> & cur, HopStream & hs, bool tools_allowed,
                                 const std::string & phrase, PreemptRecord * rec, bool phrase_started,
                                 TurnMemoryCapture * mem_cap, Json * turn_hops) {
    // One hop of session.py:1341-1392 through _stream_speech (:1242-1302), plus the Phase 4 phrase on hop 0
    // (phase4_interfaces.md §6.4).  With phrase == "" (hops >= 1, PREEMPT=0, no accepted phrase) the dedup
    // passes everything through, so the hop is exactly the Phase 3 hop (F2).
    std::string full;
    std::vector<std::string> submitted_chunks;
    std::vector<ToolCall> calls;
    TtsChunker chunker;  // per hop, so first_chunk restarts (§4.9.1); P bypasses it (F5)
    PhraseDedup dd(phrase);
    bool cap_recorded = false;
    auto record_aborted_spoken = [&] {
        if (!mem_cap || cap_recorded) {
            return;
        }
        cap_recorded = true;
        HopStats st;
        pacer_->abort(cur->gen, &st);
        const std::string spoken = extract_spoken_on_abort(submitted_chunks, st);
        if (!spoken.empty()) {
            mem_cap->spoken_assistant += spoken;
        }
    };
    // The conversation history must show that a call has no result, or the model later claims one ("查到了").
    auto log_unfinished = [&] {
        if (mem_cap) {
            for (const ToolCall & c : calls) {
                mem_cap->tool_text += (mem_cap->tool_text.empty() ? "[" : "\n[") + c.name + "] （被打断，还没有结果）";
            }
        }
    };
    // The record keeps the dedup's last state on every way out of this hop (a cancel included); the terminal
    // sites below copy it themselves before they record.
    struct DedupCopy {
        const PhraseDedup & src;
        PreemptRecord * out;
        ~DedupCopy() {
            if (out && !out->recorded) {
                out->dedup = src.outcome();
                out->miss_lcp = src.miss_lcp();
                out->miss_contains = src.miss_contains();
            }
        }
    } dedup_copy{dd, rec};
    auto copy_dedup = [&dd, rec] {
        rec->dedup = dd.outcome();
        rec->miss_lcp = dd.miss_lcp();
        rec->miss_contains = dd.miss_contains();
    };
    const auto t0 = Clock::now();
    if (phrase_started) {
        // turn_main already called begin_hop, emitted P's text delta, and submitted P to TTS before
        // waiting on MemKernel recall; seed `full` with P and proceed directly to consuming hs.
        full = phrase;
        if (!phrase.empty()) {
            submitted_chunks.push_back(phrase);
        }
    } else {
        if (rec) {
            rec->t_hop = t0;  // F16: just before begin_hop
        }
        // F4 / §6.6 rule 2: begin_hop, P's delta and P's submit share this Session::mu section after
        // is_current_locked (the generation fence: no P after response.canceled, F30)
        std::lock_guard<std::mutex> lk(mu_);
        if (!is_current_locked(cur)) {
            return HopEnd::Stop;
        }
        pacer_->begin_hop(cur->gen);
        if (!phrase.empty()) {
            // TEXT_DELTA before AUDIO_STARTED (test_response.py:385)
            Json d = response_event("response.output_text.delta", cur->response_id, cur->gen);
            d["delta"] = phrase;
            if (!send_locked(std::move(d), cur.get(), false)) {
                return HopEnd::Stop;
            }
            submitted_chunks.push_back(phrase);
            std::vector<std::string> one{phrase};  // its own TTS chunk, not via the chunker (F5)
            submit_locked(cur, one);
            full = phrase;  // D3: text.done = history = P + released cloud text (F7)
            if (rec) {
                rec->phrase_sent = true;
            }
        }
    }
    for (;;) {
        LlmItem it = hs.next(Clock::now() + kTtsFailurePoll);
        if (it.type == LlmItem::Type::Timeout) {
            // review P3: the pacer stopped the audio at the failed clause; the turn must not wait for the
            // LLM's next item (a pause, tool-call arguments, a stall up to LLM_TOTAL_TIMEOUT_S) to see it
            std::unique_lock<std::mutex> lk(mu_);
            if (!is_current_locked(cur)) {
                lk.unlock();
                record_aborted_spoken();
                return HopEnd::Stop;
            }
            if (pacer_->tts_failed(cur->gen)) {
                lk.unlock();
                cap_recorded = true;
                tts_failure(cur, hs, std::move(full), {}, tools_allowed, &dd, rec, &submitted_chunks, mem_cap);
                return HopEnd::Stop;
            }
            continue;
        }
        if (it.type == LlmItem::Type::Text) {
            std::unique_lock<std::mutex> lk(mu_);
            if (!is_current_locked(cur)) {
                lk.unlock();
                record_aborted_spoken();
                return HopEnd::Stop;
            }
            if (rec && !rec->t_cloud_first) {
                rec->t_cloud_first = Clock::now();
            }
            // F6: held text is never sent, submitted or added to `full`; a release is raw bytes, verbatim
            const std::string rel = dd.push(it.text);
            if (!rel.empty() && rec && !rec->t_release) {
                rec->t_release = Clock::now();
            }
            full += rel;
            if (pacer_->tts_failed(cur->gen)) {
                lk.unlock();
                cap_recorded = true;
                tts_failure(cur, hs, std::move(full), {}, tools_allowed, &dd, rec, &submitted_chunks, mem_cap);
                return HopEnd::Stop;
            }
            if (rel.empty()) {
                continue;  // held or skipped: no delta, no chunker
            }
            // deltas go out as they are released (§0 Speech out), verbatim (test_response.py:409-424)
            Json d = response_event("response.output_text.delta", cur->response_id, cur->gen);
            d["delta"] = rel;
            if (!send_locked(std::move(d), cur.get(), false)) {
                lk.unlock();
                record_aborted_spoken();
                return HopEnd::Stop;
            }
            std::vector<std::string> chunks = chunker.push(rel);
            if (!chunks.empty() && rec && !rec->t_submit) {
                rec->t_submit = Clock::now();  // the first continuation chunk (P's submit excluded)
            }
            for (const std::string & c : chunks) {
                submitted_chunks.push_back(c);
            }
            submit_locked(cur, chunks);
            continue;
        }
        if (it.type == LlmItem::Type::Failed) {
            std::unique_lock<std::mutex> lk(mu_);
            if (!is_current_locked(cur)) {
                lk.unlock();
                record_aborted_spoken();
                return HopEnd::Stop;
            }
            dd.fail();  // A5: Failed only while holding
            if (pacer_->tts_failed(cur->gen)) {
                // review P2: a clause failed in TTS before the LLM failed.  Python raises TtsUnavailableError
                // at that clause (session.py:1263) and its drain swallows the LLM error (:1324-1326), so the
                // turn ends as a TTS failure: text.done, history, failed/tts_unavailable.  hs is terminal,
                // so tts_failure does not drain.
                lk.unlock();
                cap_recorded = true;
                tts_failure(cur, hs, std::move(full), {}, tools_allowed, &dd, rec, &submitted_chunks, mem_cap);
                return HopEnd::Stop;
            }
            // §4.8.11 (session.py:1428-1436): queued audio cut with no audio.done (KEEP bug 57), no text.done.
            // Phase 4 (D1): the speculative "produced nothing" retry is gone; hop 0 has the stream's own
            // retries only (≤ 3 attempts, F1).
            EB_LOGW(kTag, "llm failed response=%s error=%s", cur->response_id.c_str(), it.error.c_str());
            HopStats st;
            pacer_->abort(cur->gen, &st);  // F32: the fail-class tail is measured from these stats
            if (mem_cap && !cap_recorded) {
                cap_recorded = true;
                const std::string spoken = extract_spoken_on_abort(submitted_chunks, st);
                if (!spoken.empty()) {
                    mem_cap->spoken_assistant += spoken;
                }
            }
            if (rec) {
                rec->t_failed = Clock::now();
                rec->st = std::move(st);
                rec->have_stats = true;
                rec->ls = hs.s->stats();
                copy_dedup();
                rec->end = PreemptEnd::Failed;
                record_preempt(rec);  // F8: right before the hop-0 terminal event
            }
            send_terminal_locked(cur, response_done_event(cur->response_id, cur->gen, "failed", "llm_error"));
            return HopEnd::Stop;
        }
        if (it.type == LlmItem::Type::ToolCalls && tools_allowed) {
            calls = std::move(it.calls);
        }
        dd.finish();  // A4: never releases; Holding -> short_drop or no_text
        break;  // End, or ToolCalls (ignored on the last hop: not relayed, not in history, §4.8.6)
    }
    {
        std::unique_lock<std::mutex> lk(mu_);
        if (!is_current_locked(cur)) {
            lk.unlock();
            record_aborted_spoken();
            return HopEnd::Stop;
        }
        if (pacer_->tts_failed(cur->gen)) {
            lk.unlock();
            cap_recorded = true;
            tts_failure(cur, hs, std::move(full), std::move(calls), tools_allowed, &dd, rec, &submitted_chunks, mem_cap);
            return HopEnd::Stop;
        }
        // The model looks something up without a word: say so for it.  Only here, so "我查一下" is never said
        // without a lookup behind it.
        if (rec && !calls.empty() && py_strip(full) == phrase) {
            const std::string filler = lookup_filler(calls, phrase);
            if (!filler.empty()) {
                full = phrase + filler;
                Json d = response_event("response.output_text.delta", cur->response_id, cur->gen);
                d["delta"] = filler;
                if (!send_locked(std::move(d), cur.get(), false)) {
                    lk.unlock();
                    record_aborted_spoken();
                    return HopEnd::Stop;
                }
                std::vector<std::string> chunks = chunker.push(filler);
                for (const std::string & c : chunks) {
                    submitted_chunks.push_back(c);
                }
                if (!chunks.empty() && !rec->t_submit) {
                    rec->t_submit = Clock::now();
                }
                submit_locked(cur, chunks);
            }
        }
        std::vector<std::string> tail = chunker.flush();  // split_for_tts on the rest (session.py:1272-1274)
        if (!tail.empty() && rec && !rec->t_submit) {
            rec->t_submit = Clock::now();
        }
        for (const std::string & c : tail) {
            submitted_chunks.push_back(c);
        }
        submit_locked(cur, tail);
    }
    HopStats st;
    const HopResult hr = pacer_->finish_hop(cur->gen, &st);
    if (rec) {
        rec->st = st;
        rec->have_stats = true;
        rec->ls = hs.s->stats();
        copy_dedup();
    }
    // §9.2: the Phase 3 text up to calls=, then the Phase 4 fields (never insert one before calls=)
    EB_LOGI(kTag, "hop done response=%s result=%d frames=%d underruns=%d first_frame_ms=%.1f hop_ms=%.1f chars=%zu "
            "calls=%zu stall_max_ms=%.1f dead_air=%zu capped=%s chunk_frames=%s lead_trim_ms=%.0f",
            cur->response_id.c_str(), (int) hr, st.frames, st.underruns, st.first_frame_ms, ms_since(t0),
            cp_len(full), calls.size(), st.stall_max_ms, st.holes.size(), int_list(st.capped).c_str(),
            int_list(st.chunk_frames).c_str(), st.lead_trim_ms);
    if (hr == HopResult::TtsFailed) {
        cap_recorded = true;
        tts_failure(cur, hs, std::move(full), std::move(calls), tools_allowed, &dd, rec, &submitted_chunks, mem_cap);
        return HopEnd::Stop;
    }
    if (hr != HopResult::Done) {
        if (mem_cap && !cap_recorded) {
            cap_recorded = true;
            const std::string spoken = extract_spoken_on_abort(submitted_chunks, st);
            if (!spoken.empty()) {
                mem_cap->spoken_assistant += spoken;
            }
        }
        log_unfinished();
        return HopEnd::Stop;  // Aborted (a cancel) or SendFailed (stale or closed): nothing more for this id
    }
    if (mem_cap && !cap_recorded) {
        cap_recorded = true;
        if (!full.empty()) {
            mem_cap->spoken_assistant += full;
        }
    }
    std::unique_lock<std::mutex> lk(mu_);
    if (!is_current_locked(cur)) {
        return HopEnd::Stop;
    }
    if (!full.empty()) {
        Json td = response_event("response.output_text.done", cur->response_id, cur->gen);
        td["text"] = full;
        if (!send_locked(std::move(td), cur.get(), false)) {
            return HopEnd::Stop;
        }
    }
    if (!calls.empty()) {
        // Single-turn transient tool-call/tool-result messages for hop+1 (discarded when turn ends).
        Json tool_msgs = Json::array();
        const ToolRound r = tool_round_locked(lk, cur, calls, &tool_msgs, mem_cap ? &mem_cap->tool_text : nullptr);
        if (r != ToolRound::Answered && r != ToolRound::NoneUsable) {
            log_unfinished();
            return HopEnd::Stop;  // the turn's backstop records end=canceled
        }
        if (turn_hops) {
            turn_hops->push_back(assistant_entry(full, calls));
            for (Json & tm : tool_msgs) {
                turn_hops->push_back(std::move(tm));
            }
        }
        if (rec) {
            rec->end = PreemptEnd::ToolCalls;
            record_preempt(rec);
        }
        send_terminal_locked(cur, response_done_event(cur->response_id, cur->gen, "tool_calls"));
        std::shared_ptr<ResponseCtx> next = next_hop_locked(cur);
        if (!next) {
            return HopEnd::Stop;
        }
        cur = std::move(next);
        return HopEnd::Next;
    }
    // session.py:1386-1391: whitespace-only text counts as text.  D3 (§6.6 rule 6): nothing released after a
    // spoken P still ends completed with text.done = P; empty needs P = "".
    if (!full.empty()) {
        if (rec) {
            rec->end = PreemptEnd::Completed;
            record_preempt(rec);
        }
        send_terminal_locked(cur, response_done_event(cur->response_id, cur->gen, "completed"));
    } else {
        if (rec) {
            rec->end = PreemptEnd::Empty;
            record_preempt(rec);
        }
        send_terminal_locked(cur, response_done_event(cur->response_id, cur->gen, "empty"));
    }
    return HopEnd::Stop;
}

void Session::tts_failure(const std::shared_ptr<ResponseCtx> & cur, HopStream & hs, std::string full,
                          std::vector<ToolCall> calls, bool tools_allowed, PhraseDedup * dd, PreemptRecord * rec,
                          const std::vector<std::string> * submitted_chunks, TurnMemoryCapture * mem_cap) {
    // §4.8.12: session.py:1279-1302 (stop the audio first), :1304-1327 (drain), :1395-1427 (history, tools).
    // Phase 4 (phase4_interfaces.md §6.5): the drain goes through hop 0's dedup, so history holds what the
    // dedup would have released; the hop's stats come from abort(gen, &st) (F32).
    HopStats abort_st;
    {
        std::lock_guard<std::mutex> lk(mu_);
        pacer_->abort(cur->gen, &abort_st);
        if (rec) {
            rec->st = abort_st;
            rec->have_stats = true;
        }
    }
    EB_LOGW(kTag, "tts unavailable response=%s", cur->response_id.c_str());
    const double drain_s = gw_.settings.tts_failure_drain_s;
    if (hs.s && !hs.terminal && drain_s > 0) {
        // the text and calls still queued behind the failed clause, without emitting them
        const Clock::time_point until = Clock::now() + seconds_to_duration(drain_s);
        for (;;) {
            LlmItem it = hs.next(until);
            if (it.type == LlmItem::Type::Text) {
                full += dd ? dd->push(it.text) : it.text;
                continue;
            }
            if (it.type == LlmItem::Type::ToolCalls) {
                calls = std::move(it.calls);
                if (dd) {
                    dd->finish();
                }
            } else if (it.type == LlmItem::Type::End) {
                if (dd) {
                    dd->finish();
                }
            } else if (it.type == LlmItem::Type::Failed) {
                if (dd) {
                    dd->fail();
                }
            } else if (it.type == LlmItem::Type::Timeout) {
                EB_LOGI(kTag, "tts failure drain timeout response=%s", cur->response_id.c_str());
            }
            break;
        }
    }
    hs.abort_if_running();
    std::unique_lock<std::mutex> lk(mu_);
    if (cur->cancel.load()) {
        // review P1/F1 (§4.8.10 "interrupted replies never written"): a cancel during the drain (client,
        // tap, barge-in, new turn, close) cancels Python's task, and _drain_source re-raises
        // CancelledError (session.py:1322-1323, 1393) before the handler that writes history (:1395-1422)
        // runs: no text.done, no assistant entry, no tool placeholders.  cancel_active_locked, the only
        // setter of the flag, already sent response.canceled.  A ctx that is only no longer current (a
        // failed send closed the session, no cancel) still runs Python's handler below.  Phase 4: the
        // record's end stays canceled; the turn's backstop records it.
        // CHG: the memory gets what was spoken, as for any interrupted reply.
        EB_LOGI(kTag, "tts failure of a canceled response=%s", cur->response_id.c_str());
        if (mem_cap && submitted_chunks) {
            mem_cap->spoken_assistant += extract_spoken_on_abort(*submitted_chunks, abort_st);
        }
        return;
    }
    if (mem_cap) {
        mem_cap->spoken_assistant += full;  // the client shows the whole text (text.done), so it counts as said
    }
    if (!full.empty()) {
        Json td = response_event("response.output_text.done", cur->response_id, cur->gen);
        td["text"] = full;
        send_locked(std::move(td), cur.get(), false);
    }
    if (!tools_allowed) {
        calls.clear();
    }
    if (!calls.empty() && is_current_locked(cur)) {
        const ToolRound r = tool_round_locked(lk, cur, calls, nullptr, mem_cap ? &mem_cap->tool_text : nullptr);
        if (r == ToolRound::Cancelled || r == ToolRound::TimedOut) {
            // review TF-1: response.canceled was already sent; keep rec->end as Canceled for the backstop
            return;
        }
    }
    if (rec) {
        // F21: the dedup fields show the state after the drain; tts_failed counts in `phrases` only.
        // Recorded whether or not the terminal below is then sent.
        rec->end = PreemptEnd::TtsFailed;
        if (dd) {
            rec->dedup = dd->outcome();
            rec->miss_lcp = dd->miss_lcp();
            rec->miss_contains = dd->miss_contains();
        }
        if (rec->have_stream && hs.s) {
            rec->ls = hs.s->stats();
        }
        record_preempt(rec);
    }
    if (is_current_locked(cur)) {
        send_terminal_locked(cur, response_done_event(cur->response_id, cur->gen, "failed", "tts_unavailable"));
    }
}

Session::ToolRound Session::tool_round_locked(std::unique_lock<std::mutex> & lk, const std::shared_ptr<ResponseCtx> & cur,
                                              const std::vector<ToolCall> & calls, Json * tool_msgs_out,
                                              std::string * tool_log_out) {
    // session.py:1184-1229 (_run_tools) and :1479-1496 (_finish_tool_calls); plan §4.8.6-9.
    std::vector<const ToolCall *> usable;
    std::string dropped;
    for (const ToolCall & c : calls) {
        if (tool_names_.count(c.name)) {
            usable.push_back(&c);
        } else {
            dropped += (dropped.empty() ? "" : ",") + c.name;
        }
    }
    if (!dropped.empty()) {
        EB_LOGI(kTag, "dropping unavailable tools: %s", dropped.c_str());
    }
    if (usable.empty()) {
        if (tool_msgs_out) {
            *tool_msgs_out = build_tool_messages_locked(calls, kToolUnfinished);
        }
        return ToolRound::NoneUsable;
    }
    tool_wait_.ctx = cur;
    tool_wait_.calls = calls;
    pending_tools_.clear();
    Json items = Json::array();
    for (const ToolCall * c : usable) {
        pending_tools_[c->id] = std::nullopt;
        Json i = Json::object();  // protocol.py:236-244
        i["call_id"] = c->id;
        i["name"] = c->name;
        i["arguments"] = c->arguments;
        items.push_back(std::move(i));
    }
    Json fc = response_event("response.function_call_arguments.done", cur->response_id, cur->gen);
    fc["items"] = std::move(items);
    if (!send_locked(std::move(fc), cur.get(), false)) {
        close_tool_wait_locked();
        return ToolRound::SendFailed;
    }
    auto answered = [this] {
        for (const auto & kv : pending_tools_) {
            if (!kv.second) {
                return false;
            }
        }
        return true;
    };
    const Clock::time_point deadline = Clock::now() + seconds_to_duration(gw_.settings.tool_timeout_s);
    for (;;) {
        if (tool_wait_.ctx != cur) {
            return ToolRound::Cancelled;
        }
        if (answered()) {
            break;
        }
        if (!is_current_locked(cur)) {
            close_tool_wait_locked();
            return ToolRound::Cancelled;
        }
        if (tool_cv_.wait_until(lk, deadline) == std::cv_status::timeout) {
            if (tool_wait_.ctx != cur) {
                return ToolRound::Cancelled;
            }
            if (answered()) {
                break;
            }
            EB_LOGW(kTag, "tool timeout response=%s calls=%zu", cur->response_id.c_str(), usable.size());
            close_tool_wait_locked();
            if (is_current_locked(cur)) {
                ++gen_;
                cur->terminated = true;
                send_locked(response_event("response.canceled", cur->response_id, cur->gen), nullptr, true);
            }
            return ToolRound::TimedOut;
        }
    }
    for (const ToolCall * c : usable) {
        const auto it = pending_tools_.find(c->id);
        EB_LOGI(kTag, "tool result call=%s name=%s chars=%zu", c->id.c_str(), c->name.c_str(),
                it != pending_tools_.end() && it->second ? cp_len(*it->second) : (size_t) 0);
        if (tool_log_out && it != pending_tools_.end() && it->second && !it->second->empty()) {
            if (!tool_log_out->empty()) {
                *tool_log_out += "\n";
            }
            *tool_log_out += "[" + c->name + "] " + *it->second;
        }
    }
    if (tool_msgs_out) {
        *tool_msgs_out = build_tool_messages_locked(calls, kToolUnfinished);
    }
    cur->answered = waiting_lookup_locked(*cur);
    close_tool_wait_locked();
    return ToolRound::Answered;
}

std::shared_ptr<Session::ResponseCtx> Session::next_hop_locked(const std::shared_ptr<ResponseCtx> & cur) {
    // §4.10.5: Py's _begin_response as called at session.py:1383, minus what Py got from task cancellation:
    // a hop whose response is no longer current ends the turn.  No cancel, no join, no reap.
    if (!is_current_locked(cur)) {
        return nullptr;
    }
    cur->llm.reset();
    std::vector<Lookup> untold;
    if (!told_locked(*cur)) {
        untold = std::move(cur->untold);
    }
    if (cur->answered) {
        untold.push_back(std::move(*cur->answered));
    }
    std::shared_ptr<ResponseCtx> next = new_response_locked();
    next->question = cur->question;
    next->untold = std::move(untold);
    return next;
}

void Session::announce_main(std::shared_ptr<ResponseCtx> cur, Lookup lookup) {
    HopStream hs;
    TurnMemoryCapture mem_cap;
    auto failed = [&](const char * what) {
        try {
            EB_LOGE(kTag, "announce failed response=%s: %s", cur->response_id.c_str(), what);
            std::lock_guard<std::mutex> lk(mu_);
            pacer_->abort(cur->gen);
            send_terminal_locked(cur, response_done_event(cur->response_id, cur->gen, "failed", "llm_error"));
        } catch (...) {
        }
    };
    try {
        const std::vector<MemoryRecentTurn> recent_turns =
            (gw_.memory && gw_.memory->ready()) ? gw_.memory->recent_turns() : std::vector<MemoryRecentTurn>{};
        Json lookup_msgs = Json::array();
        append_lookup_messages(lookup, lookup_msgs);
        append_lookup_log(lookup, mem_cap.tool_text);
        const std::string request = "（系统提示，不是用户说的话：用户刚才问的「" + lookup.question +
                                    "」查到结果了，就在上面。请主动用一两句话告诉用户，开头自然地提一下是刚才问的事。）";
        hs = HopStream{start_hop_chat(cur, 0, false, request, recent_turns, Json::array(), kNoPhrase, {}, {},
                                      lookup_msgs),
                       false};
        if (hs.s) {
            run_hop(cur, hs, false, kNoPhrase, nullptr, false, &mem_cap, nullptr);
        }
    } catch (const std::exception & e) {
        failed(e.what());
    } catch (...) {
        failed("unknown error");
    }
    // the epilogue, wrapped like turn_main's (F3)
    try {
        std::lock_guard<std::mutex> lk(mu_);
        hs.abort_if_running();
        cur->llm.reset();
        finish_response_locked(cur);
    } catch (...) {
        EB_LOGE(kTag, "announce epilogue failed response=%s", cur->response_id.c_str());
    }
    if (gw_.memory && gw_.memory->ready() && !lookup.question.empty()) {
        try {
            gw_.memory->ingest_turn(lookup.question, mem_cap.spoken_assistant, mem_cap.tool_text);
        } catch (...) {
            EB_LOGW(kTag, "memkernel ingest_turn threw response=%s", cur->response_id.c_str());
        }
    }
}

void Session::greeting_main(std::shared_ptr<ResponseCtx> cur, std::string text) {
    // session.py:1156-1182: TTS only, no output_text events, never in history; the whole text is one delta
    // through the same chunker, TTS worker and pacer
    try {
        bool started = false;
        {
            std::lock_guard<std::mutex> lk(mu_);
            if (is_current_locked(cur)) {
                pacer_->begin_hop(cur->gen);
                TtsChunker chunker;
                std::vector<std::string> chunks = chunker.push(text);
                std::vector<std::string> tail = chunker.flush();
                chunks.insert(chunks.end(), std::make_move_iterator(tail.begin()), std::make_move_iterator(tail.end()));
                submit_locked(cur, chunks);
                started = true;
            }
        }
        if (started) {
            HopStats st;
            const HopResult hr = pacer_->finish_hop(cur->gen, &st);
            EB_LOGI(kTag, "greeting done response=%s result=%d frames=%d first_frame_ms=%.1f lead_trim_ms=%.0f",
                    cur->response_id.c_str(), (int) hr, st.frames, st.first_frame_ms, st.lead_trim_ms);
            std::lock_guard<std::mutex> lk(mu_);
            if (hr == HopResult::Done) {
                send_terminal_locked(cur, response_done_event(cur->response_id, cur->gen, "completed"));
            } else if (hr == HopResult::TtsFailed) {
                EB_LOGW(kTag, "greeting tts unavailable response=%s", cur->response_id.c_str());
                pacer_->abort(cur->gen);
                send_terminal_locked(cur, response_done_event(cur->response_id, cur->gen, "failed", "tts_unavailable"));
            }
        }
    } catch (const std::exception & e) {
        try {
            EB_LOGE(kTag, "greeting failed response=%s: %s", cur->response_id.c_str(), e.what());
            std::lock_guard<std::mutex> lk(mu_);
            pacer_->abort(cur->gen);
            send_terminal_locked(cur, response_done_event(cur->response_id, cur->gen, "failed", "tts_error"));
        } catch (...) {
        }
    } catch (...) {
        // F2 (PHASE9 §4.8): the same body as the std::exception catch, so no exception leaves the thread
        try {
            EB_LOGE(kTag, "greeting failed response=%s", cur->response_id.c_str());
            std::lock_guard<std::mutex> lk(mu_);
            pacer_->abort(cur->gen);
            send_terminal_locked(cur, response_done_event(cur->response_id, cur->gen, "failed", "tts_error"));
        } catch (...) {
        }
    }
    // the epilogue, wrapped like turn_main's (F3)
    try {
        std::lock_guard<std::mutex> lk(mu_);
        finish_response_locked(cur);
    } catch (...) {
        EB_LOGE(kTag, "greeting epilogue failed response=%s", cur->response_id.c_str());
    }
}

// =====================================================================================================
// Phase 4 record: the `preempt` line and the /metrics counters (phase4_interfaces.md §5.5, §9.1; plan §6)
// =====================================================================================================

const char * Session::preempt_end_name(PreemptEnd e) {
    switch (e) {
        case PreemptEnd::Completed: return "completed";
        case PreemptEnd::ToolCalls: return "tool_calls";
        case PreemptEnd::Empty: return "empty";
        case PreemptEnd::Failed: return "failed";
        case PreemptEnd::TtsFailed: return "tts_failed";
        case PreemptEnd::Canceled: return "canceled";
        case PreemptEnd::Error: return "error";
    }
    return "error";
}

void Session::record_preempt(PreemptRecord * rec) {
    // Session::mu is held by every caller; this reads only *rec, writes atomics and one log line.  The one
    // increment site of phrases, dedup and dead_air (R22), so the counters and the log come from one record.
    if (!rec || rec->recorded) {
        return;
    }
    const PreemptRecord & r = *rec;

    PhraseOutcomeInput in;
    in.enabled = r.enabled;
    in.caught = r.caught;
    in.stop = r.r.stop;
    in.validated = r.validated;
    in.rejected = !r.why.empty();
    in.has_phrase = !r.phrase.empty();
    in.phrase_sent = r.phrase_sent;
    const PhraseOutcome outcome = phrase_outcome(in);

    // Counter scopes (§5.5): hop-0 ends completed / tool_calls / empty / failed; a cancel, a TTS failure and a
    // turn exception (A18) count in `phrases` only.
    const bool in_scope = r.end == PreemptEnd::Completed || r.end == PreemptEnd::ToolCalls ||
                          r.end == PreemptEnd::Empty || r.end == PreemptEnd::Failed;
    const bool clean_request = r.have_stream && r.ls.attempts == 1 && !r.ls.stalled;
    DeadAirCounts air;
    if (in_scope && r.have_stats) {
        DeadAirInput di;
        di.st = &r.st;
        di.phrase_spoken = r.phrase_sent;
        di.t_release = r.t_release;
        di.clean_request = clean_request;
        di.t_failed = r.t_failed;
        air = classify_dead_air(di);
    }
    bool count_dedup = false;
    if (outcome == PhraseOutcome::Spoken && in_scope) {
        if (r.dedup == DedupOutcome::None) {
            // F35: an invariant breach that G-M then shows; nothing is incremented for it
            EB_LOGW(kTag, "dedup outcome none on a spoken phrase response=%s", r.response_id.c_str());
        } else {
            count_dedup = true;
        }
    }

    // The `preempt` line (§9.1): lengths, reasons and timings only, never P, the transcript or cloud text (F11).
    // All allocations happen before rec->recorded is flipped, so logging + counter increments below are atomic.
    const char * stop = !r.enabled ? "off" : r.caught ? "error" : preempt_stop_name(r.r.stop);
    const std::string verdict = !r.phrase.empty() ? std::string("ok")
                              : !r.why.empty()    ? "reject:" + r.why
                                                  : std::string("-");
    const bool have_frames = r.have_stats && r.st.frames >= 1;
    const double first_audio_ms =
        have_frames && r.t_hop ? ms_between(r.t0, *r.t_hop) + r.st.first_frame_ms : -1.0;
    const double tail_ms = r.end == PreemptEnd::Failed && have_frames && r.t_failed
                               ? ms_between(r.st.last_frame_at + std::chrono::milliseconds(20), *r.t_failed)
                               : 0.0;
    const std::string chunk_frames = r.have_stats ? int_list(r.st.chunk_frames) : std::string("-");
    const std::string capped = r.have_stats ? int_list(r.st.capped) : std::string("-");
    const std::string holes = r.have_stats ? hole_list(r.st.holes, r.t0) : std::string("-");
    const int attempts = r.have_stream ? r.ls.attempts : 0;
    const int http = r.have_stream ? r.ls.http_status : 0;
    const int stalled = r.have_stream && r.ls.stalled ? 1 : 0;
    rec->recorded = true;
    EB_LOGI(kTag,
            "preempt response=%s gen=%llu outcome=%s stop=%s verdict=%s chars=%zu tokens=%d n_prompt=%d lock_ms=%.1f "
            "prefill_ms=%.1f decode_ms=%.1f gen_ms=%.1f post_ms=%.1f first_audio_ms=%.1f cloud_first_ms=%.1f "
            "release_ms=%.1f submit_ms=%.1f dedup=%s miss_lcp=%d miss_contains=%d attempts=%d http=%d stalled=%d "
            "end=%s frames=%d chunk_frames=%s capped=%s holes=%s tail_ms=%.1f "
            "air=wait_ok:%d,wait_retried:%d,gateway:%d,fail:%d,runaway:%d "
            "mk_recall_ms=%.1f mk_hit=%d mk_paused=%d mk_pause_ms=%.1f mk_hits=%zu",
            r.response_id.c_str(), ull(r.gen), phrase_outcome_name(outcome), stop, verdict.c_str(), cp_len(r.phrase),
            r.r.tokens, r.r.n_prompt, r.r.lock_wait_ms, r.r.prefill_ms, r.r.decode_ms, r.r.gen_ms,
            ms_from(r.t0, r.t_post), first_audio_ms, ms_from(r.t0, r.t_cloud_first), ms_from(r.t0, r.t_release),
            ms_from(r.t0, r.t_submit), dedup_outcome_name(r.dedup), r.miss_lcp, r.miss_contains ? 1 : 0, attempts,
            http, stalled, preempt_end_name(r.end), r.have_stats ? r.st.frames : 0, chunk_frames.c_str(),
            capped.c_str(), holes.c_str(), tail_ms, air.n[(int) DeadAirClass::WaitOk],
            air.n[(int) DeadAirClass::WaitRetried], air.n[(int) DeadAirClass::Gateway],
            air.n[(int) DeadAirClass::Fail], air.n[(int) DeadAirClass::Runaway],
            r.mk_recall_ms, r.mk_cache_hit ? 1 : 0, r.mk_paused ? 1 : 0, r.mk_pause_ms, r.mk_hits);

    // The counters (§5.5 order, A7): dedup and dead_air relaxed, then phrases with release, last
    GatewayCounters & c = gw_.counters;
    if (count_dedup) {
        c.dedup[(int) r.dedup].fetch_add(1, std::memory_order_relaxed);
    }
    for (int k = 0; k < kDeadAirClasses; ++k) {
        if (air.n[k] > 0) {
            c.dead_air[k].fetch_add((uint64_t) air.n[k], std::memory_order_relaxed);
        }
    }
    c.phrases[(int) outcome].fetch_add(1, std::memory_order_release);
}

// Estimates the portion of submitted TTS chunks actually played before a barge-in cancel or TTS failure,
// using Pacer::HopStats::frames (20 ms frames sent to the wire) and chunk_frames (cumulative queued frame
// boundaries per chunk).  Never invents text; returns "" when zero frames played.
std::string extract_spoken_on_abort(const std::vector<std::string> & chunks, const HopStats & st) {
    if (st.frames <= 0 || chunks.empty()) {
        return std::string();
    }
    std::string out;
    int prev_end = 0;
    for (size_t i = 0; i < chunks.size(); ++i) {
        if (prev_end >= st.frames) {
            break;
        }
        if (i < st.chunk_frames.size() && st.chunk_frames[i] <= st.frames) {
            out += chunks[i];
            prev_end = st.chunk_frames[i];
            continue;
        }
        // Cut mid-chunk: include proportional UTF-8 code-point prefix based on frames actually played.
        const int played = st.frames - prev_end;
        const size_t n_cp = cp_len(chunks[i]);
        if (n_cp > 0 && played > 0) {
            const int total_frames = (i < st.chunk_frames.size() && st.chunk_frames[i] > prev_end)
                                         ? (st.chunk_frames[i] - prev_end)
                                         : std::max<int>(played, (int) n_cp * 6);
            const double ratio = std::min(1.0, (double) played / (double) std::max(1, total_frames));
            const size_t keep = std::max<size_t>(1, std::min(n_cp, (size_t) std::lround(ratio * (double) n_cp)));
            out += cp_prefix(chunks[i], keep);
        }
        break;
    }
    return out;
}

}  // namespace eb
