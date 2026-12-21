// The cloud LLM client (phase 3 plan §4.8.2-5): request body, SSE parser, LlmClient, LlmStream threads
// and the session's stream list.  Port of src/echobridge/llm_deepseek.py (DeepSeekLLM) and the
// producer side of speculative.py.  Owner: the "llm" module agent.
//
// httplib behaviour this file relies on (vendored cpp-httplib 0.69.0, ~/src/llama.cpp/vendor/cpp-httplib,
// line numbers of httplib.cpp unless marked .h):
//   - Client::send(Request&, Response&, Error&) serializes on httplib's own recursive request mutex
//     (11791) and resets stop_requested_ when it starts (11794-11799).  A stop() that lands before that
//     reset is lost; everything after it sees the flag.
//   - prepare_socket (11725-11750, called at 11833) reuses the keep-alive socket unless
//     socket_reusable() says no (11709-11723: closed, or readable with no request outstanding, i.e. the
//     peer closed it), then tests stop_requested_ right after the connect (11743-11748).  The TCP connect
//     wait and the TLS handshake poll stop_requested_ every 100 ms (select_until 1938-1966,
//     create_client_socket 3185-3197, initialize_ssl 15588); getaddrinfo does not.
//   - prepare_socket connects a new socket with socket_mutex_ released and into a local Socket, which
//     becomes socket_ only after the connect and TLS handshake (11732-11740); the request counts as in
//     flight only after that (11843).  So a stop() during a connect finds no socket of ours to shut and
//     nothing in flight: an abort there loses no socket (no post-abort warm, run_chat `wire`).
//   - process_socket installs the stop interrupt on every read (11871-11874), and send_'s scope exit
//     disconnects after a failed request or a stop() during it (11859-11868).
//   - stop() (14097-14116): with a request in flight it only shuts the socket down and marks it to be
//     closed at the request's end; with none it closes the idle socket.  Hence the owner guard below.
//   - process_socket hands the client's read and max timeouts to the request's SocketStream by value
//     (13290-13297), so nothing can shorten a request already in flight: bounding the post-[DONE] drain
//     takes a stop() from another thread (LlmClient::cut_stale_drain).
//   - process_request (13032-13230): auto-adds "Expect: 100-continue" when the body is >= 1024 bytes
//     (13035-13041; httplib.h:94-100) and then withholds the body for up to 1 s waiting for an interim
//     answer.  Every chat body is larger than that.  The FakeLLM and Python's httpx never use 100-continue,
//     so the client pre-sets a private Expect value (no auto-add, no wait) and its header writer drops
//     that field from the wire (header_writer_ is called with req.headers, 12773-12774).
//   - The request line and headers are flushed before the body (12775-12783), and the content provider
//     runs only after that (12838-12841), on a connected socket; a provider that returns false ends the
//     request with Error::Canceled (4535-4538).  The response handler runs after the headers, before the
//     body (13152-13156); a content receiver that returns false cancels too (13160-13166).
//   - A chunked body is read through its terminator and trailers (read_content_chunked 4232-4262), so a
//     receiver that keeps returning true leaves the socket reusable; handle_request then keeps it unless
//     bytes follow the response or the server said close (12375-12384).  A body without length or
//     chunking ends cleanly at EOF (4206-4212).
//   - The per-read wait is min(read timeout, max timeout - (now - req.start_time_)) (calc_actual_timeout
//     8251-8265, SocketStream::wait_readable 8284-8296).  send(Request&) does not set start_time_ (only
//     the Get/Post wrappers do, e.g. 12993-12995), and its default is time_point::min (httplib.h:1905),
//     which would time every read out at once: each request sets it right before send().
//   - keep_alive_ defaults to false (httplib.h:3177), which adds "Connection: close" to every request.

#include "llm.h"

#include "asr_text.h"

#include <cpp-httplib/httplib.h>

#include <algorithm>
#include <climits>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <random>

namespace eb {

namespace {

using Clock = std::chrono::steady_clock;

// Backoff between attempts (llm_deepseek.py:20-24): a stall is retried at once, other failures after 1 s;
// the third attempt waits 2 s either way.  Indexed by the attempt that just failed.
constexpr double kRetryDelays[2] = {1.0, 2.0};
constexpr double kStallRetryDelays[2] = {0.0, 2.0};
constexpr int kAttempts = 3;                         // llm_deepseek.py:128
constexpr int kConnectTimeoutS = 5;                  // llm_deepseek.py:42
constexpr int kWarmTimeoutS = 3;                     // llm_deepseek.py:87 (httpx timeout=3.0: every phase)
constexpr const char * kUserAgent = "curl/8.0";      // llm_deepseek.py:84-85, 123-124 (Cloudflare)
constexpr const char * kExpectSentinel = "eb-no-100-continue";
constexpr int kWarmOwner = 1000;                     // owner mark of the post-abort warm's GET
constexpr size_t kErrorTextMax = 200;                // llm_deepseek.py:147, 152 (body[:200])
constexpr size_t kErrorBodyKeep = 4096;
constexpr size_t kBodyPiece = 16384;                 // CPPHTTPLIB_SEND_BUFSIZ
// Past the first-token deadline Python still gives every next SSE line max(0.1, deadline - now) s
// (llm_deepseek.py:198-201), so a stream of comments or reasoning lines < 100 ms apart never stalls.
constexpr auto kFtLineGap = std::chrono::milliseconds(100);
// How long a waiting chat lets the holder read on after its terminal item for the chunked terminator
// before it cuts the socket (Python breaks at [DONE] and never waits, llm_deepseek.py:215-216).  About
// one cold connect on the real link (≈ 270 ms, memory note 2026-10-29): waiting longer for a reusable
// socket costs more than opening a new one.  Providers send the terminator with [DONE].
constexpr auto kDrainMax = std::chrono::milliseconds(250);

double ms_since(Clock::time_point t) {
    return std::chrono::duration<double, std::milli>(Clock::now() - t).count();
}

Clock::duration seconds_d(double s) {
    return std::chrono::duration_cast<Clock::duration>(std::chrono::duration<double>(s > 0 ? s : 0));
}

std::string dump_compact(const Json & v) {
    return v.dump(-1, ' ', false, Json::error_handler_t::replace);
}

// at most n bytes, cut at a UTF-8 boundary
std::string cut_utf8(const std::string & s, size_t n) {
    if (s.size() <= n) {
        return s;
    }
    size_t k = n;
    while (k > 0 && (static_cast<unsigned char>(s[k]) & 0xC0) == 0x80) {
        k--;
    }
    return s.substr(0, k);
}

// Python truthiness of a parsed JSON value
bool py_truthy(const Json & v) {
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

// str(x) for a tool call's id or name (llm_deepseek.py:249, 252).  Strings, ints and bools as Python
// prints them; floats via JSON's shortest round-trip form (as repr for ordinary values); containers as
// compact JSON (Py: repr; unfrozen).
std::string py_str(const Json & v) {
    if (v.is_string()) {
        return v.get<std::string>();
    }
    if (v.is_boolean()) {
        return v.get<bool>() ? "True" : "False";
    }
    return dump_compact(v);
}

// int(tool_delta.get("index") or 0) (llm_deepseek.py:244).  false where Python raises.
bool py_index(const Json & v, long long & out) {
    if (!py_truthy(v)) {
        out = 0;
        return true;
    }
    if (v.is_boolean()) {  // only True is truthy
        out = 1;
        return true;
    }
    if (v.is_number_integer()) {
        out = v.get<long long>();
        return true;
    }
    if (v.is_number_unsigned()) {
        const uint64_t u = v.get<uint64_t>();
        out = u > (uint64_t) LLONG_MAX ? LLONG_MAX : (long long) u;
        return true;
    }
    if (v.is_number_float()) {
        const double d = std::trunc(v.get<double>());
        if (!std::isfinite(d)) {
            return false;
        }
        out = d >= (double) LLONG_MAX ? LLONG_MAX : d <= (double) LLONG_MIN ? LLONG_MIN : (long long) d;
        return true;
    }
    if (v.is_string()) {
        // int(str): surrounding whitespace, an optional sign, ASCII digits with single '_' between them
        const std::string t = py_strip(v.get<std::string>());
        size_t i = 0;
        bool neg = false;
        if (i < t.size() && (t[i] == '+' || t[i] == '-')) {
            neg = t[i] == '-';
            i++;
        }
        if (i >= t.size()) {
            return false;
        }
        long long val = 0;
        bool prev_digit = false;
        for (; i < t.size(); i++) {
            const char c = t[i];
            if (c >= '0' && c <= '9') {
                val = val > (LLONG_MAX - 9) / 10 ? LLONG_MAX : val * 10 + (c - '0');
                prev_digit = true;
            } else if (c == '_' && prev_digit && i + 1 < t.size() && t[i + 1] >= '0' && t[i + 1] <= '9') {
                prev_digit = false;
            } else {
                return false;
            }
        }
        out = neg ? -val : val;
        return true;
    }
    return false;  // a non-empty list or dict: TypeError
}

bool retryable_status(int status) {
    // llm_deepseek.py:137
    return status == 429 || status == 500 || status == 502 || status == 503 || status == 504;
}

// A short reason for a failed send (never a header value).  httplib folds a read timeout and an EOF into
// Error::Read (13216-13226), so a read failure at or past TOTAL is reported as "timeout".
std::string transport_reason(httplib::Error e, double elapsed_ms, double total_s) {
    switch (e) {
        case httplib::Error::Connection: return "connect failed";
        case httplib::Error::ConnectionTimeout: return "connect timeout";
        case httplib::Error::Canceled: return "canceled";
        case httplib::Error::Write: return "write failed";
        case httplib::Error::Read:
            return elapsed_ms >= total_s * 1000.0 - 50.0 ? "timeout" : "read failed";
        case httplib::Error::SSLConnection:
        case httplib::Error::SSLLoadingCerts:
        case httplib::Error::SSLServerVerification:
        case httplib::Error::SSLServerHostnameVerification: return "tls: " + httplib::to_string(e);
        default: return httplib::to_string(e);
    }
}

void set_request_timeouts(httplib::Client & http, int connect_s, double total_s) {
    const double t = total_s > 0.001 ? total_s : 0.001;
    const time_t sec = (time_t) t;
    const time_t usec = (time_t) std::llround((t - (double) sec) * 1e6);
    http.set_connection_timeout(connect_s, 0);
    http.set_read_timeout(sec, usec);
    http.set_max_timeout((time_t) std::llround(t * 1000.0));
}

void add_common_headers(httplib::Request & req, const Settings & s, const std::string & opencode_session_id) {
    // llm_deepseek.py:119-125 (chat) and 81-86 (warm).  httplib adds Host, and Content-Length for the
    // content provider.  No Accept-Encoding: a request with a content receiver gets none (12000-12005),
    // and this build has no zlib anyway.
    if (!s.llm_api_key.empty()) {
        req.headers.emplace("Authorization", "Bearer " + s.llm_api_key);
    }
    if (opencode_session_id.empty()) {
        req.headers.emplace("User-Agent", kUserAgent);
    } else {
        req.headers.emplace("User-Agent", "EchoBridge/0.2.0");
        req.headers.emplace("x-opencode-session", opencode_session_id);
    }
}

}  // namespace

std::string new_session_id() {
    static std::mutex mu;
    static std::mt19937_64 rng{std::random_device{}()};
    uint64_t value;
    {
        std::lock_guard<std::mutex> lock(mu);
        value = rng();
    }
    char buffer[32];
    snprintf(buffer, sizeof buffer, "sess_%012llx", (unsigned long long) (value & 0xffffffffffffULL));
    return buffer;
}

// ---- request body ---------------------------------------------------------------------------------

std::string chat_body(const Settings & s, const Json & messages, const Json & tools, const std::string & tool_choice) {
    // llm_deepseek.py:102-118, key for key in the same order; httpx 0.28 sends
    // json.dumps(payload, ensure_ascii=False, separators=(",", ":")), which is what dump() writes.
    Json p = Json::object();
    p["model"] = s.llm_model;
    p["messages"] = messages;
    p["stream"] = true;
    p["max_tokens"] = s.llm_max_tokens;
    p["temperature"] = s.llm_temperature;
    if (s.llm_thinking == "enabled") {
        p["thinking"] = Json::object({{"type", "enabled"}});
        p["reasoning_effort"] = "low";
    } else {
        // thinking stays on unless disabled outright; it adds 200-400 ms before the first spoken
        // character (llm_deepseek.py:113-115)
        p["thinking"] = Json::object({{"type", "disabled"}});
    }
    if (tools.is_array() && !tools.empty()) {
        p["tools"] = tools;
        p["tool_choice"] = tool_choice;
    }
    return dump_compact(p);
}

// ---- SSE parser -----------------------------------------------------------------------------------

void SseParser::feed(const char * data, size_t n, std::vector<Event> & out) {
    for (size_t i = 0; i < n; i++) {
        const char c = data[i];
        if (last_cr_) {
            last_cr_ = false;
            if (c == '\n') {
                continue;  // the \n of a \r\n that was split across feeds (httpx LineDecoder trailing_cr)
            }
        }
        if (c == '\n' || c == '\r') {
            line(line_, out);
            line_.clear();
            lines_++;
            last_cr_ = c == '\r';
            continue;
        }
        if (!done_ && !error_) {
            line_.push_back(c);
        }
    }
}

void SseParser::finish(std::vector<Event> & out) {
    // httpx's LineDecoder.flush() yields the unterminated rest (llm_deepseek.py reads it like any line)
    if (!line_.empty()) {
        line(line_, out);
        line_.clear();
    }
    last_cr_ = false;
}

void SseParser::fail(const std::string & why, std::vector<Event> & out) {
    error_ = true;
    out.push_back({Event::Type::Error, cut_utf8(why, kErrorTextMax)});
}

void SseParser::line(const std::string & raw, std::vector<Event> & out) {
    if (done_ || error_) {
        return;  // Python stops reading at [DONE] and at a raise (llm_deepseek.py:215-216, 223)
    }
    // httpx decodes the body with errors="replace" before it splits lines; \r and \n never sit inside
    // a multi-byte sequence, so decoding per line gives the same text
    const std::string text = utf8_fix(raw);
    if (text.empty() || text[0] == ':' || text.compare(0, 5, "data:") != 0) {
        return;  // llm_deepseek.py:208-213
    }
    const std::string data = py_strip(text.substr(5));
    if (data == "[DONE]") {
        done_ = true;
        out.push_back({Event::Type::Done, std::string()});
        return;
    }
    Json ev;
    try {
        ev = Json::parse(data);
    } catch (const std::exception &) {
        return;  // bad SSE JSON ignored (llm_deepseek.py:217-221)
    }
    // From here every shape Python's code cannot handle raises in Python (AttributeError, TypeError,
    // ValueError), which fails the turn without a retry; the parser reports those as Error.
    if (!ev.is_object()) {
        fail("malformed event: not an object", out);
        return;
    }
    auto err = ev.find("error");
    if (err != ev.end() && py_truthy(*err)) {
        fail(dump_compact(*err), out);  // llm_deepseek.py:222-223
        return;
    }
    auto choices = ev.find("choices");
    if (choices == ev.end() || !choices->is_array() || choices->empty()) {
        return;  // llm_deepseek.py:224-226 (a usage chunk has an empty list)
    }
    const Json & choice = (*choices)[0];
    if (!choice.is_object()) {
        fail("malformed event: choices[0] is not an object", out);
        return;
    }
    Json delta = Json::object();  // choice.get("delta") or {}
    auto d = choice.find("delta");
    if (d != choice.end() && py_truthy(*d)) {
        if (!d->is_object()) {
            fail("malformed event: delta is not an object", out);
            return;
        }
        delta = *d;
    }
    auto content = delta.find("content");
    if (content != delta.end() && content->is_string() && !content->get_ref<const std::string &>().empty()) {
        parsed_anything_ = true;
        out.push_back({Event::Type::Text, content->get<std::string>()});  // reasoning_content never read
    }
    auto calls = delta.find("tool_calls");
    if (calls == delta.end() || !py_truthy(*calls)) {
        return;
    }
    if (calls->is_array()) {
        for (const Json & frag : *calls) {
            if (!frag.is_object()) {
                continue;  // llm_deepseek.py:242-243
            }
            if (!merge_fragment(frag, out)) {
                return;
            }
        }
    } else if (!calls->is_object() && !calls->is_string()) {
        // iterating a dict or a str yields no dicts (all skipped); a number is not iterable
        fail("malformed event: tool_calls is not iterable", out);
    }
}

bool SseParser::merge_fragment(const Json & frag, std::vector<Event> & out) {
    // llm_deepseek.py:244-255
    long long index = 0;
    auto iv = frag.find("index");
    if (!py_index(iv != frag.end() ? *iv : Json(), index)) {
        fail("malformed event: tool call index", out);
        return false;
    }
    Slot * slot = nullptr;
    for (auto & s : slots_) {
        if (s.first == index) {
            slot = &s.second;
            break;
        }
    }
    if (!slot) {
        slots_.emplace_back(index, Slot{});
        slot = &slots_.back().second;
    }
    auto id = frag.find("id");
    if (id != frag.end() && py_truthy(*id)) {
        slot->id = py_str(*id);
    }
    Json function = Json::object();  // tool_delta.get("function") or {}
    auto f = frag.find("function");
    if (f != frag.end() && py_truthy(*f)) {
        if (!f->is_object()) {
            fail("malformed event: function is not an object", out);
            return false;
        }
        function = *f;
    }
    auto name = function.find("name");
    if (name != function.end() && py_truthy(*name)) {
        slot->name = py_str(*name);
    }
    auto args = function.find("arguments");
    if (args != function.end() && py_truthy(*args)) {
        // CHG (plan §4.8.5): a non-string fragment is appended as compact JSON, not Python's repr
        slot->arguments += args->is_string() ? args->get<std::string>() : dump_compact(*args);
    }
    parsed_anything_ = true;  // first_tool = True for every dict fragment, even an empty one
    out.push_back({Event::Type::ToolFragment, std::string()});
    return true;
}

std::vector<ToolCall> SseParser::tool_calls() const {
    // llm_deepseek.py:259-270
    std::vector<std::pair<long long, Slot>> sorted = slots_;
    std::stable_sort(sorted.begin(), sorted.end(),
                     [](const auto & a, const auto & b) { return a.first < b.first; });
    std::vector<ToolCall> calls;
    for (const auto & [index, slot] : sorted) {
        if (slot.name.empty()) {
            continue;
        }
        ToolCall c;
        c.id = slot.id.empty() ? "call_" + std::to_string(index) : slot.id;
        c.name = slot.name;
        c.arguments = slot.arguments.empty() ? "{}" : slot.arguments;
        calls.push_back(std::move(c));
    }
    return calls;
}

// ---- client ---------------------------------------------------------------------------------------

std::string llm_process_init() {
#ifdef _WIN32
    return std::string("windows-native");
#else
    // review R3: glibc reads RES_OPTIONS when a thread's resolver context is set up, so this must run
    // before the first lookup (and, being setenv, before any thread)
    setenv("RES_OPTIONS", kLlmResOptions, 0);
    const char * v = getenv("RES_OPTIONS");
    return v ? std::string(v) : std::string();
#endif
}

LlmClient::LlmClient(const Settings & s, std::string session_id)
    : s_(s), opencode_session_id_(s_.uses_opencode_go()
              ? (session_id.empty() ? new_session_id() : std::move(session_id))
              : std::string{}) {
    http_ = std::make_unique<httplib::Client>(s_.llm_origin);
    http_->set_keep_alive(true);  // Connection: close on every request otherwise (httplib.h:3177)
    http_->set_tcp_nodelay(true);
    http_->set_connection_timeout(kConnectTimeoutS, 0);
    // LLM_URL's path and query go out verbatim (§4.8.3); path encoding would re-normalize the query
    http_->set_path_encode(false);
    http_->set_follow_location(false);
    // every socket httplib creates passes through here (create_socket), so a request that left the
    // counter unchanged rode the open keep-alive socket
    http_->set_socket_options([this](socket_t) { connects_.fetch_add(1); });
    http_->set_header_writer([](httplib::Stream & strm, httplib::Headers & headers) -> ssize_t {
        // drops the private Expect value (see the top of this file); a copy, so a retry inside httplib
        // (send_ again after SSLPeerCouldBeClosed_, 11800-11805) still finds it in req.headers
        httplib::Headers wire;
        for (const auto & h : headers) {
            if (h.second == kExpectSentinel && httplib::detail::case_ignore::equal(h.first, "Expect")) {
                continue;
            }
            wire.insert(h);
        }
        return httplib::detail::write_headers(strm, wire);
    });
}

LlmClient::~LlmClient() {
    // ~ClientImpl shuts down and closes the idle socket; every stream of this client was joined
    http_.reset();
}

void LlmClient::begin_drain() {
    std::lock_guard<std::mutex> lk(drain_mu_);
    draining_ = true;
    drain_since_ = Clock::now();
}

void LlmClient::end_drain() {
    std::lock_guard<std::mutex> lk(drain_mu_);
    draining_ = false;
}

void LlmClient::cut_stale_drain() {
    // Only a waiting chat pays for a slow terminator, so only it bounds the drain (plan §4.8.5 keeps the
    // drain for reuse but gives it no bound; R18).  draining_ is cleared under drain_mu_ right after the
    // holder's send() returns, so this stop() lands on the request in flight, apart from the instant
    // between httplib's in-flight decrement (11859) and end_drain(): stop() then closes the drained idle
    // socket (14115), the same cold connect the cut means anyway.
    double age_ms = 0;
    {
        std::lock_guard<std::mutex> lk(drain_mu_);
        if (!draining_ || Clock::now() - drain_since_ < kDrainMax) {
            return;
        }
        draining_ = false;
        age_ms = ms_since(drain_since_);
        http_->stop();
    }
    EB_LOGI("llm", "llm drain after the terminal item cut at %.0f ms: a chat waits (new socket)", age_ms);
}

// ---- stream ---------------------------------------------------------------------------------------

LlmStream::LlmStream(Kind kind, std::shared_ptr<LlmClient> client) : kind_(kind), client_(std::move(client)) {}

LlmStream::~LlmStream() {
    if (th_.joinable()) {
        if (th_.get_id() == std::this_thread::get_id()) {
            th_.detach();  // the thread dropped the last reference itself; it is past done_
        } else {
            th_.join();
        }
    }
}

void LlmStream::push_terminal_locked(LlmItem it) {
    if (terminal_) {
        return;
    }
    terminal_ = true;
    if (it.type == LlmItem::Type::Failed) {
        failed_ = true;
        st_.error = it.error;
    }
    items_.push_back(std::move(it));
    cv_.notify_all();
}

void LlmStream::finish_failed(const std::string & why) {
    std::lock_guard<std::mutex> lk(mu_);
    LlmItem it;
    it.type = LlmItem::Type::Failed;
    it.error = cut_utf8(why, kErrorTextMax);
    push_terminal_locked(std::move(it));
}

void LlmStream::run(std::shared_ptr<void> owner, BodyFn body) {
    // no exception may leave a thread function (interfaces §3)
    try {
        if (kind_ == Kind::Warm) {
            run_warm();
        } else {
            run_chat(body);
        }
    } catch (const std::exception & e) {
        EB_LOGE("llm", "stream thread: %s", e.what());
        finish_failed("internal error");
    } catch (...) {
        EB_LOGE("llm", "stream thread: unknown exception");
        finish_failed("internal error");
    }
    // owner (the Session) and the body (the speculative BodyFn may capture the session) go first, so
    // that what done_ promises holds: nothing released after it can be a blocking last reference
    body = nullptr;
    body_.clear();
    body_.shrink_to_fit();
    owner.reset();
    done_.store(true);
}

bool LlmStream::acquire_request_mutex() {
    // §4.8.4: a chat counts itself in chats_waiting_ while it waits, so an aborted stream holding the
    // mutex skips its post-abort warm and lets this chat connect.  The timed wait keeps an aborted chat
    // from queueing behind a long stream (R18).
    const auto t0 = Clock::now();
    client_->chats_waiting_.fetch_add(1);
    bool got = false;
    while (!(got = client_->request_mu_.try_lock_for(std::chrono::milliseconds(10)))) {
        if (aborted_.load()) {
            break;
        }
        client_->cut_stale_drain();
    }
    client_->chats_waiting_.fetch_sub(1);
    std::lock_guard<std::mutex> lk(mu_);
    st_.mutex_wait_ms = ms_since(t0);
    return got;
}

bool LlmStream::backoff(double seconds) {
    // asyncio.sleep(delay) in llm_deepseek.py; abort() wakes it, so a cancel during the backoff sends
    // no retry (test_cancel_duplex_stop.py:654-735, test_llm_upstream.py:756-767)
    std::unique_lock<std::mutex> lk(mu_);
    return !cv_.wait_for(lk, seconds_d(seconds), [this] { return aborted_.load(); });
}

bool LlmStream::deliver(const std::vector<SseParser::Event> & events, const SseParser & parser, int attempt,
                        Clock::time_point t_write, bool new_line, bool & terminal_now) {
    std::lock_guard<std::mutex> lk(mu_);
    if (new_line && attempt == ft_attempt_) {
        last_line_ = Clock::now();  // next() gives the attempt another 100 ms past the deadline
    }
    for (const auto & ev : events) {
        switch (ev.type) {
            case SseParser::Event::Type::Text:
            case SseParser::Event::Type::ToolFragment:
                // the consumer marked this attempt stalled first: drop what came late, it would be a
                // replay of the retry's answer
                if (stalled_[attempt]) {
                    return false;
                }
                if (!produced_) {
                    st_.first_content_ms = ms_since(t_write);
                    // measured from the request write, as Py (llm_deepseek.py:232-239)
                    EB_LOGI("llm", "llm first content %.0f ms", st_.first_content_ms);
                }
                produced_ = true;
                ft_deadline_.reset();  // only content or a tool fragment stops the deadline (§4.8.5)
                if (ev.type == SseParser::Event::Type::Text) {
                    LlmItem it;
                    it.type = LlmItem::Type::Text;
                    it.text = ev.text;
                    items_.push_back(std::move(it));
                    cv_.notify_all();
                }
                break;
            case SseParser::Event::Type::Done: {
                // [DONE] ends the turn at once; the caller keeps reading to the chunked terminator so the
                // socket stays reusable (fixes §1.5.8 #5: Py dropped the connection here)
                LlmItem it;
                it.calls = parser.tool_calls();
                it.type = it.calls.empty() ? LlmItem::Type::End : LlmItem::Type::ToolCalls;
                push_terminal_locked(std::move(it));
                terminal_now = true;
                return true;
            }
            case SseParser::Event::Type::Error: {
                LlmItem it;
                it.type = LlmItem::Type::Failed;
                it.error = cut_utf8("llm error: " + ev.text, kErrorTextMax);
                push_terminal_locked(std::move(it));
                terminal_now = true;
                return false;  // Py raises: stop reading (the socket is dropped)
            }
        }
    }
    return true;
}

void LlmStream::run_chat(BodyFn & bodyfn) {
    const Settings & s = client_->s_;
    if (bodyfn) {
        std::optional<std::string> b;
        try {
            b = bodyfn(*this);
        } catch (const std::exception & e) {
            EB_LOGE("llm", "speculative body: %s", e.what());
        }
        bodyfn = nullptr;  // the closure may hold the session: drop it once it ran
        if (!b) {
            finish_failed("skipped");
            return;
        }
        body_ = std::move(*b);
    }
    if (aborted_.load() || !acquire_request_mutex()) {
        finish_failed("aborted");
        return;
    }
    std::unique_lock<std::timed_mutex> request_lock(client_->request_mu_, std::adopt_lock);
    httplib::Client & http = *client_->http_;
    const auto t_stream = Clock::now();
    const auto ft = seconds_d(s.llm_first_token_timeout_s);
    bool last_connected = false;  // the last attempt had a connected socket (the post-abort warm's gate)
    const char * socket_kind = "no";  // the first attempt's socket, for the end-of-stream line (R17)

    for (int attempt = 0; attempt < kAttempts; attempt++) {
        // Each request sets its own timeouts while it holds the mutex (§4.8.4).  Per read and overall:
        // TOTAL from the request write (§4.8.5 Clocks); the first-token deadline is next()'s.
        set_request_timeouts(http, kConnectTimeoutS, s.llm_total_timeout_s);

        SseParser parser;  // a fresh parse per attempt, as Py's _parse_sse
        std::vector<SseParser::Event> events;
        int status = 0;
        std::string err_body;
        bool terminal_now = false;
        bool wire = false;  // the content provider ran: headers flushed on a connected socket
        Clock::time_point t_write = Clock::now();

        httplib::Request req;
        req.method = "POST";
        req.path = s.llm_path;
        add_common_headers(req, s, client_->opencode_session_id_);
        req.headers.emplace("Content-Type", "application/json");
        req.headers.emplace("Accept", "text/event-stream");
        req.headers.emplace("Expect", kExpectSentinel);
        // The body goes through a content provider so an abort lost in send()'s stop_requested_ reset is
        // still caught before the first body byte (plan §4.8.5 abort(), Appendix B row 2).  The FakeLLM
        // then sees headers and EOF and records no request (harness.py:423-433).
        req.content_length_ = body_.size();
        req.content_provider_ = [this, &wire](size_t offset, size_t length, httplib::DataSink & sink) {
            wire = true;  // the stream thread's own local, read after send() returns
            if (aborted_.load()) {
                return false;
            }
            sink.write(body_.data() + offset, std::min(length, kBodyPiece));
            return true;
        };
        req.response_handler = [&, attempt](const httplib::Response & res) {
            std::lock_guard<std::mutex> lk(mu_);
            if (aborted_.load() || stalled_[attempt]) {
                return false;
            }
            status = res.status;
            st_.http_status = res.status;
            st_.headers_ms = ms_since(t_write);
            if (status == 200) {
                // Py's deadline starts where _parse_sse starts, after the headers (llm_deepseek.py:183-190);
                // error statuses are read with aread() and have none.  Its first line wait starts there too.
                last_line_ = Clock::now();
                ft_deadline_ = last_line_ + ft;
                ft_attempt_ = attempt;
                cv_.notify_all();  // a waiting next() picks the deadline up
            }
            return true;
        };
        req.content_receiver = [&, attempt](const char * data, size_t n, size_t, size_t) {
            if (aborted_.load()) {
                return false;
            }
            if (status != 200) {
                // read the error body fully so the keep-alive socket stays usable (llm_deepseek.py:138, 150)
                if (err_body.size() < kErrorBodyKeep) {
                    err_body.append(data, std::min(n, kErrorBodyKeep - err_body.size()));
                }
                return true;
            }
            if (terminal_now) {
                return true;  // after [DONE]: drain to the terminator
            }
            events.clear();
            const size_t lines_before = parser.lines();
            parser.feed(data, n, events);
            const bool keep = deliver(events, parser, attempt, t_write, parser.lines() != lines_before, terminal_now);
            if (keep && terminal_now) {
                // [DONE] (an Error item returns false): keep reading for the terminator so the socket is
                // reused (fixes §1.5.8 #5), bounded by a chat that waits for the mutex (kDrainMax)
                client_->begin_drain();
            }
            return keep;
        };

        {
            std::lock_guard<std::mutex> lk(mu_);
            if (aborted_.load()) {
                break;
            }
            attempt_ = attempt;
            stalled_.push_back(false);
            owner_attempt_ = attempt;  // abort() and the deadline may stop() from here on
            ft_deadline_.reset();
            ft_attempt_ = -1;
            st_.attempts = attempt + 1;
        }
        const uint64_t connects_before = client_->connects_.load();
        const bool open_before = http.is_socket_open();  // review R6: none, reused or new
        t_write = Clock::now();
        req.start_time_ = t_write;
        httplib::Response res;
        httplib::Error err = httplib::Error::Success;
        const bool ok = http.send(req, res, err);
        client_->end_drain();
        // A request that left the socket counter unchanged rode the open keep-alive socket; one that
        // reached the content provider had connected.  Otherwise the attempt ended in (or before) a connect
        // or TLS handshake, where an abort shuts no socket (prepare_socket 11732-11740).
        last_connected = wire || client_->connects_.load() == connects_before;
        bool stalled = false;
        {
            std::lock_guard<std::mutex> lk(mu_);
            owner_attempt_ = -1;
            ft_deadline_.reset();
            ft_attempt_ = -1;
            stalled = stalled_[attempt];
            if (attempt == 0) {
                // review R6: no socket created and none open before (a DNS failure) is "no socket", not
                // a reused one
                const bool created = client_->connects_.load() != connects_before;
                st_.reused_socket = !created && open_before;
                socket_kind = created ? "new" : open_before ? "reused" : "no";
            }
        }

        if (ok && status == 200 && !terminal_now && !aborted_.load()) {
            // the body ended (chunked terminator, or EOF of an unframed body): a last unterminated line,
            // then a clean end without [DONE] is a normal end (test_llm_upstream.py:377-391)
            events.clear();
            parser.finish(events);
            deliver(events, parser, attempt, t_write, false, terminal_now);
            if (!terminal_now) {
                std::lock_guard<std::mutex> lk(mu_);
                if (!stalled_[attempt]) {
                    LlmItem it;
                    it.calls = parser.tool_calls();
                    it.type = it.calls.empty() ? LlmItem::Type::End : LlmItem::Type::ToolCalls;
                    push_terminal_locked(std::move(it));
                    terminal_now = true;
                }
            }
        }
        if (terminal_now) {
            break;
        }
        if (aborted_.load()) {
            break;
        }
        if (stalled) {
            // the provider answered 200 and never streamed a token: a wedged connection, retried
            // (llm_deepseek.py:159-172); next() already shut the socket
            if (attempt == kAttempts - 1) {
                finish_failed("stall");
                break;
            }
            const double delay = kStallRetryDelays[attempt];
            EB_LOGW("llm", "llm stalled %.0f ms before first content, retry %d in %.1fs", ms_since(t_write),
                    attempt + 1, delay);
            if (!backoff(delay)) {
                break;
            }
            continue;
        }
        if (ok) {
            if (retryable_status(status) && attempt < kAttempts - 1) {
                const double delay = kRetryDelays[attempt];
                EB_LOGW("llm", "llm http %d, retry in %.1fs", status, delay);  // llm_deepseek.py:141-143
                if (!backoff(delay)) {
                    break;
                }
                continue;
            }
            // any other status, or a retryable one with no attempt left (llm_deepseek.py:146-153)
            finish_failed("http " + std::to_string(status) + ": " + utf8_fix(err_body));
            break;
        }
        // transport failure: connect error, read timeout, EOF.  Retried only while nothing was parsed:
        // after content a retry would speak the start of the answer twice (llm_deepseek.py:130-132, 173-176)
        const std::string why = transport_reason(err, ms_since(t_write), s.llm_total_timeout_s);
        bool produced;
        {
            std::lock_guard<std::mutex> lk(mu_);
            produced = produced_;
        }
        // A 200 stream whose lines kept coming past the first-token deadline (the 100 ms rule in next())
        // with no content until TOTAL: Python caps that last line wait at TOTAL, and its timeout with
        // nothing parsed raises FirstContentTimeout (llm_deepseek.py:197-206), a stall, retried at once.
        const bool total_stall = !produced && status == 200 && why == "timeout";
        if (total_stall) {
            std::lock_guard<std::mutex> lk(mu_);
            stalled_[attempt] = true;
            st_.stalled = true;
        }
        if (produced || attempt == kAttempts - 1) {
            finish_failed(total_stall ? "stall" : why);
            break;
        }
        const double delay = total_stall ? kStallRetryDelays[attempt] : kRetryDelays[attempt];
        EB_LOGW("llm", "llm %s, retry %d in %.1fs", total_stall ? "stall at TOTAL" : why.c_str(), attempt + 1, delay);
        if (!backoff(delay)) {
            break;
        }
    }

    bool shut = false;
    {
        std::lock_guard<std::mutex> lk(mu_);
        if (aborted_.load() && !terminal_) {
            LlmItem it;
            it.type = LlmItem::Type::Failed;
            it.error = "aborted";
            push_terminal_locked(std::move(it));
        }
        // §4.8.4: the warm only replaces a socket the abort shut.  An abort that cut a connect or a TLS
        // handshake lost none, and on an unreachable upstream the warm would hold the mutex for its 3 s
        // connect while a chat could be failing through its own.
        shut = aborted_.load() && shut_ && last_connected;
    }
    const LlmStreamStats st = stats();
    if (st.error.empty() || st.error == "aborted") {
        EB_LOGI("llm", "llm stream %s in %.0f ms (attempts %d, mutex wait %.0f ms, %s socket)",
                st.error.empty() ? "done" : "aborted", ms_since(t_stream), st.attempts, st.mutex_wait_ms,
                socket_kind);
    } else {
        EB_LOGW("llm", "llm stream failed in %.0f ms (attempts %d, mutex wait %.0f ms, %s socket): %s",
                ms_since(t_stream), st.attempts, st.mutex_wait_ms, socket_kind, st.error.c_str());
    }
    if (shut) {
        post_abort_warm();  // still under request_lock
    }
}

void LlmStream::post_abort_warm() {
    // §4.8.4 (c), R17: the abort shut the session's only socket.  While this stream still holds the
    // request mutex it re-opens it with the warm GET, unless a chat is already waiting for the mutex
    // (that chat connects itself, cold) or the stream was aborted by a close (allow_warm_ false).
    const Settings & s = client_->s_;
    if (!s.llm_prewarm || client_->chats_waiting_.load() != 0) {
        return;
    }
    httplib::Client & http = *client_->http_;
    if (http.is_socket_open()) {
        return;
    }
    {
        std::lock_guard<std::mutex> lk(mu_);
        if (!allow_warm_) {
            return;
        }
        owner_attempt_ = kWarmOwner;  // abort(false) stops this GET
        st_.post_abort_warm = true;
    }
    set_request_timeouts(http, kWarmTimeoutS, kWarmTimeoutS);
    auto keep_going = [this] {
        std::lock_guard<std::mutex> lk(mu_);
        return allow_warm_;
    };
    httplib::Request req;
    req.method = "GET";
    req.path = s.llm_models_path;
    add_common_headers(req, s, client_->opencode_session_id_);
    int status = 0;
    req.response_handler = [&](const httplib::Response & res) {
        status = res.status;
        return keep_going();
    };
    req.content_receiver = [&](const char *, size_t, size_t, size_t) { return keep_going(); };
    const auto t0 = Clock::now();
    req.start_time_ = t0;
    httplib::Response res;
    httplib::Error err = httplib::Error::Success;
    const bool ok = http.send(req, res, err);
    {
        std::lock_guard<std::mutex> lk(mu_);
        owner_attempt_ = -1;
    }
    if (ok) {
        EB_LOGD("llm", "llm post-abort warm %d in %.0f ms", status, ms_since(t0));
    } else {
        EB_LOGD("llm", "llm post-abort warm failed in %.0f ms: %s", ms_since(t0), httplib::to_string(err).c_str());
    }
}

void LlmStream::run_warm() {
    // The try-lock warm (§4.8.4): opens the TLS/HTTP connection while the user is still speaking
    // (llm_deepseek.py:61-97).  If a chat or another warm holds the client, that request keeps or opens
    // the socket anyway, so this one is skipped.  CHG: no 5 s rate limit.
    const Settings & s = client_->s_;
    std::unique_lock<std::timed_mutex> request_lock(client_->request_mu_, std::try_to_lock);
    if (!request_lock.owns_lock()) {
        EB_LOGD("llm", "llm warm skipped: client busy");
        finish_failed("busy");
        return;
    }
    {
        std::lock_guard<std::mutex> lk(mu_);
        if (aborted_.load()) {
            LlmItem it;
            it.type = LlmItem::Type::Failed;
            it.error = "aborted";
            push_terminal_locked(std::move(it));
            return;
        }
        attempt_ = 0;
        stalled_.push_back(false);
        owner_attempt_ = 0;
        st_.attempts = 1;
    }
    httplib::Client & http = *client_->http_;
    set_request_timeouts(http, kWarmTimeoutS, kWarmTimeoutS);
    httplib::Request req;
    req.method = "GET";
    req.path = s.llm_models_path;
    add_common_headers(req, s, client_->opencode_session_id_);
    int status = 0;
    const auto t0 = Clock::now();
    req.response_handler = [&](const httplib::Response & res) {
        std::lock_guard<std::mutex> lk(mu_);
        status = res.status;
        st_.http_status = res.status;
        st_.headers_ms = ms_since(t0);
        return !aborted_.load();
    };
    req.content_receiver = [&](const char *, size_t, size_t, size_t) { return !aborted_.load(); };
    const uint64_t connects_before = client_->connects_.load();
    const bool open_before = http.is_socket_open();
    req.start_time_ = t0;
    httplib::Response res;
    httplib::Error err = httplib::Error::Success;
    const bool ok = http.send(req, res, err);
    std::lock_guard<std::mutex> lk(mu_);
    owner_attempt_ = -1;
    st_.reused_socket = open_before && client_->connects_.load() == connects_before;  // review R6
    LlmItem it;
    if (ok) {
        // even a 401/404 leaves a warm keep-alive connection behind (llm_deepseek.py:65-67)
        EB_LOGD("llm", "llm warm %d in %.0f ms", status, ms_since(t0));
        it.type = LlmItem::Type::End;
    } else {
        const std::string why = aborted_.load() ? std::string("aborted")
                                                : transport_reason(err, ms_since(t0), kWarmTimeoutS);
        EB_LOGD("llm", "llm warm failed in %.0f ms: %s", ms_since(t0), why.c_str());
        it.type = LlmItem::Type::Failed;
        it.error = why;
    }
    push_terminal_locked(std::move(it));
}

LlmItem LlmStream::next(std::optional<Clock::time_point> until) {
    std::unique_lock<std::mutex> lk(mu_);
    for (;;) {
        if (aborted_.load()) {
            LlmItem it;
            it.type = LlmItem::Type::Failed;
            it.error = "aborted";
            return it;
        }
        if (!items_.empty()) {
            LlmItem it = items_.front();
            if (!it.terminal()) {
                items_.pop_front();  // terminal items stay and repeat
            }
            return it;
        }
        const auto now = Clock::now();
        // First content rule (llm_deepseek.py:198-206): Python waits for each next line with
        // max(0.1, deadline - now), so it stalls at max(deadline, start of that wait + 100 ms), the wait
        // starting at the headers or right after the previous line.  Lines that keep arriving < 100 ms
        // apart (reasoning, ':' keep-alives) carry the attempt past the deadline (review LLM-R1).
        std::optional<Clock::time_point> stall_at;
        if (ft_deadline_) {
            stall_at = std::max(*ft_deadline_, last_line_ + kFtLineGap);
        }
        if (stall_at && now >= *stall_at) {
            // consumer side (R22): only the attempt the deadline belongs to, only while it owns the
            // in-flight request, only with nothing parsed.  The stream thread sees the mark when send()
            // returns and retries.
            if (!produced_ && ft_attempt_ >= 0 && ft_attempt_ == owner_attempt_ && !stalled_[ft_attempt_]) {
                stalled_[ft_attempt_] = true;
                st_.stalled = true;
                client_->http_->stop();
            }
            ft_deadline_.reset();
            continue;
        }
        if (until && now >= *until) {
            LlmItem it;
            it.type = LlmItem::Type::Timeout;
            return it;
        }
        auto wake = Clock::time_point::max();
        if (until) {
            wake = *until;
        }
        // a line arriving meanwhile moves stall_at without a notify: the wait re-checks it then
        if (stall_at && *stall_at < wake) {
            wake = *stall_at;
        }
        if (wake == Clock::time_point::max()) {
            cv_.wait(lk);
        } else {
            cv_.wait_until(lk, wake);
        }
    }
}

void LlmStream::abort(bool allow_post_abort_warm) {
    std::lock_guard<std::mutex> lk(mu_);
    const bool was_aborted = aborted_.load();
    const bool warm_was_allowed = allow_warm_;
    if (!allow_post_abort_warm) {
        allow_warm_ = false;
    }
    if (!was_aborted) {
        aborted_.store(true);
        if (owner_attempt_ >= 0) {
            // owner guard: this stream's request is in flight (a stop() with none would close the idle
            // socket another stream is about to reuse, httplib.cpp:14107-14116)
            shut_ = true;
            client_->http_->stop();
        }
    } else if (warm_was_allowed && !allow_warm_ && owner_attempt_ == kWarmOwner) {
        client_->http_->stop();  // a close cancels the post-abort warm in flight
    }
    cv_.notify_all();
}

bool LlmStream::produced() const {
    std::lock_guard<std::mutex> lk(mu_);
    return produced_;
}

bool LlmStream::failed_before_content() const {
    std::lock_guard<std::mutex> lk(mu_);
    return !produced_ && (failed_ || aborted_.load());
}

void LlmStream::join() {
    if (th_.joinable() && th_.get_id() != std::this_thread::get_id()) {
        th_.join();
    }
}

LlmStreamStats LlmStream::stats() const {
    std::lock_guard<std::mutex> lk(mu_);
    return st_;
}

// ---- the session's stream list ---------------------------------------------------------------------

LlmStreams::~LlmStreams() {
    close_and_join();
}

void LlmStreams::take_done_locked(std::vector<std::shared_ptr<LlmStream>> & out) {
    auto keep = std::stable_partition(list_.begin(), list_.end(),
                                      [](const std::shared_ptr<LlmStream> & s) { return !s->done(); });
    std::move(keep, list_.end(), std::back_inserter(out));
    list_.erase(keep, list_.end());
}

std::shared_ptr<LlmStream> LlmStreams::add(std::shared_ptr<LlmStream> s, std::shared_ptr<void> owner,
                                           LlmStream::BodyFn body) {
    std::vector<std::shared_ptr<LlmStream>> reaped;
    size_t running = 0;
    {
        std::lock_guard<std::mutex> lk(mu_);
        if (closed_) {
            return nullptr;
        }
        take_done_locked(reaped);
        // The thread starts under the leaf lock so that close() either sees it registered (and aborts it)
        // or ran before (and nothing starts).  Starting a thread takes none of our locks; the new thread
        // never takes this one.
        s->th_ = std::thread([s, owner = std::move(owner), body = std::move(body)]() mutable {
            s->run(std::move(owner), std::move(body));
        });
        list_.push_back(s);
        running = list_.size();
    }
    for (auto & r : reaped) {
        r->join();  // done(): returns at once (llm.h Joins)
    }
    if (!reaped.empty()) {
        EB_LOGD("llm", "llm reap: joined %zu, registered %zu", reaped.size(), running);  // R21
    }
    return s;
}

std::shared_ptr<LlmStream> LlmStreams::start_chat(std::shared_ptr<LlmClient> client, std::string body,
                                                  std::shared_ptr<void> owner) {
    std::shared_ptr<LlmStream> s(new LlmStream(LlmStream::Kind::Chat, std::move(client)));
    s->body_ = std::move(body);
    return add(std::move(s), std::move(owner), nullptr);
}

std::shared_ptr<LlmStream> LlmStreams::start_chat(std::shared_ptr<LlmClient> client, LlmStream::BodyFn body,
                                                  std::shared_ptr<void> owner) {
    std::shared_ptr<LlmStream> s(new LlmStream(LlmStream::Kind::Chat, std::move(client)));
    return add(std::move(s), std::move(owner), std::move(body));
}

std::shared_ptr<LlmStream> LlmStreams::start_warm(std::shared_ptr<LlmClient> client, std::shared_ptr<void> owner) {
    const bool prewarm = client->settings().llm_prewarm;
    std::shared_ptr<LlmStream> s(new LlmStream(LlmStream::Kind::Warm, std::move(client)));
    if (!prewarm) {
        // LLM_PREWARM=0: zero non-chat requests (test_llm_upstream.py:601-610, llm_deepseek.py:68-69)
        {
            std::lock_guard<std::mutex> lk(mu_);
            if (closed_) {
                return nullptr;
            }
        }
        {
            std::lock_guard<std::mutex> lk(s->mu_);
            LlmItem it;
            it.type = LlmItem::Type::Failed;
            it.error = "disabled";
            s->push_terminal_locked(std::move(it));
        }
        s->done_.store(true);
        return s;
    }
    return add(std::move(s), std::move(owner), nullptr);
}

void LlmStreams::reap() {
    std::vector<std::shared_ptr<LlmStream>> reaped;
    size_t left = 0;
    {
        std::lock_guard<std::mutex> lk(mu_);
        take_done_locked(reaped);
        left = list_.size();
    }
    for (auto & r : reaped) {
        r->join();
    }
    if (!reaped.empty()) {
        EB_LOGD("llm", "llm reap: joined %zu, registered %zu", reaped.size(), left);
    }
}

void LlmStreams::close() {
    std::vector<std::shared_ptr<LlmStream>> copy;
    {
        std::lock_guard<std::mutex> lk(mu_);
        closed_ = true;
        copy = list_;
    }
    for (auto & s : copy) {
        if (!s->done()) {
            s->abort(false);
        }
    }
}

void LlmStreams::close_and_join() {
    close();
    std::vector<std::shared_ptr<LlmStream>> all;
    {
        std::lock_guard<std::mutex> lk(mu_);
        all.swap(list_);
    }
    for (auto & s : all) {
        s->join();
    }
}

size_t LlmStreams::running() const {
    std::lock_guard<std::mutex> lk(mu_);
    size_t n = 0;
    for (const auto & s : list_) {
        n += s->done() ? 0 : 1;
    }
    return n;
}

}  // namespace eb
