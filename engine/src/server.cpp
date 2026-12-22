// echobridge-server: the C++ gateway process (phase 3 plan §2.1, §4.2, §4.3, §4.12; port of
// src/echobridge/app.py and its uvicorn entry point).
//
// Threads (§2.1):
//   main     reads the config, binds, starts the loader and signal threads, runs listen_after_bind()
//            (returns once server.stop() ran and every handler returned), joins, tears the engines down.
//            A model load still running kLoaderGraceMs after that is not waited for: _exit (R9).
//   loader   loads VAD, ASR, TTS and the voices, then (PREEMPT=1, Phase 4) the pre-emptive phrase model,
//            publishes /readyz state, then stores `ready`.  Blocks on model loads (seconds; a cold one tens of
//            seconds); checks shutting_down between steps.
//   signal   sigwait(SIGINT, SIGTERM) -> §4.12 steps 1-2.  Blocks in sigwait; step 1 can block ≤ 5 s in the
//            active session's ws.close() to a silent peer (under slot_mu and that Session::mu, §2.4).
//   httplib  pool threads: HTTP handlers (never block on an engine or a session lock) and one thread per
//            WebSocket connection (Session::run()).
// SIGINT and SIGTERM are blocked before any thread starts, so only the signal thread receives them.

#include "session.h"

#include "common.h"
#include "platform.h"

#include "ggml-backend.h"

#include <cpp-httplib/httplib.h>

#ifndef _WIN32
#include <pthread.h>
#include <signal.h>
#include <sys/socket.h>
#endif

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdarg>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <mutex>
#include <set>
#include <string>
#include <thread>

namespace {

using eb::Json;
using Clock = std::chrono::steady_clock;

constexpr const char * kTag = "server";
constexpr const char * kVersion = "0.2.0";  // plan §4.2: the same string in / and /healthz (Py "0.1.0")
constexpr const char * kService = "echobridge-gateway";
constexpr const char * kWsPath = "/echobridge/ws";
// §4.12 / R9: how long shutdown waits for a model load in progress.  A load cannot be interrupted (Asr::load,
// Tts::load and the mtmd loads have no cancel), and a cold one takes 27 s (ASR) and 18 s (TTS) on the HDD-backed
// WSL disk (ws_transport_check g), past the harness's 25 s.  Warm loads take ≤ 2.7 s, so they still end cleanly.
constexpr int kLoaderGraceMs = 5000;

double round1(double v) {
    return std::round(v * 10.0) / 10.0;  // Python round(v, 1)
}

double round2(double v) {
    return std::round(v * 100.0) / 100.0;
}

// printf-style append to a std::string (the /metrics builder)
#if defined(__GNUC__)
__attribute__((format(printf, 2, 3)))
#endif
void appendf(std::string & out, const char * fmt, ...) {
    char buf[1536];
    va_list ap;
    va_start(ap, fmt);
    const int n = vsnprintf(buf, sizeof buf, fmt, ap);
    va_end(ap);
    if (n < 0) {
        return;
    }
    if ((size_t) n < sizeof buf) {
        out.append(buf, (size_t) n);
        return;
    }
    std::string big((size_t) n + 1, '\0');
    va_start(ap, fmt);
    vsnprintf(&big[0], big.size(), fmt, ap);
    va_end(ap);
    out.append(big.data(), (size_t) n);
}

double seconds_since(Clock::time_point t0) {
    return std::chrono::duration<double>(Clock::now() - t0).count();
}

double uptime_s(const eb::GatewayContext & gw) {
    return seconds_since(gw.started_at);
}

// app.py:33-42: resident set size in MiB rounded to 0.1
double rss_mb() {
    return eb::process_rss_mb();
}

void reply_json(httplib::Response & res, const Json & j, int status = 200) {
    res.status = status;
    res.set_content(j.dump(-1, ' ', false, Json::error_handler_t::replace), "application/json");
}

// app.py:179: auth.lower().startswith("bearer ")
bool starts_with_bearer(const std::string & v) {
    static const char kBearer[] = "bearer ";
    if (v.size() < 7) {
        return false;
    }
    for (size_t i = 0; i < 7; ++i) {
        char c = v[i];
        if (c >= 'A' && c <= 'Z') {
            c = (char) (c - 'A' + 'a');
        }
        if (c != kBearer[i]) {
            return false;
        }
    }
    return true;
}

// hmac.compare_digest: the time does not depend on where the bytes differ
bool ct_equal(const std::string & a, const std::string & b) {
    size_t diff = a.size() ^ b.size();
    const size_t n = std::max(a.size(), b.size());
    for (size_t i = 0; i < n; ++i) {
        const unsigned char x = i < a.size() ? (unsigned char) a[i] : 0;
        const unsigned char y = i < b.size() ? (unsigned char) b[i] : 0;
        diff |= (size_t) (x ^ y);
    }
    return diff == 0;
}

// The comma-separated items of one Sec-WebSocket-Protocol header, each py_strip'ed (app.py:182-183)
std::vector<std::string> protocol_items(const std::string & header) {
    std::vector<std::string> out;
    size_t pos = 0;
    for (;;) {
        const size_t comma = header.find(',', pos);
        const size_t end = comma == std::string::npos ? header.size() : comma;
        out.push_back(eb::py_strip(header.substr(pos, end - pos)));
        if (comma == std::string::npos) {
            break;
        }
        pos = comma + 1;
    }
    return out;
}

// app.py:177-186, plan §4.3.3: a "bearer " Authorization header is final even when empty or wrong; else
// the first "token." subprotocol item; else empty.  No Origin check, no query token.
std::string extract_token(const httplib::Request & req) {
    const std::string auth = req.get_header_value("Authorization");
    if (starts_with_bearer(auth)) {
        return eb::py_strip(auth.substr(7));
    }
    for (const std::string & item : protocol_items(req.get_header_value("Sec-WebSocket-Protocol"))) {
        if (item.rfind("token.", 0) == 0) {
            return eb::py_strip(item.substr(6));
        }
    }
    return std::string();
}

// app.py:194-225: names, presence and lengths only, never a value (§4.1.4)
std::string auth_diagnostics(const httplib::Request & req) {
    const std::string auth = req.get_header_value("Authorization");
    const std::string protocols = req.get_header_value("Sec-WebSocket-Protocol");
    const char * source = "none";
    if (starts_with_bearer(auth)) {
        source = "bearer";
    } else {
        for (const std::string & item : protocol_items(protocols)) {
            if (item.rfind("token.", 0) == 0) {
                source = "subprotocol";
                break;
            }
        }
    }
    auto present = [&req](const char * name) { return req.get_header_value(name).empty() ? "no" : "yes"; };
    char buf[320];
    snprintf(buf, sizeof buf,
             "auth=%s auth_len=%zu subprotocol_len=%zu origin=%s ua=%s device=%s tailscale_user=%s xff=%s", source,
             auth.size(), protocols.size(), present("Origin"), present("User-Agent"), present("X-Device-Id"),
             present("Tailscale-User-Login"), present("X-Forwarded-For"));
    return buf;
}

Json worker_json(const eb::WorkerStatus & w) {
    Json j = Json::object();
    j["ok"] = w.state == eb::LoadState::Loaded;
    j["state"] = eb::load_state_name(w.state);
    j["model"] = w.model;
    if (!w.mmproj.empty()) {
        j["mmproj"] = w.mmproj;
    }
    j["load_s"] = round2(w.load_s);
    if (w.load_error.empty()) {
        j["load_error"] = nullptr;
    } else {
        j["load_error"] = w.load_error;
    }
    j["vram_mb"] = w.vram_mb;
    return j;
}

Json string_array(const std::vector<std::string> & v) {
    Json a = Json::array();
    for (const std::string & s : v) {
        a.push_back(s);
    }
    return a;
}

struct MemoryMaintState {
    std::mutex mu;
    std::condition_variable cv;
    bool stop = false;
    bool sleep_requested = false;
    bool sleep_running = false;
};

void add_routes(httplib::Server & svr, eb::GatewayContext & gw, MemoryMaintState & maint) {
    // §4.2.  Every HTTP handler reads atomics, the published status snapshot or the leaf holder lock: no
    // engine call, no Session::mu, so they answer within the < 3 s rule during turns (test_http.py:349).
    svr.Get("/healthz", [&gw](const httplib::Request &, httplib::Response & res) {
        // app.py:301-325 minus the backend strings (CHG, not frozen)
        Json j = Json::object();
        j["ok"] = true;
        j["service"] = kService;
        j["version"] = kVersion;
        j["pid"] = eb::current_pid();
        j["uptime_s"] = round1(uptime_s(gw));
        j["rss_mb"] = rss_mb();
        const std::shared_ptr<eb::Session> active = gw.slot.holder();
        if (active) {
            Json a = Json::object();
            a["session_id"] = active->session_id();
            a["device_id"] = active->device_id();
            a["created"] = active->created();
            a["closed"] = active->closed();
            j["active"] = std::move(a);
        } else {
            j["active"] = nullptr;
        }
        if (gw.settings.fault_inject != eb::FaultInject::None) {
            j["fault_inject"] = eb::fault_inject_name(gw.settings.fault_inject);  // §3.4, test only
        }
        reply_json(res, j);
    });

    svr.Get("/readyz", [&gw](const httplib::Request &, httplib::Response & res) {
        // app.py:327-345; cached state only, no CUDA call per request
        const std::shared_ptr<const eb::ReadyStatus> st = gw.status();
        const bool ok = gw.ready.load() && st->all_loaded();
        Json workers = Json::object();
        workers["asr"] = worker_json(st->asr);
        Json tts = worker_json(st->tts);
        tts["voices"] = string_array(st->voices);
        tts["voices_failed"] = string_array(st->voices_failed);
        workers["tts"] = std::move(tts);
        workers["vad"] = worker_json(st->vad);
        if (st->preempt_enabled) {
            // Phase 4 (D7, CHG-12): {ok, state, model, load_s, load_error, vram_mb}; absent with PREEMPT=0, so
            // the JSON shape is then Phase 3's
            workers["preempt"] = worker_json(st->preempt);
        }
        {
            Json mk = worker_json(st->memkernel);
            mk["version"] = st->memkernel_version.empty() ? std::string(MK_VERSION_STRING) : st->memkernel_version;
            if (gw.memory) {
                const eb::MemoryStatus ms = gw.memory->status();
                mk["models_ready"] = ms.models_ready;
                mk["store_state"] = ms.store_state;
                mk["pressure"] = round2(ms.pressure);
                mk["pending_queue"] = (uint64_t) ms.pending_queue;
                if (!ms.load_error.empty()) {
                    mk["load_error"] = ms.load_error;
                }
            } else {
                mk["models_ready"] = st->memkernel_models_ready;
                mk["store_state"] = st->memkernel_store_state;
                mk["pressure"] = 0.0;
                mk["pending_queue"] = 0;
            }
            workers["memkernel"] = std::move(mk);
        }
        Json j = Json::object();
        j["ok"] = ok;
        j["service"] = kService;
        j["version"] = kVersion;
        j["uptime_s"] = round1(uptime_s(gw));
        j["workers"] = std::move(workers);
        if (st->gpu.measured) {
            Json g = Json::object();
            g["device"] = st->gpu.device;
            g["total_mb"] = st->gpu.total_mb;
            g["used_mb"] = std::max(0, st->gpu.total_mb - st->gpu.free_mb);
            g["free_mb"] = st->gpu.free_mb;
            j["gpu"] = std::move(g);
        } else {
            j["gpu"] = nullptr;
        }
        reply_json(res, j, ok ? 200 : 503);
    });

    svr.Get("/metrics", [&gw](const httplib::Request &, httplib::Response & res) {
        // app.py:347-388 minus the GPU and ASR-health series (DROP, not frozen).  The five core series are
        // byte for byte Phase 3's; then the four Phase 4 counter families (D5, CHG-11), the same shape with
        // PREEMPT=1 and PREEMPT=0, every label value printed from process start (zeros included).
        std::string body;
        appendf(body,
                "# HELP echobridge_up Gateway process is serving.\n"
                "# TYPE echobridge_up gauge\n"
                "echobridge_up 1\n"
                "# HELP echobridge_uptime_seconds Gateway process uptime.\n"
                "# TYPE echobridge_uptime_seconds gauge\n"
                "echobridge_uptime_seconds %.1f\n"
                "# HELP echobridge_rss_mb Gateway resident set size.\n"
                "# TYPE echobridge_rss_mb gauge\n"
                "echobridge_rss_mb %.1f\n"
                "# HELP echobridge_active_session Active device session (0/1).\n"
                "# TYPE echobridge_active_session gauge\n"
                "echobridge_active_session %d\n"
                "# HELP echobridge_info Static build information.\n"
                "# TYPE echobridge_info gauge\n"
                "echobridge_info{version=\"%s\"} 1\n",
                uptime_s(gw), rss_mb(), gw.slot.holder() ? 1 : 0, kVersion);
        // Memory order (A7, session.h GatewayCounters): the six phrases with acquire first, then the rest
        // relaxed, so a turn whose phrases increment is seen also shows its dedup, dead_air and llm_streams.
        // No lock and no engine call (the rule above).
        const eb::GatewayCounters & c = gw.counters;
        unsigned long long phrases[eb::kPhraseOutcomes];
        for (int i = 0; i < eb::kPhraseOutcomes; ++i) {
            phrases[i] = (unsigned long long) c.phrases[i].load(std::memory_order_acquire);
        }
        unsigned long long dedup[eb::kDedupOutcomes];
        for (int i = 0; i < eb::kDedupOutcomes; ++i) {
            dedup[i] = (unsigned long long) c.dedup[i].load(std::memory_order_relaxed);
        }
        unsigned long long dead_air[eb::kDeadAirClasses];
        for (int i = 0; i < eb::kDeadAirClasses; ++i) {
            dead_air[i] = (unsigned long long) c.dead_air[i].load(std::memory_order_relaxed);
        }
        const unsigned long long streams = (unsigned long long) c.llm_streams.load(std::memory_order_relaxed);
        body += "# HELP echobridge_preempt_phrases_total Voice turns by pre-emptive phrase outcome.\n"
                "# TYPE echobridge_preempt_phrases_total counter\n";
        for (int i = 0; i < eb::kPhraseOutcomes; ++i) {
            appendf(body, "echobridge_preempt_phrases_total{outcome=\"%s\"} %llu\n",
                    eb::phrase_outcome_name((eb::PhraseOutcome) i), phrases[i]);
        }
        body += "# HELP echobridge_preempt_dedup_total Hop-0 replies after a spoken phrase, by dedup outcome.\n"
                "# TYPE echobridge_preempt_dedup_total counter\n";
        for (int i = 0; i < eb::kDedupOutcomes; ++i) {
            if ((eb::DedupOutcome) i == eb::DedupOutcome::None) {
                continue;  // never incremented, never exported
            }
            appendf(body, "echobridge_preempt_dedup_total{outcome=\"%s\"} %llu\n",
                    eb::dedup_outcome_name((eb::DedupOutcome) i), dedup[i]);
        }
        body += "# HELP echobridge_dead_air_spans_total Server-detected hop-0 dead-air spans by class (frame holes "
                ">= 300 ms).\n"
                "# TYPE echobridge_dead_air_spans_total counter\n";
        for (int i = 0; i < eb::kDeadAirClasses; ++i) {
            appendf(body, "echobridge_dead_air_spans_total{class=\"%s\"} %llu\n",
                    eb::dead_air_class_name((eb::DeadAirClass) i), dead_air[i]);
        }
        body += "# HELP echobridge_llm_streams_total Cloud chat streams started.\n"
                "# TYPE echobridge_llm_streams_total counter\n";
        appendf(body, "echobridge_llm_streams_total %llu\n", streams);
        {
            const eb::MemoryMetrics mm = gw.memory ? gw.memory->metrics() : eb::MemoryMetrics{};
            const double hit_ratio = mm.recall_total > 0 ? (double) mm.recall_cache_hits / (double) mm.recall_total : 0.0;
            appendf(body,
                    "# HELP echobridge_memkernel_recall_total MemKernel recall calls.\n"
                    "# TYPE echobridge_memkernel_recall_total counter\n"
                    "echobridge_memkernel_recall_total %llu\n"
                    "# HELP echobridge_memkernel_recall_cache_hits_total MemKernel recall prefetch cache hits.\n"
                    "# TYPE echobridge_memkernel_recall_cache_hits_total counter\n"
                    "echobridge_memkernel_recall_cache_hits_total %llu\n"
                    "# HELP echobridge_memkernel_recall_cache_hit_ratio MemKernel recall prefetch cache hit ratio.\n"
                    "# TYPE echobridge_memkernel_recall_cache_hit_ratio gauge\n"
                    "echobridge_memkernel_recall_cache_hit_ratio %.4f\n"
                    "# HELP echobridge_memkernel_recall_errors_total MemKernel recall errors.\n"
                    "# TYPE echobridge_memkernel_recall_errors_total counter\n"
                    "echobridge_memkernel_recall_errors_total %llu\n"
                    "# HELP echobridge_memkernel_recall_latency_ms MemKernel recall latency quantiles (ms).\n"
                    "# TYPE echobridge_memkernel_recall_latency_ms gauge\n"
                    "echobridge_memkernel_recall_latency_ms{quantile=\"0.5\"} %.2f\n"
                    "echobridge_memkernel_recall_latency_ms{quantile=\"0.95\"} %.2f\n"
                    "# HELP echobridge_memkernel_pause_total MemKernel cooperative GPU pause calls.\n"
                    "# TYPE echobridge_memkernel_pause_total counter\n"
                    "echobridge_memkernel_pause_total %llu\n"
                    "# HELP echobridge_memkernel_pause_ms_total Cumulative MemKernel pause latency (ms).\n"
                    "# TYPE echobridge_memkernel_pause_ms_total counter\n"
                    "echobridge_memkernel_pause_ms_total %.2f\n"
                    "# HELP echobridge_memkernel_pause_latency_ms MemKernel pause latency quantiles (ms).\n"
                    "# TYPE echobridge_memkernel_pause_latency_ms gauge\n"
                    "echobridge_memkernel_pause_latency_ms{quantile=\"0.5\"} %.2f\n"
                    "echobridge_memkernel_pause_latency_ms{quantile=\"0.95\"} %.2f\n"
                    "# HELP echobridge_memkernel_pending_queue MemKernel background write queue depth.\n"
                    "# TYPE echobridge_memkernel_pending_queue gauge\n"
                    "echobridge_memkernel_pending_queue %llu\n"
                    "# HELP echobridge_memkernel_store_pressure MemKernel store capacity pressure (0..1).\n"
                    "# TYPE echobridge_memkernel_store_pressure gauge\n"
                    "echobridge_memkernel_store_pressure %.4f\n"
                    "# HELP echobridge_memkernel_write_llm_errors_total MemKernel background write-path LLM errors.\n"
                    "# TYPE echobridge_memkernel_write_llm_errors_total counter\n"
                    "echobridge_memkernel_write_llm_errors_total %llu\n",
                    (unsigned long long) mm.recall_total, (unsigned long long) mm.recall_cache_hits, hit_ratio,
                    (unsigned long long) mm.recall_errors, mm.recall_p50_ms, mm.recall_p95_ms,
                    (unsigned long long) mm.pause_total, mm.pause_ms_sum, mm.pause_p50_ms, mm.pause_p95_ms,
                    (unsigned long long) mm.pending_queue, mm.store_pressure,
                    (unsigned long long) mm.write_llm_errors);
        }
        res.status = 200;
        res.set_content(body, "text/plain; charset=utf-8");
    });

    svr.Get("/voices", [&gw](const httplib::Request & req, httplib::Response & res) {
        // app.py:390-403
        const std::string auth = req.get_header_value("Authorization");
        const std::string token = starts_with_bearer(auth) ? eb::py_strip(auth.substr(7)) : std::string();
        if (token.empty() || !ct_equal(token, gw.settings.token)) {
            EB_LOGW(kTag, "rejecting unauthorized voices request from %s:%d", req.remote_addr.c_str(), req.remote_port);
            Json j = Json::object();
            j["error"] = "unauthorized";
            res.set_header("WWW-Authenticate", "Bearer");
            reply_json(res, j, 401);
            return;
        }
        reply_json(res, gw.voices.public_json());
    });

    svr.Post("/memory/sleep", [&gw, &maint](const httplib::Request & req, httplib::Response & res) {
        const std::string auth = req.get_header_value("Authorization");
        const std::string token = starts_with_bearer(auth) ? eb::py_strip(auth.substr(7)) : std::string();
        if (token.empty() || !ct_equal(token, gw.settings.token)) {
            EB_LOGW(kTag, "rejecting unauthorized memory/sleep request from %s:%d", req.remote_addr.c_str(),
                    req.remote_port);
            Json j = Json::object();
            j["error"] = "unauthorized";
            res.set_header("WWW-Authenticate", "Bearer");
            reply_json(res, j, 401);
            return;
        }
        if (!gw.ready.load() || gw.shutting_down.load() || !gw.memory || !gw.memory->ready()) {
            Json j = Json::object();
            j["ok"] = false;
            j["error"] = "memory not ready";
            reply_json(res, j, 503);
            return;
        }
        if (gw.slot.holder() != nullptr) {
            Json j = Json::object();
            j["ok"] = false;
            j["error"] = "active voice session";
            reply_json(res, j, 409);
            return;
        }
        bool already = false;
        {
            std::lock_guard<std::mutex> lk(maint.mu);
            if (maint.sleep_requested || maint.sleep_running) {
                already = true;
            } else {
                maint.sleep_requested = true;
            }
        }
        if (!already) {
            maint.cv.notify_all();
            EB_LOGI(kTag, "memory sleep scheduled via POST /memory/sleep from %s:%d", req.remote_addr.c_str(),
                    req.remote_port);
        }
        Json j = Json::object();
        j["ok"] = true;
        j["status"] = already ? "already_running" : "scheduled";
        reply_json(res, j, 202);
    });

    svr.Get("/", [](const httplib::Request &, httplib::Response & res) {
        // app.py:405-417; no /probe (§5)
        Json j = Json::object();
        j["name"] = "EchoBridge";
        j["version"] = kVersion;
        j["ws"] = kWsPath;
        j["voices"] = "/voices";
        j["health"] = "/healthz";
        j["ready"] = "/readyz";
        j["metrics"] = "/metrics";
        j["probe"] = nullptr;
        reply_json(res, j);
    });

    // §4.3.2: runs for upgrade requests before WS route matching (httplib.cpp:11146), and inside routing()
    // for every other request, which it leaves alone.  An answer here goes out as the HTTP response,
    // before any 101 and with the slot untouched.
    svr.set_pre_routing_handler([&gw](const httplib::Request & req, httplib::Response & res) {
        if (!httplib::detail::is_websocket_upgrade(req)) {
            return httplib::Server::HandlerResponse::Unhandled;
        }
        if (req.path != kWsPath) {
            // An upgrade on any other path is refused (Starlette has no websocket route there: 403).  Left
            // Unhandled, httplib would pass it on to normal routing and GET / would answer it with 200.
            res.status = 404;
            return httplib::Server::HandlerResponse::Handled;
        }
        if (!gw.ready.load() || gw.shutting_down.load()) {
            Json j = Json::object();
            j["error"] = "not ready";
            reply_json(res, j, 503);
            return httplib::Server::HandlerResponse::Handled;
        }
        const std::string token = extract_token(req);
        if (token.empty() || !ct_equal(token, gw.settings.token)) {
            EB_LOGW(kTag, "rejecting unauthorized websocket from %s:%d path=%s %s", req.remote_addr.c_str(),
                    req.remote_port, req.path.c_str(), auth_diagnostics(req).c_str());
            Json j = Json::object();
            j["error"] = "unauthorized";
            reply_json(res, j, 403);
            return httplib::Server::HandlerResponse::Handled;
        }
        return httplib::Server::HandlerResponse::Unhandled;
    });

    svr.WebSocket(
        kWsPath,
        [&gw](const httplib::Request & req, httplib::ws::WebSocket & ws) {
            // app.py:428-480, after the 101.  Holds this pool thread for the connection's lifetime.
            try {
                EB_LOGI(kTag, "accepted websocket from %s:%d path=%s %s", req.remote_addr.c_str(), req.remote_port,
                        req.path.c_str(), auth_diagnostics(req).c_str());
                // §4.3.5: X-Device-Id, else the (last) ?device_id=, else "unknown"
                std::string device = req.get_header_value("X-Device-Id");
                if (device.empty()) {
                    const size_t n = req.get_param_value_count("device_id");
                    if (n > 0) {
                        device = req.get_param_value("device_id", n - 1);
                    }
                }
                if (device.empty()) {
                    device = "unknown";
                }
                std::shared_ptr<eb::Session> s = eb::Session::create(gw, ws, device);
                if (gw.slot.acquire(s) == eb::DeviceSlot::Acquire::Busy) {
                    ws.close(static_cast<httplib::ws::CloseStatus>(1013), "busy");  // no events (§4.3.6)
                    return;
                }
                // a signal that came between the upgrade and acquire found no session to close (§4.12)
                if (gw.shutting_down.load()) {
                    s->close("shutdown", 1012);
                }
                if (gw.ready.load() && gw.memory) {
                    gw.memory->begin_connection();
                }
                s->run();
            } catch (const std::exception & e) {
                EB_LOGE(kTag, "websocket handler failed: %s", e.what());
            }
        },
        [](const std::vector<std::string> & protocols) -> std::string {
            // app.py:189-191, §4.3.4: "echobridge" if offered (items arrive trimmed); never a token.* item
            for (const std::string & p : protocols) {
                if (eb::py_strip(p) == "echobridge") {
                    return "echobridge";
                }
            }
            return std::string();
        });
}

// ---- loader (§2.1; §4.2 /readyz; §4.9.3 pins; §4.11 voices) ------------------------------------------

std::string file_error(const std::string & path, const char * key) {
    if (path.empty()) {
        return std::string(key) + " is empty";
    }
    if (!eb::platform_file_exists(path)) {
        return std::string("file not found (") + key + ")";
    }
    if (!eb::platform_is_regular_file(path)) {
        return std::string("not a regular file (") + key + ")";
    }
    return std::string();
}

size_t device_free(ggml_backend_dev_t dev, size_t * total = nullptr) {
    size_t free = 0, tot = 0;
    if (dev) {
        ggml_backend_dev_memory(dev, &free, &tot);
    }
    if (total) {
        *total = tot;
    }
    return free;
}

int mib_used(size_t free_before, size_t free_after) {
    return free_before > free_after ? (int) ((free_before - free_after) / (1024 * 1024)) : 0;
}

const char * codes_source_name(eb::VoiceCodesSource s) {
    switch (s) {
        case eb::VoiceCodesSource::Stored: return "stored";
        case eb::VoiceCodesSource::Cache: return "cache";
        case eb::VoiceCodesSource::Encoded: return "encoded";
        default: return "failed";
    }
}

void load_tts(eb::GatewayContext & gw, eb::ReadyStatus & st, ggml_backend_dev_t gpu,
              const eb::StreamPriorities & prios) {
    const eb::Settings & s = gw.settings;
    eb::TtsParams tp;
    tp.talker_path = s.tts_talker_gguf;
    tp.mmproj_path = s.tts_mmproj_gguf;
    tp.max_frames = s.tts_max_new_tokens;
    tp.ramp = s.tts_codec_chunk_ramp;
    auto tts = std::make_unique<eb::Tts>();
    const size_t f0 = device_free(gpu);
    const auto t0 = Clock::now();
    const bool ok = tts->load(tp);
    st.tts.vram_mb = gpu ? mib_used(f0, device_free(gpu)) : 0;
    if (!ok) {
        st.tts.load_s = seconds_since(t0);
        st.tts.state = eb::LoadState::Failed;
        st.tts.load_error = "Tts::load failed";
        return;
    }
    if (prios.supported) {
        tts->set_stream_priorities(prios.tts_first, prios.tts_continue);
    }
    const std::vector<eb::VoiceSpec> & voices = gw.voices.voices();
    if (voices.empty()) {
        st.tts.load_s = seconds_since(t0);
        st.tts.state = eb::LoadState::Failed;
        st.tts.load_error = "no usable voice in the registry";
        return;
    }
    const std::string default_id = gw.voices.default_id();
    auto worker = std::make_unique<eb::TtsWorker>(std::move(tts), default_id,
                                                  s.fault_inject == eb::FaultInject::TtsFail);
    // §4.11.2-3: codes per voice; a voice that has none or does not fit stays listed in voices_failed and
    // synthesizes with the default voice
    eb::VoiceCodesOptions opt;
    opt.mmproj_path = s.tts_mmproj_gguf;
    std::set<std::string> added;
    for (const eb::VoiceSpec & v : voices) {
        if (gw.shutting_down.load()) {
            break;
        }
        eb::VoiceCodes vc = eb::voice_codes_for(&worker->tts(), v, opt);
        if (vc.source == eb::VoiceCodesSource::Failed) {
            EB_LOGW(kTag, "voice %s: no codes (%s)", v.id.c_str(), vc.error.c_str());
            continue;
        }
        std::string why;
        if (!eb::voice_fits(vc.voice, tp, &why)) {
            EB_LOGW(kTag, "voice %s does not fit n_ctx: %s", v.id.c_str(), why.c_str());
            continue;
        }
        if (!worker->tts().add_voice(vc.voice)) {
            EB_LOGW(kTag, "voice %s: add_voice failed", v.id.c_str());
            continue;
        }
        EB_LOGI(kTag, "voice %s codes=%s ref_frames=%d ms=%.0f", v.id.c_str(), codes_source_name(vc.source),
                vc.ref_frames, vc.ms);
        added.insert(v.id);
    }
    // §4.9.3: pin the greeting for every usable voice before ready, default first (its first call is also
    // the graph warm-up)
    std::vector<std::string> order;
    if (added.count(default_id)) {
        order.push_back(default_id);
    }
    for (const eb::VoiceSpec & v : voices) {
        if (v.id != default_id && added.count(v.id)) {
            order.push_back(v.id);
        }
    }
    // Greeting check (var/bench/phase9/p3_tts_greeting/REPORT.md): about 7 % of the renderings of kGreeting have a
    // first clause Silero does not take for speech (sampling, as in the HF reference), so a listener's VAD splits or
    // drops it; such a rendering, or one that hit the frame cap instead of the codec EOS, is synthesized again, up to
    // kPinAttempts times.  The VAD is loaded before the TTS (loader_main); without it the pin is unchecked.
    constexpr int kPinAttempts = 3;
    eb::TtsWorker::PinCheck check;
    if (st.vad.state == eb::LoadState::Loaded) {
        const eb::VadParams vp = eb::VadParams::from(s);
        check = [&gw, vp](const std::vector<int16_t> & pcm, const eb::TtsStats & ts, std::string * why) {
            if (gw.shutting_down.load()) {
                return true;  // shutting down: no further syntheses (the loader stops after this voice)
            }
            if (!ts.eos) {
                *why = "no codec EOS (frame cap)";
                return false;
            }
            const eb::UtteranceCheck c = eb::check_one_utterance(gw.silero, vp, pcm.data(), pcm.size());
            *why = c.why;
            return c.ok;
        };
    }
    std::set<std::string> pinned;
    for (const std::string & id : order) {
        if (gw.shutting_down.load()) {
            break;
        }
        eb::TtsStats ts;
        if (worker->pin_greeting(id, &ts, check, kPinAttempts)) {
            pinned.insert(id);
            EB_LOGI(kTag, "greeting pinned voice=%s first_chunk_ms=%.1f total_ms=%.1f", id.c_str(), ts.first_chunk_ms,
                    ts.total_ms);
        } else {
            EB_LOGW(kTag, "greeting pin failed voice=%s", id.c_str());
        }
    }
    st.voices.clear();
    st.voices_failed.clear();
    if (pinned.count(default_id)) {
        st.voices.push_back(default_id);
    }
    for (const eb::VoiceSpec & v : voices) {
        if (v.id == default_id && pinned.count(v.id)) {
            continue;
        }
        (pinned.count(v.id) ? st.voices : st.voices_failed).push_back(v.id);
    }
    st.tts.load_s = seconds_since(t0);
    if (!pinned.count(default_id)) {
        // §4.11.3: a failed default voice keeps the gateway unready (unless shutdown cut the load short)
        if (!gw.shutting_down.load()) {
            st.tts.state = eb::LoadState::Failed;
            st.tts.load_error = "default voice " + default_id + " failed";
        }
    } else if (!gw.shutting_down.load()) {
        worker->start();
        st.tts.state = eb::LoadState::Loaded;
    }
    gw.tts = std::move(worker);
}

void loader_main(eb::GatewayContext & gw) {
    const eb::Settings & s = gw.settings;
    const auto t_start = Clock::now();
    eb::ReadyStatus st = *gw.status();
    auto stopping = [&gw] { return gw.shutting_down.load(); };

    // Missing files fail their worker before anything is loaded, so a missing model never touches the GPU
    std::string vad_err = file_error(s.vad_gguf, "ECHOBRIDGE_VAD_GGUF");
    std::string asr_err = file_error(s.asr_gguf, "ECHOBRIDGE_ASR_GGUF");
    if (asr_err.empty()) {
        asr_err = file_error(s.asr_mmproj_gguf, "ECHOBRIDGE_ASR_MMPROJ_GGUF");
    }
    std::string tts_err = file_error(s.tts_talker_gguf, "ECHOBRIDGE_TTS_TALKER_GGUF");
    if (tts_err.empty()) {
        tts_err = file_error(s.tts_mmproj_gguf, "ECHOBRIDGE_TTS_MMPROJ_GGUF");
    }
    // Phase 4 (D7): a missing preempt GGUF fails its worker (503) before anything is loaded
    const std::string preempt_err = s.preempt ? file_error(s.preempt_gguf, "ECHOBRIDGE_PREEMPT_GGUF") : std::string();

    // The first device query creates the CUDA context (≈ 236-250 MiB, PHASE9.md:428, 593); vram_mb is
    // measured after it, so it excludes the context (§4.2)
    ggml_backend_dev_t gpu = nullptr;
    eb::StreamPriorities prios;
    if (asr_err.empty() || tts_err.empty() || (s.preempt && preempt_err.empty())) {
        eb::backend_init_once();
        gpu = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_GPU);
        if (gpu) {
            size_t total = 0;
            const size_t free = device_free(gpu, &total);
            EB_LOGI(kTag, "gpu %s: free %zu MiB of %zu MiB", ggml_backend_dev_description(gpu), free >> 20, total >> 20);
            prios = eb::query_stream_priorities();
            if (prios.supported) {
                EB_LOGI(kTag,
                        "cuda stream priorities range=[%d..%d] asr_final=%d preempt=%d tts_first=%d tts_continue=%d "
                        "asr_spec=%d",
                        prios.greatest, prios.least, prios.asr_final, prios.preempt, prios.tts_first,
                        prios.tts_continue, prios.asr_speculative);
            }
        } else {
            EB_LOGW(kTag, "no GPU device found");
        }
    }

    // VAD (CPU)
    if (stopping()) {
        return;
    }
    if (!vad_err.empty()) {
        st.vad.state = eb::LoadState::Failed;
        st.vad.load_error = vad_err;
    } else {
        const auto t0 = Clock::now();
        const bool ok = gw.silero.load(s.vad_gguf);
        st.vad.load_s = seconds_since(t0);
        st.vad.state = ok ? eb::LoadState::Loaded : eb::LoadState::Failed;
        if (!ok) {
            st.vad.load_error = "SileroNet::load failed";
        }
    }
    gw.publish_status(st);

    // ASR
    if (stopping()) {
        return;
    }
    if (!asr_err.empty()) {
        st.asr.state = eb::LoadState::Failed;
        st.asr.load_error = asr_err;
    } else {
        eb::AsrParams p;
        p.model_path = s.asr_gguf;
        p.mmproj_path = s.asr_mmproj_gguf;
        p.max_new_tokens = s.asr_max_new_tokens;
        auto asr = std::make_unique<eb::Asr>();
        const size_t f0 = device_free(gpu);
        const auto t0 = Clock::now();
        const bool ok = asr->load(p);
        st.asr.load_s = seconds_since(t0);
        st.asr.vram_mb = gpu ? mib_used(f0, device_free(gpu)) : 0;
        if (ok) {
            if (prios.supported) {
                // Explicitly bind ASR's per-backend CUDA stream priority at load time so it is
                // immune to process-wide ggml_backend_cuda_set_stream_priority(MK_GPU_PRIO_LOW).
                asr->set_stream_priority(prios.asr_final);
            }
            gw.asr = std::move(asr);
            // Phase 4 (D1): no early callback (the speculative cloud start is gone); AsrStream's own early
            // pass stays, and a default-constructed EarlyFn is never called.
            // Phase 5: bind 5-tier hardware CUDA stream priorities (ASR final vs speculative/partial).
            eb::AsrStreamParams sp;
            if (prios.supported) {
                sp.use_stream_priority = true;
                sp.prio_final = prios.asr_final;
                sp.prio_speculative = prios.asr_speculative;
            }
            gw.asr_stream = std::make_unique<eb::AsrStream>(*gw.asr, sp);
            // Phase 1 MemKernel read path: trigger non-blocking speculative prefetch on every
            // ASR partial and early result while the user is speaking.
            gw.asr_stream->set_partial_callback([&gw](const std::string & text, const std::vector<int32_t> &) {
                if (!gw.memory || !gw.memory->ready() || gw.settings.fault_inject == eb::FaultInject::AsrEmpty) {
                    return;
                }
                const std::string clean = eb::py_strip(text);
                if (!clean.empty() && eb::has_speakable(clean)) {
                    gw.memory->prefetch(clean);
                }
            });
            gw.asr_stream->set_early_callback([&gw](uint64_t, const eb::AsrResult & res) {
                if (!gw.memory || !gw.memory->ready() || gw.settings.fault_inject == eb::FaultInject::AsrEmpty) {
                    return;
                }
                const std::string clean = eb::py_strip(res.text);
                if (!clean.empty() && eb::has_speakable(clean)) {
                    gw.memory->prefetch(clean);
                }
            });
            st.asr.state = eb::LoadState::Loaded;
        } else {
            st.asr.state = eb::LoadState::Failed;
            st.asr.load_error = "Asr::load failed";
        }
    }
    gw.publish_status(st);

    // TTS + voices + pins
    if (stopping()) {
        return;
    }
    if (!tts_err.empty()) {
        st.tts.state = eb::LoadState::Failed;
        st.tts.load_error = tts_err;
    } else {
        load_tts(gw, st, gpu, prios);
    }
    gw.publish_status(st);

    // Preempt (Phase 4, D7): after TTS and the pins, so vram_mb is this model alone (both warm-up passes
    // included, plan §5).  Not interruptible: SIGINT during it waits for its end (≈ 0.5 s warm), or the
    // main thread's kLoaderGraceMs rule ends the process (a cold load from the HDD-backed disk).
    if (stopping()) {
        return;
    }
    if (s.preempt) {
        if (!preempt_err.empty()) {
            st.preempt.state = eb::LoadState::Failed;
            st.preempt.load_error = preempt_err;
            EB_LOGE(kTag, "preempt load failed: %s", preempt_err.c_str());
        } else {
            const size_t f0 = device_free(gpu);
            const auto t0 = Clock::now();
            std::string err;
            bool ok = false;
            std::unique_ptr<eb::Preempt> p;
            try {
                p = std::make_unique<eb::Preempt>();
                eb::PreemptParams pp;  // the explicit context sizes (F46): n_ctx 2048, n_batch/n_ubatch 512, n_outputs_max 1
                pp.model_path = s.preempt_gguf;
                ok = p->load(pp, &err);  // warm-up included (max-length prompt, then a typical one)
            } catch (const std::exception & e) {
                ok = false;
                err = e.what();
            } catch (...) {
                ok = false;
                err = "exception";
            }
            st.preempt.load_s = seconds_since(t0);
            st.preempt.vram_mb = gpu ? mib_used(f0, device_free(gpu)) : 0;  // the ASR/TTS pattern
            if (ok && p) {
                if (prios.supported) {
                    p->set_stream_priority(prios.preempt);
                }
                const eb::PreemptInfo info = p->info();
                gw.preempt = std::move(p);
                st.preempt.state = eb::LoadState::Loaded;
                EB_LOGI(kTag, "preempt loaded model=%s load_s=%.2f vram_mb=%d model_mib=%.1f n_ctx=%d n_batch=%d "
                        "n_ubatch=%d n_outputs_max=%d warmup_ms=%.1f", s.preempt_gguf.c_str(), st.preempt.load_s,
                        st.preempt.vram_mb, (double) info.model_bytes / (1024.0 * 1024.0), info.n_ctx, info.n_batch,
                        info.n_ubatch, info.n_outputs_max, info.warmup_ms);
            } else {
                st.preempt.state = eb::LoadState::Failed;
                st.preempt.load_error = "Preempt::load failed: " + err;
                EB_LOGE(kTag, "preempt load failed: %s", err.c_str());
            }
        }
        gw.publish_status(st);
    }

    // MemKernel v1.0.0: loaded AFTER ASR, TTS, and Preempt have each bound their per-backend CUDA
    // stream priorities, so mk_session_set_gpu_priority(MK_GPU_PRIO_LOW) affects only MemKernel.
    // Fault-isolated: any failure is recorded in /readyz while voice dialog degrades to no-memory.
    if (stopping()) {
        return;
    }
    {
        auto mem = std::make_unique<eb::MemoryEngine>();
        const size_t f0 = device_free(gpu);
        const auto t0 = Clock::now();
        std::string mk_err;
        const bool ok = mem->load(s, &mk_err);
        st.memkernel.load_s = seconds_since(t0);
        st.memkernel.vram_mb = gpu ? mib_used(f0, device_free(gpu)) : 0;
        const eb::MemoryStatus ms = mem->status();
        st.memkernel_version = ms.version;
        st.memkernel_models_ready = ms.models_ready;
        st.memkernel_store_state = ms.store_state;
        if (ok) {
            st.memkernel.state = eb::LoadState::Loaded;
            st.memkernel.load_error = ms.load_error;
        } else {
            st.memkernel.state = eb::LoadState::Failed;
            st.memkernel.load_error = mk_err;
            EB_LOGW(kTag, "memkernel unavailable (voice dialog will run without memory): %s", mk_err.c_str());
        }
        gw.memory = std::move(mem);
        gw.publish_status(st);
    }

    if (stopping()) {
        return;
    }
    if (!st.all_loaded()) {
        EB_LOGW(kTag, "not ready: asr=%s tts=%s vad=%s preempt=%s", eb::load_state_name(st.asr.state),
                eb::load_state_name(st.tts.state), eb::load_state_name(st.vad.state),
                st.preempt_enabled ? eb::load_state_name(st.preempt.state) : "off");
        return;
    }
    if (gpu) {
        size_t total = 0;
        const size_t free = device_free(gpu, &total);
        st.gpu.measured = true;
        st.gpu.device = ggml_backend_dev_description(gpu);
        st.gpu.total_mb = (int) (total >> 20);
        st.gpu.free_mb = (int) (free >> 20);
    }
    gw.publish_status(st);
    gw.ready.store(true);  // after every engine member is set (preempt included): readers check `ready` first
    char preempt_part[64];
    if (st.preempt_enabled) {
        snprintf(preempt_part, sizeof preempt_part, "preempt %.1f s %d MiB", st.preempt.load_s, st.preempt.vram_mb);
    } else {
        snprintf(preempt_part, sizeof preempt_part, "preempt off");
    }
    EB_LOGI(kTag, "ready in %.1f s (asr %.1f s %d MiB, tts %.1f s %d MiB, vad %.2f s, %s, memkernel %s %.1f s %d MiB)",
            seconds_since(t_start), st.asr.load_s, st.asr.vram_mb, st.tts.load_s, st.tts.vram_mb, st.vad.load_s,
            preempt_part, eb::load_state_name(st.memkernel.state), st.memkernel.load_s, st.memkernel.vram_mb);
}

// Optional systemd-style KEY=VALUE env file loader (--env-file PATH or ECHOBRIDGE_ENV_FILE).
// Existing process environment variables always win (overwrite = false). Never logs values.
bool load_env_file(const std::string & raw_path) {
    const std::string path = eb::expand_user(raw_path);
    std::ifstream f(path);
    if (!f) {
        fprintf(stderr, "echobridge-server: cannot open env file: %s\n", path.c_str());
        return false;
    }
    std::string line;
    while (std::getline(f, line)) {
        if (!line.empty() && line.back() == '\r') {
            line.pop_back();
        }
        const std::string trimmed = eb::py_strip(line);
        if (trimmed.empty() || trimmed[0] == '#') {
            continue;
        }
        const size_t eq = line.find('=');
        if (eq == std::string::npos || eq == 0) {
            continue;
        }
        const std::string key = eb::py_strip(line.substr(0, eq));
        if (key.empty() || key[0] == '#') {
            continue;
        }
        std::string val = line.substr(eq + 1);
        eb::set_env_var(key.c_str(), val.c_str(), false);
    }
    return true;
}

#ifdef _WIN32
HANDLE g_win_stop_event = nullptr;
std::atomic<int> g_win_ctrl_type{-1};

BOOL WINAPI win_console_ctrl_handler(DWORD ctrl_type) {
    switch (ctrl_type) {
        case CTRL_C_EVENT:
        case CTRL_BREAK_EVENT:
        case CTRL_CLOSE_EVENT:
        case CTRL_LOGOFF_EVENT:
        case CTRL_SHUTDOWN_EVENT:
            g_win_ctrl_type.store((int) ctrl_type);
            if (g_win_stop_event) {
                SetEvent(g_win_stop_event);
            }
            return TRUE;
        default:
            return FALSE;
    }
}
#endif

}  // namespace

int main(int argc, char ** argv) {
#ifdef _WIN32
    SetConsoleOutputCP(CP_UTF8);
    SetConsoleCP(CP_UTF8);
#endif
    // Parse optional --env-file PATH before reading env (handy on Windows without systemd EnvironmentFile=).
    std::string env_file_arg;
    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "--env-file") == 0 && i + 1 < argc) {
            env_file_arg = argv[++i];
        } else if (strncmp(argv[i], "--env-file=", 11) == 0) {
            env_file_arg = argv[i] + 11;
        } else if (strcmp(argv[i], "--version") == 0) {
            printf("echobridge-server %s\n", kVersion);
            return 0;
        } else if (strcmp(argv[i], "-h") == 0 || strcmp(argv[i], "--help") == 0) {
            printf("Usage: echobridge-server [--env-file PATH] [--version]\n");
            return 0;
        }
    }
    if (env_file_arg.empty()) {
        if (const char * ef = getenv("ECHOBRIDGE_ENV_FILE"); ef && *ef) {
            env_file_arg = ef;
        }
    }
    if (!env_file_arg.empty() && !load_env_file(env_file_arg)) {
        return 2;
    }

    // review R3: before any thread and any lookup (llm.h)
    const std::string res_options = eb::llm_process_init();
#ifdef _WIN32
    g_win_stop_event = CreateEventA(nullptr, TRUE, FALSE, nullptr);
    SetConsoleCtrlHandler(win_console_ctrl_handler, TRUE);
#else
    sigset_t sigs;
    sigemptyset(&sigs);
    sigaddset(&sigs, SIGINT);
    sigaddset(&sigs, SIGTERM);
    pthread_sigmask(SIG_BLOCK, &sigs, nullptr);  // inherited by every thread started below
#endif
    eb::ignore_sigpipe();

    eb::Settings settings;
    try {
        settings = eb::Settings::from_env(eb::Settings::Mode::Server);
    } catch (const eb::ConfigError & e) {
        fprintf(stderr, "echobridge-server: configuration error: %s\n", e.what());  // never a secret value
        return 2;
    }

    eb::GatewayContext gw(std::move(settings));
    const eb::Settings & s = gw.settings;
    // (Settings::from_env already logged a set FAULT_INJECT once at WARNING: PHASE9 §4.8, no second line here)
    gw.voices = eb::VoiceRegistry::load(s);  // before listen(), so /voices answers while models load
    {
        eb::ReadyStatus st;
        st.asr.model = s.asr_gguf;
        st.asr.mmproj = s.asr_mmproj_gguf;
        st.tts.model = s.tts_talker_gguf;
        st.tts.mmproj = s.tts_mmproj_gguf;
        st.vad.model = s.vad_gguf;
        st.preempt_enabled = s.preempt;  // Phase 4: false = no workers.preempt and not in all_loaded
        if (s.preempt) {
            st.preempt.model = s.preempt_gguf;
        }
        st.memkernel.model = s.memkernel_embed_gguf;
        st.memkernel.mmproj = s.memkernel_rerank_gguf;
        st.memkernel_version = MK_VERSION_STRING;
        gw.publish_status(std::move(st));
    }

    httplib::Server svr;
#ifndef _WIN32
    // Phase 5 (PHASE9 §4.8): httplib's default_socket_options sets only SO_REUSEPORT on Linux, which does not
    // cross TIME-WAIT left by a non-SO_REUSEPORT listener (e.g. Python cutover). Set SO_REUSEADDR too.
    svr.set_socket_options([](socket_t sock) {
        int yes = 1;
        setsockopt(sock, SOL_SOCKET, SO_REUSEADDR, reinterpret_cast<const char *>(&yes), sizeof(yes));
#ifdef SO_REUSEPORT
        setsockopt(sock, SOL_SOCKET, SO_REUSEPORT, reinterpret_cast<const char *>(&yes), sizeof(yes));
#endif
    });
#endif
    // §4.3.7: by default the first ping is at 20 s, a dead client is cut at 40-45 s (close 1001 "pong timeout")
    svr.set_websocket_ping_interval(gw.settings.ws_ping_interval_s);
    svr.set_websocket_max_missed_pongs(1);
    svr.set_websocket_max_message_length(16u * 1024u * 1024u);  // httplib closes larger messages with 1009
    MemoryMaintState maint;
    add_routes(svr, gw, maint);

    // §4.2 "listen first": /healthz and /readyz answer during the model load
    if (!svr.bind_to_port(s.bind, s.port)) {
        EB_LOGE(kTag, "cannot bind %s:%d", s.bind.c_str(), s.port);
        return 1;
    }
    EB_LOGI(kTag, "echobridge-server %s listening on %s:%d dev=%d voices=%zu default=%s", kVersion, s.bind.c_str(), s.port,
            s.dev ? 1 : 0, gw.voices.voices().size(), gw.voices.default_id().c_str());
    EB_LOGI(kTag, "llm resolver RES_OPTIONS=%s", res_options.c_str());  // review R3 (llm.h llm_process_init)

    std::atomic<bool> listen_done{false};
    std::atomic<bool> signalled{false};
    Clock::time_point t_signal{};
    std::thread sig_thread([&] {
        int signo = 0;
#ifdef _WIN32
        if (!g_win_stop_event || WaitForSingleObject(g_win_stop_event, INFINITE) != WAIT_OBJECT_0 ||
            listen_done.load()) {
            return;
        }
        signo = g_win_ctrl_type.load();
#else
        if (sigwait(&sigs, &signo) != 0 || listen_done.load()) {
            return;
        }
#endif
        t_signal = Clock::now();
        signalled.store(true);
        EB_LOGI(kTag, "signal %d: shutting down", signo);
        gw.shutting_down.store(true);  // new upgrades get 503; a handler past acquire closes itself
        // §4.12 step 1: session.closed{shutdown}, close 1012 (FIX #10), under the slot lock
        const auto t0 = Clock::now();
        gw.slot.close_active("shutdown", 1012);
        EB_LOGI(kTag, "shutdown: active session closed in %.1f ms", eb::ms_since(t0));
        // step 2: ends the remaining WS reads (going away) and the accept loop
        svr.stop();
    });
    std::mutex loader_mu;
    std::condition_variable loader_cv;
    bool loader_done = false;  // under loader_mu
    std::thread loader([&gw, &loader_mu, &loader_cv, &loader_done] {
        try {
            loader_main(gw);
        } catch (const std::exception & e) {
            EB_LOGE(kTag, "loader failed: %s", e.what());
        }
        {
            std::lock_guard<std::mutex> lk(loader_mu);
            loader_done = true;
        }
        loader_cv.notify_all();
    });

    std::thread periodic_saver([&gw, &maint, save_interval_s = s.memkernel_save_interval_s,
                                idle_flush_s = s.memkernel_idle_flush_s] {
        const int poll_s = (idle_flush_s > 0 && idle_flush_s < 5) ? 1 : 5;
        Clock::time_point last_periodic_save = Clock::now();
        Clock::time_point idle_since = Clock::now();
        bool was_idle = false;
        std::unique_lock<std::mutex> lk(maint.mu);
        while (!maint.stop) {
            maint.cv.wait_for(lk, std::chrono::seconds(poll_s), [&] { return maint.stop || maint.sleep_requested; });
            if (maint.stop) {
                break;
            }
            const bool run_sleep = maint.sleep_requested;
            if (run_sleep) {
                maint.sleep_requested = false;
                maint.sleep_running = true;
            }
            lk.unlock();
            try {
                if (gw.ready.load() && !gw.shutting_down.load() && gw.memory && gw.memory->ready()) {
                    const bool active_ws = gw.slot.holder() != nullptr;
                    if (run_sleep) {
                        if (!active_ws) {
                            gw.memory->sleep_and_save();
                            last_periodic_save = Clock::now();
                        } else {
                            EB_LOGI(kTag, "skipping scheduled memory sleep: voice session became active");
                        }
                    } else if (active_ws) {
                        was_idle = false;
                    } else {
                        if (!was_idle) {
                            was_idle = true;
                            idle_since = Clock::now();
                        }
                        if (idle_flush_s > 0 && seconds_since(idle_since) >= (double) idle_flush_s &&
                            gw.memory->has_unflushed_recent_turns()) {
                            gw.memory->flush_and_save(true);
                            last_periodic_save = Clock::now();
                        }
                    }
                    if (save_interval_s > 0 && seconds_since(last_periodic_save) >= (double) save_interval_s) {
                        gw.memory->drain_and_save();
                        last_periodic_save = Clock::now();
                    }
                }
            } catch (const std::exception & e) {
                EB_LOGW(kTag, "memory maintenance threw: %s", e.what());
            } catch (...) {
                EB_LOGW(kTag, "memory maintenance threw");
            }
            lk.lock();
            if (run_sleep) {
                maint.sleep_running = false;
            }
        }
    });

    svr.listen_after_bind();  // returns after stop() and after every handler returned (§4.12 step 3)
    {
        std::lock_guard<std::mutex> lk(maint.mu);
        maint.stop = true;
    }
    maint.cv.notify_all();
    if (periodic_saver.joinable()) {
        periodic_saver.join();
    }
    listen_done.store(true);
    if (!signalled.load()) {
#ifdef _WIN32
        if (g_win_stop_event) {
            SetEvent(g_win_stop_event);
        }
#else
        pthread_kill(sig_thread.native_handle(), SIGTERM);  // listen ended on its own: release the signal thread
#endif
    }
    sig_thread.join();
#ifdef _WIN32
    SetConsoleCtrlHandler(win_console_ctrl_handler, FALSE);
    if (g_win_stop_event) {
        CloseHandle(g_win_stop_event);
        g_win_stop_event = nullptr;
    }
#endif
    const auto t_listen = Clock::now();
    gw.shutting_down.store(true);
    // The loader stops between steps, but a model load in progress runs to its end.  Wait kLoaderGraceMs for
    // it; past that, leave without the join and the engine teardown (R9's _exit rule).  Every socket is closed
    // by now (listen returned after every handler), no session can exist before ready, and the TTS worker
    // starts only at the end of a load, so nothing is left but memory the kernel and the CUDA driver free.
    bool loader_finished = false;
    {
        std::unique_lock<std::mutex> lk(loader_mu);
        loader_finished = loader_cv.wait_for(lk, std::chrono::milliseconds(kLoaderGraceMs), [&] { return loader_done; });
    }
    if (!loader_finished) {
        EB_LOGW(kTag, "stopped during a model load: exit without waiting for it (signal -> handlers done %.0f ms, "
                "waited %d ms for the loader)",
                signalled.load() ? std::chrono::duration<double, std::milli>(t_listen - t_signal).count() : -1.0,
                kLoaderGraceMs);
        eb::platform_quick_exit(signalled.load() ? 0 : 1);
    }
    loader.join();
    const auto t_teardown = Clock::now();
    // §4.12 step 3 / interfaces §6.6: TTS worker, then the AsrStream worker, then the engines.  Phase 4 (F27):
    // preempt last, after every handler returned (no turn thread can be inside generate()).
    if (gw.tts) {
        gw.tts->stop();
    }
    if (gw.memory) {
        gw.memory->shutdown();
        gw.memory.reset();
    }
    gw.asr_stream.reset();
    gw.asr.reset();
    gw.tts.reset();
    gw.preempt.reset();
    const double teardown_ms = eb::ms_since(t_teardown);
    if (signalled.load()) {
        EB_LOGI(kTag, "stopped: signal -> handlers done %.0f ms, loader join %.0f ms, engine teardown %.0f ms",
                std::chrono::duration<double, std::milli>(t_listen - t_signal).count(),
                std::chrono::duration<double, std::milli>(t_teardown - t_listen).count(), teardown_ms);
        return 0;
    }
    EB_LOGE(kTag, "listen ended without a signal (teardown %.0f ms)", teardown_ms);
    return 1;
}
