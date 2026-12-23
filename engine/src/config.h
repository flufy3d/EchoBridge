#pragma once

// echobridge-server configuration and logging (phase 3 plan §4.1; port of src/echobridge/config.py).
//
// Owner: the "voices" module agent (config + voices).  Everything here is plain data or inline, so
// every other module may use Settings as a struct (set fields directly in its tool) and the log
// functions without linking config.cpp's real code.  Only Settings::from_env() lives in config.cpp.
//
// Threads: Settings is built once by main() (from_env) before any other thread starts and is
// read-only afterwards; copies are cheap and may be handed to any thread.  No locks.

#include "asr_text.h"
#include "platform.h"

#include <atomic>
#include <cstdarg>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <ctime>
#include <functional>
#include <stdexcept>
#include <string>
#include <vector>

namespace eb {

// ---- logging (§4.1.4) ----------------------------------------------------------------------------
// stderr only, one fwrite per line (lines from different threads never interleave), filtered by
// ECHOBRIDGE_LOG_LEVEL.  Never log the token, Authorization/Origin values, the LLM key, transcripts or
// LLM text at INFO, or the persona (chars, bytes and sha256[:8] only) (§4.1.4).

enum class LogLevel : int { Debug = 10, Info = 20, Warning = 30, Error = 40 };

inline std::atomic<int> & log_threshold() {
    static std::atomic<int> t{(int) LogLevel::Info};
    return t;
}
inline void set_log_level(LogLevel l) { log_threshold().store((int) l); }
inline bool log_enabled(LogLevel l) { return (int) l >= log_threshold().load(std::memory_order_relaxed); }

// Python logging names, upper-cased by the caller or not: DEBUG/NOTSET, INFO, WARNING/WARN,
// ERROR/CRITICAL/FATAL.  Anything else -> Info, as logging.py:10 getattr(logging, level.upper(),
// logging.INFO) does.  NOTSET (0) logs everything there, so it maps to Debug; CRITICAL/FATAL (50) map
// to Error, the highest level here.  Not ported, Info here: Py's startup crashes on BASIC_FORMAT and
// _STYLES (getattr finds a non-level; logging.basicConfig raises) and, in uvicorn.run (__main__.py:20,
// uvicorn 0.54 config.py:421), on any name whose lower case is not one of critical, error, warning,
// info, debug, trace.
inline LogLevel parse_log_level(std::string s) {
    for (char & c : s) {
        if (c >= 'a' && c <= 'z') c = (char) (c - 'a' + 'A');
    }
    if (s == "DEBUG" || s == "NOTSET") return LogLevel::Debug;
    if (s == "WARNING" || s == "WARN") return LogLevel::Warning;
    if (s == "ERROR" || s == "CRITICAL" || s == "FATAL") return LogLevel::Error;
    return LogLevel::Info;
}

#if defined(__GNUC__)
__attribute__((format(printf, 3, 4)))
#endif
inline void log_printf(LogLevel level, const char * tag, const char * fmt, ...) {
    if (!log_enabled(level)) {
        return;
    }
    char msg[2048];
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(msg, sizeof msg, fmt, ap);
    va_end(ap);
    std::time_t sec = 0;
    int ms = 0;
    current_time_ms(sec, ms);
    struct tm tmv;
    local_time(sec, &tmv);
    char ts[32];
    strftime(ts, sizeof ts, "%Y-%m-%d %H:%M:%S", &tmv);
    const char * lv = level == LogLevel::Debug ? "DEBUG" : level == LogLevel::Info ? "INFO"
                    : level == LogLevel::Warning ? "WARNING" : "ERROR";
    char line[2304];
    const int n = snprintf(line, sizeof line, "%s.%03d %s %s: %s\n", ts, ms, lv, tag, msg);
    if (n > 0) {
        fwrite(line, 1, (size_t) n < sizeof line ? (size_t) n : sizeof line - 1, stderr);
    }
}

#define EB_LOGD(tag, ...) ::eb::log_printf(::eb::LogLevel::Debug, tag, __VA_ARGS__)
#define EB_LOGI(tag, ...) ::eb::log_printf(::eb::LogLevel::Info, tag, __VA_ARGS__)
#define EB_LOGW(tag, ...) ::eb::log_printf(::eb::LogLevel::Warning, tag, __VA_ARGS__)
#define EB_LOGE(tag, ...) ::eb::log_printf(::eb::LogLevel::Error, tag, __VA_ARGS__)

// os.path.expanduser (Python 3.12 posixpath.py:256-303), which config.py and voices.py apply to every
// path: "~" and "~/..." take $HOME, or the passwd entry of the uid when HOME is unset; "~user/..."
// takes that user's passwd entry; an unknown user or uid leaves the path unchanged.  The home loses
// its trailing slashes, and an empty result becomes "/".  Inline so every module's tool can use it.
inline std::string expand_user(const std::string & p) {
    if (p.empty() || p[0] != '~') {
        return p;
    }
#ifdef _WIN32
    size_t i = p.find_first_of("/\\", 1);
    if (i == std::string::npos) {
        i = p.size();
    }
    if (i != 1) {
        return p;  // ~otheruser not supported on Windows
    }
    const char * env_home = getenv("HOME");
    if (!env_home || !*env_home) {
        env_home = getenv("USERPROFILE");
    }
    if (!env_home || !*env_home) {
        return p;
    }
    std::string home = env_home;
    while (!home.empty() && (home.back() == '/' || home.back() == '\\')) {
        home.pop_back();
    }
    return home + p.substr(i);
#else
    size_t i = p.find('/', 1);
    if (i == std::string::npos) {
        i = p.size();
    }
    std::string home;
    const char * env_home = i == 1 ? getenv("HOME") : nullptr;
    if (env_home) {
        home = env_home;
    } else {
        // getpw*_r, not getpw*: any thread may call this
        std::vector<char> buf(4096);
        for (;;) {
            struct passwd pw;
            struct passwd * res = nullptr;
            const int rc = i == 1 ? getpwuid_r(getuid(), &pw, buf.data(), buf.size(), &res)
                                  : getpwnam_r(p.substr(1, i - 1).c_str(), &pw, buf.data(), buf.size(), &res);
            if (rc == ERANGE && buf.size() < (1u << 20)) {
                buf.resize(buf.size() * 2);
                continue;
            }
            if (rc != 0 || !res) {
                return p;
            }
            home = res->pw_dir ? res->pw_dir : "";
            break;
        }
    }
    while (!home.empty() && home.back() == '/') {
        home.pop_back();
    }
    std::string out = home + p.substr(i);
    return out.empty() ? std::string("/") : out;
#endif
}

// ---- settings (§4.1.1-3) -------------------------------------------------------------------------

// A bad value (non-number int/float, LLM_THINKING not disabled|enabled, an LLM_URL scheme other than
// http/https, an unknown FAULT_INJECT, DEV off with an empty TOKEN, server mode with an empty
// LLM_API_KEY).  main() prints what() (never a secret value) and exits 2.
struct ConfigError : std::runtime_error {
    using std::runtime_error::runtime_error;
};

// ECHOBRIDGE_FAULT_INJECT, test only (Q3; §3.4, §4.1.2).  Read only by the C++ server.  PreemptReject
// (Phase 4 test #21): turn_main hands preempt_phrase an empty raw text, so the phrase is rejected (S1).
enum class FaultInject { None, TtsFail, AsrEmpty, AsrEcho, PreemptReject };

// "tts_fail" | "asr_empty" | "asr_echo" | "preempt_reject" | "" (None): the /healthz fault_inject value (§4.2)
inline const char * fault_inject_name(FaultInject f) {
    switch (f) {
        case FaultInject::TtsFail: return "tts_fail";
        case FaultInject::AsrEmpty: return "asr_empty";
        case FaultInject::AsrEcho: return "asr_echo";
        case FaultInject::PreemptReject: return "preempt_reject";
        default: return "";
    }
}

// Environment lookup used by from_env: nullptr = unset.  The default reads the process environment;
// the selftest passes a map.
using EnvLookup = std::function<const char *(const char * name)>;

struct Settings {
    // Every field is ECHOBRIDGE_<NAME in upper case> unless noted, with config.py's code default.
    // Parse rules (§4.1.1): "empty" means blank after str.strip() (py_strip).  int/float: empty or
    // unset = default; otherwise Python int()/float() syntax (whitespace incl. Unicode, sign, '_'
    // between digits, any Unicode decimal digit; float also inf/nan), anything else = ConfigError (CHG:
    // Py crashes on an empty float); an int outside the C int range is a ConfigError (Py would take it).
    // bool: {1,true,yes,on} trimmed, case-insensitive, empty = default.  strings: empty or unset =
    // default (§0 Config), trimmed where config.py strips, verbatim where it does not (TTS_REF_AUDIO,
    // TTS_REF_TEXT, LLM_URL, LOG_LEVEL).  One exception, ASR_LANGUAGE (below).

    // server
    std::string bind = "127.0.0.1";        // BIND
    int port = 18787;                      // PORT
    bool dev = true;                       // DEV
    std::string token = "dev-token";       // TOKEN; empty + DEV -> "dev-token"; empty + !DEV -> ConfigError
    std::string log_level = "INFO";        // LOG_LEVEL upper-cased: ASCII letters and the 10 code points
                                           // whose Python upper case is ASCII (ß ı ſ, U+FB00-FB06), so the
                                           // level is Python's; other non-ASCII stays (both give INFO)

    // VAD (§4.1.2; VadParams::from copies these, vad.h)
    int vad_endpoint_ms = 500;
    int vad_min_speech_ms = 200;
    int vad_max_speech_ms = 15000;
    int vad_pre_roll_ms = 800;
    int vad_playback_pre_roll_ms = 300;
    int vad_long_pre_roll_ms = 300;
    int vad_long_pre_roll_after_ms = 2500;
    int vad_tail_pad_ms = 100;
    int vad_speculative_lead_ms = 150;
    int vad_speculative_long_lead_ms = 350;
    int vad_speculative_long_after_ms = 2500;
    int vad_start_ms = 64;
    int vad_start_gap_windows = 1;
    int vad_short_carry_ms = 1000;
    double silero_threshold = 0.5;         // SILERO_THRESHOLD
    double silero_start_threshold = 0.35;  // SILERO_START_THRESHOLD
    bool full_duplex = false;              // FULL_DUPLEX

    // ASR
    // ASR_LANGUAGE (AsrRequest::language).  Unset = "Chinese"; set = the stripped value, and a set but
    // empty value stays "" = auto-detect: config.py:328 strips without a default, and every Py ASR path
    // reads "" as auto (asr.py:337-339 + 369-370 sends no language; asr.py:444, asr_worker.py:32 pass
    // None), as eb::Asr does (asr.h:39, asr_text.h:39-43).  The one exception to "empty = default".
    std::string asr_language = "Chinese";
    int asr_max_new_tokens = 192;          // ASR_MAX_NEW_TOKENS
    std::vector<std::string> asr_hotwords; // ASR_HOTWORDS, '|'-split, stripped, blanks dropped (config.py _env_phrases)

    // TTS
    std::string tts_voice_id = "mingyue_v1";
    std::string tts_voice_dir = "~/.cache/echobridge/voices/mingyue";   // not expanded (voices.cpp expands)
    std::string tts_voice_registry;        // TTS_VOICE_REGISTRY, "" = <voice_dir>/voices.json
    std::string tts_ref_audio = "~/.cache/echobridge/voices/mingyue/reference.wav";
    std::string tts_ref_text = "~/.cache/echobridge/voices/mingyue/reference.txt";
    std::vector<int> tts_codec_chunk_ramp = {2, 4, 8, 12, 25};          // TTS_CODEC_CHUNK_RAMP ','-split -> TtsParams::ramp
    int tts_max_new_tokens = 512;          // TTS_MAX_NEW_TOKENS -> TtsParams::max_frames
    double tts_failure_drain_s = 2.0;      // TTS_FAILURE_DRAIN_S (§4.8.12)

    // LLM
    std::string llm_url = "https://opencode.ai/inference/go/openai/v1/chat/completions";
    std::string llm_model = "deepseek-v4.1-flash";
    std::string llm_api_key;               // LLM_API_KEY: never logged; empty -> ConfigError in server mode
    int llm_max_tokens = 400;
    double llm_temperature = 0.6;
    std::string llm_thinking = "disabled"; // disabled | enabled, else ConfigError
    double llm_first_token_timeout_s = 8.0;
    double llm_total_timeout_s = 30.0;
    bool llm_prewarm = true;
    bool preempt = true;   // PREEMPT (C++ only, Phase 4 D7): false = no local model, no phrase, no /readyz entry
    double tool_timeout_s = 25.0;          // TOOL_TIMEOUT_S

    // Derived from llm_url by from_env (§4.8.3-4).  A tool that builds Settings by hand sets them itself.
    std::string llm_origin;       // "scheme://host[:port]" for httplib::Client(origin): scheme and host
                                  // lower-cased, IPv6 kept in brackets, a default port (80/443) dropped
    std::string llm_path;         // the POST target, byte for byte httpx's URL.raw_path of llm_url (what Py
                                  // sends): fragment dropped; "." and ".." segments removed from the path;
                                  // then UTF-8 %XX (upper-case hex) for every non-ASCII byte, plus " < > ` { }
                                  // in the path and " < > in the query; an existing %XX stays; "/" if no
                                  // path; a '?' kept even with an empty query.  Pure ASCII and already
                                  // encoded: send it as it is (llm.cpp set_path_encode(false); httplib
                                  // itself would also escape ; , + ' which httpx keeps)
    std::string llm_models_path;  // the warm GET target: llm_deepseek.py:54-59 _models_url applied to the
                                  // whole URL string, then the same raw_path rule (a query or fragment
                                  // stays where Py leaves it)
    bool uses_opencode_go() const {
        return llm_origin == "https://opencode.ai" &&
               (llm_path.rfind("/inference/go/", 0) == 0 || llm_path.rfind("/zen/go/", 0) == 0);
    }

    // New GGUF paths (§4.1.2; new names required, §0 Config); from_env expands "~"
    std::string tts_talker_gguf = "~/models/echobridge/qwen3tts-0.6b-talker-q8_0.gguf";   // TTS_TALKER_GGUF
    std::string tts_mmproj_gguf = "~/models/echobridge/qwen3tts-0.6b-mmproj-q8_0.gguf";   // TTS_MMPROJ_GGUF
    std::string asr_gguf = "~/models/echobridge/qwen3asr-0.6b-text-q8_0.gguf";            // ASR_GGUF (Phase 5 P5-D1)
    std::string asr_mmproj_gguf = "~/models/echobridge/qwen3asr-0.6b-mmproj-q8_0.gguf";   // ASR_MMPROJ_GGUF (Phase 5 P5-D1)
    std::string vad_gguf = "~/models/echobridge/silero-vad-6.2.3-f32.gguf";               // VAD_GGUF
    std::string preempt_gguf = "~/models/echobridge/qwen3-0.6b-q4_k_m.gguf";  // PREEMPT_GGUF (C++ only)

    // MemKernel long-term memory (hard dependency; defaults match MemKernel configs/voice_k32.json)
    std::string memkernel_embed_gguf = "~/models/echobridge/qwen3-embedding-0.6b-q8_0.gguf";   // MEMKERNEL_EMBED_GGUF
    std::string memkernel_rerank_gguf = "~/models/echobridge/qwen3-reranker-0.6b-q8_0.gguf";   // MEMKERNEL_RERANK_GGUF
    std::string memkernel_store_path = "~/.local/share/echobridge/memory.npz";                 // MEMKERNEL_STORE_PATH
    std::string memkernel_audit_path = "~/.local/share/echobridge/memkernel_llm_audit.jsonl";  // MEMKERNEL_AUDIT_PATH
    int memkernel_capacity_kb = 128;        // MEMKERNEL_CAPACITY_KB
    int memkernel_k_cand = 32;              // MEMKERNEL_K_CAND
    int memkernel_k_one_hop_reserve = 8;    // MEMKERNEL_K_ONE_HOP_RESERVE (< k_cand)
    int memkernel_max_recalled_items = 14;  // MEMKERNEL_MAX_RECALLED_ITEMS (<= k_cand)
    int memkernel_read_token_budget = 640;  // MEMKERNEL_READ_TOKEN_BUDGET
    int memkernel_save_interval_s = 300;    // MEMKERNEL_SAVE_INTERVAL_S (periodic crash-safe save; 0 = shutdown only)
    int memkernel_idle_flush_s = 60;        // MEMKERNEL_IDLE_FLUSH_S (flush live window & save after N s idle with no WS; 0 = off)

    int ws_ping_interval_s = 20;            // WS_PING_INTERVAL_S: a client that misses two pings is dropped (§4.3.7)

    // Test only (Q3, §3.4): ECHOBRIDGE_FAULT_INJECT
    FaultInject fault_inject = FaultInject::None;
    // Test only: ECHOBRIDGE_MEMKERNEL_EPHEMERAL.  Every connection starts with an empty memory; the store file is
    // neither read nor written.
    bool memkernel_ephemeral = false;
    // Test only: ECHOBRIDGE_MEMKERNEL_GPU=0 keeps MemKernel's two models off the GPU (about 1.7 GB), so that two
    // gateways fit on an 8 GB card and the black-box suite can run two workers.
    bool memkernel_gpu = true;

    // config.py Settings.asr_context: the gateway-wide ASR context (asr_text.h; "" when no hotwords)
    std::string asr_context() const { return asr_context_from_hotwords(asr_hotwords); }

    enum class Mode {
        Server,  // echobridge-server: an empty LLM_API_KEY is a ConfigError (§4.1.1)
        Tool,    // echobridge-gateway-tool: the key may be empty
    };

    // Reads every key of §4.1.2 under ECHOBRIDGE_<NAME>; ignores the keys of §4.1.3 silently (no
    // warning), and since Phase 4 (D1) also LLM_SPECULATIVE, which only Python still reads; fills the
    // derived llm_* fields; expands "~" in the GGUF paths; sets the log level
    // (set_log_level(parse_log_level(log_level))); logs a set FAULT_INJECT once at WARNING (so main()
    // need not).  Throws ConfigError naming the first bad key: the config.py keys in config.py's order,
    // then LLM_URL (scheme http|https, a host, port 1-65535, no userinfo, no whitespace or control
    // character, valid UTF-8), FAULT_INJECT (stripped, lower-cased,
    // tts_fail|asr_empty|asr_echo|preempt_reject), then (Server) the empty LLM_API_KEY.  Caller: main() /
    // the tool, once, before other threads start.  Blocks on nothing.
    static Settings from_env(Mode mode = Mode::Server, const EnvLookup & env = nullptr);
};

}  // namespace eb
