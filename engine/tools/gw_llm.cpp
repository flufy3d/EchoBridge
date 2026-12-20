// echobridge-gateway-tool --llm-check (gateway_tool.h): the llm module's checks (phase 3 interfaces §6.4,
// §8.2).  scripts/llm_client_check.py drives these modes against tests/blackbox/harness.py FakeLLM and
// against the Python parser and payload builder.  Owner: the "llm" module agent.
//
// Modes (flags: usage() below):
//   body    chat_body() bytes on stdout
//   sse     SseParser over a file in N-byte pieces, one JSONL block per split
//   unit    hand-written SseParser checks with their expected results (exit 1 on a mismatch)
//   chat    LlmClient + LlmStreams: chats (optionally after a warm), items and stats as JSONL
//   warm    a try-lock warm (optionally while a chat holds the client), stats as JSONL
//   abort   a chat aborted after N ms (optionally with a chat waiting for the client), stats as JSONL
//   streams LlmStreams and BodyFn paths a session depends on (close, start after close, BodyFn, reap,
//           running, close during a post-abort warm) and two thread races for the TSan build
//
// A key is never printed: --key-env names the variable it is read from; --no-key sends none.

#include "gateway_tool.h"

#include "config.h"
#include "llm.h"

#include <atomic>
#include <chrono>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <random>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

namespace eb {
namespace gwtool {

namespace {

using Clock = std::chrono::steady_clock;

void usage() {
    fprintf(stderr,
        "usage: echobridge-gateway-tool --llm-check MODE [flags]\n"
        "  body  [--messages FILE] [--tools FILE] [--tool-choice auto|none] [--model M]\n"
        "        [--thinking disabled|enabled] [--max-tokens N] [--temperature T]\n"
        "        prints chat_body() bytes (nothing appended)\n"
        "  sse   --in FILE [--chunk N]\n"
        "        feeds FILE in N-byte pieces (default: every N from 1 to 64, then whole = split 0); JSONL\n"
        "        {\"split\",\"type\",\"text\"} per event, then {\"split\",\"tool_calls\",\"parsed_anything\",\"done\",\"error\"}\n"
        "  unit  built-in SseParser cases with expected results; exit 1 on any mismatch\n"
        "  chat|warm|abort --origin URL --path P [--models-path P] [--key-env NAME | --no-key]\n"
        "        [--messages FILE] [--tools FILE] [--tool-choice auto|none] [--model M] [--thinking T]\n"
        "        [--max-tokens N] [--temperature T] [--ft S] [--total S] [--prewarm 0|1]\n"
        "        [--log-level L] [--expect end|tool_calls|failed]\n"
        "    chat:  [--warm-first] [--chats N] [--gap-ms N] [--first-next-ms N]\n"
        "           [--no-join] (start each next chat right after the terminal item, as a hop does;\n"
        "           the streams are joined and their stats printed at the end)\n"
        "    warm:  [--during-chat] [--then-chat] [--gap-ms N]\n"
        "    abort: --abort-after-ms N [--abort-close] [--waiting-chat] [--then-chat] [--gap-ms N]\n"
        "           | --abort-waiting (abort a 2nd chat while it waits for the request mutex)\n"
        "    streams: --scenario close_live|bodyfn_skip|bodyfn_body|close_during_bodyfn|reap|\n"
        "           close_cuts_warm|race_close_start|race_reap_start [--iterations N]\n"
        "           JSONL {\"scenario\",\"ok\",...} lines; exit 1 if a check the tool can see fails\n"
        "        JSONL items {\"stream\",\"t_ms\",\"type\",\"text\"|\"calls\"|\"error\"} and per-stream\n"
        "        {\"stream\",\"stats\":{...}}; the key is read from $NAME and never printed (default: a fixed\n"
        "        fake key)\n");
}

std::string dump(const Json & j) {
    return j.dump(-1, ' ', false, Json::error_handler_t::replace);
}

void emit(const Json & j) {
    const std::string s = dump(j);
    fwrite(s.data(), 1, s.size(), stdout);
    fputc('\n', stdout);
    fflush(stdout);
}

bool read_file(const std::string & path, std::string & out) {
    std::ifstream f(path, std::ios::binary);
    if (!f) {
        return false;
    }
    std::stringstream ss;
    ss << f.rdbuf();
    out = ss.str();
    return true;
}

struct Args {
    std::string mode;
    std::string origin, path, models_path, key_env, messages_file, tools_file, in_file, log_level;
    std::string tool_choice = "auto", model, thinking, expect;
    bool no_key = false, have_models_path = false;
    int max_tokens = -1;
    double temperature = -1;
    bool have_temperature = false;
    double ft = 8.0, total = 30.0;
    bool prewarm = true;
    long chunk = -1;
    long abort_after_ms = -1;
    bool abort_close = false, waiting_chat = false, then_chat = false, warm_first = false, during_chat = false;
    bool abort_waiting = false;
    bool no_join = false;
    int chats = 1;
    long gap_ms = 0;
    long first_next_ms = 0;
    std::string scenario;
    int iterations = 100;
};

// returns 0 ok, 2 usage error
int parse_args(int argc, char ** argv, Args & a) {
    if (argc < 2) {
        return 2;
    }
    a.mode = argv[1];
    for (int i = 2; i < argc; i++) {
        const std::string f = argv[i];
        auto val = [&](std::string & out) {
            if (i + 1 >= argc) {
                fprintf(stderr, "%s needs a value\n", f.c_str());
                return false;
            }
            out = argv[++i];
            return true;
        };
        std::string v;
        if (f == "--origin") { if (!val(a.origin)) return 2; }
        else if (f == "--path") { if (!val(a.path)) return 2; }
        else if (f == "--models-path") { if (!val(a.models_path)) return 2; a.have_models_path = true; }
        else if (f == "--key-env") { if (!val(a.key_env)) return 2; }
        else if (f == "--no-key") { a.no_key = true; }
        else if (f == "--messages") { if (!val(a.messages_file)) return 2; }
        else if (f == "--tools") { if (!val(a.tools_file)) return 2; }
        else if (f == "--tool-choice") { if (!val(a.tool_choice)) return 2; }
        else if (f == "--model") { if (!val(a.model)) return 2; }
        else if (f == "--thinking") { if (!val(a.thinking)) return 2; }
        else if (f == "--expect") { if (!val(a.expect)) return 2; }
        else if (f == "--in") { if (!val(a.in_file)) return 2; }
        else if (f == "--log-level") { if (!val(a.log_level)) return 2; }
        else if (f == "--max-tokens") { if (!val(v)) return 2; a.max_tokens = atoi(v.c_str()); }
        else if (f == "--temperature") { if (!val(v)) return 2; a.temperature = strtod(v.c_str(), nullptr); a.have_temperature = true; }
        else if (f == "--ft") { if (!val(v)) return 2; a.ft = strtod(v.c_str(), nullptr); }
        else if (f == "--total") { if (!val(v)) return 2; a.total = strtod(v.c_str(), nullptr); }
        else if (f == "--prewarm") { if (!val(v)) return 2; a.prewarm = v != "0"; }
        else if (f == "--chunk") { if (!val(v)) return 2; a.chunk = atol(v.c_str()); }
        else if (f == "--abort-after-ms") { if (!val(v)) return 2; a.abort_after_ms = atol(v.c_str()); }
        else if (f == "--abort-close") { a.abort_close = true; }
        else if (f == "--waiting-chat") { a.waiting_chat = true; }
        else if (f == "--abort-waiting") { a.abort_waiting = true; }
        else if (f == "--then-chat") { a.then_chat = true; }
        else if (f == "--warm-first") { a.warm_first = true; }
        else if (f == "--during-chat") { a.during_chat = true; }
        else if (f == "--chats") { if (!val(v)) return 2; a.chats = atoi(v.c_str()); }
        else if (f == "--gap-ms") { if (!val(v)) return 2; a.gap_ms = atol(v.c_str()); }
        else if (f == "--first-next-ms") { if (!val(v)) return 2; a.first_next_ms = atol(v.c_str()); }
        else if (f == "--no-join") { a.no_join = true; }
        else if (f == "--scenario") { if (!val(a.scenario)) return 2; }
        else if (f == "--iterations") { if (!val(v)) return 2; a.iterations = atoi(v.c_str()); }
        else if (f == "--help" || f == "-h") { return 2; }
        else {
            fprintf(stderr, "unknown flag %s\n", f.c_str());
            return 2;
        }
    }
    return 0;
}

// llm_deepseek.py _models_url, on the path alone (the tool has no from_env)
std::string models_path_of(const std::string & path) {
    for (const char * suffix : {"/chat/completions", "/completions"}) {
        const size_t n = strlen(suffix);
        if (path.size() >= n && path.compare(path.size() - n, n, suffix) == 0) {
            return path.substr(0, path.size() - n) + "/models";
        }
    }
    std::string p = path;
    while (!p.empty() && p.back() == '/') {
        p.pop_back();
    }
    return p + "/models";
}

bool load_json_file(const std::string & path, Json & out, const char * what) {
    std::string text;
    if (!read_file(path, text)) {
        fprintf(stderr, "cannot read %s %s\n", what, path.c_str());
        return false;
    }
    try {
        out = Json::parse(text);
    } catch (const std::exception & e) {
        fprintf(stderr, "%s %s is not JSON: %s\n", what, path.c_str(), e.what());
        return false;
    }
    return true;
}

bool build_settings(const Args & a, Settings & s) {
    if (!a.model.empty()) s.llm_model = a.model;
    if (!a.thinking.empty()) s.llm_thinking = a.thinking;
    if (a.max_tokens >= 0) s.llm_max_tokens = a.max_tokens;
    if (a.have_temperature) s.llm_temperature = a.temperature;
    s.llm_origin = a.origin;
    s.llm_path = a.path.empty() ? "/" : a.path;
    s.llm_models_path = a.have_models_path ? a.models_path : models_path_of(s.llm_path);
    s.llm_first_token_timeout_s = a.ft;
    s.llm_total_timeout_s = a.total;
    s.llm_prewarm = a.prewarm;
    if (a.no_key) {
        s.llm_api_key.clear();
    } else if (!a.key_env.empty()) {
        const char * k = getenv(a.key_env.c_str());
        if (!k || !*k) {
            fprintf(stderr, "--key-env %s: the variable is unset or empty\n", a.key_env.c_str());
            return false;
        }
        s.llm_api_key = k;
    } else {
        s.llm_api_key = "eb-fake-llm-key";  // a constant fake key, not a secret
    }
    return true;
}

bool load_messages_tools(const Args & a, Json & messages, Json & tools) {
    if (!a.messages_file.empty()) {
        if (!load_json_file(a.messages_file, messages, "--messages")) return false;
    } else {
        messages = Json::array();
        messages.push_back({{"role", "system"}, {"content", "你是一个语音助手。"}});
        messages.push_back({{"role", "user"}, {"content", "你好"}});
    }
    tools = Json::array();
    if (!a.tools_file.empty() && !load_json_file(a.tools_file, tools, "--tools")) return false;
    return true;
}

// ---- body -----------------------------------------------------------------------------------------

int mode_body(const Args & a) {
    Settings s;
    if (!build_settings(a, s)) return 2;
    Json messages, tools;
    if (!load_messages_tools(a, messages, tools)) return 2;
    const std::string body = chat_body(s, messages, tools, a.tool_choice);
    fwrite(body.data(), 1, body.size(), stdout);
    fflush(stdout);
    return 0;
}

// ---- sse ------------------------------------------------------------------------------------------

struct ParseRun {
    std::vector<SseParser::Event> events;
    std::vector<ToolCall> calls;
    bool parsed_anything = false, done = false, error = false;
};

ParseRun parse_in_pieces(const std::string & body, size_t piece) {
    ParseRun r;
    SseParser p;
    if (piece == 0 || piece >= body.size()) {
        p.feed(body.data(), body.size(), r.events);
    } else {
        for (size_t off = 0; off < body.size(); off += piece) {
            p.feed(body.data() + off, std::min(piece, body.size() - off), r.events);
        }
    }
    p.finish(r.events);
    r.calls = p.tool_calls();
    r.parsed_anything = p.parsed_anything();
    r.done = p.done();
    for (const auto & e : r.events) {
        r.error = r.error || e.type == SseParser::Event::Type::Error;
    }
    return r;
}

const char * event_name(SseParser::Event::Type t) {
    switch (t) {
        case SseParser::Event::Type::Text: return "text";
        case SseParser::Event::Type::ToolFragment: return "tool_fragment";
        case SseParser::Event::Type::Done: return "done";
        case SseParser::Event::Type::Error: return "error";
    }
    return "?";
}

Json calls_json(const std::vector<ToolCall> & calls) {
    Json arr = Json::array();
    for (const auto & c : calls) {
        arr.push_back({{"id", c.id}, {"name", c.name}, {"arguments", c.arguments}});
    }
    return arr;
}

int mode_sse(const Args & a) {
    if (a.in_file.empty()) {
        usage();
        return 2;
    }
    std::string body;
    if (!read_file(a.in_file, body)) {
        fprintf(stderr, "cannot read %s\n", a.in_file.c_str());
        return 2;
    }
    std::vector<size_t> splits;
    if (a.chunk >= 0) {
        splits.push_back((size_t) a.chunk);
    } else {
        for (size_t n = 1; n <= 64; n++) splits.push_back(n);
        splits.push_back(0);
    }
    for (size_t n : splits) {
        const ParseRun r = parse_in_pieces(body, n);
        for (const auto & e : r.events) {
            emit({{"split", n}, {"type", event_name(e.type)}, {"text", e.text}});
        }
        emit({{"split", n}, {"tool_calls", calls_json(r.calls)}, {"parsed_anything", r.parsed_anything},
              {"done", r.done}, {"error", r.error}});
    }
    return 0;
}

// ---- unit -----------------------------------------------------------------------------------------

std::string compact_events(const std::vector<SseParser::Event> & ev) {
    std::string s;
    for (const auto & e : ev) {
        if (!s.empty()) s += " | ";
        s += event_name(e.type);
        if (!e.text.empty()) s += ":" + e.text;
    }
    return s;
}

std::string compact_calls(const std::vector<ToolCall> & calls) {
    std::string s;
    for (const auto & c : calls) {
        if (!s.empty()) s += " | ";
        s += c.id + "," + c.name + "," + c.arguments;
    }
    return s;
}

std::string content_line(const std::string & text_json) {
    return "data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":" + text_json + "}}]}";
}

std::string frag_line(const std::string & frag_json) {
    return "data: {\"choices\":[{\"index\":0,\"delta\":{\"tool_calls\":[" + frag_json + "]}}]}\n\n";
}

struct UnitCase {
    std::string id;
    std::string body;
    std::string events;  // compact_events of the expected run
    std::string calls;   // compact_calls
    bool parsed_anything;
    bool done;
};

std::vector<UnitCase> unit_cases() {
    const std::string A = content_line("\"A\""), B = content_line("\"B\""), C = content_line("\"C\"");
    std::vector<UnitCase> v;
    v.push_back({"crlf", A + "\r\n\r\n" + B + "\r\n\r\n", "text:A | text:B", "", true, false});
    v.push_back({"cr_only", A + "\r\r" + B + "\r\r", "text:A | text:B", "", true, false});
    v.push_back({"lf_mixed", A + "\n" + B + "\r\n" + C + "\r", "text:A | text:B | text:C", "", true, false});
    v.push_back({"comments_and_other_lines",
                 ": keep-alive\n\nevent: message\nid: 7\nretry: 100\n " + A + "\ndata\nDATA: x\n" + B + "\n\n",
                 "text:B", "", true, false});
    v.push_back({"role_reasoning_comment_not_content",
                 ": c\n\ndata: {\"choices\":[{\"delta\":{\"role\":\"assistant\",\"content\":\"\"}}]}\n\n"
                 "data: {\"choices\":[{\"delta\":{\"content\":null,\"reasoning_content\":\"think\"}}]}\n\n"
                 "data: {\"choices\":[{\"delta\":{}}],\"usage\":null}\n\n",
                 "", "", false, false});
    v.push_back({"done_then_more", A + "\n\ndata: [DONE]\n\n" + B + "\n\n", "text:A | done", "", true, true});
    v.push_back({"done_spacing", "data:[DONE]\n", "done", "", false, true});
    v.push_back({"done_padded", "data:   [DONE] \t\n" + A + "\n", "done", "", false, true});
    v.push_back({"bad_json_skipped", "data: {bad\n\ndata: \n\n" + A + "\n\n", "text:A", "", true, false});
    v.push_back({"error_object",
                 A + "\n\ndata: {\"error\":{\"message\":\"x\",\"type\":\"server_error\"}}\n\n" + B + "\n\n",
                 "text:A | error:{\"message\":\"x\",\"type\":\"server_error\"}", "", true, false});
    v.push_back({"error_falsy_ignored",
                 "data: {\"error\":null," + A.substr(7) + "\n\ndata: {\"error\":\"\",\"choices\":[]}\n\n"
                 "data: {\"error\":0}\n\n" + B + "\n\n",
                 "text:A | text:B", "", true, false});
    v.push_back({"empty_choices",
                 "data: {\"choices\":[],\"usage\":{\"total_tokens\":3}}\n\ndata: {\"choices\":null}\n\n"
                 "data: {\"choices\":{}}\n\ndata: {\"id\":\"x\"}\n\n" + A + "\n\n",
                 "text:A", "", true, false});
    v.push_back({"only_choice0", "data: {\"choices\":[{\"delta\":{\"content\":\"A\"}},{\"delta\":{\"content\":\"Z\"}}]}\n\n",
                 "text:A", "", true, false});
    v.push_back({"tool_fragments",
                 frag_line("{\"index\":1,\"id\":\"call_w\",\"type\":\"function\",\"function\":{\"name\":\"get_weather\",\"arguments\":\"\"}}") +
                 frag_line("{\"id\":\"call_e\",\"function\":{\"name\":\"set_emotion\",\"arguments\":\"\"}}") +
                 frag_line("{\"index\":0,\"function\":{\"arguments\":\"{\\\"emo\"}}") +
                 frag_line("{\"index\":\"1\",\"function\":{\"arguments\":\"{\\\"city\\\":\"}}") +
                 frag_line("{\"index\":0,\"function\":{\"arguments\":\"tion\\\": \\\"happy\\\"}\"}}") +
                 frag_line("{\"index\":1.9,\"function\":{\"arguments\":\" \\\"北京\\\"}\"}}") +
                 frag_line("{\"index\":3,\"function\":{\"name\":\"obj_args\",\"arguments\":{\"a\":1,\"b\":[true,null]}}}") +
                 frag_line("{\"index\":3,\"function\":{\"arguments\":{\"c\":\"d\"}}}") +
                 frag_line("{\"index\":2,\"function\":{\"name\":\"no_args\"}}") +
                 frag_line("{\"index\":5,\"id\":\"nameless\",\"function\":{\"arguments\":\"{}\"}}") +
                 frag_line("{}") +
                 "data: [DONE]\n\n",
                 "tool_fragment | tool_fragment | tool_fragment | tool_fragment | tool_fragment | tool_fragment | "
                 "tool_fragment | tool_fragment | tool_fragment | tool_fragment | tool_fragment | done",
                 "call_e,set_emotion,{\"emotion\": \"happy\"} | call_w,get_weather,{\"city\": \"北京\"} | "
                 "call_2,no_args,{} | call_3,obj_args,{\"a\":1,\"b\":[true,null]}{\"c\":\"d\"}",
                 true, true});
    v.push_back({"tool_numeric_id_name",
                 frag_line("{\"index\":0,\"id\":42,\"function\":{\"name\":7,\"arguments\":true}}"),
                 "tool_fragment", "42,7,true", true, false});
    v.push_back({"content_and_tool_in_one_event",
                 "data: {\"choices\":[{\"delta\":{\"content\":\"A\",\"tool_calls\":[{\"index\":0,\"function\":{\"name\":\"f\"}}]}}]}\n\n",
                 "text:A | tool_fragment", "call_0,f,{}", true, false});
    v.push_back({"clean_end_no_done_unterminated", A + "\n\n" + C, "text:A | text:C", "", true, false});
    v.push_back({"trailing_cr_at_eof", A + "\r", "text:A", "", true, false});
    v.push_back({"malformed_not_object", "data: [1,2]\n\n" + A + "\n", "error:malformed event: not an object", "",
                 false, false});
    v.push_back({"malformed_number", "data: 42\n", "error:malformed event: not an object", "", false, false});
    v.push_back({"malformed_choice", "data: {\"choices\":[5]}\n", "error:malformed event: choices[0] is not an object",
                 "", false, false});
    v.push_back({"malformed_delta", "data: {\"choices\":[{\"delta\":\"x\"}]}\n",
                 "error:malformed event: delta is not an object", "", false, false});
    v.push_back({"falsy_delta_ok", "data: {\"choices\":[{\"delta\":null}]}\n\ndata: {\"choices\":[{\"delta\":\"\"}]}\n\n" + A + "\n",
                 "text:A", "", true, false});
    v.push_back({"tool_calls_number", "data: {\"choices\":[{\"delta\":{\"content\":\"A\",\"tool_calls\":5}}]}\n",
                 "text:A | error:malformed event: tool_calls is not iterable", "", true, false});
    v.push_back({"tool_calls_str_or_dict_skipped",
                 "data: {\"choices\":[{\"delta\":{\"tool_calls\":\"abc\"}}]}\n\n"
                 "data: {\"choices\":[{\"delta\":{\"tool_calls\":{\"index\":0}}}]}\n\n"
                 "data: {\"choices\":[{\"delta\":{\"tool_calls\":[1,\"x\",null]}}]}\n\n" + A + "\n",
                 "text:A", "", true, false});
    v.push_back({"bad_index", frag_line("{\"index\":\"one\",\"function\":{\"name\":\"f\"}}"),
                 "error:malformed event: tool call index", "", false, false});
    v.push_back({"index_list", frag_line("{\"index\":[1],\"function\":{\"name\":\"f\"}}"),
                 "error:malformed event: tool call index", "", false, false});
    v.push_back({"function_not_object", frag_line("{\"index\":0,\"function\":\"f\"}"),
                 "error:malformed event: function is not an object", "", false, false});
    v.push_back({"content_types", "data: {\"choices\":[{\"delta\":{\"content\":5}}]}\n\n"
                                  "data: {\"choices\":[{\"delta\":{\"content\":[\"x\"]}}]}\n\n" + A + "\n",
                 "text:A", "", true, false});
    v.push_back({"utf8_split", content_line("\"你好😀 \\\"q\\\" \\\\ \\n\"") + "\n",
                 "text:你好😀 \"q\" \\ \n", "", true, false});
    v.push_back({"invalid_utf8", content_line("\"a\xff" "b\xe4\xbd" "c\"") + "\n",
                 "text:a\xef\xbf\xbd" "b\xef\xbf\xbd" "c", "", true, false});
    v.push_back({"payload_strip_unicode_space", "data:\xe3\x80\x80{\"choices\":[{\"delta\":{\"content\":\" A \"}}]}\xe3\x80\x80\n",
                 "text: A ", "", true, false});
    return v;
}

int mode_unit() {
    int cases = 0, bad = 0;
    for (const auto & c : unit_cases()) {
        std::string first_mismatch;
        // every split from 1 byte to the whole body must give the expected run
        for (size_t n = 0; n <= c.body.size(); n++) {
            const ParseRun r = parse_in_pieces(c.body, n);
            const std::string ev = compact_events(r.events), calls = compact_calls(r.calls);
            if (ev != c.events || calls != c.calls || r.parsed_anything != c.parsed_anything || r.done != c.done) {
                first_mismatch = "split " + std::to_string(n) + ": events [" + ev + "] calls [" + calls +
                                 "] parsed " + std::to_string(r.parsed_anything) + " done " + std::to_string(r.done);
                break;
            }
        }
        cases++;
        if (first_mismatch.empty()) {
            printf("ok   %s (%zu splits)\n", c.id.c_str(), c.body.size() + 1);
        } else {
            bad++;
            printf("FAIL %s: %s\n     want events [%s] calls [%s] parsed %d done %d\n", c.id.c_str(),
                   first_mismatch.c_str(), c.events.c_str(), c.calls.c_str(), (int) c.parsed_anything, (int) c.done);
        }
    }
    // the \r\n split state across feeds, explicitly: "...\r" then "\n..."
    {
        SseParser p;
        std::vector<SseParser::Event> ev;
        const std::string a = content_line("\"A\"") + "\r", b = "\n" + content_line("\"B\"");
        p.feed(a.data(), a.size(), ev);
        p.feed(b.data(), b.size(), ev);
        const std::string before_finish = compact_events(ev);
        p.finish(ev);
        cases++;
        const bool ok = before_finish == "text:A" && compact_events(ev) == "text:A | text:B";
        bad += ok ? 0 : 1;
        printf("%s crlf_state_across_feeds: before finish [%s] after [%s]\n", ok ? "ok  " : "FAIL",
               before_finish.c_str(), compact_events(ev).c_str());
    }
    printf("%s\n", dump({{"unit", "sse"}, {"cases", cases}, {"mismatches", bad}}).c_str());
    return bad == 0 ? 0 : 1;
}

// ---- chat / warm / abort --------------------------------------------------------------------------

struct Runner {
    Settings s;
    std::shared_ptr<LlmClient> client;
    LlmStreams streams;
    std::shared_ptr<void> owner = std::make_shared<int>(0);
    Clock::time_point t0 = Clock::now();
    std::string body;

    double t_ms() const { return std::chrono::duration<double, std::milli>(Clock::now() - t0).count(); }

    void print_item(const std::string & label, const LlmItem & it) {
        Json j = {{"stream", label}, {"t_ms", t_ms()}};
        switch (it.type) {
            case LlmItem::Type::Text: j["type"] = "text"; j["text"] = it.text; break;
            case LlmItem::Type::ToolCalls: j["type"] = "tool_calls"; j["calls"] = calls_json(it.calls); break;
            case LlmItem::Type::End: j["type"] = "end"; break;
            case LlmItem::Type::Failed: j["type"] = "failed"; j["error"] = it.error; break;
            case LlmItem::Type::Timeout: j["type"] = "timeout"; break;
        }
        emit(j);
    }

    void print_stats(const std::string & label, const std::shared_ptr<LlmStream> & st) {
        const LlmStreamStats x = st->stats();
        emit({{"stream", label},
              {"t_ms", t_ms()},
              {"stats",
               {{"kind", st->kind() == LlmStream::Kind::Chat ? "chat" : "warm"},
                {"attempts", x.attempts},
                {"mutex_wait_ms", x.mutex_wait_ms},
                {"reused_socket", x.reused_socket},
                {"headers_ms", x.headers_ms},
                {"first_content_ms", x.first_content_ms},
                {"stalled", x.stalled},
                {"post_abort_warm", x.post_abort_warm},
                {"error", x.error},
                {"http_status", x.http_status},
                {"produced", st->produced()},
                {"failed_before_content", st->failed_before_content()},
                {"done", st->done()}}}});
    }

    // the consumer loop of a turn thread: next() until a terminal item (a 120 s guard against a hang)
    LlmItem::Type consume(const std::string & label, const std::shared_ptr<LlmStream> & st,
                          std::optional<Clock::time_point> stop_at = std::nullopt) {
        const auto guard = Clock::now() + std::chrono::seconds(120);
        for (;;) {
            const auto until = stop_at && *stop_at < guard ? *stop_at : guard;
            const LlmItem it = st->next(until);
            if (it.type == LlmItem::Type::Timeout) {
                if (stop_at && Clock::now() >= *stop_at) {
                    return LlmItem::Type::Timeout;  // the caller's moment (abort)
                }
                print_item(label, it);
                return LlmItem::Type::Timeout;
            }
            print_item(label, it);
            if (it.terminal()) {
                return it.type;
            }
        }
    }

    std::shared_ptr<LlmStream> chat() { return streams.start_chat(client, body, owner); }

    void sleep_ms(long ms) {
        if (ms > 0) std::this_thread::sleep_for(std::chrono::milliseconds(ms));
    }
};

const char * type_name(LlmItem::Type t) {
    switch (t) {
        case LlmItem::Type::Text: return "text";
        case LlmItem::Type::ToolCalls: return "tool_calls";
        case LlmItem::Type::End: return "end";
        case LlmItem::Type::Failed: return "failed";
        case LlmItem::Type::Timeout: return "timeout";
    }
    return "?";
}

int finish_run(const Args & a, Runner & r, LlmItem::Type main_type) {
    r.streams.close_and_join();
    emit({{"summary", {{"mode", a.mode}, {"main", type_name(main_type)}, {"t_ms", r.t_ms()}}}});
    if (!a.expect.empty() && a.expect != type_name(main_type)) {
        fprintf(stderr, "expected %s, got %s\n", a.expect.c_str(), type_name(main_type));
        return 1;
    }
    return 0;
}

int mode_requests(const Args & a) {
    if (a.origin.empty()) {
        usage();
        return 2;
    }
    Runner r;
    if (!build_settings(a, r.s)) return 2;
    Json messages, tools;
    if (!load_messages_tools(a, messages, tools)) return 2;
    r.body = chat_body(r.s, messages, tools, a.tool_choice);
    r.client = std::make_shared<LlmClient>(r.s);
    r.t0 = Clock::now();
    LlmItem::Type main_type = LlmItem::Type::Timeout;

    if (a.mode == "chat") {
        if (a.warm_first) {
            auto w = r.streams.start_warm(r.client, r.owner);
            w->join();
            r.print_item("warm", w->next());
            r.print_stats("warm", w);
            r.sleep_ms(a.gap_ms);
        }
        std::vector<std::pair<std::string, std::shared_ptr<LlmStream>>> unjoined;
        for (int i = 0; i < a.chats; i++) {
            if (i > 0) r.sleep_ms(a.gap_ms);
            const std::string label = "chat" + std::to_string(i + 1);
            auto st = r.chat();
            // a speculative stream has no consumer until it is adopted: its first-token deadline is first
            // checked by the next() at adoption (plan R11)
            r.sleep_ms(a.first_next_ms);
            const auto t = r.consume(label, st);
            if (a.no_join) {
                // a session's next hop never joins the previous stream: the next chat may meet it still
                // reading after its terminal item (the post-[DONE] drain)
                unjoined.emplace_back(label, st);
            } else {
                st->join();  // the tool only: the stats are final once the thread is done
                r.print_stats(label, st);
            }
            if (i == 0) main_type = t;
        }
        for (auto & [label, st] : unjoined) {
            st->join();
            r.print_stats(label, st);
        }
        return finish_run(a, r, main_type);
    }

    if (a.mode == "warm") {
        std::shared_ptr<LlmStream> holder;
        if (a.during_chat) {
            // a chat holds the client while it streams; the try-lock warm must skip, not wait
            holder = r.chat();
            const LlmItem first = holder->next(Clock::now() + std::chrono::seconds(30));
            r.print_item("chat1", first);
        }
        auto w = r.streams.start_warm(r.client, r.owner);
        w->join();
        const LlmItem wi = w->next();
        r.print_item("warm", wi);
        r.print_stats("warm", w);
        main_type = wi.type;
        if (holder) {
            r.consume("chat1", holder);
            holder->join();
            r.print_stats("chat1", holder);
        }
        if (a.then_chat) {
            r.sleep_ms(a.gap_ms);
            auto c = r.chat();
            r.consume("chat2", c);
            c->join();
            r.print_stats("chat2", c);
        }
        return finish_run(a, r, main_type);
    }

    if (a.mode == "abort" && a.abort_waiting) {
        // chat1 holds the request mutex while it streams; chat2 queues behind it and is aborted there: it
        // must send nothing and give its chats_waiting count back (else every later post-abort warm is
        // skipped)
        auto holder = r.chat();
        r.print_item("chat1", holder->next(Clock::now() + std::chrono::seconds(30)));
        auto w = r.chat();
        const auto limit = Clock::now() + std::chrono::seconds(2);
        while (r.client->chats_waiting() < 1 && Clock::now() < limit) {
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        emit({{"stream", "chat2"}, {"t_ms", r.t_ms()}, {"chats_waiting", r.client->chats_waiting()}});
        w->abort(true);
        const LlmItem wi = w->next();
        r.print_item("chat2", wi);
        main_type = wi.type;
        w->join();
        r.print_stats("chat2", w);
        emit({{"stream", "chat2"}, {"t_ms", r.t_ms()}, {"chats_waiting_after", r.client->chats_waiting()}});
        r.consume("chat1", holder);
        holder->join();
        r.print_stats("chat1", holder);
        return finish_run(a, r, main_type);
    }

    if (a.mode == "abort") {
        if (a.abort_after_ms < 0) {
            usage();
            return 2;
        }
        auto st = r.chat();
        const auto t_abort = Clock::now() + std::chrono::milliseconds(a.abort_after_ms);
        const auto t = r.consume("chat1", st, t_abort);
        std::shared_ptr<LlmStream> waiting;
        if (t != LlmItem::Type::Timeout) {
            emit({{"stream", "chat1"}, {"t_ms", r.t_ms()}, {"note", "ended before the abort"}});
        } else {
            if (a.waiting_chat) {
                // a second chat queues on the client mutex before the abort (§4.8.4: then no warm)
                waiting = r.chat();
                const auto limit = Clock::now() + std::chrono::seconds(2);
                while (r.client->chats_waiting() < 1 && Clock::now() < limit) {
                    std::this_thread::sleep_for(std::chrono::milliseconds(1));
                }
                emit({{"stream", "chat2"}, {"t_ms", r.t_ms()}, {"chats_waiting", r.client->chats_waiting()}});
            }
            st->abort(!a.abort_close);
            emit({{"stream", "chat1"}, {"t_ms", r.t_ms()}, {"note", a.abort_close ? "abort(false)" : "abort(true)"}});
        }
        const LlmItem after = st->next();
        r.print_item("chat1", after);
        main_type = after.type;
        st->join();
        r.print_stats("chat1", st);
        if (waiting) {
            r.consume("chat2", waiting);
            waiting->join();
            r.print_stats("chat2", waiting);
        }
        if (a.then_chat) {
            r.sleep_ms(a.gap_ms);
            auto c = r.chat();
            r.consume("chat3", c);
            c->join();
            r.print_stats("chat3", c);
        }
        return finish_run(a, r, main_type);
    }
    usage();
    return 2;
}

// ---- streams: the LlmStreams / BodyFn contract session.cpp relies on (interfaces §6.4, §12 F5, F9) ----

double ms_between(Clock::time_point a, Clock::time_point b) {
    return std::chrono::duration<double, std::milli>(b - a).count();
}

template <class F> bool wait_until_true(F pred, long limit_ms) {
    const auto end = Clock::now() + std::chrono::milliseconds(limit_ms);
    while (!pred()) {
        if (Clock::now() >= end) return false;
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    return true;
}

// next() until a terminal item (or the limit: Timeout), collecting the text
LlmItem next_terminal(const std::shared_ptr<LlmStream> & st, std::string & text, long limit_ms = 30000) {
    const auto until = Clock::now() + std::chrono::milliseconds(limit_ms);
    for (;;) {
        LlmItem it = st->next(until);
        if (it.type != LlmItem::Type::Text) return it;
        text += it.text;
    }
}

Json item_brief(const LlmItem & it) {
    Json j = {{"type", type_name(it.type)}};
    if (!it.error.empty()) j["error"] = it.error;
    return j;
}

int scenario_out(const std::string & name, bool ok, const Json & details) {
    Json j = {{"scenario", name}, {"ok", ok}};
    for (auto it = details.begin(); it != details.end(); ++it) j[it.key()] = it.value();
    emit(j);
    return ok ? 0 : 1;
}

int mode_streams(const Args & a) {
    if (a.origin.empty() || a.scenario.empty()) {
        usage();
        return 2;
    }
    Runner r;
    if (!build_settings(a, r.s)) return 2;
    Json messages, tools;
    if (!load_messages_tools(a, messages, tools)) return 2;
    r.body = chat_body(r.s, messages, tools, a.tool_choice);
    r.client = std::make_shared<LlmClient>(r.s);
    r.t0 = Clock::now();
    const std::string & sc = a.scenario;
    using Opt = std::optional<std::string>;
    const auto main_id = std::this_thread::get_id();

    if (sc == "close_live") {
        // Session::close() on a stream mid-answer: one close() aborts it (no post-abort warm), and every
        // later start_* returns nullptr without starting anything (§12 F5)
        auto st = r.chat();
        const LlmItem first = st->next(Clock::now() + std::chrono::seconds(10));
        const size_t running_before = r.streams.running();
        const auto c0 = Clock::now();
        r.streams.close();
        const double close_ms = ms_between(c0, Clock::now());
        const LlmItem after = st->next(Clock::now() + std::chrono::seconds(10));
        std::atomic<bool> bodyfn_ran{false};
        auto again = r.streams.start_chat(r.client, r.body, r.owner);
        auto warm = r.streams.start_warm(r.client, r.owner);
        auto spec = r.streams.start_chat(r.client, LlmStream::BodyFn([&](LlmStream &) {
            bodyfn_ran = true;
            return Opt(r.body);
        }), r.owner);
        const auto c1 = Clock::now();
        r.streams.close();  // idempotent
        const double close2_ms = ms_between(c1, Clock::now());
        const bool done = wait_until_true([&] { return st->done(); }, 5000);
        const double done_ms = ms_between(c0, Clock::now());
        r.streams.close_and_join();
        const LlmStreamStats x = st->stats();
        const size_t running_after = r.streams.running();
        const bool ok = first.type == LlmItem::Type::Text && running_before == 1 && close_ms < 50 &&
                        after.type == LlmItem::Type::Failed && after.error == "aborted" && !again && !warm &&
                        !spec && !bodyfn_ran && close2_ms < 50 && done && !x.post_abort_warm &&
                        x.error == "aborted" && running_after == 0;
        return scenario_out(sc, ok, {{"first", item_brief(first)}, {"running_before", running_before},
                                     {"close_ms", close_ms}, {"after", item_brief(after)},
                                     {"start_after_close_null", {!again, !warm, !spec}},
                                     {"bodyfn_ran", bodyfn_ran.load()}, {"close2_ms", close2_ms},
                                     {"close_to_done_ms", done_ms}, {"post_abort_warm", x.post_abort_warm},
                                     {"error", x.error}, {"running_after", running_after}});
    }

    if (sc == "bodyfn_skip") {
        // the speculative BodyFn refuses (job id no longer current): no request, Failed "skipped", and the
        // owner (the Session) is released before done()
        auto own = std::make_shared<int>(7);
        std::atomic<bool> other_thread{false};
        auto st = r.streams.start_chat(r.client, LlmStream::BodyFn([&](LlmStream &) {
            other_thread = std::this_thread::get_id() != main_id;
            return Opt();
        }), own);
        std::string text;
        const LlmItem it = next_terminal(st, text, 10000);
        const bool done = wait_until_true([&] { return st->done(); }, 5000);
        const long owner_refs = own.use_count();
        st->join();
        const LlmStreamStats x = st->stats();
        const bool ok = it.type == LlmItem::Type::Failed && it.error == "skipped" && done && owner_refs == 1 &&
                        x.attempts == 0 && st->failed_before_content() && !st->produced() && other_thread;
        return scenario_out(sc, ok, {{"item", item_brief(it)}, {"owner_use_count_after_done", owner_refs},
                                     {"attempts", x.attempts}, {"failed_before_content", st->failed_before_content()},
                                     {"bodyfn_on_stream_thread", other_thread.load()}});
    }

    if (sc == "bodyfn_body") {
        // the speculative path while the answer's chat still holds the client: the BodyFn runs at once on
        // the stream thread, before the request mutex and with no LlmStream lock held, and the stream it
        // gets is the one start_chat returned (shared_from_this)
        auto holder = r.chat();
        const LlmItem h1 = holder->next(Clock::now() + std::chrono::seconds(10));
        std::atomic<bool> called{false}, other_thread{false}, took_own_lock{false};
        std::atomic<int> waiting_at_call{-1};
        std::atomic<long long> call_us{-1};
        std::mutex rec_mu;
        std::shared_ptr<LlmStream> recorded;
        const auto t_start = Clock::now();
        auto st = r.streams.start_chat(r.client, LlmStream::BodyFn([&](LlmStream & self) {
            other_thread = std::this_thread::get_id() != main_id;
            (void) self.produced();  // takes LlmStream::mu: deadlocks if the caller held it
            (void) self.stats();
            took_own_lock = true;
            waiting_at_call = r.client->chats_waiting();
            call_us = std::chrono::duration_cast<std::chrono::microseconds>(Clock::now() - t_start).count();
            {
                std::lock_guard<std::mutex> lk(rec_mu);
                recorded = self.shared_from_this();
            }
            called = true;
            return Opt(r.body);
        }), r.owner);
        const bool called_in_time = wait_until_true([&] { return called.load(); }, 3000);
        const bool holder_streaming = !holder->done() && holder->produced();
        const bool queued = wait_until_true([&] { return r.client->chats_waiting() >= 1; }, 3000);
        holder->abort(false);  // hands the client over (close-style: no post-abort warm)
        std::string text;
        const LlmItem it = next_terminal(st, text, 15000);
        st->join();
        holder->join();
        bool same = false;
        {
            std::lock_guard<std::mutex> lk(rec_mu);
            same = recorded == st;
        }
        const LlmStreamStats x = st->stats();
        const bool ok = h1.type == LlmItem::Type::Text && called_in_time && holder_streaming && other_thread &&
                        took_own_lock && waiting_at_call == 0 && same && queued &&
                        it.type == LlmItem::Type::End && x.attempts == 1;
        r.streams.close_and_join();
        return scenario_out(sc, ok, {{"holder_first", item_brief(h1)}, {"bodyfn_call_ms", call_us.load() / 1000.0},
                                     {"holder_still_streaming_at_call", holder_streaming},
                                     {"bodyfn_on_stream_thread", other_thread.load()},
                                     {"bodyfn_could_lock_stream", took_own_lock.load()},
                                     {"chats_waiting_at_call", waiting_at_call.load()},
                                     {"queued_after_bodyfn", queued}, {"self_is_returned_stream", same},
                                     {"item", item_brief(it)}, {"text", text}, {"attempts", x.attempts}});
    }

    if (sc == "close_during_bodyfn") {
        // close() while the BodyFn waits (on Session::mu, in a session): the stream sends nothing
        std::atomic<bool> returned{false};
        auto st = r.streams.start_chat(r.client, LlmStream::BodyFn([&](LlmStream &) {
            std::this_thread::sleep_for(std::chrono::milliseconds(300));
            returned = true;
            return Opt(r.body);
        }), r.owner);
        r.sleep_ms(100);
        const auto c0 = Clock::now();
        r.streams.close();
        const double close_ms = ms_between(c0, Clock::now());
        const LlmItem it = st->next(Clock::now() + std::chrono::seconds(5));
        const bool done = wait_until_true([&] { return st->done(); }, 5000);
        const double done_ms = ms_between(c0, Clock::now());
        r.streams.close_and_join();
        const LlmStreamStats x = st->stats();
        const bool ok = close_ms < 50 && it.type == LlmItem::Type::Failed && it.error == "aborted" && done &&
                        returned && x.attempts == 0;
        return scenario_out(sc, ok, {{"close_ms", close_ms}, {"item", item_brief(it)},
                                     {"bodyfn_returned_a_body", returned.load()}, {"close_to_done_ms", done_ms},
                                     {"attempts", x.attempts}});
    }

    if (sc == "reap") {
        // done() streams that nobody joined: running() leaves them out, reap() and the reap inside
        // start_chat join them (llm reap DEBUG lines after each mark), and both return at once (§12 F9)
        auto w = r.streams.start_warm(r.client, r.owner);
        const bool warm_done = wait_until_true([&] { return w->done(); }, 5000);
        const size_t running_after_warm = r.streams.running();
        fprintf(stderr, "mark: reap() with a done, unjoined warm\n");
        const auto r0 = Clock::now();
        r.streams.reap();
        const double reap_ms = ms_between(r0, Clock::now());
        auto st = r.chat();
        const size_t running_with_chat = r.streams.running();
        std::string text;
        const LlmItem it = next_terminal(st, text);
        const bool chat_done = wait_until_true([&] { return st->done(); }, 5000);
        const size_t running_after_chat = r.streams.running();
        fprintf(stderr, "mark: start_chat with a done, unjoined chat\n");
        const auto s0 = Clock::now();
        auto st2 = r.chat();
        const double start_ms = ms_between(s0, Clock::now());
        const size_t running_with_chat2 = r.streams.running();
        std::string text2;
        const LlmItem it2 = next_terminal(st2, text2);
        fprintf(stderr, "mark: end\n");
        r.streams.close_and_join();
        const bool ok = warm_done && running_after_warm == 0 && reap_ms < 20 && running_with_chat == 1 &&
                        it.type == LlmItem::Type::End && chat_done && running_after_chat == 0 && start_ms < 20 &&
                        running_with_chat2 == 1 && it2.type == LlmItem::Type::End;
        return scenario_out(sc, ok, {{"running_after_warm_done", running_after_warm}, {"reap_ms", reap_ms},
                                     {"running_with_chat", running_with_chat}, {"chat", item_brief(it)},
                                     {"running_after_chat_done", running_after_chat},
                                     {"start_chat_with_reap_ms", start_ms}, {"running_with_chat2", running_with_chat2},
                                     {"chat2", item_brief(it2)}, {"chat2_reused", st2->stats().reused_socket}});
    }

    if (sc == "close_cuts_warm") {
        // abort(true) mid-answer starts the post-abort warm; close() must cut that warm at once (abort(false)
        // on an aborted stream stops kWarmOwner's GET), not leave it to its 3 s timeout.  The driver's proxy
        // holds the GET so the warm is still in flight at the close.
        auto st = r.chat();
        const LlmItem first = st->next(Clock::now() + std::chrono::seconds(10));
        const auto a0 = Clock::now();
        st->abort(true);
        const bool warm_started = wait_until_true([&] { return st->stats().post_abort_warm; }, 3000);
        const double warm_start_ms = ms_between(a0, Clock::now());
        r.sleep_ms(200);
        const bool done_before_close = st->done();
        const auto c0 = Clock::now();
        r.streams.close();
        const double close_ms = ms_between(c0, Clock::now());
        const bool done = wait_until_true([&] { return st->done(); }, 5000);
        const double close_to_done_ms = ms_between(c0, Clock::now());
        r.streams.close_and_join();
        const LlmStreamStats x = st->stats();
        const bool ok = first.type == LlmItem::Type::Text && warm_started && !done_before_close && close_ms < 50 &&
                        done && close_to_done_ms < 500 && x.error == "aborted";
        return scenario_out(sc, ok, {{"first", item_brief(first)}, {"post_abort_warm", x.post_abort_warm},
                                     {"warm_started_after_abort_ms", warm_start_ms},
                                     {"done_before_close", done_before_close}, {"close_ms", close_ms},
                                     {"close_to_done_ms", close_to_done_ms}, {"error", x.error}});
    }

    if (sc == "race_close_start") {
        // close() on one thread against start_chat / start_warm / start_chat(BodyFn) on another: no start
        // that began after close() returned may yield a stream, and close_and_join leaves every stream done
        std::mt19937 rng(20261219);
        int escapes = 0, not_done = 0, started = 0, nulls = 0, aborted = 0;
        for (int i = 0; i < a.iterations; i++) {
            auto client = std::make_shared<LlmClient>(r.s);
            LlmStreams streams;
            std::atomic<bool> closed{false};
            std::vector<std::shared_ptr<LlmStream>> got;
            int escapes_i = 0, nulls_i = 0;
            const int delay_us = std::uniform_int_distribution<int>(0, 3000)(rng);
            std::thread starter([&] {
                for (int k = 0; k < 12; k++) {
                    const bool closed_before = closed.load();
                    std::shared_ptr<LlmStream> s;
                    if (k % 3 == 0) {
                        s = streams.start_chat(client, r.body, r.owner);
                    } else if (k % 3 == 1) {
                        s = streams.start_warm(client, r.owner);
                    } else {
                        s = streams.start_chat(client, LlmStream::BodyFn([&](LlmStream &) { return Opt(r.body); }),
                                               r.owner);
                    }
                    if (s) {
                        got.push_back(s);
                        escapes_i += closed_before ? 1 : 0;
                    } else {
                        nulls_i++;
                    }
                    std::this_thread::sleep_for(std::chrono::microseconds(200));
                }
            });
            std::thread closer([&] {
                std::this_thread::sleep_for(std::chrono::microseconds(delay_us));
                streams.close();
                closed.store(true);
            });
            starter.join();
            closer.join();
            streams.close_and_join();
            for (const auto & s : got) {
                not_done += s->done() ? 0 : 1;
                aborted += s->aborted() ? 1 : 0;
            }
            escapes += escapes_i;
            nulls += nulls_i;
            started += (int) got.size();
        }
        const bool ok = escapes == 0 && not_done == 0 && started > 0 && nulls > 0;
        return scenario_out(sc, ok, {{"iterations", a.iterations}, {"started", started}, {"null_after_close", nulls},
                                     {"aborted", aborted}, {"started_after_close_returned", escapes},
                                     {"not_done_after_close_and_join", not_done}});
    }

    if (sc == "race_reap_start") {
        // two threads each alternate start_chat / start_warm with reap() and running(), as a turn thread and
        // the reader (or the ASR early callback) do; nothing returns nullptr, and the list drains to empty
        std::atomic<int> started{0}, nulls{0};
        auto worker = [&](unsigned seed) {
            std::mt19937 rng(seed);
            for (int k = 0; k < a.iterations; k++) {
                auto s = k % 2 == 0 ? r.streams.start_chat(r.client, r.body, r.owner)
                                    : r.streams.start_warm(r.client, r.owner);
                (s ? started : nulls)++;
                r.streams.reap();
                (void) r.streams.running();
                std::this_thread::sleep_for(std::chrono::milliseconds(std::uniform_int_distribution<int>(0, 4)(rng)));
            }
        };
        std::thread t1(worker, 1u), t2(worker, 2u);
        t1.join();
        t2.join();
        const bool drained = wait_until_true([&] {
            r.streams.reap();
            return r.streams.running() == 0;
        }, 60000);
        const size_t running_end = r.streams.running();
        r.streams.close_and_join();
        const bool ok = started == 2 * a.iterations && nulls == 0 && drained && running_end == 0;
        return scenario_out(sc, ok, {{"iterations_per_thread", a.iterations}, {"started", started.load()},
                                     {"null", nulls.load()}, {"drained", drained}, {"running_end", running_end}});
    }
    fprintf(stderr, "unknown --scenario %s\n", sc.c_str());
    usage();
    return 2;
}

}  // namespace

int llm_main(int argc, char ** argv) {
    // As in the gateway process (server.cpp main, review R3): the resolver bound, before any thread
    const std::string res_options = llm_process_init();
    Args a;
    if (parse_args(argc, argv, a) != 0) {
        usage();
        return 2;
    }
    set_log_level(parse_log_level(a.log_level.empty() ? "INFO" : a.log_level));
    EB_LOGD("llm", "resolver RES_OPTIONS=%s", res_options.c_str());
    // As in the gateway process (llm.h LlmClient precondition): without this, a close() that lands while
    // a stream writes its request kills the tool with SIGPIPE (seen in race_close_start under TSan).
    signal(SIGPIPE, SIG_IGN);
    if (a.mode == "body") return mode_body(a);
    if (a.mode == "sse") return mode_sse(a);
    if (a.mode == "unit") return mode_unit();
    if (a.mode == "chat" || a.mode == "warm" || a.mode == "abort") return mode_requests(a);
    if (a.mode == "streams") return mode_streams(a);
    fprintf(stderr, "unknown --llm-check mode %s\n", a.mode.c_str());
    usage();
    return 2;
}

}  // namespace gwtool
}  // namespace eb
