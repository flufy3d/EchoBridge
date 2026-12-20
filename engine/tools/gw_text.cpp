// The text module's --selftest groups (gateway_tool.h, phase 3 plan §6.1).  Each group runs one text.h
// function over the cases scripts/gateway_text_cases.py wrote from the real Python functions
// (var/gateway_selftest/cases.json) and compares the result exactly; tts_chunker_url_props compares
// properties of the spoken text instead (url_props below).  The case fields are this module's own
// format (interfaces §7: "each generator owns its case fields").

#include "gateway_tool.h"

#include "text.h"

#include "asr_text.h"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <functional>
#include <random>
#include <stdexcept>
#include <map>
#include <string>
#include <vector>

namespace eb {
namespace gwtool {

namespace {

struct Run {
    GroupResult r;
    Json counts = Json::object();  // per-case "source" tally, reported in info

    void fail(const Json & c, const Json & want, const Json & got) {
        r.mismatches++;
        if (r.failures.size() < 20) {
            Json f = Json::object();
            f["id"] = c.is_object() && c.contains("id") ? c["id"] : Json();
            f["case"] = c;
            f["want"] = want;
            f["got"] = got;
            r.failures.push_back(std::move(f));
        }
    }
    void check(const Json & c, const Json & want, const Json & got) {
        // dump() compares type, value and key order: Json == ignores int/float and order differences
        if (want.dump() != got.dump()) {
            fail(c, want, got);
        }
    }
};

using CaseFn = std::function<void(const Json & c, Run & run)>;

std::string from_hex(const std::string & h) {
    std::string out;
    for (size_t i = 0; i + 1 < h.size(); i += 2) {
        out.push_back((char) std::stoi(h.substr(i, 2), nullptr, 16));
    }
    if (h.size() % 2) {
        throw std::runtime_error("odd hex length");
    }
    return out;
}

std::string to_hex(const std::string & b) {
    static const char hex[] = "0123456789abcdef";
    std::string out;
    for (unsigned char c : b) {
        out.push_back(hex[c >> 4]);
        out.push_back(hex[c & 15]);
    }
    return out;
}

Json strings(const std::vector<std::string> & v) {
    Json a = Json::array();
    for (const auto & s : v) {
        a.push_back(s);
    }
    return a;
}

ChunkParams chunk_params(const Json & c) {
    ChunkParams p;
    if (c.contains("params")) {
        const Json & j = c.at("params");
        p.first_soft_max = j.at("first_soft_max").get<int>();
        p.first_hard_max = j.at("first_hard_max").get<int>();
        p.next_clause_min = j.at("next_clause_min").get<int>();
        p.next_hard_max = j.at("next_hard_max").get<int>();
    }
    return p;
}

void tally(const Json & c, Run & run) {
    const std::string src = c.value("source", "python");
    run.counts[src] = run.counts.value(src, 0) + 1;
}

// tts_chunker_url_props (review TEXT-R3): what a URL stream speaks, compared with properties the
// generator derives from the full text, not with a chunker model.  `letters` drops whitespace and
// STRONG/CLAUSE punctuation (text.py:29-31), the only things pop and split_for_tts may drop or move;
// `cjk` keeps U+4E00-U+9FFF; `found` lists the case's forbidden substrings (URL pieces) that some
// chunk holds, ASCII letters compared case-insensitively.
Json url_props(const Json & c, const std::vector<std::string> & chunks) {
    static constexpr std::u32string_view kPunct = U"。！？!?；;\n，,、：:～~…";
    std::u32string letters, cjk;
    for (const auto & s : chunks) {
        for (char32_t cp : utf8_to_u32(s)) {
            if (py_isspace((uint32_t) cp) || kPunct.find(cp) != std::u32string_view::npos) {
                continue;
            }
            letters.push_back(cp);
            if (cp >= 0x4E00 && cp <= 0x9FFF) {
                cjk.push_back(cp);
            }
        }
    }
    Json found = Json::array();
    for (const auto & f : c.at("forbid")) {
        const std::string x = f.get<std::string>();
        for (std::string s : chunks) {
            for (char & ch : s) {
                ch = ch >= 'A' && ch <= 'Z' ? (char) (ch - 'A' + 'a') : ch;
            }
            if (s.find(x) != std::string::npos) {
                found.push_back(x);
                break;
            }
        }
    }
    Json got = Json::object();
    got["letters"] = u32_to_utf8(letters);
    got["cjk"] = u32_to_utf8(cjk);
    got["found"] = std::move(found);
    return got;
}

const std::map<std::string, CaseFn> & groups() {
    static const std::map<std::string, CaseFn> g = {
        {"clean_for_tts",
         [](const Json & c, Run & run) { run.check(c, c.at("want"), clean_for_tts(c.at("in").get<std::string>())); }},
        {"has_speakable",
         [](const Json & c, Run & run) { run.check(c, c.at("want"), has_speakable(c.at("in").get<std::string>())); }},
        {"pop_tts_chunk",
         [](const Json & c, Run & run) {
             const PopResult r = pop_tts_chunk(c.at("in").get<std::string>(), c.at("first").get<bool>(), chunk_params(c));
             run.check(c, c.at("want"), Json::array({r.chunk, r.rest}));
         }},
        {"pop_tts_chunk_streaming",
         [](const Json & c, Run & run) {
             tally(c, run);
             const PopResult r =
                 pop_tts_chunk_streaming(c.at("in").get<std::string>(), c.at("first").get<bool>(), chunk_params(c));
             run.check(c, c.at("want"), Json::array({r.chunk, r.rest}));
         }},
        {"split_for_tts",
         [](const Json & c, Run & run) {
             const std::string in = c.at("in").get<std::string>();
             std::vector<std::string> got;
             if (c.contains("args")) {
                 const Json & a = c.at("args");
                 got = split_for_tts(in, a.at(0).get<int>(), a.at(1).get<int>(), a.at(2).get<int>());
             } else {
                 got = split_for_tts(in);
             }
             run.check(c, c.at("want"), strings(got));
         }},
        {"tts_chunker",
         [](const Json & c, Run & run) {
             tally(c, run);
             TtsChunker ch;
             Json pushes = Json::array();
             for (const auto & d : c.at("deltas")) {
                 pushes.push_back(strings(ch.push(d.get<std::string>())));
             }
             Json got = Json::object();
             got["push"] = std::move(pushes);
             got["flush"] = strings(ch.flush());
             run.check(c, c.at("want"), got);
         }},
        {"tts_chunker_url_props",
         [](const Json & c, Run & run) {
             tally(c, run);
             TtsChunker ch;
             std::vector<std::string> chunks;
             for (const auto & d : c.at("deltas")) {
                 for (auto & s : ch.push(d.get<std::string>())) {
                     chunks.push_back(std::move(s));
                 }
             }
             for (auto & s : ch.flush()) {
                 chunks.push_back(std::move(s));
             }
             run.check(c, c.at("want"), url_props(c, chunks));
         }},
        {"is_stop_command",
         [](const Json & c, Run & run) { run.check(c, c.at("want"), is_stop_command(c.at("in").get<std::string>())); }},
        {"is_hotword_echo",
         [](const Json & c, Run & run) {
             run.check(c, c.at("want"),
                       is_hotword_echo(c.at("in").get<std::string>(), c.at("hotwords").get<std::vector<std::string>>()));
         }},
        {"parse_hotwords",
         [](const Json & c, Run & run) {
             const auto r = parse_hotwords(c.at("in"));
             run.check(c, c.at("want"), r ? strings(*r) : Json());
         }},
        {"asr_override",
         [](const Json & c, Run & run) {
             const auto r = asr_override_from(c.at("event"), c.at("session"));
             Json got;
             if (r) {
                 got = Json::object();
                 got["hotwords"] = strings(r->hotwords);
                 got["context"] = r->context;
             }
             run.check(c, c.at("want"), got);
         }},
        {"full_duplex",
         [](const Json & c, Run & run) {
             const std::string kind = c.at("kind").get<std::string>();
             if (kind == "flag") {
                 run.check(c, c.at("want"), py_truthy_flag(c.at("in")));
             } else if (kind == "request") {
                 run.check(c, c.at("want"), full_duplex_requested(c.at("event"), c.at("session")));
             } else {
                 throw std::runtime_error("unknown kind");
             }
         }},
        {"py_str", [](const Json & c, Run & run) { run.check(c, c.at("want"), py_str(c.at("in"))); }},
        {"build_system_prompt",
         [](const Json & c, Run & run) {
             // session.py:322-336: a non-string instructions value becomes ""
             const Json & raw = c.at("raw");
             const std::string instructions = raw.is_string() ? raw.get<std::string>() : std::string();
             const std::string prompt = build_system_prompt(instructions);
             const TextFingerprint fp = instructions_fingerprint(instructions);
             Json got = Json::object();
             got["sha256"] = sha256_hex(prompt);
             got["bytes"] = prompt.size();
             got["fingerprint"] = Json::array({fp.chars, fp.bytes, fp.sha256_8});
             run.check(c, c.at("want"), got);
         }},
        {"convert_tools",
         [](const Json & c, Run & run) {
             const Json converted = convert_tools(c.at("in"));
             Json names = Json::array();
             for (const auto & n : available_tool_names(converted)) {
                 names.push_back(n);
             }
             Json got = Json::object();
             got["tools"] = converted;
             got["names"] = std::move(names);
             run.check(c, c.at("want"), got);
         }},
        {"extract_tool_results",
         [](const Json & c, Run & run) {
             Json got = Json::array();
             for (const auto & t : extract_tool_results(c.at("in"))) {
                 got.push_back(Json::array({t.call_id, t.text}));
             }
             run.check(c, c.at("want"), got);
         }},
        {"extract_fields",
         [](const Json & c, Run & run) {
             Json got = Json::object();
             got["audio"] = extract_audio_b64(c.at("in"));
             got["text"] = extract_text(c.at("in"));
             run.check(c, c.at("want"), got);
         }},
        {"json_arguments", [](const Json & c, Run & run) { run.check(c, c.at("want"), json_arguments(c.at("in"))); }},
        {"b64_decode",
         [](const Json & c, Run & run) {
             std::string out;
             const bool ok = b64_decode_lenient(c.at("in").get<std::string>(), out);
             Json got = Json::object();
             got["ok"] = ok;
             got["hex"] = ok ? to_hex(out) : std::string();
             run.check(c, c.at("want"), got);
         }},
        {"b64_encode",
         [](const Json & c, Run & run) {
             const std::string bytes = from_hex(c.at("in_hex").get<std::string>());
             run.check(c, c.at("want"), b64_encode(bytes.data(), bytes.size()));
         }},
        {"code_points",
         [](const Json & c, Run & run) {
             const std::string bytes = from_hex(c.at("in_hex").get<std::string>());
             const size_t n = c.at("prefix_n").get<size_t>();
             const std::u32string u = utf8_to_u32(bytes);
             Json cps = Json::array();
             for (char32_t cp : u) {
                 cps.push_back((uint32_t) cp);
             }
             Json got = Json::object();
             got["cps"] = std::move(cps);
             got["len"] = cp_len(bytes);
             got["prefix_hex"] = to_hex(cp_prefix(bytes, n));
             got["roundtrip_hex"] = to_hex(u32_to_utf8(u));
             run.check(c, c.at("want"), got);
         }},
    };
    return g;
}

}  // namespace

GroupResult text_selftest_group(const std::string & group, const Json & cases) {
    const auto & g = groups();
    const auto it = g.find(group);
    if (it == g.end()) {
        return GroupResult{};  // not a text group
    }
    Run run;
    run.r.claimed = true;
    for (const auto & c : cases) {
        run.r.cases++;
        try {
            it->second(c, run);
        } catch (const std::exception & e) {
            run.fail(c, "a well-formed case", std::string("exception: ") + e.what());
        }
    }
    if (!run.counts.empty()) {
        run.r.info["sources"] = run.counts;
    }
    return run.r;
}

// ---- --json-check: parse_frame against Json::parse (review R1, R2) ----------------------------------

namespace {

using JClock = std::chrono::steady_clock;

double ms_between(JClock::time_point a, JClock::time_point b) {
    return std::chrono::duration<double, std::milli>(b - a).count();
}

// type-exact and order-exact equality (Json's operator== equates 1 and 1u and ignores -0.0's sign)
bool strict_equal(const Json & a, const Json & b) {
    if (a.type() != b.type()) {
        return false;
    }
    switch (a.type()) {
        case Json::value_t::object: {
            if (a.size() != b.size()) {
                return false;
            }
            auto ia = a.items().begin();
            auto ib = b.items().begin();
            for (; ia != a.items().end(); ++ia, ++ib) {
                if (ia.key() != ib.key() || !strict_equal(ia.value(), ib.value())) {
                    return false;
                }
            }
            return true;
        }
        case Json::value_t::array: {
            if (a.size() != b.size()) {
                return false;
            }
            for (size_t i = 0; i < a.size(); ++i) {
                if (!strict_equal(a[i], b[i])) {
                    return false;
                }
            }
            return true;
        }
        case Json::value_t::number_float: {
            const double x = a.get<double>(), y = b.get<double>();
            return std::memcmp(&x, &y, sizeof x) == 0;
        }
        default:
            return a == b;
    }
}

// Random JSON text with duplicate keys, wide objects (past FrameBuilder's 16-key index), escapes, raw
// UTF-8, every number form and random whitespace; written by hand because a Json cannot hold duplicates.
struct Gen {
    std::mt19937_64 rng;
    explicit Gen(uint64_t seed) : rng(seed) {}
    int pick(int n) { return (int) (rng() % (uint64_t) n); }
    std::string ws() {
        static const char * w[] = {"", "", "", " ", "\n", "\t ", "\r\n  "};
        return w[pick(7)];
    }
    std::string str() {
        static const char * parts[] = {"a", "b", "k", "type", "你好", "\\u4f60", "\\n", "\\\"", "\\\\", "\\/",
                                       "\\ud83d\\ude00", "😀", "x y", "", "\\u0000", "é", "\\t", "0"};
        std::string out = "\"";
        const int n = pick(4);
        for (int i = 0; i < n; ++i) {
            out += parts[pick(18)];
        }
        return out + "\"";
    }
    std::string key() {
        // a small pool, so duplicates are common; sometimes a wide unique one
        if (pick(4) == 0) {
            return "\"u" + std::to_string(rng() % 100000) + "\"";
        }
        static const char * pool[] = {"\"a\"", "\"b\"", "\"type\"", "\"k\"", "\"\"", "\"\\u0061\"", "\"你\"",
                                      "\"k1\"", "\"k2\"", "\"k3\""};
        return pool[pick(10)];
    }
    std::string num() {
        static const char * nums[] = {"0", "-0", "1", "-1", "42", "9223372036854775807", "-9223372036854775808",
                                      "18446744073709551615", "18446744073709551616", "1.5", "-0.0", "1e3",
                                      "1E-7", "2.5e+300", "1e400", "-1e400", "0.1", "123456789012345678901234567890",
                                      "3.141592653589793", "5e-324"};
        return nums[pick(20)];
    }
    std::string value(int depth) {
        const int k = depth <= 0 ? pick(5) : pick(8);
        switch (k) {
            case 0: return str();
            case 1: return num();
            case 2: return pick(2) ? "true" : "false";
            case 3: return "null";
            case 4: return num();
            case 5: case 6: {
                const int n = pick(3) == 0 ? 16 + pick(30) : pick(6);
                std::string out = "{" + ws();
                for (int i = 0; i < n; ++i) {
                    out += (i ? "," + ws() : "") + key() + ws() + ":" + ws() + value(depth - 1) + ws();
                }
                return out + "}";
            }
            default: {
                const int n = pick(6);
                std::string out = "[" + ws();
                for (int i = 0; i < n; ++i) {
                    out += (i ? "," + ws() : "") + value(depth - 1) + ws();
                }
                return out + "]";
            }
        }
    }
    void mutate(std::string & s) {
        if (s.empty()) {
            s = "x";
            return;
        }
        static const char bytes[] = "{}[]\",:0-.eE \\xtfn\xff\xc3";
        const size_t at = rng() % s.size();
        switch (pick(3)) {
            case 0: s.erase(at, 1); break;
            case 1: s.insert(at, 1, bytes[pick((int) sizeof bytes - 1)]); break;
            default: s[at] = bytes[pick((int) sizeof bytes - 1)]; break;
        }
    }
};

std::string nest(int depth, bool objects) {
    std::string s;
    for (int i = 0; i < depth; ++i) {
        s += objects ? "{\"a\":" : "[";
    }
    s += "1";
    for (int i = 0; i < depth; ++i) {
        s += objects ? "}" : "]";
    }
    return s;
}

std::string mixed_nest(int depth) {
    std::string open, close;
    for (int i = 0; i < depth; ++i) {
        if (i % 2) {
            open += "{\"k\":";
            close = "}" + close;
        } else {
            open += "[0,";
            close = "]" + close;
        }
    }
    return open + "null" + close;
}

std::string wide_frame(size_t n, size_t distinct) {
    std::string s = "{\"type\":\"bb.wide\"";
    for (size_t i = 0; i < n; ++i) {
        s += ",\"k" + std::to_string(i % distinct) + "\":" + std::to_string(i);
    }
    return s + "}";
}

const char * name_of(FrameParse r) {
    return r == FrameParse::Ok ? "ok" : r == FrameParse::TooDeep ? "too_deep" : "malformed";
}

void json_check_usage() {
    fprintf(stderr,
        "usage: echobridge-gateway-tool --json-check [--fuzz N] [--seed S] [--wide N] [--ref-wide N]\n"
        "  parse_frame (text.h, the session reader's parser) against Json::parse(s, nullptr, false):\n"
        "  - a fixed corpus and N random documents (default 20000; a third of them mutated): the same\n"
        "    accept/reject and, when accepted, the same value (type-exact, key order, duplicates);\n"
        "  - nesting at kFrameMaxDepth-1, kFrameMaxDepth (accepted, equal) and kFrameMaxDepth+1, 200000\n"
        "    (TooDeep); arrays, objects and mixed;\n"
        "  - timing of an object with --wide N keys (default 120000), a 16 MiB frame, an all-duplicates\n"
        "    frame, and Json::parse on --ref-wide N keys (default 20000) for comparison.\n"
        "  Prints one JSON line per section and a summary; exit 0 iff every check passed.\n");
}

}  // namespace

int text_json_main(int argc, char ** argv) {
    int fuzz = 20000;
    uint64_t seed = 20261219;
    size_t wide = 120000, ref_wide = 20000;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto next = [&]() -> const char * { return i + 1 < argc ? argv[++i] : nullptr; };
        const char * v = nullptr;
        if (a == "--help" || a == "-h") {
            json_check_usage();
            return 0;
        } else if (a == "--fuzz" && (v = next())) {
            fuzz = std::atoi(v);
        } else if (a == "--seed" && (v = next())) {
            seed = std::strtoull(v, nullptr, 10);
        } else if (a == "--wide" && (v = next())) {
            wide = std::strtoull(v, nullptr, 10);
        } else if (a == "--ref-wide" && (v = next())) {
            ref_wide = std::strtoull(v, nullptr, 10);
        } else {
            json_check_usage();
            return 2;
        }
    }
    int bad = 0;
    Json fails = Json::array();
    auto note = [&](const std::string & what, const std::string & in) {
        bad++;
        if (fails.size() < 20) {
            fails.push_back({{"what", what}, {"in", in.size() > 200 ? in.substr(0, 200) + "..." : in}});
        }
    };
    // the same accept/reject and the same value as the DOM parser
    auto compare = [&](const std::string & in, int & accepted) {
        Json got;
        const FrameParse r = parse_frame(in, got);
        const Json want = Json::parse(in, nullptr, false);
        if (want.is_discarded()) {
            if (r != FrameParse::Malformed || !got.is_discarded()) {
                note(std::string("reference rejects, parse_frame: ") + name_of(r), in);
            }
            return;
        }
        accepted++;
        if (r != FrameParse::Ok) {
            note(std::string("reference accepts, parse_frame: ") + name_of(r), in);
        } else if (!strict_equal(got, want)) {
            note("different value: " + got.dump(-1, ' ', false, Json::error_handler_t::replace) + " vs " +
                 want.dump(-1, ' ', false, Json::error_handler_t::replace), in);
        }
    };

    // 1. corpus
    const std::vector<std::string> corpus = {
        "", " ", "{}", "[]", "{\"type\":\"x\"}", " {\"type\" : \"x\" } \n", "\xEF\xBB\xBF{\"a\":1}", "1", "-0", "\"s\"",
        "null", "true", "{\"a\":1,\"a\":2}", "{\"a\":{\"x\":1},\"b\":0,\"a\":[2]}", "{\"a\":[1],\"a\":{\"y\":[{}]}}",
        "{\"a\":1}x", "{\"a\":1}{}", "{\"a\":1,}", "[1,]", "{a:1}", "{'a':1}", "{\"a\":01}", "{\"a\":1.}",
        "{\"a\":.5}", "{\"a\":NaN}", "{\"a\":Infinity}", "{\"a\":1e999}", "{\"a\":-1e999}", "{\"a\":\"\\ud800\"}",
        "{\"a\":\"\\udc00\\ud800\"}", "{\"a\":\"\xff\"}", "{\"a\":\"\xc3\x28\"}", "{\"a\":\"\x01\"}",
        "{\"a\":\"\\x41\"}", "/*c*/{}", "{}//c", "{\"\\u0000\":0,\"\":1,\"\\u0000\":2}",
        "{\"type\":\"input_audio_buffer.append\",\"audio\":\"AAAA\",\"event_id\":\"e1\"}",
        "{\"k0\":0,\"k1\":1,\"k2\":2,\"k3\":3,\"k4\":4,\"k5\":5,\"k6\":6,\"k7\":7,\"k8\":8,\"k9\":9,\"k10\":10,"
        "\"k11\":11,\"k12\":12,\"k13\":13,\"k14\":14,\"k15\":15,\"k16\":16,\"k0\":\"dup\",\"k16\":\"dup\",\"k17\":17,"
        "\"k5\":{\"n\":[1,{\"k5\":5,\"k5\":6}]}}",
        wide_frame(5000, 37), wide_frame(300, 300), "[" + std::string(100, ' ') + "]", "\"" + std::string(70000, 'z') + "\"",
    };
    int corpus_accepted = 0;
    for (const std::string & c : corpus) {
        compare(c, corpus_accepted);
    }
    const int bad_corpus = bad;
    printf("%s\n", Json({{"section", "corpus"}, {"cases", corpus.size()}, {"accepted", corpus_accepted},
                         {"mismatches", bad_corpus}}).dump().c_str());

    // 2. random documents, a third mutated
    Gen g(seed);
    int fuzz_accepted = 0, mutated = 0;
    const auto tf0 = JClock::now();
    for (int i = 0; i < fuzz; ++i) {
        std::string doc = g.ws() + g.value(1 + g.pick(5)) + g.ws();
        if (g.pick(3) == 0) {
            const int m = 1 + g.pick(3);
            for (int k = 0; k < m; ++k) {
                g.mutate(doc);
            }
            mutated++;
        }
        compare(doc, fuzz_accepted);
    }
    const int bad_fuzz = bad - bad_corpus;
    printf("%s\n", Json({{"section", "fuzz"}, {"cases", fuzz}, {"mutated", mutated}, {"accepted", fuzz_accepted},
                         {"mismatches", bad_fuzz}, {"seed", seed}, {"ms", ms_between(tf0, JClock::now())}}).dump().c_str());

    // 3. nesting
    Json depth_rows = Json::array();
    const int L = kFrameMaxDepth;
    struct DepthCase {
        std::string name;
        std::string text;
        bool want_ok;
    };
    const std::vector<DepthCase> dcs = {
        {"array_limit-1", nest(L - 1, false), true}, {"array_limit", nest(L, false), true},
        {"array_limit+1", nest(L + 1, false), false}, {"object_limit", nest(L, true), true},
        {"object_limit+1", nest(L + 1, true), false}, {"mixed_limit", mixed_nest(L), true},
        {"mixed_limit+1", mixed_nest(L + 1), false}, {"array_200000", nest(200000, false), false},
        {"object_200000", nest(200000, true), false},
        {"frame_model_200000", "{\"type\":\"session.create\",\"session\":{\"model\":" + nest(200000, false) + "}}", false},
        {"unclosed_200000", std::string(200000, '['), false},
    };
    int bad_depth = 0;
    for (const DepthCase & dc : dcs) {
        Json got;
        const auto t0 = JClock::now();
        const FrameParse r = parse_frame(dc.text, got);
        const double ms = ms_between(t0, JClock::now());
        bool ok;
        if (dc.want_ok) {
            const Json want = Json::parse(dc.text, nullptr, false);  // depth ≤ L: the reference is safe
            ok = r == FrameParse::Ok && !want.is_discarded() && strict_equal(got, want);
        } else {
            ok = r == FrameParse::TooDeep && got.is_discarded();
        }
        if (!ok) {
            bad_depth++;
            note("depth case " + dc.name + ": " + name_of(r), dc.text.substr(0, 40));
        }
        depth_rows.push_back({{"case", dc.name}, {"bytes", dc.text.size()}, {"result", name_of(r)}, {"pass", ok},
                              {"ms", ms}});
    }
    printf("%s\n", Json({{"section", "depth"}, {"limit", L}, {"cases", depth_rows}, {"mismatches", bad_depth}}).dump().c_str());

    // 4. wide objects: time (and the value for the smaller ones)
    Json wide_rows = Json::array();
    auto time_frame = [&](const std::string & name, const std::string & text, double max_ms, bool verify) {
        Json got;
        const auto t0 = JClock::now();
        const FrameParse r = parse_frame(text, got);
        const double ms = ms_between(t0, JClock::now());
        bool ok = r == FrameParse::Ok && ms <= max_ms;
        Json row = {{"case", name}, {"bytes", text.size()}, {"keys", got.is_object() ? got.size() : 0},
                    {"result", name_of(r)}, {"ms", ms}, {"max_ms", max_ms}};
        if (verify) {
            const auto t1 = JClock::now();
            const Json want = Json::parse(text, nullptr, false);
            row["reference_ms"] = ms_between(t1, JClock::now());
            const bool same = strict_equal(got, want);
            row["equal_to_reference"] = same;
            ok = ok && same;
        }
        row["pass"] = ok;
        if (!ok) {
            note("wide case " + name, text.substr(0, 40));
        }
        wide_rows.push_back(std::move(row));
    };
    time_frame("wide_" + std::to_string(wide), wide_frame(wide, wide), 1000.0, false);
    {
        // a 16 MiB frame (the WS message cap): distinct short keys
        std::string big = "{\"type\":\"bb.wide\"";
        size_t i = 0;
        while (big.size() < (16u << 20) - 32) {
            big += ",\"k" + std::to_string(i++) + "\":0";
        }
        big += "}";
        time_frame("wide_16MiB", big, 5000.0, false);
    }
    time_frame("dups_200000_of_40", wide_frame(200000, 40), 1000.0, true);
    time_frame("ref_wide_" + std::to_string(ref_wide), wide_frame(ref_wide, ref_wide), 1000.0, true);
    printf("%s\n", Json({{"section", "wide"}, {"cases", wide_rows}}).dump().c_str());

    printf("%s\n", Json({{"json_check", bad == 0 ? "pass" : "FAIL"}, {"mismatches", bad}, {"failures", fails}})
                       .dump(-1, ' ', false, Json::error_handler_t::replace).c_str());
    return bad == 0 ? 0 : 1;
}

}  // namespace gwtool
}  // namespace eb
