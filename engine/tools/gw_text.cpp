// The text module's --selftest groups (gateway_tool.h, phase 3 plan §6.1).  Each group runs one text.h
// function over the cases scripts/gateway_text_cases.py wrote from the real Python functions
// (var/gateway_selftest/cases.json) and compares the result exactly; tts_chunker_url_props compares
// properties of the spoken text instead (url_props below).  The case fields are this module's own
// format (interfaces §7: "each generator owns its case fields").
//
// Phase 4 (phase4_interfaces.md §7, step 2): the groups phrase_stop, phrase_step, alnum_fold, preempt_phrase,
// continuation_note, phrase_dedup and phrase_dedup_fuzz run the pre-emptive phrase helpers over the
// hand-written cases of var/gateway_selftest/preempt_cases.json; phrase_dedup_fuzz checks PhraseDedup
// against dedup_whole, a whole-string reference written here from plan §2.9, with deltas split at code-point
// boundaries (§7) and, since the step 2/3 review fix, also at byte boundaries.  --dedup-replay (§8.3) replays
// recorded --llm-check chat streams through PhraseDedup.

#include "gateway_tool.h"

#include "text.h"

#include "asr_text.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <fstream>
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

// ---- Phase 4: pre-emptive phrase helpers (phase4_interfaces.md §5.2, §7) ----------------------------

// c[hex_key] (hex bytes) when present and non-null, else c[key]: lets a case hold bytes JSON cannot
std::string str_or_hex(const Json & c, const char * key, const char * hex_key) {
    if (c.contains(hex_key) && !c.at(hex_key).is_null()) {
        return from_hex(c.at(hex_key).get<std::string>());
    }
    return c.at(key).get<std::string>();
}

std::vector<std::string> list_or_hex(const Json & c, const char * key, const char * hex_key) {
    std::vector<std::string> out;
    if (c.contains(hex_key) && !c.at(hex_key).is_null()) {
        for (const auto & h : c.at(hex_key)) {
            out.push_back(from_hex(h.get<std::string>()));
        }
        return out;
    }
    for (const auto & s : c.at(key)) {
        out.push_back(s.get<std::string>());
    }
    return out;
}

Json hex_list(const std::vector<std::string> & v) {
    Json a = Json::array();
    for (const auto & s : v) {
        a.push_back(to_hex(s));
    }
    return a;
}

const char * dedup_state_name(PhraseDedup::State s) {
    switch (s) {
        case PhraseDedup::State::Holding: return "holding";
        case PhraseDedup::State::Skipping: return "skipping";
        case PhraseDedup::State::Passing: return "passing";
    }
    return "?";
}

bool valid_utf8(const std::string & s) { return utf8_fix(s) == s; }

// One PhraseDedup run: deltas pushed in order, then the terminal call ("end" / "tool_calls" -> finish(),
// "failed" -> fail(), "none" -> nothing).
struct DedupRun {
    std::vector<std::string> released;
    std::string text;
    std::string outcome, state;
    int miss_lcp = -1;
    bool miss_contains = false;
    int n = 0;
};

DedupRun run_dedup(const std::string & phrase, const std::vector<std::string> & deltas, const std::string & end) {
    PhraseDedup dd(phrase);
    DedupRun r;
    for (const auto & d : deltas) {
        r.released.push_back(dd.push(d));
        r.text += r.released.back();
    }
    if (end == "end" || end == "tool_calls") {
        dd.finish();
    } else if (end == "failed") {
        dd.fail();
    } else if (end != "none") {
        throw std::runtime_error("end must be end|tool_calls|failed|none");
    }
    r.outcome = dedup_outcome_name(dd.outcome());
    r.state = dedup_state_name(dd.state());
    r.miss_lcp = dd.miss_lcp();
    r.miss_contains = dd.miss_contains();
    r.n = dd.n();
    return r;
}

// dedup_whole: the whole-string reference of plan §2.9, for a complete cloud text (valid UTF-8) and its
// terminal.  Written from the plan's definitions, as a different formulation from PhraseDedup's streaming
// loop, and sharing no code with it: N = alnum_fold is the plan's definition, and the skip set is spelled
// out again below from the plan's text.
//   H = N(cloud).  lcp = the common prefix of H and p.
//   lcp < min(|H|, n): miss (the first differing character), released = cloud byte for byte.
//   |H| < n (H a proper prefix of p, possibly empty): undecided; End/ToolCalls -> short_drop if H != ""
//     else no_text; Failed -> failed; no terminal -> none.  Nothing released.
//   otherwise: the code point at which the running |N| first reaches n: exactly n -> hit, released = the
//     cloud after it minus its leading SKIP run; past n (a casefold expansion straddling n) -> miss, lcp n.
//   miss_contains (miss only): p within the first 2n code points of H.
bool ref_skip(char32_t c) {
    // plan §2.9: whitespace ∪ STRONG ∪ CLAUSE ∪ kMarkdown ∪ closing marks 」』）》〉】〕〗〙〛”’)]}
    static constexpr std::u32string_view kSet = U"。！？!?；;\n，,、：:～~…`*_#>[]」』）》〉】〕〗〙〛”’)]}";
    return py_isspace((uint32_t) c) || kSet.find(c) != std::u32string_view::npos;
}

DedupRun dedup_whole(const std::string & P, const std::string & cloud, const std::string & terminal) {
    DedupRun r;
    const std::u32string p = alnum_fold(P);
    const size_t n = p.size();
    r.n = (int) n;
    if (n == 0) {
        r.text = cloud;
        r.outcome = "none";
        r.state = "passing";
        return r;
    }
    const std::u32string H = alnum_fold(cloud);
    size_t lcp = 0;
    while (lcp < H.size() && lcp < n && H[lcp] == p[lcp]) {
        lcp++;
    }
    auto miss = [&](size_t at) {
        r.text = cloud;
        r.outcome = "miss";
        r.state = "passing";
        r.miss_lcp = (int) at;
        r.miss_contains = H.substr(0, 2 * n).find(p) != std::u32string::npos;
    };
    if (lcp < std::min(H.size(), n)) {
        miss(lcp);
        return r;
    }
    if (H.size() < n) {
        r.state = "holding";
        if (terminal == "end" || terminal == "tool_calls") {
            r.outcome = H.empty() ? "no_text" : "short_drop";
        } else if (terminal == "failed") {
            r.outcome = "failed";
        } else {
            r.outcome = "none";
        }
        return r;
    }
    const std::u32string cps = utf8_to_u32(cloud);
    size_t count = 0, k = 0, i = 0;
    for (; i < cps.size(); ++i) {
        const std::string one = u32_to_utf8(std::u32string(1, cps[i]));
        k += one.size();
        count += alnum_fold(one).size();
        if (count >= n) {
            break;
        }
    }
    if (count > n) {
        miss(n);
        return r;
    }
    r.outcome = "hit";
    size_t j = i + 1;
    while (j < cps.size() && ref_skip(cps[j])) {
        k += u32_to_utf8(std::u32string(1, cps[j])).size();
        j++;
    }
    r.text = cloud.substr(k);
    r.state = j < cps.size() ? "passing" : "skipping";
    return r;
}

Json run_json(const DedupRun & r) {
    Json j = Json::object();
    j["text"] = r.text;
    j["outcome"] = r.outcome;
    j["state"] = r.state;
    j["miss_lcp"] = r.miss_lcp;
    j["miss_contains"] = r.miss_contains;
    j["n"] = r.n;
    return j;
}

// The property fuzz (phase4_interfaces.md §7 phrase_dedup_fuzz): replies from templates around the phrase,
// split at random code-point boundaries (or, with "split": "bytes", at random byte boundaries), each with a
// random terminal; PhraseDedup's streaming result must equal dedup_whole's and the one-delta result, and a
// miss must release the reply byte for byte.
struct DedupFuzz {
    std::mt19937 rng;
    explicit DedupFuzz(uint32_t seed) : rng(seed) {}
    size_t pick(size_t n) { return n == 0 ? 0 : (size_t) (rng() % (uint32_t) n); }
    template <size_t N>
    const char * any(const char * const (&a)[N]) { return a[pick(N)]; }

    static constexpr const char * kRest[] = {
        "明天北京晴。", "《三体》讲的是…", "“好”字的意思是…", "（笑）没问题。", "【注意】要早点出发。", "「当然」可以。",
        "(a) b", "\"quoted\" text", "'single' quote", "1. 第一点", "😀开心", "**重点**来了", "# 标题\n内容", "ok", "OK!",
        "straße", "", "，", " 后面还有", "\n下一行", "嗯，我觉得可以。", "Sure, I can help.", "这样啊，然后呢", "〈注〉",
        "『书名』", "‘引’号", "{x}", "[链接](u)", "——破折号", "~~", "…", "3点开始。", "ſo", "ΣΑΣ",
    };
    static constexpr const char * kUnrelated[] = {
        "今天天气很好。", "我不太确定。", "Sure thing.", "抱歉，我没听清。", "1234", "😀", "**加粗**", "「引用」", "好的。",
        "嗯。", "OK", "Hello!",
    };
    static constexpr const char * kInterj[] = {"嗯，", "啊，", "嗯嗯，", "哦，", "呃 ", "嗯！", "Well, ", "嗯"};
    static constexpr const char * kSep[] = {"！", "。", "？", "；", "、", "：", "…", "~", "!", "?", ",", ";", ":", "～",
                                            "，，", "。\n", "，"};
    static constexpr const char * kWs[] = {" ", "\n", "\t", "  ", "\u3000", "\r\n", "\n\n"};
    static constexpr const char * kWrapL[] = {"**", "*", "`", "# ", "> ", "__", "[", "_", "### ", "「", "“"};
    static constexpr const char * kWrapR[] = {"**", "*", "`", "", "", "__", "]", "_", "\n", "」", "”"};
    static constexpr const char * kOpen[] = {"《", "「", "『", "（", "【", "“", "‘", "(", "\"", "'", "〈", "〔", "{", "<"};
    static constexpr const char * kSkipRun[] = {"」", "』", "）", "》", "〉", "】", "〕", "〗", "〙", "〛", "”", "’", ")",
                                                "]", "}", "`", "*", "_", "#", ">", "[", "，", "。", " ", "\n", "…", "！"};
    static constexpr const char * kOther[] = {"不", "X", "？", "1", "😀", "嗯", "z", "的"};
    static constexpr const char * kPunctOnly[] = {"。", "，", "！", " ", "\n", "…", "、", "？", "~", "\t", "\u3000",
                                                  "「", "」", "*", "😀", "#"};
    static constexpr int kTemplates = 18;
    static constexpr const char * kTemplateNames[kTemplates] = {
        "exact", "punct_variant", "ws_variant", "no_punct", "leading_ws", "partial", "leading_interjection",
        "prefix_then_other", "unrelated", "empty", "punct_ws_only", "markdown", "latin_casefold", "quoted",
        "opening_kept", "skip_run", "doubled", "sharp_s"};

    std::string rest() { return any(kRest); }

    std::string prefix(const std::u32string & core, size_t cps) { return u32_to_utf8(core.substr(0, cps)); }

    // casefold variants of a core: ASCII case flips, s -> ſ, k -> K (U+212A), ß <-> ss/SS/ẞ, Σ/σ/ς, ﬁ <-> fi
    std::string casefold_variant(const std::u32string & core) {
        std::u32string out;
        for (size_t i = 0; i < core.size(); ++i) {
            char32_t c = core[i];
            const bool flip = pick(2) == 0;
            if (c >= 'a' && c <= 'z') {
                if (c == 's' && pick(4) == 0) {
                    out.push_back(0x017F);
                } else if (c == 'k' && pick(3) == 0) {
                    out.push_back(0x212A);
                } else if (c == 's' && i + 1 < core.size() && core[i + 1] == 's' && pick(2) == 0) {
                    out.push_back(0x00DF);
                    i++;
                } else {
                    out.push_back(flip ? c - 'a' + 'A' : c);
                }
            } else if (c >= 'A' && c <= 'Z') {
                out.push_back(flip ? c - 'A' + 'a' : c);
            } else if (c == 0x00DF) {
                const size_t w = pick(4);
                if (w == 0) {
                    out += U"ss";
                } else if (w == 1) {
                    out += U"SS";
                } else if (w == 2) {
                    out.push_back(0x1E9E);
                } else {
                    out.push_back(c);
                }
            } else if (c == 0x03A3 || c == 0x03C3 || c == 0x03C2) {
                static constexpr char32_t kSigma[] = {0x03A3, 0x03C3, 0x03C2};
                out.push_back(kSigma[pick(3)]);
            } else if (c == 0xFB01) {
                out += flip ? U"fi" : U"FI";
            } else if (c >= 0xFF21 && c <= 0xFF3A) {
                out.push_back(flip ? c + 0x20 : c);  // full-width A-Z -> a-z (a casefold pair)
            } else {
                out.push_back(c);
            }
        }
        return u32_to_utf8(out);
    }

    std::string sharp_s_variant(const std::u32string & core) {
        std::u32string out = core;
        std::vector<size_t> at;
        for (size_t i = 0; i < out.size(); ++i) {
            if (out[i] == 's' || out[i] == 'S' || out[i] == 0x00DF) {
                at.push_back(i);
            }
        }
        if (at.empty()) {
            return u32_to_utf8(out) + "ß";
        }
        const size_t i = at[pick(at.size())];
        if (out[i] == 0x00DF) {
            out.replace(i, 1, pick(2) ? U"ss" : U"s");
        } else {
            out[i] = 0x00DF;
        }
        return u32_to_utf8(out) + (pick(2) ? "e" : "");
    }

    // Every random draw is its own statement, in a fixed order (the operands of + are unsequenced), so a seed
    // gives the same replies whatever the compiler.
    std::string reply(int t, const std::string & P, const std::u32string & core) {
        const std::string c = u32_to_utf8(core);
        std::string a, b;
        switch (t) {
            case 0: a = rest(); return c + "，" + a;
            case 1: a = any(kSep); b = rest(); return c + a + b;
            case 2: a = any(kWs); b = rest(); return c + a + b;
            case 3: a = rest(); return c + a;
            case 4: {
                a = any(kWs);
                b = any(kSep);
                const std::string r = rest();
                return a + c + b + r;
            }
            case 5: return prefix(core, pick(core.size()));
            case 6: a = any(kInterj); b = rest(); return a + c + "，" + b;
            case 7: {
                a = prefix(core, pick(core.size()));
                b = any(kOther);
                const std::string r = rest();
                return a + b + r;
            }
            case 8: {
                if (pick(2)) {
                    return any(kUnrelated);
                }
                return rest();
            }
            case 9: return "";
            case 10: {
                const size_t m = 1 + pick(6);
                for (size_t i = 0; i < m; ++i) {
                    a += any(kPunctOnly);
                }
                return a;
            }
            case 11: {
                const size_t w = pick(std::size(kWrapL));
                if (pick(2)) {
                    a = any(kSep);
                }
                b = rest();
                return kWrapL[w] + c + kWrapR[w] + a + b;
            }
            case 12: {
                a = casefold_variant(core);
                b = any(kSep);
                const std::string r = rest();
                return a + b + r;
            }
            case 13: {
                const size_t w = pick(3);
                a = rest();
                if (w == 0) {
                    return "「" + c + "」，" + a;
                }
                if (w == 1) {
                    return "「「" + c + "」，" + a + "」";  // the plan's quoted repeat 「「P」，rest」
                }
                return "“" + c + "”" + a;
            }
            case 14: {
                if (pick(2)) {
                    a = "，";
                }
                b = any(kOpen);
                const std::string r = rest();
                return c + a + b + "x" + r;
            }
            case 15: {
                const size_t m = 1 + pick(5);
                for (size_t i = 0; i < m; ++i) {
                    a += any(kSkipRun);
                }
                b = rest();
                return c + a + b;
            }
            case 16: a = rest(); return P + c + "，" + a;
            default: {
                a = sharp_s_variant(core);
                if (pick(2)) {
                    b = any(kSep);
                }
                const std::string r = rest();
                return a + b + r;
            }
        }
    }

    // random code-point boundaries; now and then an empty delta, or one code point per delta
    std::vector<std::string> split(const std::string & cloud) {
        const std::u32string cps = utf8_to_u32(cloud);
        std::vector<size_t> cuts;
        if (cps.size() >= 2) {
            if (pick(20) == 0) {
                for (size_t i = 1; i < cps.size(); ++i) {
                    cuts.push_back(i);
                }
            } else {
                const size_t m = pick(std::min<size_t>(cps.size(), 10) + 1);
                for (size_t i = 0; i < m; ++i) {
                    cuts.push_back(1 + pick(cps.size() - 1));
                }
                std::sort(cuts.begin(), cuts.end());
                cuts.erase(std::unique(cuts.begin(), cuts.end()), cuts.end());
            }
        }
        std::vector<std::string> out;
        size_t from = 0;
        for (size_t cut : cuts) {
            out.push_back(u32_to_utf8(cps.substr(from, cut - from)));
            from = cut;
        }
        if (from < cps.size() || out.empty()) {
            out.push_back(u32_to_utf8(cps.substr(from)));
        }
        if (pick(10) == 0) {
            out.insert(out.begin() + (std::ptrdiff_t) pick(out.size() + 1), std::string());
        }
        return out;
    }

    // review fix (p4_s3 review-fix section): random BYTE boundaries, so a delta can end inside a UTF-8 sequence
    // (production deltas are whole JSON strings, F14; PhraseDedup still accepts any bytes, §5.2).  Same shape
    // as split(): now and then one byte per delta, else up to 10 random cuts, now and then an empty delta.
    std::vector<std::string> split_bytes(const std::string & cloud) {
        std::vector<size_t> cuts;
        if (cloud.size() >= 2) {
            if (pick(20) == 0) {
                for (size_t i = 1; i < cloud.size(); ++i) {
                    cuts.push_back(i);
                }
            } else {
                const size_t m = pick(std::min<size_t>(cloud.size(), 10) + 1);
                for (size_t i = 0; i < m; ++i) {
                    cuts.push_back(1 + pick(cloud.size() - 1));
                }
                std::sort(cuts.begin(), cuts.end());
                cuts.erase(std::unique(cuts.begin(), cuts.end()), cuts.end());
            }
        }
        std::vector<std::string> out;
        size_t from = 0;
        for (size_t cut : cuts) {
            out.push_back(cloud.substr(from, cut - from));
            from = cut;
        }
        if (from < cloud.size() || out.empty()) {
            out.push_back(cloud.substr(from));
        }
        if (pick(10) == 0) {
            out.insert(out.begin() + (std::ptrdiff_t) pick(out.size() + 1), std::string());
        }
        return out;
    }

    const char * terminal() {
        const size_t t = pick(20);
        return t < 11 ? "end" : t < 14 ? "tool_calls" : t < 17 ? "failed" : "none";
    }
};

bool same_run(const DedupRun & a, const DedupRun & b) {
    return a.text == b.text && a.outcome == b.outcome && a.state == b.state && a.miss_lcp == b.miss_lcp &&
           a.miss_contains == b.miss_contains && a.n == b.n;
}

// run_json with the text as hex: a failure report must not depend on the released bytes being valid UTF-8
Json run_json_hex(const DedupRun & r) {
    Json j = Json::object();
    j["text_hex"] = to_hex(r.text);
    j["outcome"] = r.outcome;
    j["state"] = r.state;
    j["miss_lcp"] = r.miss_lcp;
    j["miss_contains"] = r.miss_contains;
    j["n"] = r.n;
    return j;
}

// delta boundaries that fall inside a UTF-8 sequence (the next byte is a continuation byte)
long cut_inside(const std::vector<std::string> & deltas) {
    long n = 0;
    for (size_t i = 1; i < deltas.size(); ++i) {
        if (!deltas[i].empty() && ((unsigned char) deltas[i][0] & 0xC0) == 0x80) {
            n++;
        }
    }
    return n;
}

// "split": "code_point" (default; §7) or "bytes" (review fix: random byte boundaries, so deltas end inside UTF-8
// sequences).  Both modes check the same property, and also that the streaming result equals the one-delta
// result (the reply pushed whole).  Code-point cases report at the top of the group's info, as at step 2;
// byte-split cases report under info.bytes_split.
void phrase_dedup_fuzz(const Json & c, Run & run) {
    const uint32_t seed = c.at("seed").get<uint32_t>();
    const int n = c.at("n").get<int>();
    const std::string split = c.value("split", "code_point");
    if (split != "code_point" && split != "bytes") {
        throw std::runtime_error("split must be code_point or bytes");
    }
    const bool bytes = split == "bytes";
    std::vector<std::string> phrases;
    for (const auto & p : c.at("phrases")) {
        phrases.push_back(p.get<std::string>());
    }
    if (n <= 0 || phrases.empty()) {
        throw std::runtime_error("n > 0 and a phrase list are required");
    }
    run.r.cases += n - 1;  // this case counts as n (§7)
    Json & info = bytes ? run.r.info["bytes_split"] : run.r.info;
    if (!info.contains("outcomes")) {
        info["outcomes"] = Json::object();
        info["states"] = Json::object();
        info["templates"] = Json::object();
        info["terminals"] = Json::object();
        info["misses_byte_exact"] = 0;
        info["phrases_fixed_by_preempt_phrase"] = 0;
        info["deltas"] = 0;
        info["one_delta_equal"] = 0;
        if (bytes) {
            info["cases"] = 0;
            info["cuts_inside_sequence"] = 0;
            info["replies_with_a_cut_inside"] = 0;
        }
    }
    for (const auto & p : phrases) {
        info["phrases_fixed_by_preempt_phrase"] = info["phrases_fixed_by_preempt_phrase"].get<int>() +
                                                  (preempt_phrase(p, nullptr) == p ? 1 : 0);
    }
    DedupFuzz g(seed);
    long deltas_total = 0, cuts_inside = 0, replies_cut = 0;
    for (int it = 0; it < n; ++it) {
        const std::string & P = phrases[g.pick(phrases.size())];
        std::u32string core = utf8_to_u32(P);
        if (!core.empty() && core.back() == U'，') {
            core.pop_back();
        }
        const int t = (int) g.pick(DedupFuzz::kTemplates);
        const std::string cloud = g.reply(t, P, core);
        const std::vector<std::string> deltas = bytes ? g.split_bytes(cloud) : g.split(cloud);
        const std::string term = g.terminal();
        deltas_total += (long) deltas.size();
        const long ci = cut_inside(deltas);
        cuts_inside += ci;
        replies_cut += ci > 0;
        std::string joined;
        for (const auto & d : deltas) {
            joined += d;
        }
        const DedupRun got = run_dedup(P, deltas, term);
        const DedupRun want = dedup_whole(P, cloud, term);
        const DedupRun one = run_dedup(P, std::vector<std::string>{cloud}, term);
        const bool one_ok = same_run(got, one);
        bool ok = joined == cloud && same_run(got, want) && one_ok;
        info["one_delta_equal"] = info["one_delta_equal"].get<long>() + (one_ok ? 1 : 0);
        if (got.outcome == "miss") {
            const bool exact = got.text == cloud;
            ok = ok && exact;
            info["misses_byte_exact"] = info["misses_byte_exact"].get<int>() + (exact ? 1 : 0);
        }
        info["outcomes"][got.outcome] = info["outcomes"].value(got.outcome, 0) + 1;
        info["states"][got.state] = info["states"].value(got.state, 0) + 1;
        info["templates"][DedupFuzz::kTemplateNames[t]] = info["templates"].value(DedupFuzz::kTemplateNames[t], 0) + 1;
        info["terminals"][term] = info["terminals"].value(term, 0) + 1;
        if (!ok) {
            Json cs = Json::object();
            cs["id"] = c.value("id", "");
            cs["seed"] = seed;
            cs["split"] = split;
            cs["iteration"] = it;
            cs["phrase"] = P;
            cs["template"] = DedupFuzz::kTemplateNames[t];
            if (bytes) {  // a delta may hold part of a sequence: hex keeps the report valid JSON
                cs["deltas_hex"] = hex_list(deltas);
            } else {
                cs["deltas"] = strings(deltas);
            }
            cs["end"] = term;
            if (bytes) {
                Json wj = run_json_hex(want);
                wj["one_delta"] = run_json_hex(one);
                run.fail(cs, wj, run_json_hex(got));
            } else {
                Json wj = run_json(want);
                wj["one_delta"] = run_json(one);
                run.fail(cs, wj, run_json(got));
            }
        }
    }
    info["deltas"] = info["deltas"].get<long>() + deltas_total;
    if (bytes) {
        info["cases"] = info["cases"].get<long>() + n;
        info["cuts_inside_sequence"] = info["cuts_inside_sequence"].get<long>() + cuts_inside;
        info["replies_with_a_cut_inside"] = info["replies_with_a_cut_inside"].get<long>() + replies_cut;
    }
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
        {"is_self_echo",
         [](const Json & c, Run & run) {
             run.check(c, c.at("want"),
                       is_self_echo(c.at("heard").get<std::string>(), c.at("spoken").get<std::string>()));
         }},
        {"lookup_tools",
         [](const Json & c, Run & run) {
             Json got = Json::object();
             for (const auto & kv : lookup_tools_from(c.at("event"), c.at("session"))) {
                 got[kv.first] = kv.second;
             }
             run.check(c, c.at("want"), got);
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

        // ---- Phase 4 (phase4_interfaces.md §7; var/gateway_selftest/preempt_cases.json, hand-written) ----
        {"phrase_stop",
         [](const Json & c, Run & run) {
             const std::u32string u = utf8_to_u32(c.at("cp").get<std::string>());
             if (u.size() != 1) {
                 throw std::runtime_error("cp must be exactly one code point");
             }
             run.check(c, c.at("want"), is_phrase_stop(u[0]));
         }},
        {"phrase_step",
         [](const Json & c, Run & run) {
             const std::vector<std::string> pieces = list_or_hex(c, "pieces", "pieces_hex");
             std::string out = "unset";
             const PhraseStep k = phrase_step(pieces, c.at("eog").get<bool>(), c.at("max_tokens").get<int>(), out);
             Json want = Json::object(), got = Json::object();
             want["kind"] = c.at("want_kind");
             want["out"] = c.at("want_out");
             got["kind"] = phrase_step_name(k);
             got["out"] = out;
             run.check(c, want, got);
         }},
        {"alnum_fold",
         [](const Json & c, Run & run) {
             run.check(c, c.at("want"), u32_to_utf8(alnum_fold(str_or_hex(c, "in", "in_hex"))));
         }},
        {"preempt_phrase",
         [](const Json & c, Run & run) {
             const std::string raw = str_or_hex(c, "raw", "raw_hex");
             const std::string want_p = c.at("want").get<std::string>();
             const std::string want_why = c.at("why").get<std::string>();
             if (want_why != "" && want_why != "S1" && want_why != "S2" && want_why != "S3") {
                 throw std::runtime_error("why must be \"\", S1, S2 or S3");
             }
             if (want_p.empty() != !want_why.empty()) {
                 throw std::runtime_error("want must be \"\" exactly when why is set");
             }
             std::string why = "unset";
             const std::string p = preempt_phrase(raw, &why);
             Json want = Json::object(), got = Json::object();
             want["p"] = want_p;
             want["why"] = want_why;
             got["p"] = p;
             got["why"] = why;
             // the properties of §5.2, on the result and on the hand-written expectation
             want["same_without_why"] = true;
             got["same_without_why"] = preempt_phrase(raw, nullptr) == p;
             want["clean_fixed"] = true;
             got["clean_fixed"] = p.empty() || clean_for_tts(p) == p;
             want["want_clean_fixed"] = true;
             got["want_clean_fixed"] = want_p.empty() || clean_for_tts(want_p) == want_p;
             // an accepted P validates to itself (what --prompt-check relies on: P == X for every example)
             want["idempotent"] = true;
             got["idempotent"] = p.empty() || preempt_phrase(p, nullptr) == p;
             run.check(c, want, got);
         }},
        {"continuation_note",
         [](const Json & c, Run & run) {
             run.check(c, c.at("want"), continuation_note(c.at("p").get<std::string>()));
         }},
        {"phrase_dedup",
         [](const Json & c, Run & run) {
             const std::string phrase = c.at("phrase").get<std::string>();
             const std::vector<std::string> deltas = list_or_hex(c, "deltas", "deltas_hex");
             const std::string end = c.value("end", "none");
             const DedupRun r = run_dedup(phrase, deltas, end);
             Json want = Json::object(), got = Json::object();
             if (c.contains("want_released")) {
                 want["released"] = c.at("want_released");
                 got["released"] = strings(r.released);
             }
             if (c.contains("want_released_hex")) {
                 want["released_hex"] = c.at("want_released_hex");
                 got["released_hex"] = hex_list(r.released);
             }
             if (c.contains("want_text")) {
                 want["text"] = c.at("want_text");
                 got["text"] = r.text;
             }
             if (c.contains("want_text_hex")) {
                 want["text_hex"] = c.at("want_text_hex");
                 got["text_hex"] = to_hex(r.text);
             }
             for (const char * k : {"outcome", "state", "miss_lcp", "miss_contains", "n"}) {
                 const std::string key = std::string("want_") + k;
                 if (c.contains(key)) {
                     want[k] = c.at(key);
                     got[k] = run_json(r).at(k);
                 }
             }
             if (want.empty()) {
                 throw std::runtime_error("no want_* field");
             }
             // the whole-string reference agrees on every case it applies to: a valid UTF-8 reply, however the
             // deltas split it (code-point boundaries or inside a sequence)
             std::string cloud;
             for (const auto & d : deltas) {
                 cloud += d;
             }
             if (valid_utf8(cloud)) {
                 const Json ref = run_json(dedup_whole(phrase, cloud, end));
                 Json mine = run_json(r);
                 want["reference"] = ref;
                 got["reference"] = mine;
             }
             run.check(c, want, got);
         }},
        {"phrase_dedup_fuzz", phrase_dedup_fuzz},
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

// ---- --dedup-replay (phase4_interfaces.md §8.3; Phase 4 step 2) ------------------------------------------

namespace {

void dedup_replay_usage() {
    fprintf(stderr,
        "usage: echobridge-gateway-tool --dedup-replay --phrase P --in CHAT.jsonl [--stream chat1] [--id ID] [--out OUT.jsonl]\n"
        "       echobridge-gateway-tool --dedup-replay --manifest M.jsonl [--out OUT.jsonl]\n"
        "  Replays the JSONL of --llm-check chat through PhraseDedup(P) (text.h): the stream's \"text\" items in\n"
        "  order go to push(); \"end\" and \"tool_calls\" call finish(); \"failed\" calls fail(); \"timeout\" (the\n"
        "  tool's own guard; production would end the stream as failed) calls fail() too.  Replay stops at the\n"
        "  first terminal item; the stream's \"stats\" line is read wherever it is.  No terminal: end_type \"none\".\n"
        "  Lines of other streams, the summary line and stream lines without \"type\" (\"note\", \"chats_waiting\")\n"
        "  are ignored; a line that does not start with '{' (a log line in a mixed capture) is skipped and counted\n"
        "  in the summary; a '{' line that is not a JSON object, or an unknown item type, makes the input unreadable.\n"
        "  Manifest lines: {\"id\",\"phrase\",\"in\"[,\"stream\"]}; a relative \"in\" is taken from the current\n"
        "  directory when it exists there, else from the manifest's directory.  Default stream: chat1.\n"
        "  One JSON line per id to OUT (default stdout):\n"
        "    {id, phrase, outcome, released, text_done, doubled, miss_lcp, miss_contains, first_text_t_ms,\n"
        "     first_release_t_ms, end_type, attempts, first_content_ms, stalled, http_status}\n"
        "  text_done = phrase + released (null when end_type is failed or timeout); doubled = alnum_fold(phrase +\n"
        "  released) starts with N(P)N(P) (false when N(P) is empty); stats fields null when absent.  An input\n"
        "  that cannot be read gets an \"error\" field.  Then a {\"summary\": ...} line on stdout.\n"
        "  Exit 0 pass, 1 if any line has doubled true or any input is unreadable, 2 usage error.\n");
}

struct ReplayJob {
    std::string id, phrase, in, stream = "chat1";
};

Json null_or(const Json & stats, const char * key) {
    return stats.is_object() && stats.contains(key) ? stats.at(key) : Json();
}

// One job -> its output line.  *unreadable is set when the input could not be read or parsed; *skipped counts
// the lines that are not JSON objects at all (a log line mixed into a capture).
Json replay_one(const ReplayJob & job, bool * unreadable, long * skipped) {
    Json line = Json::object();
    line["id"] = job.id;
    line["phrase"] = job.phrase;
    std::string error;
    PhraseDedup dd(job.phrase);
    std::string released, end_type = "none";
    Json first_text, first_release, stats;
    bool seen = false, terminal = false;
    std::ifstream f(job.in);
    if (!f) {
        error = "cannot open " + job.in;
    } else {
        std::string text;
        for (size_t lineno = 1; std::getline(f, text); lineno++) {
            const size_t first = text.find_first_not_of(" \t\r");
            if (first == std::string::npos) {
                continue;
            }
            if (text[first] != '{') {
                (*skipped)++;  // not a JSON line (a log line in a mixed capture)
                continue;
            }
            const Json j = Json::parse(text, nullptr, false);
            if (j.is_discarded() || !j.is_object()) {
                error = "line " + std::to_string(lineno) + " is not a JSON object";
                break;
            }
            if (!j.contains("stream") || !j.at("stream").is_string() || j.at("stream").get<std::string>() != job.stream) {
                continue;  // another stream, or the summary line
            }
            seen = true;
            if (j.contains("stats")) {
                stats = j.at("stats");
                continue;
            }
            if (terminal || !j.contains("type")) {
                continue;  // after the terminal item, or a "note" / "chats_waiting" line (gw_llm.cpp)
            }
            const std::string type = j.at("type").is_string() ? j.at("type").get<std::string>() : std::string("?");
            const Json t_ms = j.contains("t_ms") ? j.at("t_ms") : Json();
            if (type == "text") {
                if (!j.contains("text") || !j.at("text").is_string()) {
                    error = "line " + std::to_string(lineno) + ": text item without a string text";
                    break;
                }
                if (first_text.is_null()) {
                    first_text = t_ms;
                }
                const std::string rel = dd.push(j.at("text").get<std::string>());
                if (!rel.empty() && first_release.is_null()) {
                    first_release = t_ms;
                }
                released += rel;
            } else if (type == "end" || type == "tool_calls") {
                dd.finish();
                end_type = type;
                terminal = true;
            } else if (type == "failed" || type == "timeout") {
                dd.fail();
                end_type = type;
                terminal = true;
            } else {
                error = "line " + std::to_string(lineno) + ": unknown item type \"" + type + "\"";
                break;
            }
        }
        if (error.empty() && !seen) {
            error = "no line of stream " + job.stream;
        }
    }
    const std::u32string p = alnum_fold(job.phrase);
    const std::u32string all = alnum_fold(job.phrase + released);
    const bool doubled = !p.empty() && all.size() >= 2 * p.size() && all.compare(0, p.size(), p) == 0 &&
                         all.compare(p.size(), p.size(), p) == 0;
    line["outcome"] = dedup_outcome_name(dd.outcome());
    line["released"] = released;
    line["text_done"] = end_type == "failed" || end_type == "timeout" ? Json() : Json(job.phrase + released);
    line["doubled"] = doubled;
    line["miss_lcp"] = dd.miss_lcp();
    line["miss_contains"] = dd.miss_contains();
    line["first_text_t_ms"] = first_text;
    line["first_release_t_ms"] = first_release;
    line["end_type"] = end_type;
    line["attempts"] = null_or(stats, "attempts");
    line["first_content_ms"] = null_or(stats, "first_content_ms");
    line["stalled"] = null_or(stats, "stalled");
    line["http_status"] = null_or(stats, "http_status");
    if (!error.empty()) {
        line["error"] = error;
        *unreadable = true;
    }
    return line;
}

bool file_exists(const std::string & path) {
    std::ifstream f(path);
    return (bool) f;
}

}  // namespace

int dedup_replay_main(int argc, char ** argv) {
    std::string phrase, in, stream = "chat1", id, manifest, out;
    bool have_phrase = false;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto next = [&]() -> const char * { return i + 1 < argc ? argv[++i] : nullptr; };
        const char * v = nullptr;
        if (a == "--help" || a == "-h") {
            dedup_replay_usage();
            return 0;
        } else if (a == "--phrase" && (v = next())) {
            phrase = v;
            have_phrase = true;
        } else if (a == "--in" && (v = next())) {
            in = v;
        } else if (a == "--stream" && (v = next())) {
            stream = v;
        } else if (a == "--id" && (v = next())) {
            id = v;
        } else if (a == "--manifest" && (v = next())) {
            manifest = v;
        } else if (a == "--out" && (v = next())) {
            out = v;
        } else {
            dedup_replay_usage();
            return 2;
        }
    }
    const bool single = have_phrase && !in.empty();
    if (single == !manifest.empty()) {
        dedup_replay_usage();  // exactly one of (--phrase + --in) and --manifest
        return 2;
    }
    std::vector<ReplayJob> jobs;
    std::vector<Json> bad_lines;  // manifest lines that are not jobs
    if (single) {
        jobs.push_back({id.empty() ? in : id, phrase, in, stream});
    } else {
        std::ifstream mf(manifest);
        if (!mf) {
            fprintf(stderr, "dedup-replay: cannot open %s\n", manifest.c_str());
            return 1;
        }
        const size_t slash = manifest.find_last_of('/');
        const std::string dir = slash == std::string::npos ? std::string() : manifest.substr(0, slash + 1);
        std::string text;
        for (size_t lineno = 1; std::getline(mf, text); lineno++) {
            if (text.empty() || text == "\r") {
                continue;
            }
            const Json j = Json::parse(text, nullptr, false);
            if (j.is_discarded() || !j.is_object() || !j.contains("id") || !j.contains("phrase") || !j.contains("in") ||
                !j.at("phrase").is_string() || !j.at("in").is_string()) {
                bad_lines.push_back({{"id", nullptr}, {"error", "manifest line " + std::to_string(lineno) +
                                                                    " is not {id, phrase, in}"}});
                continue;
            }
            ReplayJob job;
            job.id = j.at("id").is_string() ? j.at("id").get<std::string>() : j.at("id").dump();
            job.phrase = j.at("phrase").get<std::string>();
            job.in = j.at("in").get<std::string>();
            if (!job.in.empty() && job.in[0] != '/' && !file_exists(job.in) && !dir.empty()) {
                job.in = dir + job.in;
            }
            if (j.contains("stream") && j.at("stream").is_string()) {
                job.stream = j.at("stream").get<std::string>();
            }
            jobs.push_back(std::move(job));
        }
    }
    FILE * fo = stdout;
    if (!out.empty()) {
        fo = fopen(out.c_str(), "w");
        if (!fo) {
            fprintf(stderr, "dedup-replay: cannot write %s\n", out.c_str());
            return 1;
        }
    }
    int doubled = 0, unreadable = (int) bad_lines.size();
    long skipped = 0;
    Json outcomes = Json::object(), ends = Json::object();
    for (const Json & b : bad_lines) {
        fprintf(fo, "%s\n", b.dump(-1, ' ', false, Json::error_handler_t::replace).c_str());
    }
    for (const ReplayJob & job : jobs) {
        bool bad = false;
        const Json line = replay_one(job, &bad, &skipped);
        unreadable += bad ? 1 : 0;
        doubled += line.at("doubled").get<bool>() ? 1 : 0;
        const std::string o = line.at("outcome").get<std::string>(), e = line.at("end_type").get<std::string>();
        outcomes[o] = outcomes.value(o, 0) + 1;
        ends[e] = ends.value(e, 0) + 1;
        fprintf(fo, "%s\n", line.dump(-1, ' ', false, Json::error_handler_t::replace).c_str());
    }
    if (fo != stdout) {
        fclose(fo);
    }
    const int rc = doubled == 0 && unreadable == 0 ? 0 : 1;
    printf("%s\n", Json({{"summary", {{"lines", jobs.size() + bad_lines.size()}, {"outcomes", outcomes},
                                      {"end_types", ends}, {"doubled", doubled}, {"unreadable", unreadable},
                                      {"non_json_lines_skipped", skipped}, {"pass", rc == 0}}}})
                       .dump(-1, ' ', false, Json::error_handler_t::replace).c_str());
    return rc;
}

}  // namespace gwtool
}  // namespace eb
